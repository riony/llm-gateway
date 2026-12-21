"""Worker registry + on-demand boot.

Reads `<registry_dir>/*.json` on the cluster via SSH; submits worker.pbs via
SSH (`scripts/worker_submit.sh`); opens/cancels SSH dyn-L forwards to ferry
HTTP traffic to the compute node.

`WorkerRegistry.ensure_ready(served_name)` is the entry point used by the
HTTP layer: it returns a `LocalForward` (local_port, served_name) that the
proxy can POST to. Cold start (no worker exists yet) is handled by awaiting
the same coroutine — callers that need to emit SSE keepalive should iterate
`ensure_ready_iter()` instead.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import shlex
import socket
import time
from collections import defaultdict

import httpx
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator
from pathlib import Path

from .config import GatewayConfig, GroupSpec, ModelSpec
from .ssh import SSHConnectionError, SSHMaster
from . import identity as ident
from .job_control import JobControl, ControlUnavailable

_ACCOUNT_OK = re.compile(r"^[a-z_][a-z0-9._-]{0,31}$")

log = logging.getLogger("llm_gateway.workers")


def _task_cancelling(task) -> bool:
    """True if the current task is being cancelled (>=3.11 cancelling()).

    Used to distinguish a client-disconnect SSE cancel (which should NOT
    release the submit-marker, since the boot is still in flight) from a
    genuine completion. Falls back to checking the cancelled() flag on Python
    where asyncio.Task.cancelling() is unavailable.
    """
    try:
        return bool(task and task.cancelling())
    except AttributeError:
        return bool(task and task.cancelled())


@dataclass
class WorkerInfo:
    jobid: str
    model: str
    served_model_name: str
    host: str
    port: int
    state: str           # pending | verifying (quarantined) | ready | failed | stopped
    started_at: str
    last_activity: int | None
    idle_timeout_minutes: int
    walltime_seconds: int = 0   # registry JSON; 0 if missing → caller falls back to TOML
    group: str = "gateway-admin"   # project group that owns this worker
    reg_file: str = ""          # registry basename (multi-model jobs: <jid>__<served>.json)
    # v0.3.64: the worker says it was launched with --enable-priority-scheduling
    # (registry JSON). Only such a worker gets the gateway's per-user priority.
    priority_scheduling: bool = False
    # B2a (v0.5.1): the worker enforces its per-job key (workerauth.py); the proxy then
    # sends that key and no client credential. A flag only, never key material.
    worker_key: bool = False


class _RollbackAbort(Exception):
    """v0.3.49: raised inside a rollback drain when the successor became the only worker
    the group can route to — it is kept instead of cancelled."""


class SubmitLeaseHeld(RuntimeError):
    """enforce mode: another gateway holds the submit lease for this served name."""
    def __init__(self, served: str, holder: dict):
        super().__init__(f"submit lease for {served} held by {holder.get('gateway_id')}")
        self.served, self.holder = served, holder


@dataclass
class LocalForward:
    """Identifies a live local→remote SSH forward to a worker."""
    local_port: int
    served_name: str
    worker: WorkerInfo
    # Bounded-failure invalidation (2026-08-19): a single ConnectError still
    # invalidates immediately (definitely dead), but transient timeouts/read
    # failures increment this counter and only trip invalidation at a threshold.
    # A transiently-slow forward under load must not be torn down on the first
    # hiccup; a wedged half-open tunnel (connectable, no data) must not poison
    # every request forever. Reset to 0 on any successful response.
    consecutive_failures: int = 0


@dataclass
class WorkerRegistry:
    cfg: GatewayConfig
    ssh: SSHMaster

    job_control: JobControl = field(init=False)

    def __post_init__(self):
        self.job_control = JobControl(self.cfg, draining=lambda: self.draining)

    async def _job_exec(self, master, argv, **kwargs):
        """All gateway-issued PBS mutations pass here, after preparation awaits.

        This is local containment, not a fence on commands already sent to SSH.
        """
        await self.job_control.require()
        return await master.exec_remote(argv, before_dispatch=self.job_control.require, **kwargs)

    # cache of last-known workers indexed by jobid_short
    _cache: dict[str, WorkerInfo] = field(default_factory=dict)
    pg: object = None                 # Phase 1 mirror (PgWriter), set by the gateway
    _cache_at: float = 0.0
    _cache_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # (served_name, group) → LocalForward (only present once a forward is up).
    # Keyed by both served name AND owning group so two groups serving the SAME
    # model (e.g. qwen3.6-35b: dedicated gateway-admin worker 49198 + class course-101
    # cohost 47797) each hold a STABLE tunnel instead of swapping one cached
    # forward and demoting the other — the pre-fix churn dropped long agentic
    # calls with 404 while the old forward drained. (DUP-SERVE FIX 2026-08-18)
    _forwards: dict[tuple[str, str], LocalForward] = field(default_factory=dict)
    # Forwards that USED to be the preferred forward but were displaced
    # by a swap (typically: pre-walltime replacement completed and we
    # rerouted new traffic to the successor). They stay open so any
    # in-flight request that already grabbed the old port can finish.
    # GC cancels them when their worker leaves state=ready.
    _draining_forwards: list[LocalForward] = field(default_factory=list)
    _forwards_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # v0.3.43 operator replacement (make-before-break). `_replacements` is the
    # /health + GET status view keyed by the OLD jobid; `_retiring` is the set of
    # old jobids that must receive no NEW requests on this gateway while they
    # drain (find_candidates skips them; in-flight streams keep their port).
    _replacements: dict[str, dict] = field(default_factory=dict)
    _replacement_tasks: dict[str, "asyncio.Task"] = field(default_factory=dict)
    _verification_events: dict[str, asyncio.Event] = field(default_factory=dict)
    _verified_digests: dict[str, dict] = field(default_factory=dict)
    _prewalltime_alerts: dict[str, dict] = field(default_factory=dict)
    _prewalltime_unpersisted: dict[str, dict] = field(default_factory=dict)
    # A renewal that failed without a verdict on its candidate (boot, coordination): retried
    # after a back-off. Pre-submit refusals: counted, alerted once they persist.
    _prewalltime_retry: dict[str, dict] = field(default_factory=dict)
    _prewalltime_deferrals: dict[str, dict] = field(default_factory=dict)
    _retained_replace_ops: dict[str, dict] = field(default_factory=dict)
    _known_predecessors: dict[str, tuple[str, str]] = field(default_factory=dict)
    _context_seen: dict[str, float] = field(default_factory=dict)
    _retiring: set[str] = field(default_factory=set)
    # v0.5.3: predecessors parked after a failure at retiring -> monotonic expiry (the same
    # 24 h as their retire_failed marker), so this gateway and its peers agree on when the
    # exclusion ends even if the marker could not be written
    _retire_parked: dict = field(default_factory=dict)
    # v0.3.47: successors of an in-progress replacement, held out of routing until
    # cutover (and again while a rollback drains them).
    _reserved: set[str] = field(default_factory=set)
    # v0.3.44: replace markers read from the SHARED registry dir on every refresh
    # (<old jid>.replace): every gateway stops routing to a draining predecessor,
    # and no two gateway processes run a replacement of the same job.
    _shared_replace: dict[str, dict] = field(default_factory=dict)
    _markers_fresh_ok: bool = True
    # v0.3.50/54: jid -> {"kind": "write"|"remove", "op": str|None, "at": monotonic}.
    # A publish or removal made AFTER a scrape started wins over that scrape's stale
    # view — a removal only against the operation it actually removed.
    _local_marker_writes: dict[str, dict] = field(default_factory=dict)
    _replace_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # v0.3.46: submit claims (marker/lease payloads) per PBS job, released when the
    # job ends or every claimed model is ready (see _sweep_job_claims).
    _job_claims: dict[str, dict] = field(default_factory=dict)

    # per-served-name lock around ensure_ready() so two simultaneous requests
    # don't both submit a worker.
    _ensure_locks: dict[str, asyncio.Lock] = field(default_factory=dict)
    _ensure_locks_master: asyncio.Lock = field(default_factory=asyncio.Lock)

    # In-flight `_submit()` counter (2026-07-31): incremented before the
    # remote `qsub` SSH call, decremented after we've logged the jobid and
    # (for a fresh submit) written the submit marker. main.py's shutdown
    # handler waits for this to drain before tearing down SSH. Without it,
    # a `systemctl restart` mid-submit can kill the process AFTER qsub has
    # already created the PBS job but BEFORE the marker/log are written —
    # orphaning that job and letting the next request submit a duplicate
    # (observed: jobs 39658 + 39659, same served_name, same second).
    _submits_in_flight: int = 0

    # v0.3.22 blue-green: set by main.py on SIGTERM. A draining instance is
    # only finishing the requests it already holds; the successor instance
    # owns the reaper/replacement loop from that moment, so this instance's
    # loop goes idle instead of racing it for the same registry tick.
    draining: bool = False

    # Phase 3a crash-reboot state (v0.3.26): served -> monotonic time first
    # seen without a live worker; served -> running boot task; served ->
    # boot timestamps in the last hour; counters for /health.
    _missing_since: dict[str, float] = field(default_factory=dict)
    _reboot_tasks: dict[str, "asyncio.Task"] = field(default_factory=dict)
    _reboot_times: dict[str, list[float]] = field(default_factory=dict)
    crash_reboot_stats: dict = field(default_factory=lambda: {"reboots": {}, "suppressed": 0, "failed": 0, "last": None})
    # v0.3.39: exec nodes where a worker start failed recently (node -> monotonic time).
    # The next submit within an hour is pinned to a free node that is not one of these.
    _bad_nodes: dict = field(default_factory=dict)
    # v0.3.40 admission control counters (surfaced in /health.admission).
    admission_stats: dict = field(default_factory=lambda: {"refusals": {}, "would_refuse": {}, "unknown": {},
                                                           "start_deadline_kills": 0})
    # v0.3.60: the queued-boot deadline, enforced by a background sweep independent of
    # the request that submitted a job (see _sweep_queued_boots).
    boot_deadline_state: dict = field(default_factory=lambda: {
        "last_sweep": None, "cancel_failures": {}, "cancel_failures_total": 0})
    # v0.3.59: how the LAST registry scrape attempt ended ({at, ok, error, source}),
    # so a caller can tell a fresh read from the last-good cache refresh() falls back to.
    _refresh_outcome: dict = field(default_factory=dict)

    # Phase 3b multi-worker routing (v0.3.27): in-flight requests per worker
    # (jobid_short -> count, kept by the proxy), forwards to NON-primary ready
    # replicas (jobid_short -> forward; `_forwards` keeps the newest worker per
    # (served, group) exactly as before), and a counter of least-request picks
    # that chose something other than the newest worker.
    _inflight: dict[str, int] = field(default_factory=dict)
    # v0.3.44: keyed (jobid_short, served). A cohost job serves several models on
    # different ports under ONE jobid; a jid-only key handed model B model A's tunnel.
    _replica_forwards: dict[tuple[str, str], LocalForward] = field(default_factory=dict)
    routing_stats: dict = field(default_factory=lambda: {"replica_picks": 0, "walltime_skips": 0})

    # v0.4.0 per-group submit identity. One SSH master per (account, key) of a group with
    # submit_mode = "identity"; the identity each such job was submitted as (memory copy
    # of SQLite/Postgres job_identities); and whether a registered worker of such a group
    # has been CONFIRMED against PBS (owner + group + claim + key) -- an unconfirmed one
    # is never routed. All empty when no identity group is configured.
    _identity_masters: dict = field(default_factory=dict)
    _identities: dict = field(default_factory=dict)
    _identity_confirm: dict = field(default_factory=dict)
    _identity_tasks: dict = field(default_factory=dict)
    # v0.4.0 (review of 725fbdc): identity rows NOT yet confirmed are kept here, out of the
    # operational registry (no routing, no ownership decisions), until PBS + the worker key
    # probe confirm them; per-job worker keys, derived once.
    _identity_pending: dict = field(default_factory=dict)
    _worker_keys: dict = field(default_factory=dict)
    identity_stats: dict = field(default_factory=lambda: {
        "submits": 0, "submit_failures": 0, "cancels": 0, "cancel_failures": 0,
        "confirmed": 0, "rejected": 0, "lookup_failures": 0})

    # -------- registry I/O ------------------------------------------------

    # ---- Phase 2: self-registered registry (Postgres) beside the file scrape ----
    @property
    def registry_mode(self) -> str:
        m = getattr(self.cfg, "registry_mode", "off")
        return m if (getattr(self.cfg, "postgres_dsn", "") and self.pg is not None) else "off"

    def _registry_stats_init(self) -> dict:
        st = getattr(self, "_registry_stats", None)
        if st is None:
            st = self._registry_stats = {"self_registrations": 0, "agree": 0, "disagree": 0,
                                         "fs_only": 0, "db_errors": 0, "fallbacks": 0, "read_errors": 0, "bad_chunks": 0, "hybrid_fs": 0, "last_diff": ""}
        return st

    @property
    def registry_stats(self) -> dict:
        return {"mode": self.registry_mode, **self._registry_stats_init()}

    def note_self_registration(self, wi: "WorkerInfo") -> None:
        self._registry_stats_init()["self_registrations"] += 1

    @staticmethod
    def _cache_from_rows(rows: list[dict]) -> dict[str, "WorkerInfo"]:
        out: dict[str, WorkerInfo] = {}
        for d in rows:
            jid_short = str(d.get("jobid", "")).split(".")[0]
            if not jid_short:
                log.warning("skipping self-registered row without jobid: %r", d.get("reg_file"))
                continue
            # v0.4.0 (review of f2cc64f): a group-bound row is keyed by its OWN registration
            # ("id:<reg_file>", unique per group + job + model), so no row -- admin or another
            # tenant's -- can overwrite it, nor it them, before ownership is verified
            # (_admit_view maps confirmed ones to their operational jid__served key).
            reg_file = str(d.get("reg_file") or "")
            key = (f"id:{reg_file}" if reg_file.startswith(ident.REG_PREFIX)
                   else f"{jid_short}__{d.get('served_model_name', '')}")
            out[key] = WorkerInfo(
                jobid=d["jobid"], model=d.get("model", ""), served_model_name=d.get("served_model_name", ""),
                host=d.get("host", ""), port=int(d.get("port") or 0), state=d.get("state", ""),
                started_at=d.get("started_at", "") or "", last_activity=d.get("last_activity"),
                idle_timeout_minutes=int(d.get("idle_timeout_minutes") or 20),
                walltime_seconds=int(d.get("walltime_seconds") or 0), group=d.get("grp", "gateway-admin"),
                reg_file=d.get("reg_file") or f"{jid_short}.json",
                priority_scheduling=d.get("priority_scheduling") is True,
                worker_key=d.get("worker_key") is True)
        return out

    async def _registry_from_db(self) -> "dict[str, WorkerInfo] | None":
        """Self-registered rows as a cache dict, or None on DB trouble (counted)."""
        from .db.registry import read_self_registered, RegistryError
        try:
            rows = await read_self_registered(self.cfg.postgres_dsn)
        except RegistryError as e:
            self._registry_stats_init()["db_errors"] += 1
            log.warning("registry DB read failed (%s)", e)
            return None
        return self._cache_from_rows(rows)

    def _compare_registries(self, fs: dict, db: dict) -> None:
        """Shadow compare. A worker present on shared storage but absent from the DB is NOT a
        disagreement: workers that booted before self-registration existed never
        POST (some have 60-day walltimes). Those count as `fs_only` — the number
        that must reach 0 before enforce. `disagree` means the two sources
        CONTRADICT each other: a DB-only worker, or the same worker with a
        different state/endpoint."""
        st = self._registry_stats_init()
        diff, fs_only = [], 0
        for k in sorted(set(fs) | set(db)):
            a, b = fs.get(k), db.get(k)
            if a is None: diff.append(f"+db:{k}({b.state})")
            elif b is None: fs_only += 1
            elif a.state != b.state or a.host != b.host or a.port != b.port:
                diff.append(f"~{k}(fs={a.state}@{a.host}:{a.port} db={b.state}@{b.host}:{b.port})")
        st["fs_only"] = fs_only                                   # a gauge, not a counter
        if diff:
            st["disagree"] += 1; st["last_diff"] = "; ".join(diff)[:400]
            log.warning("registry shadow DISAGREE (shared storage vs self-registered): %s", st["last_diff"])
        else:
            st["agree"] += 1

    def _registry_scrape_argv(self) -> list[str]:
        """The one SSH round-trip that reads every registry file and replace marker."""
        return [
            "bash", "-lc",
            # The `printf "\\n---END---\\n"` between files lets us split safely.
            f'find {self.cfg.cluster_registry_dir} -maxdepth 1 -name "*.json" '
            # READ-ERROR SENTINEL (2026-09-07): `find -exec ... \;` exits 0 even
            # when `cat` fails, and stderr was discarded — a rename racing the
            # open (workers rewrite their JSON on every busy tick) made a live
            # worker vanish from the cache for one cycle with nothing logged.
            # 81 such misses in two days; two became duplicate 8-H200 boots
            # (59010, 59510). A failed read now emits a sentinel so the last
            # known entry is carried forward instead of silently dropped.
            f'-exec sh -c \'cat "$1" || printf "{{\\"_read_error\\": \\"%s\\"}}" "$1"; '
            f'printf "\\n---END---\\n"\' _ {{}} \\; ; _r=$?; '
            # v0.3.44: replace markers (<old jid>.replace) in the same round
            # trip; the registry find's exit status stays the command's status.
            f'printf "\\n===REPLACE===\\n"; '
            f'find {self.cfg.cluster_registry_dir} -maxdepth 1 -name "*.replace" '
            f'-exec sh -c \'cat "$1" || printf "{{\\"_read_error\\": \\"%s\\"}}" "$1"; '
            f'printf "\\n---END---\\n"\' _ {{}} \\; ; exit $((_r || $?))'
        ]

    def _parse_registry_chunks(self, out: str, *, count: bool = True) -> "tuple[dict[str, WorkerInfo], list[dict]]":
        """Registry scrape output (before ===REPLACE===) -> ({<jid>__<served>: WorkerInfo}, issues).

        `issues` lists every record that was NOT read cleanly -- a malformed chunk, a
        record that is not a mapping ([] / null), a record without a jobid, a field
        that does not convert (port "corrupt"), an unreadable file whose last-known
        entry was carried forward -- each {kind, served, detail}; served is the model
        it affects, or None when unknown (then it may affect any model). Such records
        never raise (a single corrupt file used to abort the whole refresh) and never
        count as freshly read admission evidence (v0.3.59 review); carried entries stay
        in the result for routing. Pure except for the read-error / bad-chunk counters
        (count=False skips them: the read-only preflight)."""
        new_cache: dict[str, WorkerInfo] = {}
        issues: list[dict] = []

        def bad(kind, served, detail):
            if count:
                self._registry_stats_init()["bad_chunks"] += 1
            log.warning("skipping registry record (%s): %s", kind, detail[:160])
            issues.append({"kind": kind, "served": served, "detail": detail[:160]})

        for chunk in out.split("---END---"):
            chunk = chunk.strip()
            if not chunk:
                continue
            if '"_read_error"' in chunk:
                base, carried = self._carry_forward_unreadable(chunk, new_cache, count=count)
                for served in (sorted({new_cache[k].served_model_name for k in carried}) or [None]):
                    issues.append({"kind": "unreadable", "served": served,
                                   "detail": f"{base} unreadable; " + (f"last-known entry carried" if served
                                                                          else "no prior entry")})
                continue
            try:
                d = json.loads(chunk)
            except json.JSONDecodeError:
                # SILENT-SKIP RULE (2026-09-07): every path that discards
                # registry evidence must count and log it (see read_errors).
                bad("malformed", None, f"malformed registry chunk: {chunk[:120]!r}")
                continue
            if not isinstance(d, dict):
                bad("not_a_record", None, f"registry chunk is {type(d).__name__}, not a record")
                continue
            served = d.get("served_model_name", "")
            jid_short = str(d.get("jobid", "") or "").split(".")[0]
            if not jid_short:
                bad("no_jobid", served if isinstance(served, str) and served else None,
                    f"registry chunk without jobid: {chunk[:120]!r}")
                continue
            if not isinstance(served, str) or not isinstance(d.get("state", ""), str):
                bad("bad_field", None, f"job {jid_short}: served_model_name/state is not text")
                continue
            try:
                port = int(d.get("port", 0) or 0)
                # NB: "or 20" would turn a legitimate 0 (perpetual —
                # never idle out) into 20; only default when absent.
                idle = int(d.get("idle_timeout_minutes") if d.get("idle_timeout_minutes") is not None else 20)
                wall = int(d.get("walltime_seconds", 0) or 0)
            except (TypeError, ValueError) as e:
                bad("bad_field", served or None, f"job {jid_short} ({served}): {e}")
                continue
            # Key by jobid + served name: a multi-model job has one
            # registry entry PER MODEL sharing a jobid — a plain
            # jid key would collapse them.
            cache_key = f"{jid_short}__{served}"
            new_cache[cache_key] = WorkerInfo(
                jobid=d.get("jobid", ""),
                model=d.get("model", ""),
                served_model_name=served,
                host=d.get("host", ""),
                port=port,
                state=d.get("state", ""),
                started_at=d.get("started_at", ""),
                last_activity=d.get("last_activity"),
                idle_timeout_minutes=idle,
                walltime_seconds=wall,
                group=d.get("group", "gateway-admin"),
                reg_file=d.get("reg_file", f"{jid_short}.json"),
                priority_scheduling=d.get("priority_scheduling") is True,
                worker_key=d.get("worker_key") is True,
            )
        return new_cache, issues

    def _note_refresh(self, ok: bool, error: str | None, source: str, issues: list | None = None) -> None:
        self._refresh_outcome = {"at": time.monotonic(), "ok": ok, "error": error, "source": source,
                                 "issues": list(issues or [])}

    async def registry_view(self, *, read_only: bool = False) -> tuple["dict[str, WorkerInfo] | None", dict]:
        """(workers, source) for an admission decision. workers is None when the registry
        could not be read NOW; source = {ok, complete, issues, source, age_s, error}.
        A last-good cache that refresh() fell back to is not a read (v0.3.59 review: a
        10 s-old fallback passed as verified and refused a submit on a stale worker),
        and a read that skipped or carried records is not complete: `issues` names the
        models it may affect (served None = any), and admission treats those models'
        ceiling as unknown (admission_verdict).

        read_only=True (the preflight): no refresh() at all -- no cache update, no
        Postgres mirror, no replace-marker merge, no forward GC (which can finalize job
        history and copy logs), no counters. A cache younger than registry_cache_seconds
        is used as is (with the issues of the read that produced it); otherwise the same
        scrape is parsed into a private dict. Nothing in this path raises into the
        endpoint: a failure is an unreadable source."""
        ttl = float(getattr(self.cfg, "registry_cache_seconds", 5) or 0)

        def src(ok, source, age, error=None, issues=()):
            issues = list(issues)
            # the decision uses `affected` (every model any issue may touch; "*" = any),
            # built from ALL issues; only the displayed list is shortened (v0.3.60 review:
            # issues[:20] dropped the 21st, which could be the requested model's)
            affected: dict = {}
            for i in issues:
                affected.setdefault(i.get("served") or "*", i.get("detail", ""))
            return {"ok": ok, "complete": ok and not issues, "issues": issues[:20], "issues_total": len(issues),
                    "affected": affected, "affected_issues": issues, "source": source, "age_s": age, "error": error}

        if read_only:
            age = self.snapshot_age()
            last = self._refresh_outcome
            if self._cache and age is not None and age < ttl and last.get("ok", True):
                return self._cache, src(True, "cache", age, issues=last.get("issues") or ())
            try:
                rc, out, err = await self.ssh.exec_remote(self._registry_scrape_argv(), timeout=15.0)
            except Exception as e:
                return None, src(False, "shared storage", age, f"registry scrape raised {e!r}"[:200])
            fs, issues = None, []
            if rc == 0:
                try:
                    fs, issues = self._parse_registry_chunks((out or "").partition("===REPLACE===")[0], count=False)
                except Exception as e:               # belt and braces: the parser does not raise on records
                    return None, src(False, "shared storage", age, f"registry parse failed: {e!r}"[:200])
            mode = self.registry_mode
            db, db_read, db_err = None, False, None
            if mode == "enforce" or (mode == "shadow" and rc == 0):
                from .db.registry import read_self_registered
                db_read = True
                try:
                    db = self._cache_from_rows(await read_self_registered(self.cfg.postgres_dsn))
                except Exception as e:
                    db_err = str(e)[:120]
            # v0.4.0 (review of fb36069): exactly refresh()'s composition, without its effects
            workers, _pending, issues, source = self._compose_registry(
                mode=mode, rc=rc, fs=fs, fs_issues=issues, db=db, db_read=db_read,
                last_cache=self._cache, last_pending=self._identity_pending, count=False)
            if workers is None:
                return None, src(False, source, age, f"file scrape rc={rc} ({(err or '').strip()[:100]})"
                                 + (f"; DB read failed ({db_err})" if mode == "enforce" else ""))
            return workers, src(True, source, 0.0, issues=issues)
        t0 = time.monotonic()
        try:
            workers = await self.refresh()
        except Exception as e:                       # CancelledError is not an Exception: it propagates
            return None, src(False, "refresh", self.snapshot_age(), f"registry refresh raised {e!r}"[:200])
        age = self.snapshot_age()
        out = self._refresh_outcome
        if out and out.get("at", 0) >= t0:          # this call scraped: its outcome decides
            ok, err, source = bool(out.get("ok")), out.get("error"), out.get("source")
        else:                                        # a cache hit: fresh only if within the TTL of a good read
            ok = age is not None and age < max(ttl, 0.001) and out.get("ok", True)
            err, source = (None if ok else (out.get("error") or f"snapshot {age}s old")), "cache"
        if not ok:
            r = src(False, source, age, err)
            r["last_known"] = workers
            return None, r
        return workers, src(True, source, age, issues=out.get("issues") or ())

    def submit_group(self, group: "GroupSpec | None") -> "GroupSpec | None":
        """The group a submit is actually made for: the given one, else the default
        group (cfg.group_for(None)) -- exactly _submit_inner's rule, shared with the
        preflight so both evaluate the same project and queue (v0.3.59 review). None
        only when no default group exists; worker_submit.sh then uses the model TOML's
        own project and queue."""
        if group is not None:
            return group
        gf = getattr(self.cfg, "group_for", None)
        return gf(None) if callable(gf) else None

    def start_deadline_seconds(self) -> int:
        """Seconds after which a still-queued boot is cancelled; 0 = disabled. The same
        reading as _check_boot_alive (a configured 0 must not be reported as 300)."""
        try:
            return max(0, int(getattr(self.cfg, "boot_start_deadline_seconds", 300) or 0))
        except (TypeError, ValueError):
            return 0

    async def refresh(self, *, force: bool = False) -> dict[str, WorkerInfo]:
        """Read every registry file on the cluster, cache for cfg.registry_cache_seconds."""
        now = time.monotonic()
        if not force and (now - self._cache_at) < self.cfg.registry_cache_seconds and self._cache:
            return self._cache
        async with self._cache_lock:
            if not force and (time.monotonic() - self._cache_at) < self.cfg.registry_cache_seconds and self._cache:
                return self._cache
            scrape_started = time.monotonic()
            self._markers_fresh_ok = False
            # Atomic enumerate+cat using a single ssh round-trip via `find ... -exec cat`.
            # We avoid `cat dir/*.json` because that would error if the glob is empty.
            try:
                rc, out, err = await self.ssh.exec_remote(
                    self._registry_scrape_argv(),
                    timeout=15.0,
                )
            except Exception as e:
                self._note_refresh(False, f"registry scrape raised {e!r}"[:200], "shared storage")
                raise
            out, _sep, replace_out = (out or "").partition("===REPLACE===")
            if rc == 0:
                parsed_markers, markers_ok = self._parse_replace_markers_checked(replace_out)
                self._shared_replace = self._merge_replace_markers(
                    parsed_markers, scrape_started)
                self._markers_fresh_ok = markers_ok
            if rc == 0 and err.strip():
                log.warning("registry scrape stderr (rc=0): %s", err.strip()[:300])
            fs, issues = None, []
            if rc == 0:
                fs, issues = self._parse_registry_chunks(out) if out.strip() else ({}, [])
            else:
                # FAILED READ != EMPTY REGISTRY (2026-08-19): a transient SSH/qstat outage
                # returns rc!=0 with the same symptom as an empty dir; replacing _cache with
                # {} once made _gc_forwards_locked() tear down 7 healthy workers. A failed
                # read preserves the last good cache: it is `unknown`, not `empty`.
                log.warning("registry refresh failed (rc=%d): %s", rc, err.strip()[:200])
            # Phase 2: self-registered rows (shadow compares; enforce replaces; identity rows
            # are routed from them in both). A DB failure in enforce is counted, never silent.
            mode = self.registry_mode
            db_cache, db_read = None, False
            if mode == "enforce" or (mode == "shadow" and rc == 0):
                db_read = True
                db_cache = await self._registry_from_db()
            if rc == 0 and db_cache is not None:
                self._compare_registries(fs, {k: v for k, v in db_cache.items() if not self._is_id_row(v)})
            if rc == 0 and db_cache is None and mode == "enforce":
                self._registry_stats_init()["fallbacks"] += 1
            # v0.4.0 (review of fb36069, finding 3): ONE composition for refresh() and the
            # read-only preflight -- source selection, failure handling, identity dedup and
            # admission -- so both always decide from the same view.
            new_cache, pending, issues, source = self._compose_registry(
                mode=mode, rc=rc, fs=fs, fs_issues=issues, db=db_cache, db_read=db_read,
                last_cache=self._cache, last_pending=self._identity_pending, count=True)
            if new_cache is None:
                self._note_refresh(False, f"file scrape rc={rc} ({err.strip()[:120]})"
                                   + ("; DB read failed" if mode == "enforce" else ""),
                                   "shared storage+db" if mode == "enforce" else "shared storage")
                return self._cache if self._cache else {}
            if rc != 0:
                log.warning("registry: file scrape failed, serving from self-registered rows (enforce) "
                            "+ last-known file-only entries")
            for w in pending.values():
                self._identity_unconfirmed(w)            # schedules the confirmation
            self._identity_pending = pending
            # Phase 1 mirror of the registry: upsert current, delete vanished. v0.4.0: identity
            # rows are the workers' OWN registrations (source=self): the mirror never writes or
            # deletes them (they end by the worker's exit write or the PBS-based reaper).
            if self.pg is not None:
                try:
                    gone = set(self._cache) - set(new_cache)
                    for k in gone:
                        if self._is_identity_worker(self._cache[k]):
                            continue
                        self.pg.delete_worker(self._cache[k].reg_file or f"{k.split('__')[0]}.json")
                    for key, wi in new_cache.items():
                        if self._is_identity_worker(wi):
                            continue
                        if self._cache.get(key) != wi:      # unchanged rows are not re-written every refresh
                            self.pg.upsert_worker(wi)
                except Exception as e:           # never let the mirror break discovery
                    log.warning("pg mirror of registry failed (non-fatal): %s", e)
            self._cache = new_cache
            self._cache_at = time.monotonic()
            self._note_refresh(True, None, source, issues)
            # Drop any forward whose worker has disappeared or is no longer ready
            await self._gc_forwards_locked()
            return self._cache

    @staticmethod
    def _cache_key_for(fwd: LocalForward) -> str:
        jid_short = fwd.worker.jobid.split(".")[0]
        return f"{jid_short}__{fwd.worker.served_model_name}"

    async def _copy_logs_on_exit(self, worker: WorkerInfo) -> None:
        """Fire-and-forget: copy worker_{JID}.vllm.log to shared storage on worker exit.
        Source: head node ~/worker_{JID}.vllm.log (reachable via existing SSH).
        Dest: /MODEL_STORE/llm-gateway/logs/{group}/{model}/{JID}/vllm.log
        Non-fatal: if copy fails, the original log remains on the head node.
        """
        jid_short = worker.jobid.split(".")[0]
        group = worker.group or "unknown"
        model = worker.served_model_name or "unknown"
        dest_dir = f"/MODEL_STORE/llm-gateway/logs/{group}/{model}/{jid_short}"
        src = f"~/worker_{jid_short}.vllm.log"
        try:
            await self.ssh.exec_remote(
                ["bash", "-lc",
                 f"mkdir -p {dest_dir} && "
                 f"cp ~/worker_{jid_short}.vllm.log {dest_dir}/vllm.log 2>/dev/null || "
                 f"cp ~/sglang_{jid_short}.log {dest_dir}/vllm.log 2>/dev/null; "
                 f"echo copied"],
                timeout=15.0,
            )
            log.info("copied logs for job %s to shared storage", jid_short)
        except Exception as e:
            log.warning("log copy failed for job %s (non-fatal): %s", jid_short, e)

    async def _finalize_worker_exit(self, worker: WorkerInfo, end_reason: str) -> None:
        """Called when a worker is reaped/replaced/crashed. Copies logs to shared storage
        and records the job exit in job_history. Non-fatal — all errors caught.
        Must be called from all 4 reap/pop sites + boot-failure path.
        """
        jid_short = worker.jobid.split(".")[0]
        # 1. Copy logs to shared storage (fire-and-forget). v0.4.0: not for an identity group's
        #    worker -- its logs live in that account's private state dir.
        try:
            if not self._is_identity_worker(worker):
                asyncio.create_task(self._copy_logs_on_exit(worker))
        except Exception:
            pass  # create_task itself can't fail, but be defensive
        # 2. Record in job_history DB (if available)
        try:
            if hasattr(self, 'usage_db') and self.usage_db:
                self.usage_db.finalize_job(
                    jobid_short=jid_short,
                    end_reason=end_reason,
                )
        except Exception as e:
            log.warning("job_history finalize failed for %s (non-fatal): %s", jid_short, e)

    @staticmethod
    def _fkey(served: str, group: str) -> tuple[str, str]:
        return (served, group)

    def _carry_forward_unreadable(self, chunk: str, new_cache: dict[str, WorkerInfo], *,
                                  count: bool = True) -> tuple[str, list[str]]:
        """A registry file listed by `find` could not be read by `cat`. Keep the
        last-known entry for that file (matched by reg_file basename) rather than
        letting the worker disappear for a cycle. A file that was legitimately
        removed between list and read is carried for one cycle at most — the
        next scrape no longer lists it — and the PBS-corroborated GC/reaper still
        own the death decision."""
        m = re.search(r'"_read_error":\s*"([^"]*)"', chunk)
        path = m.group(1) if m else "?"
        base = path.rsplit("/", 1)[-1]
        if count:
            self._registry_stats_init()["read_errors"] += 1
        carried = [k for k, wi in self._cache.items() if (wi.reg_file or "") == base]
        for k in carried:
            new_cache[k] = self._cache[k]
        log.warning("registry: could not read %s (rename race / shared storage read error); %s",
                    base, f"carrying forward last-known {carried}" if carried else "no prior entry to carry")
        return base, carried

    async def _live_pbs_jobids(self) -> set[str] | None:
        """Return the set of live (R/Q/H/W/B/T/S/U) PBS jobids for our user,
        or None if the query failed (transient SSH/qstat hiccup). ONE call, so
        callers build the set and test against it — never per-forward.

        This is the source of truth for "is this worker still running". The
        registry/_cache are metadata that can drift; PBS is the authority.
        """
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc",
             "source /etc/profile.d/pbs.sh 2>/dev/null; "
             f"/opt/pbs/bin/qstat -u {self._pbs_users_expr()} 2>/dev/null | "
             "awk 'NR>3 && $10 ~ /^[RQHWBTSU]$/ {sub(/\\..*/, \"\", $1); print $1}'"],
            timeout=15.0,
        )
        if rc != 0:
            log.warning("qstat liveness query failed (rc=%d): %s", rc, err.strip()[:200])
            return None
        return {ln.strip() for ln in out.splitlines() if ln.strip().isdigit()}

    def _accept_groups(self, group_name: str | None) -> set[str] | None:
        """Owner groups whose workers may satisfy a boot for `group_name`: the
        group plus its consented sharing providers (R5). None = any group."""
        if not group_name:
            return None
        fn = getattr(self.cfg, "shared_worker_groups", None)
        return set(fn(group_name)) if fn else {group_name}

    def alias_view(self, cfg=None) -> dict:
        """Model-swap view (v0.3.18): per group, alias -> served name -> the ready
        worker it resolves to RIGHT NOW (newest ready among the group's own +
        consented providers, exactly find_ready's rule), plus boot policy.
        `jobid: None` = the next request on that alias would cold-boot (or 503 if
        route-only). Reads the current cache only."""
        cfg = cfg or self.cfg
        out: dict = {}
        for gname, g in (getattr(cfg, "groups", {}) or {}).items():
            aliases = getattr(g, "aliases", {}) or {}
            if not aliases:
                continue
            accept = cfg.shared_worker_groups(gname)
            routed = set(getattr(g, "routed_models", ()) or ())
            view = {}
            for alias, served in aliases.items():
                if not served:
                    view[alias] = {"served": None, "reserved": True}
                    continue
                cands = [w for w in self._cache.values()
                         if w.served_model_name == served and w.state == "ready"
                         and w.host and w.host != "pending" and w.group in accept]
                cands.sort(key=lambda w: w.started_at, reverse=True)
                w = cands[0] if cands else None
                view[alias] = {"served": served,
                               "jobid": w.jobid.split(".")[0] if w else None,
                               "owner": w.group if w else None,
                               "boot": "route-only" if served in routed else "launch-if-none"}
            out[gname] = view
        return out

    def route_only_gaps(self, cfg=None) -> list[dict]:
        """Step-0 gauge (v0.3.17): every (group, model) that is route-only for the
        group (`routed_models`) and currently has NO ready worker among the group's
        consented providers. Non-empty = the "admin keeps one job up" contract is
        broken for that alias; consumers are getting 503s. Reads the current cache
        only (never forces a scrape) so /health and /metrics stay cheap."""
        cfg = cfg or self.cfg
        groups = getattr(cfg, "groups", {}) or {}
        gaps: list[dict] = []
        for gname, g in groups.items():
            routed = getattr(g, "routed_models", ()) or ()
            if not routed:
                continue
            accept = cfg.shared_worker_groups(gname)
            for served in routed:
                ready = [w for w in self._cache.values()
                         if w.served_model_name == served and w.state == "ready"
                         and w.host and w.host != "pending" and w.group in accept]
                if not ready:
                    gaps.append({"group": gname, "model": served,
                                 "providers": sorted(accept - {gname})})
        return gaps

    def _compose_registry(self, *, mode: str, rc: int, fs: "dict | None", fs_issues, db: "dict | None",
                          db_read: bool, last_cache: dict, last_pending: dict,
                          count: bool) -> tuple["dict | None", dict, list, str]:
        """PURE (counters only when count=True): (operational, pending, issues, source) from
        this read's sources; operational None = unreadable now (the caller keeps its last
        cache). refresh() and the read-only preflight both use it (review of fb36069).
          shared storage ok        -> the scrape; + DB rows (enforce: hybrid, DB wins; shadow: identity
                            rows only); DB unreadable -> identity rows carried as last known
          shared storage failed    -> enforce with a DB read: DB + last-known file-only entries;
                            otherwise unreadable
        Identity rows are then de-duplicated by REGISTRATION (this read's DB row beats an
        older cached copy, so a fresh "stopped" can never be overridden by a cached
        "ready"), and only confirmed ones become operational (_admit_view)."""
        issues = list(fs_issues or [])
        if db is not None:   # identity rows by their REGISTRATION, whatever key a reader gave them
            db = {(f"id:{v.reg_file}" if self._is_id_row(v) else k): v for k, v in db.items()}
        if rc != 0:
            if mode == "enforce" and db is not None:
                # file-only entries are last-known; identity workers are NOT shared storage entries:
                # this read's DB is their only source (finding 2: a cached "ready" copy
                # must never outlive the row that now says "stopped", or no row at all)
                prior = {k: v for k, v in last_cache.items() if not self._is_id_row(v)}
                base = self._hybrid_registry(db, prior, count=count)
                issues = [{"kind": "weka_failed", "served": None,
                           "detail": f"file scrape rc={rc}: workers known only to shared storage are last-known"}]
                source = "db (file scrape failed; file-only entries last-known)"
            else:
                return None, {}, issues, ("shared storage+db" if mode == "enforce" else "shared storage")
        else:
            base = dict(fs or {})
            source = "shared storage+db" if mode == "enforce" else "shared storage"
            if mode in ("shadow", "enforce") and db is not None:
                if mode == "enforce":
                    base = self._hybrid_registry(db, base, count=count)
                else:
                    base.update({k: v for k, v in db.items() if k.startswith("id:")})
            elif mode in ("shadow", "enforce") and db_read:
                # an unreadable DB is not evidence its identity workers are gone (review of
                # 725fbdc) -- keep the last-known ones, never delete on this basis -- nor that
                # there are none (review of 97a2974, finding 1: before the first snapshot it
                # read as complete and allowed the boot)
                carried = {f"id:{v.reg_file}": v for v in [*last_pending.values(), *last_cache.values()]
                           if self._is_id_row(v)}
                base.update(carried)
                issues += self._db_outage_issues(carried)
        base = self._dedup_identity(base)
        operational, pending = self._admit_view(base, count=count)
        issues += self._pending_issues(pending)
        return operational, pending, issues, source

    def _db_outage_issues(self, carried: dict) -> list[dict]:
        """One issue per group whose workers exist only as Postgres rows (every group with a
        registration secret, and any group a carried row names), scoped to that group:
        last-known rows may be gone (non-additive: the ceiling is unknown); with none known,
        unseen ones could only ADD workers (additive: a met ceiling stays refused)."""
        known: dict = {}
        for v in carried.values():
            known[v.group] = known.get(v.group, 0) + 1
        groups = {n for n, g in (getattr(self.cfg, "groups", None) or {}).items()
                  if getattr(g, "registration_secret_file", "")} | set(known)
        out = []
        for g in sorted(x for x in groups if x):
            n = known.get(g, 0)
            out.append({"kind": "identity_last_known" if n else "identity_db_unreadable", "served": None,
                        "group": g, "additive": not n,
                        "detail": (f"Postgres unreadable: {n} identity worker(s) of {g} kept as last known" if n
                                   else f"Postgres unreadable: identity workers of {g} unknown")})
        return out

    def _dedup_identity(self, cache: dict) -> dict:
        """One entry per identity REGISTRATION: an "id:<reg_file>" entry (this read's DB row)
        wins over any other copy of the same registration (a cached operational one)."""
        fresh = {v.reg_file for k, v in cache.items() if k.startswith("id:") and self._is_id_row(v)}
        if not fresh:
            return cache
        return {k: v for k, v in cache.items()
                if not (self._is_id_row(v) and not k.startswith("id:") and v.reg_file in fresh)}

    def _hybrid_registry(self, db_cache: dict, fs_cache: dict, *, count: bool = True) -> dict:
        """D12 HYBRID enforce (v0.3.21): self-registered rows are authoritative for
        every worker the DB knows; the file scrape is consulted ONLY for workers the
        DB has never heard of (legacy launchers / cohost jobs booted before
        self-registration, e.g. course-101's 59192). Those keys age out naturally as
        jobs cycle, so the SSH dependency of the read path shrinks to zero without
        a reboot window. `hybrid_fs` on /health = how many keys still come from shared storage.
        Merge is by cache key (<jid>__<served>) — a DB row for a key always wins."""
        merged = {k: v for k, v in fs_cache.items() if k not in db_cache}
        if count:
            self._registry_stats_init()["hybrid_fs"] = len(merged)
        for k, v in db_cache.items():
            prev = fs_cache.get(k)
            if prev is not None and self._is_id_row(v) and not self._is_id_row(prev):
                # v0.4.0 (review of 725fbdc): a group-bound registration naming a job the
                # shared storage registry knows as an admin worker is a forgery; the real worker stays
                if count:
                    self.identity_stats["collisions"] = self.identity_stats.get("collisions", 0) + 1
                log.warning("registry: group-bound row %s collides with %s; ignored", v.reg_file, prev.reg_file)
                merged[k] = prev
                continue
            merged[k] = v
        return merged

    def _accept_for_retry(self, served: str, accept: set[str] | None) -> set[str] | None:
        """After the guard blocked a submit, widen `accept` with the owner groups of
        live forwards for `served` that are absent from the loaded config — the
        guard treated them as shareable, so the retry lookup must be able to ROUTE
        to them instead of handing the caller a 503 beside a healthy worker."""
        if accept is None:
            return None
        known = getattr(self.cfg, "groups", {}) or {}
        unknown = {k[1] for k in self._forwards if k[0] == served and k[1] not in known}
        return accept | unknown if unknown else accept

    async def _submit_blocked_by_live_forward(
        self, served: str, group_name: str | None,
        accept: set[str] | None = None,
    ) -> bool:
        """True when the registry says "no ready worker" but we still hold a
        forward whose PBS job is alive — i.e. the cache is stale, not empty.

        GUARD (2026-08-20): `_gc_forwards_locked` already refuses to tear a
        forward down on an empty/stale cache, but the SUBMIT path had no such
        check. On 2026-08-20 11:51 the forward GC logged

            forward GC: cache miss for deepseek-v4-flash-0731 (50096.PBS_SERVER)
            but PBS shows 50096 alive - keeping forward (stale cache, not death)

        and 763 ms later ensure_ready read that same stale cache, concluded no
        worker existed, and submitted a duplicate (50386) onto 4 more H200s.
        Same rule, both doors: absence of evidence is not evidence of absence.

        SHARING FIX (2026-09-07): forwards are keyed by the worker's OWNER group,
        so a boot for a consumer group (lab-b) never matched the live forward to
        the provider's worker (gateway-admin's 58433) — both glm-5.3 duplicates
        (59010, 59510) walked through here. `accept` is the consented sharing
        set for the boot group; a forward whose owner group is not in the
        loaded config at all counts too (ownership unknown ⇒ refuse to double up,
        which is exactly the dropped-group-file case of 59510).
        """
        if accept is None and group_name is not None:
            accept = {group_name}
        known_groups = getattr(self.cfg, "groups", {}) or {}

        def _owner_ok(owner: str) -> bool:
            if accept is None or owner in accept:
                return True
            if owner not in known_groups:
                log.warning("submit guard for %s[%s]: live forward owned by %r, a group "
                            "absent from the loaded config — treating as shareable",
                            served, group_name or "-", owner)
                return True
            return False

        candidates = [
            (k, f) for k, f in self._forwards.items()
            if k[0] == served and _owner_ok(k[1])
        ]
        if not candidates:
            return False
        jids = {
            (getattr(f.worker, "jobid", "") or "").split(".")[0]
            for _k, f in candidates
        }
        jids.discard("")
        if not jids:
            return False
        live = await self._live_pbs_jobids()
        if live is None:
            log.warning(
                "submit suppressed for %s[%s]: qstat unavailable while forward(s) to "
                "%s are open - refusing to duplicate on an unverifiable view",
                served, group_name or "-", ",".join(sorted(jids)))
            return True
        alive = jids & live
        if alive:
            log.warning(
                "submit suppressed for %s[%s]: registry shows no ready worker but "
                "forward to %s is still alive in PBS (stale cache, not absence)",
                served, group_name or "-", ",".join(sorted(alive)))
            return True
        return False

    async def _gc_forwards_locked(self) -> None:
        # GC active forwards whose worker died.
        dead: list[tuple[str, str]] = []
        # GUARD (2026-08-19): if we have live forwards but the cache is empty,
        # that is a FAILED/empty read — not proof every worker died. Treat it as
        # unknown and GC nothing, exactly like _reap_stale_registry's rule
        # (empty qstat + populated registry = failed query, not reap). This is
        # the second door the 09:33 incident walked through: _refresh_cache
        # replaced _cache with {} and here `not w` became "all dead" for every
        # healthy forward.
        if not self._cache and self._forwards:
            log.warning("forward GC skipped: cache is empty while %d forwards "
                        "exist — treating as a failed refresh, not mass death",
                        len(self._forwards))
            return
        # Selective-GC fix (2026-08-19): the empty-cache guard above only covers
        # the MASS case. A per-worker cache MISS (`w is None` while the cache
        # holds OTHER workers) still read `not w → dead`, which killed live
        # worker 50038 at 16:38 and spawned the 50080 duplicate. Corroborate a
        # lookup miss against PBS (the authority): if the jobid is still live,
        # it's a stale/missing cache entry, NOT a death.
        #
        # qstat is fetched LAZILY — only when at least one forward is a death
        # candidate (w is None / not-ready). Most refresh cycles find every
        # forward healthy and never pay the ~0.5s SSH round-trip. (The shared
        # SSH channel is the same one whose failure caused the 08-18 outage;
        # don't add a qstat to it every 5s unconditionally.)
        candidates = [
            (key, fwd) for key, fwd in self._forwards.items()
            if (lambda w: w is None or w.state != "ready")(
                self._cache.get(self._cache_key_for(fwd)))
        ]
        live: set[str] | None = None
        if candidates:
            live = await self._live_pbs_jobids()
        for key, fwd in candidates:
            served, group = key
            # w is None (cache miss) or not-ready. Only treat as dead if PBS
            # confirms the job is gone. If we can't confirm (query failed) or
            # PBS still lists it live, leave the forward alone.
            jid = fwd.worker.jobid.split(".")[0]
            if live is not None and jid not in live:
                dead.append(key)
            elif live is None:
                log.warning("forward GC: cache miss for %s (%s) but qstat "
                            "unavailable — skipping, not treating as dead",
                            served, fwd.worker.jobid)
            else:
                log.info("forward GC: cache miss for %s (%s) but PBS shows %s "
                         "alive — keeping forward (stale cache, not death)",
                         served, fwd.worker.jobid, jid)
        for key in dead:
            served, group = key
            fwd = self._forwards.pop(key)
            log.info("GC forward for %s (worker %s gone)", served, fwd.worker.jobid)
            await self._finalize_worker_exit(fwd.worker, "worker_gone")
            try:
                await self.ssh.cancel_forward(fwd.local_port, fwd.worker.host, fwd.worker.port)
            except Exception as e:
                log.warning("cancel_forward failed: %s", e)
        # Phase 3b: GC replica forwards the same way (PBS confirms death).
        rep_candidates = [
            (rkey, fwd) for rkey, fwd in self._replica_forwards.items()
            if (lambda w: w is None or w.state != "ready")(
                self._cache.get(self._cache_key_for(fwd)))
        ]
        if rep_candidates and live is None:
            live = await self._live_pbs_jobids()
        for rkey, fwd in rep_candidates:
            jid = rkey[0]
            if live is not None and jid not in live:
                self._replica_forwards.pop(rkey, None)
                log.info("GC replica forward for %s (worker %s gone)", fwd.served_name, fwd.worker.jobid)
                try:
                    await self.ssh.cancel_forward(fwd.local_port, fwd.worker.host, fwd.worker.port)
                except Exception as e:
                    log.warning("cancel_forward (replica) failed: %s", e)
        # GC draining forwards whose worker died.
        still_draining: list[LocalForward] = []
        for fwd in self._draining_forwards:
            w = self._cache.get(self._cache_key_for(fwd))
            if w and w.state == "ready":
                still_draining.append(fwd)
                continue
            log.info("GC draining forward for %s (worker %s gone)",
                     fwd.served_name, fwd.worker.jobid)
            try:
                await self.ssh.cancel_forward(fwd.local_port, fwd.worker.host, fwd.worker.port)
            except Exception as e:
                log.warning("cancel_forward (drain) failed: %s", e)
        self._draining_forwards = still_draining

    # -------- find or boot ------------------------------------------------

    def _ensure_lock(self, served: str) -> asyncio.Lock:
        # Master lock guards creation of per-key locks
        if served in self._ensure_locks:
            return self._ensure_locks[served]
        # This sync helper isn't async — the simple race here is fine because
        # the worst case is creating two Lock objects.
        self._ensure_locks.setdefault(served, asyncio.Lock())
        return self._ensure_locks[served]

    @staticmethod
    def _jid(w: WorkerInfo) -> str:
        return (w.jobid or "").split(".")[0]

    @property
    def worker_auth(self) -> "WorkerAuth":
        """B2a: per-job worker keys ([worker_auth]); rebuilt if the settings object changes."""
        from .workerauth import WorkerAuth, WorkerAuthSettings
        settings = getattr(self.cfg, "worker_auth", None) or WorkerAuthSettings()
        wa = self.__dict__.get("_worker_auth_rt")
        if wa is None or wa.settings is not settings:
            wa = WorkerAuth(settings)
            self.__dict__["_worker_auth_rt"] = wa
        return wa

    async def _check_cluster_worker_secret(self) -> None:
        """B2a: before a keyed launch, the cluster's copy of the worker-key secret must be the
        same secret as this gateway's (fingerprints compared; neither secret leaves its host).
        Checked at most every 10 minutes while it matches. A mismatch or an unreadable copy
        REFUSES the launch: a worker the gateway cannot authenticate to would be useless, and
        launching it unkeyed instead would leave it open while the config says keyed."""
        wa = self.worker_auth
        if not wa.cluster_check_due():
            return
        helper = f"{self.cfg.cluster_llm_gateway_home}/pbs/_backends/llmgw_worker_key.py"
        try:
            rc, out, err = await self.ssh.exec_remote(
                ["python3", helper, "fingerprint", wa.settings.cluster_secret_file], timeout=30.0)
            lines = [x.strip() for x in (out or "").splitlines() if x.strip()]
            fp = lines[-1] if rc == 0 and lines else None
            wa.note_cluster_fingerprint(fp, None if fp else f"cluster check rc={rc}: {(err or '').strip()[:160]}")
        except Exception as e:
            wa.note_cluster_fingerprint(None, f"cluster check failed: {type(e).__name__}")
        if wa.cluster_check_due():
            raise RuntimeError(f"worker key: {wa.last_error}; keyed launch refused (fix [worker_auth] or the "
                               f"cluster copy of the secret)")

    # ---- Phase 3b (v0.3.27): in-flight accounting, kept by the proxy ------
    def inflight_begin(self, fwd: "LocalForward | None") -> None:
        if fwd is None or fwd.worker is None:
            return
        jid = self._jid(fwd.worker)
        self._inflight[jid] = self._inflight.get(jid, 0) + 1

    def inflight_end(self, fwd: "LocalForward | None") -> None:
        if fwd is None or fwd.worker is None:
            return
        jid = self._jid(fwd.worker)
        n = self._inflight.get(jid, 0) - 1
        if n <= 0:
            self._inflight.pop(jid, None)
        else:
            self._inflight[jid] = n

    def routing_status(self) -> dict:
        """/health view: in-flight per worker, replica tunnels, pick counters."""
        return {
            "inflight": dict(self._inflight),
            "replica_forwards": {f"{jid}:{served}": f.local_port
                                 for (jid, served), f in self._replica_forwards.items()},
            **self.routing_stats,
        }

    async def find_candidates(self, served: str, group: str | None = None,
                              shared: set[str] | None = None) -> list[WorkerInfo]:
        """ALL ready workers for `served` within the group/shared scope, newest
        first. `find_ready` picks from this; the boot paths use `[:1]`."""
        accept = shared if shared is not None else ({group} if group else set())
        cache = await self.refresh()
        return self.select_candidates(cache, served, accept)

    def select_candidates(self, cache: dict, served: str, accept: "set[str] | None", *,
                          schedule: bool = True) -> list[WorkerInfo]:
        """The routable workers for `served` in ONE snapshot, newest first -- the selection
        rule of find_candidates without its refresh, so the read-only status view
        (portal_api.status_view) and routing can never disagree (review of a5881e8,
        finding 4). `accept`: owner groups that may serve the caller (empty/None = any).
        schedule=False never starts an identity confirmation (a page read)."""
        accept = accept or set()
        candidates = [
            w for w in cache.values()
            if w.served_model_name == served and w.state == "ready"
            and w.host and w.host != "pending"
            and (not accept or w.group in accept)
        ]
        if schedule:
            candidates = [w for w in candidates if not self._identity_unconfirmed(w)]  # v0.4.0, strict
        else:
            candidates = [w for w in candidates
                          if not (self._is_identity_worker(w) and not self._is_confirmed(w))]
        # v0.3.43/44/47: during a replacement, a draining predecessor and a successor that
        # has not been cut over get no NEW requests (local flags, or a shared marker written
        # by another gateway) - unless that leaves no ready worker at all: a live worker
        # beats a cold boot (successor died mid-drain, or predecessor died mid-boot).
        excluded = self._retiring_jids() | self._reserved_jids()
        if excluded:
            keep = [w for w in candidates if self._jid(w) not in excluded]
            if keep:
                candidates = keep
        candidates.sort(key=lambda w: w.started_at, reverse=True)
        return candidates

    async def find_ready(self, served: str, group: str | None = None,
                         shared: set[str] | None = None) -> WorkerInfo | None:
        """Return the ready worker to route to, or None.

        If `group` is given, only consider workers owned by that group. If `shared`
        is given, consider workers owned by any group label in that set (the caller's
        group plus its consented `shares_workers_with` partners — see
        `GatewayConfig.shared_worker_groups`). This enforces group-scoped routing
        while allowing explicit cross-group worker reuse; billing stays per the
        requesting group via usage.record.

        One candidate (today's normal case): that one. Several (a replica set,
        or an accidental duplicate — Phase 3b turns it into capacity instead of
        waste): least in-flight requests wins, ties go to the NEWEST worker, so a
        pre-walltime successor still takes over as soon as it is ready. A worker
        inside `replacement_lead_seconds` of its walltime is skipped while any
        other candidate exists — the successor was booted precisely because it
        is about to die.
        """
        candidates = await self.find_candidates(served, group, shared)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        pool = candidates
        keep = []
        for w in candidates:
            lead = self.replacement_lead_for(served, w.group)          # v0.5.14: per model
            if lead > 0:
                rem = self._worker_remaining_seconds(w, self._walltime_seconds_for(served, w))
                if rem is not None and rem < lead:
                    continue
            keep.append(w)
        if keep and len(keep) < len(candidates):
            self.routing_stats["walltime_skips"] += 1
            pool = keep
        # min() keeps the FIRST minimal element -> newest among equal loads.
        chosen = min(pool, key=lambda w: self._inflight.get(self._jid(w), 0))
        if chosen is not candidates[0]:
            self.routing_stats["replica_picks"] += 1
            log.debug("least-request: %s -> %s (inflight %s) over newest %s (inflight %s)",
                      served, chosen.jobid, self._inflight.get(self._jid(chosen), 0),
                      candidates[0].jobid, self._inflight.get(self._jid(candidates[0]), 0))
        return chosen

    # -------- submit-marker (cross-gateway dedup) -------------------------
    # We write a `<served>.submitting` file into the SHARED shared storage registry
    # the moment we decide to qsub. Any other gateway (or even our own
    # retried request after the SSE generator was cancelled mid-cold-boot)
    # sees the marker and waits instead of submitting a duplicate.
    #
    # Lifecycle:
    #   * claim_submit_marker(): writes our gateway_id + TTL
    #     (cold_start_max_seconds + 60s slack — long enough that a healthy
    #     boot will replace it with a real <jid>.json before expiry).
    #   * find_pending_submit(): returns the marker dict if present and
    #     not expired; auto-cleans expired markers it finds.
    #   * release_submit_marker(): deletes only if WE own it (gateway_id
    #     matches), so a slower secondary doesn't blow away a fresh marker
    #     written by the primary.
    #
    # We deliberately use a single file + rename + TTL rather than `mkdir`
    # for the lock. The small race window two gateways can occupy is
    # bounded by the SSH round-trip (~50-300 ms); the worst case is a
    # rare duplicate submit, identical to the bug we had before. The TTL
    # guarantees stale markers self-heal even if a gateway crashes.

    def _marker_path(self, served: str) -> str:
        # `*.submitting`, NOT `*.json` — keeps refresh()'s json glob clean.
        return f"{self.cfg.cluster_registry_dir}/{served}.submitting"

    # ------------------------------------------------------------------
    # Phase 2: submit LEASES (Postgres CAS) alongside the file markers.
    #   off     -> markers only (pre-Phase-2 behaviour)
    #   shadow  -> markers AUTHORITATIVE; leases taken alongside; disagreements
    #              counted + logged (this is the "run side by side" window)
    #   enforce -> leases authoritative; markers still written for a peer that
    #              is on an older mode. DB unreachable -> refuse new claims in
    #              both shadow and enforce; reading existing markers stays allowed.
    # The three public methods keep their names and signatures so call sites
    # are unchanged; only the cold-boot path learns SubmitLeaseHeld.
    # ------------------------------------------------------------------
    @property
    def lease_mode(self) -> str:
        m = getattr(self.cfg, "submit_lease_mode", "off")
        return m if getattr(self.cfg, "postgres_dsn", "") else "off"

    def _lease_stats_init(self) -> dict:
        st = getattr(self, "_lease_stats", None)
        if st is None:
            st = self._lease_stats = {"agree": 0, "disagree": 0, "acquire_ok": 0, "acquire_denied": 0,
                                      "db_errors": 0, "fallbacks": 0}
        return st

    @property
    def lease_stats(self) -> dict:
        return {"mode": self.lease_mode, **self._lease_stats_init()}

    @staticmethod
    def _lease_as_payload(lease) -> dict:
        gateway_id, _sep, claim_id = str(lease.owner).partition("#")
        return {"served_name": lease.served_name, "gateway_id": gateway_id, "claim_id": claim_id or None,
                "started_at_epoch": int(lease.acquired_at), "expires_at_epoch": int(lease.expires_at),
                "via": "lease"}

    async def find_inflight_job(self, spec: "ModelSpec", group_name: str | None) -> dict | None:
        """A PBS job already submitted for `spec` (and group) that is still queued
        or booting: the duplicate-submit guard that does NOT expire.

        The submit marker/lease is time-limited (cold_start_max + 60 s) and does not
        know its job, so a worker left queued longer than that (a project GPU cap,
        a full queue) was followed by a fresh qsub on every later request:
        lab-a's qwen3-235b piled up 16 jobs, one an hour, 2026-09-12..14,
        all waiting on the project's 4-GPU limit. PBS is the authority. A job whose
        Variable_List names this model's TOML (and, when known, this group) and
        is queued (Q/W/T) or running without a ready registry entry is a boot in
        flight. Held jobs (H) are ignored: a system hold after repeated start
        failures never runs, and counting it would block boots forever.

        Returns {"jobid", "state", "comment", "qtime"} for the oldest match, or
        None (none found, or the query failed: a transient qstat error must not
        stop boots, so the marker/lease logic stays in charge then).
        """
        # qselect for the ids, then qstat -f -F json on them. NOT `qstat -f -F json -u
        # user`: this PBS ignores -f/-F with -u and prints the plain job TABLE with
        # rc 0, so v0.3.36 never parsed a single reply and let lab-a's 64689
        # through (2026-09-14 10:15). qstat exits nonzero when a listed job ended
        # between the two calls but still prints valid JSON for the rest: trust
        # the parse, not the rc.
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc",
             "source /etc/profile.d/pbs.sh 2>/dev/null; "
             f"ids=$(/opt/pbs/bin/qselect -u {self._pbs_users_expr()} 2>/dev/null); "
             "if [ -z \"$ids\" ]; then echo '{}'; else /opt/pbs/bin/qstat -f -F json $ids 2>/dev/null; fi"],
            timeout=20.0,
        )
        if not (out or "").strip():
            log.warning("in-flight job query failed (rc=%d): %s", rc, (err or "").strip()[:200])
            return None
        try:
            jobs = (json.loads(out).get("Jobs") or {})
        except (ValueError, AttributeError) as e:
            log.warning("in-flight job query: unparseable qstat JSON (rc=%d, %s): %r", rc, e, out[:80])
            return None
        # v0.3.47: a cohost/group submit carries the group's LAUNCH TOML (toml_overrides),
        # which may be named differently from the base TOML.
        want = {os.path.basename(str(getattr(spec, "toml_path", "") or ""))} - {""}
        grp = (getattr(self.cfg, "groups", None) or {}).get(group_name) if group_name else None
        launch = (getattr(grp, "toml_overrides", None) or {}).get(spec.served_name)
        if launch:
            want.add(os.path.basename(str(launch)))
        if not want:
            return None
        ready = None
        found = []
        for jid, j in jobs.items():
            state = str(j.get("job_state") or "")
            if state not in ("Q", "W", "T", "R"):
                continue
            vl = j.get("Variable_List") or {}
            if not isinstance(vl, dict):
                continue
            tomls = self._variable_list_tomls(vl)
            if not want.intersection(tomls):
                continue
            if (vl.get("WORKER_GROUP") or None) != (group_name or None):
                continue
            short = jid.split(".")[0]
            if state == "R":
                if ready is None:
                    try:
                        cache = await self.refresh()
                        ready = {(w.jobid.split(".")[0], w.served_model_name)
                                 for w in cache.values() if w.state == "ready"}
                    except Exception:
                        ready = set()
                # v0.3.46: per (job, model). A cohost job whose OTHER model is ready
                # while this one still loads is a boot in flight for this model.
                if (short, spec.served_name) in ready:
                    continue            # live and ready: find_ready's business, not a boot
            found.append({"jobid": jid, "state": state, "comment": str(j.get("comment") or ""),
                          "qtime": str(j.get("qtime") or "")})
        if not found:
            return None
        found.sort(key=lambda f: f["jobid"].split(".")[0].zfill(12))
        return found[0]

    @staticmethod
    def _variable_list_tomls(vl: dict) -> list[str]:
        """Model TOML basenames a worker job was submitted with. worker.pbs jobs carry
        MODEL_TOML (one path; comma-split kept for old submits); cohost worker_multi.pbs
        jobs carry MODEL_TOMLS, colon-separated (worker_submit.sh). v0.3.44: the guard
        read MODEL_TOML only, so a queued cohost job was invisible to it."""
        out: list[str] = []
        for key, sep in (("MODEL_TOML", ","), ("MODEL_TOMLS", ":")):
            for t in str(vl.get(key) or "").split(sep):
                if t.strip():
                    out.append(os.path.basename(t.strip()))
        return out

    @staticmethod
    def _spec_shape(spec: "ModelSpec") -> tuple[int, int, int]:
        """(nodes, gpus_per_node, ncpus) from the model TOML; defaults if unreadable."""
        try:
            import tomllib
            pbs = tomllib.load(open(spec.toml_path, "rb")).get("pbs", {})
            return (int(pbs.get("nodes", 1) or 1), int(pbs.get("gpus_per_node", 8) or 8), int(pbs.get("ncpus", 96) or 96))
        except Exception:
            return (1, 8, 96)

    @staticmethod
    def _kib(value) -> int:
        """PBS/TOML memory -> whole KiB, exactly. PBS units are binary ('kb' = KiB). A bare
        number is GB, as worker_submit.sh treats it; a bare 'b' suffix is bytes.
        v0.3.47: GB were truncated separately before subtracting, which could admit a
        node up to 1 GiB short."""
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?)(b?)\s*$", str(value if value is not None else "").lower())
        if not m:
            return 0
        n = float(m.group(1))
        unit, b = m.group(2), m.group(3)
        if not unit:
            return int(n // 1024) if b else int(n * 1024 ** 2)
        return int(n * {"k": 1, "m": 1024, "g": 1024 ** 2, "t": 1024 ** 3}[unit])

    def _job_shape(self, spec: "ModelSpec", group: "GroupSpec | None") -> tuple[int, int, int, int]:
        """(nodes, gpus_per_node, ncpus, mem_kib); see _job_shape_info."""
        i = self._job_shape_info(spec, group)
        return (i["nodes"], i["gpus_per_node"], i["ncpus"], i["mem_kib"])

    def _job_shape_info(self, spec: "ModelSpec", group: "GroupSpec | None") -> dict:
        """The job ONE submit for `spec` creates, mirroring worker_submit.sh: each model's
        launch TOML (the group's toml_overrides win), and for a cohost job gpus = max,
        ncpus and mem = sum, one node. `exact` is False when a launch TOML could not be
        read and a default stood in (v0.3.59: such a shape is not evidence).
        v0.3.46: admission read the base TOML of one model and ignored memory, so a
        4-model course-101 job (36 cores, 304 GB) passed on a node with 12 cores free."""
        import tomllib
        specs = self._submit_specs(spec, group)
        overrides = dict(getattr(group, "toml_overrides", None) or {})
        files, unreadable = {}, []

        def pbs_of(s):
            path = overrides.get(s.served_name) or getattr(s, "toml_path", None)
            files[s.served_name] = str(path) if path else None
            try:
                return tomllib.load(open(path, "rb")).get("pbs", {}) or {}
            except Exception:
                unreadable.append(str(path))
                return None

        models = [s.served_name for s in specs]
        if len(specs) == 1:
            pbs = pbs_of(specs[0])
            if pbs is None:
                nodes, g, c, mem = 1, 8, 96, 0
            else:
                nodes, g, c, mem = (int(pbs.get("nodes", 1) or 1), int(pbs.get("gpus_per_node", 8) or 8),
                                    int(pbs.get("ncpus", 96) or 96), self._kib(pbs.get("mem", 0)))
        else:
            nodes, g, c, mem = 1, 0, 0, 0
            for s in specs:
                pbs = pbs_of(s) or {}
                g = max(g, int(pbs.get("gpus_per_node", 1) or 1))
                c += int(pbs.get("ncpus", 12) or 12)
                mem += self._kib(pbs.get("mem", "100gb") or "100gb")
        return {"nodes": nodes, "gpus_per_node": g, "ncpus": c, "mem_kib": mem, "models": models,
                "cohost": len(specs) > 1, "files": files, "exact": not unreadable, "unreadable": unreadable}

    def _toml_pbs(self, spec: "ModelSpec") -> dict:
        """[pbs] of the model's own TOML: the project and queue a submit with no
        group uses (worker_submit.sh without --project)."""
        import tomllib
        try:
            return tomllib.load(open(spec.toml_path, "rb")).get("pbs", {}) or {}
        except Exception:
            return {}

    @staticmethod
    def _parse_project_caps(qstat_bf: str) -> dict[str, int]:
        """`max_run_res.ngpus = [p:<project>=N]` lines of `qstat -Bf` -> {project: N}."""
        caps: dict[str, int] = {}
        for m in re.finditer(r"max_run_res\.ngpus\s*=\s*\[p:([^=\]]+)=(\d+)\]", qstat_bf or ""):
            caps[m.group(1).strip()] = int(m.group(2))
        return caps

    @staticmethod
    def _as_count(v) -> int | None:
        """A PBS resource count: a non-negative int (or its digits as a string), else None.
        Never coerced to 0 (v0.3.59 review: "not-an-int" GPUs counted as 0 in use)."""
        if isinstance(v, bool):
            return None
        if isinstance(v, int):
            return v if v >= 0 else None
        if isinstance(v, str) and v.strip().isdigit():
            return int(v.strip())
        return None

    @staticmethod
    def _kib_checked(value) -> int | None:
        """_kib, but None for a value that is present and does not parse."""
        if re.match(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?)(b?)\s*$", str(value).lower()) is None:
            return None
        return WorkerRegistry._kib(value)

    @staticmethod
    def _gpus_in_use_checked(jd: dict) -> tuple[dict[str, int], set[str], bool]:
        """(GPUs in use per project, projects whose count is uncertain, every project uncertain).
        Running jobs only. An absent ngpus is 0 (a CPU job); a present one that is not a
        count makes its project uncertain; a job entry that is not a mapping, or a running
        job whose project is not text, makes every project uncertain."""
        used: dict[str, int] = {}
        bad: set[str] = set()
        all_bad = False
        for j in (jd.get("Jobs") or {}).values():
            if not isinstance(j, dict):
                all_bad = True
                continue
            if j.get("job_state") != "R":
                continue
            proj = j.get("project")
            if proj is None:
                proj = ""
            elif not isinstance(proj, str):
                all_bad = True
                continue
            rl = j.get("Resource_List", {})
            if not isinstance(rl, dict):
                bad.add(proj)
                continue
            n = WorkerRegistry._as_count(rl.get("ngpus", 0))
            if n is None:
                bad.add(proj)
                continue
            used[proj] = used.get(proj, 0) + n
        return used, bad, all_bad

    @staticmethod
    def _gpus_in_use_by_project(jobs_json: str) -> dict[str, int]:
        try:
            jd = json.loads(jobs_json or "{}")
        except ValueError:
            return {}
        return WorkerRegistry._gpus_in_use_checked(jd if isinstance(jd, dict) else {})[0]

    @staticmethod
    def _free_nodes_checked(nodes: dict, queue: str | None, need_g: int, need_c: int,
                            need_mem_kib: int = 0) -> tuple[list[tuple[str, int]], list[str]]:
        """(free nodes in `queue` that can hold one chunk, freest first; nodes that are
        state=free in the queue but whose resources could not be read). An unreadable
        node is reported, never silently dropped (v0.3.59 review: a non-numeric ngpus
        on the only eligible node read as "no free node"). Absent assigned values are 0."""
        out, invalid = [], []
        for name, nd in nodes.items():
            if not isinstance(nd, dict):
                invalid.append(str(name))
                continue
            if str(nd.get("state", "")).strip() != "free":
                continue
            av, asg = nd.get("resources_available", {}), nd.get("resources_assigned", {})
            if not isinstance(av, dict) or not isinstance(asg, dict):
                invalid.append(name)
                continue
            qlist = str(av.get("Qlist") or "")
            if queue and qlist and queue not in qlist.split(","):
                continue
            ga, gs = WorkerRegistry._as_count(av.get("ngpus", 0)), WorkerRegistry._as_count(asg.get("ngpus", 0))
            ca, cs = WorkerRegistry._as_count(av.get("ncpus", 0)), WorkerRegistry._as_count(asg.get("ncpus", 0))
            if None in (ga, gs, ca, cs):
                invalid.append(name)
                continue
            fg, fc = ga - gs, ca - cs
            if fg < need_g or fc < need_c:
                continue
            if need_mem_kib and av.get("mem") is not None:
                ma = WorkerRegistry._kib_checked(av.get("mem"))
                ms = WorkerRegistry._kib_checked(asg.get("mem")) if asg.get("mem") is not None else 0
                if ma is None or ms is None:
                    invalid.append(name)
                    continue
                if ma - ms < need_mem_kib:
                    continue
            out.append((name, fg))
        return sorted(out, key=lambda t: -t[1]), invalid

    @staticmethod
    def _free_nodes(pbsnodes_json: str, queue: str | None, need_g: int, need_c: int,
                    need_mem_kib: int = 0) -> list[tuple[str, int]]:
        """Free nodes in `queue` (Qlist) that can hold one chunk of the shape, freest first."""
        try:
            nodes = json.loads(pbsnodes_json or "{}").get("nodes") or {}
        except (ValueError, AttributeError):
            return []
        return WorkerRegistry._free_nodes_checked(nodes if isinstance(nodes, dict) else {},
                                                  queue, need_g, need_c, need_mem_kib)[0]

    async def pbs_capacity(self, spec: "ModelSpec", group: "GroupSpec | None") -> dict:
        """Would a submit for `spec` START now? Three unprivileged, read-only PBS reads
        (verified 2026-09-15): `qstat -Bf` for per-project GPU caps, `qstat -f -F json` for
        GPUs in use per project, `pbsnodes -a -F json` for free GPUs per node in the queue.

        v0.3.59: three-valued. Each check is allowed, refused or unknown, and so is the
        whole ("decision"; "ok" is True / False / None). A read that failed, returned
        nothing or did not parse makes the checks that need it UNKNOWN: never a refusal,
        never verified capacity. (Before, empty output returned ok=True, an unparseable
        job list counted 0 GPUs in use -- "within cap" -- and an unparseable node list
        read as "no free node".) Returns {decision, ok, reason, detail, checks, facts,
        sources}; reason/detail are the first refused check's, else the first unknown's.
        """
        # the group the submit is made for (default group when None; _submit_inner's rule),
        # so every consumer -- preflight, admission, the replacement guard -- evaluates
        # the project and queue the job will actually use (v0.3.59 review)
        group = self.submit_group(group)
        shape = self._job_shape_info(spec, group)
        nodes_n, need_g, need_c, need_mem_kib = (shape["nodes"], shape["gpus_per_node"],
                                                 shape["ncpus"], shape["mem_kib"])
        tp = self._toml_pbs(spec) if group is None else {}
        project = (getattr(group, "pbs_project", None) if group is not None else tp.get("project")) or ""
        queue = (group.effective_queue(spec.served_name) if group is not None else tp.get("queue")) or None
        pre = "source /etc/profile.d/pbs.sh 2>/dev/null; "
        sources: dict = {}

        async def read(name, cmd, timeout):
            at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                rc, out, _ = await self.ssh.exec_remote(["bash", "-lc", pre + cmd + " 2>/dev/null"], timeout=timeout)
            except Exception as e:                    # an SSH failure is a failed read, not a crash
                rc, out = -1, ""
                sources[name] = {"ok": False, "at": at, "error": repr(e)[:200]}
                return rc, out
            sources[name] = {"ok": rc == 0 and bool((out or "").strip()), "at": at,
                             "error": None if rc == 0 and (out or "").strip() else
                             (f"rc={rc}" if rc != 0 else "empty output")}
            return rc, out or ""

        _, bf = await read("qstat_Bf", "/opt/pbs/bin/qstat -Bf", 20.0)
        _, jobs = await read("qstat_jobs", "/opt/pbs/bin/qstat -f -F json", 25.0)
        _, pn = await read("pbsnodes", "/opt/pbs/bin/pbsnodes -a -F json", 20.0)

        # parse, and say so when a read that "succeeded" is not what it should be
        caps = None
        if sources["qstat_Bf"]["ok"]:
            if re.search(r"^\s*Server\b", bf, re.M):
                caps = self._parse_project_caps(bf)
            else:
                sources["qstat_Bf"].update(ok=False, error="no Server block in qstat -Bf output")
        used, uncertain, all_uncertain = None, set(), False
        if sources["qstat_jobs"]["ok"]:
            try:
                jd = json.loads(jobs)
                if not isinstance(jd, dict) or not isinstance(jd.get("Jobs", {}), dict):
                    raise ValueError("not a job document")
                used, uncertain, all_uncertain = self._gpus_in_use_checked(jd)
            except ValueError as e:
                sources["qstat_jobs"].update(ok=False, error=f"unparseable: {e}"[:200])
        free, invalid_nodes = None, []
        if sources["pbsnodes"]["ok"]:
            try:
                nd = json.loads(pn).get("nodes")
                if not isinstance(nd, dict) or not nd:
                    raise ValueError("no nodes in pbsnodes output")
                free, invalid_nodes = self._free_nodes_checked(nd, queue, need_g, need_c, need_mem_kib)
            except (ValueError, AttributeError) as e:
                sources["pbsnodes"].update(ok=False, error=f"unparseable: {e}"[:200])
        # v0.3.60: the launcher (worker_submit.sh) runs a single-model 1 x 8-GPU job as
        # 2 x 4 (half the cores and memory per chunk) when no whole node is free but two
        # half-free nodes are. Admission evaluates the same alternative and chooses the
        # launch shape; _submit_inner passes it to the launcher (--force-split /
        # --no-split), so what admission allowed is exactly what is submitted.
        split_eligible = (not shape["cohost"]) and nodes_n == 1 and need_g == 8 \
            and not getattr(group, "uses_identity", False) \
            and getattr(spec, "split_launch", True)                  # v0.4.0 identity; v0.9.2 per model
        launch_shape, split_free, split_invalid = None, None, []
        if free is not None and shape["exact"]:
            if len(free) >= nodes_n:
                launch_shape = "single"
            elif split_eligible:
                s_c = need_c // 2
                s_mem = (need_mem_kib // 1024 ** 2 // 2) * 1024 ** 2          # worker_submit: integer GB / 2
                split_free, split_invalid = self._free_nodes_checked(nd, queue, 4, s_c, s_mem)
                if len(split_free) >= 2:
                    launch_shape = "split"
        if uncertain or all_uncertain:
            sources["qstat_jobs"]["invalid"] = "every project" if all_uncertain else sorted(uncertain)
        if invalid_nodes:
            sources["pbsnodes"]["invalid"] = invalid_nodes[:20]

        checks = []
        want = nodes_n * need_g
        if not shape["exact"]:
            checks.append({"check": "shape", "result": "unknown",
                           "detail": f"launch TOML unreadable ({', '.join(shape['unreadable'])}); job shape unknown"})
        # project cap
        if caps is None:
            checks.append({"check": "project_cap", "result": "unknown",
                           "detail": f"per-project GPU caps unknown: qstat -Bf {sources['qstat_Bf']['error']}"})
        elif project not in caps:
            checks.append({"check": "project_cap", "result": "allowed",
                           "detail": f"no per-project GPU cap on the server for {project or '(no project)'}"})
        elif used is None or not shape["exact"] or all_uncertain or project in uncertain:
            why = (f"GPUs in use unknown: qstat -f -F json {sources['qstat_jobs']['error']}" if used is None
                   else "job shape unknown" if not shape["exact"]
                   else "a running job's GPU count could not be read")
            checks.append({"check": "project_cap", "result": "unknown", "detail": f"project {project} cap {caps[project]}; {why}"})
        elif used.get(project, 0) + want > caps[project]:
            checks.append({"check": "project_cap", "result": "refused",
                           "detail": f"project {project} has {used.get(project, 0)}/{caps[project]} GPUs in use; a "
                                     f"{want}-GPU worker for {spec.served_name} would queue, not start"})
        else:
            checks.append({"check": "project_cap", "result": "allowed",
                           "detail": f"project {project} has {used.get(project, 0)}/{caps[project]} GPUs in use; "
                                     f"{want} more fit"})
        # a free node
        mem_txt = f", {need_mem_kib / 1024 ** 2:g} GB" if need_mem_kib else ""
        if free is None or not shape["exact"]:
            why = (f"pbsnodes {sources['pbsnodes']['error']}" if free is None else "job shape unknown")
            checks.append({"check": "no_node", "result": "unknown", "detail": f"free nodes unknown: {why}"})
        elif launch_shape == "split":
            checks.append({"check": "no_node", "result": "allowed",
                           "detail": f"no whole node in {queue or 'default'} for {need_g} GPUs; the launcher's 2 x 4 "
                                     f"split fits ({len(split_free)} half-free node(s), 2 needed)"})
        elif len(free) < nodes_n and (invalid_nodes or split_invalid):
            checks.append({"check": "no_node", "result": "unknown",
                           "detail": f"{len(free)} suitable node(s) of {nodes_n} needed; {len(invalid_nodes)} free "
                                     f"node(s) in the queue have unreadable resources ({', '.join(invalid_nodes[:5])})"})
        elif len(free) < nodes_n:
            split_txt = (f"; the 2 x 4 split does not fit either ({len(split_free or [])} half-free node(s), 2 needed)"
                         if split_eligible else "")
            checks.append({"check": "no_node", "result": "refused",
                           "detail": f"no free node in queue {queue or 'default'} with {need_g} GPUs, {need_c} cores"
                                     f"{mem_txt} for {spec.served_name} ({len(free)} suitable, {nodes_n} needed)"
                                     f"{split_txt}"})
        else:
            checks.append({"check": "no_node", "result": "allowed",
                           "detail": f"{len(free)} suitable node(s) in {queue or 'default'} for {nodes_n} needed"})

        decision = ("refused" if any(c["result"] == "refused" for c in checks) else
                    "unknown" if any(c["result"] == "unknown" for c in checks) else "allowed")
        first = next((c for c in checks if c["result"] == decision), None) if decision != "allowed" else None
        return {
            "decision": decision, "ok": {"allowed": True, "refused": False, "unknown": None}[decision],
            "reason": (first["check"] if decision == "refused" else
                       ("shape_unknown" if first["check"] == "shape" else "query_failed")) if first else None,
            "detail": first["detail"] if first else "; ".join(c["detail"] for c in checks),
            "checks": checks,
            "facts": {"shape": {k: shape[k] for k in ("nodes", "gpus_per_node", "ncpus", "models", "cohost", "files", "exact")}
                      | {"mem_gb": round(need_mem_kib / 1024 ** 2, 1)},
                      "project": project or None, "queue": queue,
                      "project_gpu_cap": (caps or {}).get(project) if caps is not None else None,
                      "project_gpus_in_use": used.get(project, 0) if used is not None else None,
                      "suitable_nodes": [{"node": n, "free_gpus": g} for n, g in free] if free is not None else None,
                      "nodes_needed": nodes_n,
                      "split_eligible": split_eligible, "launch_shape": launch_shape,
                      "split_suitable_nodes": ([{"node": n, "free_gpus": g} for n, g in split_free]
                                               if split_free is not None else None),
                      "node_constraints": {"state": "free", "queue_in_Qlist": queue, "free_gpus_per_node": need_g,
                                           "free_cpus_per_node": need_c, "free_mem_gb_per_node": round(need_mem_kib / 1024 ** 2, 1)}},
            "sources": sources,
        }

    async def _live_workers_for(self, served: str, group: "GroupSpec | None") -> int:
        return self._live_count(await self.refresh(), served, group)

    # v0.3.59 (owner decision 2026-09-28): an UNKNOWN verdict -- a PBS read or the
    # registry could not be verified -- is neither a refusal nor verified capacity. The
    # submit goes ahead in every mode and is counted under admission_stats["unknown"];
    # a boot that then queues is cancelled by the start deadline (boot_start_deadline_seconds).
    ADMISSION_UNKNOWN_POLICY = "submit"

    def _live_count(self, workers: dict, served: str, group: "GroupSpec | None") -> int:
        accept = self._accept_groups(group.name) if group is not None else None
        return sum(1 for w in workers.values()
                   if w.served_model_name == served and w.state in self._LIVE_STATES
                   and (accept is None or not w.group or w.group in accept))

    async def admission_verdict(self, spec: "ModelSpec", group: "GroupSpec | None",
                                reason: str = "request", *, read_only: bool = False) -> dict:
        """The admission decision for ONE submit of `spec` on behalf of `group`: the
        per-model ceiling (from the registry) and pbs_capacity's checks, each allowed /
        refused / unknown, and the overall decision (refused > unknown > allowed). The
        submit path (_admission_check) and the preflight endpoint both use it, so the
        preflight answers what a submit would be told. Never counts, never submits.
        A failed read never escapes as an exception: it is an unknown check, and the
        independent checks are still evaluated so a verified refusal can win.
        read_only=True (the preflight) reads the registry without refresh()'s side
        effects (registry_view). v0.3.41: the ceiling is skipped for
        reason="replacement" (a pre-walltime successor runs beside its predecessor)."""
        served = spec.served_name
        group = self.submit_group(group)            # the group the submit is made for
        checks, registry_src = [], None
        if reason == "replacement":
            checks.append({"check": "max_workers", "result": "skipped",
                           "detail": "pre-walltime successor: runs beside its predecessor by design"})
        else:
            limit = int(getattr(group, "max_workers_per_model", 1) or 1) if group is not None else 1
            workers, registry_src = await self.registry_view(read_only=read_only)
            if workers is None:
                last = registry_src.pop("last_known", None)
                known = (f"; last known {self._live_count(last, served, group)} live worker(s) (limit {limit})"
                         if last else "")
                checks.append({"check": "max_workers", "result": "unknown",
                               "detail": f"registry not read: {registry_src.get('error') or 'unavailable'}{known}"})
            elif self._relevant_issues(registry_src, served, group) \
                    and not self._ceiling_met_despite(registry_src, workers, served, group, limit):
                # an incomplete read that may touch this model: not verified evidence
                rel = self._relevant_issues(registry_src, served, group)
                why = rel[0].get("detail") or "incomplete read"
                checks.append({"check": "max_workers", "result": "unknown",
                               "detail": (f"registry read incomplete for {served}: {why} "
                                          f"({registry_src.get('issues_total', 0)} issue(s) in the read); last known "
                                          f"{self._live_count(workers, served, group)} live worker(s) (limit {limit})")})
            else:
                live = self._live_count(workers, served, group)
                if live >= limit:
                    checks.append({"check": "max_workers", "result": "refused",
                                   "detail": f"{live} live worker(s) for {served} already (limit {limit} for group "
                                             f"{getattr(group, 'name', '-')}); not submitting another"})
                else:
                    checks.append({"check": "max_workers", "result": "allowed",
                                   "detail": f"{live} live worker(s) for {served} (limit {limit})"})
        try:
            cap = await self.pbs_capacity(spec, group)
        except Exception as e:                       # CancelledError propagates (not an Exception)
            cap = {"decision": "unknown", "checks": [{"check": "capacity", "result": "unknown",
                                                      "detail": f"capacity evaluation failed: {e!r}"[:200]}],
                   "facts": None, "sources": {}}
        cap_decision = cap.get("decision") or ("allowed" if cap.get("ok") else "refused")
        checks += cap.get("checks") or [{"check": cap.get("reason") or "capacity", "result": cap_decision,
                                         "detail": cap.get("detail", "")}]
        results = [c["result"] for c in checks]
        decision = "refused" if "refused" in results else "unknown" if "unknown" in results else "allowed"
        sources = dict(cap.get("sources") or {})
        if registry_src is not None:
            registry_src.pop("affected_issues", None)   # decision input only; `issues` is the display list
            sources["registry"] = registry_src
        return {"model": served, "group": getattr(group, "name", None), "decision": decision,
                "checks": checks, "facts": cap.get("facts"), "sources": sources}

    def _relevant_issues(self, registry_src: dict, served: str, group) -> list:
        """The registry issues that may change THIS group's count for `served`: any issue
        about the model (or every model); an issue raised by one group's registration only
        where that group's workers count toward this group (review of fb36069, finding 4)."""
        accept = self._accept_groups(group.name) if group is not None else None
        out = []
        for i in registry_src.get("affected_issues") or []:
            if (i.get("served") or "*") not in (served, "*"):
                continue
            g = i.get("group")
            if g and accept is not None and g not in accept:
                continue
            out.append(i)
        return out

    def _ceiling_met_despite(self, registry_src, workers, served, group, limit) -> bool:
        """Confirmed workers already meet the ceiling and every relevant issue could only ADD
        workers: the refusal stands (uncertainty never turns a known 'full' into 'go')."""
        rel = self._relevant_issues(registry_src, served, group)
        return bool(rel) and all(i.get("additive") for i in rel) and self._live_count(workers, served, group) >= limit

    def admission_opted_out(self, group) -> bool:
        """v0.3.60: the group is listed in [gateway] admission_opt_out_groups."""
        name = group if isinstance(group, str) else getattr(group, "name", None)
        return bool(name) and name in set(getattr(self.cfg, "admission_opt_out_groups", ()) or ())

    def unknown_backstop(self) -> str:
        d = self.start_deadline_seconds()
        return (f"a boot still queued after {d} s is cancelled (best effort: a background sweep on the "
                f"active gateway, confirmed with PBS; see admission.boot_deadline)" if d else
                "none: boot_start_deadline_seconds = 0, a queued boot is not cancelled")

    async def _admission_check(self, spec: "ModelSpec", group: "GroupSpec | None",
                               reason: str = "request") -> dict | None:
        """v0.3.40: refuse (enforce) or log (warn) a submit that would queue or duplicate.
        v0.3.59: from admission_verdict; an unknown verdict submits and is counted.
        v0.3.60: returns the verdict (None in off mode) so the submit can use the launch
        shape admission chose."""
        mode = str(getattr(self.cfg, "admission_control", "warn") or "warn")
        if mode == "off":
            return None
        v = await self.admission_verdict(spec, group, reason)
        if v["decision"] == "allowed":
            return v
        served, gname = spec.served_name, getattr(group, "name", "-")
        first = next(c for c in v["checks"] if c["result"] == v["decision"])
        key = f"{gname}:{served}:{first['check']}"
        if v["decision"] == "unknown":
            self.admission_stats["unknown"][key] = self.admission_stats["unknown"].get(key, 0) + 1
            log.warning("admission unknown (%s): %s -- submitting (unknown is not a refusal; backstop: %s)",
                        first["check"], first["detail"], self.unknown_backstop())
            return v
        if mode == "enforce" and self.admission_opted_out(group):
            # v0.3.60 per-group opt-out: logged and counted as in warn, never refused
            self.admission_stats["would_refuse"][key] = self.admission_stats["would_refuse"].get(key, 0) + 1
            log.warning("admission would refuse (%s) but group %s is opted out of enforcement: %s",
                        first["check"], gname, first["detail"])
            return v
        if mode == "enforce":
            self.admission_stats["refusals"][key] = self.admission_stats["refusals"].get(key, 0) + 1
            log.warning("admission refused (%s): %s", first["check"], first["detail"])
            raise RuntimeError(f"not submitting a worker for {served}: {first['detail']}")
        self.admission_stats["would_refuse"][key] = self.admission_stats["would_refuse"].get(key, 0) + 1
        log.warning("admission (warn mode) would refuse (%s): %s", first["check"], first["detail"])
        return v

    def admission_status(self) -> dict:
        return {"mode": str(getattr(self.cfg, "admission_control", "warn")),
                "start_deadline_seconds": self.start_deadline_seconds(),
                "unknown_policy": self.ADMISSION_UNKNOWN_POLICY,
                "unknown_backstop": self.unknown_backstop(),
                "opt_out_groups": list(getattr(self.cfg, "admission_opt_out_groups", ()) or ()),
                "boot_deadline": {"seconds": self.start_deadline_seconds(),
                                  "last_sweep": self.boot_deadline_state["last_sweep"],
                                  "cancel_failures": dict(self.boot_deadline_state["cancel_failures"]),
                                  "cancel_failures_total": self.boot_deadline_state["cancel_failures_total"]},
                **self.admission_stats}

    def snapshot_age(self) -> float | None:
        """Seconds since the registry snapshot was last refreshed (None = never)."""
        return round(time.monotonic() - self._cache_at, 1) if self._cache_at else None

    def duplicates_status(self) -> list[dict]:
        """(group, model) pairs with more live workers than the group allows, from
        the LAST registry snapshot. Never refreshes: /health calls this, and a
        refresh is an SSH round-trip that waits behind _cache_lock while another
        scrape is stuck on an unresponsive head (2026-09-26: /health outlived the
        watchdog's 15 s probe -> 5 restarts in 14 min; the standby promoted).
        The snapshot's age is on /health as cluster.registry_snapshot_age_s."""
        out = []
        cache = self._cache or {}
        for g in self.cfg.groups.values():
            accept = self._accept_groups(g.name)
            limit = int(getattr(g, "max_workers_per_model", 1) or 1)
            for served in g.models:
                # ready only: a booting successor beside its predecessor is a replacement, not a duplicate
                live = [w.jobid.split(".")[0] for w in cache.values()
                        if w.served_model_name == served and w.state == "ready"
                        and (accept is None or not w.group or w.group in accept)]
                if len(live) > limit:
                    out.append({"group": g.name, "model": served, "live": sorted(live), "allowed": limit})
        return out

    async def pbs_job_status(self, jobid: str) -> dict | None:
        """State of one PBS job (running or finished), or None when unknown / query failed."""
        short = str(jobid).split(".")[0]
        if not short:
            return None
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc",
             "source /etc/profile.d/pbs.sh 2>/dev/null; "
             f"/opt/pbs/bin/qstat -x -f -F json {shlex.quote(short)} 2>/dev/null"],
            timeout=20.0,
        )
        try:
            doc = json.loads(out or "{}")
            jobs = doc.get("Jobs") or {}
        except (ValueError, AttributeError):
            return None
        for jid, j in jobs.items():
            if jid.split(".")[0] != short:
                continue
            est = j.get("estimated") or {}
            return {"jobid": jid, "state": str(j.get("job_state") or ""),
                    "comment": str(j.get("comment") or ""),
                    "exec_vnode": str(j.get("exec_vnode") or est.get("exec_vnode") or ""),
                    "run_count": j.get("run_count"),
                    # v0.3.60: time in the queue by PBS's own clock -- independent of which
                    # process or request submitted or adopted the job
                    "queued_s": self._queued_seconds(j, doc)}
        return None

    @staticmethod
    def _pbs_epoch(value) -> float | None:
        """A PBS time ("Mon Sep 28 16:40:04 2026", server-local; the gateway hosts share
        its time zone) as an epoch, or None."""
        try:
            return time.mktime(time.strptime(str(value).strip(), "%a %b %d %H:%M:%S %Y"))
        except (TypeError, ValueError, OverflowError):
            return None

    @classmethod
    def _queued_seconds(cls, job: dict, doc: dict) -> float | None:
        """Seconds since the job was queued: PBS's snapshot timestamp minus its qtime."""
        qt = cls._pbs_epoch(job.get("qtime"))
        now = doc.get("timestamp")
        if qt is None or not isinstance(now, (int, float)):
            return None
        return max(0.0, float(now) - qt)

    @staticmethod
    def _start_failure(status: dict | None) -> str | None:
        """Why a job we are still waiting on will never become ready, or None.

        v0.3.39: on 2026-09-13 a crash-reboot task kept polling find_ready for a
        job PBS had held ("too many failed attempts to run", exit -3 x21) and then
        deleted, blocking every further reboot until the 3600 s cold-start ceiling.
        """
        if not status:
            return None
        st, comment = status["state"], status["comment"]
        if st in ("F", "X"):
            return f"PBS job {status['jobid']} ended (state {st}) before the worker was ready: {comment or 'no comment'}"
        if st == "H" and "failed attempts" in comment.lower():
            return f"PBS job {status['jobid']} is held by PBS: {comment}"
        return None

    def _note_bad_node(self, status: dict | None) -> str | None:
        node = ""
        if status:
            m = re.search(r"\(([^:()]+)", status.get("exec_vnode") or "")
            node = m.group(1).strip() if m else ""
        if node:
            self._bad_nodes[node] = time.monotonic()
            log.warning("start failure recorded on node %s; the next submit within an hour avoids it", node)
        return node or None

    async def _check_boot_alive(self, served: str, jobid: str | None, since: float | None = None) -> None:
        """Raise RuntimeError when the job we poll for is dead, held, or (v0.3.40) still
        queued past boot_start_deadline_seconds — in which case it is qdel'd first: the
        caller has timed out anyway, and a queued worker is worse than none."""
        if not jobid:
            return
        status = await self.pbs_job_status(jobid)
        reason = self._start_failure(status)
        if reason:
            self._note_bad_node(status)
            log.error("ensure_ready(%s): %s", served, reason)
            raise RuntimeError(f"worker for {served} failed to start: {reason}")
        deadline = self.start_deadline_seconds()
        if status and status["state"] == "Q" and deadline > 0:
            # v0.3.60: a job this request adopted (since=None) is timed by PBS's qtime
            age = (time.monotonic() - since) if since is not None else status.get("queued_s")
            if age is not None and age > deadline:
                short = status["jobid"].split(".")[0]
                confirmed, why = await self._cancel_queued_boot(short, served, age, status["comment"])
                if confirmed:
                    raise RuntimeError(f"worker for {served} did not start within {deadline}s (PBS job {short} stayed "
                                       f"queued: {status['comment'] or 'no comment'}); the job was cancelled")
                raise RuntimeError(f"worker for {served} did not start within {deadline}s (PBS job {short} stayed "
                                   f"queued); cancelling it was NOT confirmed ({why}); the background sweep retries")

    async def _cancel_queued_boot(self, short: str, served: str, age: float, comment: str = "") -> tuple[bool, str]:
        """qdel a gateway boot that stayed queued past the deadline, and count it only once
        PBS confirms the job left the queue (v0.3.60 review: a failed qdel was counted and
        reported as a cancellation). An unconfirmed cancel is kept for the sweep to retry."""
        await self.job_control.require()
        err = ""
        try:
            rec = await self._identity_for_job(short)           # v0.4.0; None = admin job
        except Exception as ex:
            rec, err = None, f"submit identity unknown: {ex}"[:160]
        if rec is not None:
            rc, msg = await self._identity_qdel(rec)
            err = "" if rc == 0 else f"qdel rc={rc} {msg[:120]}"
        elif not err:
            try:
                rc, out, e = await self._job_exec(self.ssh,
                    ["bash", "-lc", f"source /etc/profile.d/pbs.sh 2>/dev/null; /opt/pbs/bin/qdel {shlex.quote(short)} 2>&1"],
                    timeout=20.0)
                err = "" if rc == 0 else f"qdel rc={rc} {(out or e or '').strip()[:120]}"
            except ControlUnavailable:
                raise
            except Exception as ex:
                err = f"qdel raised {ex!r}"[:160]
        try:
            after = await self.pbs_job_status(short)
        except Exception as ex:
            after, err = None, (err + f"; status raised {ex!r}")[:200]
        confirmed = after is not None and after.get("state") not in ("Q", "H", "W", "T", "S")
        fails = self.boot_deadline_state["cancel_failures"]
        if confirmed:
            fails.pop(short, None)
            self.admission_stats["start_deadline_kills"] += 1
            log.error("boot deadline: PBS job %s (%s) queued %.0fs > %ds (%s); cancelled (confirmed state %s)",
                      short, served, age, self.start_deadline_seconds(), comment or "no comment", after.get("state"))
            return True, f"state {after.get('state')}"
        why = err or (f"still {after.get('state')} after qdel" if after else "status unreadable after qdel")
        f = fails.setdefault(short, {"served": served, "attempts": 0})
        f.update(attempts=f["attempts"] + 1, last_error=why[:200], queued_s=round(age),
                 at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.boot_deadline_state["cancel_failures_total"] += 1
        log.error("boot deadline: cancelling PBS job %s (%s) NOT confirmed: %s", short, served, why)
        return False, why

    async def _sweep_queued_boots(self) -> dict:
        """v0.3.60: enforce the queued-boot deadline for EVERY queued job the gateway
        submitted -- by any request, a replacement, a crash-reboot, the peer gateway or a
        previous process -- independent of whether anything is still polling it. Jobs are
        recognised by the LLMGW_SUBMITTED_BY marker in their Variable_List; a job without
        it (a manual worker_submit.sh, a benchmark, a download) is never touched. Age is
        PBS's own (snapshot timestamp - qtime). One SSH round-trip per sweep; best effort:
        with PBS or SSH unreadable the sweep says so (last_sweep.ok false) and retries."""
        d = self.start_deadline_seconds()
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if d <= 0:
            self.boot_deadline_state["last_sweep"] = {"at": at, "ok": True, "skipped": "deadline disabled"}
            return self.boot_deadline_state["last_sweep"]
        user = shlex.quote(str(getattr(self.cfg, "cluster_user", "") or ""))
        user += "".join("," + a for a in self._identity_accounts())
        cmd = ("source /etc/profile.d/pbs.sh 2>/dev/null; "
               f"ids=$(/opt/pbs/bin/qselect -u {user} -s Q 2>/dev/null); rc=$?; "
               'if [ $rc -ne 0 ]; then echo "QSELECT_FAILED $rc"; exit 3; fi; '
               'if [ -z "$ids" ]; then echo "{}"; exit 0; fi; '
               "/opt/pbs/bin/qstat -f -F json $ids 2>/dev/null")
        try:
            rc, out, err = await self.ssh.exec_remote(["bash", "-lc", cmd], timeout=30.0)
            doc = json.loads(out or "") if rc == 0 else None
            if not isinstance(doc, dict):
                raise ValueError(f"rc={rc} {(out or err or '').strip()[:100]}")
        except Exception as e:                       # CancelledError propagates
            self.boot_deadline_state["last_sweep"] = {"at": at, "ok": False, "error": f"{e!r}"[:200]}
            return self.boot_deadline_state["last_sweep"]
        queued = overdue = cancelled = opted_out = 0
        unreadable = []
        for jid, j in (doc.get("Jobs") or {}).items():
            if not isinstance(j, dict) or j.get("job_state") != "Q":
                continue
            vl = j.get("Variable_List")
            if not isinstance(vl, dict) or not vl.get("LLMGW_SUBMITTED_BY"):
                continue                             # not a gateway boot: never touched
            if self.admission_opted_out(str(vl.get("WORKER_GROUP") or "")):
                opted_out += 1                       # v0.3.60 per-group opt-out: never cancelled here
                continue
            queued += 1
            age = self._queued_seconds(j, doc)
            short = str(jid).split(".")[0]
            if age is None:
                unreadable.append(short)
                continue
            if age > d:
                overdue += 1
                served = str(vl.get("MODEL_TOML") or vl.get("MODEL_TOMLS") or "?").rsplit("/", 1)[-1]
                ok, _ = await self._cancel_queued_boot(short, served, age, str(j.get("comment") or ""))
                cancelled += ok
        self.boot_deadline_state["last_sweep"] = {
            "at": at, "ok": True, "gateway_jobs_queued": queued, "overdue": overdue, "cancelled": cancelled,
            "skipped_opted_out": opted_out, "age_unreadable": unreadable[:10]}
        return self.boot_deadline_state["last_sweep"]

    async def _pick_pinned_host(self, spec: "ModelSpec", queue: str | None) -> str | None:
        """A free node to pin the submit to, when a start failed recently elsewhere.

        PBS cannot exclude a node, only pin (worker_submit.sh --hosts), so: recent
        bad nodes -> pick the freest node that is not one of them and can hold the
        job's shape; nothing suitable -> submit unpinned as before. Single-node jobs only.
        """
        now = time.monotonic()
        bad = {n for n, t in self._bad_nodes.items() if now - t < 3600.0}
        for n in list(self._bad_nodes):
            if n not in bad:
                del self._bad_nodes[n]
        if not bad:
            return None
        try:
            import tomllib
            pbs = tomllib.load(open(spec.toml_path, "rb")).get("pbs", {})
        except Exception:
            return None
        if int(pbs.get("nodes", 1) or 1) != 1:
            return None
        need_g, need_c = int(pbs.get("gpus_per_node", 8) or 8), int(pbs.get("ncpus", 96) or 96)
        rc, out, _err = await self.ssh.exec_remote(
            ["bash", "-lc", "source /etc/profile.d/pbs.sh 2>/dev/null; /opt/pbs/bin/pbsnodes -a -F json 2>/dev/null"],
            timeout=20.0)
        try:
            nodes = json.loads(out or "{}").get("nodes") or {}
        except (ValueError, AttributeError):
            return None
        best, best_free = None, -1
        for name, nd in nodes.items():
            if name in bad or str(nd.get("state", "")).strip() != "free":
                continue
            av, asg = nd.get("resources_available") or {}, nd.get("resources_assigned") or {}
            qlist = str(av.get("Qlist") or "")
            if queue and qlist and queue not in qlist.split(","):
                continue
            try:
                fg = int(av.get("ngpus") or 0) - int(asg.get("ngpus") or 0)
                fc = int(av.get("ncpus") or 0) - int(asg.get("ncpus") or 0)
            except (TypeError, ValueError):
                continue
            if fg >= need_g and fc >= need_c and fg > best_free:
                best, best_free = name, fg
        if best:
            log.warning("submit %s: pinning to %s (recent start failures on %s)", spec.served_name, best, sorted(bad))
        return best

    @staticmethod
    def _queued_behind_limit(inflight: dict) -> bool:
        """True when PBS says the in-flight job waits on a scheduler LIMIT (e.g.
        "would exceed project X's limit on resource ngpus"): it may wait for hours,
        so a request should get a prompt 503, not an hour-long poll."""
        return inflight.get("state") == "Q" and "limit" in (inflight.get("comment") or "").lower()

    @staticmethod
    def _inflight_as_pending(inflight: dict) -> dict:
        return {"gateway_id": f"pbs:{inflight['jobid']}", "started_at_epoch": None, "via": "pbs",
                "jobid": inflight["jobid"], "state": inflight["state"]}

    async def find_pending_submit(self, served: str) -> dict | None:
        from .db import leases as L
        mode = self.lease_mode; st = self._lease_stats_init()
        marker = await self._marker_find(served)
        if mode == "off":
            return marker
        try:
            lease = await L.find(self.cfg.postgres_dsn, served)
        except L.LeaseError as e:
            st["db_errors"] += 1
            if mode == "enforce":
                st["fallbacks"] += 1
                log.warning("submit lease DB unreachable (%s) — falling back to marker for %s", e, served)
            return marker
        if (marker is not None) == (lease is not None):
            st["agree"] += 1
        else:
            st["disagree"] += 1
            log.warning("submit lease/marker DISAGREE for %s: marker=%s lease=%s (mode=%s)",
                        served, (marker or {}).get("gateway_id"), lease.owner if lease else None, mode)
        if mode == "enforce":
            return self._lease_as_payload(lease) if lease else None
        return marker

    async def claim_submit_marker(self, served: str) -> dict:
        """Claim the right to submit `served`. v0.3.47: every claim has its own id, in the
        marker and in the lease owner (`<gateway_id>#<claim_id>`), so releasing one claim
        can never delete a newer claim the same gateway made for the same model."""
        from .db import leases as L
        await self.job_control.require()
        mode = self.lease_mode; st = self._lease_stats_init()
        claim_id = os.urandom(8).hex()
        if mode == "off":
            try:
                return await self._marker_claim(served, claim_id=claim_id)
            except BaseException:
                # v0.3.50: the write may have landed and only the reply been lost.
                await self._compensate_claim(served, claim_id, release_lease=False)
                raise
        ttl = self.cold_start_seconds(served) + 60
        gid = self.cfg.gateway_id or f"{socket.gethostname()}.{os.getpid()}"
        owner = f"{gid}#{claim_id}"
        try:
            ok, holder = await L.acquire(self.cfg.postgres_dsn, served, owner, ttl)
        except L.LeaseError:
            st["db_errors"] += 1
            # A reachable cluster is not authority. Never downgrade to a marker
            # when an authoritative/shared store was expected, including shadow.
            raise ControlUnavailable("submit lease store unavailable") from None
        if ok:
            st["acquire_ok"] += 1
        else:
            st["acquire_denied"] += 1
            if mode == "shadow":
                # The exact duplicate-submit race the lease exists to close: the
                # marker path is about to let us submit while a peer holds the lease.
                log.error("submit lease DENIED for %s in shadow mode (held by %s) — marker path "
                          "proceeds; this would have been a duplicate qsub under enforce",
                          served, holder.owner if holder else "?")
            else:
                raise SubmitLeaseHeld(served, self._lease_as_payload(holder) if holder else {"gateway_id": "?"})
        try:
            payload = await self._marker_claim(served, claim_id=claim_id)   # authoritative in shadow; compat in enforce
        except BaseException:
            # v0.3.48/49/50: we will not submit, so give back everything this claim may
            # hold — the lease AND a marker whose write may have landed with the reply
            # lost — shielded and tracked until both confirm.
            await self._compensate_claim(served, claim_id, release_lease=ok, owner=owner, gid=gid)
            raise
        payload["lease"] = "acquired" if ok else "denied"
        return payload

    async def _compensate_claim(self, served: str, claim_id: str, *, release_lease: bool,
                                owner: str | None = None, gid: str | None = None) -> None:
        """Undo a claim whose submit will never happen: remove a marker that may have been
        written (the reply can be lost after the remote write landed) and release the lease.
        Tracked as `nojob:<model>:<claim>` until both confirm, so the sweep retries."""
        from .db import leases as L
        payload = {"gateway_id": gid or self.cfg.gateway_id, "claim_id": claim_id, "served_name": served}
        self._track_claim(f"nojob:{served}:{claim_id}", served, payload)
        failures = []
        marker_failed = await self._cleanup_step(
            self._marker_release(served, payload),
            f"removal of a possibly-written {served} submit marker")
        if marker_failed is not None:
            failures.append(marker_failed)
        if release_lease and owner:
            lease_failed = await self._cleanup_step(
                L.release(self.cfg.postgres_dsn, served, owner),
                f"release of the {served} submit lease after a failed marker write")
            if lease_failed is not None:
                failures.append(lease_failed)
        if not failures:
            self._untrack_claim(served, payload)

    async def release_submit_marker(self, served: str, our_payload: dict) -> bool:
        """Give one claim back: the marker file AND the lease, independently.

        v0.3.48: the marker release used to run first and could raise (an SSH timeout
        does), skipping the lease release — and the claim had already been untracked, so
        nothing retried it. Both halves are attempted now; a claim that is not fully
        released stays tracked so `_sweep_job_claims` comes back to it. Returns True only
        when everything is released."""
        from .db import leases as L
        problems: list[str] = []
        # v0.3.49: shielded — a disconnect mid-release finishes in the background instead
        # of stranding the marker or the lease.
        marker_failed = await self._cleanup_step(self._marker_release(served, our_payload),
                                                 f"release of the {served} submit marker")
        if marker_failed is not None:
            problems.append(f"marker: {type(marker_failed).__name__}: {marker_failed}")
        lease_failed = None
        if self.lease_mode != "off":
            owner = our_payload.get("gateway_id") or self.cfg.gateway_id
            if our_payload.get("claim_id"):
                owner = f"{owner}#{our_payload['claim_id']}"
            lease_failed = await self._cleanup_step(L.release(self.cfg.postgres_dsn, served, owner),
                                                    f"release of the {served} submit lease")
            if lease_failed is not None:
                if isinstance(lease_failed, L.LeaseError):
                    self._lease_stats_init()["db_errors"] += 1
                problems.append(f"lease: {type(lease_failed).__name__}: {lease_failed}")
        # v0.3.49: both halves are attempted even when the caller is being cancelled (the
        # shielded work finishes in the background); the cancellation is re-raised after,
        # so a cancelled sweep still unwinds and restores its tracking.
        cancelled = next((f for f in (marker_failed, lease_failed)
                          if isinstance(f, asyncio.CancelledError)), None)
        if problems:
            log.warning("release of the %s submit claim is incomplete (%s) — keeping it tracked so the "
                        "claim sweep retries it", served, "; ".join(problems))
            if cancelled is not None:
                raise cancelled
            return False
        self._untrack_claim(served, our_payload)
        if cancelled is not None:
            raise cancelled
        return True

    async def reap_orphaned_leases(self) -> int:
        """Startup sweep for leases owned by dead PIDs on THIS host (see the
        marker sweep for the rationale). No-op when leases are off."""
        from .db import leases as L
        if self.lease_mode == "off":
            return 0
        def alive(pid: int) -> bool:
            try:
                os.kill(pid, 0); return True
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
        try:
            return await L.reap_orphans(self.cfg.postgres_dsn, socket.gethostname(), alive)
        except L.LeaseError as e:
            log.warning("startup lease sweep skipped (%s)", e)
            return 0

    async def _marker_find(self, served: str) -> dict | None:
        """Return the active submission marker for `served`, or None.

        If the on-disk marker is expired, deletes it as a side effect and
        returns None — letting the next caller take ownership cleanly.
        """
        marker = self._marker_path(served)
        rc, out, _err = await self.ssh.exec_remote(
            ["bash", "-lc", f"cat {shlex.quote(marker)} 2>/dev/null || true"],
            timeout=10.0,
        )
        if rc != 0 or not out.strip():
            return None
        try:
            d = json.loads(out)
        except json.JSONDecodeError:
            log.warning("malformed submit marker for %s; deleting", served)
            await self.ssh.exec_remote(
                ["bash", "-lc", f"rm -f {shlex.quote(marker)}"],
                timeout=10.0,
            )
            return None
        if int(d.get("expires_at_epoch", 0)) < time.time():
            log.info("submit marker for %s expired (gateway=%s, started=%s); clearing",
                     served, d.get("gateway_id"), d.get("started_at_epoch"))
            await self.ssh.exec_remote(
                ["bash", "-lc", f"rm -f {shlex.quote(marker)}"],
                timeout=10.0,
            )
            return None
        return d  # valid, live marker -> caller should poll, not submit

    async def reap_orphaned_submit_markers(self) -> int:
        """Startup sweep: remove `.submitting` markers owned by a DEAD gateway.

        Root cause (2026-08-13): a `systemctl restart` racing an in-flight
        cold-boot submit kills the old PID while its marker TTL is still live.
        The new process sees a marker owned by gateway ``hostname.<oldpid>`` and
        takes the "poll, never submit" branch for up to cold_start_max_seconds+60s
        (61 min here), so the model hangs with no submit and no PBS job — exactly
        the Qwen3.8-2.4T 2026-08-13 outage. The shutdown drain only waits on the
        in-memory `_submits_in_flight` qsub window and never releases held markers,
        and a restarted gateway can't recognise its own orphan (gateway_id embeds
        the old PID). Closing it here stops a self-inflicted ~hour outage on every
        config-change restart that races a cold boot.

        Only deletes markers whose gateway_id hostname is OURS and whose PID is
        not alive (checked on the cluster it was written to), so it can't touch
        markers owned by a live peer gateway in the HA pair. Returns count removed.
        """
        my_host = socket.gethostname()
        # List *.submitting markers via the cluster (same dir _marker_find reads).
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc",
             f"ls {shlex.quote(self.cfg.cluster_registry_dir)}/*.submitting 2>/dev/null"],
            timeout=10.0,
        )
        markers = out.split()
        removed = 0
        for marker in markers:
            try:
                _rc, body, _e = await self.ssh.exec_remote(
                    ["bash", "-lc", f"cat {shlex.quote(marker)} 2>/dev/null || true"],
                    timeout=10.0,
                )
            except Exception:
                continue
            if not body.strip():
                continue
            try:
                d = json.loads(body)
            except json.JSONDecodeError:
                continue
            gid = d.get("gateway_id", "")
            # gateway_id is "<hostname>.<pid>"; a peer gateway won't share our host.
            if "." not in gid or not gid.rsplit(".", 1)[0].startswith(my_host):
                continue
            pid_str = gid.rsplit(".", 1)[-1]
            if not pid_str.isdigit():
                continue
            # gateway_id's hostname is OURS (checked above), so the pid is THIS
            # gateway's own — LOCAL to gateway-a. Checking it via exec_remote would run
            # kill -0 on the cluster1 head (a different machine): cluster1 pid_max is
            # 4194304 and gateway-a's PIDs sit in that range, so a coincidental cluster1
            # process holding the same number would report this gateway "alive"
            # and the orphan would NOT be reaped — reinstating the ~61min silent
            # outage. Probe our own process table instead:
            #   alive + ours           -> continue (skip, this very process)
            #   PermissionError        -> alive but not ours -> continue (skip)
            #   ProcessLookupError     -> gone  -> reap
            #   other OSError          -> treat as gone -> reap
            try:
                os.kill(int(pid_str), 0)
                continue  # PID live (incl. this process after a swap-in)
            except PermissionError:
                continue  # alive, owned by someone else — do not touch
            except ProcessLookupError:
                pass  # dead -> reap below
            except OSError:
                pass  # ESRCH-ish / unknown -> treat as dead -> reap below
            log.warning("reap: removing orphaned submit marker %s (owner %s dead)",
                        marker.rsplit("/", 1)[-1], gid)
            await self.ssh.exec_remote(
                ["bash", "-lc", f"rm -f {shlex.quote(marker)}"], timeout=10.0,
            )
            removed += 1
        if removed:
            log.warning("startup sweep removed %d orphaned submit marker(s)", removed)
        return removed

    async def _marker_claim(self, served: str, claim_id: str | None = None) -> dict:
        """Atomically write our submission marker. Returns the payload.

        Uses a unique temp filename + `mv` for atomicity (POSIX rename is
        atomic within the same directory). Does NOT enforce mutual
        exclusion against another gateway claiming at the exact same
        instant — the per-process ensure_lock already serializes our own
        requests, and the cross-gateway race window is the SSH round-trip
        (~hundreds of ms), small enough that we accept the rare duplicate.
        """
        now = int(time.time())
        ttl = self.cold_start_seconds(served) + 60
        payload = {
            "served_name": served,
            "gateway_id": self.cfg.gateway_id or f"{socket.gethostname()}.{os.getpid()}",
            "started_at_epoch": now,
            "expires_at_epoch": now + ttl,
            "claim_id": claim_id or os.urandom(8).hex(),
        }
        marker = self._marker_path(served)
        tmp = f"{marker}.tmp.{os.getpid()}.{now}.{random.randint(0, 0xFFFF):04x}"
        body = json.dumps(payload)
        rc, _out, err = await self.ssh.exec_remote(
            ["bash", "-lc",
             f"printf %s {shlex.quote(body)} > {shlex.quote(tmp)} && "
             f"mv {shlex.quote(tmp)} {shlex.quote(marker)}"],
            timeout=10.0,
        )
        if rc != 0:
            raise RuntimeError(f"failed to write submit marker for {served}: {err.strip()}")
        log.info("claimed submit marker for %s (gid=%s, ttl=%ds)",
                 served, payload["gateway_id"], ttl)
        return payload

    async def _marker_release(self, served: str, our_payload: dict) -> None:
        """Delete the submit marker IFF we still own it.

        Idempotent and safe to call from a finally block. Uses an
        embedded grep so the delete is gated on the gateway_id matching
        ours — protects against blowing away a marker that some other
        path (failed marker → new claim) put in place.
        """
        our_gid = our_payload.get("gateway_id", "")
        marker = self._marker_path(served)
        # Match "gateway_id":"<ours>" allowing optional whitespace
        # between the colon and the value. shlex.quote handles the inner
        # quoting; the outer single-quotes survive the bash -lc level.
        # v0.3.47: a payload with a claim_id matches THAT claim only.
        gid_pat = f'"gateway_id":[[:space:]]*"{our_gid}"'
        if our_payload.get("claim_id"):
            gid_pat = f'"claim_id":[[:space:]]*"{our_payload["claim_id"]}"'
        rc, _out, _err = await self.ssh.exec_remote(
            ["bash", "-lc",
             f"if [ -f {shlex.quote(marker)} ] && "
             f"grep -q {shlex.quote(gid_pat)} {shlex.quote(marker)} 2>/dev/null; then "
             f"rm -f {shlex.quote(marker)}; fi"],
            timeout=10.0,
        )
        if rc != 0:
            # v0.3.49: a non-zero rm/grep status used to be ignored, so a marker that is
            # still on disk reported a clean release and stopped being retried.
            raise RuntimeError(f"submit marker release for {served} failed (rc={rc}): "
                               f"{(_err or '').strip()[:160]}")
        log.info("released submit marker for %s", served)

    # -------- pre-walltime replacement (background task) -----------------

    def _walltime_seconds_for(self, served: str, w: WorkerInfo) -> int:
        """Effective walltime for a worker: registry JSON wins, TOML falls back.

        Old workers booted before the registry-schema bump don't have
        walltime_seconds in their JSON — use the served name's current
        ModelSpec walltime. Brand-new workers carry their own.
        """
        if w.walltime_seconds > 0:
            return w.walltime_seconds
        spec = self.cfg.models.get(served)
        return spec.walltime_seconds if spec else 0

    def _worker_remaining_seconds(self, w: WorkerInfo, walltime_s: int) -> float | None:
        """Seconds until `w` hits walltime, or None if unparseable / unset."""
        if walltime_s <= 0:
            return None
        try:
            started = datetime.fromisoformat(w.started_at)
        except ValueError:
            return None
        # Use the same tz as started (worker.pbs writes timezone-aware iso).
        now = datetime.now(tz=started.tzinfo) if started.tzinfo else datetime.now()
        return (started + timedelta(seconds=walltime_s) - now).total_seconds()

    # ---- v0.5.14: per-model replacement timing ---------------------------------
    # A model TOML's [gateway] section may set cold_start_max_seconds, replacement_lead_seconds,
    # verification_timeout_seconds and verification_approval_seconds. Every boot wait, claim and
    # lease TTL, renewal trigger and verification deadline for that model resolves through these;
    # the gateway-wide settings stay the default. course-101 always gets the gateway-wide values: by
    # group, and for any model its group offers, whatever a model TOML says.
    def _timing_spec(self, served, group=None):
        spec = (getattr(self.cfg, "models", None) or {}).get(served) if served else None
        if spec is None or group == "course-101":
            return None
        course_group = (getattr(self.cfg, "groups", None) or {}).get("course-101")
        offered = set(getattr(course_group, "models", ()) or ())
        if offered & {served, getattr(spec, "name", None), getattr(spec, "served_name", None)}:
            return None
        return spec

    def cold_start_seconds(self, served, group=None) -> int:
        v = getattr(self._timing_spec(served, group), "cold_start_max_seconds", None)
        return int(v if v is not None else self.cfg.cold_start_max_seconds)

    def replacement_lead_for(self, served, group=None) -> int:
        """A gateway-wide replacement_lead_seconds of 0 (or less) still disables pre-walltime
        renewal everywhere; a model's own lead applies only while the feature is on."""
        lead = int(getattr(self.cfg, "replacement_lead_seconds", 0) or 0)
        if lead <= 0:
            return lead
        v = getattr(self._timing_spec(served, group), "replacement_lead_seconds", None)
        return int(v if v is not None else lead)

    def verification_timing(self, served, group, settings) -> tuple[int, int]:
        """(timeout_seconds, approval_seconds) for verifying a replacement of `served`."""
        spec = self._timing_spec(served, group)
        t = getattr(spec, "verification_timeout_seconds", None)
        a = getattr(spec, "verification_approval_seconds", None)
        return (int(t if t is not None else settings.timeout_seconds),
                int(a if a is not None else settings.approval_seconds))

    def model_timing(self) -> dict:
        """/health: models whose own timing applies, and overrides ignored because course-101 serves them."""
        keys = ("cold_start_max_seconds", "replacement_lead_seconds",
                "verification_timeout_seconds", "verification_approval_seconds")
        applied, ignored = {}, []
        for spec in {id(m): m for m in (getattr(self.cfg, "models", None) or {}).values()}.values():
            own = {k: getattr(spec, k, None) for k in keys if getattr(spec, k, None) is not None}
            if not own:
                continue
            served = getattr(spec, "served_name", None) or getattr(spec, "name", "")
            if self._timing_spec(served) is None:
                ignored.append(served)
            else:
                applied[served] = own
        return {"models": applied, "ignored_for_course": sorted(ignored)}

    async def _maybe_submit_replacements(self) -> int:
        """Scan ready workers; submit a successor for each that's near walltime.

        Returns the number of replacements submitted this pass. Skipped if:
          * passive=True (we never submit)
          * replacement_lead_seconds <= 0 (feature disabled)
          * a `.submitting` marker is already in flight for that served name
          * PBS already holds a queued/booting job for that model+group
            (find_inflight_job — the marker above EXPIRES while a job queued
            behind a scheduler limit does not; v0.3.63)
          * a NEWER worker already exists in the registry
          * remaining walltime > replacement_lead_seconds
        """
        if self.cfg.passive or self.cfg.replacement_lead_seconds <= 0 or self.draining:
            return 0
        cache = await self.refresh()
        # Group ready workers by served name and pick the newest.
        ready_by_served: dict[str, list[WorkerInfo]] = defaultdict(list)
        for w in cache.values():
            if w.state == "ready" and w.served_model_name:
                ready_by_served[w.served_model_name].append(w)
        from .verification import Settings, applies as verification_applies
        verification_cfg = getattr(self.cfg, "replacement_verification", Settings())
        live_jids = {self._jid(w) for w in cache.values()}
        if getattr(self, "_markers_fresh_ok", True) and self._refresh_outcome.get("ok", True):
            for jid in list(self._prewalltime_alerts):
                if jid not in live_jids:
                    self._prewalltime_alerts.pop(jid, None)
                    await self._release_unpersisted_prewalltime_lease(jid)
            for pending_map in (self._prewalltime_retry, self._prewalltime_deferrals):
                for jid in list(pending_map):
                    if jid not in live_jids:
                        pending_map.pop(jid, None)
            await self._reconcile_prewalltime()
            for jid in list(self._prewalltime_unpersisted):
                if jid not in live_jids:
                    await self._release_unpersisted_prewalltime_lease(jid)
                else:
                    await self._persist_prewalltime(jid)
            for jid in list(self._verified_digests):
                if jid not in live_jids:
                    self._verified_digests.pop(jid, None)
        submitted = 0
        for served, workers in ready_by_served.items():
            workers.sort(key=lambda w: w.started_at, reverse=True)
            newest = workers[0]
            old_jid = self._jid(newest)
            spec = self.cfg.models.get(served)
            verify_group = verification_applies(verification_cfg, newest.group, served)
            # Already a submission in flight (could be a different gateway,
            # could be ourselves on a prior tick). Skip.
            if await self.find_pending_submit(served):
                continue
            walltime_s = self._walltime_seconds_for(served, newest)
            remaining = self._worker_remaining_seconds(newest, walltime_s)
            if remaining is None:
                continue
            lead = self.replacement_lead_for(served, newest.group)    # v0.5.14: per model
            if remaining > lead:
                continue
            if not spec:
                log.warning("no ModelSpec for %s; cannot submit replacement", served)
                continue
            # v0.3.63: the marker/lease above is TIME-LIMITED and we re-claim it
            # each tick; a successor already queued behind a scheduler limit
            # (project GPU cap, full queue) outlives it, and every re-claim
            # would qsub another duplicate hour after hour — job 68707's cohost
            # successors piled up 80 jobs, 10-03..10-07. PBS is the authority:
            # while a job for this model+group is queued/booting, never submit.
            # Query failure returns None (same tolerance as the request path: a
            # transient qstat error must not freeze replacements forever); a
            # raised exec error (ssh master wedged) must not abort the pass.
            try:
                queued = await self.find_inflight_job(spec, newest.group)
            except Exception as e:
                log.warning("pre-walltime replacement for %s: in-flight query failed (%s); "
                            "proceeding without the PBS guard", served, e)
                queued = None
            if queued:
                log.info("pre-walltime replacement for %s: a job for group %s is already "
                         "queued/booting; skipping", served, newest.group)
                continue
            log.info("pre-walltime replacement for %s: newest=%s remaining=%.0fs "
                     "(lead=%ds) — submitting successor",
                     served, newest.jobid, remaining, lead)
            if verify_group:
                local_op = self._replacements.get(old_jid) or {}
                # a failure marker is not an operation in progress: prewalltime_failed() decides
                if (self.prewalltime_failed(old_jid) is not None
                        or (local_op.get("pre_walltime") and local_op.get("phase") not in self._REPLACE_TERMINAL)
                        or (self._shared_replace.get(old_jid) or {}).get("phase") not in (
                            None, *self._REPLACE_TERMINAL, "prewalltime_failed")):
                    continue
                retry = self._prewalltime_retry.get(old_jid)
                if retry and time.monotonic() < retry["next_at_monotonic"]:
                    continue
                try:
                    await self.replace_worker(old_jid, pre_walltime=True)
                    submitted += 1
                    self._prewalltime_deferrals.pop(old_jid, None)
                except (RuntimeError, ValueError, LookupError) as e:
                    # a suppression replace_worker found (e.g. a Postgres record) is not a deferral
                    if self.prewalltime_failed(old_jid) is None:
                        self._note_prewalltime_deferral(old_jid, newest, remaining, e)
                    log.warning("verified pre-walltime replacement for %s (%s) deferred: %s", served, old_jid, e)
                continue
            payload = None
            try:
                payload = await self.claim_submit_marker(served)
                # Preserve the group so the successor bills the same project
                # and keeps cohost/perpetual placement. A cohost successor
                # claims its siblings' markers inside _submit, so their own
                # loop iterations see the pending submit and skip.
                grp = self.cfg.groups.get(newest.group)
                succ_jid = await self._submit(spec, grp, reason="replacement")
                self._track_claim(succ_jid, served, payload)
                submitted += 1
                self._prewalltime_deferrals.pop(old_jid, None)
                # Don't release the marker here: the background task is
                # not polling. The marker's TTL (cold_start_max+60s) means
                # it self-clears, and `ensure_ready_iter` would skip submit
                # while it's around. Once the new worker reaches state=ready
                # the next request's find_ready returns it directly anyway.
                # If submit succeeded but the worker never reaches ready,
                # the TTL expiry is the safety net.
                _ = payload  # noqa — kept for symmetry with ensure_ready
            except Exception as e:
                log.error("replacement submit for %s failed: %s", served, e)
                # v0.9.2: an unverified renewal that is refused (admission: no whole node for a model
                # that may not split) or fails is a deferral too, so it reaches /health.replacements
                # and alerts after _PREWALLTIME_DEFERRAL_ALERT_AFTER passes, as the verified path does
                self._note_prewalltime_deferral(old_jid, newest, remaining, e)
                # Best-effort cleanup of OUR claim if submit blew up (v0.3.47: that claim only).
                if payload is not None:
                    try:
                        await self.release_submit_marker(served, payload)
                    except Exception:
                        pass
        return submitted

    # ---- Phase 3a: crash-reboot of perpetual providers (v0.3.26) -----------
    _LIVE_STATES = ("ready", "pending", "verifying", "booting", "starting")

    def crash_reboot_status(self) -> dict:
        """/health view: opted-in groups, what is missing and for how long,
        reboots per served name, suppressed (rate-limited) attempts."""
        now = time.monotonic()
        groups = sorted(g.name for g in self.cfg.groups.values()
                        if getattr(g, "crash_reboot", False))
        return {
            "groups": groups,
            "missing": {k: round(now - v) for k, v in self._missing_since.items()},
            "booting": sorted(k for k, t in self._reboot_tasks.items() if not t.done()),
            **self.crash_reboot_stats,
        }

    async def _maybe_reboot_crashed_perpetuals(self) -> int:
        """Re-boot a `perpetual` served name that has no live worker, as the
        group that declares it (so it bills and shares exactly like the boot
        the replacement loop would have made before walltime).

        Only groups with `crash_reboot = true` take part; everything else is
        today's behaviour. A served name counts as present when ANY worker
        the group may use (own + consented providers) is in a live state, a
        submit marker is pending, or one of our own reboot tasks is running.
        The boot itself is `ensure_ready` in a background task, so it goes
        through the same duplicate guard, submit marker and lease as a user
        request; route-only names are never booted (they cannot be perpetual
        for the same group anyway).
        """
        if self.cfg.passive or self.draining:
            return 0
        groups = [g for g in self.cfg.groups.values()
                  if getattr(g, "crash_reboot", False) and g.perpetual]
        if not groups:
            return 0
        grace = int(getattr(self.cfg, "crash_reboot_grace_seconds", 120))
        cap = int(getattr(self.cfg, "crash_reboot_max_per_hour", 2))
        cache = await self.refresh()
        now = time.monotonic()
        booted = 0
        seen: set[str] = set()
        for g in groups:
            accept = self._accept_groups(g.name)
            for served in g.perpetual:
                if served in seen or served in getattr(g, "routed_models", ()):
                    continue
                seen.add(served)
                spec = self.cfg.models.get(served)
                if spec is None:
                    continue
                task = self._reboot_tasks.get(served)
                present = (task is not None and not task.done()) or any(
                    w.served_model_name == served and w.state in self._LIVE_STATES
                    and (accept is None or not w.group or w.group in accept)
                    for w in cache.values())
                if not present and await self.find_pending_submit(served):
                    present = True
                if present:
                    self._missing_since.pop(served, None)
                    continue
                first = self._missing_since.setdefault(served, now)
                missing_for = now - first
                if missing_for < grace:
                    continue
                hist = [t for t in self._reboot_times.get(served, []) if now - t < 3600.0]
                self._reboot_times[served] = hist
                if cap <= 0 or len(hist) >= cap:
                    self.crash_reboot_stats["suppressed"] += 1
                    if self.crash_reboot_stats["suppressed"] % 30 == 1:   # once per ~30 ticks
                        log.error("crash-reboot: perpetual %s (group %s) missing for %.0fs but "
                                  "%d reboot(s) in the last hour (cap %d) — leaving it down; "
                                  "boot by hand once the cause is known",
                                  served, g.name, missing_for, len(hist), cap)
                    continue
                log.warning("crash-reboot: perpetual %s (group %s) has had no live worker for "
                            "%.0fs — booting as %s (reboot %d/%d this hour)",
                            served, g.name, missing_for, g.name, len(hist) + 1, cap)
                t = asyncio.create_task(self.ensure_ready(spec, g), name=f"crash-reboot:{served}")

                def _done(tk: "asyncio.Task", _served=served, _group=g.name) -> None:
                    if tk.cancelled():
                        return
                    e = tk.exception()
                    if e is not None:
                        self.crash_reboot_stats["failed"] += 1
                        log.error("crash-reboot of %s for %s failed: %r", _served, _group, e)
                    else:
                        log.warning("crash-reboot of %s for %s: ready", _served, _group)

                t.add_done_callback(_done)
                self._reboot_tasks[served] = t
                hist.append(now)
                self._missing_since.pop(served, None)
                self.crash_reboot_stats["reboots"][served] = self.crash_reboot_stats["reboots"].get(served, 0) + 1
                self.crash_reboot_stats["last"] = {"model": served, "group": g.name,
                                                   "at": datetime.now().astimezone().isoformat(timespec="seconds")}
                booted += 1
        return booted

    # ---- v0.3.43: operator-driven replacement (make-before-break) ----------
    # Why: "reboot the live worker" from a session that is itself served by that
    # worker. qdel-first cuts the caller's own stream and leaves the model with
    # no ready worker for a full cold boot. The pre-walltime loop already does
    # make-before-break, but only inside replacement_lead_seconds; this is the
    # same sequence on demand: submit successor (reason="replacement", exempt
    # from the per-model ceiling) -> wait ready -> swap the forward -> stop
    # routing NEW requests to the predecessor -> wait in-flight==0 -> qdel.
    # The old worker is never touched until the successor is ready; a failed
    # successor boot leaves it exactly as it was.
    _REPLACE_TERMINAL = ("done", "failed")
    # v0.5.3: "retire_failed" -- a replacement (or a retire) failed at retiring after the
    # cutover. Its marker keeps the predecessor out of routing on every gateway and names
    # the successor, so POST .../retire can finish the job without booting another one.
    _REPLACE_ROUTE_PHASES = ("draining", "retiring", "retire_failed")
    _RETIRE_FAILED_TTL = 24 * 3600.0
    _PREWALLTIME_FAILED_TTL = 7 * 24 * 3600.0
    # Lease mode: a suppressed pre-walltime renewal is recorded as a Postgres row of its own.
    # Its owner names no gateway process, so the startup orphan-lease sweep never removes it;
    # 90 days outlasts the longest walltime (1440 h). Operator retry and the reaper clear it.
    _PREWALLTIME_RECORD_PREFIX = "prewalltime_failed:"
    _PREWALLTIME_RECORD_OWNER = "prewalltime-failed#"
    _PREWALLTIME_RECORD_TTL = 90 * 24 * 3600
    _PREWALLTIME_RETRY_LIMIT = 3
    _PREWALLTIME_RETRY_BACKOFF = 300.0
    _PREWALLTIME_DEFERRAL_ALERT_AFTER = 3
    _RESERVE_PHASES = ("submitting", "booting", "verifying", "awaiting_approval", "releasing", "rolling_back")
    _STOP_GRACE_SECONDS = 240.0
    _STOP_TIMEOUT_SECONDS = 300.0
    _STOP_POLL_INTERVAL = 5.0
    _ORPHAN_STOP_TIMEOUT_SECONDS = 600.0
    _PUBLISH_ATTEMPTS = 3

    # ---- v0.3.44/46: replace coordination ------------------------------------
    # OWNERSHIP (v0.3.46): a Postgres lease `replace:<old jid>` owned by a unique
    # operation id (acquire is one compare-and-swap statement; reclaiming an
    # expired lease cannot hand the same job to two operations). Without Postgres
    # (lease mode off: dev only) the file marker is claimed with bash noclobber,
    # which is NOT safe against two processes reclaiming the same expired marker.
    # ROUTING: <old jid>.replace in the shared registry dir, read by every gateway
    # on refresh; while its phase is draining/retiring no gateway sends NEW requests
    # to the predecessor. Draining and retiring must be PUBLISHED (marker written,
    # lease extended) before the operation proceeds. An expired marker binds nobody.
    def _replace_marker_path(self, jid: str) -> str:
        return f"{self.cfg.cluster_registry_dir}/{jid}.replace"

    @staticmethod
    def _parse_replace_markers_checked(text: str) -> tuple[dict[str, dict], bool]:
        now = time.time()
        out: dict[str, dict] = {}
        ok = True
        for chunk in (text or "").split("---END---"):
            chunk = chunk.strip()
            if not chunk:
                continue
            if '"_read_error"' in chunk:
                log.warning("replace marker unreadable: %r", chunk[:120])
                ok = False
                continue
            try:
                m = json.loads(chunk)
            except ValueError:
                log.warning("skipping malformed replace marker: %r", chunk[:120])
                ok = False
                continue
            if not isinstance(m, dict):
                ok = False
                continue
            old = str(m.get("old") or "")
            if not old.isdigit():
                ok = False
                continue
            if m.get("phase") != "prewalltime_failed" and float(m.get("expires_epoch") or 0) < now:
                continue
            out[old] = m
        return out, ok

    @staticmethod
    def _parse_replace_markers(text: str) -> dict[str, dict]:
        out, _ok = WorkerRegistry._parse_replace_markers_checked(text)
        return out

    def _merge_replace_markers(self, parsed: dict[str, dict], scrape_started: float) -> dict[str, dict]:
        """Let a publish or removal this process made AFTER the scrape started win.

        v0.3.50: a scrape that began before a `rolling_back` publish could land after it
        and restore `draining`, which made the successor routable again for a refresh."""
        cutoff = time.monotonic() - 300.0
        for jid, rec in list(self._local_marker_writes.items()):
            if rec["at"] < cutoff:
                self._local_marker_writes.pop(jid, None)
                continue
            if rec["at"] < scrape_started:
                continue                                   # the scrape is newer than our write
            if rec["kind"] == "remove":
                # v0.3.54: only the marker WE removed is suppressed. A marker the scrape
                # found for another operation is the new owner's and must survive.
                found = parsed.get(jid)
                if found is None or rec["op"] is None or found.get("op") in (None, rec["op"]):
                    parsed.pop(jid, None)
            elif jid in self._shared_replace:
                parsed[jid] = self._shared_replace[jid]
        return parsed

    def _retiring_jids(self) -> set[str]:
        shared = {jid for jid, m in self._shared_replace.items()
                  if m.get("phase") in self._REPLACE_ROUTE_PHASES}
        now = time.monotonic()
        parked = {jid for jid, until in self._retire_parked.items() if until > now}
        return set(self._retiring) | shared | parked

    def _reserved_jids(self) -> set[str]:
        """Successors no gateway may route to yet: before cutover, and while rolling back."""
        shared = {str(m.get("new")) for m in self._shared_replace.values()
                  if m.get("phase") in self._RESERVE_PHASES and m.get("new")}
        return set(self._reserved) | shared

    @staticmethod
    def _marker_fields(st: dict, ttl: float) -> dict:
        body = {k: st.get(k) for k in ("old", "new", "served", "models", "group", "phase",
                                       "gateway_id", "op", "started_at")}
        for extra in ("pre_walltime", "alert", "error", "failed_at", "suppressed_reason"):
            if st.get(extra) is not None:
                body[extra] = st.get(extra)
        body["expires_epoch"] = int(time.time() + ttl)
        return body

    @staticmethod
    def _marker_body(st: dict, ttl: float) -> str:
        return json.dumps(WorkerRegistry._marker_fields(st, ttl), separators=(",", ":"))

    def _replace_lease_key(self, jid: str) -> str:
        return f"replace:{jid}"

    async def _replace_claim(self, jid: str, st: dict, ttl: float) -> dict | None:
        """Take ownership of replacing `jid`. None = owned by this operation; otherwise
        a description of the current holder. Raises RuntimeError when ownership cannot
        be decided (Postgres unreachable in lease mode): refusing beats guessing."""
        if self.lease_mode == "off":
            return await self._replace_marker_claim(jid, st, ttl)
        from .db import leases as L
        try:
            ok, holder = await L.acquire(self.cfg.postgres_dsn, self._replace_lease_key(jid), st["op"],
                                         int(ttl), grp=st.get("group"))
        except L.LeaseError as e:
            raise RuntimeError(f"cannot take the replacement lease for {jid} (Postgres: {e}); not replacing")
        if not ok:
            owner = holder.owner if holder else "?"
            return {"gateway_id": owner.split("#")[0], "op": owner, "phase": "in progress", "new": None}
        return None

    async def _replace_extend(self, jid: str, st: dict, ttl: float) -> bool:
        """Re-assert ownership for another `ttl` seconds (same-owner acquire extends)."""
        if self.lease_mode == "off":
            return True
        from .db import leases as L
        try:
            ok, holder = await L.acquire(self.cfg.postgres_dsn, self._replace_lease_key(jid), st["op"],
                                         int(ttl), grp=st.get("group"))
        except L.LeaseError as e:
            log.warning("replace lease extend for %s failed: %s", jid, e)
            return False
        if not ok:
            log.error("replace lease for %s is now held by %s; this operation lost ownership",
                      jid, holder.owner if holder else "?")
        return ok

    async def _replace_release(self, jid: str, st: dict) -> None:
        await self._replace_marker_remove(jid, st.get("op"))
        if self.lease_mode == "off":
            return
        from .db import leases as L
        try:
            await L.release(self.cfg.postgres_dsn, self._replace_lease_key(jid), st["op"])
        except L.LeaseError as e:
            log.warning("replace lease release for %s failed (it expires on its own): %s", jid, e)

    async def _replace_marker_claim(self, jid: str, st: dict, ttl: float) -> dict | None:
        """Lease mode off only: create <jid>.replace exclusively (bash noclobber). None =
        claimed; otherwise the marker already there. A stale marker is removed and the
        claim retried once (racy between two processes: use Postgres leases in production)."""
        path = shlex.quote(self._replace_marker_path(jid))
        body = shlex.quote(self._marker_body(st, ttl))
        claim = (f"set -C; if printf '%s' {body} > {path} 2>/dev/null; "
                 f"then echo __CLAIMED__; else cat {path} 2>/dev/null; fi")
        for attempt in (1, 2):
            rc, out, err = await self.ssh.exec_remote(["bash", "-lc", claim], timeout=15.0)
            if "__CLAIMED__" in (out or ""):
                return None
            try:
                cur = json.loads((out or "").strip() or "null")
            except ValueError:
                cur = None
            if not isinstance(cur, dict):
                raise RuntimeError(f"could not claim the replacement marker for {jid} "
                                   f"(rc={rc}: {((err or '') + (out or '')).strip()[:160]})")
            # v0.5.3: a retire_failed marker only parks the predecessor; the retire that
            # finishes it takes it over (replace_worker refuses earlier, via retire_pending)
            reclaimable = self._REPLACE_TERMINAL + ("retire_failed",) + (
                ("prewalltime_failed",) if not st.get("pre_walltime") else ()
            )
            stale = (cur.get("phase") in reclaimable
                     or (cur.get("phase") != "prewalltime_failed"
                         and float(cur.get("expires_epoch") or 0) < time.time()))
            if not stale or attempt == 2:
                return cur
            log.warning("replace marker for %s is stale (gateway %s, phase %s); removing and re-claiming",
                        jid, cur.get("gateway_id"), cur.get("phase"))
            await self.ssh.exec_remote(["bash", "-lc", f"rm -f {path}"], timeout=10.0)
        return None

    def _can_write_replace_marker(self, cur: dict | None, st: dict, now: float | None = None) -> bool:
        if not isinstance(cur, dict):
            return True
        op = st.get("op")
        cur_op = cur.get("op")
        if op is None or cur_op in (None, op, st.get("previous_op")):
            return True
        phase = cur.get("phase")
        if phase in self._REPLACE_TERMINAL:
            return True
        if phase == "retire_failed" and st.get("kind") == "retire":
            return True
        if phase == "prewalltime_failed" and not st.get("pre_walltime"):
            return True
        now_ts = time.time() if now is None else now
        if phase != "prewalltime_failed" and float(cur.get("expires_epoch") or 0) < now_ts:
            return True
        return False

    async def _replace_marker_write(self, jid: str, st: dict, ttl: float) -> bool:
        cached = self._shared_replace.get(jid)
        if not self._can_write_replace_marker(cached, st):
            log.warning("replace marker update for %s refused: owned by %s (phase=%s)",
                        jid, (cached or {}).get("op"), (cached or {}).get("phase"))
            return False
        path = self._replace_marker_path(jid)
        tmp = shlex.quote(f"{path}.tmp.{os.getpid()}")
        fields = self._marker_fields(st, ttl)
        try:
            rc, _o, err = await self.ssh.exec_remote(
                ["bash", "-lc", f"printf '%s' {shlex.quote(json.dumps(fields, separators=(',', ':')))} > {tmp} && "
                                f"mv -f {tmp} {shlex.quote(path)}"], timeout=15.0)
        except Exception as e:
            log.warning("replace marker update for %s failed: %s", jid, e)
            return False
        if rc != 0:
            log.warning("replace marker update for %s failed (rc=%s): %s", jid, rc, (err or "").strip()[:160])
            return False
        # v0.3.49: our own view must not lag a registry refresh behind what we just
        # published, or local routing keeps acting on the previous phase for ~5 s.
        self._shared_replace[jid] = fields
        if fields.get("phase") not in self._REPLACE_TERMINAL + ("retire_failed", "prewalltime_failed"):
            self._retained_replace_ops[jid] = dict(fields)
        else:
            self._retained_replace_ops.pop(jid, None)
        self._local_marker_writes[jid] = {"kind": "write", "op": st.get("op"), "at": time.monotonic()}
        return True

    async def _replace_marker_remove(self, jid: str, op: str | None = None) -> None:
        """Remove <jid>.replace — only if it is this operation's marker when `op` is given."""
        # v0.3.50: the local drop is scoped like the remote one; an operation that lost
        # ownership must not erase the new owner's marker from this gateway's view.
        cached = self._shared_replace.get(jid)
        if op is not None and cached is not None and cached.get("op") not in (None, op):
            # Another operation's marker: the remote command leaves it alone, so do we —
            # and we record nothing, or an overlapping scrape would drop the new owner's
            # marker on our behalf (v0.3.54).
            log.info("replace marker for %s belongs to %s, not %s; leaving it", jid, cached.get("op"), op)
        else:
            self._shared_replace.pop(jid, None)
            self._retained_replace_ops.pop(jid, None)
            self._local_marker_writes[jid] = {"kind": "remove", "op": op, "at": time.monotonic()}
        path = shlex.quote(self._replace_marker_path(jid))
        cmd = (f"if grep -qF {shlex.quote(json.dumps({'op': op}, separators=(',', ':'))[1:-1])} {path} 2>/dev/null; "
               f"then rm -f {path}; fi") if op else f"rm -f {path}"
        try:
            await self.ssh.exec_remote(["bash", "-lc", cmd], timeout=10.0)
        except Exception as e:
            log.warning("replace marker removal for %s failed (it expires on its own): %s", jid, e)

    async def _publish_phase(self, jid: str, st: dict, ttl: float) -> None:
        """Draining and retiring must be visible to every gateway and still owned by
        this operation before anything acts on them (review 2026-09-17: a failed marker
        write let peers keep routing to a predecessor that was then deleted)."""
        for attempt in range(1, self._PUBLISH_ATTEMPTS + 1):
            if await self._replace_extend(jid, st, ttl + 600.0) and await self._replace_marker_write(jid, st, ttl):
                return
            if attempt < self._PUBLISH_ATTEMPTS:
                await asyncio.sleep(5)
        raise RuntimeError(f"could not publish phase {st.get('phase')} for {jid} "
                           f"(shared marker write or lease extension failed {self._PUBLISH_ATTEMPTS}x)")

    def _peer_health_urls(self) -> list[str]:
        urls = [u for u in (getattr(self.cfg, "peer_health_urls", None) or []) if u]
        fp = getattr(self.cfg, "failover_peer_health_url", "") or ""
        if fp and fp not in urls:
            urls.append(fp)
        return urls

    async def _peer_inflight(self, jid: str, urls: list[str]) -> tuple[int, list[str]]:
        """Requests in flight on `jid` at the OTHER gateways (their /health routing.inflight).
        v0.3.46: only a 200 reply with the expected counters and a process id counts; any
        other reply marks the peer unknown (a 503 error body is not 'zero requests')."""
        if not urls:
            return 0, []
        total, unknown = 0, []
        async with httpx.AsyncClient(verify=False, timeout=8.0) as client:
            for u in urls:
                try:
                    r = await client.get(u)
                    d = r.json() if r.status_code == 200 else None
                    inflight = ((d or {}).get("routing") or {}).get("inflight")
                    pid = ((d or {}).get("process") or {}).get("pid")
                    if not isinstance(inflight, dict) or not isinstance(pid, int):
                        unknown.append(u)
                        continue
                    total += int(inflight.get(jid, 0) or 0)
                except Exception:
                    unknown.append(u)
        return total, unknown

    def replacements_status(self, *, public=False) -> dict:
        """/health view: replacements run by this process, plus live ones another gateway holds a marker for."""
        view = {k: dict(v) for k, v in self._replacements.items()}
        for jid, m in self._shared_replace.items():
            if jid not in view:
                if m.get("phase") == "prewalltime_failed" and self.prewalltime_failed(jid) is None:
                    continue                    # obsolete: no record behind it (lease mode)
                view[jid] = {**m, "via": "marker"}
        for jid, alert in self._prewalltime_alerts.items():
            if jid not in view:
                view[jid] = dict(alert)
        for key, source in (("prewalltime_retry", self._prewalltime_retry),
                            ("prewalltime_deferred", self._prewalltime_deferrals)):
            for jid, rec in source.items():
                rec = {k: v for k, v in rec.items() if k != "next_at_monotonic"}
                if jid in view:
                    view[jid][key] = rec
                else:
                    view[jid] = {**rec, "phase": key}
        if public:
            for record in view.values():
                record.pop("verification_profile", None)
                record.pop("verification_nonce", None)
                if record.get("approval"):
                    record["approval"] = {k: v for k, v in record["approval"].items() if k != "actor"}
        return view

    # ---- v0.3.46: submit claims tracked per PBS job --------------------------
    # A cohost submit claims the marker/lease of every sibling model, and the
    # pre-walltime and cancelled-request paths keep their claim on purpose. None of
    # them was released when the job later failed, so a dead job's claims read as
    # "submission already in flight" for cold_start_max+60 s (course-101 15:58-16:05,
    # 2026-09-17). Claims are now recorded against the job and released once PBS
    # says the job ended or failed to start, or once every claimed model is ready.
    async def _cleanup_step(self, coro, what: str, timeout: float = 15.0) -> "BaseException | None":
        """Run a cleanup step so a cancelled caller (a client disconnect cancels at the
        first await) cannot strand it: the work is shielded and finishes in the background
        even if we stop waiting. Returns None when it finished here, otherwise what stopped
        it — a cleanup failure never replaces the error the caller is already handling."""
        task = asyncio.ensure_future(coro)

        def _log(t: "asyncio.Task") -> None:
            if t.cancelled():
                log.error("%s was cancelled; it may need a manual cleanup", what)
                return
            exc = t.exception()
            if exc is not None:
                log.error("%s failed: %r", what, exc)
        task.add_done_callback(_log)
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout)
            return None
        except asyncio.TimeoutError as e:
            log.warning("%s did not finish within %.0fs; it continues in the background", what, timeout)
            return e
        except asyncio.CancelledError as e:
            log.warning("%s: the caller went away; finishing it in the background", what)
            return e
        except Exception as e:                      # already logged by the callback
            return e

    def _untrack_claim(self, served: str, payload: dict | None) -> None:
        """An explicitly released claim is no longer the job's to release later (v0.3.47)."""
        cid = (payload or {}).get("claim_id")
        for jid, entry in list(self._job_claims.items()):
            claims = entry.get("claims") or {}
            cur = claims.get(served)
            if cur is not None and (cur is payload or (cid and cur.get("claim_id") == cid)):
                claims.pop(served, None)
                if not claims:
                    self._job_claims.pop(jid, None)

    def _track_claim(self, jid, served: str, payload: dict | None) -> None:
        if not jid or not payload:
            return
        # v0.3.50: only a PBS id has a ".PBS_SERVER" suffix to strip. Stripping a synthetic key
        # ("nojob:glm-5.3:<claim>") collapsed claims of models that share a prefix.
        short = str(jid) if str(jid).startswith("nojob:") else str(jid).split(".")[0]
        entry = self._job_claims.setdefault(short, {"at": time.monotonic(), "claims": {}})
        entry["claims"][served] = payload

    async def _release_job_claims(self, jid_short: str, why: str) -> int:
        entry = self._job_claims.pop(jid_short, None) or {}
        claims = dict(entry.get("claims") or {})
        released: list[str] = []
        kept: dict[str, dict] = {}
        try:
            for served, payload in claims.items():
                try:
                    ok = await self.release_submit_marker(served, payload)
                except Exception as e:
                    log.warning("release of %s's submit claim for job %s failed: %s", served, jid_short, e)
                    ok = False
                (released.append(served) if ok else kept.setdefault(served, payload))
        except BaseException:
            # v0.3.49: a cancelled sweep must not drop what it has not released yet.
            for served, payload in claims.items():
                if served not in released:
                    kept.setdefault(served, payload)
            self._job_claims[jid_short] = {"at": entry.get("at", time.monotonic()), "claims": kept}
            raise
        if kept:
            # v0.3.48: a half-released claim keeps blocking boots; keep it for the next sweep.
            self._job_claims[jid_short] = {"at": entry.get("at", time.monotonic()), "claims": kept}
            log.warning("job %s: %d submit claim(s) not released yet (%s); the sweep will retry: %s",
                        jid_short, len(kept), why, sorted(kept))
        if released:
            log.info("released %d submit claim(s) of job %s (%s): %s", len(released), jid_short, why, sorted(released))
        return len(released)

    async def _sweep_job_claims(self) -> int:
        if not self._job_claims:
            return 0
        cache = await self.refresh()
        released = 0
        for jid, entry in list(self._job_claims.items()):
            ttl = float(max([self.cold_start_seconds(m) for m in (entry.get("claims") or {})]
                            or [self.cfg.cold_start_max_seconds])) + 120.0
            if time.monotonic() - entry.get("at", 0) > ttl:
                self._job_claims.pop(jid, None)        # the claims have expired on their own
                continue
            if jid.startswith("nojob:"):
                # v0.3.49: a claim whose submit never happened (compensation interrupted).
                released += await self._release_job_claims(jid, "claim with no job")
                continue
            ready = {w.served_model_name for w in cache.values() if self._jid(w) == jid and w.state == "ready"}
            if set(entry.get("claims") or {}) <= ready:
                released += await self._release_job_claims(jid, "every claimed model is ready")
                continue
            status = await self.pbs_job_status(jid)
            if status and (status.get("state") == "E" or self._start_failure(status)):
                released += await self._release_job_claims(jid, f"PBS job state {status.get('state')}")
        return released

    async def replace_worker(self, jobid_short: str,
                             drain_timeout_seconds: int | None = None, *,
                             verify_only: bool = False, pre_walltime: bool = False) -> dict:
        """Start a make-before-break replacement of a READY worker (v0.3.43; hardened 44/46).

        Returns once the successor is submitted; the boot wait, reroute, drain and qdel
        run in a background task: submitting -> booting -> draining -> retiring -> done | failed.
        Raises LookupError (unknown worker), ValueError (bad id) or RuntimeError (refused:
        not ready, passive/draining gateway, already in progress, submit in flight, the
        successor would not carry every model, the successor would queue, no lease).
        """
        if not jobid_short.isdigit():
            raise ValueError(f"jobid must be numeric (got {jobid_short!r})")
        if pre_walltime and verify_only:
            raise ValueError("pre_walltime cannot be combined with verify_only")
        if self.cfg.passive:
            raise RuntimeError("passive gateway — replacements run on the primary")
        if getattr(self, "draining", False):
            raise RuntimeError("gateway instance is draining for a hand-over; retry in a minute")
        await self.job_control.require()
        # One initiation at a time in this process: the checks below and the submit
        # must not interleave with a second request for the same job (review 2026-09-17).
        async with self._replace_lock:
            await self.job_control.require()
            cur = self._replacements.get(jobid_short)
            if cur and cur.get("phase") not in self._REPLACE_TERMINAL:
                raise RuntimeError(f"replacement of {jobid_short} already in progress "
                                   f"(phase={cur['phase']}, successor={cur['new']})")
            if not pre_walltime:
                # an explicit operator replacement is the retry that lifts a suppression
                self._forget_prewalltime(jobid_short)
                await self._release_unpersisted_prewalltime_lease(jobid_short)
                await self._prewalltime_record_clear(jobid_short)
            cache = await self.refresh(force=True)
            pending = self.retire_pending(jobid_short)
            if pending is not None:
                # v0.5.3: a new replacement would boot ANOTHER successor; the failed one's
                # successor already serves and only the predecessor's retirement is missing
                raise RuntimeError(f"the replacement of {jobid_short} failed at retiring and its successor "
                                   f"{pending.get('new')} serves; finish it with POST /v1/admin/workers/"
                                   f"{jobid_short}/retire (a new replacement would boot another successor)")
            if pre_walltime:
                from .db import leases as L
                try:
                    suppressed = await self._prewalltime_suppression(jobid_short)
                except L.LeaseError as e:
                    raise RuntimeError(f"cannot read the pre-walltime suppression record for {jobid_short} "
                                       f"(Postgres: {e}); not renewing")
                if suppressed is not None:
                    raise RuntimeError(f"pre-walltime replacement of {jobid_short} suppressed: {suppressed.get('alert')}")
            shared = self._shared_replace.get(jobid_short)
            if shared and shared.get("phase") not in self._REPLACE_TERMINAL + ("prewalltime_failed",):
                raise RuntimeError(f"replacement of {jobid_short} already in progress on "
                                   f"{shared.get('gateway_id')} (phase={shared.get('phase')}, "
                                   f"successor={shared.get('new')})")
            # past the suppression check, a failure marker is cleared (operator retry) or
            # obsolete (lease mode: no record behind it); it would also refuse our own marker
            if shared and shared.get("phase") == "prewalltime_failed":
                await self._replace_marker_remove(jobid_short, shared.get("op"))
            olds = [w for w in cache.values() if self._jid(w) == jobid_short]
            if not olds:
                raise LookupError(f"worker {jobid_short} not in registry")
            unready = [f"{w.served_model_name}={w.state}" for w in olds if w.state != "ready"]
            if unready:
                raise RuntimeError(f"worker {jobid_short} is not ready ({', '.join(unready)}); "
                                   f"use DELETE /v1/workers/{jobid_short} instead")
            group_name = olds[0].group
            grp = self.cfg.groups.get(group_name)
            models = sorted({w.served_model_name for w in olds})
            no_spec = [m for m in models if m not in self.cfg.models]
            if no_spec:
                raise RuntimeError(f"no model spec for {', '.join(no_spec)}; cannot submit a successor")
            spec = self.cfg.models[models[0]]
            successor = [s.served_name for s in self._submit_specs(spec, grp)]
            dropped = [m for m in models if m not in successor]
            if dropped:
                raise RuntimeError(f"job {jobid_short} serves {', '.join(models)} but a successor for group "
                                   f"{group_name} would serve only {', '.join(successor)}; the replacement "
                                   f"would drop {', '.join(dropped)}")
            from .verification import Settings, applies as verification_applies, binding
            verify_cfg = getattr(self.cfg, "replacement_verification", Settings())
            verify_enabled = verification_applies(verify_cfg, group_name, spec.served_name)
            if verify_only and not verify_enabled:
                raise ValueError("verify_only requires replacement verification enabled for this group and model")
            verification_profile = None
            if verify_enabled:
                if len(successor) != 1 or self.worker_auth.launch_decision(grp, [spec]) != "keyed":
                    raise ValueError("verification requires a single-model keyed launch")
                verification_profile = self._make_verification_profile(spec, grp, verify_cfg)
            for m in successor:
                if await self.find_pending_submit(m):
                    raise RuntimeError(f"a submit for {m} is already in flight; retry once it lands")
            # The successor runs BESIDE the predecessor. If the project cap or the queue
            # has no room for both, it queues until the start deadline cancels it
            # (course-101 59192 -> 67384, 2026-09-17 15:48): refuse up front instead.
            cap = await self.pbs_capacity(spec, grp)
            decision = cap.get("decision") or ("allowed" if cap.get("ok", True) else "refused")
            if decision == "refused":
                raise RuntimeError(
                    f"a successor for job {jobid_short} would queue, not start ({cap.get('reason')}): "
                    f"{cap.get('detail')}. A replacement needs room for the old and the new worker at once; "
                    f"free capacity first, or DELETE /v1/workers/{jobid_short} and let the next request "
                    f"boot a new worker (that leaves a gap)")
            if decision == "unknown":
                # v0.3.59: unknown is not "would queue" -- a measurement failed. Proceed as
                # the unknown policy says: make-before-break keeps the predecessor serving
                # until the successor is ready; the successor's own admission check counts
                # the unknown, and a successor that queues fails the replacement, not the old worker.
                log.warning("replace %s: capacity unknown (%s) -- proceeding; backstop: %s",
                            jobid_short, cap.get("detail"), self.unknown_backstop())
            if drain_timeout_seconds is None:
                drain_timeout_seconds = getattr(self.cfg, "graceful_shutdown_seconds", None)
            drain = max(0, int(300 if drain_timeout_seconds is None else drain_timeout_seconds))
            gateway_id = str(getattr(self.cfg, "gateway_id", "") or "")
            st = {"old": jobid_short, "new": None, "served": spec.served_name, "models": models,
                  "group": group_name, "phase": "submitting", "gateway_id": gateway_id,
                  "op": f"{gateway_id or 'gw'}#{os.urandom(6).hex()}",
                  "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "drain_timeout_seconds": drain, "inflight_at_retire": None,
                  "peer_inflight_at_retire": None, "peers_unreachable": [],
                  "qdel": None, "error": None, "failed_at": None, "successor": None,
                  "updated_at": None}
            if verification_profile is not None:
                baseline = await self._verified_baseline_for(olds[0]) if pre_walltime else None
                auto_approve = bool(
                    pre_walltime
                    and (not olds[0].model or olds[0].model == spec.name)
                    and baseline is not None
                    and baseline.get("config_digest") == verification_profile["config_digest"]
                )
                st.update(verification_profile=verification_profile, verification_nonce=os.urandom(16).hex(),
                          verify_only=verify_only, pre_walltime=bool(pre_walltime),
                          predecessor_binding=binding(olds[0]), predecessor_baseline=baseline,
                          auto_approve=auto_approve, verification=None, approval=None)
            # v0.5.14: the model's own readiness deadline and verification times, resolved once
            # and kept on the operation, so the boot wait, the lease/marker TTLs, the worker's
            # quarantine deadline and the approval window all use the same numbers
            cold_start = self.cold_start_seconds(spec.served_name, group_name)
            verify_timeout, approval_window = self.verification_timing(spec.served_name, group_name, verify_cfg)
            st.update(cold_start_max_seconds=cold_start)
            if verification_profile is not None:
                st.update(verification_timeout_seconds=verify_timeout, approval_seconds=approval_window)
            boot_ttl = float(cold_start) + float(drain) + 600.0
            if verification_profile is not None:
                boot_ttl += verify_timeout + approval_window
            held = await self._replace_claim(jobid_short, st, boot_ttl)
            if held is not None:
                raise RuntimeError(f"replacement of {jobid_short} already in progress on "
                                   f"{held.get('gateway_id')} (phase={held.get('phase')}, "
                                   f"successor={held.get('new')})")
            try:
                payload = await self.claim_submit_marker(spec.served_name)
            except BaseException:
                await self._replace_release(jobid_short, st)
                raise
            try:
                if verification_profile is None:
                    new_jid = await self._submit(spec, grp, reason="replacement")
                else:
                    new_jid = await self._submit(spec, grp, reason="replacement", verification={
                        "operation": st["verification_nonce"], "model_sha256": verification_profile["model_sha256"],
                        "runtime_files": verification_profile["runtime_files"],
                        "deadline_seconds": verify_timeout + approval_window + 120})
            except BaseException:
                await self.release_submit_marker(spec.served_name, payload)
                await self._replace_release(jobid_short, st)
                raise
            st["new"] = str(new_jid).split(".")[0]
            st["phase"] = "booting"
            self._reserved.add(st["new"])
            self._track_claim(st["new"], spec.served_name, payload)
            self._replacements[jobid_short] = st
            if not await self._replace_marker_write(jobid_short, st, boot_ttl):
                log.warning("replace_worker(%s): booting marker not written; routing is unaffected until draining",
                            jobid_short)
            log.info("replace_worker(%s): successor %s submitted for %s [%s]; waiting for ready",
                     jobid_short, st["new"], ",".join(models), group_name)
            task = asyncio.create_task(self._replace_finish(st, payload, drain))
            self._replacement_tasks[jobid_short] = task
            task.add_done_callback(lambda _t, k=jobid_short: self._replacement_tasks.pop(k, None))
            return dict(st)

    async def _successor_ready(self, models: list[str], new_jid: str, force: bool = False, *, quarantined=False) -> dict[str, "WorkerInfo"]:
        """The successor's ready models from ONE registry snapshot. v0.3.47: refreshing
        per model could assemble "all ready" from snapshots that never agreed."""
        cache = await self.refresh(force=force)
        want = set(models)
        ready: dict[str, WorkerInfo] = {}
        for w in cache.values():                 # v0.4.0: an unconfirmed identity successor is not ready
            if (self._jid(w) == new_jid and w.served_model_name in want and w.state == ("verifying" if quarantined else "ready")
                    and w.host and w.host != "pending" and not self._identity_unconfirmed(w)):
                ready[w.served_model_name] = w
        return ready

    async def _drain_job(self, jid: str, drain: int, peers: list[str], check=None) -> tuple[int, int, list[str]]:
        """Wait until nothing is in flight on `jid` here and at every peer, bounded by
        `drain` seconds. With peers, one registry refresh + 5 s passes first so they have
        read the current marker before a zero counts. `check()` runs every tick and may
        raise to abort. Returns (here, at peers, unreachable peers) at the end."""
        settle = min(float(drain), float(getattr(self.cfg, "registry_cache_seconds", 5) or 0) + 5.0) if peers else 0.0
        start = time.monotonic()
        while True:
            if check is not None:
                await check()
            local = self._inflight.get(jid, 0)
            peer, unknown = await self._peer_inflight(jid, peers)
            elapsed = time.monotonic() - start
            if local == 0 and peer == 0 and not unknown and elapsed >= settle:
                return local, peer, unknown
            if elapsed >= drain:
                return local, peer, unknown
            await asyncio.sleep(5)

    def _ready_models_of(self, cache: dict, jid: str) -> set[str]:
        return {w.served_model_name for w in cache.values()
                if self._jid(w) == jid and w.state == "ready" and w.host and w.host != "pending"}

    def _alternatives_missing(self, cache: dict, models: list[str], new_jid: str,
                              group_name: str | None) -> list[str]:
        """Models with no OTHER ready worker THIS GROUP may route to.

        v0.3.49: routing is group-scoped (own group + consented providers), so another
        tenant's worker of the same model is not an alternative — cancelling on its
        account took a tenant's last usable worker away."""
        accept = self._accept_groups(group_name)
        missing = []
        for m in models:
            if not any(self._jid(w) != new_jid and w.served_model_name == m and w.state == "ready"
                       and w.host and w.host != "pending"
                       and (accept is None or w.group in accept)
                       for w in cache.values()):
                missing.append(m)
        return missing

    def _keep_successor(self, st: dict, why: str) -> None:
        self._reserved.discard(st["new"])          # it is (or becomes) a normal worker
        st["successor"] = why
        log.error("replace_worker(%s): keeping successor %s — %s", st["old"], st["new"], why)

    async def _roll_back_successor(self, st: dict, drain: int, peers: list[str]) -> None:
        """Back to the predecessor without cutting anyone off (v0.3.47; conditional since
        v0.3.48; v0.3.49 closes the "not ready now" and group-scope holes).

        Cancel outright ONLY a successor with no evidence of having served: never seen
        ready, nothing in flight here or at any peer, and every peer answered. Otherwise
        the coordinated path runs — publish rolling_back, drain, re-check — and the
        successor is KEPT whenever it is the only worker this group can route to, the
        rollback state cannot be published, or ownership of the replacement is gone.
        """
        old_jid, new_jid = st["old"], st["new"]
        models = list(st.get("models") or [st["served"]])
        group_name = st.get("group")
        self._retiring.discard(old_jid)                  # the predecessor is routable again at once
        cache = await self.refresh(force=True)
        serving = self._ready_models_of(cache, new_jid)
        here = self._inflight.get(new_jid, 0)
        peer, unknown = await self._peer_inflight(new_jid, peers)
        # v0.3.50: readiness of ANY model counts as evidence (a cohost successor whose
        # first model went ready may already have taken peer traffic), and ownership is
        # confirmed before a cancellation — another operation may have taken this job over.
        never_served = (not serving and not st.get("successor_ready_at")
                        and not st.get("first_ready_at") and not here and not peer and not unknown)
        if never_served:
            if not await self._replace_extend(old_jid, st, float(drain) + 300.0):
                self._keep_successor(st, "left running: replacement ownership was lost before it could "
                                         "be cancelled; the new owner decides its fate")
                return
            rc, msg = await self._qdel(new_jid)
            st["successor"] = f"cancelled before it served (qdel rc={rc}: {msg or 'ok'})"
            log.error("replace_worker(%s): successor %s %s", old_jid, new_jid, st["successor"])
            return
        missing = self._alternatives_missing(cache, models, new_jid, group_name)
        if missing:
            self._keep_successor(st, f"kept: the only ready worker {group_name or 'the group'} can use "
                                     f"for {', '.join(missing)}")
            return
        st["phase"] = "rolling_back"
        self._reserved.add(new_jid)
        published = False
        for attempt in range(1, self._PUBLISH_ATTEMPTS + 1):
            if (await self._replace_extend(old_jid, st, float(drain) + 600.0)
                    and await self._replace_marker_write(old_jid, st, float(drain) + 300.0)):
                published = True
                break
            if attempt < self._PUBLISH_ATTEMPTS:
                await asyncio.sleep(5)
        if not published:
            self._keep_successor(st, "left running: the rollback state could not be published (peers may "
                                     "still route to it); cancel it by hand once traffic has moved")
            return

        # v0.3.49: the predecessor can die WHILE the successor drains. Re-check every
        # tick, and once more immediately before the qdel.
        async def alternatives_still_there() -> None:
            gone = self._alternatives_missing(await self.refresh(), models, new_jid, group_name)
            if gone:
                raise _RollbackAbort(", ".join(gone))

        try:
            here, peer, unknown = await self._drain_job(new_jid, drain, peers, check=alternatives_still_there)
        except _RollbackAbort as e:
            self._keep_successor(st, f"kept: it became the only ready worker {group_name or 'the group'} "
                                     f"can use for {e} while draining")
            return
        final = self._alternatives_missing(await self.refresh(force=True), models, new_jid, group_name)
        if final:
            self._keep_successor(st, f"kept: it is the only ready worker {group_name or 'the group'} can use "
                                     f"for {', '.join(final)}")
            return
        st["successor_inflight_at_cancel"] = {"here": here, "peers": peer, "unreachable": unknown}
        if here or peer or unknown:
            log.warning("replace_worker(%s): successor %s still had in-flight requests at the drain timeout "
                        "(here=%d, peers=%d, unreachable=%s); cancelling anyway", old_jid, new_jid, here, peer, unknown)
        if not await self._replace_extend(old_jid, st, float(drain) + 300.0):
            self._keep_successor(st, "left running: replacement ownership was lost during the drain; "
                                     "the new owner decides its fate")
            return
        rc, msg = await self._qdel(new_jid)
        st["successor"] = f"cancelled after drain (qdel rc={rc}: {msg or 'ok'})"
        log.error("replace_worker(%s): successor %s %s", old_jid, new_jid, st["successor"])

    def _make_verification_profile(self, spec, group, settings):
        from .verification import profile, digest
        expected = profile(spec, group, settings)
        fp = self.worker_auth.local_fingerprint()
        if not fp or self.worker_auth.launch_decision(group, [spec]) != "keyed":
            raise RuntimeError("verification requires valid worker-key configuration")
        tracker = getattr(self, "priority", None)
        expected["priority"] = bool(tracker and tracker.launches_with_priority(group.name, [spec]))
        expected["config_digest"] = digest({"profile": expected, "worker_auth": str(self.cfg.worker_auth),
                                            "key_fingerprint": fp, "priority": str(getattr(self.cfg, "priority", None))})
        return expected

    def _current_verification_profile(self, st):
        if self.cfg.passive or self.draining:
            raise RuntimeError("only the active, non-draining gateway can approve cutover")
        from .verification import applies as verification_applies
        settings = self.cfg.replacement_verification
        if not verification_applies(settings, st["group"], st["served"]):
            raise RuntimeError("verification configuration changed; start a new verification")
        return self._make_verification_profile(self.cfg.models[st["served"]], self.cfg.groups[st["group"]], settings)

    async def approve_verification(self, jid, operation, report_id, actor, *, reject=False):
        """Approval is a compare-and-set for one operation/report, never a reusable pass."""
        from .verification import binding
        async with self._replace_lock:
            st = self._replacements.get(jid)
            event = self._verification_events.get(jid)
            if not st or st.get("phase") != "awaiting_approval" or event is None:
                raise RuntimeError("no live verification awaiting approval on this gateway")
            report = st.get("verification") or {}
            if st["op"] != operation or report.get("report_id") != report_id or st.get("approval"):
                raise RuntimeError("operation/report changed or already decided")
            if not report.get("ok") or time.time() >= st["approval_deadline_epoch"]:
                raise RuntimeError("verification failed or approval expired")
            expected = self._current_verification_profile(st)
            if expected["config_digest"] != report["config_digest"]:
                raise RuntimeError("configuration changed after verification")
            current = await self._successor_ready(st["models"], st["new"], force=True, quarantined=True)
            if len(current) != 1 or binding(current[st["served"]]) != report["binding"]:
                raise RuntimeError("worker incarnation changed after verification")
            if not await self._replace_extend(jid, st, 600):
                raise RuntimeError("replacement ownership lost")
            await self.job_control.require()
            # The replacement task can expire/clean up while any await above
            # is in progress; the endpoint lock does not serialize that task.
            if (st.get("phase") != "awaiting_approval"
                    or self._verification_events.get(jid) is not event
                    or time.time() >= st["approval_deadline_epoch"]):
                raise RuntimeError("verification ended or approval expired")
            if self._current_verification_profile(st)["config_digest"] != report["config_digest"]:
                raise RuntimeError("configuration changed after verification")
            st["approval"] = {"actor": actor, "approved": not reject, "at_epoch": time.time(),
                              "report_id": report_id, "operation": operation}
            log.info("replacement verification %s by %s: job=%s operation=%s report=%s",
                     "rejected" if reject else "approved", actor, jid, operation, report_id)
            event.set()
            return {"accepted": True, "approved": not reject, "operation": operation, "report_id": report_id}

    async def _run_worker_verification(self, worker, expected, timeout):
        from .verification import run_suite
        local = self._pick_local_port()
        key = self.worker_bearer(worker)
        if not key:
            raise RuntimeError("no worker key available for verification")
        opened = False
        try:
            # This tunnel never enters _forwards or changes user routing.
            await asyncio.wait_for(self.ssh.open_forward(local, worker.host, int(worker.port)), 15)
            opened = True
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{local}", timeout=30,
                                         trust_env=False, follow_redirects=False) as client:
                return await run_suite(client, expected, key, worker, timeout=timeout)
        finally:
            if opened:
                try:
                    await asyncio.wait_for(self.ssh.cancel_forward(local, worker.host, int(worker.port)), 10)
                except Exception:
                    log.warning("verification tunnel cleanup failed for job %s", self._jid(worker))

    async def _cancel_quarantined(self, st):
        """Confirm cleanup of the never-released candidate. Failure leaves it quarantined."""
        st["cleanup_pending"] = True
        if not await self._replace_extend(st["old"], st, 600):
            raise RuntimeError("ownership lost; quarantined job left for the current owner")
        result = await self.stop_worker(st["new"])
        st["successor_cleanup"] = result
        if not result.get("stopped"):
            raise RuntimeError("quarantined successor cancellation unconfirmed")
        st["cleanup_pending"] = False

    async def _check_verification_launch_files(self, verification):
        # An older head launcher ignores the new environment fields and would publish
        # ready immediately. Refuse the submit unless its quarantine implementation matches.
        expected = {name: value for name, value in verification["runtime_files"].items()
                    if name.startswith(("pbs/", "scripts/"))}
        script = "import hashlib,json,pathlib,sys; root=pathlib.Path(sys.argv[1]); names=json.loads(sys.argv[2]); print(json.dumps({n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}))"
        rc, out, _ = await self.ssh.exec_remote(
            ["python3", "-c", script, self.cfg.cluster_llm_gateway_home, json.dumps(list(expected))], timeout=15)
        try:
            matches = rc == 0 and json.loads(out) == expected
        except (ValueError, TypeError):
            matches = False
        if not matches:
            raise RuntimeError("head verification launch files differ; refusing unquarantined submit")

    def _verified_permit_payload(self, st, worker):
        from .verification import binding

        return {
            "operation": st["verification_nonce"],
            "model_sha256": st["verification_profile"]["model_sha256"],
            "config_digest": st["verification_profile"]["config_digest"],
            "binding": binding(worker),
            "report_id": st["verification"]["report_id"],
            "approval": st["approval"],
        }

    async def _release_verified_worker(self, st, worker):
        """Publish a private, incarnation-bound permit; the job alone writes ready."""
        payload = self._verified_permit_payload(st, worker)
        path = f"{self.cfg.cluster_registry_dir}/{st['new']}.verify-approved"
        script = """import json,os,sys,tempfile
path=sys.argv[1]
payload=json.loads(sys.argv[2])
fd,tmp=tempfile.mkstemp(prefix='.verify-',dir=os.path.dirname(path))
try:
    with os.fdopen(fd,'w') as f:
        json.dump(payload,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
finally:
    if os.path.exists(tmp): os.unlink(tmp)
"""
        rc, _, _ = await self._job_exec(self.ssh, ["python3", "-c", script, path, json.dumps(payload)], timeout=15)
        if rc:
            raise RuntimeError("could not publish worker verification permit")

    async def _read_verified_permit(self, jid: str) -> dict | None:
        """Read a private, incarnation-bound verification permit from shared storage."""
        path = f"{self.cfg.cluster_registry_dir}/{jid}.verify-approved"
        script = """import json,os,stat,sys
path=sys.argv[1]
try:
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|os.O_NONBLOCK)
except OSError:
    raise SystemExit(1)
with os.fdopen(fd,'r',encoding='utf-8') as f:
    st=os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or (st.st_mode & 0o077):
        raise SystemExit(1)
    data=json.load(f)
if not isinstance(data,dict):
    raise SystemExit(1)
print(json.dumps(data))
"""
        rc, out, _ = await self.ssh.exec_remote(["python3", "-c", script, path], timeout=10.0)
        if rc != 0 or not (out or "").strip():
            return None
        try:
            data = json.loads(out)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    async def _verified_baseline_for(self, worker: WorkerInfo) -> dict | None:
        """Return verified launch baseline attested for this exact worker incarnation, or None."""
        from .verification import binding

        jid = self._jid(worker)
        expected_binding = binding(worker)
        rec = self._verified_digests.get(jid)
        if not isinstance(rec, dict) or rec.get("binding") != expected_binding:
            rec = await self._read_verified_permit(jid)
            if isinstance(rec, dict) and rec.get("binding") == expected_binding:
                self._verified_digests[jid] = rec
            else:
                return None
        digest = rec.get("config_digest")
        report_id = rec.get("report_id")
        approval = rec.get("approval")
        if (
            not isinstance(digest, str)
            or not digest
            or not isinstance(report_id, str)
            or not report_id
            or not isinstance(approval, dict)
            or approval.get("approved") is not True
        ):
            return None
        return dict(rec)

    async def _verify_before_cutover(self, st, ready, drain):
        from .verification import binding
        settings = self.cfg.replacement_verification
        verify_timeout = int(st.get("verification_timeout_seconds") or settings.timeout_seconds)
        approval_window = int(st.get("approval_seconds") or settings.approval_seconds)
        expected = st["verification_profile"]
        worker = ready[st["served"]]
        st["phase"] = "verifying"
        ttl = verify_timeout + approval_window + drain + 600
        await self._publish_phase(st["old"], st, ttl)
        report = await self._run_worker_verification(worker, expected, verify_timeout)
        st["verification"] = report
        if not report["ok"]:
            # verification_outcome: a verdict on the candidate (failed, rejected,
            # approval_expired); any other failure says nothing about it (_record_prewalltime_failure)
            st["verification_outcome"] = "failed"
            raise RuntimeError("replacement verification failed; see verification.checks")
        if self._current_verification_profile(st)["config_digest"] != expected["config_digest"]:
            raise RuntimeError("configuration changed during verification")
        if st["verify_only"]:
            await self._cancel_quarantined(st)
            return ready
        baseline = st.get("predecessor_baseline")
        live_baseline = self._verified_digests.get(st["old"])
        baseline_ok = (
            st.get("auto_approve")
            and isinstance(baseline, dict)
            and baseline.get("binding") == st.get("predecessor_binding")
            and baseline.get("config_digest") == expected["config_digest"]
            and bool(baseline.get("report_id"))
            and isinstance(baseline.get("approval"), dict)
            and baseline["approval"].get("approved") is True
            and (
                live_baseline is None
                or (
                    isinstance(live_baseline, dict)
                    and live_baseline.get("binding") == st.get("predecessor_binding")
                    and live_baseline.get("config_digest") == expected["config_digest"]
                )
            )
        )
        if baseline_ok:
            old_matches = [
                w for w in self._cache.values()
                if self._jid(w) == st["old"] and w.served_model_name == st["served"]
            ]
            if not old_matches or binding(old_matches[0]) != st.get("predecessor_binding"):
                baseline_ok = False
        if baseline_ok:
            if report.get("config_digest") != expected["config_digest"]:
                raise RuntimeError("configuration changed before cutover")
            current = await self._successor_ready(st["models"], st["new"], force=True, quarantined=True)
            if len(current) != 1 or binding(current[st["served"]]) != report["binding"]:
                raise RuntimeError("worker changed before cutover")
            st["approval"] = {
                "actor": "auto:pre-walltime",
                "approved": True,
                "at_epoch": time.time(),
                "report_id": report["report_id"],
                "operation": st["op"],
            }
            log.info("replacement verification auto-approved (pre-walltime, unchanged config_digest): "
                     "job=%s->%s operation=%s report=%s",
                     st["old"], st["new"], st["op"], report["report_id"])
        else:
            st["phase"] = "awaiting_approval"
            st["approval_deadline_epoch"] = report["finished_epoch"] + approval_window
            event = asyncio.Event()
            self._verification_events[st["old"]] = event
            await self._publish_phase(st["old"], st, ttl)
            try:
                await asyncio.wait_for(event.wait(), max(0, st["approval_deadline_epoch"] - time.time()))
            except asyncio.TimeoutError:
                st["verification_outcome"] = "approval_expired"
                raise
            if not st["approval"]["approved"]:
                st["verification_outcome"] = "rejected"
                raise RuntimeError("verification rejected by operator")
            if time.time() >= st["approval_deadline_epoch"]:
                st["verification_outcome"] = "approval_expired"
                raise RuntimeError("verification approval expired")
            if self._current_verification_profile(st)["config_digest"] != expected["config_digest"]:
                raise RuntimeError("configuration changed before cutover")
            current = await self._successor_ready(st["models"], st["new"], force=True, quarantined=True)
            if len(current) != 1 or binding(current[st["served"]]) != report["binding"]:
                raise RuntimeError("worker changed before cutover")
        st["phase"] = "releasing"
        await self._publish_phase(st["old"], st, drain + 600)
        # From this point a lost SSH reply may mean the job was released. Roll back via
        # the existing coordinated drain, never assume it has served no traffic.
        if self._current_verification_profile(st)["config_digest"] != expected["config_digest"]:
            raise RuntimeError("configuration changed while publishing release")
        st["verification_release_attempted"] = True
        await self._release_verified_worker(st, worker)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            current = await self._successor_ready(st["models"], st["new"], force=True)
            if current:
                if binding(current[st["served"]]) != report["binding"]:
                    raise RuntimeError("released worker changed identity")
                self._verified_digests[st["new"]] = self._verified_permit_payload(
                    st, current[st["served"]]
                )
                return current
            await asyncio.sleep(2)
        raise RuntimeError("verified worker did not acknowledge release")

    async def _replace_finish(self, st: dict, payload: dict, drain: int) -> None:
        old_jid, new_jid, primary = st["old"], st["new"], st["served"]
        models = list(st.get("models") or [primary])
        peers = self._peer_health_urls()
        marker_held = True
        qdel_confirmed = False
        try:
            # 1. Every model of the successor ready in the same snapshot (a cohost job
            #    loads them one by one, and one can die while another loads); fail fast
            #    if PBS ends or holds the job, or it stays queued past the deadline.
            #    The successor is held out of routing meanwhile (_reserved here, the
            #    booting marker at peers), so it cannot collect streams a rollback would cut.
            since = time.monotonic()
            cold_start = int(st.get("cold_start_max_seconds") or self.cold_start_seconds(primary, st.get("group")))
            deadline = since + cold_start
            tick = 0
            ready: dict[str, WorkerInfo] = {}
            while time.monotonic() < deadline:
                await asyncio.sleep(5)
                ready = await self._successor_ready(models, new_jid, quarantined=True) if st.get("verification_nonce") else await self._successor_ready(models, new_jid)
                if ready and not st.get("first_ready_at"):
                    # v0.3.50: evidence that the successor existed as a servable worker,
                    # even if the cutover never happened (a cohost job readies one by one).
                    st["first_ready_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                if len(ready) == len(models):
                    break
                tick += 1
                if tick % 6 == 0:
                    await self._check_boot_alive(primary, new_jid, since)
            if len(ready) < len(models):
                waiting = [m for m in models if m not in ready]
                raise TimeoutError(f"successor {new_jid} not ready within {cold_start}s "
                                   f"(still loading: {', '.join(waiting)})")
            if st.get("verification_nonce"):
                ready = await self._verify_before_cutover(st, ready, drain)
                if st.get("verify_only"):
                    st["phase"] = "done"
                    st["rehearsal"] = True
                    return
            await self.release_submit_marker(primary, payload)
            marker_held = False
            await self.job_control.require()
            # 2. Cutover: publish draining (marker + lease) first; only then does routing
            #    change (predecessor out, successor in) and the forwards swap.
            st["phase"] = "draining"
            st["successor_ready_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            await self._publish_phase(old_jid, st, float(drain) + 300.0)
            self._retiring.add(old_jid)
            self._reserved.discard(new_jid)
            for m in models:
                await self._open_forward(m, ready[m])
            log.info("replace_worker(%s): successor %s ready (%s); draining (in-flight=%d, timeout=%ds)",
                     old_jid, new_jid, ",".join(models), self._inflight.get(old_jid, 0), drain)

            # 3. Drain the predecessor here AND at the peers; the successor must stay
            #    ready throughout (one snapshot per tick).
            async def successor_still_ready() -> None:
                now_ready = await self._successor_ready(models, new_jid)
                lost = [m for m in models if m not in now_ready]
                if lost:
                    raise RuntimeError(f"successor {new_jid} lost readiness while draining ({', '.join(lost)})")

            local, peer, unknown = await self._drain_job(old_jid, drain, peers, check=successor_still_ready)
            st["inflight_at_retire"], st["peer_inflight_at_retire"], st["peers_unreachable"] = local, peer, unknown
            if local or peer or unknown:
                log.warning("replace_worker(%s): drain timeout (in-flight here=%d, at peers=%d, unreachable peers=%s); "
                            "retiring anyway", old_jid, local, peer, unknown)
            # 4. Retire only a predecessor whose successor is ready RIGHT NOW (fresh read),
            #    with retiring published; then a confirmed qdel.
            st["phase"] = "retiring"
            await self._retire_predecessor_now(st)
            qdel_confirmed = True
            st["phase"] = "done"
            log.info("replace_worker(%s): done; %s now serves %s", old_jid, new_jid, ",".join(models))
        except Exception as e:
            failed_at = st.get("phase")
            st["failed_at"] = failed_at
            st["failed_step"] = st.get("step")
            st["error"] = (f"{type(e).__name__}: {e}" if str(e) else type(e).__name__)
            if qdel_confirmed:
                st["predecessor"] = "retired"
            elif failed_at in ("submitting", "booting"):
                st["predecessor"] = "untouched"
            elif failed_at == "retiring":
                st["predecessor"] = self._retire_pending_note(st)
                st["retire_pending"] = True
            else:
                st["predecessor"] = "still running; routable again"
            # v0.5.3: with the traceback (the 2026-10-19 failure was a bare TimeoutError)
            log.error("replace_worker(%s): FAILED during %s%s: %s (predecessor %s)",
                      old_jid, failed_at, f" at {st['failed_step']}" if st.get("failed_step") else "",
                      st["error"], st["predecessor"], exc_info=True)
            # Back to the predecessor. A successor that never took over is drained and
            # cancelled; one that already serves while the predecessor's qdel is
            # unconfirmed (failed at retiring) is kept.
            if st.get("verification_nonce") and not st.get("verification_release_attempted"):
                try:
                    await self._cancel_quarantined(st)
                except Exception as cleanup_error:
                    st["cleanup_pending"] = True
                    st["cleanup_error"] = type(cleanup_error).__name__
            elif new_jid and failed_at in ("submitting", "booting", "draining", "releasing"):
                try:
                    await self._roll_back_successor(st, drain, peers)
                except Exception as re_:
                    st["successor"] = f"rollback failed: {type(re_).__name__}: {re_}"
                    log.error("replace_worker(%s): rollback of successor %s failed: %s", old_jid, new_jid, re_)
            st["phase"] = "failed"
            if st.get("pre_walltime") and not st.get("retire_pending"):
                self._record_prewalltime_failure(st, failed_at)
        finally:
            if st.get("phase") == "done":
                self._prewalltime_retry.pop(old_jid, None)
                self._prewalltime_deferrals.pop(old_jid, None)
            self._verification_events.pop(old_jid, None)
            self._retiring.discard(old_jid)
            self._reserved.discard(new_jid)
            if marker_held:
                try:
                    await self.release_submit_marker(primary, payload)
                except Exception:
                    pass
            if st.get("retire_pending"):
                await self._keep_retire_pending(old_jid, st)
            elif st.get("prewalltime_failed"):
                await self._keep_prewalltime_failed(old_jid, st)
            else:
                await self._replace_release(old_jid, st)
            if st.get("phase") == "failed" and new_jid:
                try:
                    await self._sweep_job_claims()
                except Exception as e:
                    log.warning("claim sweep after failed replacement of %s: %s", old_jid, e)
            st["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # ---- v0.5.3: retirement that can fail safely and be finished later --------
    # 2026-10-19 (default-group-small 67357 -> 88963): the cutover had happened, then an SSH call
    # in the retire step timed out. The failure handler made the predecessor routable
    # again and removed the shared marker, and the only retry was another replacement --
    # which boots ANOTHER successor. Now a failure after the cutover keeps the predecessor
    # out of routing everywhere (a "retire_failed" marker, 24 h) and keeps the successor;
    # POST /v1/admin/workers/{old}/retire finishes the job with the SAME successor.
    async def _retire_predecessor_now(self, st: dict) -> None:
        """Fresh readiness of the successor, retiring published, a confirmed qdel. Each
        call records its step in st["step"]; raises on any failure."""
        old_jid, new_jid = st["old"], st["new"]
        models = list(st.get("models") or [st["served"]])
        self._step(st, "retire:readiness")
        fresh = await self._successor_ready(models, new_jid, force=True)
        lost = [m for m in models if m not in fresh]
        if lost:
            raise RuntimeError(f"successor {new_jid} is not ready at retirement ({', '.join(lost)}); "
                               f"keeping {old_jid}")
        self._step(st, "retire:publish")
        # Publish the recovery exclusion before cancellation. Refresh/reconnect,
        # confirmation and cleanup together can exceed the old five-minute marker.
        # If SSH fails while parking the operation, peers still have this marker.
        await self._publish_phase(old_jid, st, self._RETIRE_FAILED_TTL)
        res = await self.stop_worker(old_jid, progress=st)
        st["qdel"] = res.get("qdel")
        if not res.get("stopped"):
            raise RuntimeError(f"qdel of {old_jid} not confirmed: {res.get('error')}")

    @staticmethod
    def _retire_pending_note(st: dict) -> str:
        sent = ("a qdel WAS attempted at " + str(st["qdel_attempted_at"])) if st.get("qdel_attempted_at") \
            else "no qdel was attempted"
        return (f"excluded from routing; its cancellation is unconfirmed ({sent}); successor {st.get('new')} "
                f"serves; finish with POST /v1/admin/workers/{st.get('old')}/retire")

    async def _keep_retire_pending(self, old_jid: str, st: dict) -> None:
        """After a failure at retiring: keep the predecessor excluded HERE (self._retiring)
        and at every peer (a retire_failed marker), release only the lease so a retire can
        claim it. If the marker cannot be written either (the SSH trouble that caused the
        failure), this gateway still excludes it, and the error says so."""
        self._retire_parked[old_jid] = time.monotonic() + self._RETIRE_FAILED_TTL
        marker = dict(st, phase="retire_failed")
        if not await self._replace_marker_write(old_jid, marker, self._RETIRE_FAILED_TTL):
            st["predecessor"] += " (WARNING: the shared marker could not be written; only this gateway excludes it)"
            log.error("replace(%s): retire_failed marker not written; peers may route to the predecessor", old_jid)
        if self.lease_mode == "off":
            return
        from .db import leases as L
        try:
            await L.release(self.cfg.postgres_dsn, self._replace_lease_key(old_jid), st["op"])
        except L.LeaseError as e:
            log.warning("replace lease release for %s failed (it expires on its own): %s", old_jid, e)

    def retire_pending(self, jobid_short: str) -> "dict | None":
        """The failed-at-retiring operation for this predecessor (this gateway's record while
        its parking lasts, else a live retire_failed marker from any gateway), or None."""
        cur = self._replacements.get(jobid_short)
        if (cur and cur.get("retire_pending") and cur.get("phase") == "failed" and cur.get("new")
                and self._retire_parked.get(jobid_short, 0) > time.monotonic()):
            return cur
        m = self._shared_replace.get(jobid_short)
        if m and m.get("phase") == "retire_failed" and m.get("new"):
            return m
        return None

    # ---- pre-walltime renewals that fail (review of 462bab0) ---------------------
    # Only a verdict on the candidate suppresses automatic renewal: a failed report, an
    # operator rejection, an approval that ran out. Anything else (boot crash, cold-start
    # timeout, a lost marker/lease, SSH) says nothing about the candidate; it is retried after
    # a back-off and suppresses only after _PREWALLTIME_RETRY_LIMIT failures in a row. The
    # count lives in this process (a restart starts again); the lead window bounds the cost.
    def _record_prewalltime_failure(self, st: dict, failed_at) -> None:
        old_jid = st["old"]
        outcome = st.get("verification_outcome")
        if outcome == "failed":
            report = st.get("verification") if isinstance(st.get("verification"), dict) else {}
            bad = sorted(str(c.get("name")) for c in report.get("checks") or ()
                         if isinstance(c, dict) and not c.get("ok") and c.get("name"))
            reason, why = "verification_failed", f"verification failed ({', '.join(bad) or 'see verification.checks'})"
        elif outcome == "rejected":
            # never the actor: public /health strips approvers
            reason, why = "rejected", "candidate rejected by an operator"
        elif outcome == "approval_expired":
            reason, why = "approval_expired", "candidate not approved before the approval deadline"
        else:
            attempts = int((self._prewalltime_retry.get(old_jid) or {}).get("attempts") or 0) + 1
            if attempts < self._PREWALLTIME_RETRY_LIMIT:
                backoff = self._PREWALLTIME_RETRY_BACKOFF * attempts
                self._prewalltime_retry[old_jid] = {
                    "old": old_jid, "new": st.get("new"), "served": st.get("served"), "group": st.get("group"),
                    "attempts": attempts, "failed_at": failed_at, "error": st.get("error"),
                    "next_at_monotonic": time.monotonic() + backoff,
                    "next_attempt_at": (datetime.now(timezone.utc) + timedelta(seconds=backoff)).isoformat(timespec="seconds"),
                    "alert": (f"pre-walltime renewal failed at {failed_at} (attempt {attempts} of "
                              f"{self._PREWALLTIME_RETRY_LIMIT}); retrying after {int(backoff)} s"),
                }
                log.error("pre-walltime renewal of %s (%s) failed at %s (attempt %d of %d): %s; retrying after %ds",
                          old_jid, st.get("served"), failed_at, attempts, self._PREWALLTIME_RETRY_LIMIT,
                          st.get("error"), int(backoff))
                return
            reason, why = "retry_limit", f"renewal failed {attempts} times in a row (last at {failed_at}: {st.get('error')})"
        self._prewalltime_retry.pop(old_jid, None)
        st["alert"] = f"pre-walltime {why}; auto-retry suppressed"
        st["suppressed_reason"] = reason
        st["prewalltime_failed"] = True
        log.error("pre-walltime replacement alert for %s (%s): %s", old_jid, st.get("served"), st["alert"])

    def _prewalltime_record_key(self, jid: str) -> str:
        return f"{self._PREWALLTIME_RECORD_PREFIX}{jid}"

    async def _prewalltime_record_put(self, old_jid: str, st: dict) -> str:
        """Lease mode: write the authoritative suppression record, FENCED by the operation's
        authority: in one statement, and only while its replace:<old> lease is still its own
        and unexpired. An operation whose lease expired (Postgres was down longer than the
        lease) or was taken over must not suppress anything (review of 26b7f51: an operator
        clear in between was undone, for 90 days). Returns "recorded" (by us, or a record of
        another operation already exists), "unfenced" (no authority: nothing written) or
        "error" (Postgres did not answer)."""
        from .db import leases as L
        try:
            ok, holder = await L.acquire_fenced(
                self.cfg.postgres_dsn, self._prewalltime_record_key(old_jid),
                self._prewalltime_owner(st.get("op")), self._PREWALLTIME_RECORD_TTL,
                fence=self._replace_lease_key(old_jid), fence_owner=str(st.get("op") or ""),
                grp=st.get("group"))
        except L.LeaseError as e:
            log.error("replace(%s): pre-walltime suppression record not written (Postgres: %s)", old_jid, e)
            return "error"
        return "recorded" if ok or holder is not None else "unfenced"

    async def _prewalltime_record_clear(self, jid: str) -> None:
        """Operator retry or confirmed end of the predecessor. Best effort: a record left
        behind only suppresses, and the reaper retries once the job is gone."""
        if self.lease_mode == "off":
            return
        from .db import leases as L
        key = self._prewalltime_record_key(jid)
        try:
            holder = await L.find(self.cfg.postgres_dsn, key)
            if holder is not None and holder.owner.startswith(self._PREWALLTIME_RECORD_OWNER):
                await L.release(self.cfg.postgres_dsn, key, holder.owner)
        except L.LeaseError as e:
            log.warning("pre-walltime suppression record for %s not cleared (Postgres: %s)", jid, e)

    def _prewalltime_owner(self, op) -> str:
        return f"{self._PREWALLTIME_RECORD_OWNER}{op or ''}"

    def _prewalltime_alert_from_record(self, jid: str, rec) -> dict:
        """The alert for a suppression record. The marker supplies the details only when the
        same operation wrote it; a gateway without one shows the record alone."""
        op = rec.owner[len(self._PREWALLTIME_RECORD_OWNER):] or None
        m = self._shared_replace.get(jid) or {}
        if m.get("phase") == "prewalltime_failed" and op and m.get("op") == op:
            return {"old": jid, "new": m.get("new"), "served": m.get("served"), "group": m.get("group"),
                    "op": op, "failed_at": m.get("failed_at"), "error": m.get("error"),
                    "suppressed_reason": m.get("suppressed_reason"), "source": "postgres",
                    "alert": m.get("alert") or "pre-walltime renewal failed; auto-retry suppressed"}
        served = next((w.served_model_name for w in self._cache.values() if self._jid(w) == jid), None)
        return {
            "old": jid, "new": None, "served": served, "group": rec.grp, "op": op,
            "failed_at": None, "error": None, "source": "postgres",
            "since": datetime.fromtimestamp(rec.acquired_at, timezone.utc).isoformat(timespec="seconds"),
            "alert": ("pre-walltime renewal failed (recorded in Postgres; the details are in the log of "
                      "the gateway that ran it); auto-retry suppressed"),
        }

    def _prewalltime_adopt(self, jid: str, holder) -> "dict | None":
        """Make this process's view of `jid` match the authoritative record `holder` (None: no
        suppression). Only our own failure that is not recorded yet (Postgres was down) outranks
        it, and only in this process, until _persist_prewalltime's fenced write either records
        it or finds the operation's lease gone and drops it. A recorded failure of ours whose
        record is gone or belongs to another operation was cleared: its marker write is dropped."""
        pending = self._prewalltime_unpersisted.get(jid)
        if pending is not None and not pending.get("recorded"):
            return self._prewalltime_alerts.get(jid)
        live = holder is not None and holder.owner.startswith(self._PREWALLTIME_RECORD_OWNER)
        op = holder.owner[len(self._PREWALLTIME_RECORD_OWNER):] if live else None
        if pending is not None and pending.get("op") != op:
            self._prewalltime_unpersisted.pop(jid, None)        # its lease went when it was recorded
        if not live:
            self._prewalltime_alerts.pop(jid, None)
            return None
        cur = self._prewalltime_alerts.get(jid)
        if not cur or cur.get("op") != op:
            cur = self._prewalltime_alert_from_record(jid, holder)
            self._prewalltime_alerts[jid] = cur
        return cur

    async def _prewalltime_suppression(self, jid: str) -> "dict | None":
        """Authoritative, for a renewal about to start: with leases the Postgres record decides
        (and this process's view is corrected to it), without them the shared marker. Raises
        LeaseError when Postgres cannot answer: do not renew then."""
        if self.lease_mode == "off":
            return self.prewalltime_failed(jid)
        from .db import leases as L
        holder = await L.find(self.cfg.postgres_dsn, self._prewalltime_record_key(jid))
        rec = self._prewalltime_adopt(jid, holder)
        return dict(rec) if rec else None

    async def _prewalltime_record_is(self, jid: str, op) -> "bool | None":
        """Is the suppression record for `jid` still this operation's? None: Postgres did not answer."""
        from .db import leases as L
        try:
            holder = await L.find(self.cfg.postgres_dsn, self._prewalltime_record_key(jid))
        except L.LeaseError:
            return None
        return holder is not None and holder.owner == self._prewalltime_owner(op)

    async def _reconcile_prewalltime(self, *, check_pbs: bool = False) -> None:
        """Bring this process's suppressions in line with the authority, on every gateway and
        every pass. With leases that is the Postgres records: one cleared on another gateway
        (operator retry, reaper) is cleared here too, and a failure marker with no matching
        record is obsolete and removed (the active gateway only). Without leases it is the
        shared markers. With `check_pbs` (the reaper), also clear the suppression of any job
        PBS reports ended, whether or not any worker is registered."""
        records = None
        fresh = getattr(self, "_markers_fresh_ok", True) and self._refresh_outcome.get("ok", True)
        if self.lease_mode != "off":
            from .db import leases as L
            try:
                recs = await L.list_prefix(self.cfg.postgres_dsn, self._PREWALLTIME_RECORD_PREFIX)
            except L.LeaseError as e:
                # the view stays as it is; a renewal asks Postgres itself and refuses
                log.warning("pre-walltime suppression records not read (Postgres: %s)", e)
                return
            records = {r.served_name[len(self._PREWALLTIME_RECORD_PREFIX):]: r for r in recs
                       if r.owner.startswith(self._PREWALLTIME_RECORD_OWNER)}
            for jid in set(records) | set(self._prewalltime_alerts) | set(self._prewalltime_unpersisted):
                self._prewalltime_adopt(jid, records.get(jid))
            if fresh and not self.cfg.passive:
                for jid, m in list(self._shared_replace.items()):
                    rec = records.get(jid)
                    if m.get("phase") == "prewalltime_failed" and (
                            rec is None or rec.owner != self._prewalltime_owner(m.get("op"))):
                        log.info("removing the obsolete pre-walltime failure marker of %s (no matching record)", jid)
                        await self._replace_marker_remove(jid, m.get("op"))
        elif fresh:
            for jid in list(self._prewalltime_alerts):
                if ((self._shared_replace.get(jid) or {}).get("phase") != "prewalltime_failed"
                        and jid not in self._prewalltime_unpersisted):
                    self._prewalltime_alerts.pop(jid, None)
        if check_pbs and not self.cfg.passive:
            await self._clear_ended_prewalltime(records)

    async def _clear_ended_prewalltime(self, records: "dict | None") -> None:
        """A suppressed predecessor that ends on its own removes only <jid>.json. Its suppression
        is cleared once PBS, asked about that job, says it ended (F/X or unknown job id): the
        worker registry may be empty, and an empty qstat listing proves nothing."""
        present = {self._jid(w) for w in self._cache.values()}
        suppressed = {jid for jid, m in self._shared_replace.items() if m.get("phase") == "prewalltime_failed"}
        suppressed |= set(records or {}) | set(self._prewalltime_alerts)
        for jid in sorted(j for j in suppressed - present if j.isdigit()):
            try:
                gone = await self._pbs_job_gone(jid)
            except Exception as e:
                log.warning("pre-walltime suppression of %s kept: PBS query failed (%s)", jid, e)
                continue
            if gone is not True:
                continue                                        # queued/running, or PBS could not tell
            log.info("clearing the pre-walltime suppression of %s (PBS: the job ended)", jid)
            m = self._shared_replace.get(jid)
            if m and m.get("phase") == "prewalltime_failed":
                await self._replace_marker_remove(jid, m.get("op"))
            rec = (records or {}).get(jid)
            if rec is not None:
                from .db import leases as L
                try:
                    await L.release(self.cfg.postgres_dsn, rec.served_name, rec.owner)
                except L.LeaseError as e:
                    log.warning("pre-walltime suppression record for %s not cleared (Postgres: %s)", jid, e)
                    continue
            self._forget_prewalltime(jid)
            await self._release_unpersisted_prewalltime_lease(jid)

    def _forget_prewalltime(self, jid: str) -> None:
        self._prewalltime_alerts.pop(jid, None)
        self._prewalltime_retry.pop(jid, None)
        self._prewalltime_deferrals.pop(jid, None)

    def _note_prewalltime_deferral(self, old_jid: str, w: "WorkerInfo", remaining: float, e: Exception) -> None:
        """A renewal refused before anything was submitted is retried every pass. One refusal
        is routine (capacity, contention); one that persists becomes an alert, because the
        predecessor is running out of walltime with no successor."""
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        d = self._prewalltime_deferrals.get(old_jid) or {
            "old": old_jid, "served": w.served_model_name, "group": w.group, "since": now_iso, "count": 0}
        d["count"] += 1
        d.update(last_at=now_iso, error=f"{type(e).__name__}: {e}"[:300], walltime_remaining_s=int(remaining))
        if d["count"] >= self._PREWALLTIME_DEFERRAL_ALERT_AFTER:
            d["alert"] = (f"pre-walltime renewal deferred {d['count']} times since {d['since']}; "
                          f"walltime ends in {max(0, int(remaining)) // 60} min with no successor")
        self._prewalltime_deferrals[old_jid] = d

    async def _release_unpersisted_prewalltime_lease(self, jid_short: str) -> None:
        unpersisted = self._prewalltime_unpersisted.pop(jid_short, None)
        if not unpersisted or self.lease_mode == "off" or unpersisted.get("lease_released"):
            return
        op = unpersisted.get("op")
        if not op:
            return
        from .db import leases as L
        try:
            await L.release(self.cfg.postgres_dsn, self._replace_lease_key(jid_short), op)
        except L.LeaseError as e:
            log.warning("replace lease release for %s failed (it expires on its own): %s", jid_short, e)

    async def _keep_prewalltime_failed(self, old_jid: str, st: dict) -> None:
        """Record a suppressed pre-walltime renewal durably, then release the replacement lease.

        Lease mode: the record is a Postgres row of its own (prewalltime_failed:<old>, owner
        prewalltime-failed#<operation>), written FIRST; only then are replace:<old> released and
        the shared marker written (the details, for every gateway's /health). A marker is never
        written without its record, so one with no matching record is obsolete. Without leases
        (development, one gateway) the marker is the record. Until something durable exists
        this process keeps the lease (to its own TTL) and retries on every replacement pass."""
        self._prewalltime_alerts[old_jid] = {
            "old": old_jid,
            "new": st.get("new"),
            "served": st.get("served"),
            "group": st.get("group"),
            "op": st.get("op"),
            "failed_at": st.get("failed_at"),
            "error": st.get("error"),
            "suppressed_reason": st.get("suppressed_reason"),
            "alert": st.get("alert") or "pre-walltime verification failed; auto-retry suppressed",
        }
        self._prewalltime_retry.pop(old_jid, None)
        self._prewalltime_deferrals.pop(old_jid, None)
        self._prewalltime_unpersisted[old_jid] = {"st": dict(st), "op": st.get("op"), "recorded": False,
                                                 "marker_ok": False, "lease_released": False}
        await self._persist_prewalltime(old_jid)

    async def _persist_prewalltime(self, old_jid: str) -> None:
        """One attempt to make a pending suppression durable (from _keep_prewalltime_failed, then
        on every replacement pass). The operation id in the record's owner is its generation: a
        pending marker write whose record is gone (cleared by an operator retry or the reaper on
        any gateway) or belongs to another operation is dropped, and a marker written while the
        record was being cleared is taken back, so an obsolete writer never restores a cleared
        suppression."""
        pending = self._prewalltime_unpersisted.get(old_jid)
        if pending is None:
            return
        st, op = pending["st"], pending.get("op")
        marker = dict(st, phase="prewalltime_failed", pre_walltime=True)
        if self.lease_mode == "off":
            if await self._replace_marker_write(old_jid, marker, self._PREWALLTIME_FAILED_TTL):
                self._prewalltime_unpersisted.pop(old_jid, None)
            else:
                log.error("replace(%s): pre-walltime failure marker not written; retrying", old_jid)
            return
        if not pending["recorded"]:
            put = await self._prewalltime_record_put(old_jid, st)
            if put == "error":
                log.error("replace(%s): pre-walltime suppression not recorded; keeping the replacement "
                          "lease and retrying", old_jid)
                return
            if put == "unfenced":
                log.error("replace(%s): operation %s no longer holds replace:%s (expired or taken over); "
                          "its failure suppresses nothing", old_jid, op, old_jid)
                self._drop_obsolete_prewalltime(old_jid, op)
                return
            pending["recorded"] = True
        if not pending["lease_released"]:
            from .db import leases as L
            try:
                await L.release(self.cfg.postgres_dsn, self._replace_lease_key(old_jid), op)
            except L.LeaseError as e:
                log.warning("replace lease release for %s failed (it expires on its own): %s", old_jid, e)
            pending["lease_released"] = True
        mine = await self._prewalltime_record_is(old_jid, op)
        if mine is None:
            return                                              # Postgres did not answer: next pass
        if not mine:
            self._drop_obsolete_prewalltime(old_jid, op)
            return
        if not await self._replace_marker_write(old_jid, marker, self._PREWALLTIME_FAILED_TTL):
            log.warning("replace(%s): pre-walltime suppression recorded in Postgres; the shared marker "
                        "is not written yet (retrying)", old_jid)
            return
        if await self._prewalltime_record_is(old_jid, op) is False:   # cleared while we wrote
            await self._replace_marker_remove(old_jid, op)
            self._drop_obsolete_prewalltime(old_jid, op)
            return
        self._prewalltime_unpersisted.pop(old_jid, None)

    def _drop_obsolete_prewalltime(self, jid: str, op) -> None:
        log.info("pre-walltime suppression of %s by %s was cleared elsewhere; not restoring it", jid, op)
        self._prewalltime_unpersisted.pop(jid, None)
        if (self._prewalltime_alerts.get(jid) or {}).get("op") == op:
            self._prewalltime_alerts.pop(jid, None)

    def prewalltime_failed(self, jobid_short: str) -> "dict | None":
        """This process's view of the suppression of a job, kept in line with the authority by
        _reconcile_prewalltime. With leases only the Postgres record counts, so a failure marker
        alone (an obsolete one) never suppresses; without leases the marker is the record."""
        alert = self._prewalltime_alerts.get(jobid_short)
        if alert:
            return dict(alert)
        if self.lease_mode != "off":
            return None
        m = self._shared_replace.get(jobid_short)
        if m and m.get("phase") == "prewalltime_failed":
            rec = {
                "old": jobid_short,
                "new": m.get("new"),
                "served": m.get("served"),
                "group": m.get("group"),
                "op": m.get("op"),
                "failed_at": m.get("failed_at"),
                "error": m.get("error"),
                "alert": m.get("alert") or "pre-walltime verification failed; auto-retry suppressed",
            }
            self._prewalltime_alerts[jobid_short] = rec
            return dict(rec)
        return None

    async def retire_predecessor(self, jobid_short: str, drain_timeout_seconds: int | None = None) -> dict:
        """Finish a replacement that failed at retiring, with the SAME successor: it must be
        ready now; then retiring is published, the predecessor drains here and at the
        peers, and it is cancelled with a confirmed qdel (idempotent: a job PBS already
        ended counts as stopped). Raises ValueError (bad id), LookupError (nothing to
        finish) or RuntimeError (refused). Returns once started; poll GET .../replace."""
        if not jobid_short.isdigit():
            raise ValueError(f"jobid must be numeric (got {jobid_short!r})")
        if self.cfg.passive:
            raise RuntimeError("passive gateway — retirements run on the primary")
        if getattr(self, "draining", False):
            raise RuntimeError("gateway instance is draining for a hand-over; retry in a minute")
        async with self._replace_lock:
            await self.job_control.require()
            cur = self._replacements.get(jobid_short)
            if cur and cur.get("phase") not in self._REPLACE_TERMINAL:
                raise RuntimeError(f"an operation on {jobid_short} is already in progress (phase={cur['phase']})")
            cache = await self.refresh(force=True)
            rec = self.retire_pending(jobid_short)
            if rec is None:
                raise LookupError(f"no failed retirement recorded for {jobid_short} (on this gateway or as a "
                                  f"marker); nothing to finish")
            new_jid = str(rec["new"])
            models = list(rec.get("models") or [rec.get("served")])
            missing = [m for m in models if m not in self._ready_models_of(cache, new_jid)]
            if missing:
                raise RuntimeError(f"successor {new_jid} is not ready ({', '.join(missing)}); not retiring "
                                   f"{jobid_short} (it stays excluded from routing)")
            if drain_timeout_seconds is None:
                drain_timeout_seconds = getattr(self.cfg, "graceful_shutdown_seconds", None)
            drain = max(0, int(300 if drain_timeout_seconds is None else drain_timeout_seconds))
            gateway_id = str(getattr(self.cfg, "gateway_id", "") or "")
            st = {"kind": "retire", "old": jobid_short, "new": new_jid, "served": rec.get("served") or models[0],
                  "models": models, "group": rec.get("group"), "phase": "retiring", "gateway_id": gateway_id,
                  "op": f"{gateway_id or 'gw'}#{os.urandom(6).hex()}", "previous_op": rec.get("op"),
                  "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "drain_timeout_seconds": drain, "inflight_at_retire": None, "peer_inflight_at_retire": None,
                  "peers_unreachable": [], "qdel": None, "error": None, "failed_at": None, "step": None,
                  "updated_at": None}
            held = await self._replace_claim(jobid_short, st, float(drain) + 600.0)
            if held is not None:
                raise RuntimeError(f"an operation on {jobid_short} holds the replacement lease "
                                   f"({held.get('gateway_id')}, phase={held.get('phase')})")
            self._replacements[jobid_short] = st
            self._retiring.add(jobid_short)
            log.info("retire(%s): finishing the failed retirement with successor %s", jobid_short, new_jid)
            task = asyncio.create_task(self._retire_finish(st, drain))
            self._replacement_tasks[jobid_short] = task
            task.add_done_callback(lambda _t, k=jobid_short: self._replacement_tasks.pop(k, None))
            return dict(st)

    async def _retire_finish(self, st: dict, drain: int) -> None:
        old_jid, new_jid = st["old"], st["new"]
        models = list(st.get("models") or [st["served"]])
        peers = self._peer_health_urls()
        try:
            self._step(st, "retire:publish")
            await self._publish_phase(old_jid, st, float(drain) + 300.0)

            async def successor_still_ready() -> None:
                now_ready = await self._successor_ready(models, new_jid)
                lost = [m for m in models if m not in now_ready]
                if lost:
                    raise RuntimeError(f"successor {new_jid} lost readiness ({', '.join(lost)}); not retiring")

            self._step(st, "retire:drain")
            local, peer, unknown = await self._drain_job(old_jid, drain, peers, check=successor_still_ready)
            st["inflight_at_retire"], st["peer_inflight_at_retire"], st["peers_unreachable"] = local, peer, unknown
            if local or peer or unknown:
                log.warning("retire(%s): drain timeout (in-flight here=%d, at peers=%d, unreachable peers=%s); "
                            "retiring anyway", old_jid, local, peer, unknown)
            await self._retire_predecessor_now(st)
            st["phase"] = "done"
            self._retire_parked.pop(old_jid, None)
            log.info("retire(%s): done; %s serves %s", old_jid, new_jid, ",".join(models))
        except Exception as e:
            st["failed_at"] = "retiring"
            st["failed_step"] = st.get("step")
            st["error"] = (f"{type(e).__name__}: {e}" if str(e) else type(e).__name__)
            st["predecessor"] = self._retire_pending_note(st)
            st["retire_pending"] = True
            st["phase"] = "failed"
            log.error("retire(%s): FAILED at %s: %s (predecessor %s)", old_jid, st["failed_step"], st["error"],
                      st["predecessor"], exc_info=True)
        finally:
            self._retiring.discard(old_jid)
            if st.get("retire_pending"):
                await self._keep_retire_pending(old_jid, st)
            else:
                await self._replace_release(old_jid, st)
            st["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # ---- v0.3.44: qdel that is confirmed, never assumed ---------------------
    async def _qdel(self, jid: str, force: bool = False) -> tuple[int | None, str]:
        """(exit status, output) of qdel; None means its outcome could not be confirmed.
        v0.4.0: a job submitted as an identity group's account is cancelled through that
        identity (the admin account cannot qdel it); unknown identity = did not run."""
        try:
            rec = await self._identity_for_job(jid)
        except Exception as e:
            return None, f"{e}"[:300]
        if rec is not None:
            return await self._identity_qdel(rec, force)
        flag = "-W force " if force else ""
        rc, out, err = await self._job_exec(self.ssh,
            ["bash", "-lc",
             "source /etc/profile.d/pbs.sh 2>/dev/null; "
             f"o=$(/opt/pbs/bin/qdel {flag}{jid} 2>&1); r=$?; printf '%s\\n__RC__=%s\\n' \"$o\" \"$r\""],
            timeout=30.0,
        )
        text = out or ""
        m = re.search(r"__RC__=(\d+)", text)
        msg = text.split("__RC__=")[0].strip()
        if m is None:
            return None, ((err or "").strip() or msg or f"ssh rc={rc}")[:300]
        return int(m.group(1)), msg[:300]

    async def _pbs_job_state(self, jid: str) -> str | None:
        """A trusted PBS state, 'missing' for Unknown Job Id, or None on uncertainty.
        E is still exiting: it is neither safe to force-delete nor proof of termination.
        """
        if not jid.isdigit():
            raise ValueError("jobid must be numeric")
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc",
             "source /etc/profile.d/pbs.sh 2>/dev/null; "
             f"j=$(/opt/pbs/bin/qstat -x -f -F json {jid} 2>/dev/null); r=$?; "
             f"if [ $r -ne 0 ]; then printf '__ERR__=%s\\n' \"$(/opt/pbs/bin/qstat -x {jid} 2>&1 >/dev/null | head -1)\"; "
             f"else printf '%s\\n' \"$j\"; fi; printf '__RC__=%s\\n' \"$r\""],
            timeout=20.0,
        )
        text = out or ""
        m = re.search(r"__RC__=(\d+)", text)
        if m is None:
            return None
        if int(m.group(1)) != 0:
            return "missing" if "unknown job id" in text.lower() else None
        try:
            jobs = json.loads(text.split("__RC__=")[0]).get("Jobs") or {}
        except (ValueError, AttributeError):
            return None
        if not isinstance(jobs, dict):
            return None
        for k, j in jobs.items():
            if k.split(".")[0] == jid and isinstance(j, dict):
                state = j.get("job_state")
                return state if state in ("R", "Q", "H", "W", "B", "T", "S", "U", "E", "F", "X") else None
        return None

    async def _pbs_job_gone(self, jid: str) -> bool | None:
        """Only finished/history or an explicit Unknown Job Id confirms termination."""
        state = await self._pbs_job_state(jid)
        return None if state is None else state in ("F", "X", "missing")

    async def _wait_for_stop(self, jid: str, seconds: float) -> str | None:
        deadline = time.monotonic() + seconds
        while True:
            state = await self._pbs_job_state(jid)
            if state is None or state in ("F", "X", "missing") or time.monotonic() >= deadline:
                return state
            await asyncio.sleep(min(self._STOP_POLL_INTERVAL, max(0.0, deadline - time.monotonic())))

    @staticmethod
    def _step(progress: "dict | None", step: str, **extra) -> None:
        """v0.5.3: where a retirement is (review of the 2026-10-19 small-tier replacement:
        a bare TimeoutError said nothing about which SSH call hung, or whether the qdel had
        gone out). `progress` is the operation's status dict; None = nobody is tracking."""
        if progress is None:
            return
        progress["step"] = step
        progress.update(extra)

    async def _qdel_confirmed(self, jid: str, progress: "dict | None" = None) -> tuple[str, bool | None]:
        notes: list[str] = []
        phase = "stop:precheck"

        def step(name: str, **extra) -> None:
            nonlocal phase
            phase = name
            self._step(progress, name, **extra)

        async def sequence() -> bool | None:
            step("stop:precheck")
            state = await self._pbs_job_state(jid)
            if state in ("F", "X", "missing"):
                notes.append(f"PBS state={state}; already ended")
                return True
            if state is None:
                notes.append("PBS state unavailable; no delete sent")
                return None
            if state == "E":
                notes.append("PBS state=E; waiting without another delete")
            else:
                step("stop:qdel", qdel_attempted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                rc, msg = await self._qdel(jid)
                notes.append(f"qdel rc={rc}: {msg or 'ok'}")
                if rc is None:
                    return None  # A lost reply may still mean PBS accepted the delete.
            step("stop:confirm", qdel_result="; ".join(notes))
            state = await self._wait_for_stop(jid, self._STOP_GRACE_SECONDS)
            if state in ("F", "X", "missing"):
                return True
            # PBS offers no atomic "force only if still R" operation here: a fresh
            # qstat could become E before qdel reaches PBS. Normal stops therefore
            # never force-delete. Unconfirmed jobs retain registry/forward state.
            notes.append(f"PBS state={state or 'unavailable'}; stop unconfirmed; no forced delete")
            return None

        try:
            gone = await asyncio.wait_for(sequence(), timeout=self._STOP_TIMEOUT_SECONDS)
        except (TimeoutError, SSHConnectionError) as error:
            # Killing local SSH does not undo a remote qdel. Do not retry or clean up.
            notes.append(f"{phase}: {type(error).__name__}; stop unconfirmed")
            gone = None
        self._step(progress, phase, qdel_result="; ".join(notes))
        return "; ".join(notes), gone

    async def stop_worker(self, jobid_short: str, progress: "dict | None" = None) -> dict:
        """qdel a worker and clean its registry entry. Returns a status dict.

        Called from the DELETE /v1/workers/{jobid} endpoint so clients
        (OpenCode, Claude Code users, curl) can kill a worker early instead
        of waiting out the idle timer. Only an active, non-draining gateway
        with a fresh job-control check can cancel it.

        The job's end is CONFIRMED with qstat (finished or Unknown Job Id)
        before registry entries and forwards are removed. Exiting is not ended.
        Normal stops never escalate to qdel -W force: PBS can enter E between
        a state read and dispatch. Unconfirmed -> stopped=False, nothing cleaned
        up (the old shell `qdel || qdel -W force || true` reported every failure as ok).
        v0.3.46: in-flight counts are left to the requests that own them (each one
        ends its own count when its stream closes), never reset here.
        """
        if not jobid_short.isdigit():
            raise ValueError(f"jobid must be numeric (got {jobid_short!r})")

        await self.job_control.require()
        self._step(progress, "stop:refresh")
        try:
            cache = await self.refresh(force=True)
        except (TimeoutError, SSHConnectionError) as error:
            return {"jobid": jobid_short, "stopped": False,
                    "qdel": f"stop:refresh: {type(error).__name__}; no delete sent",
                    "error": "could not confirm worker registry (SSH unavailable)"}
        # A multi-model job has several cache entries sharing the jobid.
        matches = [w for w in cache.values()
                   if w.jobid.split(".")[0] == jobid_short]
        w = matches[0] if matches else None

        qdel_msg, gone = await self._qdel_confirmed(jobid_short, progress)
        if gone is not True:
            error = "could not confirm the job ended (still active/exiting or qdel/qstat unavailable)"
            log.error("stop_worker(%s): NOT stopped: %s [%s]; registry entry and forwards left in place",
                      jobid_short, error, qdel_msg)
            return {"jobid": jobid_short, "was_known": bool(w),
                    "served_model_name": w.served_model_name if w else None,
                    "qdel": qdel_msg, "stopped": False, "error": error}

        # Give the worker's EXIT trap a moment to clean up on its own, then
        # remove any remaining registry JSON — both single-model
        # (<jid>.json) and multi-model (<jid>__<served>.json) layouts.
        await asyncio.sleep(2)
        self._step(progress, "stop:cleanup")
        try:
            await self.ssh.exec_remote(
                ["bash", "-lc",
                 f"rm -f {shlex.quote(self.cfg.cluster_registry_dir)}/{jobid_short}.json "
                 f"{shlex.quote(self.cfg.cluster_registry_dir)}/{jobid_short}__*.json "
                 f"{shlex.quote(self.cfg.cluster_registry_dir)}/{jobid_short}.verify-approved "
                 f"{shlex.quote(self.cfg.cluster_registry_dir)}/{jobid_short}.replace"],
                timeout=10.0,
            )
        except (TimeoutError, SSHConnectionError):
            return {"jobid": jobid_short, "was_known": bool(w),
                    "served_model_name": w.served_model_name if w else None,
                    "qdel": qdel_msg, "stopped": False, "job_ended": True,
                    "cleanup_pending": True, "error": "job ended; registry cleanup unconfirmed (SSH unavailable)"}
        self._forget_prewalltime(jobid_short)
        await self._release_unpersisted_prewalltime_lease(jobid_short)
        await self._prewalltime_record_clear(jobid_short)
        self._shared_replace.pop(jobid_short, None)
        self._retained_replace_ops.pop(jobid_short, None)
        self._verified_digests.pop(jobid_short, None)
        self._step(progress, "stop:forwards")
        # Drop any forward pointing at this worker so the next request
        # doesn't hit a dead port.
        async with self._forwards_lock:
            for key, fwd in list(self._forwards.items()):
                if fwd.worker.jobid.split(".")[0] == jobid_short:
                    self._forwards.pop(key)
                    await self._finalize_worker_exit(fwd.worker, "replaced")
                    try:
                        await self.ssh.cancel_forward(
                            fwd.local_port, fwd.worker.host, fwd.worker.port)
                    except Exception:
                        pass
            for rkey in [k for k in self._replica_forwards if k[0] == jobid_short]:
                rep = self._replica_forwards.pop(rkey)
                try:
                    await self.ssh.cancel_forward(rep.local_port, rep.worker.host, rep.worker.port)
                except Exception:
                    pass
        # Invalidate cache so /v1/workers reflects the kill immediately.
        self._cache_at = 0.0

        log.info("stop_worker(%s): stopped [%s] known=%s", jobid_short, qdel_msg, bool(w))
        return {
            "jobid": jobid_short,
            "was_known": bool(w),
            "served_model_name": w.served_model_name if w else None,
            "qdel": qdel_msg,
            "stopped": True,
        }

    def _active_replacement_for(self, jid_short: str, alive: set[str] | None = None) -> dict | None:
        inactive_phases = self._REPLACE_TERMINAL + ("retire_failed", "prewalltime_failed")
        for source in (self._replacements, self._shared_replace, self._retained_replace_ops):
            op = source.get(jid_short)
            if not isinstance(op, dict):
                continue
            if op.get("phase") in inactive_phases:
                continue
            new_jid = str(op.get("new") or "").split(".")[0]
            if alive is not None and new_jid and new_jid not in alive:
                continue
            return op
        return None

    def _verifying_horizon(self) -> float:
        """Longest a candidate can stay `verifying`: boot, then the worker's own verification
        deadline (timeout + approval + 120 s, see replace_worker), plus slack."""
        from .verification import Settings
        v = getattr(self.cfg, "replacement_verification", Settings())
        worst = float(self.cfg.cold_start_max_seconds) + v.timeout_seconds + v.approval_seconds
        for spec in {id(m): m for m in (getattr(self.cfg, "models", None) or {}).values()}.values():
            served = getattr(spec, "served_name", None)
            t, a = self.verification_timing(served, None, v)
            worst = max(worst, float(self.cold_start_seconds(served)) + t + a)
        return worst + 120.0 + 600.0

    def _snapshot_replacement_context(self, cache: dict[str, WorkerInfo] | None = None) -> None:
        inactive_phases = self._REPLACE_TERMINAL + ("retire_failed", "prewalltime_failed")
        now = time.monotonic()
        for w in (cache or self._cache).values():
            if w.served_model_name:
                self._known_predecessors[self._jid(w)] = (w.served_model_name, w.group)
                self._context_seen[self._jid(w)] = now
        for source in (self._replacements, self._shared_replace):
            for old_jid, op in source.items():
                if not isinstance(op, dict):
                    continue
                if op.get("phase") not in inactive_phases:
                    self._retained_replace_ops[str(old_jid)] = dict(op)
                else:
                    self._retained_replace_ops.pop(str(old_jid), None)
                if op.get("served"):
                    self._known_predecessors[str(old_jid)] = (str(op.get("served")), str(op.get("group") or ""))
                    self._context_seen[str(old_jid)] = now
        # Bounded: a predecessor is forgotten once no candidate can still be verifying for it,
        # an operation retained past its marker once that marker would have expired.
        horizon = self._verifying_horizon()
        for jid in list(self._known_predecessors):
            if now - self._context_seen.get(jid, now) > horizon:
                self._known_predecessors.pop(jid, None)
                self._context_seen.pop(jid, None)
        wall = time.time()
        for old_jid, op in list(self._retained_replace_ops.items()):
            if old_jid in self._shared_replace or (
                    (self._replacements.get(old_jid) or {}).get("phase") not in (None, *inactive_phases)):
                continue
            if float(op.get("expires_epoch") or 0) < wall:
                self._retained_replace_ops.pop(old_jid, None)

    async def _reap_stale_registry(self) -> int:
        """Delete registry JSON for jobs PBS no longer knows about.

        Closes the gap left by `qdel -W force` (and any worker.pbs crash
        before its EXIT trap runs): the JSON gets stranded in shared
        state with state="ready", and the gateway routes traffic to a
        dead worker. Lists alive jobs once via qstat, then removes any
        registry entry whose jobid isn't in that set.

        Safe to run from any gateway (passive secondaries included) —
        `rm -f` is idempotent so a race between gateways is harmless.

        Returns the number of stale entries removed.
        """
        self._snapshot_replacement_context()
        cache = await self.refresh(force=True)
        self._snapshot_replacement_context(cache)
        # before the empty-registry return: the last worker's own exit empties the registry
        await self._reconcile_prewalltime(check_pbs=True)
        if not cache:
            return 0

        # PBS list of alive jobs for this user. Anything in R/Q/H/W/B/T
        # states is treated as alive; C/F (completed/finished) → dead.
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc",
             "source /etc/profile.d/pbs.sh 2>/dev/null; "
             f"/opt/pbs/bin/qstat -u {self._pbs_users_expr()} 2>/dev/null | "
             "awk 'NR>3 && $10 ~ /^[RQHWBTSU]$/ {sub(/\\..*/, \"\", $1); print $1}'"],
            timeout=15.0,
        )
        if rc != 0:
            # PBS query failed — leave the registry alone rather than
            # eat valid entries on a transient SSH/qstat hiccup.
            log.warning("registry reaper: qstat rc=%d err=%s", rc, err.strip()[:200])
            return 0
        alive = {ln.strip() for ln in out.splitlines() if ln.strip().isdigit()}

        # An EMPTY alive set with rc=0 is not evidence that nothing is running.
        # qstat can exit 0 with no rows on a transient PBS/server hiccup, and
        # without this guard every registry entry becomes "stale" and the whole
        # registry is wiped in one pass — orphaning healthy workers that keep
        # running and holding GPUs while the gateway cold-boots duplicates.
        # Observed 2026-08-18 16:16:04: three live workers (47938 flash-0731,
        # 47797, 49198) de-registered in the same second; 47938 was still
        # serving HTTP 200 ninety minutes later. Treat empty-with-entries as a
        # failed query, exactly like rc != 0.
        if not alive and cache:
            log.warning("registry reaper: qstat returned 0 alive jobs while %d "
                        "registry entries exist — treating as a failed query, "
                        "not reaping", len(cache))
            return 0

        stale = []
        for _key, w in cache.items():
            jid_short = w.jobid.split(".")[0]
            if jid_short in alive:
                continue
            # Safety gate: don't reap brand-new entries — worker.pbs may
            # have just qsub'd and qstat propagation is sometimes lagged.
            # Only reap entries whose started_at is at least 60 s old.
            try:
                started = datetime.fromisoformat(w.started_at)
                age = (datetime.now(tz=started.tzinfo) - started).total_seconds()
            except (ValueError, TypeError):
                age = 999  # unparseable → treat as old; better than leaking forever
            if age < 60:
                continue
            stale.append((w, age))

        if not stale:
            return 0

        reaped = 0
        for w, age in stale:
            jid_short = w.jobid.split(".")[0]
            self._forget_prewalltime(jid_short)
            await self._release_unpersisted_prewalltime_lease(jid_short)
            self._verified_digests.pop(jid_short, None)
            active_op = self._active_replacement_for(jid_short, alive)
            if active_op is not None:
                self._retained_replace_ops[jid_short] = dict(active_op)
            else:
                self._shared_replace.pop(jid_short, None)
                self._retained_replace_ops.pop(jid_short, None)
            if self._is_identity_worker(w):
                # v0.4.0: an identity group's worker registered over HTTP only (its
                # registry JSON is in the account's private state dir), so the stale
                # entry is its Postgres row.
                log.info("reaping stale identity-group worker %s (model=%s group=%s age=%.0fs jobid not in qstat)",
                         w.reg_file, w.served_model_name, w.group, age)
                if self.pg is not None:
                    try:
                        self.pg.delete_worker(w.reg_file)
                    except Exception as e:
                        log.warning("pg delete of stale %s failed: %s", w.reg_file, e)
                        continue
                await self._finalize_worker_exit(w, "stale")
                reaped += 1
                continue
            # reg_file covers both layouts: <jid>.json and <jid>__<served>.json
            path = f"{self.cfg.cluster_registry_dir}/{w.reg_file}"
            permit = f"{self.cfg.cluster_registry_dir}/{jid_short}.verify-approved"
            rm_targets = [shlex.quote(path), shlex.quote(permit)]
            if active_op is None:
                replace_marker = f"{self.cfg.cluster_registry_dir}/{jid_short}.replace"
                rm_targets.append(shlex.quote(replace_marker))
            for old_jid, op in list(self._retained_replace_ops.items()):
                if str(op.get("new") or "").split(".")[0] == jid_short and old_jid not in alive:
                    self._shared_replace.pop(old_jid, None)
                    self._retained_replace_ops.pop(old_jid, None)
                    rm_targets.append(shlex.quote(f"{self.cfg.cluster_registry_dir}/{old_jid}.replace"))
            log.info("reaping stale registry %s (model=%s state=%s age=%.0fs jobid not in qstat)",
                     w.reg_file, w.served_model_name, w.state, age)
            rc, _out, err = await self.ssh.exec_remote(
                ["bash", "-lc", f"rm -f {' '.join(rm_targets)}"],
                timeout=10.0,
            )
            if rc != 0:
                log.warning("rm of stale %s failed: %s", path, err.strip()[:120])
                continue
            await self._finalize_worker_exit(w, "stale")
            reaped += 1
        return reaped

    async def _sweep_orphaned_verifying(self) -> int:
        """Cancel quarantined (state=verifying) candidates whose replacement operation
        is no longer live (e.g. after a gateway restart/handover and marker expiry)."""
        if self.cfg.passive or getattr(self, "draining", False):
            return 0
        from .verification import Settings
        verify_cfg = getattr(self.cfg, "replacement_verification", Settings())
        if not verify_cfg.enabled and not any(w.state == "verifying" for w in self._cache.values()):
            return 0
        self._snapshot_replacement_context()
        cache = await self.refresh(force=True)
        self._snapshot_replacement_context(cache)
        # Never infer abandonment when the shared marker view is stale or failed to read
        # (for example when Postgres served the registry while shared storage SSH failed).
        if (
            not getattr(self, "_markers_fresh_ok", True)
            or not self._refresh_outcome.get("ok", True)
            or any(
                i.get("kind") == "weka_failed"
                for i in (self._refresh_outcome.get("issues") or ())
            )
        ):
            return 0
        verifying_by_jid: dict[str, WorkerInfo] = {}
        for w in cache.values():
            if w.state == "verifying":
                verifying_by_jid.setdefault(self._jid(w), w)
        if not verifying_by_jid:
            return 0
        local_ops = [
            op for op in self._replacements.values()
            if op.get("phase") not in self._REPLACE_TERMINAL + ("retire_failed", "prewalltime_failed")
        ]
        shared_ops = [
            op for op in self._shared_replace.values()
            if op.get("phase") not in self._REPLACE_TERMINAL + ("retire_failed", "prewalltime_failed")
        ]
        if self.lease_mode == "off":
            unconditional_ops = [*local_ops, *shared_ops]
        else:
            unconditional_ops = [
                *local_ops,
                *(op for op in shared_ops if str(op.get("old") or "") in cache),
            ]
        live_successors = {str(op.get("new")) for op in unconditional_ops if op.get("new")}
        submitting_targets = {
            (op.get("served"), op.get("group"))
            for op in unconditional_ops
            if not op.get("new")
        }
        cancelled = 0
        for jid in sorted(verifying_by_jid):
            w = verifying_by_jid[jid]
            if jid in live_successors or (w.served_model_name, w.group) in submitting_targets:
                continue
            if self.lease_mode != "off":
                from .db import leases as L

                pred_set = {
                    self._jid(pw) for pw in cache.values()
                    if self._jid(pw) != jid
                    and pw.served_model_name == w.served_model_name
                    and pw.group == w.group
                }
                for old_jid, (served_name, group_name) in self._known_predecessors.items():
                    if old_jid != jid and served_name == w.served_model_name and group_name == w.group:
                        pred_set.add(old_jid)
                for op in (*shared_ops, *self._retained_replace_ops.values()):
                    old_jid = str(op.get("old") or "").split(".")[0]
                    op_new = str(op.get("new") or "").split(".")[0]
                    if old_jid and old_jid != jid and (
                        op_new == jid
                        or (op.get("served") == w.served_model_name and op.get("group") == w.group)
                    ):
                        pred_set.add(old_jid)
                predecessors = sorted(pred_set)
                lease_deferred = False
                for pred_jid in predecessors:
                    try:
                        held = await L.find(self.cfg.postgres_dsn, self._replace_lease_key(pred_jid))
                    except L.LeaseError:
                        lease_deferred = True
                        break
                    if held is not None:
                        lease_deferred = True
                        break
                if lease_deferred:
                    continue
                sweep_op = f"{getattr(self.cfg, 'gateway_id', '') or 'gw'}#sweep-{os.urandom(6).hex()}"
                try:
                    ok, _holder = await L.acquire(
                        self.cfg.postgres_dsn, self._replace_lease_key(jid), sweep_op,
                        self._ORPHAN_STOP_TIMEOUT_SECONDS + 60, grp=w.group
                    )
                except L.LeaseError:
                    continue
                if not ok:
                    continue
            else:
                sweep_op = None
            log.warning("sweeping orphaned verifying worker %s (no live replacement operation or marker)", jid)
            try:
                # The lease outlasts this bound plus SSH's five-second cancellation
                # cleanup. A second active gateway must not cancel the same orphan
                # while the first is still confirming its normal delete.
                res = await asyncio.wait_for(self.stop_worker(jid), self._ORPHAN_STOP_TIMEOUT_SECONDS)
                if res.get("stopped"):
                    cancelled += 1
                    for old_jid, op in list(self._retained_replace_ops.items()):
                        if str(op.get("new") or "").split(".")[0] == jid:
                            self._retained_replace_ops.pop(old_jid, None)
            except Exception as e:
                log.error("orphan verifying sweep for %s failed: %s", jid, e)
            finally:
                if sweep_op is not None:
                    from .db import leases as L
                    try:
                        await L.release(self.cfg.postgres_dsn, self._replace_lease_key(jid), sweep_op)
                    except L.LeaseError:
                        pass
        return cancelled

    async def replacement_loop(self, stop_event: asyncio.Event) -> None:
        """Background task: periodically reaps stale registry + maybe
        submits a successor worker before walltime.

        Spawned from main.py's FastAPI lifespan. Quiet by default — only
        logs when an actual submit/reap happens or an exception is caught.

        The reaper runs unconditionally (even on passive secondaries —
        they benefit from a clean view of the registry too, and `rm` is
        idempotent across racing gateways). The replacement check
        early-returns on passive=true and on lead<=0.
        """
        interval = max(1, self.cfg.replacement_check_interval_seconds)
        log.info("replacement loop starting (interval=%ds lead=%ds passive=%s)",
                 interval, self.cfg.replacement_lead_seconds, self.cfg.passive)
        _fd_last = -1
        while not stop_event.is_set():
            try:
                if self.draining:
                    log.info("replacement loop: instance draining — successor owns the loop")
                    break
                await self._reap_stale_registry()
                await self._sweep_job_claims()
                await self._sweep_queued_boots()
                await self._sweep_orphaned_verifying()
                await self._maybe_submit_replacements()
                await self._maybe_reboot_crashed_perpetuals()
                # v0.3.19 fd-leak watch: log the census whenever it grows by >=32
                # since the last log line, so the leak can be tied to events.
                try:
                    from .main import _fd_census
                    fc = _fd_census()
                    if fc.get("total", 0) >= _fd_last + 32:
                        _fd_last = fc.get("total", 0)
                        log.warning("fd census: %s (soft limit %s)", {k: v for k, v in fc.items() if k != "limit_soft"}, fc.get("limit_soft"))
                except Exception:
                    pass
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.exception("replacement_loop tick error: %r", e)   # repr: a TimeoutError's str is empty
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass
        log.info("replacement loop stopped")

    # ---- v0.4.0 per-group submit identity ------------------------------------
    # Everything here keys off what a job was SUBMITTED as (job_identities) or how a worker
    # REGISTERED (an "id-" registry key), never only off the current group config: a group
    # switched back to submit_mode "admin" keeps its jobs' identities for every cancel and
    # its workers' confirmation gate (review of c20c35f, finding 3).
    def _identity_groups(self) -> dict:
        fn = getattr(self.cfg, "identity_groups", None)
        return fn() if callable(fn) else {}

    def _identity_accounts(self) -> list[str]:
        """Accounts other than ours whose jobs this gateway may own: every group that names an
        ssh_user (not ours) AND an ssh_key -- identity-enabled or not -- plus the accounts of
        identities this process has seen. Empty for every v0.3.66 configuration."""
        own = getattr(self.cfg, "cluster_user", "")
        accts = set()
        for g in (getattr(self.cfg, "groups", None) or {}).values():
            u, k = getattr(g, "ssh_user", ""), getattr(g, "ssh_key", "")
            if u and k and u != own:
                accts.add(u)
        accts |= {r.account for r in self._identities.values()}
        return sorted(a for a in accts if _ACCOUNT_OK.match(a))

    def _pbs_users_expr(self) -> str:
        """Shell expression for the accounts whose jobs this gateway owns. With none but our
        own it is exactly the v0.3.66 text ("$(whoami)"); names are validated."""
        return "\"$(whoami)\"" + "".join("," + a for a in self._identity_accounts())

    @staticmethod
    def _is_id_row(w: WorkerInfo) -> bool:
        return (w.reg_file or "").startswith(ident.REG_PREFIX)

    def _is_identity_worker(self, w: WorkerInfo) -> bool:
        """Must be confirmed against PBS before it is routed: registered through a group-bound
        secret ("id-" key, whatever the group's config says now) or of an identity group."""
        return (w.reg_file or "").startswith(ident.REG_PREFIX) or w.group in self._identity_groups()

    def _key_for_id(self, key_id: str) -> str | None:
        """The private key whose public key has `key_id`, among the keys groups name (any
        submit_mode: keep ssh_key in a group switched back to "admin" until its jobs end)."""
        for g in (getattr(self.cfg, "groups", None) or {}).values():
            k = getattr(g, "ssh_key", "")
            if not k:
                continue
            try:
                if ident.key_id_for(k) == key_id:
                    return k
            except (OSError, ValueError):
                continue
        return None

    def _identity_master_for(self, account: str, key_path: str, group: str, key_id: str) -> SSHMaster:
        """One SSH master per (host, port, account, group, key id), each with its OWN control
        socket (a hash of all five: an account or key change can never reuse a master that
        authenticated as something else -- finding 4). Created on first use; the conftest
        isolation patches SSHMaster at class level, so tests never reach a cluster."""
        ck = (self.ssh.host, int(self.ssh.port), account, group, key_id)
        m = self._identity_masters.get(ck)
        if m is None:
            h = hashlib.sha256("|".join(map(str, ck)).encode()).hexdigest()[:16]
            m = SSHMaster(user=account, host=self.ssh.host, port=self.ssh.port,
                          control_path=str(Path(self.ssh.control_path).with_name(f"llmgw-id-{h}.sock")),
                          persist=self.ssh.persist, config_file=self.ssh.config_file, identity_file=key_path)
            self._identity_masters[ck] = m
        return m

    async def _verified(self, m, account: str, group: str, key_id: str):
        """Before a master is used: its forced command must say it is bound to exactly this
        account, group and key (`whoami`). Checked once per master."""
        want = f"{account} {group} {key_id}"
        if getattr(m, "_llmgw_verified", None) == want:
            return m
        rc, out, err = await m.exec_remote(["whoami"], timeout=20.0)
        got = (out or "").strip()
        if rc != 0 or got != want:
            raise RuntimeError(f"forced-command identity check failed: expected {want!r}, got {got!r} "
                               f"(rc={rc}) {(err or '').strip()[:120]}")
        m._llmgw_verified = want
        return m

    async def _master_for_record(self, rec: "ident.IdentityRecord"):
        """The verified master for the identity a job was SUBMITTED as (recorded account,
        group and key), whatever the config says now. No such key -> error; never the admin
        master (it cannot qdel another account's job) and never another identity."""
        key = self._key_for_id(rec.key_id)
        if key is None:
            raise RuntimeError(f"no key with id {rec.key_id} is configured (job {rec.jobid_short} was submitted as "
                               f"{rec.account} for {rec.group}); refusing to act as any other identity")
        return await self._verified(self._identity_master_for(rec.account, key, rec.group, rec.key_id),
                                    rec.account, rec.group, rec.key_id)

    def _identity_master(self, group):
        return self._identity_master_for(group.ssh_user, group.ssh_key, group.name, ident.key_id_for(group.ssh_key))

    async def _pbs_job_raw(self, jid: str) -> dict | None:
        """One job's full qstat -x -f -F json record via the ADMIN master (the server has
        query_other_jobs = True, verified 2026-10-15), or None."""
        short = str(jid).split(".")[0]
        if not short.isdigit():
            return None
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc", "source /etc/profile.d/pbs.sh 2>/dev/null; "
                            f"/opt/pbs/bin/qstat -x -f -F json {short} 2>/dev/null"], timeout=20.0)
        try:
            jobs = (json.loads(out or "{}").get("Jobs") or {})
        except (ValueError, AttributeError):
            return None
        for k, j in jobs.items():
            if k.split(".")[0] == short and isinstance(j, dict):
                return j
        return None

    async def _identity_for_job(self, jid: str) -> "ident.IdentityRecord | None":
        """The identity job `jid` was submitted as, or None for a job of the gateway's own
        account. Memory -> this gateway's SQLite -> Postgres (bounded) -> the job's own PBS
        record. The stored records are consulted WHATEVER the current config says (finding
        3); only the PBS fallback needs an account to look for, so with no other account
        known there is no extra cluster call. Raises when the answer cannot be determined."""
        short = str(jid).split(".")[0]
        rec = self._identities.get(short)
        if rec is not None:
            return rec
        db = getattr(self, "usage_db", None)
        if db is not None:
            try:
                row = db.get_job_identity(short)
            except Exception as e:
                row = None
                log.warning("job identity: local read for %s failed: %s", short, e)
            if row:
                rec = ident.IdentityRecord.from_row(row)
                self._identities[short] = rec
                return rec
        dsn = getattr(self.cfg, "postgres_dsn", "")
        if dsn:
            from .db.identity import read_job_identity, IdentityReadError
            try:
                row = await read_job_identity(dsn, short)
                if row:
                    rec = ident.IdentityRecord.from_row(row)
                    self._identities[short] = rec
                    return rec
            except IdentityReadError as e:
                log.warning("job identity: Postgres read for %s failed (%s); asking PBS", short, e)
        accounts = set(self._identity_accounts())
        if not accounts:
            return None
        j = await self._pbs_job_raw(short)
        if j is None:
            self.identity_stats["lookup_failures"] += 1
            raise RuntimeError(f"cannot determine the submit identity of job {short} (no record, PBS unreadable)")
        owner = str(j.get("Job_Owner") or "").split("@")[0]
        if owner == getattr(self.cfg, "cluster_user", "") or owner not in accounts:
            return None
        vl = j.get("Variable_List") if isinstance(j.get("Variable_List"), dict) else {}
        grp, key, claim = (str(vl.get(k) or "") for k in ("LLMGW_GROUP", "LLMGW_KEY_ID", "LLMGW_CLAIM"))
        if not (grp and key and claim):
            self.identity_stats["lookup_failures"] += 1
            raise RuntimeError(f"job {short} is owned by {owner} but carries no gateway identity markers")
        rec = ident.IdentityRecord(jobid_short=short, group=grp, account=owner, key_id=key, claim_id=claim)
        self._identities[short] = rec
        return rec

    async def _identity_qdel(self, rec: "ident.IdentityRecord", force: bool = False) -> tuple[int | None, str]:
        """qdel through the job's own (verified) identity; the forced command re-checks
        ownership. (exit status, output); None means the outcome is unconfirmed."""
        try:
            master = await self._master_for_record(rec)
            rc, out, err = await self._job_exec(master,
                ["qdel", *(["--force"] if force else []), rec.jobid_short], timeout=30.0)
        except ControlUnavailable:
            raise
        except Exception as e:
            self.identity_stats["cancel_failures"] += 1
            log.error("identity qdel of %s as %s outcome unconfirmed: %s", rec.jobid_short, rec.account, e)
            return None, f"identity qdel unconfirmed: {type(e).__name__}: {e}"[:300]
        text = out or ""
        m = re.search(r"__RC__=(\d+)", text)
        msg = text.split("__RC__=")[0].strip()
        if m is None:
            self.identity_stats["cancel_failures"] += 1
            return None, ((err or "").strip() or msg or f"ssh rc={rc}")[:300]
        self.identity_stats["cancels"] += 1
        return int(m.group(1)), msg[:300]

    @staticmethod
    def _endpoint(w: WorkerInfo) -> tuple:
        return (w.served_model_name, w.host, int(w.port or 0), w.group)

    def _confirm_key(self, w: WorkerInfo) -> str:
        """Confirmation state belongs to a REGISTRATION (group + job + model), never to a job
        id alone: another tenant's rejected registration of the same job cannot overwrite a
        confirmed worker's state (review of f2cc64f, finding 4)."""
        return w.reg_file if self._is_id_row(w) else f"grp:{w.group}:{self._jid(w)}"

    def _is_confirmed(self, w: WorkerInfo) -> bool:
        st = self._identity_confirm.get(self._confirm_key(w))
        return bool(st and st.get("ok") is True and st.get("endpoint") == self._endpoint(w))

    def _admit_view(self, cache: dict, *, count: bool = True) -> tuple[dict, dict]:
        """SIDE-EFFECT FREE: (operational, pending). Non-identity entries pass through.
        A confirmed identity registration takes its operational key jid__served unless a
        non-identity entry holds it (then it is a collision and stays out); everything else
        is pending. Used by refresh() AND the read-only preflight, so both decide alike
        (review of f2cc64f, finding 5)."""
        out, pending = {}, {}
        ids = []
        for k, w in cache.items():
            if self._is_identity_worker(w):
                ids.append((k, w))
            else:
                out[k] = w
        for k, w in ids:
            if not self._is_confirmed(w):
                pending[k if k.startswith("id:") else f"id:{w.reg_file or k}"] = w
                continue
            op = f"{self._jid(w)}__{w.served_model_name}"
            if op in out:
                if count:
                    self.identity_stats["collisions"] = self.identity_stats.get("collisions", 0) + 1
                log.warning("registry: confirmed group-bound row %s collides with %s; kept out",
                            w.reg_file, out[op].reg_file)
                continue
            out[op] = w
        return out, pending

    @staticmethod
    def _pending_issues(pending: dict) -> list[dict]:
        """Unconfirmed identity registrations make their models' admission UNKNOWN (never
        refused or allowed on an unverified row), in refresh() and the preflight alike."""
        # additive: an unconfirmed registration can only ADD a worker, never remove one;
        # group: it matters only where that group's workers count (review of fb36069, finding 4)
        return [{"kind": "identity_unconfirmed", "served": w.served_model_name, "group": w.group,
                 "additive": True, "detail": f"registration {w.reg_file} not yet confirmed"}
                for w in pending.values()]

    def _worker_key_for(self, rec: "ident.IdentityRecord") -> str:
        """The per-job API key of an identity job (HMAC of the group's registration secret
        and the claim). Raises when this gateway has no copy of that secret."""
        k = self._worker_keys.get(rec.jobid_short)
        if k:
            return k
        g = (getattr(self.cfg, "groups", None) or {}).get(rec.group)
        path = getattr(g, "registration_secret_file", "") if g is not None else ""
        if not path:
            raise RuntimeError(f"no registration secret configured for group {rec.group}")
        secret = Path(path).read_text().strip()
        k = ident.worker_key(secret, rec.claim_id)
        self._worker_keys[rec.jobid_short] = k
        return k

    def worker_bearer(self, w: "WorkerInfo | None") -> str | None:
        """For the proxy: None = an unkeyed worker (client headers unchanged). Otherwise the
        worker's own key ("" if unknown) -- the client's gateway token is never forwarded:
        not to a process running as a group's account (v0.4.0 identity workers), not to a
        keyed gateway-launched worker (B2a, workerauth.py)."""
        if w is None:
            return None
        if not self._is_identity_worker(w):
            if not getattr(w, "worker_key", False):
                return None
            try:
                return self.worker_auth.key_for(self._jid(w))
            except Exception as e:
                log.error("worker key: no key for %s: %s", self._jid(w), e)
                return ""
        rec = self._identities.get(self._jid(w))
        if rec is None:
            return ""
        try:
            return self._worker_key_for(rec)
        except Exception as e:
            log.error("identity: no worker key for %s: %s", self._jid(w), e)
            return ""

    async def _probe_worker_enforces_key(self, w: WorkerInfo) -> str | None:
        """A configuration check, NOT a proof of ownership, and it sends NO credential: the
        listener must refuse an unauthenticated request (401), i.e. it was launched with a
        worker key. Listener ownership is proven where it can be -- on the node, by the job
        itself, before it ever sends its key (sglang_listener_is_ours: the listening socket's
        inode is held by the job's own server process tree) -- and the job registers "ready"
        only after that, over its group-authenticated registration (review of f2cc64f,
        finding 3: the earlier probe sent the key to whatever listened)."""
        local = self._pick_local_port()
        try:
            await self.ssh.open_forward(local, w.host, int(w.port))
        except Exception as e:
            return f"cannot reach {w.host}:{w.port} ({e})"[:200]
        try:
            async with httpx.AsyncClient(timeout=10.0) as c:
                anon = await c.get(f"http://localhost:{local}/v1/models")
            if anon.status_code != 401:
                return f"{w.host}:{w.port} answered {anon.status_code} without a key (expected 401)"
            return None
        except Exception as e:
            return f"listener check failed: {e}"[:200]
        finally:
            try:
                await self.ssh.cancel_forward(local, w.host, int(w.port))
            except Exception:
                pass

    async def authoritative_group(self, jid: str) -> str | None:
        """The group a PBS job belongs to, from PBS itself (never the registry): an admin-
        account job's WORKER_GROUP, or an identity job's group when owner, LLMGW_GROUP and
        the recorded identity agree. None when PBS does not know it or they disagree."""
        j = await self._pbs_job_raw(jid)
        if j is None:
            return None
        owner = str(j.get("Job_Owner") or "").split("@")[0]
        vl = j.get("Variable_List") if isinstance(j.get("Variable_List"), dict) else {}
        if owner == getattr(self.cfg, "cluster_user", ""):
            return str(vl.get("WORKER_GROUP") or "") or None
        try:
            rec = await self._identity_for_job(jid)
        except Exception:
            return None
        if rec is not None and owner == rec.account and vl.get("LLMGW_GROUP") == rec.group:
            return rec.group
        return None

    def identity_context(self, group: str | None, workers) -> bool:
        """Whether an ownership decision involves identities (then PBS decides, not the
        registry): the caller's group submits as its own account, or a target worker is
        an identity worker."""
        return (group in self._identity_groups()) or any(self._is_identity_worker(w) for w in workers)

    def _identity_unconfirmed(self, w: WorkerInfo) -> bool:
        """True while an identity worker is not confirmed FOR ITS CURRENT ENDPOINT (served
        model, host, port, group): a changed registration needs a fresh confirmation
        (finding 2). Starts one in the background (one per job, retried every 30 s)."""
        if not self._is_identity_worker(w):
            return False
        if self._is_confirmed(w):
            return False
        ck, ep = self._confirm_key(w), self._endpoint(w)
        st = self._identity_confirm.get(ck)
        due = not st or st.get("endpoint") != ep or time.monotonic() - st.get("at", 0) > 30
        running = self._identity_tasks.get(ck)
        if due and (running is None or running.done()):
            self._identity_tasks[ck] = asyncio.create_task(self._confirm_identity(ck, w))
        return True

    async def _exec_host_addrs(self, j: dict) -> set[str] | None:
        """Node names the job runs on (exec_host) and their IPv4 addresses as the head
        resolves them -- what a worker registers as its host (getent ahostsv4, as the
        launchers do). None when PBS gives no exec host."""
        names = {part.split("/")[0] for part in str(j.get("exec_host") or "").split("+") if part.strip()}
        names = {n for n in names if re.match(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,62}$", n)}
        if not names:
            return None
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc", "getent ahostsv4 " + " ".join(sorted(names)) + " 2>/dev/null"], timeout=15.0)
        addrs = {ln.split()[0] for ln in (out or "").splitlines() if ln.split()}
        return names | addrs

    async def _confirm_identity(self, ck: str, w: WorkerInfo) -> None:
        ep = self._endpoint(w)
        short = self._jid(w)
        why = None
        try:
            rec = await self._identity_for_job(short)
            j = await self._pbs_job_raw(short) if rec else None
            vl = (j or {}).get("Variable_List") if isinstance((j or {}).get("Variable_List"), dict) else {}
            owner = str((j or {}).get("Job_Owner") or "").split("@")[0]
            spec = (getattr(self.cfg, "models", None) or {}).get(w.served_model_name)
            if rec is None:
                why = "no submit identity recorded for this job (not submitted by the gateway as a group identity)"
            elif j is None:
                why = "PBS record unreadable"
            elif str(j.get("job_state") or "") != "R":
                why = f"job state {j.get('job_state')!r}, not running"
            elif owner != rec.account:
                why = f"owner {owner!r} != the account it was submitted as ({rec.account!r})"
            elif not (vl.get("LLMGW_GROUP") == rec.group == w.group):
                why = f"LLMGW_GROUP {vl.get('LLMGW_GROUP')!r} / recorded {rec.group!r} / registered {w.group!r} differ"
            elif vl.get("LLMGW_CLAIM") != rec.claim_id or vl.get("LLMGW_KEY_ID") != rec.key_id:
                why = "claim id or key id differs from the gateway's submit record"
            elif spec is None or Path(spec.toml_path).name not in self._variable_list_tomls(vl):
                why = f"the job was not submitted for {w.served_model_name!r}"
            else:
                hosts = await self._exec_host_addrs(j)
                if not hosts:
                    why = "PBS gives no execution host for the job"
                elif w.host not in hosts:
                    why = f"registered host {w.host!r} is not where the job runs ({', '.join(sorted(hosts))})"
                else:
                    self._worker_key_for(rec)            # this gateway can serve it (raises if not)
                    why = await self._probe_worker_enforces_key(w)
        except Exception as e:
            why = f"confirmation failed: {e}"[:200]
        ok = why is None
        prev = self._identity_confirm.get(ck) or {}
        self._identity_confirm[ck] = {"ok": ok, "at": time.monotonic(), "why": why, "endpoint": ep}
        if ok:
            self.identity_stats["confirmed"] += 1
            log.info("identity: job %s confirmed as %s (%s:%s); routable", short, w.group, w.host, w.port)
            self._cache_at = 0.0
        elif prev.get("why") != why:
            self.identity_stats["rejected"] += 1
            log.error("identity: worker %s of group %s NOT routable: %s", short, w.group, why)

    def identity_status(self) -> dict | None:
        groups = self._identity_groups()
        if not groups and not self._identities and not self._identity_confirm:
            return None
        out = {}
        for n, g in groups.items():
            try:
                kid = ident.key_id_for(g.ssh_key)
            except OSError as e:
                kid = f"unreadable: {e}"[:80]
            out[n] = {"account": g.ssh_user, "key_id": kid, "project": g.pbs_project}
        return {"groups": out, "accounts": self._identity_accounts(), "stats": dict(self.identity_stats),
                "unconfirmed": {k: v.get("why") for k, v in self._identity_confirm.items() if not v.get("ok")}}

    async def _submit_identity(self, spec: ModelSpec, group, *, pin: str | None, split_flag: str) -> str:
        """Submit through the group's forced command as its own account (plan 3a.3), after
        checking the forced command is bound to that account, group and key. The identity is
        persisted BEFORE the jobid is returned; if that fails the job is cancelled again and
        the submit fails (an unrecorded identity job could never be cancelled safely)."""
        claim = ident.new_claim_id(str(getattr(self.cfg, "gateway_id", "") or ""))
        key_id = ident.key_id_for(group.ssh_key)
        try:   # the forced command checks this names the account's CURRENT secret before qsub
            secret = Path(group.registration_secret_file).read_text().strip()
            fp = ident.secret_fingerprint(secret)
        except (OSError, ValueError) as e:
            self.identity_stats["submit_failures"] += 1
            raise RuntimeError(f"group {group.name}: registration secret unreadable ({type(e).__name__}); "
                               f"run gateway-admin keys enroll --group {group.name}") from None
        argv = ["submit", ident.model_id(spec), "--claim", claim, "--submitted-by", self._submitter_marker(),
                "--secret-fp", fp]
        eff_walltime = (group.walltime_overrides or {}).get(spec.served_name, group.walltime)
        if eff_walltime:
            argv += ["--walltime", eff_walltime]
        if pin:
            argv += ["--hosts", pin]
        if split_flag:
            argv.append(split_flag)
        try:
            master = await self._verified(self._identity_master(group), group.ssh_user, group.name, key_id)
        except Exception:
            self.identity_stats["submit_failures"] += 1
            raise
        rc, out, err = await self._job_exec(master, argv, timeout=60.0)
        if rc != 0:
            self.identity_stats["submit_failures"] += 1
            raise RuntimeError(f"identity submit as {group.ssh_user} failed (rc={rc}): {(err or out).strip()[:300]}")
        lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
        jid = lines[-1] if lines else ""
        if not ident.JOBID_RE.match(jid):
            self.identity_stats["submit_failures"] += 1
            raise RuntimeError(f"identity submit returned no jobid (stdout {out[-200:]!r})")
        short = jid.split(".")[0]
        rec = ident.IdentityRecord(jobid_short=short, group=group.name, account=group.ssh_user, key_id=key_id,
                                   claim_id=claim, gateway_id=str(getattr(self.cfg, "gateway_id", "") or ""))
        self._identities[short] = rec
        self._worker_keys[short] = ident.worker_key(secret, claim)   # the copy the forced command accepted
        try:
            db = getattr(self, "usage_db", None)
            if db is None:
                raise RuntimeError("no usage DB to persist the identity in")
            db.record_job_identity(jobid_short=short, group=rec.group, account=rec.account, key_id=key_id,
                                   claim_id=claim, gateway_id=rec.gateway_id)
        except Exception as e:
            self.identity_stats["submit_failures"] += 1
            log.error("identity submit %s: could not persist the identity (%s); cancelling the job", short, e)
            rc2, msg2 = await self._identity_qdel(rec)
            raise RuntimeError(f"submitted {short} as {group.ssh_user} but could not record its identity "
                               f"({e}); qdel rc={rc2}: {msg2}")
        self.identity_stats["submits"] += 1
        log.info("submitted worker jobid=%s for %s as %s (group=%s claim=%s key=%s)",
                 jid, spec.name, group.ssh_user, group.name, claim, key_id)
        return jid

    def _submitter_marker(self) -> str:
        """Recorded in every job the gateway submits (worker_submit.sh adds it to the job's
        Variable_List). The queued-boot deadline sweep cancels ONLY jobs carrying it."""
        gid = re.sub(r"[^A-Za-z0-9._-]", "-", str(getattr(self.cfg, "gateway_id", "") or "")) or "llm-gateway"
        return gid[:64]

    def _registration_env(self) -> str:
        """Phase 2: env prefix so the worker can self-register. The secret is
        passed as a FILE PATH on the cluster NFS home (qstat -f shows the PBS
        environment to other users; a path is safe, the value would not be)."""
        url = getattr(self.cfg, "registration_url", "")
        sf = getattr(self.cfg, "worker_registration_secret_file", "")
        if not url or not sf or self.registry_mode == "off":
            return ""
        return f"LLMGW_REG_URL={shlex.quote(url)} LLMGW_REG_SECRET_FILE={shlex.quote(sf)} "

    def _submit_specs(self, spec: ModelSpec, group: "GroupSpec | None") -> list:
        """The models ONE submit for `spec` boots: every model of a cohost group, else `spec` alone."""
        if (group and getattr(group, "placement", "") == "cohost"
                and spec.served_name in group.models and len(group.models) > 1):
            return [self.cfg.models[m] for m in group.models]
        return [spec]

    async def _submit(self, spec: ModelSpec, group: "GroupSpec | None" = None, reason: str = "request", *, verification=None) -> str:
        """Run worker_submit.sh on the cluster; returns the jobid.

        When `group` is given, the job is submitted with that group's PBS
        project code + queue and tagged with the group name in the registry
        (this is what makes each group's GPU-hours bill to their own code).
        Falls back to the default group, then to the model TOML's own
        [pbs] section when no group is known (v1 behavior).
        """
        self._submits_in_flight += 1
        try:
            return await self._submit_inner(spec, group, reason, verification=verification) if verification else await self._submit_inner(spec, group, reason)
        finally:
            self._submits_in_flight -= 1

    async def _submit_inner(self, spec: ModelSpec, group: "GroupSpec | None", reason: str = "request", *, verification=None) -> str:
        await self.job_control.require()
        group = self.submit_group(group)            # shared with the preflight (v0.3.59)

        # v7 (v0.3.15) belt-and-braces: a route-only model (group.routed_models)
        # must NEVER be submitted on that group's project. The request path
        # refuses earlier (503, _boot_group_for), but the replacement loop or
        # any future caller could reach here — refuse loudly rather than bill
        # a consumer group's project for a provider's model.
        if group is not None and spec.served_name in group.routed_models:
            raise RuntimeError(
                f"refusing to submit {spec.served_name}: route-only for group "
                f"{group.name!r} (routed_models) — a shared provider's model "
                f"must not be booted on this group's project")

        # v0.3.40 admission control: would this job START now, and is there already a
        # live worker? Enforce -> RuntimeError (503 to the client, no job created).
        verdict = await self._admission_check(spec, group, reason)
        facts = (verdict.get("facts") if isinstance(verdict, dict) else None) or {}
        launch_shape, split_eligible = facts.get("launch_shape"), facts.get("split_eligible")

        # Placement: cohost = ONE job hosts every model the group serves
        # (worker_submit.sh comma mode → worker_multi.pbs, shared GPUs).
        specs = self._submit_specs(spec, group)

        log.info("submitting new worker for %s (models=%s group=%s project=%s queue=%s)",
                 spec.name, [s.served_name for s in specs],
                 group.name if group else "-",
                 group.pbs_project if group else "-",
                 group.effective_queue(spec.served_name) if group else "-")

        # Paths on the cluster — toml_path on the workstation matches the
        # rsync'd layout (same relative path under LLM_GATEWAY_HOME).
        def _cluster_path(s: ModelSpec) -> str:
            local_root = s.toml_path.parent.parent  # .../llm-gateway/
            # v6: group [serving.toml_overrides] — cohost groups pin launch TOMLs
            # that differ from the dedicated base (worker_multi.pbs reads
            # gpu_memory_utilization / kv_cache_dtype from the launch TOML, not
            # from the args-JSON, so the base's dedicated fractions would OOM a
            # cohosted GPU). The override is an absolute path on the gateway
            # host; map it to the same relative position under the cluster home
            # (the rsync layout is mirrored between the two).
            launch = s.toml_path
            if group and s.served_name in (group.toml_overrides or {}):
                pinned = Path(group.toml_overrides[s.served_name])
                try:
                    rel = pinned.relative_to(local_root)
                except ValueError:
                    rel = pinned
                launch = self.cfg.cluster_llm_gateway_home / rel
                log.info("cohost toml_override: %s -> %s (group=%s)",
                         s.served_name, launch, group.name)
                return str(launch)
            rel = launch.relative_to(local_root)
            return f"{self.cfg.cluster_llm_gateway_home}/{rel.as_posix()}"

        cluster_toml = ",".join(_cluster_path(s) for s in specs)
        cluster_submit = f"{self.cfg.cluster_llm_gateway_home}/scripts/worker_submit.sh"

        # v3: Write merged backend args JSON to the cluster so worker.pbs can
        # pick up per-group overrides (custom_args, max_model_len, etc.).
        # The file lives in the registry dir under args/<served>.json and is
        # read by worker.pbs if BACKEND_ARGS_FILE env var is set.
        args_written = False
        try:
            from .config import merge_backend_args
            for s in specs:
                merged = merge_backend_args(self.cfg, s.toml_path, group, s.served_name)
                if group and s.served_name in (group.model_overrides or {}):
                    args_json = json.dumps(merged)
                    args_remote = f"{self.cfg.cluster_registry_dir}/args/{s.served_name}.json"
                    rc, _out, err = await self.ssh.exec_remote(
                        ["bash", "-lc",
                         f"mkdir -p {shlex.quote(self.cfg.cluster_registry_dir + '/args')} && "
                         f"printf %s {shlex.quote(args_json)} > {shlex.quote(args_remote)}"],
                        timeout=10.0,
                    )
                    if rc == 0:
                        args_written = True
                        log.info("wrote backend args override for %s: %s",
                                 s.served_name, merged)
                    else:
                        log.warning("failed to write args JSON for %s: %s",
                                    s.served_name, err.strip()[:200])
        except Exception as e:
            log.warning("backend args merge/write failed (non-fatal): %s", e)

        group_flags = ""
        if group:
            # Values come from centre-managed TOMLs (validated at load);
            # quote them anyway.
            # v5: per-model queue override — resolve the effective queue for the
            # model being submitted. queue_overrides are rejected on cohost groups
            # (one PBS job = one queue), so for separate placement `spec` is the
            # single model this submit boots.
            eff_queue = group.effective_queue(spec.served_name)
            group_flags = (
                f" --project {shlex.quote(group.pbs_project)}"
                f" --queue {shlex.quote(eff_queue)}"
                f" --group {shlex.quote(group.name)}"
            )
            # Per-group HF token file for downloading gated models
            if group.hf_token_file:
                group_flags += f" --hf-token-file {shlex.quote(group.hf_token_file)}"
            # Perpetual: the job never idles out (idle 0 = disabled in the
            # worker's self-idle loop); the pre-walltime replacement loop
            # then chains successors indefinitely. For a cohost job, ANY
            # perpetual model pins the whole job.
            if any(s.served_name in group.perpetual for s in specs):
                idle_minutes = 0
            else:
                idle_minutes = group.idle_timeout_minutes
            group_flags += f" --idle-minutes {int(idle_minutes)}"
            eff_walltime = (group.walltime_overrides or {}).get(
                spec.served_name, group.walltime)
            if eff_walltime:
                group_flags += f" --walltime {shlex.quote(eff_walltime)}"
        # v0.3.39: after a recent start failure, pin to a free node elsewhere.
        try:
            pin = await self._pick_pinned_host(
                spec, group.effective_queue(spec.served_name) if group else None)
        except Exception as e:
            log.warning("host pinning skipped: %s", e)
            pin = None
        if pin and len(specs) == 1:
            group_flags += f" --hosts {shlex.quote(pin)}"
        # v0.3.60: the launch shape admission verified. A pinned host is one chunk, so
        # never split (the launcher would reject 1 host for 2 chunks). Unknown or
        # neither shape fitting: no flag, the launcher's own probe decides as before.
        if split_eligible and (pin and len(specs) == 1 or launch_shape == "single"):
            group_flags += " --no-split"
        elif split_eligible and launch_shape == "split":
            group_flags += " --force-split"
        elif len(specs) == 1 and not getattr(spec, "split_launch", True):
            # v0.9.2: the model forbids the split, so the launcher's own probe must not choose it
            # either (unknown capacity, or admission off/warn): always single-node
            group_flags += " --no-split"

        # Cohost: the caller only claimed the submit marker for the served
        # name it was asked about — claim the siblings too so a concurrent
        # request for the OTHER model polls this boot instead of launching
        # a second job. Released on failure; on success they age out via
        # TTL (find_ready short-circuits before markers matter).
        co_payloads: list[tuple[str, dict]] = []
        for s in specs:
            if s.served_name == spec.served_name:
                continue
            try:
                if await self.find_pending_submit(s.served_name) is None:
                    co_payloads.append(
                        (s.served_name, await self.claim_submit_marker(s.served_name)))
            except Exception as e:
                log.warning("cohost marker claim for %s failed: %s", s.served_name, e)

        # v0.3.64: [priority] mode enforce launches the SGLang models in [priority].models
        # with priority scheduling, for the groups in [priority].groups only (never an
        # opted-out group). worker_submit.sh validates the values and passes them on.
        # Only a verified replacement is flagged; any other launch of such a model starts
        # neutral (PriorityTracker.launch_priority).
        prio_env = ""
        tracker = getattr(self, "priority", None)
        prio = (tracker.launch_priority(group.name if group else None, specs, verified=bool(verification))
                if tracker is not None else None)
        if prio == "flagged":
            prio_env = tracker.launch_env()
            log.info("priority scheduling ON for this worker (%s, group=%s)",
                     [s.served_name for s in specs], group.name if group else "-")
        elif prio == "withheld":
            log.warning("priority scheduling WITHHELD for this worker (%s, group=%s, reason=%s): in enforce "
                        "only a verified replacement launches with it; this worker starts neutral",
                        [s.served_name for s in specs], group.name if group else "-", reason)
        # B2a (v0.5.1): a listed group's single-model SGLang launch enforces a per-job key
        # (workerauth.py). Identity groups bring their own key through the forced command.
        verify_env = ""
        if verification:
            if (reason != "replacement" or len(specs) != 1 or not group or group.name == "course-101"
                    or getattr(group, "uses_identity", False)):
                raise ValueError("unsupported verification launch")
            nonce, model_sha = verification["operation"], verification["model_sha256"]
            deadline_s = int(verification.get("deadline_seconds", 900))
            if (not re.fullmatch(r"[0-9a-f]{32}", nonce) or not re.fullmatch(r"[0-9a-f]{64}", model_sha)
                    or not (10 <= deadline_s <= 86400)):
                raise ValueError("invalid verification launch binding")
            await self._check_verification_launch_files(verification)
            verify_env = (f"LLMGW_VERIFY_OP={nonce} LLMGW_VERIFY_MODEL_SHA256={model_sha} "
                          f"LLMGW_VERIFY_DEADLINE_S={deadline_s} ")
        key_env = ""
        decision = ("unkeyed" if group is not None and getattr(group, "uses_identity", False)
                    else self.worker_auth.launch_decision(group, specs))
        if verification and decision != "keyed":
            raise RuntimeError("verification launch lost its worker-key configuration")
        if decision == "refuse":
            raise RuntimeError(f"[worker_auth] is invalid ({self.worker_auth.settings.error}); this launch would "
                               f"be keyed, so it is refused until the config is fixed")
        if decision == "keyed":
            await self._check_cluster_worker_secret()
            key_env = self.worker_auth.launch_env()
            self.worker_auth.keyed_launches += 1
            log.info("worker key ON for this launch (%s, group=%s)", spec.served_name, group.name)
        if group is not None and getattr(group, "uses_identity", False):
            # v0.4.0: this group's jobs are submitted as its own account through the
            # forced command (plan 3a.3). Priority launch flags are not carried there yet.
            if prio_env:
                log.warning("priority scheduling is not supported for identity group %s yet; "
                            "launching without it", group.name)
            # single-node only: the forced command always launches with --no-split
            return await self._submit_identity(spec, group, pin=pin if len(specs) == 1 else None,
                                               split_flag="")
        try:
            rc, out, err = await self._job_exec(self.ssh,
                ["bash", "-lc",
                 f"LLM_GATEWAY_HOME={self.cfg.cluster_llm_gateway_home} "
                 f"REGISTRY_DIR={self.cfg.cluster_registry_dir} "
                 f"LLMGW_SUBMITTED_BY={shlex.quote(self._submitter_marker())} "
                 f"{verify_env}"
                 f"{prio_env}"
                 f"{key_env}"
                 f"{self._registration_env()}"
                 f"bash {cluster_submit} {cluster_toml}{group_flags}"],
                timeout=60.0,
            )
            if rc != 0:
                raise RuntimeError(f"worker_submit failed (rc={rc}): {err.strip()}")
        except BaseException:
            for served, payload in co_payloads:
                try:
                    await self.release_submit_marker(served, payload)
                except Exception:
                    pass
            raise
        # worker_submit prints diagnostics to stderr and the jobid to stdout.
        # Take the last non-empty stdout line as the jobid for resilience.
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError(f"worker_submit returned no jobid; stderr={err}")
        jid = lines[-1]
        log.info("submitted worker jobid=%s for %s", jid, spec.name)
        # v0.3.46: sibling claims belong to this job now; released when it ends or is ready.
        for served, payload in co_payloads:
            self._track_claim(jid, served, payload)
        return jid

    def _pick_local_port(self) -> int:
        """Find an unused local TCP port in the configured range."""
        for _ in range(50):
            port = random.randint(self.cfg.forward_port_low, self.cfg.forward_port_high)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", port))
                    return port
                except OSError:
                    continue
        raise RuntimeError("no free local port in configured range")

    async def _open_replica_forward(self, served: str, w: WorkerInfo,
                                    primary_key: tuple[str, str]) -> LocalForward:
        jid = self._jid(w)
        rkey = (jid, served)
        async with self._forwards_lock:
            # The primary tunnel may still point at this very worker (nothing has
            # touched the newer one yet) — reuse it rather than open a second.
            prim = self._forwards.get(primary_key)
            if prim is not None and self._jid(prim.worker) == jid:
                return prim
            fwd = self._replica_forwards.get(rkey)
            if fwd is not None:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(0.5)
                    try:
                        s.connect(("127.0.0.1", fwd.local_port))
                        return fwd
                    except (ConnectionRefusedError, OSError, socket.timeout):
                        log.warning("replica forward for %s (%s) on port %d is dead; reopening",
                                    served, w.jobid, fwd.local_port)
                        self._replica_forwards.pop(rkey, None)
            local_port = self._pick_local_port()
            await self.ssh.open_forward(local_port, w.host, w.port)
            fwd = LocalForward(local_port=local_port, served_name=served, worker=w)
            self._replica_forwards[rkey] = fwd
            log.info("opened replica forward %s -> %s:%d (job %s, group %s)",
                     local_port, w.host, w.port, w.jobid, w.group)
            return fwd

    async def _open_forward(self, served: str, w: WorkerInfo) -> LocalForward:
        # Key by (served, group) so two groups serving the same model each keep
        # their OWN stable tunnel (DUP-SERVE FIX 2026-08-18). Without the group
        # in the key, gateway-admin + course-101 traffic to the same model swapped one
        # cached forward and demoted the other -> 404 churn on long agentic calls.
        key = self._fkey(served, w.group)
        # Phase 3b (v0.3.27): a worker that is NOT the newest ready one for its
        # (served, owner group) is a replica. It gets its own tunnel in
        # `_replica_forwards` and never swaps/demotes the primary in
        # `_forwards` — the primary/draining semantics of the walltime hand-off
        # (DUP-SERVE FIX, 2026-08-18) stay exactly as they were.
        newest = await self.find_candidates(served, w.group)
        if newest and self._jid(newest[0]) != self._jid(w):
            return await self._open_replica_forward(served, w, key)
        async with self._forwards_lock:
            if key in self._forwards and self._forwards[key].worker.jobid == w.jobid:
                fwd = self._forwards[key]
                # Liveness check: the SSH master may have restarted (ControlPersist
                # expiry, crash, systemd restart), killing all -L tunnels. The
                # cached LocalForward still points at a dead local port. Probe it
                # before returning — a dead tunnel fails in ~1ms instead of causing
                # a 600s hang or "Empty streaming response" on the next request.
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(0.5)
                    try:
                        s.connect(("127.0.0.1", fwd.local_port))
                    except (ConnectionRefusedError, OSError, socket.timeout):
                        log.warning(
                            "forward for %s/%s on port %d is dead (tunnel gone); "
                            "removing cached forward",
                            served, w.group, fwd.local_port,
                        )
                        self._forwards.pop(key, None)
                        await self._finalize_worker_exit(fwd.worker, "tunnel_dead")
                        # Fall through to open a new forward below
                    else:
                        return fwd
            # Swap: the (served, group) currently routes to a different worker.
            # Demote the old forward to draining so any in-flight request
            # that already captured its local_port can finish; new requests
            # see the new forward via _forwards[(served, group)].
            if key in self._forwards:
                old = self._forwards[key]
                log.info("swapping %s[%s] forward: jobid %s -> %s (old fwd draining on port %d)",
                         served, w.group, old.worker.jobid, w.jobid, old.local_port)
                self._draining_forwards.append(old)
            local_port = self._pick_local_port()
            await self.ssh.open_forward(local_port, w.host, w.port)
            fwd = LocalForward(local_port=local_port, served_name=served, worker=w)
            self._forwards[key] = fwd
            return fwd

    async def ensure_ready(self, spec: ModelSpec,
                           group: "GroupSpec | None" = None) -> LocalForward:
        """Return a live LocalForward for `spec`. Boots a worker if needed.

        Non-streaming path: blocks until ready (or raises after cold_start_max_seconds).
        Passive secondaries skip the submit step and only route to existing workers.

        Honors the cross-gateway submit marker: if any gateway is already
        booting a worker for `served`, we poll for ready rather than
        starting a duplicate.
        """
        served = spec.served_name
        group_name = group.name if group else None
        accept = self._accept_groups(group_name)   # own + consented providers (R5)
        # Fast path — already up
        w = await self.find_ready(served, group_name, shared=accept)
        if w:
            return await self._open_forward(served, w)

        lock = self._ensure_lock(served)
        async with lock:
            # Re-check under the lock
            w = await self.find_ready(served, group_name, shared=accept)
            if w:
                return await self._open_forward(served, w)
            # Stale-cache guard: if a forward is open and its PBS job is
            # still alive, the registry read was stale, not empty. Reuse it
            # instead of booting a duplicate.
            if await self._submit_blocked_by_live_forward(served, group_name, accept):
                w = await self.find_ready(served, group_name, shared=self._accept_for_retry(served, accept))
                if w:
                    return await self._open_forward(served, w)
                raise RuntimeError(
                    f"stale registry for {served}: a live forward exists but the "
                    f"registry has no ready entry; refusing to submit a duplicate"
                )
            # Someone (us before our SSE got cancelled, or the other
            # gateway in the HA pair) is already booting? Skip the submit
            # and just poll until that boot completes.
            pending = await self.find_pending_submit(served)
            if pending is None:
                inflight = await self.find_inflight_job(spec, group_name)
                if inflight is not None:
                    if self._queued_behind_limit(inflight):
                        log.warning("ensure_ready(%s): not submitting — PBS job %s is already queued (%s)",
                                    served, inflight["jobid"], inflight["comment"])
                        raise RuntimeError(
                            f"a worker for {served} is already queued as PBS job {inflight['jobid']} and "
                            f"is waiting on a scheduler limit ({inflight['comment']}); not submitting a "
                            f"duplicate. Retry once it starts.")
                    log.info("ensure_ready(%s): PBS job %s (%s) is already in flight; polling instead of submitting",
                             served, inflight["jobid"], inflight["state"])
                    pending = self._inflight_as_pending(inflight)
            our_payload = None
            our_jid = None
            if pending is None:
                if self.cfg.passive:
                    raise RuntimeError(
                        f"passive gateway — no ready worker for {served}; primary should boot it"
                    )
                # No marker → we own the submit. In enforce mode the lease CAS can
                # still refuse us (a peer won the race between find and claim —
                # exactly the window the file marker could not close): that is
                # not an error, it means someone else is booting; poll instead.
                try:
                    our_payload = await self.claim_submit_marker(served)
                except SubmitLeaseHeld as e:
                    pending = e.holder
                    log.info("ensure_ready(%s): lost the submit lease to %s; polling their boot",
                             served, pending.get("gateway_id"))
                else:
                    try:
                        our_jid = await self._submit(spec, group)
                        self._track_claim(our_jid, served, our_payload)
                    except BaseException:
                        # BaseException: a client disconnect surfaces as
                        # asyncio.CancelledError (NOT Exception) — without this
                        # the marker leaks and blocks boots until TTL expiry.
                        await self.release_submit_marker(served, our_payload)
                        raise
            if pending is not None:
                log.info("ensure_ready(%s): submission already in flight by %s (started=%s); polling",
                         served, pending.get("gateway_id"), pending.get("started_at_epoch"))

            try:
                cold_start = self.cold_start_seconds(served, group_name)
                deadline = time.monotonic() + cold_start
                watch_jid = our_jid or (pending or {}).get("jobid")
                watch_since = time.monotonic() if our_jid else None
                tick = 0
                while time.monotonic() < deadline:
                    await asyncio.sleep(5)
                    w = await self.find_ready(served, group_name, shared=accept)
                    if w:
                        return await self._open_forward(served, w)
                    tick += 1
                    if tick % 6 == 0:          # every 30 s: is the job we wait for still alive?
                        await self._check_boot_alive(served, watch_jid, watch_since)
                raise TimeoutError(
                    f"worker for {served} did not become ready within {cold_start}s"
                )
            finally:
                # SUBMIT-STORM FIX (2026-08-18): keep the marker across a
                # client-cancel mid-boot. Releasing unconditionally here meant
                # a bench request that disconnected right after qsub (timeout/
                # SSE cancel) dropped the marker, so the NEXT request saw no
                # marker and submitted ANOTHER PBS job — 6 duplicate jobs for
                # deepseek-v4-pro-0813 in 27s. The boot is still in flight; the
                # marker TTL (cold_start_max+60s) is the correct cleanup. Only
                # release on a real completion (worker ready / boot timeout /
                # submit failure), never on cancellation.
                task = asyncio.current_task()
                if _task_cancelling(task):
                    log.info(
                        "ensure_ready(%s): client cancelled mid-boot — keeping submit "
                        "marker so the in-flight boot is not duplicated (TTL will clear it)",
                        served,
                    )
                elif our_payload is not None:
                    await self.release_submit_marker(served, our_payload)

    async def ensure_ready_iter(
        self, spec: ModelSpec, group: "GroupSpec | None" = None
    ) -> AsyncIterator[tuple[str, LocalForward | None]]:
        """Streaming-friendly variant. Yields (phase, fwd|None) tuples:

            ('queued',  None)
            ('booting', None)   # every keepalive interval until ready
            ('ready',   LocalForward)
            ('failed',  None)   # terminal
            ('timeout', None)   # terminal

        The caller is responsible for sending SSE keepalive frames between
        yields. After 'ready' is yielded, iteration stops.
        """
        served = spec.served_name
        group_name = group.name if group else None
        accept = self._accept_groups(group_name)   # own + consented providers (R5)
        # Fast path: already ready
        w = await self.find_ready(served, group_name, shared=accept)
        if w:
            yield ("ready", await self._open_forward(served, w))
            return

        lock = self._ensure_lock(served)
        async with lock:
            w = await self.find_ready(served, group_name, shared=accept)
            if w:
                yield ("ready", await self._open_forward(served, w))
                return
            # Stale-cache guard (see _submit_blocked_by_live_forward).
            if await self._submit_blocked_by_live_forward(served, group_name, accept):
                w = await self.find_ready(served, group_name, shared=self._accept_for_retry(served, accept))
                if w:
                    yield ("ready", await self._open_forward(served, w))
                else:
                    yield ("failed", None)
                return
            # Honor the shared submit marker (cross-gateway dedup, and
            # protects against client-disconnect re-entry on the SAME
            # gateway: when the SSE generator is cancelled mid-poll the
            # marker stays on disk for cold_start_max_seconds+60s, so
            # the next request polls instead of double-submitting).
            pending = await self.find_pending_submit(served)
            our_jid = None
            if pending is None:
                inflight = await self.find_inflight_job(spec, group_name)
                if inflight is not None:
                    if self._queued_behind_limit(inflight):
                        log.warning("ensure_ready_iter(%s): not submitting — PBS job %s is already queued (%s)",
                                    served, inflight["jobid"], inflight["comment"])
                        yield ("failed", None)
                        return
                    log.info("ensure_ready_iter(%s): PBS job %s (%s) is already in flight; polling instead of submitting",
                             served, inflight["jobid"], inflight["state"])
                    pending = self._inflight_as_pending(inflight)
            our_payload = None
            if pending is None:
                if self.cfg.passive:
                    # Passive secondary: don't submit; tell the client to
                    # retry against the primary.
                    log.warning("passive — refusing to submit worker for %s", served)
                    yield ("failed", None)
                    return
                try:
                    try:
                        our_payload = await self.claim_submit_marker(served)
                    except SubmitLeaseHeld as e:
                        # v0.3.47: another claim won the lease between find and claim, so
                        # someone is booting it. Poll that boot (ensure_ready already did).
                        pending = e.holder
                        log.info("ensure_ready_iter(%s): lost the submit lease to %s; polling their boot",
                                 served, pending.get("gateway_id"))
                    if pending is None:
                        our_jid = await self._submit(spec, group)
                        self._track_claim(our_jid, served, our_payload)
                except asyncio.CancelledError:
                    # Client disconnected mid-submit — release our marker so
                    # the next request can boot immediately, then re-raise.
                    if our_payload is not None:
                        await self.release_submit_marker(served, our_payload)
                    raise
                except Exception as e:
                    log.error("submit failed: %s", e)
                    if our_payload is not None:
                        await self.release_submit_marker(served, our_payload)
                    # Record boot failure in job_history (highest-value event)
                    try:
                        if hasattr(self, 'usage_db') and self.usage_db:
                            self.usage_db.record_job_event(
                                jobid="submit_failed", jobid_short="submit_failed",
                                group_name=group.name if group else "",
                                pbs_project=group.pbs_project if group else "",
                                model=spec.name, served_name=served,
                                state="boot_failed", end_reason=f"submit_error: {e}",
                            )
                    except Exception:
                        pass
                    yield ("failed", None)
                    return
                yield ("queued", None)
            else:
                log.info("ensure_ready_iter(%s): submission already in flight by %s; polling",
                         served, pending.get("gateway_id"))
                yield ("queued", None)

            try:
                cold_start = self.cold_start_seconds(served, group_name)
                deadline = time.monotonic() + cold_start
                interval = max(1, self.cfg.keepalive_interval_seconds)
                watch_jid = our_jid or (pending or {}).get("jobid")
                watch_since = time.monotonic() if our_jid else None
                last_check = time.monotonic()
                while time.monotonic() < deadline:
                    await asyncio.sleep(interval)
                    w = await self.find_ready(served, group_name, shared=accept)
                    if w:
                        yield ("ready", await self._open_forward(served, w))
                        return
                    if time.monotonic() - last_check >= 30:
                        last_check = time.monotonic()
                        try:
                            await self._check_boot_alive(served, watch_jid, watch_since)
                        except RuntimeError:
                            yield ("failed", None)
                            return
                    yield ("booting", None)
                # Boot timeout — record in job_history
                try:
                    if hasattr(self, 'usage_db') and self.usage_db:
                        self.usage_db.record_job_event(
                            jobid="boot_timeout", jobid_short="boot_timeout",
                            group_name=group.name if group else "",
                            pbs_project=group.pbs_project if group else "",
                            model=spec.name, served_name=served,
                            state="boot_failed", end_reason=f"timeout after {cold_start}s",
                        )
                except Exception:
                    pass
                yield ("timeout", None)
            finally:
                # Only release the marker if WE wrote it. Otherwise some
                # other gateway is still waiting on its own submit and we
                # must leave its marker intact.
                # SUBMIT-STORM FIX (2026-08-18): keep the marker across a
                # client-cancel mid-boot (the SSE generator is cancelled when
                # the request disconnects). Releasing here lets the next
                # request double-submit a PBS job; the marker TTL is the
                # correct cleanup for a still-in-flight boot.
                task = asyncio.current_task()
                if our_payload is not None and not _task_cancelling(task):
                    await self.release_submit_marker(served, our_payload)
                elif our_payload is not None:
                    log.info(
                        "ensure_ready_iter(%s): client cancelled mid-boot — keeping "
                        "submit marker so the in-flight boot is not duplicated",
                        served,
                    )
