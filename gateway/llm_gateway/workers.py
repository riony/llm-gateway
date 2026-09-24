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
from .ssh import SSHMaster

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
    state: str           # pending | ready | failed | stopped
    started_at: str
    last_activity: int | None
    idle_timeout_minutes: int
    walltime_seconds: int = 0   # registry JSON; 0 if missing → caller falls back to TOML
    group: str = "gateway-admin"   # project group that owns this worker
    reg_file: str = ""          # registry basename (multi-model jobs: <jid>__<served>.json)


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
    _retiring: set[str] = field(default_factory=set)
    # v0.3.47: successors of an in-progress replacement, held out of routing until
    # cutover (and again while a rollback drains them).
    _reserved: set[str] = field(default_factory=set)
    # v0.3.44: replace markers read from the SHARED registry dir on every refresh
    # (<old jid>.replace): every gateway stops routing to a draining predecessor,
    # and no two gateway processes run a replacement of the same job.
    _shared_replace: dict[str, dict] = field(default_factory=dict)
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
    admission_stats: dict = field(default_factory=lambda: {"refusals": {}, "would_refuse": {}, "start_deadline_kills": 0})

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

    # -------- registry I/O ------------------------------------------------

    # ---- Phase 2: self-registered registry (Postgres) beside the shared storage scrape ----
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
            out[f"{jid_short}__{d.get('served_model_name', '')}"] = WorkerInfo(
                jobid=d["jobid"], model=d.get("model", ""), served_model_name=d.get("served_model_name", ""),
                host=d.get("host", ""), port=int(d.get("port") or 0), state=d.get("state", ""),
                started_at=d.get("started_at", "") or "", last_activity=d.get("last_activity"),
                idle_timeout_minutes=int(d.get("idle_timeout_minutes") or 20),
                walltime_seconds=int(d.get("walltime_seconds") or 0), group=d.get("grp", "gateway-admin"),
                reg_file=d.get("reg_file") or f"{jid_short}.json")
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

    async def refresh(self, *, force: bool = False) -> dict[str, WorkerInfo]:
        """Read every registry file on the cluster, cache for cfg.registry_cache_seconds."""
        now = time.monotonic()
        if not force and (now - self._cache_at) < self.cfg.registry_cache_seconds and self._cache:
            return self._cache
        async with self._cache_lock:
            if not force and (time.monotonic() - self._cache_at) < self.cfg.registry_cache_seconds and self._cache:
                return self._cache
            scrape_started = time.monotonic()
            # Atomic enumerate+cat using a single ssh round-trip via `find ... -exec cat`.
            # We avoid `cat dir/*.json` because that would error if the glob is empty.
            rc, out, err = await self.ssh.exec_remote(
                [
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
                    f'-exec sh -c \'cat "$1" 2>/dev/null; printf "\\n---END---\\n"\' _ {{}} \\; ; exit $_r'
                ],
                timeout=15.0,
            )
            new_cache: dict[str, WorkerInfo] = {}
            out, _sep, replace_out = (out or "").partition("===REPLACE===")
            if rc == 0:
                self._shared_replace = self._merge_replace_markers(
                    self._parse_replace_markers(replace_out), scrape_started)
            if rc == 0 and err.strip():
                log.warning("registry scrape stderr (rc=0): %s", err.strip()[:300])
            if rc == 0 and out.strip():
                for chunk in out.split("---END---"):
                    chunk = chunk.strip()
                    if not chunk:
                        continue
                    if '"_read_error"' in chunk:
                        self._carry_forward_unreadable(chunk, new_cache)
                        continue
                    try:
                        d = json.loads(chunk)
                    except json.JSONDecodeError:
                        # SILENT-SKIP RULE (2026-09-07): every path that discards
                        # registry evidence must count and log it (see read_errors).
                        self._registry_stats_init()["bad_chunks"] += 1
                        log.warning("skipping malformed registry chunk: %r", chunk[:120])
                        continue
                    jid_short = str(d.get("jobid", "") or "").split(".")[0]
                    if not jid_short:
                        self._registry_stats_init()["bad_chunks"] += 1
                        log.warning("skipping registry chunk without jobid: %r", chunk[:120])
                        continue
                    # Key by jobid + served name: a multi-model job has one
                    # registry entry PER MODEL sharing a jobid — a plain
                    # jid key would collapse them.
                    cache_key = f"{jid_short}__{d.get('served_model_name', '')}"
                    new_cache[cache_key] = WorkerInfo(
                        jobid=d.get("jobid", ""),
                        model=d.get("model", ""),
                        served_model_name=d.get("served_model_name", ""),
                        host=d.get("host", ""),
                        port=int(d.get("port", 0) or 0),
                        state=d.get("state", ""),
                        started_at=d.get("started_at", ""),
                        last_activity=d.get("last_activity"),
                        # NB: "or 20" would turn a legitimate 0 (perpetual —
                        # never idle out) into 20; only default when absent.
                        idle_timeout_minutes=int(d.get("idle_timeout_minutes")
                                                 if d.get("idle_timeout_minutes") is not None
                                                 else 20),
                        walltime_seconds=int(d.get("walltime_seconds", 0) or 0),
                        group=d.get("group", "gateway-admin"),
                        reg_file=d.get("reg_file", f"{jid_short}.json"),
                    )
            elif rc != 0:
                log.warning("registry refresh failed (rc=%d): %s", rc, err.strip()[:200])
                # FAILED READ ≠ EMPTY REGISTRY (2026-08-19). A transient SSH/qstat
                # outage returns rc!=0 with the SAME symptom as an empty dir, but
                # they must NOT be conflated: replacing _cache with {} here made
                # _gc_forwards_locked() see `not w` for every forward and GC all
                # of them as "dead" — the 09:33 incident tore down 7 healthy
                # workers. A failed read must preserve the last good cache; it is
                # `unknown`, not `empty`.
                if self.registry_mode == "enforce":
                    db_cache = await self._registry_from_db()   # Phase 2: SSH is down; the DB may not be
                    if db_cache is not None:
                        log.warning("registry: shared storage scrape failed, serving from self-registered rows (enforce) "
                                    "+ last-known shared storage-only entries")
                        # hybrid: keep the fs-only keys from the last good cache rather
                        # than dropping legacy workers for the duration of an SSH blip
                        new_cache = self._hybrid_registry(db_cache, self._cache)
                    else:
                        return self._cache if self._cache else {}
                else:
                    return self._cache if self._cache else {}
            # Phase 2: self-registered rows beside the scrape (shadow compares;
            # enforce replaces). A DB failure in enforce keeps the shared storage result
            # and is counted as a fallback — never silent.
            mode = self.registry_mode
            if mode in ("shadow", "enforce") and rc == 0:
                db_cache = await self._registry_from_db()
                if db_cache is not None:
                    self._compare_registries(new_cache, db_cache)
                    if mode == "enforce":
                        new_cache = self._hybrid_registry(db_cache, new_cache)
                elif mode == "enforce":
                    self._registry_stats_init()["fallbacks"] += 1
            # rc==0 but empty output: genuinely no registry entries on disk. Still
            # do NOT treat this as "every forward is dead" — the reaper already
            # has the correct rule (empty qstat with populated registry = failed
            # query, not reap). Mirror it here: only run GC against a cache we
            # actually refreshed from a successful read.
            # Phase 1 mirror of the registry: upsert current, delete vanished.
            if self.pg is not None:
                try:
                    gone = set(self._cache) - set(new_cache)
                    for k in gone:
                        self.pg.delete_worker(self._cache[k].reg_file or f"{k.split('__')[0]}.json")
                    for key, wi in new_cache.items():
                        if self._cache.get(key) != wi:      # unchanged rows are not re-written every refresh
                            self.pg.upsert_worker(wi)
                except Exception as e:           # never let the mirror break discovery
                    log.warning("pg mirror of registry failed (non-fatal): %s", e)
            self._cache = new_cache
            self._cache_at = time.monotonic()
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
        # 1. Copy logs to shared storage (fire-and-forget)
        try:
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

    def _carry_forward_unreadable(self, chunk: str, new_cache: dict[str, WorkerInfo]) -> None:
        """A registry file listed by `find` could not be read by `cat`. Keep the
        last-known entry for that file (matched by reg_file basename) rather than
        letting the worker disappear for a cycle. A file that was legitimately
        removed between list and read is carried for one cycle at most — the
        next scrape no longer lists it — and the PBS-corroborated GC/reaper still
        own the death decision."""
        m = re.search(r'"_read_error":\s*"([^"]*)"', chunk)
        path = m.group(1) if m else "?"
        base = path.rsplit("/", 1)[-1]
        self._registry_stats_init()["read_errors"] += 1
        carried = [k for k, wi in self._cache.items() if (wi.reg_file or "") == base]
        for k in carried:
            new_cache[k] = self._cache[k]
        log.warning("registry: could not read %s (rename race / shared storage read error); %s",
                    base, f"carrying forward last-known {carried}" if carried else "no prior entry to carry")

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
             "/opt/pbs/bin/qstat -u \"$(whoami)\" 2>/dev/null | "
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

    def _hybrid_registry(self, db_cache: dict, fs_cache: dict) -> dict:
        """D12 HYBRID enforce (v0.3.21): self-registered rows are authoritative for
        every worker the DB knows; the shared storage scrape is consulted ONLY for workers the
        DB has never heard of (legacy launchers / cohost jobs booted before
        self-registration, e.g. course-101's 59192). Those keys age out naturally as
        jobs cycle, so the SSH dependency of the read path shrinks to zero without
        a reboot window. `hybrid_fs` on /health = how many keys still come from shared storage.
        Merge is by cache key (<jid>__<served>) — a DB row for a key always wins."""
        merged = {k: v for k, v in fs_cache.items() if k not in db_cache}
        self._registry_stats_init()["hybrid_fs"] = len(merged)
        merged.update(db_cache)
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
        candidates = [
            w for w in cache.values()
            if w.served_model_name == served and w.state == "ready"
            and w.host and w.host != "pending"
            and (not accept or w.group in accept)
        ]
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
        lead = int(getattr(self.cfg, "replacement_lead_seconds", 0) or 0)
        pool = candidates
        if lead > 0:
            keep = []
            for w in candidates:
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
    #              is on an older mode; DB unreachable -> fall back to markers
    #              (counted as `fallbacks`, logged loudly) rather than stop booting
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
             "ids=$(/opt/pbs/bin/qselect -u \"$(whoami)\" 2>/dev/null); "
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
        """(nodes, gpus_per_node, ncpus, mem_kib) of the job ONE submit for `spec` creates,
        mirroring worker_submit.sh: each model's launch TOML (the group's toml_overrides
        win), and for a cohost job gpus = max, ncpus and mem = sum, one node.
        v0.3.46: admission read the base TOML of one model and ignored memory, so a
        4-model course-101 job (36 cores, 304 GB) passed on a node with 12 cores free."""
        import tomllib
        specs = self._submit_specs(spec, group)
        overrides = dict(getattr(group, "toml_overrides", None) or {})

        def pbs_of(s):
            path = overrides.get(s.served_name) or getattr(s, "toml_path", None)
            try:
                return tomllib.load(open(path, "rb")).get("pbs", {}) or {}
            except Exception:
                return None

        if len(specs) == 1:
            pbs = pbs_of(specs[0])
            if pbs is None:
                return (1, 8, 96, 0)
            return (int(pbs.get("nodes", 1) or 1), int(pbs.get("gpus_per_node", 8) or 8),
                    int(pbs.get("ncpus", 96) or 96), self._kib(pbs.get("mem", 0)))
        gpus = cpus = mem = 0
        for s in specs:
            pbs = pbs_of(s) or {}
            gpus = max(gpus, int(pbs.get("gpus_per_node", 1) or 1))
            cpus += int(pbs.get("ncpus", 12) or 12)
            mem += self._kib(pbs.get("mem", "100gb") or "100gb")
        return (1, gpus, cpus, mem)

    @staticmethod
    def _parse_project_caps(qstat_bf: str) -> dict[str, int]:
        """`max_run_res.ngpus = [p:<project>=N]` lines of `qstat -Bf` -> {project: N}."""
        caps: dict[str, int] = {}
        for m in re.finditer(r"max_run_res\.ngpus\s*=\s*\[p:([^=\]]+)=(\d+)\]", qstat_bf or ""):
            caps[m.group(1).strip()] = int(m.group(2))
        return caps

    @staticmethod
    def _gpus_in_use_by_project(jobs_json: str) -> dict[str, int]:
        used: dict[str, int] = {}
        try:
            jobs = json.loads(jobs_json or "{}").get("Jobs") or {}
        except (ValueError, AttributeError):
            return used
        for j in jobs.values():
            if j.get("job_state") != "R":
                continue
            try:
                n = int((j.get("Resource_List") or {}).get("ngpus") or 0)
            except (TypeError, ValueError):
                n = 0
            used[str(j.get("project") or "")] = used.get(str(j.get("project") or ""), 0) + n
        return used

    @staticmethod
    def _free_nodes(pbsnodes_json: str, queue: str | None, need_g: int, need_c: int,
                    need_mem_kib: int = 0) -> list[tuple[str, int]]:
        """Free nodes in `queue` (Qlist) that can hold one chunk of the shape, freest first."""
        try:
            nodes = json.loads(pbsnodes_json or "{}").get("nodes") or {}
        except (ValueError, AttributeError):
            return []
        out = []
        for name, nd in nodes.items():
            if str(nd.get("state", "")).strip() != "free":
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
            if fg < need_g or fc < need_c:
                continue
            if need_mem_kib and av.get("mem") is not None:
                if WorkerRegistry._kib(av.get("mem")) - WorkerRegistry._kib(asg.get("mem")) < need_mem_kib:
                    continue
            out.append((name, fg))
        return sorted(out, key=lambda t: -t[1])

    async def pbs_capacity(self, spec: "ModelSpec", group: "GroupSpec | None") -> dict:
        """Would a submit for `spec` START now? Three unprivileged PBS reads (verified
        2026-09-15): `qstat -Bf` for per-project GPU caps, `qstat -f -F json` for GPUs in use
        per project, `pbsnodes -a -F json` for free GPUs per node in the queue.
        Returns {"ok": bool, "reason": None|"project_cap"|"no_node"|"query_failed", "detail": str}.
        """
        nodes_n, need_g, need_c, need_mem_kib = self._job_shape(spec, group)
        project = getattr(group, "pbs_project", None) or ""
        queue = group.effective_queue(spec.served_name) if group is not None else None
        pre = "source /etc/profile.d/pbs.sh 2>/dev/null; "
        rc1, bf, _ = await self.ssh.exec_remote(["bash", "-lc", pre + "/opt/pbs/bin/qstat -Bf 2>/dev/null"], timeout=20.0)
        rc2, jobs, _ = await self.ssh.exec_remote(["bash", "-lc", pre + "/opt/pbs/bin/qstat -f -F json 2>/dev/null"], timeout=25.0)
        rc3, pn, _ = await self.ssh.exec_remote(["bash", "-lc", pre + "/opt/pbs/bin/pbsnodes -a -F json 2>/dev/null"], timeout=20.0)
        if not (bf or "").strip() or not (jobs or "").strip() or not (pn or "").strip():
            return {"ok": True, "reason": "query_failed", "detail": "capacity query failed; not refusing"}
        caps = self._parse_project_caps(bf)
        want = nodes_n * need_g
        if project in caps:
            used = self._gpus_in_use_by_project(jobs).get(project, 0)
            if used + want > caps[project]:
                return {"ok": False, "reason": "project_cap",
                        "detail": f"project {project} has {used}/{caps[project]} GPUs in use; a {want}-GPU worker for "
                                  f"{spec.served_name} would queue, not start"}
        free = self._free_nodes(pn, queue, need_g, need_c, need_mem_kib)
        if len(free) < nodes_n:
            mem_txt = f", {need_mem_kib / 1024 ** 2:g} GB" if need_mem_kib else ""
            return {"ok": False, "reason": "no_node",
                    "detail": f"no free node in queue {queue or 'default'} with {need_g} GPUs, {need_c} cores{mem_txt} "
                              f"for {spec.served_name} ({len(free)} suitable, {nodes_n} needed)"}
        return {"ok": True, "reason": None, "detail": f"{len(free)} suitable node(s) in {queue}; project {project} within cap"}

    async def _live_workers_for(self, served: str, group: "GroupSpec | None") -> int:
        accept = self._accept_groups(group.name) if group is not None else None
        cache = await self.refresh()
        return sum(1 for w in cache.values()
                   if w.served_model_name == served and w.state in self._LIVE_STATES
                   and (accept is None or not w.group or w.group in accept))

    async def _admission_check(self, spec: "ModelSpec", group: "GroupSpec | None", reason: str = "request") -> None:
        """v0.3.40: refuse (enforce) or log (warn) a submit that would queue or duplicate.

        v0.3.41: the per-model ceiling is skipped for reason="replacement" (the pre-walltime
        successor is submitted while its predecessor is still live; that is the design, not
        a duplicate). The capacity check still applies to every submit path.
        """
        mode = str(getattr(self.cfg, "admission_control", "warn") or "warn")
        if mode == "off":
            return
        served = spec.served_name
        limit = int(getattr(group, "max_workers_per_model", 1) or 1) if group is not None else 1
        live = await self._live_workers_for(served, group)
        verdicts = []
        if reason != "replacement" and live >= limit:
            verdicts.append(("max_workers", f"{live} live worker(s) for {served} already (limit {limit} for group "
                                            f"{getattr(group, 'name', '-')}); not submitting another"))
        cap = await self.pbs_capacity(spec, group)
        if not cap["ok"]:
            verdicts.append((cap["reason"], cap["detail"]))
        if not verdicts:
            return
        reason, detail = verdicts[0]
        key = f"{getattr(group, 'name', '-')}:{served}:{reason}"
        if mode == "enforce":
            self.admission_stats["refusals"][key] = self.admission_stats["refusals"].get(key, 0) + 1
            log.warning("admission refused (%s): %s", reason, detail)
            raise RuntimeError(f"not submitting a worker for {served}: {detail}")
        self.admission_stats["would_refuse"][key] = self.admission_stats["would_refuse"].get(key, 0) + 1
        log.warning("admission (warn mode) would refuse (%s): %s", reason, detail)

    def admission_status(self) -> dict:
        return {"mode": str(getattr(self.cfg, "admission_control", "warn")),
                "start_deadline_seconds": int(getattr(self.cfg, "boot_start_deadline_seconds", 300)),
                **self.admission_stats}

    async def duplicates_status(self) -> list[dict]:
        """(group, model) pairs with more live workers than the group allows."""
        out = []
        try:
            cache = await self.refresh()
        except Exception:
            return out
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
            jobs = json.loads(out or "{}").get("Jobs") or {}
        except (ValueError, AttributeError):
            return None
        for jid, j in jobs.items():
            if jid.split(".")[0] != short:
                continue
            est = j.get("estimated") or {}
            return {"jobid": jid, "state": str(j.get("job_state") or ""),
                    "comment": str(j.get("comment") or ""),
                    "exec_vnode": str(j.get("exec_vnode") or est.get("exec_vnode") or ""),
                    "run_count": j.get("run_count")}
        return None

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
        deadline = int(getattr(self.cfg, "boot_start_deadline_seconds", 300) or 0)
        if status and status["state"] == "Q" and since is not None and deadline > 0 \
                and time.monotonic() - since > deadline:
            short = status["jobid"].split(".")[0]
            await self.ssh.exec_remote(
                ["bash", "-lc", f"source /etc/profile.d/pbs.sh 2>/dev/null; /opt/pbs/bin/qdel {shlex.quote(short)} 2>&1 || true"],
                timeout=20.0)
            self.admission_stats["start_deadline_kills"] += 1
            log.error("ensure_ready(%s): PBS job %s still queued after %ds (%s); qdel'd", served, short, deadline, status["comment"])
            raise RuntimeError(f"worker for {served} did not start within {deadline}s (PBS job {short} stayed queued: "
                               f"{status['comment'] or 'no comment'}); the job was cancelled")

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
        mode = self.lease_mode; st = self._lease_stats_init()
        claim_id = os.urandom(8).hex()
        if mode == "off":
            try:
                return await self._marker_claim(served, claim_id=claim_id)
            except BaseException:
                # v0.3.50: the write may have landed and only the reply been lost.
                await self._compensate_claim(served, claim_id, release_lease=False)
                raise
        ttl = self.cfg.cold_start_max_seconds + 60
        gid = self.cfg.gateway_id or f"{socket.gethostname()}.{os.getpid()}"
        owner = f"{gid}#{claim_id}"
        try:
            ok, holder = await L.acquire(self.cfg.postgres_dsn, served, owner, ttl)
        except L.LeaseError as e:
            st["db_errors"] += 1
            if mode == "enforce":
                st["fallbacks"] += 1
                log.warning("submit lease DB unreachable (%s) — marker-only claim for %s", e, served)
            try:
                return await self._marker_claim(served, claim_id=claim_id)
            except BaseException:
                # v0.3.54: this fallback skipped compensation entirely, so a marker whose
                # write landed with the reply lost advertised a boot that never happened.
                await self._compensate_claim(served, claim_id, release_lease=False)
                raise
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
            # gateway's own — LOCAL to GATEWAY_HOST. Checking it via exec_remote would run
            # kill -0 on the the GPU cluster head (a different machine): the GPU cluster pid_max is
            # 4194304 and GATEWAY_HOST's PIDs sit in that range, so a coincidental the GPU cluster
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
        ttl = self.cfg.cold_start_max_seconds + 60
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

    async def _maybe_submit_replacements(self) -> int:
        """Scan ready workers; submit a successor for each that's near walltime.

        Returns the number of replacements submitted this pass. Skipped if:
          * passive=True (we never submit)
          * replacement_lead_seconds <= 0 (feature disabled)
          * a `.submitting` marker is already in flight for that served name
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
        submitted = 0
        for served, workers in ready_by_served.items():
            workers.sort(key=lambda w: w.started_at, reverse=True)
            newest = workers[0]
            # Already a submission in flight (could be a different gateway,
            # could be ourselves on a prior tick). Skip.
            if await self.find_pending_submit(served):
                continue
            walltime_s = self._walltime_seconds_for(served, newest)
            remaining = self._worker_remaining_seconds(newest, walltime_s)
            if remaining is None:
                continue
            if remaining > self.cfg.replacement_lead_seconds:
                continue
            spec = self.cfg.models.get(served)
            if not spec:
                log.warning("no ModelSpec for %s; cannot submit replacement", served)
                continue
            log.info("pre-walltime replacement for %s: newest=%s remaining=%.0fs "
                     "(lead=%ds) — submitting successor",
                     served, newest.jobid, remaining, self.cfg.replacement_lead_seconds)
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
                # Best-effort cleanup of OUR claim if submit blew up (v0.3.47: that claim only).
                if payload is not None:
                    try:
                        await self.release_submit_marker(served, payload)
                    except Exception:
                        pass
        return submitted

    # ---- Phase 3a: crash-reboot of perpetual providers (v0.3.26) -----------
    _LIVE_STATES = ("ready", "pending", "booting", "starting")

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
    _REPLACE_ROUTE_PHASES = ("draining", "retiring")
    _RESERVE_PHASES = ("submitting", "booting", "rolling_back")
    _STOP_POLLS = 3
    _STOP_POLL_INTERVAL = 5.0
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
    def _parse_replace_markers(text: str) -> dict[str, dict]:
        now = time.time()
        out: dict[str, dict] = {}
        for chunk in (text or "").split("---END---"):
            chunk = chunk.strip()
            if not chunk:
                continue
            try:
                m = json.loads(chunk)
            except ValueError:
                log.warning("skipping malformed replace marker: %r", chunk[:120])
                continue
            if not isinstance(m, dict):
                continue
            old = str(m.get("old") or "")
            if not old.isdigit():
                continue
            if float(m.get("expires_epoch") or 0) < now:
                continue
            out[old] = m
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
        return set(self._retiring) | shared

    def _reserved_jids(self) -> set[str]:
        """Successors no gateway may route to yet: before cutover, and while rolling back."""
        shared = {str(m.get("new")) for m in self._shared_replace.values()
                  if m.get("phase") in self._RESERVE_PHASES and m.get("new")}
        return set(self._reserved) | shared

    @staticmethod
    def _marker_fields(st: dict, ttl: float) -> dict:
        body = {k: st.get(k) for k in ("old", "new", "served", "models", "group", "phase",
                                       "gateway_id", "op", "started_at")}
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
            stale = (cur.get("phase") in self._REPLACE_TERMINAL
                     or float(cur.get("expires_epoch") or 0) < time.time())
            if not stale or attempt == 2:
                return cur
            log.warning("replace marker for %s is stale (gateway %s, phase %s); removing and re-claiming",
                        jid, cur.get("gateway_id"), cur.get("phase"))
            await self.ssh.exec_remote(["bash", "-lc", f"rm -f {path}"], timeout=10.0)
        return None

    async def _replace_marker_write(self, jid: str, st: dict, ttl: float) -> bool:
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

    def replacements_status(self) -> dict:
        """/health view: replacements run by this process, plus live ones another gateway holds a marker for."""
        view = {k: dict(v) for k, v in self._replacements.items()}
        for jid, m in self._shared_replace.items():
            if jid not in view:
                view[jid] = {**m, "via": "marker"}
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
        ttl = float(self.cfg.cold_start_max_seconds) + 120.0
        cache = await self.refresh()
        released = 0
        for jid, entry in list(self._job_claims.items()):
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
                             drain_timeout_seconds: int | None = None) -> dict:
        """Start a make-before-break replacement of a READY worker (v0.3.43; hardened 44/46).

        Returns once the successor is submitted; the boot wait, reroute, drain and qdel
        run in a background task: submitting -> booting -> draining -> retiring -> done | failed.
        Raises LookupError (unknown worker), ValueError (bad id) or RuntimeError (refused:
        not ready, passive/draining gateway, already in progress, submit in flight, the
        successor would not carry every model, the successor would queue, no lease).
        """
        if not jobid_short.isdigit():
            raise ValueError(f"jobid must be numeric (got {jobid_short!r})")
        if self.cfg.passive:
            raise RuntimeError("passive gateway — replacements run on the primary")
        if getattr(self, "draining", False):
            raise RuntimeError("gateway instance is draining for a hand-over; retry in a minute")
        # One initiation at a time in this process: the checks below and the submit
        # must not interleave with a second request for the same job (review 2026-09-17).
        async with self._replace_lock:
            cur = self._replacements.get(jobid_short)
            if cur and cur.get("phase") not in self._REPLACE_TERMINAL:
                raise RuntimeError(f"replacement of {jobid_short} already in progress "
                                   f"(phase={cur['phase']}, successor={cur['new']})")
            cache = await self.refresh(force=True)
            shared = self._shared_replace.get(jobid_short)
            if shared and shared.get("phase") not in self._REPLACE_TERMINAL:
                raise RuntimeError(f"replacement of {jobid_short} already in progress on "
                                   f"{shared.get('gateway_id')} (phase={shared.get('phase')}, "
                                   f"successor={shared.get('new')})")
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
            for m in successor:
                if await self.find_pending_submit(m):
                    raise RuntimeError(f"a submit for {m} is already in flight; retry once it lands")
            # The successor runs BESIDE the predecessor. If the project cap or the queue
            # has no room for both, it queues until the start deadline cancels it
            # (course-101 59192 -> 67384, 2026-09-17 15:48): refuse up front instead.
            cap = await self.pbs_capacity(spec, grp)
            if not cap.get("ok", True):
                raise RuntimeError(
                    f"a successor for job {jobid_short} would queue, not start ({cap.get('reason')}): "
                    f"{cap.get('detail')}. A replacement needs room for the old and the new worker at once; "
                    f"free capacity first, or DELETE /v1/workers/{jobid_short} and let the next request "
                    f"boot a new worker (that leaves a gap)")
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
            boot_ttl = float(self.cfg.cold_start_max_seconds) + float(drain) + 600.0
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
                new_jid = await self._submit(spec, grp, reason="replacement")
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

    async def _successor_ready(self, models: list[str], new_jid: str, force: bool = False) -> dict[str, "WorkerInfo"]:
        """The successor's ready models from ONE registry snapshot. v0.3.47: refreshing
        per model could assemble "all ready" from snapshots that never agreed."""
        cache = await self.refresh(force=force)
        want = set(models)
        ready: dict[str, WorkerInfo] = {}
        for w in cache.values():
            if (self._jid(w) == new_jid and w.served_model_name in want and w.state == "ready"
                    and w.host and w.host != "pending"):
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
            deadline = since + self.cfg.cold_start_max_seconds
            tick = 0
            ready: dict[str, WorkerInfo] = {}
            while time.monotonic() < deadline:
                await asyncio.sleep(5)
                ready = await self._successor_ready(models, new_jid)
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
                raise TimeoutError(f"successor {new_jid} not ready within {self.cfg.cold_start_max_seconds}s "
                                   f"(still loading: {', '.join(waiting)})")
            await self.release_submit_marker(primary, payload)
            marker_held = False
            # 2. Cutover: publish draining (marker + lease) first; only then does routing
            #    change — predecessor out, successor in — and the forwards swap.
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
            fresh = await self._successor_ready(models, new_jid, force=True)
            lost = [m for m in models if m not in fresh]
            if lost:
                raise RuntimeError(f"successor {new_jid} is not ready at retirement ({', '.join(lost)}); "
                                   f"keeping {old_jid}")
            await self._publish_phase(old_jid, st, 300.0)
            res = await self.stop_worker(old_jid)
            st["qdel"] = res.get("qdel")
            if not res.get("stopped"):
                raise RuntimeError(f"qdel of {old_jid} not confirmed: {res.get('error')}")
            qdel_confirmed = True
            st["phase"] = "done"
            log.info("replace_worker(%s): done; %s now serves %s", old_jid, new_jid, ",".join(models))
        except Exception as e:
            failed_at = st.get("phase")
            st["failed_at"] = failed_at
            st["error"] = f"{type(e).__name__}: {e}"
            if qdel_confirmed:
                st["predecessor"] = "retired"
            elif failed_at in ("submitting", "booting"):
                st["predecessor"] = "untouched"
            else:
                st["predecessor"] = "still running; routable again"
            log.error("replace_worker(%s): FAILED during %s: %s (predecessor %s)",
                      old_jid, failed_at, e, st["predecessor"])
            # Back to the predecessor. A successor that never took over is drained and
            # cancelled; one that already serves while the predecessor's qdel is
            # unconfirmed (failed at retiring) is kept.
            if new_jid and failed_at in ("submitting", "booting", "draining"):
                try:
                    await self._roll_back_successor(st, drain, peers)
                except Exception as re_:
                    st["successor"] = f"rollback failed: {type(re_).__name__}: {re_}"
                    log.error("replace_worker(%s): rollback of successor %s failed: %s", old_jid, new_jid, re_)
            st["phase"] = "failed"
        finally:
            self._retiring.discard(old_jid)
            self._reserved.discard(new_jid)
            if marker_held:
                try:
                    await self.release_submit_marker(primary, payload)
                except Exception:
                    pass
            await self._replace_release(old_jid, st)
            if st.get("phase") == "failed" and new_jid:
                try:
                    await self._sweep_job_claims()
                except Exception as e:
                    log.warning("claim sweep after failed replacement of %s: %s", old_jid, e)
            st["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # ---- v0.3.44: qdel that is confirmed, never assumed ---------------------
    async def _qdel(self, jid: str, force: bool = False) -> tuple[int | None, str]:
        """(exit status, output) of qdel; exit status None when qdel did not run at all."""
        flag = "-W force " if force else ""
        rc, out, err = await self.ssh.exec_remote(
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

    async def _pbs_job_gone(self, jid: str) -> bool | None:
        """True: PBS reports the job exiting (E), finished (F/X) or unknown. False: still
        queued, running or held. None: could not tell (SSH or qstat failure)."""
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
            return True if "unknown job id" in text.lower() else None
        try:
            jobs = json.loads(text.split("__RC__=")[0]).get("Jobs") or {}
        except (ValueError, AttributeError):
            return None
        for k, j in jobs.items():
            if k.split(".")[0] == jid:
                return str(j.get("job_state") or "") in ("E", "F", "X")
        return None

    async def _wait_job_gone(self, jid: str) -> bool | None:
        gone: bool | None = None
        for i in range(self._STOP_POLLS):
            gone = await self._pbs_job_gone(jid)
            if gone is True:
                return True
            if i < self._STOP_POLLS - 1:
                await asyncio.sleep(self._STOP_POLL_INTERVAL)
        return gone

    async def _qdel_confirmed(self, jid: str) -> tuple[str, bool | None]:
        rc, msg = await self._qdel(jid)
        notes = [f"qdel rc={rc}: {msg or 'ok'}"]
        if rc is None:
            return "; ".join(notes), None
        gone = await self._wait_job_gone(jid)
        if gone is False:
            rc2, msg2 = await self._qdel(jid, force=True)
            notes.append(f"qdel -W force rc={rc2}: {msg2 or 'ok'}")
            gone = await self._wait_job_gone(jid)
        return "; ".join(notes), gone

    async def stop_worker(self, jobid_short: str) -> dict:
        """qdel a worker and clean its registry entry. Returns a status dict.

        Called from the DELETE /v1/workers/{jobid} endpoint so clients
        (OpenCode, Claude Code users, curl) can kill a worker early instead
        of waiting out the idle timer. Any gateway can do this — qdel runs
        on the cluster over the shared SSH master, and rm is idempotent.

        v0.3.44: the job's end is CONFIRMED with qstat (exiting, finished or unknown)
        before the registry entry and forwards are removed; qdel -W force is tried if
        a plain qdel leaves it running. Unconfirmed -> stopped=False, nothing cleaned
        up (the old shell `qdel || qdel -W force || true` reported every failure as ok).
        v0.3.46: in-flight counts are left to the requests that own them (each one
        ends its own count when its stream closes), never reset here.
        """
        if not jobid_short.isdigit():
            raise ValueError(f"jobid must be numeric (got {jobid_short!r})")

        cache = await self.refresh(force=True)
        # A multi-model job has several cache entries sharing the jobid.
        matches = [w for w in cache.values()
                   if w.jobid.split(".")[0] == jobid_short]
        w = matches[0] if matches else None

        qdel_msg, gone = await self._qdel_confirmed(jobid_short)
        if gone is not True:
            error = ("job still queued or running after qdel and qdel -W force" if gone is False
                     else "could not confirm the job ended (qdel or qstat did not answer)")
            log.error("stop_worker(%s): NOT stopped: %s [%s]; registry entry and forwards left in place",
                      jobid_short, error, qdel_msg)
            return {"jobid": jobid_short, "was_known": bool(w),
                    "served_model_name": w.served_model_name if w else None,
                    "qdel": qdel_msg, "stopped": False, "error": error}

        # Give the worker's EXIT trap a moment to clean up on its own, then
        # remove any remaining registry JSON — both single-model
        # (<jid>.json) and multi-model (<jid>__<served>.json) layouts.
        await asyncio.sleep(2)
        await self.ssh.exec_remote(
            ["bash", "-lc",
             f"rm -f {shlex.quote(self.cfg.cluster_registry_dir)}/{jobid_short}.json "
             f"{shlex.quote(self.cfg.cluster_registry_dir)}/{jobid_short}__*.json"],
            timeout=10.0,
        )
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
        cache = await self.refresh(force=True)
        if not cache:
            return 0

        # PBS list of alive jobs for this user. Anything in R/Q/H/W/B/T
        # states is treated as alive; C/F (completed/finished) → dead.
        rc, out, err = await self.ssh.exec_remote(
            ["bash", "-lc",
             "source /etc/profile.d/pbs.sh 2>/dev/null; "
             "/opt/pbs/bin/qstat -u \"$(whoami)\" 2>/dev/null | "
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
            # reg_file covers both layouts: <jid>.json and <jid>__<served>.json
            path = f"{self.cfg.cluster_registry_dir}/{w.reg_file}"
            log.info("reaping stale registry %s (model=%s state=%s age=%.0fs jobid not in qstat)",
                     w.reg_file, w.served_model_name, w.state, age)
            rc, _out, err = await self.ssh.exec_remote(
                ["bash", "-lc", f"rm -f {shlex.quote(path)}"],
                timeout=10.0,
            )
            if rc != 0:
                log.warning("rm of stale %s failed: %s", path, err.strip()[:120])
                continue
            await self._finalize_worker_exit(w, "stale")
            reaped += 1
        return reaped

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
                log.exception("replacement_loop tick error: %s", e)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass
        log.info("replacement loop stopped")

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

    async def _submit(self, spec: ModelSpec, group: "GroupSpec | None" = None, reason: str = "request") -> str:
        """Run worker_submit.sh on the cluster; returns the jobid.

        When `group` is given, the job is submitted with that group's PBS
        project code + queue and tagged with the group name in the registry
        (this is what makes each group's GPU-hours bill to their own code).
        Falls back to the default group, then to the model TOML's own
        [pbs] section when no group is known (v1 behavior).
        """
        self._submits_in_flight += 1
        try:
            return await self._submit_inner(spec, group, reason)
        finally:
            self._submits_in_flight -= 1

    async def _submit_inner(self, spec: ModelSpec, group: "GroupSpec | None", reason: str = "request") -> str:
        if group is None:
            group = self.cfg.group_for(None)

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
        await self._admission_check(spec, group, reason)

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

        try:
            rc, out, err = await self.ssh.exec_remote(
                ["bash", "-lc",
                 f"LLM_GATEWAY_HOME={self.cfg.cluster_llm_gateway_home} "
                 f"REGISTRY_DIR={self.cfg.cluster_registry_dir} "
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
                deadline = time.monotonic() + self.cfg.cold_start_max_seconds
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
                    f"worker for {served} did not become ready within {self.cfg.cold_start_max_seconds}s"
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
                deadline = time.monotonic() + self.cfg.cold_start_max_seconds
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
                            state="boot_failed", end_reason=f"timeout after {self.cfg.cold_start_max_seconds}s",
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
