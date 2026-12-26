"""Per-user request priority by decaying usage (v0.3.64).

A worker runs up to max_running_requests at once. Below that every request starts
immediately and nothing here matters. When it is full, an SGLang worker launched
with --enable-priority-scheduling starts the waiting requests highest priority
first instead of first come, first served. The gateway decides each request's
priority from who is asking and how much they have used that model recently; the
engine enforces it.

Identity: (group, user). User names are unique only within a group, so scores,
the admin view and permanent priority all key on the pair.

Score, per (group, user, model): the weighted tokens of finished requests, halving
every `half_life_seconds` (1 h), plus `inflight_cost_tokens` for each of the user's
requests in flight. Weighted tokens = prompt tokens not served from the prefix cache
+ `output_token_weight` (4) x completion tokens.
  * Finished requests enter the score ONLY from ledger records, each counted once by
    its stable identity (writer host, SQLite rowid) -- the pair the Postgres mirror
    stores as (src_gateway, src_id). This host's ledger is read every 2 s by rowid
    cursor (the start-up replay is the first read; a draining predecessor's requests
    are read as they land). Shared history (Postgres: both gateways' rows) is read
    every 30 s in its own bounded task -- a full, paged pass over the window every
    10 min, so a commit that became visible below the cursor is still found -- and
    MERGED by identity: a mirrored copy of a local record is the same record, a
    lagging mirror or replica only delays rows, and nothing is ever cleared. Each
    score accumulates monotonically in time, so a record arriving late (older than
    the score) adds exactly its decayed share; any arrival order gives the same score.
    Housekeeping (pruning the window's identities) runs from the loop every minute.
  * A request whose response reported no usage (a stream without include_usage, a
    disconnect) is estimated instead: request bytes / 4 without inline base64 media
    as prompt + one token per streamed event (or response bytes / 4). Estimates are
    PERSISTED in this host's ledger file (priority_estimates, never in usage reports)
    and counted when read back, so a hand-over keeps them; they are not mirrored, so a
    cross-host failover starts them over (shown on /health).
  * B4 follow-up: records that name their request (usage.request_id) count once per request:
    reported usage replaces any estimate of the same request, and of two estimates the
    larger counts. A request in flight when its gateway died is charged when its slot is
    freed (docs/B2_SLOTS.md section 3a): the estimate row ('slot', generation).
  * A request is charged as in flight the moment its priority is decided (no await
    in between), and released on every exit; one that never reached a worker (failed
    boot, refused connection) is released at no cost.

Level: base - step x max(0, floor(log10(score / scale_tokens))), never below
`floor`. With the defaults a user (base 20) is 20 below 100k weighted tokens, 15
from 100k, 10 from 1M, 5 from 10M and 0 from 100M; an admin (token role owner,
admin or dev; base 30) sits 10 above at the same usage. Permanent (always
`permanent_priority`, 100) is granted only to identities a delegated issuer cannot
create: a `permanent_users` name on a SUPERADMIN token (owner of the default group,
or a dev token -- only a superadmin or the host CLI can issue those), or a token
listed by prefix in `permanent_tokens`. SGLang pauses a running request only for an
arrival at least `preemption_threshold` (50) higher: with these values only
permanent requests do; everyone else only reorders the queue.

Scope: requests from the groups in `groups`, and from any group that shares their
workers. A group in admission_opt_out_groups (course-101) is never scored, never has a
request changed and never gets the launch flag, even if listed. What a request
carries is decided by the WORKER it is sent to:
  * a worker that registered priority_scheduling (launched with the flag; only
    workers of the listed groups are) gets the gateway's value on chat/completions,
    completions, embeddings and responses: the caller's level in enforce, the user
    base (neutral) otherwise -- so a client can never choose its own priority, also
    after a rollback to observe/off while flagged workers still run;
  * any other worker ignores the field; a client-sent value is still replaced by
    the user base for in-scope callers (in case a flag was not registered).

Modes:
  off      -- nothing is scored (the default without [priority]); client values
              are still neutralised for the listed groups (see above).
  observe  -- every in-scope request is scored and counted (/health, GET
              /v1/admin/priority); no level is sent and no launch changes.
  enforce  -- levels are sent to flagged workers of the SGLang models in `models`
              ("*" = all), and new workers of those models booted for a listed
              group launch with priority scheduling (worker_submit.sh -> sglang.sh).

History after a failover: the standby's own ledger lacks the primary's requests;
the shared read supplies them ([priority] history_host points it at a Postgres that
survives the primary host, e.g. the standby's local replica), and a promotion asks
for one at once. A stalled or unreachable shared pass is bounded (30 s), reported on
/health and retried; local accounting never waits on it.
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import re
import time
from dataclasses import dataclass

log = logging.getLogger("llm_gateway.priority")

MODES = ("off", "observe", "enforce")
# Request types whose SGLang request models carry `priority` (ChatCompletion,
# Completion, Embedding and Responses requests in both images in use, 0.5.14 and
# 0.5.18). /v1/messages has no field: it gets the worker's default (user base).
PRIORITY_PATHS = ("v1/chat/completions", "v1/completions", "v1/embeddings", "v1/responses")
# SGLang 0.5.14 and 0.5.18 drop `priority` on /v1/responses before reaching the scheduler
# (docs/B2_ENGINE_CONTRACT.md 2.1); only these three body routes carry effective priority on SGLang.
SGLANG_EFFECTIVE_PRIORITY_PATHS = ("v1/chat/completions", "v1/completions", "v1/embeddings")
# B2.2 (docs/B2_ENGINE_CONTRACT.md 3.1): vLLM 0.31 takes body `priority` on these, LOWER value
# first, and only under --scheduling-policy priority. /v1/messages carries no body field on either
# engine; the gateway sends a header there instead (headers_for).
VLLM_PRIORITY_PATHS = ("v1/chat/completions", "v1/completions", "v1/responses")
MESSAGES_PATH = "v1/messages"
UNSCORED_PATHS = ("v1/messages/count_tokens",)
ADMIN_ROLES = ("owner", "admin", "dev")
INFLIGHT_MAX_AGE_SECONDS = 4 * 3600      # a request never reported finished stops counting
REBUILD_HALF_LIVES = 6                   # ledger replay window (1/64 weight at the edge)
SHARED_INTERVAL_SECONDS = 30            # shared-history read cadence (and retry after a failure)
SHARED_RECONCILE_SECONDS = 600          # a FULL pass over the window: catches a commit that became
                                        # visible below the cursor (ids can commit out of order)
SHARED_TIMEOUT_SECONDS = 30             # the WHOLE pass, all pages; local accounting never waits on it
SHARED_PAGE_ROWS = 20000
SHARED_OVERLAP_IDS = 1000               # incremental reads re-read this far below the cursor
HOUSEKEEPING_SECONDS = 60               # prune from the loop, not from request traffic
MIRROR_RECONCILE_SECONDS = 60           # estimate mirror anti-entropy cadence (not a loss bound)
MIRROR_PAGE_ROWS = 5000                 # estimates per reconcile page (each page its own commit)
# History readiness (docs/PRIORITY_HISTORY_READINESS.md): in enforce, a caller's level reaches a
# worker only while the history behind it is complete and current; otherwise every request on a
# managed worker gets the neutral user base and scheme requests are refused (503).
READY_LOCAL_SECONDS = 30                # last successful read of this host's own ledger (read every 2 s)
READY_SHARED_SECONDS = 120              # last COMPLETE shared pass; every other source's verified mirror
READY_FULL_SECONDS = 720                # last complete FULL pass over the window
SOURCE_AUDIT_SECONDS = 30               # each gateway audits its own Postgres mirror this often
SOURCE_GRACE_SECONDS = 15               # its rows younger than this may still be in the mirror queue
SLOT_SOURCE = "slot"                    # crash charges: written in Postgres itself, nothing to audit
_INLINE_MEDIA = re.compile(rb"data:[A-Za-z0-9.+/-]*;base64,[A-Za-z0-9+/=]+")


@dataclass(frozen=True)
class PrioritySettings:
    mode: str = "off"
    groups: tuple = ()
    models: tuple = ()
    permanent_users: tuple = ()
    permanent_tokens: tuple = ()
    history_host: str = ""
    half_life_seconds: float = 3600.0
    output_token_weight: float = 4.0
    inflight_cost_tokens: float = 20000.0
    scale_tokens: float = 10000.0
    step: int = 5
    user_base: int = 20
    admin_base: int = 30
    floor: int = 0
    permanent_priority: int = 100
    preemption_threshold: int = 50
    # B2.2: free-scheme accounts start lower (owner-approved default 2026-10-23); they decay to
    # `floor` like everyone. A lower base at comparable use, not precedence of every legacy user.
    scheme_base: int = 10


def _names(raw, key: str) -> tuple:
    v = raw.get(key, [])
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
        log.warning("[config] priority.%s must be a list of names; ignored", key)
        return ()
    return tuple(sorted({x.strip() for x in v}))


def _num(raw, key: str, default, cast, minimum=None):
    if key not in raw:
        return default
    try:
        v = cast(raw[key])
    except (TypeError, ValueError):
        log.warning("[config] priority.%s=%r is not a number; using %s", key, raw[key], default)
        return default
    if isinstance(v, float) and not math.isfinite(v) or (minimum is not None and v < minimum):
        log.warning("[config] priority.%s=%r out of range; using %s", key, raw[key], default)
        return default
    return v


def parse_settings(raw: dict | None) -> PrioritySettings:
    """The [priority] section of the gateway config. Absent = mode off."""
    d = PrioritySettings()
    if not isinstance(raw, dict):
        return d
    mode = str(raw.get("mode", d.mode)).strip().lower()
    if mode not in MODES:
        log.warning("[config] priority.mode %r unknown; using off", mode)
        mode = "off"
    toks = tuple(t for t in _names(raw, "permanent_tokens") if len(t) >= 8)
    if len(toks) != len(_names(raw, "permanent_tokens")):
        log.warning("[config] priority.permanent_tokens: prefixes shorter than 8 characters ignored")
    host = str(raw.get("history_host", "") or "").strip()
    if host and not re.fullmatch(r"[A-Za-z0-9.\-]+(:\d{1,5})?", host):
        log.warning("[config] priority.history_host %r is not host[:port]; ignored", host)
        host = ""
    s = PrioritySettings(
        mode=mode,
        groups=_names(raw, "groups"),
        models=_names(raw, "models"),
        permanent_users=_names(raw, "permanent_users"),
        permanent_tokens=toks,
        history_host=host,
        half_life_seconds=_num(raw, "half_life_seconds", d.half_life_seconds, float, 1.0),
        output_token_weight=_num(raw, "output_token_weight", d.output_token_weight, float, 0.0),
        inflight_cost_tokens=_num(raw, "inflight_cost_tokens", d.inflight_cost_tokens, float, 0.0),
        scale_tokens=_num(raw, "scale_tokens", d.scale_tokens, float, 1.0),
        step=_num(raw, "step", d.step, int, 0),
        user_base=_num(raw, "user_base", d.user_base, int),
        admin_base=_num(raw, "admin_base", d.admin_base, int),
        floor=_num(raw, "floor", d.floor, int),
        permanent_priority=_num(raw, "permanent_priority", d.permanent_priority, int),
        preemption_threshold=_num(raw, "preemption_threshold", d.preemption_threshold, int, 1),
        scheme_base=_num(raw, "scheme_base", d.scheme_base, int),
    )
    top = max(s.user_base, s.admin_base)
    if top - s.floor >= s.preemption_threshold:
        log.warning("[config] priority: user/admin levels span %d >= preemption_threshold %d -- "
                    "ordinary requests can pause running ones", top - s.floor, s.preemption_threshold)
    if (s.permanent_users or s.permanent_tokens) and s.permanent_priority - top < s.preemption_threshold:
        log.warning("[config] priority: permanent_priority %d is less than preemption_threshold above "
                    "the highest base (%d); permanent users will not preempt", s.permanent_priority, top)
    return s


def history_dsn(dsn: str, host: str) -> str:
    """The [postgres] dsn with its host[:port] replaced (the credentials stay where they
    already are; this never logs either)."""
    if not dsn or not host:
        return dsn
    return re.sub(r"@[^/@?]+(?=/|\?|$)", "@" + host, dsn, count=1)


@dataclass(frozen=True)
class Decision:
    group: str
    user: str
    model: str
    basis: str        # permanent | admin | user | scheme
    score: int        # weighted tokens, decayed, incl. in-flight
    inflight: int
    priority: int


class PriorityTracker:
    """Scores and levels. Every method runs on the event loop (no locks); ledger and
    shared-history reads run in threads/tasks and only their rows are applied here."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._ledger: dict[tuple, list] = {}       # key -> [score, at]: ledger rows
        self._est: dict[tuple, list] = {}          # key -> [score, at]: estimates (this process)
        self._inflight: dict[int, tuple] = {}      # handle -> (key, started)
        self._basis: dict[tuple, str] = {}         # key -> basis of its last live request
        self._ids = itertools.count(1)
        self._ends = 0
        # Ledger records are counted once each, by stable identity: (writer host, SQLite
        # rowid) -- the same pair the Postgres mirror stores as (src_gateway, src_id) --
        # so a local record and its mirrored copy are one record, whichever is read first.
        self.local_source = ""                     # this host's writer identity (PgWriter.src_gateway)
        self._known: dict[tuple, float] = {}       # identity -> ts (pruned with the window)
        # B4 follow-up: records that name their request count at most once per request.
        # Reported usage replaces any estimate of the same request; of two estimates (the
        # serving gateway's own, a crash release's) the larger counts, the earlier on a tie.
        # Order-independent.
        self._req_est: dict[str, list] = {}        # request id -> [key, weighted tokens, ts]
        self._req_by_key: dict[tuple, set] = {}    # key -> request ids in _req_est
        self._req_actual: dict[str, float] = {}    # request id -> ts: reported usage counted
        # An estimate counted WITHOUT a request id (an older mirror row, a lossy backfill) is
        # re-counted per request once a later read names its request (the repaired row):
        # ident -> (key, weighted tokens, ts), kept for the window.
        self._plain_est: dict[tuple, tuple] = {}
        self.cursor = 0                            # last read local usage rowid
        self.est_cursor = 0                        # last read local estimate rowid
        self.sqlite_from_ts: int | None = None     # None = the first (start-up) read is owed
        self.shared_cursor = 0                     # last read Postgres usage id
        self.shared_est_cursor = 0                 # last read Postgres priority_estimates id (v0.3.66)
        self.shared_reason: str | None = None      # an immediate shared read is owed (promotion)
        self._shared_tried = 0.0
        self._shared_full_at = 0.0                 # last COMPLETED full pass over the window
        self._mirror_tried = 0.0                   # last estimate-mirror reconcile attempt
        self._housekept = 0.0
        self.decisions = 0
        self.by_level: dict[int, int] = {}
        self.injected = 0
        self.neutralized = 0
        self.headers_stripped = 0          # B2.2: requests whose client control headers were dropped
        self.launch_flagged = 0
        self.launch_withheld = 0           # enforce launches started neutral: not a verified replacement
        self.accounting = {"reported": 0, "estimated": 0, "estimated_tokens": 0, "unaccounted": 0,
                           "released_unforwarded": 0, "ledger_rows": 0, "estimate_rows": 0, "shared_rows": 0,
                           "shared_estimate_rows": 0, "slot_release_estimates": 0, "slot_release_tokens": 0,
                           "estimates_superseded": 0, "estimates_reidentified": 0,
                           "rejected_pre_inference": 0, "rejected_waived_tokens": 0}
        self.history = {"local": None, "shared": None, "errors": 0, "last_error": None, "estimate_mirror": None,
                        "mirror_audit": None}
        # History readiness. A shared pass is COMPLETE when every page was read AND the pass's
        # snapshot holds no window row this host has not read (per source); only a complete
        # FULL pass clears `_shared_broken`, which any failure or gap sets again.
        self.shared_expected = False               # a shared history is configured (set by the app)
        self._local_ok_at: float | None = None     # last local read that reached the ledger's end
        self._shared_ok_at: float | None = None    # last complete pass
        self._shared_full_ok_at: float | None = None
        self._shared_broken = True
        self._force_full = False                   # the next pass is FULL (after a failure or a gap)
        self._seen: dict[int, tuple] = {}          # Postgres usage id -> (ts, source): read
        self._seen_est: dict[int, tuple] = {}      # Postgres estimate id -> (ts, source): read
        self._gaps: dict = {}                      # last pass: "table:source" -> rows not read
        self._sources: dict = {}                   # source -> its latest mirror audit (snapshot)
        self._window_sources: set = set()          # sources with rows in the window (snapshot)
        self._audit_tried = 0.0
        self.readiness = {"ready": False, "reason": "starting", "since": None, "transitions": 0,
                          "fallbacks": 0, "scheme_refused": 0}

    @property
    def settings(self) -> PrioritySettings:
        return getattr(self.cfg, "priority", None) or PrioritySettings()

    @property
    def mode(self) -> str:
        return self.settings.mode

    # -- scope -------------------------------------------------------------
    def _opted_out(self) -> set:
        return set(getattr(self.cfg, "admission_opt_out_groups", ()) or ())

    def in_scope(self, group: str | None) -> bool:
        """`group` is listed or shares a listed group's workers, and is not opted out.
        Independent of the mode: client-sent priority is neutralised even in off."""
        s = self.settings
        if not group or not s.groups:
            return False
        out = self._opted_out()
        if group in out:
            return False
        return bool(set(self.cfg.shared_worker_groups(group)) & (set(s.groups) - out))

    def scored(self, group: str | None) -> bool:
        return self.mode != "off" and self.in_scope(group)

    def model_enabled(self, spec) -> bool:
        """SGLang, and since B2.2 vLLM (its launcher passes --scheduling-policy priority)."""
        m = self.settings.models
        return (getattr(spec, "backend_name", "") in ("sglang", "vllm")
                and ("*" in m or spec.served_name in m))

    def managed(self, worker) -> bool:
        """The worker registered that it runs priority scheduling, and belongs to a listed,
        not opted-out group (only those are ever launched with it)."""
        g = getattr(worker, "group", None)
        return (getattr(worker, "priority_scheduling", False) is True
                and g in self.settings.groups and g not in self._opted_out())

    def launches_with_priority(self, group_name: str | None, specs) -> bool:
        s = self.settings
        return (s.mode == "enforce" and bool(group_name) and group_name in s.groups
                and group_name not in self._opted_out()
                and bool(specs) and all(self.model_enabled(sp) for sp in specs))

    def launch_priority(self, group_name: str | None, specs, *, verified: bool) -> str | None:
        """What this launch gets: None (out of scope, or not enforce), "flagged" or "withheld".
        In enforce, only a verified replacement (submitted with the pre-cutover verification
        binding, cut over only after the gate's approval) starts with priority scheduling. Every
        other launch of an in-scope model (a request cold start, a crash reboot, an admin boot,
        an unverified renewal) starts neutral and is counted, so no priority-enabled worker
        can serve without verification and the approval policy (docs/REQUEST_PRIORITY.md)."""
        if not self.launches_with_priority(group_name, specs):
            return None
        if verified:
            self.launch_flagged += 1
            return "flagged"
        self.launch_withheld += 1
        return "withheld"

    def launch_env(self) -> str:
        """Env prefix for worker_submit.sh (validated there, passed into the job)."""
        s = self.settings
        return (f"LLMGW_PRIORITY_SCHEDULING=1 "
                f"LLMGW_PRIORITY_PREEMPT_THRESHOLD={int(s.preemption_threshold)} "
                f"LLMGW_PRIORITY_DEFAULT={int(s.user_base)} ")

    def _wire_level(self, spec, decision: "Decision | None", worker) -> int:
        """The level a priority-scheduling worker gets, in the gateway's domain (higher = more
        important): the caller's in enforce on a managed worker of an enabled model, else the
        neutral user base -- so no client chooses its own priority."""
        if (self.mode == "enforce" and decision is not None and self.managed(worker)
                and self.model_enabled(spec)):
            if not self.history_ready():           # never enforce from incomplete history
                self.readiness["fallbacks"] += 1
                return int(self.settings.user_base)
            self.injected += 1
            return int(decision.priority)
        return int(self.settings.user_base)

    def scheme_refusal(self, *, spec, path: str, group: str | None,
                       decision: "Decision | None", worker=None,
                       check_worker: bool = True) -> str | None:
        """B2.2: why a scheme request must be refused (503) before dispatch, or None when
        effective lower priority will be enforced on `worker`. Free-scheme generation traffic
        never runs at the neutral user base or on an FCFS worker."""
        if path in UNSCORED_PATHS:
            return None
        if (self.mode != "enforce" or not self.scored(group)
                or decision is None or decision.basis != "scheme"
                or not self.model_enabled(spec)):
            return (f"scheme requests on '{spec.served_name}' require active priority enforcement; "
                    "retry shortly")
        if not self.history_ready():                # never at the neutral base instead
            self.readiness["scheme_refused"] += 1
            return (f"scheme requests on '{spec.served_name}' require current priority history; "
                    "retry shortly")
        backend = getattr(spec, "backend_name", "")
        if backend == "sglang":
            route_ok = path in SGLANG_EFFECTIVE_PRIORITY_PATHS or path == MESSAGES_PATH
        elif backend == "vllm":
            route_ok = path in VLLM_PRIORITY_PATHS or path == MESSAGES_PATH
        else:
            route_ok = False
        if not route_ok:
            return (f"scheme requests on '{spec.served_name}' ('/{path}') do not have an effective "
                    "priority carrier")
        if not check_worker:
            return None
        if worker is None or not self.managed(worker):
            return (f"no priority-enabled worker is ready for '{spec.served_name}'; "
                    "scheme requests cannot be dispatched without priority scheduling")
        if path == MESSAGES_PATH and backend == "sglang" and not getattr(worker, "worker_key", False):
            return (f"scheme requests on '{spec.served_name}' ('/{path}') require a keyed "
                    "priority-enabled worker")
        return None

    def body_for(self, body: bytes, *, spec, path: str, group: str | None,
                 decision: "Decision | None", worker) -> bytes:
        """The body as sent to `worker` (SGLang and, since B2.2, vLLM models; routes whose
        request carries `priority`). A worker that registered priority scheduling ALWAYS gets
        the gateway's value: the caller's level in enforce when the worker is managed (a listed
        group's), else the neutral user base -- so no client chooses its own priority, after
        a rollback or a narrowed scope included. vLLM orders LOWER values first, so it gets
        the negated level. Any other worker ignores the field; a client-sent value is still
        neutralised for in-scope callers. An out-of-scope caller on an ordinary worker
        (course-101 on its own workers) is never touched."""
        backend = getattr(spec, "backend_name", "")
        paths = PRIORITY_PATHS if backend == "sglang" else VLLM_PRIORITY_PATHS if backend == "vllm" else ()
        if not body or path not in paths:
            return body
        flagged = getattr(worker, "priority_scheduling", False) is True
        if not flagged and not self.in_scope(group):
            return body
        try:
            d = json.loads(body)
        except Exception:
            return body
        if not isinstance(d, dict):
            return body
        sign = -1 if backend == "vllm" else 1
        if flagged:
            d["priority"] = sign * self._wire_level(spec, decision, worker)
        elif "priority" in d:
            d["priority"] = sign * int(self.settings.user_base)
            self.neutralized += 1
        else:
            return body
        return json.dumps(d).encode()

    def headers_for(self, headers: dict, *, spec, path: str, group: str | None, scheme: bool,
                    decision: "Decision | None", worker) -> tuple[dict, dict]:
        """B2.2 (docs/B2_PRIORITY.md section 2): (client headers to forward, gateway headers to
        add AFTER the proxy's own filtering). Scheme callers lose every client control header
        an engine honours (x-vllm-*, x-request-id); in-scope legacy callers lose x-vllm-*
        always and x-request-id on priority-scheduling workers (owner decision 2026-10-23);
        out-of-scope callers (course-101, opted-out groups) are untouched. x-override-* is dropped
        for everyone by the proxy (B2a). On /v1/messages, where no body field exists, a
        priority-scheduling worker gets the gateway's level as a header: x-override-priority
        on a keyed SGLang worker (0.5.18 applies it), X-Vllm-Priority (negated) on vLLM."""
        out = headers
        if scheme or self.in_scope(group):
            flagged = getattr(worker, "priority_scheduling", False) is True
            drop_rid = scheme or flagged
            out = {k: v for k, v in headers.items()
                   if not k.lower().startswith("x-vllm-") and not (drop_rid and k.lower() == "x-request-id")}
            if len(out) != len(headers):
                self.headers_stripped += 1
        extra: dict = {}
        if path == MESSAGES_PATH and getattr(worker, "priority_scheduling", False) is True:
            backend = getattr(spec, "backend_name", "")
            if backend == "sglang" and getattr(worker, "worker_key", False):
                extra["x-override-priority"] = str(self._wire_level(spec, decision, worker))
            elif backend == "vllm":
                extra["X-Vllm-Priority"] = str(-self._wire_level(spec, decision, worker))
        return out, extra

    @staticmethod
    def prompt_estimate(body: bytes | None) -> int:
        """Prompt tokens of a request whose response reports no usage: bytes / 4 of the
        body without inline base64 media (an image is not 250k tokens of text)."""
        if not body:
            return 0
        return len(_INLINE_MEDIA.sub(b"", body)) // 4

    @staticmethod
    def requested_max_tokens(body: bytes | None) -> int | None:
        """The output ceiling the request asked for (max_tokens, max_completion_tokens or
        max_output_tokens), or None."""
        try:
            d = json.loads(body or b"")
        except (ValueError, TypeError):
            return None
        if not isinstance(d, dict):
            return None
        for k in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            v = d.get(k)
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                return v
        return None

    def crash_charge(self, prompt_est: int, max_tokens: int | None) -> int:
        """B4 follow-up (owner decision 2026-10-23): what a dispatched request whose gateway
        died is charged when its slot is freed. The surviving gateway cannot know the output,
        so the prompt estimate plus the in-flight charge the policy already applies to a
        request of unknown cost, capped at the weighted output the request asked for."""
        s = self.settings
        out = s.inflight_cost_tokens
        if max_tokens:
            out = min(out, s.output_token_weight * max_tokens)
        return int(max(0, prompt_est) + out)

    # -- identity ------------------------------------------------------------
    def permanent(self, user: str, *, superadmin: bool = False, token_prefix: str = "") -> bool:
        s = self.settings
        return ((superadmin and user in s.permanent_users)
                or bool(token_prefix and token_prefix in s.permanent_tokens))

    def basis(self, user: str, role: str | None, *, superadmin: bool = False,
              token_prefix: str = "", scheme: bool = False) -> str:
        if scheme:                       # B2.2: never permanent or admin, whatever it is called
            return "scheme"
        if self.permanent(user, superadmin=superadmin, token_prefix=token_prefix):
            return "permanent"
        return "admin" if role in ADMIN_ROLES else "user"

    # -- scoring -------------------------------------------------------------
    def cost(self, prompt=0, completion=0, cached=0) -> float:
        p = max(0, int(prompt or 0) - int(cached or 0))
        return p + self.settings.output_token_weight * max(0, int(completion or 0))

    def _decayed(self, store: dict, key: tuple, now: float) -> float:
        v = store.get(key)
        if not v:
            return 0.0
        return v[0] * 0.5 ** (max(0.0, now - v[1]) / self.settings.half_life_seconds)

    def _add(self, store: dict, key: tuple, cost: float, at: float) -> None:
        """Monotonic accumulator: the score's timestamp never moves back. A record newer
        than the score decays the score to the record's time; an OLDER record (shared
        history, a late commit) is decayed to the score's time before it is added. Any
        arrival order gives the same score."""
        if cost <= 0:
            return
        v = store.get(key)
        hl = self.settings.half_life_seconds
        if not v:
            store[key] = [cost, at]
        elif at >= v[1]:
            store[key] = [v[0] * 0.5 ** ((at - v[1]) / hl) + cost, at]
        else:
            store[key] = [v[0] + cost * 0.5 ** ((v[1] - at) / hl), v[1]]

    def _remove(self, store: dict, key: tuple, cost: float, at: float) -> None:
        """Take one record counted by _add back out. Its contribution is exact: the score's
        timestamp is never older than a record already in it."""
        v = store.get(key)
        if not v:
            return                                  # pruned: decayed below one token
        v[0] = max(0.0, v[0] - cost * 0.5 ** (max(0.0, v[1] - at) / self.settings.half_life_seconds))

    def score(self, key: tuple, now: float | None = None) -> float:
        now = time.time() if now is None else now
        hl = self.settings.half_life_seconds
        per_request = sum(c * 0.5 ** (max(0.0, now - t) / hl)
                          for c, t in (self._req_est[r][1:] for r in self._req_by_key.get(key, ())))
        return self._decayed(self._ledger, key, now) + self._decayed(self._est, key, now) + per_request

    def inflight(self, key: tuple, now: float | None = None) -> int:
        now = time.time() if now is None else now
        return sum(1 for k, t in self._inflight.values()
                   if k == key and now - t < INFLIGHT_MAX_AGE_SECONDS)

    def level(self, basis: str, score: float) -> int:
        s = self.settings
        if basis == "permanent":
            return int(s.permanent_priority)
        base = s.admin_base if basis == "admin" else s.scheme_base if basis == "scheme" else s.user_base
        drop = 0
        if score > 0:
            drop = max(0, math.floor(math.log10(score / s.scale_tokens) + 1e-9))
        return int(max(s.floor, base - s.step * drop))

    def decide(self, *, user: str, role: str | None, group: str, model: str,
               superadmin: bool = False, token_prefix: str = "", scheme: bool = False,
               now: float | None = None) -> Decision:
        """Pure: what this caller's next request to `model` would get."""
        now = time.time() if now is None else now
        key = (group, user, model)
        b = self.basis(user, role, superadmin=superadmin, token_prefix=token_prefix, scheme=scheme)
        n = self.inflight(key, now)
        sc = self.score(key, now) + n * self.settings.inflight_cost_tokens
        return Decision(group=group, user=user, model=model, basis=b,
                        score=int(round(sc)), inflight=n, priority=self.level(b, sc))

    def reserve(self, *, now: float | None = None, **who) -> tuple:
        """decide() and charge the request as in flight in one step (no await between),
        so concurrent arrivals see each other. Returns (decision, handle)."""
        now = time.time() if now is None else now
        d = self.decide(now=now, **who)
        return d, self.begin(d, now=now)

    def begin(self, d: Decision, now: float | None = None) -> int:
        now = time.time() if now is None else now
        hid = next(self._ids)
        key = (d.group, d.user, d.model)
        self._inflight[hid] = (key, now)
        self._basis[key] = d.basis
        self.decisions += 1
        self.by_level[d.priority] = self.by_level.get(d.priority, 0) + 1
        return hid

    def end(self, hid: int, *, found: bool = True, prompt_est: int = 0, completion_est: int = 0,
            now: float | None = None) -> "tuple | None":
        """The request reached a worker and finished. Reported usage reaches the score
        through the ledger read; for a response that reported none this returns the
        estimate to PERSIST, (group, user, model, weighted tokens) -- it is counted when
        the estimate record is read back, so it survives a hand-over like usage does."""
        entry = self._inflight.pop(hid, None)
        if entry is None:
            return None
        self._ends += 1
        if found:
            self.accounting["reported"] += 1
            return None
        c = self.cost(prompt_est, completion_est, 0)
        if c <= 0:
            self.accounting["unaccounted"] += 1
            return None
        self.accounting["estimated"] += 1
        self.accounting["estimated_tokens"] += int(c)
        return (*entry[0], int(c))

    def end_rejected(self, hid: int, *, prompt_est: int = 0, completion_est: int = 0) -> None:
        """The worker refused the request before inference (rejections.py): nothing is charged
        or persisted. Counted apart from estimates, with the estimate it would have carried;
        its usage record is written as for any other answer."""
        if self._inflight.pop(hid, None) is None:
            return
        self._ends += 1
        self.accounting["rejected_pre_inference"] += 1
        self.accounting["rejected_waived_tokens"] += int(self.cost(prompt_est, completion_est, 0))

    def release(self, hid: int) -> None:
        """The request ended before it was forwarded (refused, timed out, failed)."""
        if self._inflight.pop(hid, None) is not None:
            self.accounting["released_unforwarded"] += 1

    def housekeeping(self, now: float | None = None) -> bool:
        """Prune at most once per HOUSEKEEPING_SECONDS; called from the ledger loop, so an
        idle (passive) gateway that only reads shared history still prunes."""
        now = time.time() if now is None else now
        if now - self._housekept < HOUSEKEEPING_SECONDS:
            return False
        self._housekept = now
        self.prune(now)
        return True

    def prune(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        for hid, (_k, t) in list(self._inflight.items()):
            if now - t >= INFLIGHT_MAX_AGE_SECONDS:
                del self._inflight[hid]
        live = {k for k, _t in self._inflight.values()}
        for store in (self._ledger, self._est):
            for k in list(store):
                if k not in live and self._decayed(store, k, now) < 1.0:
                    del store[k]
        edge = self.window_start(now)
        for ref, (k, _c, ts) in list(self._req_est.items()):
            if ts < edge:
                del self._req_est[ref]
                self._req_by_key.get(k, set()).discard(ref)
        for k in [k for k, refs in self._req_by_key.items() if not refs]:
            del self._req_by_key[k]
        for ref, ts in list(self._req_actual.items()):
            if ts < edge:
                del self._req_actual[ref]
        for k in list(self._basis):
            if k not in live and k not in self._ledger and k not in self._est and k not in self._req_by_key:
                del self._basis[k]
        for ident, ts in list(self._known.items()):
            if ts < edge:
                del self._known[ident]
        for ident, (_k, _c, ts) in list(self._plain_est.items()):
            if ts < edge:
                del self._plain_est[ident]

    # -- ledger --------------------------------------------------------------
    def window_start(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        return int(now - REBUILD_HALF_LIVES * self.settings.half_life_seconds)

    def local_query(self, now: float | None = None) -> tuple:
        """(usage after_id, estimate after_id, since_ts) for the next local read; the
        first read replays the window."""
        if self.sqlite_from_ts is None:
            self.sqlite_from_ts = self.window_start(now)
            self.cursor = self.est_cursor = 0
        return self.cursor, self.est_cursor, self.sqlite_from_ts

    def _count(self, ident: tuple, store: dict, group, user, model, cost: float, ts) -> bool:
        if ident in self._known:
            return False
        self._known[ident] = float(ts)
        self._add(store, (group, user, model), cost, float(ts))
        return True

    def _count_request_estimate(self, ident: tuple, ref: str, group, user, model, cost: float, ts) -> bool:
        """An estimate that names its request: kept per request, and never counted once the
        request's reported usage was. Of two estimates the one first in the order (larger
        cost, then EARLIER timestamp) is kept -- a total order, so the kept record and its
        decay are the same whichever arrives first (review of 1a4c668, finding 2)."""
        if ident in self._known:
            return False
        self._known[ident] = float(ts)
        if ref in self._req_actual:
            self.accounting["estimates_superseded"] += 1
            return True
        key, cur = (group, user, model), self._req_est.get(ref)
        if cur is None or (float(cost), -float(ts)) > (cur[1], -cur[2]):
            if cur is not None:
                self._req_by_key.get(cur[0], set()).discard(ref)
            self._req_est[ref] = [key, float(cost), float(ts)]
            self._req_by_key.setdefault(key, set()).add(ref)
        return True

    def _count_estimate(self, ident: tuple, ref, group, user, model, cost: float, ts) -> bool:
        """One estimate record, local or shared. Without a request id it adds up as before (and
        is remembered); once a later read of the SAME record names its request -- a mirror row
        whose request_id was repaired -- its plain count is taken back and it counts per request
        instead, so a gateway that read the row before its repair converges."""
        if ref and ident in self._plain_est:
            key0, cost0, ts0 = self._plain_est.pop(ident)
            self._remove(self._est, key0, cost0, ts0)
            self._known.pop(ident, None)
            self.accounting["estimates_reidentified"] += 1
        if ref:
            return self._count_request_estimate(ident, ref, group, user, model, cost, ts)
        if self._count(ident, self._est, group, user, model, cost, ts):
            self._plain_est[ident] = ((group, user, model), float(cost), float(ts))
            return True
        return False

    def _note_reported(self, ref: str | None, quality: str | None, ts) -> None:
        """A usage record with reported usage replaces any estimate of the same request."""
        if not ref or quality != "reported":
            return
        self._req_actual[ref] = float(ts)
        cur = self._req_est.pop(ref, None)
        if cur is not None:
            self._req_by_key.get(cur[0], set()).discard(ref)
            self.accounting["estimates_superseded"] += 1

    def ingest(self, rows, now: float | None = None) -> int:
        """Local usage rows (id, ts, user, group, model, prompt, completion, cached
        [, request_id, usage_quality]), ascending id. Each record once, by identity (this
        host, rowid)."""
        n = 0
        for row in rows:
            rid, ts, user, group, model, prompt, completion, cached, ref, quality = (tuple(row) + (None, None))[:10]
            if rid <= self.cursor:
                continue
            self.cursor = rid
            if not self.in_scope(group):
                continue
            if self._count((self.local_source, rid), self._ledger, group, user, model,
                           self.cost(prompt, completion, cached), ts):
                self._note_reported(ref, quality, ts)
                n += 1
            elif ref and ref not in self._req_actual:
                self._note_reported(ref, quality, ts)   # first read of it carried no request id
        self.accounting["ledger_rows"] += n
        self._note_local(now)
        return n

    def ingest_estimates(self, rows, now: float | None = None) -> int:
        """Persisted estimates (id, ts, group, user, model, tokens[, request_id]), ascending id."""
        n = 0
        for row in rows:
            rid, ts, group, user, model, tokens, ref = (tuple(row) + (None,))[:7]
            if rid <= self.est_cursor:
                continue
            self.est_cursor = rid
            if not self.in_scope(group):
                continue
            ident = (self.local_source, "est", rid)
            if self._count_estimate(ident, ref, group, user, model, float(tokens or 0), ts):
                n += 1
        self.accounting["estimate_rows"] = self.accounting.get("estimate_rows", 0) + n
        self._note_local(now)
        return n

    def _note_local(self, now) -> None:
        self.history["local"] = {"at": int(time.time() if now is None else now), "since": self.sqlite_from_ts,
                                 "cursor": self.cursor, "estimate_cursor": self.est_cursor}

    def ingest_failed(self, err: str) -> None:
        self.history["errors"] += 1
        self.history["last_error"] = err[:300]

    # -- shared history (Postgres: both gateways' rows) ----------------------
    def request_shared(self, reason: str) -> None:
        """Read shared history now (promotion), not at the next interval."""
        self.shared_reason = reason
        self._shared_tried = 0.0

    def shared_due(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now - self._shared_tried >= SHARED_INTERVAL_SECONDS

    def shared_query(self, now: float | None = None) -> tuple:
        """(after_id, since_ts, full) for the next shared pass. Incremental passes re-read
        SHARED_OVERLAP_IDS below the cursor; every SHARED_RECONCILE_SECONDS (and the first
        time) the pass is FULL -- the whole window from its first id, paged -- so a record
        committed out of id order is found however far the cursor has moved. Identities
        make any re-read free. After a failure or a coverage gap the next pass is FULL too
        (history readiness)."""
        now = time.time() if now is None else now
        self._shared_tried = now
        full = self._force_full or now - self._shared_full_at >= SHARED_RECONCILE_SECONDS
        self._force_full = False
        back = lambda c: c - SHARED_OVERLAP_IDS if c > SHARED_OVERLAP_IDS else 0
        self._shared_est_after = 0 if full else back(self.shared_est_cursor)     # v0.3.66: estimates too
        return (0 if full else back(self.shared_cursor)), self.window_start(now), full

    def shared_est_after(self) -> int:
        """The estimates cursor for the pass shared_query() just planned."""
        return getattr(self, "_shared_est_after", 0)

    def ingest_shared_estimates(self, rows, now: float | None = None) -> int:
        """One page of mirrored estimates (id, src_gateway, src_id, ts, user, group, model,
        tokens[, request_id, quality]). Identity (writer host, "est", rowid) -- the same as
        a local estimate -- so an estimate is counted once whichever copy is read first
        (v0.3.66). A crash release's estimate is ('slot', generation), quality slot_release."""
        now = time.time() if now is None else now
        n, edge = 0, self.window_start(now)
        for row in rows:
            pid, src_gw, src_id, ts, user, group, model, tokens, ref, quality = (tuple(row) + (None, None))[:10]
            self.shared_est_cursor = max(self.shared_est_cursor, int(pid))
            self._seen_est[int(pid)] = (int(ts), src_gw or "")
            if ts < edge or not self.in_scope(group):
                continue
            ident = (src_gw, "est", src_id) if src_id is not None and src_gw else ("pg-est", pid)
            if self._count_estimate(ident, ref, group, user, model, float(tokens or 0), ts):
                n += 1
                if quality == "slot_release":
                    self.accounting["slot_release_estimates"] += 1
                    self.accounting["slot_release_tokens"] += int(tokens or 0)
        self.accounting["shared_estimate_rows"] = self.accounting.get("shared_estimate_rows", 0) + n
        return n

    def ingest_shared(self, rows, now: float | None = None) -> int:
        """One page of Postgres usage rows (id, src_gateway, src_id, ts, user, group,
        model, prompt, completion, cached). A row this host already counted locally has
        the same identity and is skipped; a row read here first is skipped later locally.
        Nothing is ever cleared, so a lagging mirror or replica only delays rows."""
        now = time.time() if now is None else now
        n = 0
        edge = self.window_start(now)
        for row in rows:
            (pid, src_gw, src_id, ts, user, group, model, prompt, completion, cached, ref,
             quality) = (tuple(row) + (None, None))[:12]
            self.shared_cursor = max(self.shared_cursor, int(pid))
            self._seen[int(pid)] = (int(ts), src_gw or "")
            if ts < edge or not self.in_scope(group):
                continue
            ident = (src_gw, src_id) if src_id is not None and src_gw else ("pg", pid)
            if self._count(ident, self._ledger, group, user, model, self.cost(prompt, completion, cached), ts):
                self._note_reported(ref, quality, ts)
                n += 1
            elif ref and ref not in self._req_actual:
                self._note_reported(ref, quality, ts)   # first read of it carried no request id
        self.accounting["shared_rows"] = self.accounting.get("shared_rows", 0) + n
        return n

    def shared_begin(self, *, full: bool, since: int) -> None:
        """Before a shared pass: a FULL pass rebuilds what was read from scratch (it reads the
        whole window of its snapshot); any pass forgets rows that left the window."""
        for seen in (self._seen, self._seen_est):
            if full:
                seen.clear()
            else:
                for pid in [p for p, (ts, _s) in seen.items() if ts < since]:
                    del seen[pid]

    def _coverage_gaps(self, coverage: dict, since: int) -> dict:
        """Per table and source: window rows the pass's snapshot holds that were never read."""
        gaps = {}
        for key, seen in (("usage", self._seen), ("estimates", self._seen_est)):
            got: dict = {}
            for ts, src in seen.values():
                if ts >= since:
                    got[src] = got.get(src, 0) + 1
            for src, n in (coverage.get(key) or {}).items():
                if got.get(src, 0) < n:
                    gaps[f"{key}:{src or '-'}"] = n - got.get(src, 0)
        return gaps

    def shared_pass_ok(self, *, full: bool, pages: int, read: int, added: int, est_added: int = 0,
                       now: float | None = None, coverage: dict | None = None, since: int | None = None,
                       seconds: float | None = None) -> None:
        """Every page was read. With `coverage` (the snapshot's window counts and source
        audits) the pass is checked: complete, or its gaps make history not ready and the next
        pass FULL, at once (a full pass reads the whole snapshot, so it is not repeated at
        once). Without it (no snapshot) the pass counts for scoring, never for readiness."""
        now = time.time() if now is None else now
        if full:
            self._shared_full_at = now
        complete = False
        if coverage is not None and since is not None:
            self._gaps = self._coverage_gaps(coverage, since)
            self._sources = dict(coverage.get("sources") or {})
            self._window_sources = {s for key in ("usage", "estimates") for s in (coverage.get(key) or {})}
            complete = not self._gaps
            if complete:
                self._shared_ok_at = now
                if full:
                    self._shared_full_ok_at = now
                    self._shared_broken = False
            else:
                self._shared_broken = True
        reason = self.shared_reason
        self.history["shared"] = {"at": int(now), "ok": True, "pass": "full" if full else "incremental",
                                  "complete": complete, "gaps": dict(self._gaps), "seconds": seconds,
                                  "pages": pages, "rows_read": read, "rows_added": added,
                                  "estimates_added": est_added,
                                  "cursor": self.shared_cursor, "reason": reason,
                                  "last_full_at": int(self._shared_full_at) or None}
        self.shared_reason = None
        if coverage is not None and not complete:
            self._force_full = True                # the next pass is full; after an incremental
            if not full:                           # one at once (a full pass is not hot-looped)
                self.request_shared("coverage")

    # -- estimate mirror reconcile (v0.3.66 review) ----------------------------
    def mirror_due(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now - self._mirror_tried >= MIRROR_RECONCILE_SECONDS

    def mirror_started(self, now: float | None = None) -> None:
        self._mirror_tried = time.time() if now is None else now

    def mirror_ok(self, res: dict, now: float | None = None) -> None:
        """Called only after EVERY page of the window was confirmed."""
        now = time.time() if now is None else now
        self.history["estimate_mirror"] = {"at": int(now), "ok": True, "local": res.get("local", 0),
                                           "present": res.get("present", 0), "pushed": res.get("pushed", 0),
                                           "pages": res.get("pages"), "pending": 0, "error": None}

    def mirror_failed(self, err: str, pending: int | None, now: float | None = None) -> None:
        now = time.time() if now is None else now
        prev = self.history.get("estimate_mirror") or {}
        self.history["estimate_mirror"] = {"at": int(now), "ok": False, "local": pending, "present": None,
                                           "pushed": 0, "pending": pending, "error": err[:300],
                                           "last_ok_at": prev.get("at") if prev.get("ok") else prev.get("last_ok_at")}

    def shared_failed(self, err: str, now: float | None = None, seconds: float | None = None) -> None:
        """Pages already read stay counted for scoring; readiness waits for a complete FULL
        pass, which the next try is."""
        now = time.time() if now is None else now
        self._shared_broken = True
        self._force_full = True
        self.history["shared"] = {"at": int(now), "ok": False, "rows_added": 0, "cursor": self.shared_cursor,
                                  "reason": self.shared_reason, "error": err[:300], "seconds": seconds,
                                  "last_full_at": int(self._shared_full_at) or None}

    # -- history readiness ---------------------------------------------------
    def local_read_ok(self, now: float | None = None) -> None:
        """A local read reached the end of this host's ledger (both tables)."""
        self._local_ok_at = time.time() if now is None else now

    def audit_due(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now - self._audit_tried >= SOURCE_AUDIT_SECONDS

    def audit_started(self, now: float | None = None) -> None:
        self._audit_tried = time.time() if now is None else now

    def audit_ok(self, res: dict, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.history["mirror_audit"] = {"at": int(now), "ok": True, **res}

    def audit_failed(self, err: str, now: float | None = None, seconds: float | None = None) -> None:
        now = time.time() if now is None else now
        prev = self.history.get("mirror_audit") or {}
        self.history["mirror_audit"] = {"at": int(now), "ok": False, "error": err[:300], "seconds": seconds,
                                        "current_through": prev.get("current_through")}

    def _sources_to_verify(self, now: float) -> list:
        """Every other gateway with rows in the window or an audit inside it: a gateway whose
        mirror never delivered still audits (and fails), so its absence of rows proves nothing."""
        edge = self.window_start(now)
        recent = {s for s, a in self._sources.items() if int(a.get("checked_at") or 0) >= edge}
        return sorted(s for s in self._window_sources | recent if s not in ("", SLOT_SOURCE, self.local_source))

    def history_reason(self, now: float | None = None) -> str | None:
        """None when the history behind enforced levels is complete and current, else why not."""
        now = time.time() if now is None else now
        if self._local_ok_at is None:
            return "local history not read to its end yet"
        if now - self._local_ok_at > READY_LOCAL_SECONDS:
            return f"local history not read for {int(now - self._local_ok_at)} s"
        if not self.shared_expected:
            return None
        if self._shared_broken:
            err = (self.history.get("shared") or {}).get("error")
            return "shared history incomplete, waiting for a complete full pass" + (f" ({err})" if err else "")
        if self._shared_ok_at is None or now - self._shared_ok_at > READY_SHARED_SECONDS:
            return "shared history not read completely for more than %d s" % READY_SHARED_SECONDS
        if self._shared_full_ok_at is None or now - self._shared_full_ok_at > READY_FULL_SECONDS:
            return "no complete full pass for more than %d s" % READY_FULL_SECONDS
        for src in self._sources_to_verify(now):
            a = self._sources.get(src)
            if a is None:
                return f"source {src}: no mirror audit"
            ct = a.get("current_through")
            if ct is None or now - ct > READY_SHARED_SECONDS:
                return f"source {src}: mirror not verified for more than {READY_SHARED_SECONDS} s"
        return None

    def history_ready(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        why = self.history_reason(now)
        r = self.readiness
        ready = why is None
        if ready != r["ready"]:
            r["transitions"] += 1
            r["since"] = int(now)
            if ready:
                log.info("priority: history READY")
            else:
                log.warning("priority: history NOT READY (%s): neutral priority, scheme refused", why)
        r["ready"], r["reason"] = ready, why
        return ready

    def readiness_status(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        self.history_ready(now)
        verify = set(self._sources_to_verify(now))
        age = lambda t: None if t is None else int(now - t)
        return {**self.readiness, "required_shared": self.shared_expected,
                "budgets": {"local_seconds": READY_LOCAL_SECONDS, "shared_seconds": READY_SHARED_SECONDS,
                            "full_seconds": READY_FULL_SECONDS},
                "local_age": age(self._local_ok_at), "shared_complete_age": age(self._shared_ok_at),
                "full_complete_age": age(self._shared_full_ok_at), "shared_broken": self._shared_broken,
                "gaps": dict(self._gaps),
                "sources": {s: {"verified_age": age(a.get("current_through")), "audit_age": age(a.get("checked_at")),
                                "local_usage": a.get("local_usage"), "pg_usage": a.get("pg_usage"),
                                "local_estimates": a.get("local_estimates"), "pg_estimates": a.get("pg_estimates")}
                            for s, a in sorted(self._sources.items()) if s in verify}}

    # -- reporting -----------------------------------------------------------
    def status(self) -> dict:
        """For /health: settings and counters, no user names."""
        s = self.settings
        out = self._opted_out()
        return {
            "mode": s.mode,
            "groups": list(s.groups),
            "scored_groups": sorted(g for g in getattr(self.cfg, "groups", {}) if self.scored(g)),
            "excluded_groups": sorted(out),
            "models": list(s.models),
            "permanent_users": len(s.permanent_users),
            "permanent_tokens": len(s.permanent_tokens),
            "settings": {
                "half_life_seconds": s.half_life_seconds, "output_token_weight": s.output_token_weight,
                "inflight_cost_tokens": s.inflight_cost_tokens, "scale_tokens": s.scale_tokens,
                "step": s.step, "user_base": s.user_base, "admin_base": s.admin_base,
                "floor": s.floor, "permanent_priority": s.permanent_priority,
                "preemption_threshold": s.preemption_threshold,
            },
            "tracked": len(set(self._ledger) | set(self._est) | set(self._req_by_key)),
            "inflight": len(self._inflight),
            "decisions": self.decisions,
            "by_level": {str(k): v for k, v in sorted(self.by_level.items(), reverse=True)},
            "injected": self.injected,
            "neutralized": self.neutralized,
            "headers_stripped": self.headers_stripped,
            "launch_flagged_submits": self.launch_flagged,
            "launch_flag_withheld": self.launch_withheld,
            "accounting": dict(self.accounting),
            "readiness": self.readiness_status(),
            "history": {**self.history, "shared_pending": self.shared_reason,
                        "shared_source_host": bool(s.history_host), "known_records": len(self._known),
                        # v0.3.66 review: durability and replication reported apart.
                        # Durable on this host (SQLite); replicated to Postgres by the mirror
                        # queue and a reconcile every MIRROR_RECONCILE_SECONDS (estimate_mirror:
                        # pending / failed / last ok). Estimates newer than the last confirmed
                        # reconcile exist only on the writing host -- the interval is a cadence,
                        # not a guaranteed loss bound (outages and replica lag extend it).
                        "estimates_durable": "this host (sqlite)",
                        "estimate_mirror": self.history.get("estimate_mirror"),
                        "estimate_reconcile_interval_seconds": MIRROR_RECONCILE_SECONDS},
        }

    def table(self, group: str | None = None, now: float | None = None) -> list[dict]:
        """Each tracked (group, user, model) with its current level, highest first.
        `group` limits it to that group (a group admin's view). The basis is the one
        its last live request had; a row known only from the ledger shows "user", or "scheme"
        in the scheme group (B4: the standby showed shared-history scheme accounts at the
        user base, although its decisions used the scheme base)."""
        now = time.time() if now is None else now
        keys = (set(self._ledger) | set(self._est) | {k for k, refs in self._req_by_key.items() if refs}
                | {k for k, _t in self._inflight.values()})
        sch = getattr(self.cfg, "scheme", None)
        scheme_group = sch.group if getattr(sch, "enabled", False) else None
        rows = []
        for key in keys:
            g, user, model = key
            if group is not None and g != group:
                continue
            b = self._basis.get(key)
            if b is None and g == scheme_group:
                b = "scheme"
            n = self.inflight(key, now)
            sc = self.score(key, now) + n * self.settings.inflight_cost_tokens
            rows.append({"user": user, "group": g, "model": model, "basis": b or "user",
                         "role_seen": key in self._basis, "score": int(round(sc)), "inflight": n,
                         "priority": self.level(b or "user", sc)})
        rows.sort(key=lambda r: (-r["priority"], r["score"], r["group"], r["user"], r["model"]))
        return rows
