"""FastAPI app — the on-demand LLM gateway.

Run with:
    LLM_GATEWAY_CONFIG=/path/to/config.toml llm-gateway
or:
    python -m llm_gateway.main --config config.toml
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import ipaddress
import hmac
import json
import logging
import os
import re
import socket
import time
from typing import Any

import uvicorn
import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from pathlib import Path

from . import __version__
from .auth import verify_request, verify_request_ctx
from .config import GatewayConfig, ModelSpec, load as load_config
from .failover import failover_loop
from .handover import InstanceStatus, JoinAborted, wait_to_join
from .job_control import ControlUnavailable
from .metrics import Metrics, MetricsMiddleware
from .db import PgWriter, migrate as pg_migrate
from .db.usage_read import (audit_source, read_coverage, read_estimates_after, read_usage_after,
                            reconcile_estimates, shared_snapshot)
from .priority import (MIRROR_PAGE_ROWS, SHARED_INTERVAL_SECONDS, SHARED_PAGE_ROWS, SHARED_TIMEOUT_SECONDS,
                       SOURCE_AUDIT_SECONDS, SOURCE_GRACE_SECONDS, UNSCORED_PATHS, PriorityTracker,
                       history_dsn)
from .proxy import proxy_passthrough, proxy_with_coldstart_sse
from . import priority_sync
from . import rejections
from . import slots as slotsmod
from . import scheme_policy
from .db import slots as slots_store
from .ssh import SSHConnectionError, SSHMaster
from .usage import UsageDB, UsageScanner
from .webadmin import register_admin_routes
from .workers import WorkerRegistry

log = logging.getLogger("llm_gateway")


def _looks_like_streaming(body: bytes, content_type: str | None) -> bool:
    if "stream" not in (content_type or "") and not body:
        return False
    try:
        d = json.loads(body or b"{}")
    except Exception:
        return False
    return bool(d.get("stream"))


def _extract_model(body: bytes) -> str | None:
    try:
        d = json.loads(body)
    except Exception:
        return None
    m = d.get("model")
    return m if isinstance(m, str) else None


# v0.5.10 (2026-10-20): /v1/messages content-block sanitizer. vLLM 0.31's
# Anthropic-compat layer maps only text/image/tool_use/tool_result for
# DeepSeek-class models; other spec-compliant blocks surface as
# 400 "DeepSeek V4.1 supports text and image content only; got 'X'"
# (first hit: tool_reference inside tool_result content, sent by
# Claude-style clients — worker 89366 log 15:00:07).
# v0.5.12 (external review): tool_reference blocks are CONVERTED to text, not
# dropped — in Claude Code's ToolSearch flow they are the signal that tells
# the model which deferred tools were found; an empty tool_result would read
# as "no tools exist". thinking/document blocks still have no DeepSeek
# mapping and are dropped. A message left with zero blocks falls back to
# content "" (never an empty list).
_ANTHROPIC_MSG_KEEP = {"text", "image", "tool_use", "tool_result"}
_ANTHROPIC_INNER_KEEP = {"text", "image"}


def _sanitize_anthropic_blocks(messages) -> tuple[int, int]:
    """Rewrite content blocks the backend cannot map.

    Returns (blocks dropped, blocks converted to text). The caller must
    re-serialize when EITHER count is nonzero — a conversion-only body
    (tool_reference without any dropped block) still changed.
    """
    dropped = converted = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if not isinstance(c, list):
            continue
        keep = []
        for b in c:
            if not isinstance(b, dict) or b.get("type") not in _ANTHROPIC_MSG_KEEP:
                if isinstance(b, dict) and b.get("type") == "tool_reference":
                    keep.append({"type": "text",
                                 "text": f"[tool_reference: {b.get('tool_name', '')}]"})
                    converted += 1
                else:
                    dropped += 1
                continue
            if b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                inner = []
                for x in b["content"]:
                    if not isinstance(x, dict):
                        dropped += 1
                    elif x.get("type") in _ANTHROPIC_INNER_KEEP:
                        inner.append(x)
                    elif x.get("type") == "tool_reference":
                        inner.append({"type": "text",
                                      "text": f"[tool_reference: {x.get('tool_name', '')}]"})
                        converted += 1
                    else:
                        dropped += 1
                if inner:
                    b = dict(b, content=inner)
                else:
                    b = dict(b, content="")  # keep the tool_use_id pairing
            keep.append(b)
        m["content"] = keep or ""  # all blocks gone -> valid empty content
    return dropped, converted


def _multipart_fields(body: bytes, content_type: str, names) -> dict[str, str]:
    """The named NON-file text fields of a multipart/form-data body, decoded.

    Standard library only: the production venv has no python-multipart, and the
    audio route must forward the body byte-for-byte anyway. File parts are never
    sliced or decoded, so a 200 MB upload costs one scan, not a copy.
    """
    m = re.search(r'boundary="?([^";,\s]+)"?', content_type or "", re.I)
    if not m:
        return {}
    delim = b"--" + m.group(1).encode("latin-1")
    out: dict[str, str] = {}
    pos = body.find(delim)
    while pos != -1:
        pos += len(delim)
        if body.startswith(b"--", pos):
            break
        hdr_end = body.find(b"\r\n\r\n", pos)
        if hdr_end == -1:
            break
        head = body[pos:hdr_end].decode("latin-1", "replace")
        nxt = body.find(delim, hdr_end)
        nm = re.search(r'name="([^"]*)"', head)
        if nm and "filename=" not in head and nm.group(1) in names:
            end = nxt if nxt != -1 else len(body)
            data = body[hdr_end + 4:end]
            if data.endswith(b"\r\n"):
                data = data[:-2]
            out[nm.group(1)] = data.decode("utf-8", "replace")
        pos = nxt
    return out


def _record_simple_usage(app, ctx, spec, requested_model, *, latency_ms: int, status: int, jobid: str = "") -> None:
    """One ledger row for a non-token route (audio; images/video may adopt it)."""
    db = getattr(app.state, "usage_db", None)
    if db is None:
        return
    try:
        db.record(user=ctx.user, group=ctx.group, token_prefix=ctx.token_prefix,
                  model=spec.served_name, prompt_tokens=0, completion_tokens=0, cached_tokens=0,
                  latency_ms=int(latency_ms), status=int(status), jobid=jobid,
                  requested_model=requested_model)
    except Exception as e:
        log.warning("usage record failed (non-fatal): %s", e)


def _resolve_model(cfg: GatewayConfig, ctx, model: str):
    """Resolve a requested model name to its ModelSpec, applying the caller's group
    alias map FIRST (one hop, never chained). Returns (spec, requested_model).

    `requested_model` is the alias the client actually sent (None when the client
    called a real served name directly) so usage accounting can record both. Raises
    404 for reserved-but-unmapped aliases and for unknown names (message names the
    group for reserved aliases).
    """
    requested_model = model
    # Per-token model allow-list (ACL). A non-empty allow-list locks this token
    # to EXACTLY those requested names (aliases and/or raw served names) and
    # blocks everything else BEFORE alias resolution — so a token restricted to
    # "lab-b-small" cannot reach deepseek-v4-pro-0813 by name, nor by another
    # alias, nor by the raw target the alias maps to. Empty = unrestricted.
    if ctx.allowed_models and model not in ctx.allowed_models:
        raise HTTPException(403, f"model {model!r} not permitted for this token")
    grp_cfg = cfg.groups.get(ctx.group)
    if grp_cfg and model in grp_cfg.aliases:
        target = grp_cfg.aliases[model]
        if target:  # "" = reserved (R8) -> fall through to 404 below
            model = target
    spec = cfg.models.get(model)
    if not spec:
        if grp_cfg and model in grp_cfg.aliases and grp_cfg.aliases[model] == "":
            raise HTTPException(404, f"alias {model!r} is reserved (not yet "
                                      f"mapped) for group {ctx.group}")
        raise HTTPException(404, f"unknown model: {model}")
    # v7.1 (v0.3.15): group-scope gate. The group TOML is the group's model
    # ACL: a resolved model must be in the caller group's `models` (bootable)
    # or `routed_models` (route-only). Sharing links are GROUP-level consent,
    # so without this gate a consumer could reach ANY of the provider's
    # workers by raw served name — e.g. a group shared onto default-group-medium/
    # default-group-small only calling glm-5.3 directly (verified live 2026-09-07:
    # lab-a + glm-5.3 routed 200). Superadmins and tokens whose group has
    # no spec are ungated (v1 behavior). 404, not 403: indistinguishable
    # from an unknown model, no existence disclosure.
    if (grp_cfg is not None and not getattr(ctx, "is_superadmin", False)
            and spec.served_name not in grp_cfg.models
            and spec.served_name not in grp_cfg.routed_models):
        raise HTTPException(404, f"unknown model: {model}")
    if requested_model == spec.served_name:
        requested_model = None
    return spec, requested_model


# v7 (v0.3.15) sentinel: `_boot_group_for` returns this when the model is in
# the caller group's `routed_models` (route-only). Callers must NOT boot; on
# the cold path they raise 503. A plain None would silently fall back to the
# default group's project, so the sentinel is distinct from "no boot group".
_ROUTE_ONLY = object()


def _boot_group_for(cfg: GatewayConfig, ctx, spec):
    """The group that pays for (and shapes) a cold boot of `spec`: the caller's
    group if it actually serves this model; None = default-group fallback (v1
    behavior); _ROUTE_ONLY = the model is route-only for the caller's group
    (v7) — the caller may ride a consented provider's live workers but must
    NEVER boot it. The cold path turns _ROUTE_ONLY into a 503 naming the
    policy: the provider's replacement gap is the consumer's retryable
    failure, not the consumer's GPU hours."""
    boot_group = cfg.groups.get(ctx.group)
    if boot_group is None:
        return None
    if spec.served_name in boot_group.routed_models:
        return _ROUTE_ONLY
    if spec.served_name not in boot_group.models:
        return None
    return boot_group


def _route_only_refusal(app, group: str | None, served: str) -> HTTPException:
    # v0.3.17: every refusal is counted (llm_gateway_route_only_refusals_total)
    # and logged — a run of these on one alias means the provider's worker is
    # down and nobody is allowed to boot it here: page the admin, not the user.
    try:
        app.state.metrics.route_only_refusals[(group or "-", served)] += 1
    except Exception:
        pass
    log.warning("route-only refusal: group=%s model=%s (no ready provider worker; this group may not boot it)",
                group, served)
    return HTTPException(
        503,
        f"model {served!r} is route-only for group {group!r}: it is served "
        f"by a shared provider and cannot be cold-booted here (no boot on "
        f"group {group!r}'s project). Retry when the provider's worker is "
        f"back.")


def _fd_census() -> dict:
    """Open file descriptors of THIS process by target class (v0.3.19). On
    2026-09-08 00:19 and 03:35 the gateway hit EMFILE (1024) with 641 fds open
    on /dev/null and lost ~490 usage rows + the Postgres connection; nothing
    had been watching the count. Cheap (one listdir) — on /health and /metrics."""
    import os
    out: dict = {"total": 0}
    try:
        fds = os.listdir("/proc/self/fd")
    except Exception:
        return out
    out["total"] = len(fds)
    for fd in fds:
        try:
            t = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        k = ("devnull" if t == "/dev/null" else "socket" if t.startswith("socket:") else
             "pipe" if t.startswith("pipe:") else "anon" if t.startswith("anon_inode") else "file")
        out[k] = out.get(k, 0) + 1
    try:
        import resource
        out["limit_soft"] = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except Exception:
        pass
    return out


def _git_sha() -> str:
    """Short git sha of the checkout this process runs from, or 'unknown'.
    Read once at build time; answers "what is actually running" on /health."""
    try:
        import subprocess
        repo = Path(__file__).resolve().parent.parent.parent
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=2)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


async def config_reload_loop(cfg: GatewayConfig, stop_event: asyncio.Event) -> None:
    """Phase 0 hot reload: poll models/ + groups/ fingerprints and reload on
    change, so a model TOML or group edit takes effect WITHOUT a restart.
    Cheap: a stat() per TOML per tick; parsing only when something moved.
    Disabled when config_reload_seconds <= 0."""
    interval = int(cfg.config_reload_seconds)
    if interval <= 0:
        log.info("config reload loop not armed (config_reload_seconds=%d)", interval)
        return
    log.info("config reload loop starting (interval=%ds, models=%s, groups=%s)",
             interval, cfg.models_dir, cfg.groups_dir)
    while not stop_event.is_set():
        try:
            summary = cfg.reload_if_changed()
            if summary:
                log.warning("config reloaded without restart: %s", summary)
        except asyncio.CancelledError:
            break
        except Exception as e:
            log.exception("config reload tick error: %s", e)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass
    log.info("config reload loop stopped")


def _on_loop_done(task: "asyncio.Task") -> None:
    """Done-callback for the background loops: log loudly if a loop ended for
    any reason other than orderly shutdown (R8)."""
    name = task.get_name()
    if task.cancelled():
        log.warning("background loop %s was cancelled", name)
        return
    exc = task.exception()
    if exc is not None:
        log.error("background loop %s DIED: %r — worker replacement/failover "
                  "is no longer running; /health now reports degraded", name, exc)
    else:
        log.info("background loop %s exited", name)


# v0.3.58: how often the SSH master is probed for /health (each probe is bounded
# at 10 s by SSHMaster.check). /health reports the last result and its age.
SSH_PROBE_SECONDS = 15


def _loop_status(task: "asyncio.Task | None", stop_event: "asyncio.Event") -> str:
    """'running' | 'dead' | 'exited' | 'not-started' for /health.

    A loop that returned on its own before shutdown is 'exited' (e.g. the
    failover loop when not armed — that is normal, not degraded). One that
    finished with an exception is 'dead' and degrades /health."""
    if task is None:
        return "not-started"
    if not task.done():
        return "running"
    if task.cancelled():
        return "cancelled"
    if task.exception() is not None:
        return "dead"
    return "exited"


def build_app(cfg: GatewayConfig) -> FastAPI:
    app = FastAPI(title="llm-gateway", version=__version__)
    app.state.cfg = cfg

    # Parse allowlist CIDRs once at boot; reject malformed entries loudly.
    allowlist: list[ipaddress._BaseNetwork] = []
    for entry in cfg.allowlist_cidrs:
        try:
            allowlist.append(ipaddress.ip_network(entry, strict=False))
        except ValueError as e:
            log.error("invalid CIDR in [security].allowlist_cidrs: %r — %s; skipping", entry, e)
    if allowlist:
        log.info("ip allowlist: %s", [str(n) for n in allowlist])

    @app.middleware("http")
    async def _ip_allowlist(request: Request, call_next):
        if not allowlist:
            return await call_next(request)
        client_host = request.client.host if request.client else None
        if not client_host:
            return JSONResponse({"error": "no client IP"}, status_code=403)
        try:
            ip = ipaddress.ip_address(client_host)
        except ValueError:
            return JSONResponse({"error": "malformed client IP"}, status_code=403)
        if not any(ip in net for net in allowlist):
            log.warning("denied %s — not in allowlist", client_host)
            return JSONResponse(
                {"error": "client IP not in allowlist"}, status_code=403
            )
        return await call_next(request)
    app.state.ssh = SSHMaster(
        user=cfg.cluster_user,
        host=cfg.cluster_host,
        port=cfg.cluster_ssh_port,
        control_path=cfg.ssh_master_path,
        persist=cfg.ssh_persist,
        config_file=cfg.ssh_config_file,
    )
    app.state.registry = WorkerRegistry(cfg=cfg, ssh=app.state.ssh)
    # Usage accounting DB (v2). Lives beside the gateway config; each
    # gateway records what IT proxied. Merge at reporting time.
    # Usage DB — create directory if it doesn't exist; fall back to /tmp on read-only FS
    _configured_usage = getattr(cfg, "usage_db_path", "")
    _usage_dir = (
        Path(_configured_usage).expanduser().parent
        if _configured_usage
        else (Path.home() / ".config" / "llm-gateway")
    )
    try:
        _usage_dir.mkdir(parents=True, exist_ok=True)
        _usage_path = (
            Path(_configured_usage).expanduser()
            if _configured_usage
            else (_usage_dir / "usage.db")
        )
        # Test writability
        _test = _usage_dir / ".write_test"
        _test.touch()
        _test.unlink()
    except (OSError, PermissionError):
        _usage_path = Path("/tmp/llm-gateway-usage.db")
        log.warning("usage DB dir %s is not writable, falling back to %s",
                    _usage_dir, _usage_path)
    app.state.usage_db = UsageDB(_usage_path)
    # Wire usage_db onto registry so _finalize_worker_exit can record job history
    app.state.registry.usage_db = app.state.usage_db
    # Phase 1 dual-write: Postgres MIRROR behind a non-blocking queue. Files and
    # SQLite stay authoritative (plan §12a invariant 2); this only adds a copy.
    app.state.pg = PgWriter(dsn=cfg.postgres_dsn, queue_max=cfg.postgres_queue_max,
                            gateway_id=cfg.gateway_id)
    app.state.usage_db.pg = app.state.pg
    # v0.3.64 request priority (priority.py): scores in memory, rebuilt at start from
    # this host's ledger; the registry asks it whether a submit launches with the flag.
    app.state.priority = PriorityTracker(cfg)
    app.state.priority.local_source = app.state.pg.src_gateway     # = Postgres src_gateway of this host's rows
    app.state.registry.priority = app.state.priority
    app.state.registry.pg = app.state.pg
    # Whether THIS gateway was configured passive (vs runtime-promoted). Set here, before the
    # token store is wired (token-sync repair B1).
    app.state.configured_passive = cfg.passive
    if cfg.token_store is not None:
        # B1: only the configured primary mirrors token state and audit lines into Postgres. A
        # standby (even when promoted) keeps its token changes in its own file: Postgres lives on
        # the primary's host, and two file stores pushing into it would flap.
        cfg.token_store.pg = app.state.pg if not app.state.configured_passive else None
    # Token-sync repair: the token reconciler (configured primary only; started in startup).
    app.state.token_reconcile = None
    app.state.token_reconcile_task = None
    if (cfg.token_store is not None and cfg.postgres_dsn and not app.state.configured_passive
            and cfg.postgres_token_reconcile != "off"):
        from .token_reconcile import TokenReconciler
        app.state.token_reconcile = TokenReconciler(cfg.token_store, cfg.postgres_dsn,
                                                    cfg.postgres_token_reconcile,
                                                    cfg.postgres_token_audit_since or None)
    # Replacement-loop coordination (started in startup, signaled in shutdown).
    app.state.replacement_stop = asyncio.Event()
    app.state.replacement_task = None
    app.state.job_control = app.state.registry.job_control
    app.state.job_control_task = None
    app.state.failover_task = None
    app.state.failover_status = {"armed": False, "promoted": False, "held": None, "remote": None}
    app.state.ssh_probe_seconds = SSH_PROBE_SECONDS
    app.state.config_reload_task = None
    app.state.ssh_probe_task = None
    # v0.3.58: the SSH master's state as last PROBED, for /health. /health never
    # waits on the cluster (2026-09-26 incident): see _probe_ssh / ssh_probe_loop.
    app.state.ssh_status = {"ok": None, "at": 0.0, "error": None}
    app.state.git_sha = _git_sha()
    # Phase B (B1) free scheme: the lgu_ verification cache and the enrolment service.
    # Both stay None unless [scheme] enabled = true AND [postgres] dsn is set.
    app.state.scheme_cache = None
    app.state.scheme_enrolment = None
    app.state.scheme_guard_error = None
    app.state.scheme_tasks = []
    # Phase B (B2.1): account-wide concurrency slots; None unless [scheme] concurrency = "enforce"
    # with the scheme enabled and a [postgres] dsn (docs/B2_SLOTS.md).
    app.state.slots = None
    # v0.3.56: runtime fingerprint (gateway/runtime-fingerprint.paths). The code
    # subset is captured NOW (what this process loaded); the full runtime set is
    # re-hashed from disk on /health, so model-only deploys that hot-reload are
    # reflected and a code change on disk without a restart shows restart_pending.
    from .fingerprint import Fingerprinter
    app.state.fingerprint = Fingerprinter()
    # Phase 0 RED/USE: request counters/histograms via pure-ASGI middleware,
    # exposed at GET /metrics (bearer-authenticated). No new dependency.
    app.state.metrics = Metrics()
    app.add_middleware(MetricsMiddleware, metrics=app.state.metrics)
    from .reqid import RequestIdMiddleware        # v0.4.2: x-request-id on every response
    app.add_middleware(RequestIdMiddleware)

    async def _probe_ssh() -> bool:
        """Check the SSH master (bounded by SSHMaster.check's own 10 s) and record
        the result for /health."""
        try:
            ok, err = bool(await app.state.ssh.check()), None
        except Exception as e:                       # never let the probe raise
            ok, err = False, repr(e)[:200]
        if not ok and not err:
            # v0.3.65: say WHY the master is down when its last start failed
            last = getattr(app.state.ssh, "last_start_error", None)
            err = "control master check failed" + (f"; last start: {last}" if last else "")
        app.state.ssh_status = {"ok": ok, "at": time.monotonic(), "error": err}
        return ok

    async def ssh_probe_loop(stop_event: asyncio.Event) -> None:
        interval = SSH_PROBE_SECONDS
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
                break
            except asyncio.TimeoutError:
                pass
            await _probe_ssh()

    app.state.probe_ssh = _probe_ssh                 # tests drive it directly

    @app.on_event("startup")
    async def _startup():
        log.info("llm-gateway %s starting", __version__)
        # Phase 1/2: apply the schema and start the Postgres mirror FIRST — before
        # the SSH master, sweeps or any request can trigger a registry refresh
        # that reads the DB (v0.3.10 startup: refresh ran a second before the v4
        # migration and logged a false db_error). Non-fatal: files/SQLite still
        # serve; /health shows the state.
        if app.state.pg.enabled:
            try:
                ver = await asyncio.to_thread(pg_migrate, cfg.postgres_dsn)
                log.info("postgres schema version %s", ver)
            except Exception as e:
                log.warning("postgres migrate failed (mirror will retry on connect): %s", e)
            await app.state.pg.start()
        app.state.job_control_task = asyncio.create_task(
            app.state.job_control.run(app.state.replacement_stop), name="job_control")
        log.info("models loaded: %s", sorted(cfg.models.keys()))
        # v0.3.45: auth fails closed; these lines say which way a misconfiguration fails.
        if cfg.token_store is None and not cfg.bearer_tokens:
            if cfg.allow_anonymous:
                log.warning("AUTH OPEN — [auth] allow_anonymous = true and no credentials configured")
            else:
                log.error("AUTH: no tokens_file and no dev tokens configured — every request gets 401")
        elif cfg.token_store is not None and not cfg.token_store.available():
            log.error("AUTH: token store %s is unreadable — token-authenticated requests get 503 until it is fixed",
                      cfg.token_store.path)
        elif cfg.token_store is not None and cfg.token_store.empty() and not cfg.bearer_tokens:
            log.warning("AUTH: token store has no active tokens — every request gets 401")
        # SSH master — non-fatal on startup. The gateway can still serve
        # API endpoints (health, admin, models, usage) without a cluster
        # connection. ensure_alive() will retry on the next inference request.
        try:
            await app.state.ssh.start()
        except Exception as e:
            log.warning("SSH master failed on startup (non-fatal, will retry on demand): %s", e)
        # Reap orphaned submit markers owned by a dead prior gateway PID. A
        # restart racing an in-flight cold-boot submit leaves a marker with a live
        # TTL whose owner no longer exists; without this, the new process polls
        # forever and never submits (2026-08-13 Qwen3.8 ~61min outage).
        if await _probe_ssh():
            try:
                removed = await app.state.registry.reap_orphaned_submit_markers()
                if removed:
                    log.warning("startup: reaped %d orphaned submit marker(s)", removed)
            except Exception as e:
                log.warning("startup: orphan-marker sweep skipped (%r)", e)
        # Phase 2: same sweep for submit leases owned by dead PIDs on this host.
        try:
            removed = await app.state.registry.reap_orphaned_leases()
            if removed:
                log.warning("startup: reaped %d orphaned submit lease(s)", removed)
        except Exception as e:
            log.warning("startup: orphan-lease sweep skipped (%s)", e)
        # Pre-walltime replacement loop. Disabled implicitly on passive
        # secondaries (the function early-returns) and when lead<=0.
        app.state.replacement_task = asyncio.create_task(
            app.state.registry.replacement_loop(app.state.replacement_stop),
            name="replacement_loop",
        )
        # HA standby monitor — self-promotes if the peer stays down, demotes
        # when it returns. No-op unless passive + peer_health_url configured.
        app.state.failover_task = asyncio.create_task(
            failover_loop(app, cfg, app.state.replacement_stop),
            name="failover_loop",
        )
        # Phase 0 / R8 (2026-09-06): a create_task with no done-callback dies
        # SILENTLY — the exception is swallowed, the gateway keeps serving and
        # keeps answering /health 200 while worker resubmission has stopped.
        # Make loop death loud, and expose it on /health (see _loop_status).
        # Phase 0 hot reload of models/ + groups/ (no restart for config edits).
        app.state.config_reload_task = asyncio.create_task(
            config_reload_loop(cfg, app.state.replacement_stop),
            name="config_reload_loop",
        )
        # v0.3.58: keeps /health's view of the SSH master current without /health
        # ever touching it.
        app.state.ssh_probe_task = asyncio.create_task(
            ssh_probe_loop(app.state.replacement_stop), name="ssh_probe_loop")
        for _t in (app.state.replacement_task, app.state.failover_task,
                   app.state.config_reload_task, app.state.ssh_probe_task, app.state.job_control_task):
            _t.add_done_callback(_on_loop_done)
        # v0.3.64: the priority tracker reads the usage ledger record by record (the first
        # read replays the window), off the start-up path; on promotion it first replays
        # shared history (the standby's own ledger lacks the primary's requests).
        app.state.priority_task = asyncio.create_task(
            app.state.priority_ledger_loop(app.state.replacement_stop), name="priority_ledger")
        app.state.priority_task.add_done_callback(_on_loop_done)
        # Token-sync repair: own loop, independent of priority mode (B6).
        if app.state.token_reconcile is not None:
            app.state.token_reconcile_task = asyncio.create_task(
                app.state.token_reconcile.loop(app.state.replacement_stop), name="token_reconcile")
            app.state.token_reconcile_task.add_done_callback(_on_loop_done)
            log.info("token reconciler: %s (audit since %s)", cfg.postgres_token_reconcile,
                     cfg.postgres_token_audit_since or "unset")
        if cfg.scheme.enabled and cfg.postgres_dsn:
            _t = asyncio.create_task(_scheme_guarded_start(app.state.replacement_stop), name="scheme_guard")
            _t.add_done_callback(_on_loop_done)
            app.state.scheme_tasks.append(_t)
        else:
            _start_scheme()
        # Handover readiness: the LAST startup step, because uvicorn listens on the shared
        # port only once startup returns. serve() hands the gate in; a dev or test run has
        # no shared port to join (docs/HANDOVER_READINESS.md).
        gate = getattr(app.state, "join_gate", None)
        if gate is not None:
            try:
                app.state.join = await gate()
            except JoinAborted as e:
                log.warning("handover: %s; exiting without listening", e)
                raise
            j = app.state.join
            log.info("handover: joining the port (%s after %.1f s%s)", j["result"], j["waited_s"],
                     f"; history not ready: {j['reason']}" if j.get("reason") else "")

    async def _scheme_guarded_start(stop: asyncio.Event, retry_seconds: float = 30.0):
        """C3 (AD plan rev 3.4): the scheme starts only once the store keeps token-change
        revisions truthful for every writer (schema v15 as released, all three scheme_tokens
        triggers enabled; scheme_store.scheme_guard).
        Until then scheme tokens get 503 and registration 503 (fail closed); /health says why.
        Retried, so a store that is down at start-up does not need a restart."""
        from .db import scheme as scheme_store
        last = None
        while not stop.is_set():
            try:
                reason = await asyncio.wait_for(scheme_store.scheme_guard(cfg.postgres_dsn), 15.0)
            except asyncio.TimeoutError:
                reason = "scheme guard: the store did not answer within 15 s"
            app.state.scheme_guard_error = reason
            if reason is None:
                _start_scheme()
                return
            if reason != last:
                log.error("SCHEME: not enabled: %s -- scheme tokens and registration get 503", reason)
                last = reason
            try:
                await asyncio.wait_for(stop.wait(), timeout=retry_seconds)
            except asyncio.TimeoutError:
                pass

    def _start_scheme():
        """Phase B (B1): shipped dark. Enabled only with [scheme] enabled = true and a
        Postgres DSN; otherwise every lgu_ token is refused (auth.verify_request_ctx)."""
        if not cfg.scheme.enabled:
            return
        if not cfg.postgres_dsn:
            log.error("SCHEME: [scheme] enabled without [postgres] dsn -- scheme tokens get 503")
            return
        from . import enrolment
        from .scheme import SchemeCache
        cache = SchemeCache(cfg.scheme, cfg.postgres_dsn)
        probes = enrolment.make_probes(cfg, app.state.ssh)
        app.state.scheme_cache = cache
        app.state.scheme_enrolment = enrolment.Enrolment(cfg, cfg.postgres_dsn, probes, cache)
        stop = app.state.replacement_stop
        tasks = [
            asyncio.create_task(enrolment.refresh_loop(cache, stop), name="scheme_refresh"),
            asyncio.create_task(enrolment.eligibility_loop(cfg, cfg.postgres_dsn, probes, stop,
                                                           is_active=lambda: not cfg.passive),
                                name="scheme_eligibility"),
        ]
        for _t in tasks:
            _t.add_done_callback(_on_loop_done)
        app.state.scheme_tasks.extend(tasks)
        log.info("scheme enabled: group %s, clusters %s, token_days %d, invitations_required %s",
                 cfg.scheme.group, [c.name for c in cfg.scheme.clusters], cfg.scheme.token_days,
                 cfg.scheme.invitations_required)
        if cfg.slots.mode == "invalid":
            log.error("SCHEME: [scheme] concurrency is set but INVALID -- every scheme generation request "
                      "is refused (503) until it is fixed")
            return
        if not cfg.slots.enforced:
            log.warning("SCHEME: [scheme] concurrency is off -- scheme accounts are NOT limited to one "
                        "request per model (B2.1); enable it before opening the scheme")
            return
        from .slots import SlotService
        svc = SlotService(cfg.slots, cfg.postgres_dsn, job_gone=app.state.registry._pbs_job_gone)
        app.state.slots = svc
        _t = asyncio.create_task(svc.run(stop), name="scheme_slots")
        _t.add_done_callback(_on_loop_done)
        app.state.scheme_tasks.append(_t)
        log.info("scheme concurrency slots: enforce (holder %s, renew %.0fs, holder dead after %.0fs)",
                 svc.holder, cfg.slots.renew_seconds, cfg.slots.holder_dead_seconds)

    async def priority_ledger_loop(stop: asyncio.Event, interval: float = 2.0):
        was_passive = cfg.passive
        while not stop.is_set():
            if app.state.priority.mode != "off":
                await app.state.priority_sync_once(promoted=was_passive and not cfg.passive)
            was_passive = cfg.passive
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    async def priority_sync_once(promoted: bool = False, wait_shared: bool = False):
        """Local ledger + estimates now; shared history in its OWN task (bounded, never
        awaited here unless asked), so a stalled Postgres never stops local accounting."""
        tr = app.state.priority
        if promoted:
            tr.request_shared("promotion")
        dsn = history_dsn(cfg.postgres_dsn, tr.settings.history_host)
        tr.shared_expected = bool(dsn)
        task = getattr(app.state, "priority_shared_task", None)
        if dsn and tr.shared_due() and (task is None or task.done()):
            task = app.state.priority_shared_task = asyncio.create_task(
                _priority_shared_read(dsn), name="priority_shared")
        try:
            await priority_sync.local_read(tr, app.state.usage_db, SHARED_PAGE_ROWS)
        except Exception as e:
            if tr.history["errors"] % 100 == 0:
                log.warning("priority: ledger read failed (scores keep the last read): %r", e)
            tr.ingest_failed(repr(e))
        # v0.3.66 review: anti-entropy for the estimate mirror (queue drops, Postgres
        # outages, pre-upgrade estimates): every 60 s, to the WRITER dsn, bounded.
        mtask = getattr(app.state, "priority_mirror_task", None)
        if cfg.postgres_dsn and tr.mirror_due() and (mtask is None or mtask.done()):
            mtask = app.state.priority_mirror_task = asyncio.create_task(
                _priority_reconcile_mirror(), name="priority_mirror")
        # History readiness: this host's audit of its own mirror, which the other gateway
        # trusts its rows by (writer dsn, bounded, its own task).
        atask = getattr(app.state, "priority_audit_task", None)
        if cfg.postgres_dsn and tr.audit_due() and (atask is None or atask.done()):
            atask = app.state.priority_audit_task = asyncio.create_task(
                _priority_source_audit(), name="priority_audit")
        tr.housekeeping()                      # prunes once a minute, traffic or not
        tr.history_ready()                     # transitions are logged with or without traffic
        if wait_shared:
            await asyncio.gather(*(t for t in (task, mtask, atask) if t is not None), return_exceptions=True)

    async def _priority_shared_read(dsn: str):
        """One shared pass (priority_sync.shared_pass), with this module's readers -- looked
        up at call time, so tests patch them here."""
        await priority_sync.shared_pass(
            app.state.priority, dsn, page_rows=SHARED_PAGE_ROWS, timeout=SHARED_TIMEOUT_SECONDS,
            retry_seconds=SHARED_INTERVAL_SECONDS, snapshot=shared_snapshot, read_usage=read_usage_after,
            read_estimates=read_estimates_after, read_cover=read_coverage)

    async def _priority_reconcile_mirror():
        """Page through this host's whole estimate window (MIRROR_PAGE_ROWS a page), each
        page confirmed by its own commit, all pages under one SHARED_TIMEOUT_SECONDS
        deadline. Success is reported only when EVERY page was confirmed; a failure
        reports how many local estimates were left unconfirmed (v0.3.66 review: one
        20,000-row read silently skipped the rest and still said pending 0)."""
        tr = app.state.priority
        tr.mirror_started()
        db, since = app.state.usage_db, tr.window_start()
        acc = {"local": 0, "present": 0, "pushed": 0, "pages": 0}
        total = None

        async def _all_pages():
            nonlocal total
            total = await asyncio.to_thread(db.estimates_count, since)
            after = 0
            while True:
                rows = await asyncio.to_thread(db.estimates_after, after, since, MIRROR_PAGE_ROWS)
                if not rows:
                    return
                res = await reconcile_estimates(cfg.postgres_dsn, tr.local_source, rows)
                acc["pages"] += 1
                for k in ("local", "present", "pushed"):
                    acc[k] += res.get(k, 0)
                if len(rows) < MIRROR_PAGE_ROWS:
                    return
                after = rows[-1][0]

        try:
            await asyncio.wait_for(_all_pages(), timeout=SHARED_TIMEOUT_SECONDS)
        except Exception as e:                 # incl. the overall deadline
            dsn = cfg.postgres_dsn
            msg = str(e).replace(dsn, "<dsn>") if dsn else str(e)
            msg = re.sub(r"://[^@/\s]+@", "://***@", re.sub(r"password=\S+", "password=***", msg))
            tr.mirror_failed(f"{type(e).__name__}: {msg}" if msg else type(e).__name__,
                             pending=(total - acc["local"]) if total is not None else None)
            log.warning("priority: estimate mirror reconcile failed after %d page(s) (%s); next try in 60 s",
                        acc["pages"], type(e).__name__)
            return
        tr.mirror_ok(acc)
        if acc["pushed"]:
            log.info("priority: estimate mirror reconcile pushed %d of %d local estimates (%d page(s))",
                     acc["pushed"], acc["local"], acc["pages"])

    async def _priority_source_audit():
        """History readiness: this host's audit of its own Postgres mirror (writer dsn)."""
        await priority_sync.source_audit(
            app.state.priority, app.state.usage_db, cfg.postgres_dsn, cfg.gateway_id or "",
            timeout=SHARED_TIMEOUT_SECONDS, grace=SOURCE_GRACE_SECONDS, retry_seconds=SOURCE_AUDIT_SECONDS,
            audit=audit_source)

    def _persist_estimate(group, user, model, tokens, request_id=None):
        # v0.8.1: counted in the usage drain like a usage record, so shutdown stops the mirror
        # only after the estimate's mirror put (queued or running at the time).
        db = app.state.usage_db
        inc = getattr(db, "_pending_inc", None)
        dec = getattr(db, "_pending_dec", None)
        if inc:
            inc()
        try:
            fut = asyncio.get_running_loop().run_in_executor(
                None, lambda: db.record_estimate(group=group, user=user, model=model, tokens=tokens,
                                                 request_id=request_id))
        except BaseException:
            if dec:
                dec()          # never submitted: no done callback will run
            raise

        def _done(f):
            if dec:
                dec()
            exc = None if f.cancelled() else f.exception()
            if exc is not None:
                log.warning("priority estimate not persisted (non-fatal): %r", exc)
        fut.add_done_callback(_done)

    app.state.persist_estimate = _persist_estimate
    app.state.priority_sync_once = priority_sync_once
    app.state.priority_ledger_loop = priority_ledger_loop

    @app.on_event("shutdown")
    async def _shutdown():
        # B2.1: uvicorn's graceful wait is over; scheme requests still running lose their
        # upstream now, so their slots become uncertain (reserved ones are released).
        if app.state.slots is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(app.state.slots.shutdown(wait_seconds=30.0), timeout=45.0)
        # Tell the replacement + failover loops to stop, then wait briefly.
        if getattr(app.state, "token_reconcile", None) is not None:
            app.state.token_reconcile.stop.set()   # worker threads check it before any file write (N1)
        app.state.replacement_stop.set()
        for task in (app.state.replacement_task, app.state.failover_task,
                     app.state.config_reload_task, app.state.ssh_probe_task, app.state.job_control_task):
            if task is None or task.done():
                # Already finished (normal exit, or DIED — the done-callback has
                # logged that). Awaiting a task that ended with an exception
                # re-raises it and would turn a dead loop into a failed shutdown.
                continue
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                await asyncio.wait_for(task, timeout=5.0)
        for _st in getattr(app.state, "scheme_tasks", []):
            if not _st.done():
                with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(_st, timeout=5.0)
        if getattr(app.state, "token_reconcile", None) is not None:
            # Owns the loop until it and its file worker are done: no write after the stop flag,
            # an in-flight pass rolls back, a pass past the wait is cancelled (review r1 #1).
            with contextlib.suppress(Exception):
                await app.state.token_reconcile.shutdown(getattr(app.state, "token_reconcile_task", None))
        _pt = getattr(app.state, "priority_task", None)
        if _pt is not None and not _pt.done():
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                await asyncio.wait_for(_pt, timeout=5.0)
        for _ps in (getattr(app.state, "priority_shared_task", None), getattr(app.state, "priority_mirror_task", None)):
            if _ps is not None and not _ps.done():
                _ps.cancel()
        # Cancel any open forwards (best-effort)
        for key, fwd in list(app.state.registry._forwards.items()):
            with contextlib.suppress(Exception):
                await app.state.ssh.cancel_forward(
                    fwd.local_port, fwd.worker.host, fwd.worker.port
                )
        for fwd in list(app.state.registry._draining_forwards) + list(app.state.registry._replica_forwards.values()):
            with contextlib.suppress(Exception):
                await app.state.ssh.cancel_forward(
                    fwd.local_port, fwd.worker.host, fwd.worker.port
                )
        # Drain any in-flight worker submission before closing SSH (2026-07-31).
        # A `_submit()` call that's mid-`qsub` when we hard-exit can leave the
        # remote job created but never logged/marker-written, orphaning it and
        # letting the next request submit a duplicate for the same served name
        # (observed: PBS jobs 39658 + 39659, same model, same second, caused by
        # a `systemctl restart` racing an in-flight GLM cold-start submit).
        # Bounded wait — the systemd unit's TimeoutStopSec=20 SIGKILLs the whole
        # process if shutdown takes too long, so this MUST stay well under 20s
        # (a KILL here would defeat the drain and re-orphan the job anyway).
        # The qsub round-trip itself times out at 60s (see _submit_inner), so
        # 12s only covers "almost done", not a fully hung submit.
        if app.state.registry._submits_in_flight > 0:
            log.warning("shutdown: waiting for %d in-flight worker submission(s) to finish",
                        app.state.registry._submits_in_flight)
            deadline = asyncio.get_event_loop().time() + 12.0
            while (app.state.registry._submits_in_flight > 0
                   and asyncio.get_event_loop().time() < deadline):
                await asyncio.sleep(0.2)
            if app.state.registry._submits_in_flight > 0:
                log.warning("shutdown: %d submission(s) still in flight after 12s — "
                            "proceeding anyway (may orphan a job)",
                            app.state.registry._submits_in_flight)
        # v0.3.28: let usage records still running on the executor reach the
        # writer queue before the writer is stopped (drain-end row loss).
        # v0.8.1: estimates are counted too (_persist_estimate).
        wait_idle = getattr(app.state.usage_db, "wait_idle", None)
        if wait_idle is not None:
            left = await wait_idle(10.0)
            if left:
                log.warning("shutdown: %d usage record(s) still pending after 10s — mirror may miss them", left)
        with contextlib.suppress(Exception):
            await app.state.pg.stop()
        # v0.8.1: no explicit close of the usage write connection (v0.8.0 closed it here). Every
        # commit is already on disk (synchronous=FULL), and a close could wait on the lock or a
        # checkpoint with no way to bound the thread, so process exit releases it.
        # v0.3.23: the SSH ControlMaster is SHARED with the successor instance
        # during a blue-green hand-over (same ControlPath; the unit's
        # KillMode=process keeps it alive on purpose). `-O exit` here would cut
        # every worker tunnel the successor had just opened (seen on the
        # standby's first a->b hand-over, 2026-09-11). A draining instance
        # therefore leaves the master running; ControlPersist keeps it, and the
        # next instance's start() finds it "already alive". Only a non-signal
        # shutdown (dev run, lifespan test) still stops it.
        if getattr(app.state.registry, "draining", False):
            log.info("shutdown: draining — leaving the shared SSH master running for the successor")
        else:
            with contextlib.suppress(Exception):
                await app.state.ssh.stop()
            for m in list(getattr(app.state.registry, "_identity_masters", {}).values()):   # v0.4.0
                with contextlib.suppress(Exception):
                    await m.stop()

    @app.exception_handler(ControlUnavailable)
    async def _control_unavailable(request, exc):
        return JSONResponse(status_code=503, content={"detail": str(exc)},
                            headers={"Retry-After": "5"})

    # -------- health / discovery -----------------------------------------

    def _scheme_health() -> dict:
        from .db import scheme as scheme_store
        c = app.state.scheme_cache
        if not cfg.scheme.enabled:
            return {"enabled": False, "fresh": None}
        guard = {"guard_error": app.state.scheme_guard_error,
                 "refusal_audit_failures": scheme_store.REFUSAL_AUDIT_FAILURES}
        if c is None:
            return {"enabled": True, "fresh": None, **guard}
        age = c.age()
        return {"enabled": True, "fresh": age is not None and age <= cfg.scheme.max_disconnected_seconds,
                "cache_age_s": age, "revision": c.revision, "refresh_error": c.last_error is not None, **guard}

    @app.get("/health")
    async def health():
        # v0.3.58: nothing here waits on the cluster. /health is the watchdog's
        # liveness probe (15 s) and the standby's failover probe (5 s); on
        # 2026-09-26 an unresponsive head made it wait on the SSH master check and
        # a registry refresh, so the watchdog restarted a healthy process 5 times
        # and the standby promoted itself. Cluster state is reported from the last
        # probe/snapshot, with its age, instead.
        ssh = app.state.ssh_status
        master = bool(ssh["ok"])
        promoted = app.state.configured_passive and not cfg.passive
        loops = {
            "job_control": _loop_status(app.state.job_control_task, app.state.replacement_stop),
            "replacement": _loop_status(app.state.replacement_task, app.state.replacement_stop),
            "failover": _loop_status(app.state.failover_task, app.state.replacement_stop),
            "config_reload": _loop_status(app.state.config_reload_task, app.state.replacement_stop),
            "ssh_probe": _loop_status(app.state.ssh_probe_task, app.state.replacement_stop),
        }
        # A DEAD loop (ended by exception) is degraded. 'exited' is not: the
        # failover loop returns immediately when not armed (active gateways).
        loop_dead = any(v == "dead" for v in loops.values())
        return {
            "status": "ok" if (master and not loop_dead) else "degraded",
            "ssh_master": master,
            "cluster": {
                "ssh_master": ssh["ok"],
                "ssh_checked_age_s": round(time.monotonic() - ssh["at"], 1) if ssh["at"] else None,
                "ssh_error": ssh["error"],
                "registry_snapshot_age_s": app.state.registry.snapshot_age(),
            },
            "loops": loops,
            "role": "passive" if cfg.passive else
                    ("active-promoted" if promoted else "active"),
            # v0.3.66: armed standby, promoted, or a promotion HELD because this
            # gateway's own cluster SSH is down (failover.py).
            "failover": dict(app.state.failover_status),
            "job_control": app.state.job_control.status(),
            "gateway_id": cfg.gateway_id,
            "version": __version__,
            "git_sha": app.state.git_sha,
            **app.state.fingerprint.health(),
            "postgres": {**app.state.pg.status(),
                         "token_reconcile": (app.state.token_reconcile.health()
                                             if getattr(app.state, "token_reconcile", None) is not None
                                             else {"mode": "off" if not app.state.configured_passive else "standby"})},
            # B2a: per-job worker keys (fingerprints only, never a secret)
            "worker_auth": app.state.registry.worker_auth.status(),
            # Phase B (B1): the scheme token cache (null fields while disabled)
            "scheme": _scheme_health(),
            # Phase B (B2.1): concurrency slots (mode only while no service runs)
            # Phase B (B3): scheme-open models refused because their launch would persist content
            "scheme_content_guard": {"unsafe": dict(cfg.scheme_content_violations)},
            "scheme_slots": (app.state.slots.status() if app.state.slots is not None
                             else {"mode": cfg.slots.mode, "config_problems": list(cfg.slots.problems),
                                   "service": None}),
            "submit_leases": app.state.registry.lease_stats,
            "registry": app.state.registry.registry_stats,
            # v0.3.17 step-0 gauge: route-only (group, model) pairs with no ready
            # provider worker. Non-empty = admin action needed (boot the provider).
            "route_only": {
                "gaps": app.state.registry.route_only_gaps(cfg),
                "refusals": sum(app.state.metrics.route_only_refusals.values()),
            },
            # v0.3.18 model-swap view: alias -> served -> ready jobid, per group;
            # config_hold = a multi-file apply is in progress (reload paused).
            "aliases": app.state.registry.alias_view(cfg),
            "config_hold": (cfg.groups_dir / ".hold").exists(),
            # Phase 3a (v0.3.26): crash-reboot of perpetual providers.
            "crash_reboot": app.state.registry.crash_reboot_status(),
            # Phase 3b (v0.3.27): least-request routing over replica sets.
            "routing": app.state.registry.routing_status(),
            # v0.3.40: admission control counters and any (group, model) with more
            # live workers than the group allows.
            "admission": app.state.registry.admission_status(),
            # v0.4.0: per-group submit identity (null when no group uses it).
            "identity": app.state.registry.identity_status(),
            # v0.3.64: request priority -- mode, scope, settings, counters (no user names).
            "priority": {**app.state.priority.status(),
                         "loop": _loop_status(getattr(app.state, "priority_task", None),
                                              app.state.replacement_stop)},
            "duplicates": app.state.registry.duplicates_status(),     # last snapshot
            # v0.3.43: operator make-before-break replacements (old jobid -> phase).
            "replacements": app.state.registry.replacements_status(public=True),
            # v0.5.14: models whose own boot/renewal/verification timing applies (empty = none)
            "model_timing": app.state.registry.model_timing(),
            "process": {
                "open_fds": _fd_census(),
                # v0.3.22 blue-green: which systemd instance answered, and
                # whether it is draining (SIGTERM received, finishing in-flight
                # requests, no longer running the replacement loop).
                "instance": os.environ.get("LLM_GATEWAY_INSTANCE", ""),
                "pid": os.getpid(),
                "draining": bool(app.state.registry.draining),
                # handover readiness: how this instance came to listen (None: not via serve())
                "join": getattr(app.state, "join", None),
            },
        }

    @app.get("/metrics")
    async def metrics(request: Request):
        verify_request_ctx(request, cfg)          # any valid bearer token may scrape
        return Response(app.state.metrics.render(app.state, cfg),
                        media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/v1/models")
    async def list_models(request: Request):
        ctx = verify_request_ctx(request, cfg)
        # Show one entry per served_name (dedup against ModelSpec identity)
        seen: dict[str, ModelSpec] = {}
        for spec in cfg.models.values():
            seen.setdefault(spec.served_name, spec)
        from .capabilities import model_entry_extras
        data = [{
            "id": s.served_name, "object": "model",
            "owned_by": "llm-gateway", "permission": [],
            **model_entry_extras(s),     # v0.3.56: type + capability metadata
        } for s in seen.values()]
        # R9: append the caller's group aliases (resolved targets only — reserved
        # "" tiers are not listed). Non-superadmin callers see only their group's
        # aliases; superadmin sees all groups' aliases (deduped by id).
        alias_entries: dict[str, tuple[str, str]] = {}
        g = cfg.groups.get(ctx.group)
        groups_iter = cfg.groups.values() if ctx.is_superadmin else ([g] if g else [])
        for grp in groups_iter:
            for alias, target in grp.aliases.items():
                if target:
                    alias_entries.setdefault(alias, (target, grp.name))
        for alias, (target, owner) in alias_entries.items():
            entry = {"id": alias, "object": "model", "root": target,
                     "owned_by": owner, "permission": []}
            if target in seen:           # a concrete target: the alias does what it does
                entry.update(model_entry_extras(seen[target]))
            data.append(entry)
        # Per-token ACL: a non-empty allow-list locks the caller to exactly those
        # names, so mirror _resolve_model's exact-id enforcement here (no alias
        # target resolution — an entry whose root matches but whose id does not
        # would list as visible yet 403 on request). Same no-role-bypass as the
        # enforcement check.
        if ctx.allowed_models:
            data = [d for d in data if d["id"] in ctx.allowed_models]
        return {"object": "list", "data": data}

    @app.post("/v1/workers/register")
    async def register_worker(request: Request):
        """Phase 2: a worker POSTs its registry record (same JSON it writes to
        shared storage). Auth is the registration secret, not a user token. Stored in
        Postgres with source='self'; shared storage stays authoritative until
        [postgres].registry_mode = enforce."""
        secret_file = cfg.worker_registration_secret_file
        if not secret_file or not app.state.pg.enabled:
            raise HTTPException(404, "worker registration not enabled")
        try:
            secret = Path(secret_file).expanduser().read_text().strip()
        except OSError:
            raise HTTPException(503, "registration secret unreadable")
        auth = request.headers.get("authorization", "")
        presented = auth[7:].strip() if auth.startswith("Bearer ") else ""
        # v0.4.0 (plan 3a.4): each identity group has its OWN secret, and the SERVER
        # binds a registration to the group whose secret was presented. The global secret
        # (the gateway's own workers) may not claim an identity group.
        bound_group = None
        idg = cfg.identity_groups()
        # Every group with its own secret on this host -- identity-enabled or switched back to
        # "admin" with workers still running (review of 725fbdc, finding 4).
        for gname, g in (cfg.groups or {}).items():
            if not getattr(g, "registration_secret_file", ""):
                continue
            try:
                gsec = Path(g.registration_secret_file).read_text().strip()
            except OSError:
                continue
            if gsec and presented and hmac.compare_digest(presented.encode(), gsec.encode()):
                bound_group = gname
                break
        if bound_group is None and (not secret or not presented
                                    or not hmac.compare_digest(presented.encode(), secret.encode())):
            raise HTTPException(401, "bad registration secret")
        d = await request.json()
        claimed = str(d.get("group", "gateway-admin"))
        if bound_group is not None and claimed != bound_group:
            log.error("registration REFUSED: %s's secret presented for group %r (jobid %s)",
                      bound_group, claimed, str(d.get("jobid", ""))[:32])
            raise HTTPException(403, "this registration secret is bound to another group")
        if bound_group is None and claimed in idg:
            log.error("registration REFUSED: the global secret may not register identity group %r (jobid %s)",
                      claimed, str(d.get("jobid", ""))[:32])
            raise HTTPException(403, "identity groups register with their own secret")
        from . import identity as _ident
        if bound_group is None and str(d.get("reg_file") or "").startswith(_ident.REG_PREFIX):
            raise HTTPException(403, "this registry key space is reserved for group-bound registrations")
        bound_key = None
        if bound_group is not None:
            # v0.4.0 (finding 1): the server derives the registry key from the authenticated
            # group, the job id and the served name -- the worker's own reg_file is ignored --
            # so a group secret can only write rows in its own key space, never another
            # group's or an admin worker's. Routing additionally waits for PBS confirmation.
            m = _ident.JOBID_RE.match(str(d.get("jobid", "")))
            served_claim = str(d.get("served_model_name", ""))
            if not m:
                raise HTTPException(400, "jobid must be a PBS job id")
            if served_claim not in cfg.groups[bound_group].models:
                raise HTTPException(403, f"{served_claim!r} is not a model of group {bound_group}")
            bound_key = _ident.registration_key(bound_group, m.group(1), served_claim)
        jid = str(d.get("jobid", "")); served = str(d.get("served_model_name", ""))
        if not jid or not served or d.get("state") not in ("pending", "verifying", "ready", "failed", "stopped"):
            raise HTTPException(400, "jobid, served_model_name and a valid state are required")
        from .workers import WorkerInfo
        jid_short = jid.split(".")[0]
        wi = WorkerInfo(jobid=jid, model=str(d.get("model", "")), served_model_name=served,
                        host=str(d.get("host", "")), port=int(d.get("port", 0) or 0), state=d["state"],
                        started_at=str(d.get("started_at", "")), last_activity=d.get("last_activity"),
                        idle_timeout_minutes=int(d.get("idle_timeout_minutes") or 20),
                        walltime_seconds=int(d.get("walltime_seconds", 0) or 0),
                        group=str(d.get("group", "gateway-admin")),
                        reg_file=bound_key or str(d.get("reg_file") or f"{jid_short}.json"),
                        priority_scheduling=d.get("priority_scheduling") is True,   # v0.3.64
                        worker_key=d.get("worker_key") is True)                     # B2a
        app.state.pg.upsert_worker(wi, source="self")
        app.state.registry.note_self_registration(wi)
        return {"ok": True, "registry_mode": app.state.registry.registry_mode, "reg_file": wi.reg_file}

    @app.get("/v1/workers")
    async def workers(request: Request):
        ctx = verify_request_ctx(request, cfg)
        cache = await app.state.registry.refresh(force=True)
        # Scope: super admin sees all; owners/admins see only their group's workers
        if ctx.is_superadmin:
            scoped = list(cache.values())
        elif ctx.is_owner_level:
            scoped = [w for w in cache.values() if w.group == ctx.group]
        else:
            # Members can see workers for their group (useful for cold-start awareness)
            scoped = [w for w in cache.values() if w.group == ctx.group]
        return {
            "workers": [w.__dict__ for w in scoped],
            "forwards": {
                s: {"local_port": f.local_port, "jobid": f.worker.jobid}
                for (s, _g), f in app.state.registry._forwards.items()
                if ctx.is_superadmin or f.worker.group == ctx.group
            },
            "replica_forwards": {
                f"{jid}:{served}": {"local_port": f.local_port, "model": f.served_name}
                for (jid, served), f in app.state.registry._replica_forwards.items()
                if ctx.is_superadmin or f.worker.group == ctx.group
            },
        }

    @app.post("/v1/workers/boot")
    async def boot_worker(request: Request):
        """Model-swap step 1 (v0.3.18): WARM a served name as an owner group,
        without a user request. Superadmin only. Honours route-only: a model in
        the boot group's `routed_models` is refused (503) — retire switches are
        not bypassable from here either. Returns immediately: 200 {"status":
        "ready", jobid} if a usable worker already exists, else 202 {"status":
        "booting"}; poll /health.aliases or GET /v1/workers."""
        ctx = verify_request_ctx(request, cfg)
        if not ctx.is_superadmin:
            raise HTTPException(403, "superadmin access required to boot workers")
        try:
            body = json.loads(await request.body() or b"{}")
        except Exception:
            raise HTTPException(400, "body must be JSON: {\"model\": served_name, \"group\": optional}")
        served = body.get("model")
        gname = body.get("group") or ctx.group
        spec = cfg.models.get(served) if served else None
        if spec is None:
            raise HTTPException(404, f"unknown model {served!r} (use the served name, not an alias)")
        group = cfg.groups.get(gname)
        if group is None:
            raise HTTPException(404, f"unknown group {gname!r}")
        if served in group.routed_models:
            raise _route_only_refusal(app, gname, served)
        if served not in group.models:
            raise HTTPException(400, f"group {gname!r} does not list {served!r} under models")
        if cfg.passive:
            raise HTTPException(503, "passive gateway — boot from the active one")
        w = await app.state.registry.find_ready(served, gname, shared=cfg.shared_worker_groups(gname))
        if w:
            return {"status": "ready", "jobid": w.jobid.split(".")[0], "owner": w.group}
        # Containment: refuse (503 control_authority_unavailable) before answering 202, so a
        # boot this gateway may not submit is never reported as started. The submit path
        # checks again before its own dispatch.
        await app.state.job_control.require()
        log.warning("admin boot requested: model=%s group=%s by %s", served, gname, ctx.user)
        task = asyncio.create_task(app.state.registry.ensure_ready(spec, group), name=f"admin-boot:{served}")
        def _done(t: "asyncio.Task") -> None:
            if t.cancelled():
                return
            e = t.exception()
            if e is not None:
                log.error("admin boot of %s for %s failed: %r", served, gname, e)
            else:
                log.warning("admin boot of %s for %s: ready", served, gname)
        task.add_done_callback(_done)
        app.state.admin_boot_tasks = [t for t in getattr(app.state, "admin_boot_tasks", []) if not t.done()] + [task]
        return JSONResponse({"status": "booting", "model": served, "group": gname}, status_code=202)

    @app.delete("/v1/workers/{jobid}")
    async def stop_worker(jobid: str, request: Request):
        """Kill a worker early (qdel + registry cleanup). Token-authed.

        Lets a user free the 8× H200 node the moment they're done instead
        of waiting out the idle timer. `jobid` is the short numeric id
        (e.g. 27324) or the full PBS id (27324.PBS_SERVER).

        Owners/admins can only stop workers in their own group; super admin
        can stop any.
        """
        ctx = verify_request_ctx(request, cfg)
        if not ctx.is_owner_level:
            raise HTTPException(403, "owner or admin access required to stop workers")
        jid_short = jobid.split(".")[0]

        try:
            # Verify group ownership for non-super admins
            if not ctx.is_superadmin:
                cache = await app.state.registry.refresh(force=True)
                matches = [w for w in cache.values()
                           if w.jobid.split(".")[0] == jid_short]
                if not matches:
                    # Unknown job ID — don't allow non-superadmins to qdel
                    # arbitrary IDs (could be another group's freshly-submitted
                    # worker that hasn't registered yet, or a fabricated ID).
                    raise HTTPException(404,
                        "worker not found in registry — cannot verify group ownership")
                if matches[0].group != ctx.group:
                    raise HTTPException(403, "worker does not belong to your group")
                # v0.4.0 (review of 725fbdc, finding 1): where identities are involved the
                # registry is not the authority -- PBS is (owner, group markers, recorded identity).
                if app.state.registry.identity_context(ctx.group, matches):
                    owner_group = await app.state.registry.authoritative_group(jid_short)
                    if owner_group != ctx.group:
                        raise HTTPException(403, "PBS does not confirm this job belongs to your group")
        except (TimeoutError, SSHConnectionError):
            return JSONResponse(status_code=502, content={
                "jobid": jid_short, "stopped": False,
                "error": "could not confirm job ownership (SSH unavailable); no delete sent",
            })

        try:
            result = await app.state.registry.stop_worker(jid_short)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not result.get("stopped"):
            # v0.3.44: an unconfirmed qdel is a failure, not a 200 (the job may still run).
            return JSONResponse(status_code=502, content=result)
        return result

    # -------- OpenAI surface ---------------------------------------------

    async def _handle(request: Request, path: str) -> Response:
        ctx = verify_request_ctx(request, cfg)
        body = await request.body()
        model = _extract_model(body)
        if not model:
            raise HTTPException(400, "request body must include a 'model' field")
        spec, requested_model = _resolve_model(cfg, ctx, model)
        if spec.model_type == "audio_asr":
            # Never cold-boot an ASR GPU for a chat client that picked the wrong model.
            raise HTTPException(400, f"model '{spec.served_name}' is an audio transcription model; "
                                     f"use POST /v1/audio/transcriptions (multipart: file, model)")
        # Phase B (B2.2): the routes a free-scheme account may use on this model, and no fan-out
        # (docs/B2_PRIORITY.md section 1). Before any body work, slot, boot or dispatch.
        if ctx.scheme:
            why = scheme_policy.refusal(spec, path, body)
            if why is not None:
                raise HTTPException(400, why)
            # Phase B (B3): the model's effective launch must not persist content
            # (content_guard; recomputed at every load and hot reload).
            unsafe = cfg.scheme_content_violations.get(spec.served_name)
            if unsafe:
                raise HTTPException(503, f"scheme_content_unsafe: {spec.served_name} is not available to "
                                         f"free-scheme accounts in its current configuration")

        # Server-side reasoning_effort default: if the model TOML declares one
        # and the client didn't send its own, inject it into the request body.
        # ROBUST fix for the recurring "client didn't send reasoning_effort"
        # failure (one agent client nested it wrong, lm-eval needed explicit gen_kwargs,
        # pier DeepSWE, tbench) — set once per model, all clients get the card's
        # measurement configuration. Only meaningful for chat/completions (the
        # completion/embeddings paths don't reason).
        eff_default = getattr(spec, "reasoning_effort_default", "")
        if eff_default and path.endswith("chat/completions") and body:
            try:
                d = json.loads(body)
                if isinstance(d, dict) and not d.get("reasoning_effort"):
                    d["reasoning_effort"] = eff_default
                    body = json.dumps(d).encode()
            except Exception:
                pass  # non-JSON / proxy failure — leave body untouched (pass-through)

        # v0.5.10: /v1/messages content-block sanitizer (see
        # _sanitize_anthropic_blocks). Drops/converts blocks the backend
        # cannot map (tool_reference, thinking, document, ...) so
        # spec-compliant Anthropic-API clients work against vLLM-backed
        # models. v0.5.12: count_tokens carries the same message list through
        # the same vLLM normalization — sanitize both routes.
        # NOTE: route paths carry no leading slash ("v1/messages").
        if path in ("v1/messages", "v1/messages/count_tokens") and body:
            try:
                d = json.loads(body)
                if isinstance(d, dict) and isinstance(d.get("messages"), list):
                    dropped, converted = _sanitize_anthropic_blocks(d["messages"])
                    if dropped or converted:
                        log.warning("anthropic-block-sanitizer: dropped %d, converted %d "
                                    "unmappable content block(s) from %s request",
                                    dropped, converted, path)
                        body = json.dumps(d).encode()
            except Exception:
                pass  # non-JSON / proxy failure — leave body untouched (pass-through)

        # Server-side chat_template_kwargs.thinking default (D3, 2026-08-16):
        # deepseek-v4-pro needs chat_template_kwargs.thinking=true for the
        # deepseek-v4 reasoning parser to split CoT into a separate
        # reasoning_content field (enable_thinking is a silent NO-OP — verified
        # 2026-08-15 across the default-group family). Raw API callers that send no
        # chat_template_kwargs get it injected so separate CoT flows to every
        # client, not just agent frameworks. Any EXPLICIT client kwarg wins (never clobber
        # a caller's own thinking/enable_thinking — e.g. bench tooling that
        # disables thinking for clean decode-rate numbers).
        if getattr(spec, "thinking_default", False) and path.endswith("chat/completions") and body:
            try:
                d = json.loads(body)
                if isinstance(d, dict):
                    ctk = d.get("chat_template_kwargs")
                    if not isinstance(ctk, dict):
                        ctk = {}
                        d["chat_template_kwargs"] = ctk
                    if ctk.get("thinking") is None and ctk.get("enable_thinking") is None:
                        ctk["thinking"] = True
                        body = json.dumps(d).encode()
            except Exception:
                pass  # non-JSON / proxy failure — leave body untouched (pass-through)

        # v0.3.64 request priority (priority.py). Decided AND charged as in flight in one
        # step (no await between), so a simultaneous burst sees itself; released below on
        # every exit that never reaches a worker. What the request carries is decided per
        # worker (_body_for): only a worker that registered priority scheduling gets the
        # caller's level (enforce) or the neutral base; elsewhere a client-sent value is
        # neutralised for in-scope callers. Out-of-scope groups (course-101) are untouched.
        prio = app.state.priority
        decision, hid = None, None
        if path not in UNSCORED_PATHS and prio.scored(ctx.group):
            decision, hid = prio.reserve(user=ctx.user, role=ctx.role, group=ctx.group, scheme=ctx.scheme,
                                         model=spec.served_name, superadmin=ctx.is_superadmin,
                                         token_prefix=ctx.token_prefix)

        def _body_for(worker) -> bytes:
            return prio.body_for(body, spec=spec, path=path, group=ctx.group,
                                 decision=decision, worker=worker)

        _client_headers = dict(request.headers)

        def _headers_for(worker) -> tuple:
            """B2.2: (client headers to forward, gateway headers the proxy adds after its own
            filtering) for `worker` -- control headers per caller class, messages carriers."""
            return prio.headers_for(_client_headers, spec=spec, path=path, group=ctx.group,
                                    scheme=ctx.scheme, decision=decision, worker=worker)

        def _dispatch_refusal(worker, *, check_worker: bool = True) -> str | None:
            if not ctx.scheme:
                return None
            return prio.scheme_refusal(spec=spec, path=path, group=ctx.group,
                                       decision=decision, worker=worker,
                                       check_worker=check_worker)

        scanner = UsageScanner(
            app.state.usage_db,
            user=ctx.user, group=ctx.group,
            token_prefix=ctx.token_prefix, model=spec.served_name,
            requested_model=requested_model,
            request_id=str(getattr(request.state, "request_id", "") or ""),
            stream=_looks_like_streaming(body, request.headers.get("content-type")),
        )

        if hid is not None:
            # Every proxy path finishes the scanner (499 included). A request that never
            # reached a worker (failed boot, refused connect) is released at no cost.
            # Reported usage reaches the score through the ledger; a response without usage
            # is estimated and the estimate persisted, then counted when read back.
            _prompt_est = prio.prompt_estimate(body)

            def _finished(c, st):
                if not scanner.forwarded:
                    prio.release(hid)
                    return
                completion_est = (max(0, scanner.events - scanner.done_events)
                                  if scanner.events else scanner.bytes_out // 4)
                # A confirmed pre-inference rejection is not charged (rejections.py); any other
                # answer without usage, cancellations and failures included, is estimated.
                if not c.found and rejections.confirmed(getattr(spec, "backend_name", ""), path, st,
                                                        scanner.plain_body()):
                    prio.end_rejected(hid, prompt_est=_prompt_est, completion_est=completion_est)
                    return
                est = prio.end(hid, found=c.found, prompt_est=_prompt_est, completion_est=completion_est)
                if est:
                    _persist_estimate(*est, request_id=scanner.request_id or None)
            scanner.on_finish = _finished

        async def _forward() -> Response:
            # Which group pays for (and shapes) a cold boot: the caller's, if it
            # actually serves this model; None = default-group fallback (v1).
            # v7: raises 503 for route-only models (routed_models) — never boots
            # on the consumer's project, never falls back to the default group.
            boot_group = _boot_group_for(cfg, ctx, spec)

            # Fast path: worker already ready → straight pass-through. Consider the
            # caller's own workers plus consented shared partners (R5).
            _shared = cfg.shared_worker_groups(ctx.group)
            worker = await app.state.registry.find_ready(
                spec.served_name, ctx.group, shared=_shared)
            if worker:
                why = _dispatch_refusal(worker)
                if why is not None:
                    raise HTTPException(503, why)
                scanner.mark("boot_ready")                   # a ready worker already existed
                scanner.jobid = worker.jobid.split(".")[0]  # short jobid for usage tracking
                fwd = await app.state.registry._open_forward(spec.served_name, worker)
                why = _dispatch_refusal(worker)
                if why is not None:
                    raise HTTPException(503, why)
                _h, _extra = _headers_for(worker)
                return await proxy_passthrough(
                    request.method, "/" + path, fwd,
                    _body_for(worker), _h, cfg, scanner=scanner,
                    registry=app.state.registry, slot=slot, extra_headers=_extra,
                )

            # Cold path
            streaming = _looks_like_streaming(body, request.headers.get("content-type"))
            if streaming:
                if boot_group is _ROUTE_ONLY:
                    raise _route_only_refusal(app, ctx.group, spec.served_name)
                why = _dispatch_refusal(None, check_worker=False)
                if why is not None:
                    raise HTTPException(503, why)
                return await proxy_with_coldstart_sse(
                    request.method, "/" + path, spec, app.state.registry,
                    body, dict(request.headers), cfg, scanner=scanner,
                    group=boot_group, body_for=_body_for, slot=slot, headers_for=_headers_for,
                    dispatch_refusal=_dispatch_refusal if ctx.scheme else None,
                )

            # Non-streaming cold path: just block until ready, then pass through
            if boot_group is _ROUTE_ONLY:
                raise _route_only_refusal(app, ctx.group, spec.served_name)
            why = _dispatch_refusal(None, check_worker=False)
            if why is not None:
                raise HTTPException(503, why)
            try:
                fwd = await app.state.registry.ensure_ready(spec, boot_group)
            except TimeoutError as e:
                raise HTTPException(504, str(e))
            except RuntimeError as e:
                # Passive secondary refused to submit. 503 lets the client retry
                # against the primary; the message names the policy.
                raise HTTPException(503, str(e))
            why = _dispatch_refusal(fwd.worker)
            if why is not None:
                raise HTTPException(503, why)
            scanner.mark("boot_ready")
            _h, _extra = _headers_for(fwd.worker)
            return await proxy_passthrough(
                request.method, "/" + path, fwd, _body_for(fwd.worker), _h, cfg,
                scanner=scanner, registry=app.state.registry, slot=slot, extra_headers=_extra,
            )

        # Phase B (B2.1): one outstanding generation request per scheme account and canonical
        # model (docs/B2_SLOTS.md), taken here: before any boot or wait, and with every later
        # exit covered by the handler below. 429 when held, 503 when the store cannot answer.
        # Legacy callers never reach the slot store.
        slot = None
        if ctx.scheme and cfg.slots.applies and path in slotsmod.ROUTES:
            refused = None
            if not cfg.slots.enforced:
                # [scheme] concurrency is set but invalid: never run unlimited (review of ef032d4, 2)
                refused = slotsmod.SlotRefused(503, "the concurrency configuration is invalid; scheme "
                                                    "requests are refused until it is fixed",
                                               cfg.slots.retry_after_seconds)
            elif app.state.slots is None:
                refused = slotsmod.SlotRefused(503, "the concurrency service is not running; retry shortly",
                                               cfg.slots.retry_after_seconds)
            else:
                # B4 follow-up: numbers only, so a crash release can charge this request
                _pe = prio.prompt_estimate(body)
                _mt = prio.requested_max_tokens(body)
                charge = {"grp": ctx.group, "request_ref": str(getattr(request.state, "request_id", "") or "") or None,
                          "est_prompt_tokens": _pe, "est_max_tokens": _mt,
                          "est_tokens": prio.crash_charge(_pe, _mt) if prio.scored(ctx.group) else 0}
                try:
                    slot = await app.state.slots.acquire(ctx.account_id or ctx.user, spec.served_name, path,
                                                         getattr(spec, "backend_name", ""), charge=charge)
                except slotsmod.SlotRefused as e:
                    refused = e
            if refused is not None:
                if hid is not None:
                    prio.release(hid)
                raise HTTPException(refused.status, refused.detail, headers=refused.headers())

        try:
            return await _forward()
        except BaseException:
            if hid is not None:
                prio.release(hid)          # no-op when the scanner already finished it
            if slot is not None and not slot.settled and not slot.handed_off:
                # B2.1: no response left this handler. Never dispatched -> released; dispatched
                # without the proxy settling it -> uncertain. In a task: this may be a cancellation.
                # A slot the proxy handed to a background task is that task's to settle.
                app.state.slots.spawn(slot.done("never_dispatched") if slot.state == "reserved"
                                      else slot.lost("handler_error_after_dispatch"))
            raise

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await _handle(request, "v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await _handle(request, "v1/completions")

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        return await _handle(request, "v1/embeddings")

    @app.post("/v1/responses")
    async def responses(request: Request):
        return await _handle(request, "v1/responses")

    # Anthropic-compat surface (vLLM exposes these natively)
    @app.post("/v1/messages")
    async def messages(request: Request):
        return await _handle(request, "v1/messages")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        return await _handle(request, "v1/messages/count_tokens")

    # -------- image generation (OpenAI-compatible) ------------------------

    @app.post("/v1/images/generations")
    async def images_generations(request: Request):
        """OpenAI-compatible image generation endpoint.

        For ComfyUI-backed models: translates the request to a ComfyUI
        workflow, submits it, polls for completion, and returns the result.
        For backends with native OpenAI images API: proxies directly.
        """
        body_bytes = await request.body()
        try:
            body = json.loads(body_bytes)
        except Exception:
            raise HTTPException(400, "invalid JSON body")

        model_name = body.get("model")
        if not model_name:
            raise HTTPException(400, "model is required")

        # Alias-aware resolution (v4) — the image route must resolve group
        # aliases exactly like _handle, and consider shared workers (R5), or a
        # group sharing another group's image model would cold-boot a duplicate.
        ctx = verify_request_ctx(request, cfg)
        spec, requested_model = _resolve_model(cfg, ctx, model_name)
        # Bridges must receive the RESOLVED served name (not the alias), so
        # downstream requests target the concrete backend.
        model_name = spec.served_name
        _shared = cfg.shared_worker_groups(ctx.group)

        # If the backend is comfyui, use the translation layer
        if spec.model_type == "image_gen":
            from .comfyui_bridge import comfyui_generate

            boot_group = _boot_group_for(cfg, ctx, spec)
            registry = app.state.registry
            worker = await registry.find_ready(spec.served_name, ctx.group,
                                               shared=_shared)
            if not worker:
                if boot_group is _ROUTE_ONLY:
                    raise _route_only_refusal(app, ctx.group, spec.served_name)
                try:
                    await registry.ensure_ready(spec, boot_group)
                    worker = await registry.find_ready(spec.served_name, ctx.group,
                                                       shared=_shared)
                except TimeoutError as e:
                    raise HTTPException(504, str(e))
                except RuntimeError as e:
                    raise HTTPException(503, str(e))
                if not worker:
                    raise HTTPException(503, "worker boot failed — no ready worker")

            fwd = await registry._open_forward(spec.served_name, worker)
            base_url = f"http://localhost:{fwd.local_port}"
            prompt_text = body.get("prompt", "")
            size = body.get("size", "1024x1024")
            n = body.get("n", 1)
            response_format = body.get("response_format", "b64_json")

            async with httpx.AsyncClient(verify=False, timeout=300.0) as client:
                result = await comfyui_generate(
                    client, base_url, prompt_text, model_name,
                    size, n, response_format,
                )
                return JSONResponse(result)
        elif spec.model_type == "image_gen_native":
            # Native backends do image gen via /v1/chat/completions, but with
            # backend-specific request/response shapes — pick the bridge by
            # backend: vLLM-Omni (cosmos3 etc.) vs HunyuanImage-3.0's custom
            # vLLM fork (top-level "image" key, chat_template/task_type body).
            from .vllm_omni_bridge import vllm_omni_generate_image
            from .hunyuanimage_bridge import hunyuanimage_generate_image
            gen_image = (
                hunyuanimage_generate_image
                if getattr(spec, "backend_name", "") == "hunyuanimage"
                else vllm_omni_generate_image
            )

            boot_group = _boot_group_for(cfg, ctx, spec)
            registry = app.state.registry
            worker = await registry.find_ready(spec.served_name, ctx.group,
                                               shared=_shared)
            if not worker:
                if boot_group is _ROUTE_ONLY:
                    raise _route_only_refusal(app, ctx.group, spec.served_name)
                try:
                    await registry.ensure_ready(spec, boot_group)
                    worker = await registry.find_ready(spec.served_name, ctx.group,
                                                       shared=_shared)
                except TimeoutError as e:
                    raise HTTPException(504, str(e))
                except RuntimeError as e:
                    raise HTTPException(503, str(e))
                if not worker:
                    raise HTTPException(503, "worker boot failed — no ready worker")
            fwd = await registry._open_forward(spec.served_name, worker)
            base_url = f"http://localhost:{fwd.local_port}"
            # 80B AR+diffusion (hunyuanimage) is slower than pure diffusion
            req_timeout = 620.0 if gen_image is hunyuanimage_generate_image else 320.0
            async with httpx.AsyncClient(verify=False, timeout=req_timeout) as client:
                result = await gen_image(
                    client, base_url, body.get("prompt", ""), model_name,
                    body.get("size", "1024x1024"), body.get("n", 1),
                    body.get("response_format", "b64_json"),
                )
                return JSONResponse(result)
        else:
            # Standard text model — not valid for image generation
            raise HTTPException(400, f"model '{model_name}' is not an image generation model (type={spec.model_type})")

    # -------- audio transcription (OpenAI-compatible multipart) ----------------

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request):
        """OpenAI-compatible speech-to-text: multipart form with `file` and `model`
        (v0.3.39, docs/PLAN_audio_asr_endpoint.md). The body is forwarded byte-for-byte
        to the worker's sidecar; the gateway enforces what the sidecar does not:
        the model name (it ignores the field), response_format (json | text; the sidecar
        always returns {"text"}), and an upload cap (413).
        """
        ctx = verify_request_ctx(request, cfg)
        t0 = time.monotonic()
        cap = int(getattr(cfg, "audio_max_upload_mb", 200)) * 1024 * 1024
        ctype = request.headers.get("content-type", "")
        if "multipart/form-data" not in ctype.lower():
            raise HTTPException(400, "expected multipart/form-data with 'file' and 'model' fields")
        cl = request.headers.get("content-length", "")
        if cl.isdigit() and int(cl) > cap:
            raise HTTPException(413, f"upload too large ({cl} bytes); limit is {cap} bytes")
        chunks: list[bytes] = []
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > cap:
                raise HTTPException(413, f"upload too large (> {cap} bytes)")
            chunks.append(chunk)
        body = b"".join(chunks)
        fields = _multipart_fields(body, ctype, ("model", "response_format"))
        model_name = (fields.get("model") or "").strip()
        if not model_name:
            raise HTTPException(400, "model is required")
        rf = (fields.get("response_format") or "json").strip().lower()
        if rf not in ("json", "text"):
            raise HTTPException(400, f"response_format {rf!r} is not supported by this model; use json or text")
        spec, requested_model = _resolve_model(cfg, ctx, model_name)
        if spec.model_type != "audio_asr":
            raise HTTPException(400, f"model '{spec.served_name}' is not an audio transcription model (type={spec.model_type})")

        boot_group = _boot_group_for(cfg, ctx, spec)
        registry = app.state.registry
        _shared = cfg.shared_worker_groups(ctx.group)
        worker = await registry.find_ready(spec.served_name, ctx.group, shared=_shared)
        if not worker:
            if boot_group is _ROUTE_ONLY:
                raise _route_only_refusal(app, ctx.group, spec.served_name)
            try:
                await registry.ensure_ready(spec, boot_group)
                worker = await registry.find_ready(spec.served_name, ctx.group, shared=_shared)
            except TimeoutError as e:
                raise HTTPException(504, str(e))
            except RuntimeError as e:
                raise HTTPException(503, str(e))
            if not worker:
                raise HTTPException(503, "worker boot failed — no ready worker")
        fwd = await registry._open_forward(spec.served_name, worker)
        jobid = worker.jobid.split(".")[0]
        status = 502
        try:
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
                    r = await client.post(f"http://localhost:{fwd.local_port}/v1/audio/transcriptions",
                                          content=body, headers={"content-type": ctype})
            except httpx.HTTPError as e:
                raise HTTPException(502, f"upstream error: {e}")
            status = r.status_code
            if r.status_code != 200:
                raise HTTPException(502, f"upstream error {r.status_code}: {r.text[:300]}")
            if rf == "text":
                try:
                    text = r.json().get("text", "")
                except Exception:
                    text = r.text
                return PlainTextResponse(text)
            return Response(content=r.content, media_type=r.headers.get("content-type", "application/json"))
        finally:
            _record_simple_usage(app, ctx, spec, requested_model,
                                 latency_ms=int((time.monotonic() - t0) * 1000), status=status, jobid=jobid)

    # -------- video generation (async API) -----------------------------------

    @app.post("/v1/video/generations")
    async def video_generations(request: Request):
        """Submit a video generation job. Returns task_id for polling."""
        body = await request.json()
        model_name = body.get("model", "")
        ctx = verify_request_ctx(request, cfg)
        spec, requested_model = _resolve_model(cfg, ctx, model_name) if model_name else (None, None)
        if not spec:
            raise HTTPException(404, f"model '{model_name}' not found")
        model_name = spec.served_name
        _shared = cfg.shared_worker_groups(ctx.group)
        if spec.model_type not in ("video_gen", "video_gen_native"):
            raise HTTPException(400, f"model '{model_name}' is not a video generation model")

        # v0.3.56: refuse an operation the model does not implement BEFORE any worker
        # is booted, any image is uploaded or any job is submitted. (v0.3.55 sent
        # LTX-2.3 image-to-video to the old LTX-2B graph; the native backend
        # silently dropped the image.)
        from .capabilities import model_capabilities
        caps = model_capabilities(spec) or {}
        want_i2v = bool(body.get("image_b64"))
        if want_i2v and "image-to-video" not in caps.get("operations", []):
            raise HTTPException(400, f"model '{model_name}' does not support image-to-video; "
                                     f"supported operations: {', '.join(caps.get('operations', [])) or 'none'}")
        plan = None
        if spec.model_type == "video_gen":
            from .comfyui_bridge import plan_video, UnsupportedOperation
            try:
                plan = plan_video(model_name, body.get("width"), body.get("height"),
                                  body.get("num_frames"), body.get("steps"), has_image=want_i2v)
            except UnsupportedOperation as e:
                raise HTTPException(400, str(e))

        # Native vLLM-Omni video backend: POST /v1/videos is multipart form,
        # not our JSON — translate via the bridge.
        if spec.model_type == "video_gen_native":
            from .vllm_omni_bridge import vllm_omni_submit_video
            boot_group = _boot_group_for(cfg, ctx, spec)
            worker = await app.state.registry.find_ready(spec.served_name, ctx.group,
                                                         shared=_shared)
            if not worker:
                if boot_group is _ROUTE_ONLY:
                    raise _route_only_refusal(app, ctx.group, spec.served_name)
                try:
                    await app.state.registry.ensure_ready(spec, boot_group)
                    worker = await app.state.registry.find_ready(spec.served_name, ctx.group,
                                                                 shared=_shared)
                except TimeoutError as e:
                    raise HTTPException(504, str(e))
                except RuntimeError as e:
                    raise HTTPException(503, str(e))
                if not worker:
                    raise HTTPException(503, "worker boot failed")
            fwd = await app.state.registry._open_forward(spec.served_name, worker)
            base_url = f"http://localhost:{fwd.local_port}"
            from .vllm_omni_bridge import native_video_params
            eff = native_video_params(body.get("width"), body.get("height"), body.get("num_frames"))
            async with httpx.AsyncClient(verify=False, timeout=120.0) as client:
                vid = await vllm_omni_submit_video(
                    client, base_url, body.get("prompt", ""), model_name,
                    eff["width"], eff["height"], eff["num_frames"], body.get("steps"),
                )
            return JSONResponse({"id": vid, "model": model_name,
                                 "status": "processing", "created": int(time.time()),
                                 "effective_parameters": {"operation": "text-to-video", **eff,
                                                          "steps": body.get("steps")},
                                 "output": caps.get("output"), "notes": []})

        # ComfyUI path — translate to workflow, submit, return task_id

        boot_group = _boot_group_for(cfg, ctx, spec)
        registry = app.state.registry
        worker = await registry.find_ready(spec.served_name, ctx.group,
                                            shared=_shared)
        if not worker:
            if boot_group is _ROUTE_ONLY:
                raise _route_only_refusal(app, ctx.group, spec.served_name)
            try:
                await registry.ensure_ready(spec, boot_group)
                worker = await app.state.registry.find_ready(spec.served_name, ctx.group,
                                                             shared=_shared)
            except TimeoutError as e:
                raise HTTPException(504, str(e))
            except RuntimeError as e:
                raise HTTPException(503, str(e))
            if not worker:
                raise HTTPException(503, "worker boot failed")

        fwd = await app.state.registry._open_forward(spec.served_name, worker)
        base_url = f"http://localhost:{fwd.local_port}"
        prompt_text = body.get("prompt", "")
        image_b64 = body.get("image_b64", None)  # optional: base64-encoded image for I2V

        # The plan's effective values, not a second set of route defaults: an
        # omitted parameter is resolved once, from the table /v1/models advertises.
        from .comfyui_bridge import comfyui_submit_video
        async with httpx.AsyncClient(verify=False, timeout=60.0) as client:
            prompt_id = await comfyui_submit_video(
                client, base_url, prompt_text, model_name,
                plan["width"], plan["height"], plan["num_frames"], body.get("steps"),
                image_b64=image_b64,
            )
        return JSONResponse({
            "id": prompt_id,
            "model": model_name,
            "status": "processing",
            "created": int(time.time()),
            # v0.3.56: what actually runs, and anything requested that will not apply
            "effective_parameters": {k: plan[k] for k in ("operation", "width", "height", "num_frames", "steps")},
            "output": plan["output"],
            "notes": plan["notes"],
        })

    async def _video_task_target(request: Request, model_name: str):
        """(spec, base_url) for polling or fetching a video task.

        v0.3.57 (review 2026-09-25): the SAME checks as the submit route, in the
        same order, before either backend is chosen: authenticate; resolve the
        requested name under the token's exact-name ACL and the group's alias map
        (so an advertised alias polls like it submitted); require a video model;
        pick the worker in the caller's group or its consented shares. Before
        this, native polling returned finished videos with no token at all and
        from any group's worker, and an alias could submit but never poll."""
        ctx = verify_request_ctx(request, cfg)
        if not model_name:
            raise HTTPException(400, "query parameter 'model' is required")
        spec, _ = _resolve_model(cfg, ctx, model_name)
        if spec.model_type not in ("video_gen", "video_gen_native"):
            raise HTTPException(400, f"model '{spec.served_name}' is not a video generation model")
        worker = await app.state.registry.find_ready(spec.served_name, ctx.group,
                                                     shared=cfg.shared_worker_groups(ctx.group))
        if not worker:
            raise HTTPException(503, "no ready worker — video job may have completed and worker idled out")
        fwd = await app.state.registry._open_forward(spec.served_name, worker)
        return spec, f"http://localhost:{fwd.local_port}"

    @app.get("/v1/video/tasks/{task_id}")
    async def video_task_status(task_id: str, request: Request):
        """Poll video generation job status. Returns result when complete."""
        spec, base_url = await _video_task_target(request, request.query_params.get("model", "ltx-video"))

        # Native vLLM-Omni: bridge poll checks status + fetches content bytes.
        if spec.model_type == "video_gen_native":
            from .vllm_omni_bridge import vllm_omni_poll_video
            async with httpx.AsyncClient(verify=False, timeout=120.0) as client:
                result = await vllm_omni_poll_video(client, base_url, task_id)
            if result.get("status") == "processing":
                return JSONResponse(result, status_code=202)
            return JSONResponse(result)

        # ComfyUI path — poll /history endpoint
        from .comfyui_bridge import comfyui_poll_video
        async with httpx.AsyncClient(verify=False, timeout=60.0) as client:
            try:
                result = await comfyui_poll_video(client, base_url, task_id)
                return JSONResponse(result)
            except TimeoutError:
                return JSONResponse({"id": task_id, "status": "processing"}, status_code=202)
            except RuntimeError as e:
                raise HTTPException(502, str(e))

    @app.get("/v1/video/tasks/{task_id}/content")
    async def video_task_content(task_id: str, request: Request):
        """Download generated video content from native backends (vLLM-Omni).

        v0.3.57: authorised and scoped like polling. (It used to hand a bodiless
        GET to the JSON proxy, which rejected every authenticated caller with 400
        for a missing body 'model'.)"""
        spec, base_url = await _video_task_target(request, request.query_params.get("model", ""))
        if spec.model_type != "video_gen_native":
            raise HTTPException(400, "content endpoint only for native video backends")
        async with httpx.AsyncClient(verify=False, timeout=120.0) as client:
            r = await client.get(f"{base_url}/v1/videos/{task_id}/content", timeout=120.0)
        if r.status_code != 200:
            return JSONResponse({"id": task_id, "status": "processing"}, status_code=202)
        from .comfyui_bridge import sniff_media_type
        return Response(content=r.content, media_type=sniff_media_type(r.content, "video.mp4"))

    # -------- browser admin console (Phase D lite) ------------------------
    register_admin_routes(app, cfg)

    # -------- end-user self-service --------------------------------------

    # v0.4.2 portal foundation (portal_api.py): the two read-only views, shared by the
    # bearer endpoints below and the session-cookie portal (portal.py). Page reads touch a
    # 60 s cache and bounded ledger reads only -- never SSH, PBS or a worker.
    from . import portal_api
    PORTAL_CACHE_TTL = 60.0
    PORTAL_CACHE_MAX = 512
    app.state.portal_cache = {}
    app.state.portal_cache_max = PORTAL_CACHE_MAX
    app.state.portal_inflight = {}
    app.state.portal_rebuild_sem = asyncio.Semaphore(4)

    def _portal_cache_get(key: tuple, now: float):
        hit = app.state.portal_cache.get(key)
        if hit is not None:
            if now - hit[0] < PORTAL_CACHE_TTL:
                return hit[1]
            app.state.portal_cache.pop(key, None)
        return None

    def _portal_cache_put(key: tuple, now: float, val: dict) -> None:
        cache = app.state.portal_cache
        cache[key] = (now, val)
        if len(cache) > PORTAL_CACHE_MAX:
            expired = [k for k, (ts, _) in list(cache.items()) if now - ts >= PORTAL_CACHE_TTL]
            for k in expired:
                cache.pop(k, None)
            if len(cache) > PORTAL_CACHE_MAX:
                excess = len(cache) - PORTAL_CACHE_MAX + (PORTAL_CACHE_MAX // 4)
                for k in sorted(cache, key=lambda k: cache[k][0])[:excess]:
                    cache.pop(k, None)

    app.state.portal_cache_put = _portal_cache_put

    async def _portal_singleflight(key: tuple, build_coro_fn):
        now = time.time()
        cached = _portal_cache_get(key, now)
        if cached is not None:
            return cached
        inflight = app.state.portal_inflight
        task = inflight.get(key)
        if task is None:
            async def _run():
                async with app.state.portal_rebuild_sem:
                    now_inner = time.time()
                    cached_inner = _portal_cache_get(key, now_inner)
                    if cached_inner is not None:
                        return cached_inner
                    val = await build_coro_fn()
                    _portal_cache_put(key, time.time(), val)
                    return val

            task = asyncio.create_task(_run())

            def _cleanup(t: asyncio.Task, k: tuple = key) -> None:
                if inflight.get(k) is t:
                    inflight.pop(k, None)
                if not t.cancelled():
                    t.exception()

            task.add_done_callback(_cleanup)
            inflight[key] = task
        return await asyncio.shield(task)

    def _dedup_window_rows(local: list[tuple], mirror: list[tuple] | None, ncol: int, mine: str):
        if mirror is None:
            return [t[:ncol] for t in local], None
        have = {(t[ncol], t[ncol + 1]) for t in mirror if t[ncol + 1] is not None}
        missing = [t[:ncol] for t in local if (mine, t[ncol]) not in have]
        return [t[:ncol] for t in mirror] + missing, missing

    async def _reconcile_window_rows(local: list[tuple], ncol: int, mirror_fn, label: str):
        source, completeness = "local", "partial"
        coverage = {"local_rows": len(local), "mirror_rows": None, "local_rows_missing_from_mirror": None}
        dsn = getattr(cfg, "postgres_dsn", "")
        pg = getattr(app.state, "pg", None)
        mirror = None
        if dsn and pg is not None and pg.enabled and mirror_fn is not None:
            try:
                mirror = await asyncio.wait_for(mirror_fn(dsn), 8.0)
            except Exception as e:                       # the mirror is a convenience, never a 500
                log.warning("portal: mirror read failed for %s (%s); local ledger, partial",
                            label, str(e)[:120])
                mirror = None
        mine = pg.src_gateway if pg is not None else ""
        rows, missing = await asyncio.to_thread(_dedup_window_rows, local, mirror, ncol, mine)
        if mirror is not None and missing is not None:
            source = "mirror" if not missing else "mirror+local"
            peers = [u for u in (getattr(cfg, "peer_health_urls", None) or []) if u] or \
                ([getattr(cfg, "failover_peer_health_url", "")] if getattr(cfg, "failover_peer_health_url", "") else [])
            peer_cov = "unknown" if peers else "none"
            if missing:
                completeness = "partial"
            elif peers:
                completeness = "unknown"
            else:
                completeness = "complete"
            coverage.update(mirror_rows=len(mirror), local_rows_missing_from_mirror=len(missing),
                            peer_gateway=peer_cov)
        truncated = len(rows) >= portal_api.ROW_LIMIT
        return rows, source, completeness, coverage, truncated

    async def _usage_window_for(ctx, range_key: str = "24h", bucket: str = "hour", *,
                                since: str | int | float | None = None,
                                until: str | int | float | None = None) -> dict:
        now = time.time()
        try:
            eff_range, _bkt, since_ts, until_ts = portal_api.parse_window_bounds(
                range_key, bucket, since=since, until=until, now=now)
        except ValueError as e:
            raise HTTPException(400, str(e))
        # the projection of model names and identity namespace (scheme vs. legacy) is per
        # caller, so a cached window can never show one caller another caller's view
        is_scheme = portal_api.is_scheme_ctx(ctx)
        ns = "scheme" if is_scheme else "legacy"
        names = portal_api.caller_model_names(cfg, ctx)
        token_labels = portal_api.caller_token_labels(cfg, ctx)
        key = ("user", ctx.group, ns, ctx.user, eff_range, bucket,
               str(since) if since is not None else None,
               str(until) if until is not None else None,
               None if names is None else tuple(sorted(names)),
               tuple(sorted((token_labels or {}).items())))

        async def _build():
            db = app.state.usage_db
            local = await asyncio.to_thread(
                db.user_rows, ctx.user, ctx.group, since_ts, until_ts, portal_api.ROW_LIMIT, scheme=is_scheme
            )
            from .db import usage_read as _ur
            tok_idx = db.WINDOW_COLS.index("token_prefix")

            async def _read_mirror_user(dsn: str):
                mrows = await _ur.read_user_rows(
                    dsn, ctx.user, ctx.group, since_ts, until_ts, portal_api.ROW_LIMIT, scheme=is_scheme
                )
                return [
                    t for t in mrows
                    if str(t[tok_idx] or "").startswith("lgu_") == is_scheme
                ]

            rows, source, completeness, coverage, truncated = await _reconcile_window_rows(
                local, len(db.WINDOW_COLS),
                _read_mirror_user,
                f"{ctx.group}/{ns}:{ctx.user}",
            )
            return await asyncio.to_thread(
                lambda: portal_api.usage_window(
                    rows, db.WINDOW_COLS, range_key=eff_range, bucket=bucket, now=time.time(),
                    source=source, partial=completeness != "complete",
                    truncated=truncated, names=names, coverage=coverage,
                    completeness=completeness, since=since_ts, until=until_ts,
                    token_labels=token_labels, scheme=is_scheme,
                )
            )

        return await _portal_singleflight(key, _build)

    async def _group_usage_window_for(ctx, group: str | None = None, range_key: str = "24h",
                                      bucket: str = "hour", *,
                                      since: str | int | float | None = None,
                                      until: str | int | float | None = None) -> dict:
        if not ctx.is_owner_level:
            raise HTTPException(403, "owner or admin access required")
        target_group = (group or "").strip()
        if not ctx.is_superadmin:
            if target_group and target_group != ctx.group:
                raise HTTPException(403, "cannot view usage for another group")
            target_group = ctx.group
        else:
            if not target_group:
                target_group = ctx.group
            elif target_group != "*" and not re.match(r"^[A-Za-z0-9._-]{1,64}$", target_group):
                raise HTTPException(400, f"invalid group {target_group!r}")
        now = time.time()
        try:
            eff_range, _bkt, since_ts, until_ts = portal_api.parse_window_bounds(
                range_key, bucket, since=since, until=until, now=now)
        except ValueError as e:
            raise HTTPException(400, str(e))
        sc = getattr(app.state, "scheme_cache", None)
        sc_rev = getattr(sc, "revision", None)
        scheme_grp = portal_api.scheme_group_name(sc, cfg)
        names = portal_api.caller_model_names(cfg, ctx)
        key = ("group", target_group, eff_range, bucket,
               str(since) if since is not None else None,
               str(until) if until is not None else None,
               None if names is None else tuple(sorted(names)),
               sc_rev, scheme_grp)

        async def _build():
            db = app.state.usage_db
            from .db import usage_read as _ur
            if target_group == "*":
                local = await asyncio.to_thread(
                    db.all_groups_rows, since_ts, until_ts, portal_api.ROW_LIMIT
                )
                mirror_fn = lambda dsn: _ur.read_all_groups_rows(dsn, since_ts, until_ts, portal_api.ROW_LIMIT)
            else:
                local = await asyncio.to_thread(
                    db.group_rows, target_group, since_ts, until_ts, portal_api.ROW_LIMIT
                )
                mirror_fn = lambda dsn: _ur.read_group_rows(dsn, target_group, since_ts, until_ts, portal_api.ROW_LIMIT)
            rows, source, completeness, coverage, truncated = await _reconcile_window_rows(
                local, len(db.GROUP_WINDOW_COLS), mirror_fn, f"group:{target_group}")
            display_names = portal_api.scheme_display_names(sc)
            return await asyncio.to_thread(
                lambda: portal_api.group_usage_window(
                    rows, db.GROUP_WINDOW_COLS, group=target_group, range_key=eff_range, bucket=bucket,
                    now=time.time(), source=source, partial=completeness != "complete", truncated=truncated,
                    names=names, coverage=coverage, completeness=completeness,
                    since=since_ts, until=until_ts, display_names=display_names,
                    scheme_group=scheme_grp,
                )
            )

        return await _portal_singleflight(key, _build)

    def _status_for(ctx) -> dict:
        return portal_api.status_view(cfg, app.state.registry, ctx)

    app.state.portal_usage_window = _usage_window_for
    app.state.portal_group_usage_window = _group_usage_window_for
    app.state.portal_status = _status_for

    @app.get("/v1/status")
    async def my_status(request: Request):
        """v0.4.2: the models the caller can use and their state, from the registry
        snapshot (never a refresh). Member-safe: no hosts, job ids or other tenants."""
        ctx = verify_request_ctx(request, cfg)
        return _status_for(ctx)

    @app.get("/v1/me/slots")
    async def my_slots(request: Request):
        """B2.1: a scheme account's own concurrency slots (model, state, age); nobody else's."""
        ctx = verify_request_ctx(request, cfg)
        if not ctx.scheme:
            raise HTTPException(404, "concurrency slots apply to free-scheme accounts only")
        if app.state.slots is None:
            return {"mode": cfg.slots.mode, "slots": []}
        try:
            rows = await asyncio.wait_for(slots_store.list_slots(cfg.postgres_dsn, ctx.account_id),
                                          cfg.slots.store_seconds)
        except (slots_store.SlotStoreError, asyncio.TimeoutError):
            raise HTTPException(503, "the concurrency store is unavailable; retry shortly")
        keep = ("model", "state", "route", "request_id", "age_seconds", "uncertain_reason")
        return {"mode": cfg.slots.mode, "slots": [{k: r[k] for k in keep} for r in rows]}

    @app.get("/v1/me/usage")
    async def my_usage(request: Request, range: str | None = None, bucket: str = "hour",
                       since: str | None = None, until: str | None = None):
        """End-user usage stats: own data only, current calendar month; with ?range=
        (1h|24h|7d|30d) or ?since=/until= also a bucketed window (v0.4.2 portal foundation)."""
        ctx = verify_request_ctx(request, cfg)
        db = app.state.usage_db
        is_scheme = portal_api.is_scheme_ctx(ctx)
        # Month-start epoch (matches monthly_total's cutoff)
        import calendar
        now = time.time()
        tm = time.gmtime(now)
        month_start = calendar.timegm(
            time.struct_time((tm.tm_year, tm.tm_mon, 1, 0, 0, 0, 0, 0, 0)))
        monthly = await asyncio.to_thread(
            db.get_user_usage, ctx.user, ctx.group, month_start, scheme=is_scheme
        )
        budget = 0
        grp = cfg.groups.get(ctx.group)
        if grp:
            budget = grp.max_monthly_tokens
        used = monthly.get("prompt", 0) + monthly.get("completion", 0)
        recent = await asyncio.to_thread(
            db.get_user_recent, ctx.user, ctx.group, 20, scheme=is_scheme
        )
        # v0.4.2 (review of a5881e8, finding 2): the model is shown as the caller may name
        # it -- an alias-only token never learns the canonical name behind its alias
        names = portal_api.caller_model_names(cfg, ctx)
        for r in recent:
            r["model"] = portal_api.model_label(names, r["model"], r.pop("requested_model", None))
        out = {
            "user": ctx.user,
            "group": ctx.group,
            "current_month": {
                "prompt_tokens": monthly.get("prompt", 0),
                "completion_tokens": monthly.get("completion", 0),
                "total_tokens": used,
                "requests": monthly.get("requests", 0),
                "cached_tokens": monthly.get("cached", 0),
                "budget_limit": budget,
                "budget_used_pct": round(used / budget * 100, 2) if budget else None,
            },
            "recent_requests": recent,
        }
        if range is not None or since is not None or until is not None:
            out["window"] = await _usage_window_for(ctx, range or "24h", bucket, since=since, until=until)
        return out

    @app.get("/v1/me/usage.csv")
    async def my_usage_csv(request: Request, range: str = "24h", bucket: str = "hour",
                           since: str | None = None, until: str | None = None):
        """Download caller's own usage window as RFC 4180 CSV."""
        ctx = verify_request_ctx(request, cfg)
        win = await _usage_window_for(ctx, range, bucket, since=since, until=until)
        body = await asyncio.to_thread(portal_api.usage_csv, win)
        safe_user = re.sub(r"[^A-Za-z0-9._-]", "_", str(ctx.user))
        safe_grp = re.sub(r"[^A-Za-z0-9._-]", "_", str(ctx.group))
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={"Cache-Control": "no-store",
                     "Content-Disposition": f'attachment; filename="usage-{safe_grp}-{safe_user}-{win["range"]}.csv"'},
        )

    @app.get("/v1/admin/usage")
    async def admin_usage(request: Request, group: str | None = None, range: str = "24h",
                          bucket: str = "hour", since: str | None = None, until: str | None = None):
        """Group admin / superadmin usage analytics window."""
        ctx = verify_request_ctx(request, cfg)
        return await _group_usage_window_for(ctx, group=group, range_key=range, bucket=bucket,
                                             since=since, until=until)

    @app.get("/v1/admin/usage.csv")
    async def admin_usage_csv(request: Request, group: str | None = None, range: str = "24h",
                              bucket: str = "hour", since: str | None = None, until: str | None = None):
        """Download group or all-groups usage analytics window as RFC 4180 CSV."""
        ctx = verify_request_ctx(request, cfg)
        win = await _group_usage_window_for(ctx, group=group, range_key=range, bucket=bucket,
                                            since=since, until=until)
        body = await asyncio.to_thread(portal_api.group_usage_csv, win)
        glabel = "all-groups" if win.get("group") == "*" else re.sub(
            r"[^A-Za-z0-9._-]", "_", str(win.get("group") or ctx.group))
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={"Cache-Control": "no-store",
                     "Content-Disposition": f'attachment; filename="group-usage-{glabel}-{win["range"]}.csv"'},
        )

    # v0.4.2: the read-only browser portal (session cookie, never a bearer token in the page)
    from .portal import register_portal_routes
    register_portal_routes(app, cfg)

    return app


def run() -> None:
    parser = argparse.ArgumentParser(description="LLM gateway")
    parser.add_argument("--config", help="path to gateway config TOML")
    parser.add_argument("--log-level", default=os.environ.get("LLM_GATEWAY_LOG_LEVEL", "info"))
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    cfg = load_config(args.config)
    app = build_app(cfg)
    serve(app, cfg, log_level=args.log_level)


def bind_listen_socket(host: str, port: int, reuse_port: bool) -> socket.socket:
    """Open and bind the gateway's socket ourselves (v0.3.22); do NOT listen yet.

    SO_REUSEPORT lets a successor instance bind the same host:port while the
    current one is still serving, which is what makes a deploy a hand-over
    instead of a restart: new connections are split between the two listeners
    by the kernel, the old instance stops accepting on SIGTERM and finishes
    what it holds, and clients never see a refused connection. Every listener
    on the port must set the flag, so a legacy instance started without it
    blocks the first blue-green cutover (EADDRINUSE) — that one is a restart.

    Handover readiness: the kernel splits connections only between LISTENING
    sockets, and uvicorn calls listen() itself when it creates the server, after
    the lifespan startup (and its join gate) returned. Until v0.7.0 this function
    listened at once, so a successor received a share of new connections before
    its startup ran; they waited in its backlog (docs/HANDOVER_READINESS.md).
    """
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(fam, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if reuse_port and hasattr(socket, "SO_REUSEPORT"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind((host, port))
    sock.set_inheritable(True)
    return sock


class _DrainingServer(uvicorn.Server):
    """uvicorn.Server that flips the registry's `draining` flag on SIGTERM
    before the normal graceful shutdown (stop accepting → wait for in-flight
    requests up to timeout_graceful_shutdown → lifespan shutdown)."""

    def __init__(self, config: uvicorn.Config, app_state: Any) -> None:
        super().__init__(config)
        self._app_state = app_state

    def handle_exit(self, sig: int, frame: Any) -> None:
        reg = getattr(self._app_state, "registry", None)
        if reg is not None and not getattr(reg, "draining", False):
            reg.draining = True
            log.warning("signal %s: draining — no new connections; in-flight requests get up to %ss",
                        sig, self.config.timeout_graceful_shutdown)
        super().handle_exit(sig, frame)

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        """uvicorn's startup (lifespan, then listen); then tell llm-gateway-ctl we listen."""
        await super().startup(sockets=sockets)
        st = getattr(self._app_state, "instance_status", None)
        if self.started and st is not None:
            st.write(state="listening", listening_at=int(time.time()))


def serve(app: FastAPI, cfg: GatewayConfig, log_level: str = "info") -> None:
    """Run the ASGI server on a socket we own (blue-green hand-over, v0.3.22). The socket is
    bound now and listens after startup, the join gate included (handover readiness)."""
    sock = bind_listen_socket(cfg.bind_host, cfg.bind_port, cfg.reuse_port)
    uvicorn_kwargs: dict[str, Any] = {
        "log_level": log_level,
        "access_log": False,
        "timeout_graceful_shutdown": cfg.graceful_shutdown_seconds or None,
    }
    if cfg.tls_cert_file and cfg.tls_key_file:
        uvicorn_kwargs["ssl_certfile"] = str(cfg.tls_cert_file)
        uvicorn_kwargs["ssl_keyfile"] = str(cfg.tls_key_file)
        log.info("TLS enabled: cert=%s key=%s", cfg.tls_cert_file, cfg.tls_key_file)
    instance = os.environ.get("LLM_GATEWAY_INSTANCE", "")
    log.info("bound %s:%s reuse_port=%s instance=%r graceful=%ss handover_wait=%s; listening after startup",
             cfg.bind_host, cfg.bind_port, cfg.reuse_port, instance, cfg.graceful_shutdown_seconds,
             cfg.handover_wait)
    server = _DrainingServer(uvicorn.Config(app, **uvicorn_kwargs), app.state)
    status = InstanceStatus(cfg.instance_status_dir, instance)
    status.write(state="starting")
    app.state.instance_status = status
    app.state.join_gate = lambda: wait_to_join(cfg, app.state.priority, status,
                                               should_stop=lambda: server.should_exit)
    server.run(sockets=[sock])


if __name__ == "__main__":
    run()
