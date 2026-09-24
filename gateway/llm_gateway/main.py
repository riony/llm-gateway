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
from .metrics import Metrics, MetricsMiddleware
from .db import PgWriter, migrate as pg_migrate
from .proxy import proxy_passthrough, proxy_with_coldstart_sse
from .ssh import SSHMaster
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
    )
    app.state.registry = WorkerRegistry(cfg=cfg, ssh=app.state.ssh)
    # Usage accounting DB (v2). Lives beside the gateway config; each
    # gateway records what IT proxied. Merge at reporting time.
    # Usage DB — create directory if it doesn't exist; fall back to /tmp on read-only FS
    _usage_dir = Path.home() / ".config" / "llm-gateway"
    try:
        _usage_dir.mkdir(parents=True, exist_ok=True)
        _usage_path = _usage_dir / "usage.db"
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
    app.state.registry.pg = app.state.pg
    if cfg.token_store is not None:
        cfg.token_store.pg = app.state.pg
    # Replacement-loop coordination (started in startup, signaled in shutdown).
    app.state.replacement_stop = asyncio.Event()
    app.state.replacement_task = None
    # Whether THIS gateway was configured passive (vs runtime-promoted).
    app.state.configured_passive = cfg.passive
    app.state.failover_task = None
    app.state.config_reload_task = None
    app.state.git_sha = _git_sha()
    # Phase 0 RED/USE: request counters/histograms via pure-ASGI middleware,
    # exposed at GET /metrics (bearer-authenticated). No new dependency.
    app.state.metrics = Metrics()
    app.add_middleware(MetricsMiddleware, metrics=app.state.metrics)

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
        if await app.state.ssh.check():
            try:
                removed = await app.state.registry.reap_orphaned_submit_markers()
                if removed:
                    log.warning("startup: reaped %d orphaned submit marker(s)", removed)
            except Exception as e:
                log.warning("startup: orphan-marker sweep skipped (%s)", e)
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
        for _t in (app.state.replacement_task, app.state.failover_task,
                   app.state.config_reload_task):
            _t.add_done_callback(_on_loop_done)

    @app.on_event("shutdown")
    async def _shutdown():
        # Tell the replacement + failover loops to stop, then wait briefly.
        app.state.replacement_stop.set()
        for task in (app.state.replacement_task, app.state.failover_task,
                     app.state.config_reload_task):
            if task is None or task.done():
                # Already finished (normal exit, or DIED — the done-callback has
                # logged that). Awaiting a task that ended with an exception
                # re-raises it and would turn a dead loop into a failed shutdown.
                continue
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                await asyncio.wait_for(task, timeout=5.0)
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
        wait_idle = getattr(app.state.usage_db, "wait_idle", None)
        if wait_idle is not None:
            left = await wait_idle(10.0)
            if left:
                log.warning("shutdown: %d usage record(s) still pending after 10s — mirror may miss them", left)
        with contextlib.suppress(Exception):
            await app.state.pg.stop()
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

    # -------- health / discovery -----------------------------------------

    @app.get("/health")
    async def health():
        master = await app.state.ssh.check()
        promoted = app.state.configured_passive and not cfg.passive
        loops = {
            "replacement": _loop_status(app.state.replacement_task, app.state.replacement_stop),
            "failover": _loop_status(app.state.failover_task, app.state.replacement_stop),
            "config_reload": _loop_status(app.state.config_reload_task, app.state.replacement_stop),
        }
        # A DEAD loop (ended by exception) is degraded. 'exited' is not: the
        # failover loop returns immediately when not armed (active gateways).
        loop_dead = any(v == "dead" for v in loops.values())
        return {
            "status": "ok" if (master and not loop_dead) else "degraded",
            "ssh_master": master,
            "loops": loops,
            "role": "passive" if cfg.passive else
                    ("active-promoted" if promoted else "active"),
            "gateway_id": cfg.gateway_id,
            "version": __version__,
            "git_sha": app.state.git_sha,
            "postgres": app.state.pg.status(),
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
            "duplicates": await app.state.registry.duplicates_status(),
            # v0.3.43: operator make-before-break replacements (old jobid -> phase).
            "replacements": app.state.registry.replacements_status(),
            "process": {
                "open_fds": _fd_census(),
                # v0.3.22 blue-green: which systemd instance answered, and
                # whether it is draining (SIGTERM received, finishing in-flight
                # requests, no longer running the replacement loop).
                "instance": os.environ.get("LLM_GATEWAY_INSTANCE", ""),
                "pid": os.getpid(),
                "draining": bool(app.state.registry.draining),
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
        data = [{
            "id": s.served_name, "object": "model",
            "owned_by": "llm-gateway", "permission": [],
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
            data.append({"id": alias, "object": "model", "root": target,
                         "owned_by": owner, "permission": []})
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
        if not secret or not auth.startswith("Bearer ") or auth[7:].strip() != secret:
            raise HTTPException(401, "bad registration secret")
        d = await request.json()
        jid = str(d.get("jobid", "")); served = str(d.get("served_model_name", ""))
        if not jid or not served or d.get("state") not in ("pending", "ready", "failed", "stopped"):
            raise HTTPException(400, "jobid, served_model_name and a valid state are required")
        from .workers import WorkerInfo
        jid_short = jid.split(".")[0]
        wi = WorkerInfo(jobid=jid, model=str(d.get("model", "")), served_model_name=served,
                        host=str(d.get("host", "")), port=int(d.get("port", 0) or 0), state=d["state"],
                        started_at=str(d.get("started_at", "")), last_activity=d.get("last_activity"),
                        idle_timeout_minutes=int(d.get("idle_timeout_minutes") or 20),
                        walltime_seconds=int(d.get("walltime_seconds", 0) or 0),
                        group=str(d.get("group", "gateway-admin")),
                        reg_file=str(d.get("reg_file") or f"{jid_short}.json"))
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

        scanner = UsageScanner(
            app.state.usage_db,
            user=ctx.user, group=ctx.group,
            token_prefix=ctx.token_prefix, model=spec.served_name,
            requested_model=requested_model,
        )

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
            scanner.jobid = worker.jobid.split(".")[0]  # short jobid for usage tracking
            fwd = await app.state.registry._open_forward(spec.served_name, worker)
            return await proxy_passthrough(
                request.method, "/" + path, fwd,
                body, dict(request.headers), cfg, scanner=scanner,
                registry=app.state.registry,
            )

        # Cold path
        streaming = _looks_like_streaming(body, request.headers.get("content-type"))
        if streaming:
            if boot_group is _ROUTE_ONLY:
                raise _route_only_refusal(app, ctx.group, spec.served_name)
            return await proxy_with_coldstart_sse(
                request.method, "/" + path, spec, app.state.registry,
                body, dict(request.headers), cfg, scanner=scanner,
                group=boot_group,
            )

        # Non-streaming cold path: just block until ready, then pass through
        if boot_group is _ROUTE_ONLY:
            raise _route_only_refusal(app, ctx.group, spec.served_name)
        try:
            fwd = await app.state.registry.ensure_ready(spec, boot_group)
        except TimeoutError as e:
            raise HTTPException(504, str(e))
        except RuntimeError as e:
            # Passive secondary refused to submit. 503 lets the client retry
            # against the primary; the message names the policy.
            raise HTTPException(503, str(e))
        return await proxy_passthrough(
            request.method, "/" + path, fwd, body, dict(request.headers), cfg,
            scanner=scanner, registry=app.state.registry,
        )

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
            async with httpx.AsyncClient(verify=False, timeout=120.0) as client:
                vid = await vllm_omni_submit_video(
                    client, base_url, body.get("prompt", ""), model_name,
                    body.get("width", 832), body.get("height", 480),
                    body.get("num_frames", 33), body.get("steps"),
                )
            return JSONResponse({"id": vid, "model": model_name,
                                 "status": "processing", "created": int(time.time())})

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
        width = body.get("width", 768)
        height = body.get("height", 512)
        num_frames = body.get("num_frames", 97)
        steps = body.get("steps", 30)
        image_b64 = body.get("image_b64", None)  # optional: base64-encoded image for I2V

        from .comfyui_bridge import comfyui_submit_video
        async with httpx.AsyncClient(verify=False, timeout=60.0) as client:
            prompt_id = await comfyui_submit_video(
                client, base_url, prompt_text, model_name,
                width, height, num_frames, steps,
                image_b64=image_b64,
            )
        return JSONResponse({
            "id": prompt_id,
            "model": model_name,
            "status": "processing",
            "created": int(time.time()),
        })

    @app.get("/v1/video/tasks/{task_id}")
    async def video_task_status(task_id: str, request: Request):
        """Poll video generation job status. Returns result when complete."""
        model_name = request.query_params.get("model", "ltx-video")
        spec = cfg.models.get(model_name)
        if not spec:
            raise HTTPException(404, f"model '{model_name}' not found")

        # Native vLLM-Omni: bridge poll checks status + fetches content bytes.
        if spec.model_type == "video_gen_native":
            from .vllm_omni_bridge import vllm_omni_poll_video
            # Video poll: no ctx available yet (auth is optional for polling).
            # Pass group=None to match any ready worker — the video job is
            # already running on whichever worker submitted it.
            worker = await app.state.registry.find_ready(spec.served_name)
            if not worker:
                raise HTTPException(503, "no ready worker — video job may have completed and worker idled out")
            fwd = await app.state.registry._open_forward(spec.served_name, worker)
            base_url = f"http://localhost:{fwd.local_port}"
            async with httpx.AsyncClient(verify=False, timeout=120.0) as client:
                result = await vllm_omni_poll_video(client, base_url, task_id)
            if result.get("status") == "processing":
                return JSONResponse(result, status_code=202)
            return JSONResponse(result)

        # ComfyUI path — poll /history endpoint

        ctx = verify_request_ctx(request, cfg)
        spec2, _ = _resolve_model(cfg, ctx, model_name) if model_name else (None, None)
        if spec2 is not None:
            spec = spec2
        _shared = cfg.shared_worker_groups(ctx.group)
        worker = await app.state.registry.find_ready(spec.served_name, ctx.group,
                                                     shared=_shared)
        if not worker:
            raise HTTPException(503, "no ready worker — video job may have completed and worker idled out")

        fwd = await app.state.registry._open_forward(spec.served_name, worker)
        base_url = f"http://localhost:{fwd.local_port}"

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
        """Download generated video content from native backends (vLLM-Omni)."""
        model_name = request.query_params.get("model", "")
        spec = cfg.models.get(model_name)
        if not spec:
            raise HTTPException(404, f"model '{model_name}' not found")
        if spec.model_type != "video_gen_native":
            raise HTTPException(400, "content endpoint only for native video backends")
        return await _handle(request, f"v1/videos/{task_id}/content")

    # -------- browser admin console (Phase D lite) ------------------------
    register_admin_routes(app, cfg)

    # -------- end-user self-service --------------------------------------

    @app.get("/v1/me/usage")
    async def my_usage(request: Request):
        """End-user usage stats — own data only, current calendar month."""
        ctx = verify_request_ctx(request, cfg)
        db = app.state.usage_db
        # Month-start epoch (matches monthly_total's cutoff)
        import calendar
        now = time.time()
        tm = time.gmtime(now)
        month_start = calendar.timegm(
            time.struct_time((tm.tm_year, tm.tm_mon, 1, 0, 0, 0, 0, 0, 0)))
        monthly = db.get_user_usage(ctx.user, ctx.group, since_epoch=month_start)
        budget = 0
        grp = cfg.groups.get(ctx.group)
        if grp:
            budget = grp.max_monthly_tokens
        used = monthly.get("prompt", 0) + monthly.get("completion", 0)
        recent = db.get_user_recent(ctx.user, ctx.group, limit=20)
        return {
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


def bind_listen_socket(host: str, port: int, reuse_port: bool, backlog: int = 2048) -> socket.socket:
    """Open the gateway's listening socket ourselves (v0.3.22).

    SO_REUSEPORT lets a successor instance bind the same host:port while the
    current one is still serving, which is what makes a deploy a hand-over
    instead of a restart: new connections are split between the two listeners
    by the kernel, the old instance stops accepting on SIGTERM and finishes
    what it holds, and clients never see a refused connection. Every listener
    on the port must set the flag, so a legacy instance started without it
    blocks the first blue-green cutover (EADDRINUSE) — that one is a restart.
    """
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(fam, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if reuse_port and hasattr(socket, "SO_REUSEPORT"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind((host, port))
    sock.listen(backlog)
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


def serve(app: FastAPI, cfg: GatewayConfig, log_level: str = "info") -> None:
    """Run the ASGI server on a socket we own (blue-green hand-over, v0.3.22)."""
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
    log.info("listening on %s:%s reuse_port=%s instance=%r graceful=%ss",
             cfg.bind_host, cfg.bind_port, cfg.reuse_port,
             os.environ.get("LLM_GATEWAY_INSTANCE", ""), cfg.graceful_shutdown_seconds)
    server = _DrainingServer(uvicorn.Config(app, **uvicorn_kwargs), app.state)
    server.run(sockets=[sock])


if __name__ == "__main__":
    run()
