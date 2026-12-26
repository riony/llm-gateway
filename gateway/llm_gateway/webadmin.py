"""Browser admin console — token management + usage reporting (Phase D lite).

Served by the gateway itself so demos need no extra process:

    GET  /admin                     the single-page console (no auth; the page
                                    asks for a token and sends it per-request)
    GET  /v1/admin/overview         tokens + usage rollup + group budgets
    POST /v1/admin/tokens           issue  {user, label?, role?, group?}
    POST /v1/admin/tokens/revoke    revoke {prefix} | {user}

Authorization model (mirrors docs/EXTENSION_PLAN.md §delegation):

  * role "owner" of the default admin group (cfg.default_group, normally
    gateway-admin) → superadmin: sees every group, may issue into any group.
  * role "owner" of any other group → scoped: sees and manages only tokens
    and usage rows of their own group; issued tokens are forced into it.
  * role "dev" (inline plaintext token) → superadmin (dev convenience).
  * everyone else → 403.

The plaintext of an issued token appears exactly once, in the issue
response — same contract as the gateway-admin CLI.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .auth import AuthCtx, verify_request_ctx
from .job_control import ControlUnavailable
from .config import GatewayConfig

log = logging.getLogger("llm_gateway.webadmin")

_SINCE_RE = re.compile(r"^(\d+)([hd])$")
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _since_epoch(since: str | None) -> int:
    """'24h' / '7d' / '30d' → epoch cutoff; 'all'/None → 0."""
    if not since or since == "all":
        return 0
    m = _SINCE_RE.match(since)
    if not m:
        raise HTTPException(400, f"bad since={since!r} (use e.g. 24h, 7d, all)")
    n, unit = int(m.group(1)), m.group(2)
    return int(time.time()) - n * (3600 if unit == "h" else 86400)


def _require_admin(request: Request, cfg: GatewayConfig) -> tuple[AuthCtx, bool]:
    """Returns (ctx, is_superadmin). 403 unless owner, admin, or dev."""
    ctx = verify_request_ctx(request, cfg)
    if not ctx.is_owner_level:
        raise HTTPException(403, "owner or admin access required")
    return ctx, ctx.is_superadmin


def _require_serving_unlocked(cfg: GatewayConfig, group: str, superadmin: bool) -> None:
    """A group marked `[group] serving_locked = true` has its serving policy, model
    overrides and HF token managed by the centre: only the superadmin may write them."""
    g = cfg.groups.get(group)
    if g is not None and g.serving_locked and not superadmin:
        raise HTTPException(403, f"serving settings for group {group} are managed by the centre "
                                 "(serving_locked); ask the gateway administrator")


async def _require_worker_access(app, ctx: AuthCtx, superadmin: bool, jid_short: str) -> None:
    """v0.3.44: a non-superadmin may act on or read a worker only if it belongs to their
    group. Live workers: the registry. Finished ones: job_history. Unknown: 404, since
    an unverifiable id could be another group's job. Runs BEFORE any SSH."""
    if superadmin:
        return
    cache = await app.state.registry.refresh(force=True)
    groups = {w.group for w in cache.values() if w.jobid.split(".")[0] == jid_short}
    if not groups:
        db = getattr(app.state, "usage_db", None)
        hist = db.job_group(jid_short) if db is not None else None
        if hist:
            groups = {hist}
    if not groups:
        raise HTTPException(404, "worker not found in registry or job history — cannot verify group ownership")
    if ctx.group not in groups:
        raise HTTPException(403, "worker does not belong to your group")
    # v0.4.0 (review of 725fbdc): with identities involved, PBS decides ownership.
    reg = app.state.registry
    targets = [w for w in cache.values() if w.jobid.split(".")[0] == jid_short]
    if reg.identity_context(ctx.group, targets):
        if await reg.authoritative_group(jid_short) != ctx.group:
            raise HTTPException(403, "PBS does not confirm this job belongs to your group")


def _model_toml_info(spec) -> dict:
    """Read backend/model info from a ModelSpec's TOML file."""
    import tomllib
    try:
        raw = tomllib.loads(spec.toml_path.read_text())
    except Exception:
        return {}
    m = raw.get("model", {})
    b = raw.get("backend", {})
    ba = raw.get("backend_args", {})
    pbs = raw.get("pbs", {})
    return {
        "name": m.get("name", spec.name),
        "display_name": m.get("display_name", ""),
        "served_name": spec.served_name,
        "backend": b.get("name", "unknown"),
        "container": b.get("container", ""),
        "dtype": m.get("dtype", ""),
        "parameters_b": m.get("parameters_b", 0),
        "hf_repo": m.get("hf_repo", ""),
        "gpus_per_node": pbs.get("gpus_per_node", 1),
        "tensor_parallel_size": ba.get("tensor_parallel_size", 1),
        "max_model_len": ba.get("max_model_len", 0),
        "gpu_memory_utilization": ba.get("gpu_memory_utilization", 0),
        "kv_cache_dtype": ba.get("kv_cache_dtype"),
        "available_backends": _available_backends_for(b.get("name", "sglang")),
    }


def _available_backends_for(backend_name: str) -> list[str]:
    """Return available backend alternatives for a given backend."""
    backends = [backend_name]
    if backend_name == "sglang":
        backends.append("vllm")
    elif backend_name == "vllm":
        backends.append("sglang")
    return backends


def _require_primary(request: Request, cfg: GatewayConfig) -> None:
    """Reject write operations on a passive (standby) gateway.

    The HA sync timer pulls tokens.json + groups/ from the primary every 60s,
    so any writes on the standby are self-erasing. Write APIs must only work
    on the primary (or a promoted standby).
    """
    if cfg.passive:
        raise HTTPException(409,
            "this gateway is a passive standby — writes are not allowed. "
            "Perform group/token/override operations on the primary gateway.")


def register_admin_routes(app: FastAPI, cfg: GatewayConfig) -> None:

    @app.get("/admin")
    async def admin_page() -> HTMLResponse:
        return HTMLResponse(_get_page())

    @app.get("/v1/admin/policies")
    async def policies(request: Request):
        """Worker Policy Registry — all configured group × model policies.

        Returns each policy with its current active worker status (if any).
        Non-superadmins see only their own group's policies.
        """
        ctx, superadmin = _require_admin(request, cfg)
        scope_group = None if superadmin else ctx.group

        # Get live workers from registry
        cache = await app.state.registry.refresh(force=True)

        policies = []
        for gname, gspec in sorted(cfg.groups.items()):
            if scope_group and gname != scope_group:
                continue
            for served in gspec.models:
                spec = cfg.models.get(served)
                # Find active worker(s) for this group + model
                active = [
                    w for w in cache.values()
                    if w.served_model_name == served and w.state == "ready"
                    and w.group == gname and w.host and w.host != "pending"
                ]
                active.sort(key=lambda w: w.started_at, reverse=True)
                worker = active[0] if active else None

                # Get model TOML info
                model_info = _model_toml_info(spec) if spec else {}

                # Apply group overrides
                overrides = gspec.model_overrides.get(served, {})
                gpu_util = overrides.get("gpu_memory_utilization",
                                         model_info.get("gpu_memory_utilization", 0))
                max_len = overrides.get("max_model_len",
                                        model_info.get("max_model_len", 0))

                policies.append({
                    "group": gname,
                    "pbs_project": gspec.pbs_project,
                    "model": served,
                    "perpetual": served in gspec.perpetual,
                    "idle_timeout_minutes": gspec.idle_timeout_minutes,
                    "walltime": gspec.walltime or "",
                    "placement": gspec.placement,
                    "gpu_memory_utilization": gpu_util,
                    "max_model_len": max_len,
                    "parameters_b": model_info.get("parameters_b", 0),
                    "dtype": model_info.get("dtype", ""),
                    "backend": model_info.get("backend", "unknown"),
                    "gpus_per_node": model_info.get("gpus_per_node", 1),
                    "has_active_worker": worker is not None,
                    "active_worker": {
                        "jobid": worker.jobid,
                        "host": worker.host,
                        "started_at": worker.started_at,
                        "state": worker.state,
                    } if worker else None,
                })

        return {
            "viewer": {"user": ctx.user, "group": ctx.group,
                       "role": ctx.role, "superadmin": superadmin},
            "policies": policies,
            "total": len(policies),
        }

    @app.get("/v1/admin/jobs")
    async def job_history(request: Request, group: str = "", model: str = "",
                          state: str = "", limit: int = 100):
        """Job history — lifecycle events for all workers.

        Non-superadmins see only their own group's jobs.
        Filters: group, model, state (submitted/ready/stopped/crashed).
        """
        ctx, superadmin = _require_admin(request, cfg)
        scope_group = None if superadmin else ctx.group
        # Non-superadmin can't override their group filter
        if scope_group:
            group = scope_group

        jobs = app.state.usage_db.get_job_history(
            group=group or None,
            model=model or None,
            state=state or None,
            limit=min(limit, 500),
        )
        return {
            "viewer": {"user": ctx.user, "group": ctx.group,
                       "role": ctx.role, "superadmin": superadmin},
            "jobs": jobs,
            "total": len(jobs),
        }

    @app.get("/v1/admin/overview")
    async def overview(request: Request, since: str = "7d", by: str = "user_model"):
        ctx, superadmin = _require_admin(request, cfg)
        if by not in ("user", "model", "day", "user_model"):
            raise HTTPException(400, f"bad by={by!r}")
        scope_group = None if superadmin else ctx.group
        cutoff = _since_epoch(since)

        usage = app.state.usage_db.report(
            group=scope_group, since_epoch=cutoff, by=by)

        tokens = []
        if cfg.token_store:
            for r in cfg.token_store.list_all():
                if scope_group and r.group != scope_group:
                    continue
                tokens.append({
                    "user": r.user, "label": r.label, "prefix": r.prefix,
                    "group": r.group, "role": r.role,
                    "created_at": r.created_at, "revoked_at": r.revoked_at,
                })

        groups = []
        for name, g in sorted(cfg.groups.items()):
            if scope_group and name != scope_group:
                continue
            used = app.state.usage_db.monthly_total(name)
            groups.append({
                "name": name, "pbs_project": g.pbs_project, "queue": g.queue,
                "models": list(g.models),
                "monthly_tokens_used": used,
                "monthly_token_budget": g.max_monthly_tokens,  # 0 = unlimited
                "serving": {
                    "idle_timeout_minutes": g.idle_timeout_minutes,
                    "walltime": g.walltime,          # "" = model TOML default
                    "walltime_ceiling": cfg.allowed_queues[g.queue]["max_walltime"],
                    "perpetual": list(g.perpetual),
                    "placement": g.placement,
                },
            })

        return {
            "viewer": {"user": ctx.user, "group": ctx.group,
                       "role": ctx.role, "superadmin": superadmin},
            "groups": groups, "tokens": tokens, "usage": usage,
            "since": since, "by": by,
        }

    @app.get("/v1/admin/benchmarks")
    async def benchmarks(request: Request):
        """Benchmark sweep state — CP2 (PLAN_MLOPS_DASHBOARD.md).

        Read-only, superadmin-scoped (owners/admins see only their group).
        Serves the CP0.2-synced sweep-state.json snapshot from the cluster
        working copy (`<llm_gateway_home>/docs/benchmarks/sweep-state.json`),
        which lands at task-end cadence — so this is COMPLETED-TASK history
        only. Live %/ETA lives on the workstation CP1 board (reads local logs);
        per REV 3 constraint 3, this route uses cached data (force=False), no
        cluster refresh on the benchmarks read path.
        """
        ctx, superadmin = _require_admin(request, cfg)
        scope_group = None if superadmin else ctx.group
        state_path = Path(cfg.cluster_llm_gateway_home) \
            / "docs" / "benchmarks" / "sweep-state.json"
        try:
            raw = json.loads(state_path.read_text())
        except (OSError, json.JSONDecodeError):
            raw = {}
        models = (raw.get("models") or {})
        # scope: non-superadmin sees only their group's served models
        if scope_group is not None:
            gspec = cfg.groups.get(scope_group)
            allowed = set(gspec.models) if gspec else set()
            models = {m: v for m, v in models.items() if m in allowed}
        return {
            "viewer": {"user": ctx.user, "group": ctx.group,
                       "role": ctx.role, "superadmin": superadmin},
            "models": models,
            "note": ("completed-task history from the CP0.2-synced snapshot "
                     "(task-end cadence); live %/ETA is on the workstation board"),
        }

    @app.get("/v1/admin/priority")
    async def priority_view(request: Request):
        """v0.3.64 request priority (read-only): the mode, scope, settings and accounting,
        the caller's own standing (computed with the caller's CURRENT token: role,
        superadmin, permanent eligibility), and each tracked (group, user, model) with
        its decayed score, requests in flight and level, highest first. Identity is
        (group, user): superadmins see every group and the permanent lists; a group
        admin sees only their own group."""
        ctx, superadmin = _require_admin(request, cfg)
        tr = app.state.priority
        who = dict(user=ctx.user, role=ctx.role, group=ctx.group,
                   superadmin=ctx.is_superadmin, token_prefix=ctx.token_prefix)
        basis = tr.basis(ctx.user, ctx.role, superadmin=ctx.is_superadmin,
                         token_prefix=ctx.token_prefix)
        own = sorted({r["model"] for r in tr.table(group=ctx.group) if r["user"] == ctx.user})
        models = []
        for m in own:
            d = tr.decide(model=m, **who)
            models.append({"model": m, "score": d.score, "inflight": d.inflight, "priority": d.priority})
        return {
            "status": tr.status(),
            "caller": {
                "user": ctx.user, "group": ctx.group, "role": ctx.role, "superadmin": ctx.is_superadmin,
                "scored": tr.scored(ctx.group), "basis": basis,
                # a listed name only counts on a superadmin token (or a listed token prefix)
                "permanent_listed_not_eligible": ctx.user in tr.settings.permanent_users
                                                 and basis != "permanent",
                "base_priority": tr.level(basis, 0),
                "models": models,
            },
            "permanent_users": list(tr.settings.permanent_users) if superadmin else None,
            "permanent_tokens": list(tr.settings.permanent_tokens) if superadmin else None,
            "users": tr.table(group=None if superadmin else ctx.group),
        }

    @app.get("/v1/admin/capacity")
    async def admission_preflight(request: Request, model: str, group: str | None = None):
        """v0.3.59 read-only admission preflight: would a cold boot of `model` for `group`
        (default: the caller's) be admitted NOW, and why -- the job shape (cohost: max
        GPUs, summed cores and memory), the project's GPU cap and use, the node
        constraints and the suitable nodes, the per-model ceiling, and where each fact
        came from and when. It is the verdict the submit path uses (admission_verdict):
        allowed, refused or unknown. Unknown = a read failed, returned nothing, did not
        parse or is stale -- never a refusal, never verified capacity; a submit on an
        unknown verdict goes ahead and is counted.

        Reads only (qstat -Bf, qstat -f -F json, pbsnodes -a -F json, the registry). It
        never submits, cancels or changes a job, and never touches the admission
        counters. Group admins: their own group; superadmins: any group."""
        ctx, superadmin = _require_admin(request, cfg)
        gname = group or ctx.group
        if gname and not _NAME_RE.match(gname):
            raise HTTPException(400, "bad group name")
        if not superadmin and gname != ctx.group:
            raise HTTPException(403, "group admins may preflight only their own group")
        grp = cfg.groups.get(gname) if gname else None
        if gname and grp is None:
            raise HTTPException(404, f"unknown group {gname!r}")
        name = model
        if grp is not None and (grp.aliases or {}).get(model):
            name = grp.aliases[model]                    # one hop, as the request path
        spec = cfg.models.get(name)
        if spec is None:
            raise HTTPException(404, f"unknown model: {model}")
        served = spec.served_name
        in_models = grp is not None and served in grp.models
        route_only = grp is not None and served in (getattr(grp, "routed_models", ()) or ())
        if grp is not None and not superadmin and not in_models and not route_only:
            raise HTTPException(404, f"unknown model: {model}")          # as the request path
        reg = app.state.registry
        mode = str(getattr(cfg, "admission_control", "warn") or "warn")
        base = {"requested_model": model, "model": served, "requested_group": gname, "mode": mode,
                "unknown_policy": reg.ADMISSION_UNKNOWN_POLICY, "unknown_backstop": reg.unknown_backstop(),
                "read_only": True, "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

        def refused_route_only(group_name):
            return {**base, "boot_group": group_name, "boot_path": "none (route-only)", "decision": "refused",
                    "checks": [{"check": "route_only", "result": "refused",
                                "detail": f"{served} is route-only for group {group_name}: it rides a consented "
                                          f"provider's worker and is never cold-booted on this group's project"}],
                    "facts": None, "sources": {}, "a_submit_now_would": "not be attempted (route-only)"}

        if route_only:
            return refused_route_only(gname)
        if grp is not None and not in_models and gname != ctx.group:
            # v0.3.61: a superadmin asked about ANOTHER group that neither serves nor routes
            # the model. That group's requests are refused (404) at the group gate, so answer
            # for that group -- not with the default-group boot only a superadmin's own
            # request would make (live preflight 2026-09-29: "qwen3-4b for lab-a" read
            # "allowed" for a submit no lab-a request can cause).
            return {**base, "boot_group": None, "boot_path": "none (not available to this group)",
                    "decision": "refused", "opted_out": reg.admission_opted_out(grp),
                    "checks": [{"check": "not_served", "result": "refused",
                                "detail": f"group {gname} neither serves nor routes {served}: a request from a "
                                          f"{gname} token is refused (404) at the group gate and nothing is "
                                          f"submitted. Omit group= to see a superadmin's own boot (default group)"}],
                    "facts": None, "sources": {}, "a_submit_now_would": f"not be attempted (404 for group {gname})"}
        # The group the submit is actually made for: the request path's boot group, or --
        # when that group does not serve the model -- the default group, by the SAME rule
        # _submit_inner applies (v0.3.59 review: the preflight evaluated the model TOML's
        # project while the submit used the default group's).
        requested = grp if in_models else None
        eff = reg.submit_group(requested)
        if eff is not None and served in (getattr(eff, "routed_models", ()) or ()):
            return refused_route_only(eff.name)      # _submit_inner refuses this too
        v = await reg.admission_verdict(spec, eff, reason="request", read_only=True)
        opted_out = reg.admission_opted_out(eff)
        if mode == "off":
            would = "submit (admission off)"
        elif v["decision"] == "allowed":
            would = "submit"
        elif v["decision"] == "unknown":
            would = f"submit, counted as unknown (not a refusal; backstop: {reg.unknown_backstop()})"
        elif mode == "enforce" and opted_out:
            would = f"submit, logged as would-refuse (group {eff.name} is opted out of enforcement)"
        else:
            would = "be refused" if mode == "enforce" else "submit, logged as would-refuse (warn mode)"
        path = ("group" if requested is not None else
                f"default group {eff.name} (group {gname} does not serve {served})" if eff is not None else
                "model TOML defaults (no default group)")
        return {**base, "boot_group": getattr(eff, "name", None), "boot_path": path, "opted_out": opted_out,
                "decision": v["decision"], "checks": v["checks"], "facts": v["facts"], "sources": v["sources"],
                "a_submit_now_would": would}

    @app.get("/v1/admin/workers/{jobid}/pbs-stats")
    async def pbs_stats(request: Request, jobid: str):
        """On-demand PBS stats for a worker. Uses qstat -f for running jobs,
        qstat -xf for finished jobs (qstat -f returns nothing for completed jobs).
        Admin-only, read-only, 10s SSH timeout.
        """
        import shlex
        ctx, superadmin = _require_admin(request, cfg)
        # Validate jobid (digits only, prevent injection)
        if not re.match(r"^\d{1,10}$", jobid):
            raise HTTPException(400, "jobid must be numeric")
        await _require_worker_access(app, ctx, superadmin, jobid)

        ssh = app.state.registry.ssh
        # Try running job first (qstat -f), fall back to finished (qstat -xf)
        cmd = (
            f"source /etc/profile.d/pbs.sh 2>/dev/null; "
            f"/opt/pbs/bin/qstat -f {jobid} 2>/dev/null || "
            f"/opt/pbs/bin/qstat -xf {jobid} 2>/dev/null"
        )
        rc, out, err = await ssh.exec_remote(
            ["bash", "-lc", cmd], timeout=10.0,
        )
        if rc != 0 or not out.strip():
            raise HTTPException(404, f"no PBS info for job {jobid} (rc={rc})")

        # Parse key fields from qstat output
        stats = {"jobid": jobid, "raw": out[-2000:]}  # cap raw output
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("job_state"):
                stats["state"] = line.split("=", 1)[1].strip()
            elif line.startswith("resources_used.walltime"):
                stats["walltime_used"] = line.split("=", 1)[1].strip()
            elif line.startswith("resources_used.mem"):
                stats["mem_used"] = line.split("=", 1)[1].strip()
            elif line.startswith("resources_used.ncpus"):
                stats["ncpus"] = line.split("=", 1)[1].strip()
            elif line.startswith("exec_host"):
                stats["exec_host"] = line.split("=", 1)[1].strip()
            elif line.startswith("Job_Name"):
                stats["job_name"] = line.split("=", 1)[1].strip()
            elif line.startswith("Exit_status"):
                stats["exit_status"] = int(line.split("=", 1)[1].strip())
        return stats

    @app.post("/v1/admin/workers/{jobid}/replace")
    async def replace_worker(request: Request, jobid: str, drain_timeout_seconds: int | None = None, verify_only: bool = False):
        """v0.3.43: make-before-break reboot of a READY worker. Submits a successor
        (reason=replacement, exempt from the per-model ceiling), waits for it to be
        ready (and, for opted-in groups, verified and manually approved), moves new
        traffic to it, drains the predecessor's in-flight requests
        (bounded by drain_timeout_seconds, default graceful_shutdown_seconds) and
        only then qdels it. Safe to call from a session served by that very worker:
        the caller's stream finishes on the old forward, its next request lands on
        the successor. Returns 202 with the successor jobid; poll the GET for phase.
        Owners may replace only their own group's workers; superadmin any."""
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        jid_short = jobid.split(".")[0]
        if not re.match(r"^\d{1,10}$", jid_short):
            raise HTTPException(400, "jobid must be numeric")
        await _require_worker_access(app, ctx, superadmin, jid_short)
        if drain_timeout_seconds is not None and not (0 <= drain_timeout_seconds <= 86400):
            raise HTTPException(400, "drain_timeout_seconds must be 0..86400")
        try:
            st = (await app.state.registry.replace_worker(jid_short, drain_timeout_seconds, verify_only=True)
                  if verify_only else await app.state.registry.replace_worker(jid_short, drain_timeout_seconds))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except LookupError as e:
            raise HTTPException(404, str(e))
        except ControlUnavailable:
            raise
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        log.info("webadmin: %s started replacement of %s -> %s (%s)", ctx.user, jid_short, st.get("new"), st.get("served"))
        return JSONResponse(status_code=202, content=st)

    @app.get("/v1/admin/workers/{jobid}/replace")
    async def replace_status(request: Request, jobid: str):
        """Progress and verification report for a replacement; approval is a separate POST."""
        ctx, superadmin = _require_admin(request, cfg)
        jid_short = jobid.split(".")[0]
        st = app.state.registry.replacements_status().get(jid_short)
        if st is None:
            raise HTTPException(404, f"no replacement recorded for {jid_short} on this gateway")
        if not superadmin and st.get("group") != ctx.group:
            raise HTTPException(403, "worker does not belong to your group")
        return st

    @app.post("/v1/admin/workers/{jobid}/verification/{decision}")
    async def verification_decision(request: Request, jobid: str, decision: str):
        """Sign off or reject one exact report. No bypass of a failed/expired check."""
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        if decision not in ("approve", "reject") or not re.fullmatch(r"[0-9]{1,10}", jobid):
            raise HTTPException(400, "numeric job id and approve/reject required")
        st = app.state.registry.replacements_status().get(jobid)
        if st is None:
            raise HTTPException(404, "replacement not found on this gateway")
        if not superadmin and st.get("group") != ctx.group:
            raise HTTPException(403, "worker does not belong to your group")
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "valid JSON required")
        if not isinstance(body, dict) or set(body) != {"operation", "report_id"} or not all(isinstance(v, str) for v in body.values()):
            raise HTTPException(400, "operation and report_id are required")
        try:
            return await app.state.registry.approve_verification(
                jobid, body["operation"], body["report_id"],
                f"{ctx.group}/{ctx.user}", reject=decision == "reject")
        except ControlUnavailable:
            raise
        except (RuntimeError, KeyError, ValueError) as e:
            raise HTTPException(409, str(e))

    @app.post("/v1/admin/workers/{jobid}/retire")
    async def retire_worker(request: Request, jobid: str, drain_timeout_seconds: int | None = None):
        """v0.5.3: finish a replacement that FAILED AT RETIRING, with its existing successor.
        The successor must be ready; the predecessor (excluded from routing since the
        failure) is drained here and at the peers, then cancelled with a confirmed qdel; a
        job PBS already ended counts as stopped. Never boots anything. Returns 202; poll
        GET /v1/admin/workers/{jobid}/replace for the phase. 404 when there is nothing to
        finish (use replace), 409 when refused (successor not ready, operation running).
        Owners may retire only their own group's workers; superadmin any."""
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        jid_short = jobid.split(".")[0]
        if not re.match(r"^\d{1,10}$", jid_short):
            raise HTTPException(400, "jobid must be numeric")
        await _require_worker_access(app, ctx, superadmin, jid_short)
        if drain_timeout_seconds is not None and not (0 <= drain_timeout_seconds <= 86400):
            raise HTTPException(400, "drain_timeout_seconds must be 0..86400")
        try:
            st = await app.state.registry.retire_predecessor(jid_short, drain_timeout_seconds)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except LookupError as e:
            raise HTTPException(404, str(e))
        except ControlUnavailable:
            raise
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        log.info("webadmin: %s started retirement of %s (successor %s)", ctx.user, jid_short, st.get("new"))
        return JSONResponse(status_code=202, content=st)

    @app.get("/v1/admin/workers/{jobid}/logs")
    async def worker_logs(request: Request, jobid: str, lines: int = 200):
        """Fetch the last N lines of a worker's SGLang log from the head node.
        Primary source: ~/worker_{jobid}.vllm.log (live during run, persists after exit).
        Fallback: ~/sglang_{jobid}.log (if sglang backend overrides VLLM_LOG).
        Returns plain text for easy reading.
        """
        ctx, superadmin = _require_admin(request, cfg)
        if not re.match(r"^\d{1,10}$", jobid):
            raise HTTPException(400, "jobid must be numeric")
        await _require_worker_access(app, ctx, superadmin, jobid)
        lines = max(1, min(lines, 2000))

        ssh = app.state.registry.ssh
        # Try .vllm.log first, then sglang .log
        cmd = (
            f"tail -n {lines} ~/worker_{jobid}.vllm.log 2>/dev/null || "
            f"tail -n {lines} ~/sglang_{jobid}.log 2>/dev/null || "
            f"echo '__NO_LOG_FOUND__'"
        )
        rc, out, err = await ssh.exec_remote(
            ["bash", "-lc", cmd], timeout=10.0,
        )
        if "__NO_LOG_FOUND__" in out:
            raise HTTPException(404, f"no log file found for job {jobid} on head node")
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse(out, media_type="text/plain")

    @app.post("/v1/admin/serving")
    async def update_serving(request: Request):
        """Owner-editable serving policy: idle timeout, walltime override,
        perpetual model list, and placement (cohost vs separate jobs).
        Persists to the group's TOML [serving] section and hot-reloads, so
        the NEXT worker boot picks it up (running jobs keep the settings
        they were submitted with)."""
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        body = await request.json()
        group = str(body.get("group", "")).strip() or ctx.group
        if not superadmin and group != ctx.group:
            raise HTTPException(403, f"owners may only edit their own group ({ctx.group})")
        _require_serving_unlocked(cfg, group, superadmin)
        serving = {k: body[k] for k in
                   ("idle_timeout_minutes", "walltime", "perpetual", "placement",
                    "models", "aliases", "shared_with", "shares_workers_with",
                    "queue_overrides", "walltime_overrides")
                   if k in body}
        from .config import update_group_serving, perpetual_coupling_warnings
        old = cfg.groups.get(group)
        warnings = perpetual_coupling_warnings(old, serving) if old else []
        try:
            g = update_group_serving(cfg, group, serving)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e))
        log.info("webadmin: %s updated serving for group=%s: %s", ctx.user, group, serving)
        for w in warnings:
            log.warning("webadmin: perpetual-coupling warning (group=%s): %s", group, w)
        return {"group": g.name, "warnings": warnings, "serving": {
            "idle_timeout_minutes": g.idle_timeout_minutes,
            "walltime": g.walltime, "perpetual": list(g.perpetual),
            "placement": g.placement, "models": list(g.models),
            "aliases": g.aliases,
            "shared_with": list(g.shared_with),
            "shares_workers_with": list(g.shares_workers_with),
            "queue_overrides": dict(g.queue_overrides),
            "walltime_overrides": dict(g.walltime_overrides)}}

    @app.post("/v1/admin/tokens")
    async def issue_token(request: Request):
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        if not cfg.token_store:
            raise HTTPException(503, "no token store configured")
        body = await request.json()
        user = str(body.get("user", "")).strip()
        label = str(body.get("label", "")).strip() or None
        role = str(body.get("role", "member")).strip()
        group = str(body.get("group", "")).strip() or ctx.group
        raw_allowed = body.get("allowed_models")
        allowed_models = ([str(m).strip() for m in raw_allowed if str(m).strip()]
                          if isinstance(raw_allowed, list) else [])
        if not _NAME_RE.match(user):
            raise HTTPException(400, "user must be 1-64 chars of [A-Za-z0-9._-]")
        if label and not _NAME_RE.match(label):
            raise HTTPException(400, "label must be 1-64 chars of [A-Za-z0-9._-]")
        if role not in ("member", "admin", "owner"):
            raise HTTPException(400, "role must be member, admin, or owner")
        # Delegation matrix: check the issuer can mint this role
        if not ctx.can_issue_role(role):
            raise HTTPException(403, f"your role ({ctx.role}) cannot issue role={role}")
        if not superadmin and group != ctx.group:
            raise HTTPException(403, f"owners may only issue into their own group ({ctx.group})")
        if group not in cfg.groups and group != cfg.default_group:
            raise HTTPException(400, f"unknown group {group!r}")
        # v0.3.47: token mutations wait on a cross-process file lock; never on the event loop.
        token, rec = await asyncio.to_thread(cfg.token_store.issue, user, label, group=group, role=role,
                                             allowed_models=allowed_models, actor=ctx.user)
        log.info("webadmin: %s issued token for user=%s group=%s role=%s",
                 ctx.user, user, group, role)
        return {"token": token,   # plaintext — shown once, never stored
                "user": rec.user, "prefix": rec.prefix,
                "group": rec.group, "role": rec.role,
                "allowed_models": rec.allowed_models}

    @app.post("/v1/admin/tokens/revoke")
    async def revoke_token(request: Request):
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        if not cfg.token_store:
            raise HTTPException(503, "no token store configured")
        body = await request.json()
        prefix = str(body.get("prefix", "")).strip()
        user = str(body.get("user", "")).strip()
        if not prefix and not user:
            raise HTTPException(400, "provide prefix or user")
        if not superadmin:
            # Scope check: every active token the selector matches must be in
            # the caller's group.
            for r in cfg.token_store.list_all():
                if not r.is_active():
                    continue
                if prefix and not r.prefix.startswith(prefix):
                    continue
                if user and r.user != user:
                    continue
                if r.group != ctx.group:
                    raise HTTPException(403, "matches a token outside your group")
        # v0.3.48: the group filter goes INSIDE the store transaction; the check above is
        # only for the error message (a token can be issued into another group in between).
        n = await asyncio.to_thread(cfg.token_store.revoke, user=user or None, prefix=prefix or None,
                                    group=None if superadmin else ctx.group, actor=ctx.user)
        log.info("webadmin: %s revoked %d token(s) (user=%r prefix=%r)",
                 ctx.user, n, user, prefix)
        return {"revoked": n}

    @app.patch("/v1/admin/tokens/{prefix}/models")
    async def set_token_models(request: Request, prefix: str):
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        if not cfg.token_store:
            raise HTTPException(503, "no token store configured")
        body = await request.json()
        unrestricted = bool(body.get("unrestricted"))
        raw_allowed = body.get("allowed_models")
        if unrestricted:
            allowed_models: list[str] = []
        elif isinstance(raw_allowed, list):
            allowed_models = [str(m).strip() for m in raw_allowed if str(m).strip()]
        else:
            raise HTTPException(400, "provide allowed_models (list) or unrestricted=true")
        if not superadmin:
            matched = [r for r in cfg.token_store.list_all()
                       if r.is_active() and r.prefix.startswith(prefix)]
            if not matched:
                raise HTTPException(404, f"no active token with prefix {prefix!r}")
            for r in matched:
                if r.group != ctx.group:
                    raise HTTPException(403, "matches a token outside your group")
        try:
            new_list = await asyncio.to_thread(cfg.token_store.set_allowed_models, prefix, allowed_models,
                                               actor=ctx.user)
        except (ValueError, PermissionError) as e:
            raise HTTPException(400, str(e))
        log.info("webadmin: %s set allowed_models for prefix=%s -> %s",
                 ctx.user, prefix, new_list)
        return {"prefix": prefix, "allowed_models": new_list}

    # ---- NEW: group management (super admin only) ------------------------

    @app.get("/v1/admin/groups")
    async def list_groups(request: Request):
        ctx, superadmin = _require_admin(request, cfg)
        if not superadmin:
            raise HTTPException(403, "super admin access required")
        groups = []
        for name, g in sorted(cfg.groups.items()):
            used = app.state.usage_db.monthly_total(name)
            # Count tokens and owners
            tokens = cfg.token_store.list_by_group(name) if cfg.token_store else []
            owners = [t.user for t in tokens if t.role == "owner" and t.is_active()]
            members = sum(1 for t in tokens if t.is_active())
            groups.append({
                "name": name, "pbs_project": g.pbs_project, "queue": g.queue,
                "models": list(g.models),
                "perpetual": list(g.perpetual),
                # v4 serving policy — surfaced so an alias swap or a sharing link
                # can be CONFIRMED here rather than inferred from behaviour.
                # `effective_shared_worker_groups` is the set actually used at
                # routing time (directional consent + pbs_project re-validated in
                # shared_worker_groups()), which can differ from the declared
                # `shares_workers_with` when a link is unconsented or mismatched.
                "aliases": dict(g.aliases),
                "shared_with": list(g.shared_with),
                "shares_workers_with": list(g.shares_workers_with),
                "queue_overrides": dict(g.queue_overrides),
                "walltime_overrides": dict(g.walltime_overrides),
                "effective_shared_worker_groups":
                    sorted(cfg.shared_worker_groups(name) - {name}),
                "max_monthly_tokens": g.max_monthly_tokens,
                "owner_users": owners,
                "serving_locked": g.serving_locked,
                "member_count": members,
                "monthly_tokens_used": used,
                "budget_used_pct": round(used / g.max_monthly_tokens * 100, 1)
                                    if g.max_monthly_tokens else None,
            })
        return {"groups": groups}

    @app.post("/v1/admin/groups")
    async def create_group_endpoint(request: Request):
        ctx, superadmin = _require_admin(request, cfg)
        if not superadmin:
            raise HTTPException(403, "super admin access required")
        _require_primary(request, cfg)
        body = await request.json()
        from .config import create_group as _create_group
        try:
            g = _create_group(cfg, body["name"],
                              pbs_project=body["pbs_project"],
                              queue=body.get("queue", "SCHEDULER_QUEUE"),
                              ssh_user=body.get("ssh_user", ""),
                              ssh_key=body.get("ssh_key", ""),
                              max_monthly_tokens=body.get("max_monthly_tokens", 0),
                              models=body.get("models", []),
                              idle_timeout_minutes=body.get("idle_timeout_minutes", 60),
                              walltime=body.get("walltime", ""),
                              placement=body.get("placement", "separate"))
        except FileExistsError as e:
            raise HTTPException(409, str(e))
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e))
        log.info("webadmin: %s created group %s", ctx.user, g.name)
        return {"name": g.name, "pbs_project": g.pbs_project,
                "queue": g.queue, "toml_path": str(g.toml_path)}

    @app.delete("/v1/admin/groups/{group}")
    async def delete_group_endpoint(group: str, request: Request):
        ctx, superadmin = _require_admin(request, cfg)
        if not superadmin:
            raise HTTPException(403, "super admin access required")
        _require_primary(request, cfg)
        from .config import delete_group as _delete_group
        try:
            _delete_group(cfg, group)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        log.info("webadmin: %s deleted group %s", ctx.user, group)
        return {"deleted": group}

    # ---- NEW: owner/admin self-service (scoped to own group) -------------

    @app.get("/v1/admin/users")
    async def list_users(request: Request):
        """List tokens in the caller's group (or any group for super admin)."""
        ctx, superadmin = _require_admin(request, cfg)
        if not cfg.token_store:
            raise HTTPException(503, "no token store configured")
        group = ctx.group if not superadmin else None  # SA sees all if no filter
        tokens = cfg.token_store.list_all() if superadmin else cfg.token_store.list_by_group(ctx.group)
        return {
            "group": ctx.group if not superadmin else "all",
            "users": [{
                "user": r.user, "label": r.label, "prefix": r.prefix,
                "group": r.group, "role": r.role,
                "created_at": r.created_at, "revoked_at": r.revoked_at,
            } for r in tokens],
            "total": len(tokens),
        }

    @app.delete("/v1/admin/users/{prefix}")
    async def revoke_user_token(prefix: str, request: Request):
        """Revoke a token by prefix. Non-super admins can only revoke in own group."""
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        if not cfg.token_store:
            raise HTTPException(503, "no token store configured")
        if not superadmin:
            # Use scoped revoke — fails if token is in a different group
            try:
                ok = await asyncio.to_thread(cfg.token_store.revoke_scoped, prefix, ctx.group,
                                             actor=ctx.user)
            except PermissionError:
                raise HTTPException(403, "token does not belong to your group")
            if not ok:
                raise HTTPException(404, "no active token matching that prefix in your group")
        else:
            n = await asyncio.to_thread(cfg.token_store.revoke, prefix=prefix, actor=ctx.user)
            if not n:
                raise HTTPException(404, "no active token matching that prefix")
        log.info("webadmin: %s revoked token prefix=%s", ctx.user, prefix)
        return {"revoked": 1}

    # ---- NEW: performance metrics dashboard (owner/admin) ----------------

    @app.get("/v1/admin/metrics")
    async def metrics_dashboard(
        request: Request,
        range: str = "7d",
        bucket: str = "day",
        group: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ):
        """Performance metrics dashboard: usage breakdowns, latency, worker stats.

        Super admin sees all groups; owners/admins see only their group.
        """
        ctx, superadmin = _require_admin(request, cfg)
        db = app.state.usage_db

        target_group = group or ("*" if superadmin else ctx.group)
        win = await app.state.portal_group_usage_window(
            ctx, group=target_group, range_key=range, bucket=bucket, since=since, until=until
        )

        from datetime import datetime, timezone
        start_dt = datetime.fromtimestamp(win["since"], tz=timezone.utc)
        end_dt = datetime.fromtimestamp(win["until"], tz=timezone.utc)
        span_days = max(1, round((win["until"] - win["since"]) / 86400))

        rows = [
            {
                "model": m,
                "k": m,
                "requests": v["requests"],
                "prompt": v["prompt_tokens"],
                "completion": v["completion_tokens"],
                "cached": v["cached_tokens"],
                "total_tokens": v["total_tokens"],
                "errors": v["errors"],
                "latency_ms": v["latency_ms"],
                "ttft_ms": v["ttft_ms"],
            }
            for m, v in sorted(win["by_model"].items(), key=lambda kv: (-kv[1]["requests"], kv[0]))
        ]
        user_rows = [
            {
                "user": u["user"],
                "k": u["user"],
                "group_name": u["group"],
                "display_name": u.get("display_name"),
                "requests": u["requests"],
                "prompt": u["prompt_tokens"],
                "completion": u["completion_tokens"],
                "cached": u["cached_tokens"],
                "total_tokens": u["total_tokens"],
                "errors": u["errors"],
                "latency_ms": u["latency_ms"],
                "ttft_ms": u["ttft_ms"],
            }
            for u in win["by_user"]
        ]

        # Worker stats from registry snapshot (never force a live PBS refresh here)
        worker_stats = {"total": 0, "warm": 0, "cold": 0, "by_group": {}}
        try:
            cache = dict(getattr(app.state.registry, "_cache", {}) or {})
            for w in cache.values():
                if not superadmin and w.group != ctx.group:
                    continue
                if target_group != "*" and w.group != target_group:
                    continue
                worker_stats["total"] += 1
                if w.state == "ready":
                    worker_stats["warm"] += 1
                else:
                    worker_stats["cold"] += 1
                g = w.group or "unknown"
                worker_stats["by_group"].setdefault(g, 0)
                worker_stats["by_group"][g] += 1
        except Exception:
            pass

        # Model list with backend info
        models_info = []
        for name, spec in sorted(cfg.models.items()):
            models_info.append(_model_toml_info(spec))

        # Group budgets
        def _build_groups_info():
            out = []
            for gname, gspec in sorted(cfg.groups.items()):
                if not superadmin and gname != ctx.group:
                    continue
                used = db.monthly_total(gname)
                out.append({
                    "name": gname,
                    "pbs_project": gspec.pbs_project,
                    "queue": gspec.queue,
                    "models": list(gspec.models),
                    "placement": gspec.placement,
                    "max_monthly_tokens": gspec.max_monthly_tokens,
                    "monthly_tokens_used": used,
                    "budget_used_pct": round(used / gspec.max_monthly_tokens * 100, 1)
                                       if gspec.max_monthly_tokens else None,
                    "idle_timeout_minutes": gspec.idle_timeout_minutes,
                    "walltime": gspec.walltime,
                })
            return out

        groups_info = await asyncio.to_thread(_build_groups_info)

        return {
            "viewer": {"user": ctx.user, "group": ctx.group,
                       "superadmin": superadmin},
            "time_range": {"start": start_dt.isoformat(), "end": end_dt.isoformat(),
                           "days": span_days, "range": win["range"],
                           "since": win["since"], "until": win["until"],
                           "timezone": win["timezone"]},
            "models": models_info,
            "groups": groups_info,
            "workers": worker_stats,
            "usage_by_model": rows,
            "usage_by_user": user_rows,
            "window": win,
        }

    # ---- NEW: model deployment customization (owner/admin) ---------------

    @app.get("/v1/admin/models")
    async def list_models_admin(request: Request):
        """List all models with backend config and any group overrides."""
        ctx, superadmin = _require_admin(request, cfg)
        models_info = []
        for name, spec in sorted(cfg.models.items()):
            info = _model_toml_info(spec)
            # Show overrides for caller's group
            if not superadmin:
                g = cfg.groups.get(ctx.group)
                if g and name in g.model_overrides:
                    info["group_overrides"] = g.model_overrides[name]
            elif superadmin:
                # Show overrides for all groups
                overrides = {}
                for gn, gspec in cfg.groups.items():
                    if name in gspec.model_overrides:
                        overrides[gn] = gspec.model_overrides[name]
                if overrides:
                    info["all_group_overrides"] = overrides
            models_info.append(info)
        return {"models": models_info}

    @app.put("/v1/admin/models/{model}/overrides")
    async def set_model_overrides(model: str, request: Request):
        """Set per-group backend arg overrides for a model.

        Body: {"overrides": {"max_model_len": 65536, "custom_args": "--foo bar"}}
        Owners/admins can only set overrides for their own group.
        Super admin can set for any group (pass "group" in body).
        """
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        body = await request.json()
        target_group = body.get("group", ctx.group if not superadmin else None)
        if not target_group:
            raise HTTPException(400, "group is required")
        if not superadmin and target_group != ctx.group:
            raise HTTPException(403, "cannot set overrides for another group")
        _require_serving_unlocked(cfg, target_group, superadmin)
        overrides = body.get("overrides", {})
        if not isinstance(overrides, dict):
            raise HTTPException(400, "overrides must be an object")

        # Validate model exists
        if model not in cfg.models:
            # Also check by served_name
            found = False
            for mname, mspec in cfg.models.items():
                if mspec.served_name == model:
                    model = mname
                    found = True
                    break
            if not found:
                raise HTTPException(404, f"model {model} not found")
        # Validate model is in group's serving list
        gspec = cfg.groups.get(target_group)
        if not gspec:
            raise HTTPException(404, f"group {target_group} not found")
        served_names = [cfg.models[m].served_name for m in gspec.models if m in cfg.models]
        if model not in gspec.models and model not in served_names:
            raise HTTPException(400, f"model {model} is not in group {target_group}'s serving list")

        # D16 (v0.3.25): a model whose launch TOML is pinned by the group
        # ([serving.toml_overrides], the cohost pattern — course-101) is launched
        # from that file; API overrides would be written but never applied and
        # would rewrite a live tenant file for nothing. Refuse.
        if model in (gspec.toml_overrides or {}):
            raise HTTPException(409, f"{model} is pinned to a launch TOML in group {target_group}; "
                                     "edit the pinned TOML (superadmin) instead of overrides")
        # D16: allowlisted keys, typed, clamped to the catalogue entry's
        # ceilings; custom_args flag/value gate (no paths, no identity flags).
        from .overrides import OverrideError, validate_overrides
        try:
            overrides, clamped = validate_overrides(overrides, cfg.models[model].toml_path)
        except OverrideError as e:
            raise HTTPException(400, str(e))

        # Write overrides into the group TOML
        from .config import update_model_overrides
        try:
            update_model_overrides(cfg, target_group, model, overrides)
        except Exception as e:
            raise HTTPException(500, f"failed to write overrides: {e}")

        log.info("webadmin: %s set overrides for %s/%s: %s",
                 ctx.user, target_group, model, overrides)
        return {
            "group": target_group,
            "model": model,
            "overrides": overrides,
            "clamped": clamped,
            "applied": False,
            "note": "overrides written to group TOML but not yet consumed by "
                    "worker.pbs — backend launch scripts do not read the args "
                    "JSON. Overrides will take effect once worker.pbs is updated.",
        }

    @app.delete("/v1/admin/models/{model}/overrides")
    async def clear_model_overrides(model: str, request: Request):
        """Clear per-group backend arg overrides for a model.

        Reads the group from the JSON body (matching PUT's convention),
        falling back to query_params for API compatibility.
        """
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        # Read group from body first, then query_params, then caller's own
        group = None
        try:
            body = await request.json()
            group = body.get("group")
        except Exception:
            pass
        if not group:
            group = request.query_params.get("group")
        if not group:
            group = ctx.group
        if not superadmin and group != ctx.group:
            raise HTTPException(403, "cannot clear overrides for another group")
        _require_serving_unlocked(cfg, group, superadmin)
        from .config import update_model_overrides
        # Check if an override actually exists before clearing
        gspec = cfg.groups.get(group)
        if gspec and model not in gspec.model_overrides:
            raise HTTPException(404, f"no override found for {model} in {group}")
        try:
            update_model_overrides(cfg, group, model, {})
        except Exception as e:
            raise HTTPException(500, f"failed to clear overrides: {e}")
        log.info("webadmin: %s cleared overrides for %s/%s", ctx.user, group, model)
        return {"cleared": True, "group": group, "model": model}

    # -------- HuggingFace token management --------------------------------

    @app.put("/v1/admin/groups/{group}/hf-token")
    async def set_group_hf_token(group: str, request: Request):
        """Set a per-group HuggingFace token for downloading gated models.

        Writes the token to a file on the cluster at
        <llm_gateway_home>/secrets/hf_token_<group> and updates the group's
        TOML to point to it.

        Body: {"token": "hf_xxxxxxxxxxxx"}
        Super admin can set for any group; owners can set for their own group.
        """
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        if not superadmin and group != ctx.group:
            raise HTTPException(403, "cannot set HF token for another group")
        _require_serving_unlocked(cfg, group, superadmin)
        if group not in cfg.groups:
            raise HTTPException(404, f"group {group} not found")
        try:
            body = await request.json()
            token = body.get("token", "").strip()
        except Exception:
            raise HTTPException(400, "invalid JSON body")
        if not token:
            raise HTTPException(400, "token is required")
        if not token.startswith("hf_"):
            raise HTTPException(400, "token must start with 'hf_'")

        # Write the token file on the cluster via SSH
        token_path = f"{cfg.cluster_llm_gateway_home}/secrets/hf_token_{group}"
        from .ssh import SSHControlMaster
        ssh = SSHControlMaster(cfg)
        import shlex
        rc, _out, err = await ssh.exec_remote(
            ["bash", "-lc",
             f"mkdir -p {shlex.quote(cfg.cluster_llm_gateway_home + '/secrets')} && "
             f"chmod 700 {shlex.quote(cfg.cluster_llm_gateway_home + '/secrets')} && "
             f"printf %s {shlex.quote(token)} > {shlex.quote(token_path)} && "
             f"chmod 600 {shlex.quote(token_path)} && "
             f"echo OK"],
            timeout=10.0,
        )
        if rc != 0:
            raise HTTPException(500, f"failed to write token file: {err.strip()[:200]}")

        # Update the group TOML to point to the token file
        from .config import update_group_hf_token
        try:
            update_group_hf_token(cfg, group, token_path)
        except Exception as e:
            raise HTTPException(500, f"failed to update group TOML: {e}")

        log.info("webadmin: %s set HF token for group %s", ctx.user, group)
        return {"set": True, "group": group, "token_file": token_path}

    @app.delete("/v1/admin/groups/{group}/hf-token")
    async def clear_group_hf_token(group: str, request: Request):
        """Remove a per-group HF token (revert to gateway-wide default)."""
        ctx, superadmin = _require_admin(request, cfg)
        _require_primary(request, cfg)
        if not superadmin and group != ctx.group:
            raise HTTPException(403, "cannot clear HF token for another group")
        _require_serving_unlocked(cfg, group, superadmin)
        if group not in cfg.groups:
            raise HTTPException(404, f"group {group} not found")
        token_path = f"{cfg.cluster_llm_gateway_home}/secrets/hf_token_{group}"
        from .ssh import SSHControlMaster
        ssh = SSHControlMaster(cfg)
        import shlex
        rc, _out, err = await ssh.exec_remote(
            ["bash", "-lc",
             f"rm -f {shlex.quote(token_path)} && echo OK"],
            timeout=10.0,
        )
        from .config import update_group_hf_token
        try:
            update_group_hf_token(cfg, group, "")
        except Exception as e:
            raise HTTPException(500, f"failed to update group TOML: {e}")
        log.info("webadmin: %s cleared HF token for group %s", ctx.user, group)
        return {"cleared": True, "group": group}

    @app.get("/v1/admin/groups/{group}/hf-token")
    async def get_group_hf_token(group: str, request: Request):
        """Check if a per-group HF token is configured (does not return the token)."""
        ctx, superadmin = _require_admin(request, cfg)
        if not superadmin and group != ctx.group:
            raise HTTPException(403, "cannot view HF token status for another group")
        if group not in cfg.groups:
            raise HTTPException(404, f"group {group} not found")
        gspec = cfg.groups[group]
        return {
            "group": group,
            "has_token": bool(gspec.hf_token_file),
            "token_file": gspec.hf_token_file or None,
        }


# --------------------------------------------------------------------------
# The console page. Vanilla HTML/JS, no external assets (works on the
# air-gapped campus net). Token lives in localStorage; every fetch sends it
# as a bearer header. Kept deliberately small — this is a POC console, not a
# product.
# --------------------------------------------------------------------------

_PAGE = None  # loaded lazily from admin_console.html


def _get_page() -> str:
    global _PAGE
    if _PAGE is None:
        from pathlib import Path
        p = Path(__file__).parent / "admin_console.html"
        _PAGE = p.read_text()
    return _PAGE
