"""HA auto-failover — standby self-promotion with hysteresis.

Runs ONLY on a gateway configured with [gateway].passive = true AND a
[failover].peer_health_url. The loop polls the peer's /health:

  peer DOWN  for promote_after_seconds  → PROMOTE: cfg.passive = False.
      This gateway starts accepting cold boots; its replacement loop starts
      submitting successors on its next tick (both read cfg.passive live).
      Promotion also requires a fresh writable-Postgres check. A promoted
      standby that loses that prerequisite immediately becomes passive.
      Per-command checks cover the interval between failover ticks.
      This is containment, not exclusive leadership or cluster-side fencing.

  v0.3.66: a promotion also needs THIS gateway to reach the cluster. Two checks,
      both at the moment of promotion: the SSH-master probe is fresh and OK (cheap,
      but `ssh -O check` only proves the local master process answers), and a
      bounded remote round trip -- `true` on the head through the master, 10 s --
      succeeds (proves remote sessions work). A standby that cannot reach the
      cluster cannot serve a single worker; if it also cannot reach the peer, the
      likelier fault is its own network. The promotion is HELD (logged once per kind
      of hold, shown on /health failover.held and failover.remote) and is retried
      every tick; it happens as soon as both checks pass while the peer is still
      down. The round trip runs only here, never from /health.

  peer UP    for demote_after_seconds   → DEMOTE back to passive — but only
      if the promotion was automatic. An operator who hand-set
      passive = false keeps that role until they change it.

The current role is mirrored to a small role file
(~/.config/llm-gateway/role: "active", "active-promoted" or "passive") so
the state-sync timer can skip pulls while promoted (otherwise the returning
primary's older tokens.json would clobber changes made during the outage).

While passive, each tick also re-loads groups/*.toml so serving-policy edits
synced over from the primary take effect without a restart.
"""
from __future__ import annotations

import asyncio
import logging
import time

import httpx

from .config import GatewayConfig
from .job_control import JobControl

log = logging.getLogger("llm_gateway.failover")


def write_role_file(cfg: GatewayConfig, promoted: bool) -> None:
    role = ("active-promoted" if promoted else
            "passive" if cfg.passive else "active")
    try:
        cfg.failover_role_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cfg.failover_role_file.with_suffix(".tmp")
        tmp.write_text(role + "\n")
        tmp.replace(cfg.failover_role_file)
    except OSError as e:
        log.warning("could not write role file %s: %s", cfg.failover_role_file, e)


async def _peer_healthy(url: str) -> bool:
    try:
        async with httpx.AsyncClient(verify=False, timeout=5.0) as client:
            r = await client.get(url)
            return r.status_code == 200
    except Exception:
        return False


def _own_ssh_ok(app, max_age: float) -> tuple[bool, str]:
    """(ok, reason): this gateway's last SSH-master probe, and whether it is fresh."""
    st = getattr(app.state, "ssh_status", None) or {}
    at = st.get("at") or 0.0
    if not at:
        return False, "own cluster SSH not probed yet"
    age = time.monotonic() - at
    if age > max_age:
        return False, f"own cluster SSH probe is stale ({age:.0f}s old)"
    if not st.get("ok"):
        return False, f"own cluster SSH is down ({st.get('error') or 'check failed'})"
    return True, ""


REMOTE_CHECK_SECONDS = 10.0


async def _remote_round_trip(app) -> tuple[bool, str]:
    """(ok, reason): run `true` on the cluster head through this gateway's SSH master,
    bounded. Recorded on app.state.failover_status["remote"]."""
    ssh = getattr(app.state, "ssh", None)
    if ssh is None:
        return False, "cluster round trip impossible (no SSH master)"
    try:
        rc, _out, _err = await asyncio.wait_for(ssh.exec_remote(["true"], timeout=REMOTE_CHECK_SECONDS),
                                                REMOTE_CHECK_SECONDS + 5)
    except (asyncio.TimeoutError, TimeoutError):
        return False, f"cluster round trip timed out (>{REMOTE_CHECK_SECONDS:.0f}s)"
    except Exception as e:                      # master restart failed, transport error, ...
        return False, f"cluster round trip failed ({type(e).__name__}: {str(e)[:120]})"
    if rc != 0:
        return False, f"cluster round trip failed (rc={rc})"
    return True, ""


async def failover_loop(app, cfg: GatewayConfig, stop_event: asyncio.Event) -> None:
    app.state.failover_status = {"armed": False, "promoted": False, "held": None, "remote": None}
    write_role_file(cfg, promoted=False)
    if not (cfg.passive and cfg.failover_peer_health_url):
        log.info("failover loop not armed (passive=%s peer_health_url=%r)",
                 cfg.passive, cfg.failover_peer_health_url)
        return

    interval = max(2, cfg.failover_check_interval_seconds)
    log.info("failover standby armed: peer=%s promote_after=%ds demote_after=%ds",
             cfg.failover_peer_health_url,
             cfg.failover_promote_after_seconds,
             cfg.failover_demote_after_seconds)

    control = getattr(app.state, "job_control", None)
    if control is None:
        control = JobControl(cfg)
        app.state.job_control = control
    promoted = False
    down_since: float | None = None
    up_since: float | None = None
    held: str | None = None
    remote: dict | None = None                 # last bounded round trip (taken only when promoting)
    ssh_max_age = 3 * float(getattr(app.state, "ssh_probe_seconds", 15) or 15)
    app.state.failover_status = {"armed": True, "promoted": False, "held": None, "remote": None}

    while not stop_event.is_set():
        healthy = await _peer_healthy(cfg.failover_peer_health_url)
        now = time.monotonic()
        database_lost = False
        if promoted:
            ok, why = await control.check_database()
            if not ok:
                database_lost = True
                promoted = False
                cfg.passive = True
                held = why
                write_role_file(cfg, promoted=False)
                log.critical("DEMOTING: job-control prerequisite lost (%s)", why)

        if healthy:
            down_since = None
            up_since = up_since or now
            if held and not database_lost:
                log.warning("peer healthy again — promotion hold cleared (%s)", held)
                held = None
            if promoted and (now - up_since) >= cfg.failover_demote_after_seconds:
                promoted = False
                cfg.passive = True
                write_role_file(cfg, promoted=False)
                log.warning("peer healthy for %ds — DEMOTING back to passive",
                            cfg.failover_demote_after_seconds)
        else:
            up_since = None
            down_since = down_since or now
            if not promoted and not database_lost and (now - down_since) >= cfg.failover_promote_after_seconds:
                ok, why = _own_ssh_ok(app, ssh_max_age)
                if ok:
                    ok, why = await _remote_round_trip(app)
                    remote = {"at": int(time.time()), "ok": ok, "error": why or None}
                if ok:
                    ok, why = await control.check_database()
                if not ok:
                    if (held or "").split(" (")[0] != why.split(" (")[0]:       # once per kind of hold
                        log.critical("peer %s unreachable for %ds but NOT promoting: %s "
                                     "(promotion needs cluster SSH and writable Postgres)",
                                     cfg.failover_peer_health_url, int(now - down_since), why)
                    held = why
                else:
                    held = None
                    promoted = True
                    cfg.passive = False
                    write_role_file(cfg, promoted=True)
                    log.critical(
                        "peer %s unreachable for %ds — PROMOTING to active "
                        "(will demote automatically when the peer returns)",
                        cfg.failover_peer_health_url,
                        cfg.failover_promote_after_seconds)
        app.state.failover_status = {"armed": True, "promoted": promoted, "held": held, "remote": remote}

        # Passive standby: pick up state synced from the primary (groups
        # TOMLs are only read at boot otherwise; tokens.json already
        # hot-reloads via its mtime/inode fingerprint).
        if cfg.passive:
            try:
                cfg.load_groups()
            except Exception as e:
                log.warning("groups reload failed: %s", e)

        await _tick_wait(stop_event, interval)

    log.info("failover loop stopped")


async def _tick_wait(stop_event: asyncio.Event, interval: float) -> None:
    """Sleep until the next tick or until stopped (tests replace this to run ticks fast)."""
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=interval)
    except asyncio.TimeoutError:
        pass
