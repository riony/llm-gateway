"""HA auto-failover — standby self-promotion with hysteresis.

Runs ONLY on a gateway configured with [gateway].passive = true AND a
[failover].peer_health_url. The loop polls the peer's /health:

  peer DOWN  for promote_after_seconds  → PROMOTE: cfg.passive = False.
      This gateway starts accepting cold boots; its replacement loop starts
      submitting successors on its next tick (both read cfg.passive live).
      Worker discovery needs nothing — the shared shared storage registry is already
      the single source of truth, and cross-gateway submit markers keep a
      recovering primary from double-booting.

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


async def failover_loop(app, cfg: GatewayConfig, stop_event: asyncio.Event) -> None:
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

    promoted = False
    down_since: float | None = None
    up_since: float | None = None

    while not stop_event.is_set():
        healthy = await _peer_healthy(cfg.failover_peer_health_url)
        now = time.monotonic()

        if healthy:
            down_since = None
            up_since = up_since or now
            if promoted and (now - up_since) >= cfg.failover_demote_after_seconds:
                promoted = False
                cfg.passive = True
                write_role_file(cfg, promoted=False)
                log.warning("peer healthy for %ds — DEMOTING back to passive",
                            cfg.failover_demote_after_seconds)
        else:
            up_since = None
            down_since = down_since or now
            if not promoted and (now - down_since) >= cfg.failover_promote_after_seconds:
                promoted = True
                cfg.passive = False
                write_role_file(cfg, promoted=True)
                log.critical(
                    "peer %s unreachable for %ds — PROMOTING to active "
                    "(will demote automatically when the peer returns)",
                    cfg.failover_peer_health_url,
                    cfg.failover_promote_after_seconds)

        # Passive standby: pick up state synced from the primary (groups
        # TOMLs are only read at boot otherwise; tokens.json already
        # hot-reloads via its mtime/inode fingerprint).
        if cfg.passive:
            try:
                cfg.load_groups()
            except Exception as e:
                log.warning("groups reload failed: %s", e)

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass

    log.info("failover loop stopped")
