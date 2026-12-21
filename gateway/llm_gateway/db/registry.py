"""Phase 2 — read the worker registry from Postgres (self-registered rows).

The gateway's refresh() today scrapes shared storage over the single SSH ControlMaster.
Workers now POST their registry record to the gateway, which stores it with
source='self'. This module reads those rows back so refresh() can (shadow)
compare them against the scrape and (enforce) use them instead of it — taking
the registry read off the SSH path entirely (R1). Never raises RegistryError
for "no rows": that is a real answer. Raises for DB trouble.
"""
from __future__ import annotations
import logging
from typing import Optional

log = logging.getLogger("llm_gateway.db.registry")
CONNECT_TIMEOUT = 3


class RegistryError(Exception):
    """DB unreachable / statement failed — distinct from an empty registry."""


async def read_self_registered(dsn: str, *, stale_after_seconds: int = 900) -> list[dict]:
    """Rows workers registered themselves.

    Staleness applies to PENDING rows only: a worker that never reaches ready
    and never writes its exit state (node died mid-boot) must age out. A READY
    row is kept regardless of heartbeat age — a healthy idle worker writes
    nothing between its ready write and its exit write (proved 2026-09-07:
    gemma-3-1b sat ready for 12 min with no heartbeat, then registered
    'stopped' 5 s after qdel). Ready rows leave via the worker's own exit write
    or the qstat-based reaper; a dead endpoint is caught by forward invalidation.
    stopped/failed rows stay visible for stale_after_seconds (so an exit is
    observable) and then age out — otherwise every ended worker would remain a
    DB-only entry forever and the shadow compare could never reach zero (seen
    2026-09-07 after job 59509 exited)."""
    import psycopg
    try:
        async with await psycopg.AsyncConnection.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT,
                                                         application_name="llm-gateway:registry") as con:
            cur = await con.execute("""
                select reg_file, jobid, model, served_model_name, host, port, state, started_at,
                       last_activity, idle_timeout_minutes, walltime_seconds, grp,
                       extract(epoch from heartbeat_at)::bigint as heartbeat,
                       -- v0.3.64 (schema v5); reads false before the column exists
                       coalesce((to_jsonb(workers) ->> 'priority_scheduling')::boolean, false)
                           as priority_scheduling,
                       -- B2a (schema v10); reads false before the column exists
                       coalesce((to_jsonb(workers) ->> 'worker_key')::boolean, false) as worker_key
                from workers
                where source = 'self'
                  and (state = 'ready' or heartbeat_at > now() - make_interval(secs => %s))""",
                (stale_after_seconds,))
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in await cur.fetchall()]
    except Exception as e:
        raise RegistryError(str(e).splitlines()[0]) from e
