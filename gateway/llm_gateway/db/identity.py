"""v0.4.0 — read the identity a PBS job was submitted as (schema v7 job_identities).

The submitting gateway also keeps the record in memory and in its own SQLite; this
read is how the OTHER gateway (a promoted standby adopting the job) finds it. Raises
IdentityReadError on DB trouble so a caller can tell "no row" from "could not ask".
"""
from __future__ import annotations

import asyncio

CONNECT_TIMEOUT = 3
STATEMENT_TIMEOUT_MS = 5000        # server side: a stalled query is cancelled by Postgres
READ_TIMEOUT = 8.0                 # client side: the whole read (connect + query), whatever happens


class IdentityReadError(Exception):
    pass


async def _read(dsn: str, jobid_short: str) -> dict | None:
    import psycopg
    async with await psycopg.AsyncConnection.connect(
            dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT, application_name="llm-gateway:identity",
            options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}") as con:
        cur = await con.execute(
            "select jobid_short, grp, account, key_id, claim_id, gateway_id from job_identities "
            "where jobid_short = %s", (jobid_short,))
        row = await cur.fetchone()
        if row is None:
            return None
        cols = [d.name for d in cur.description]
        return dict(zip(cols, row))


async def read_job_identity(dsn: str, jobid_short: str) -> dict | None:
    """Bounded: READ_TIMEOUT overall plus a server-side statement_timeout, so a stalled
    database turns into IdentityReadError (the caller then asks PBS), never a hang in a
    cancel path or the deadline sweep."""
    try:
        return await asyncio.wait_for(_read(dsn, jobid_short), timeout=READ_TIMEOUT)
    except asyncio.TimeoutError as e:
        raise IdentityReadError(f"identity read timed out after {READ_TIMEOUT:.0f}s") from e
    except Exception as e:
        raise IdentityReadError(str(e).splitlines()[0] if str(e) else type(e).__name__) from e
