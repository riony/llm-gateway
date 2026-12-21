"""Shared usage history for the priority tracker (v0.3.64).

The standby's own ledger lacks the requests the primary served (and the primary's
lacks the standby's); Postgres holds both gateways' rows (dual-write mirror), each
with its stable identity (src_gateway, src_id). Read every 30 s off the request path,
under a statement timeout and an overall deadline.
"""
from __future__ import annotations

import contextlib

CONNECT_TIMEOUT = 3
STATEMENT_TIMEOUT_MS = 15000


class SharedSnapshot:
    """History readiness: one shared pass reads from ONE read-only REPEATABLE READ snapshot --
    its pages, the window's row count per source and the sources' mirror audits -- so "every
    window row this snapshot holds was read" is an exact check, not a race with live writes.
    A row committed out of id order is either outside the snapshot (read by a later pass) or
    inside it and counted, so a pass that missed it is seen to be incomplete. Connects on first
    use; the transaction is rolled back at exit (nothing is written)."""

    def __init__(self, dsn: str):
        self.dsn = dsn
        self._con = None

    async def connection(self):
        if self._con is None:
            import psycopg
            self._con = await psycopg.AsyncConnection.connect(
                self.dsn, autocommit=False, connect_timeout=CONNECT_TIMEOUT,
                application_name="llm-gateway:priority",
                options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}")
            await self._con.execute("set transaction isolation level repeatable read read only")
        return self._con

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        if self._con is not None:
            with contextlib.suppress(Exception):
                await self._con.rollback()
            with contextlib.suppress(Exception):
                await self._con.close()
        return False


def shared_snapshot(dsn: str) -> SharedSnapshot:
    return SharedSnapshot(dsn)


@contextlib.asynccontextmanager
async def _connection(src):
    """A SharedSnapshot's connection (kept open), or a one-shot autocommit one for a DSN."""
    if isinstance(src, SharedSnapshot):
        yield await src.connection()
        return
    import psycopg
    async with await psycopg.AsyncConnection.connect(
            src, autocommit=True, connect_timeout=CONNECT_TIMEOUT, application_name="llm-gateway:priority",
            options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}") as con:
        yield con


async def read_usage_after(dsn, after_id: int, since_ts: int, limit: int = 20000) -> list[tuple]:
    """(id, src_gateway, src_id, ts, user, group, model, prompt, completion, cached,
    request_id, usage_quality) with id > after_id and ts >= since_ts, ascending id. after_id
    0 starts at the window. `dsn` may be a SharedSnapshot (its transaction)."""
    async with _connection(dsn) as con:
        if after_id <= 0:
            cur = await con.execute("select min(id) from usage where ts >= %s", (int(since_ts),))
            first = (await cur.fetchone())[0]
            if first is None:
                return []
            after_id = int(first) - 1
        cur = await con.execute(
            "select id, src_gateway, src_id, ts, username, grp, model, prompt_tokens, completion_tokens, "
            "cached_tokens, request_id, usage_quality from usage where id > %s and ts >= %s order by id limit %s",
            (int(after_id), int(since_ts), int(limit)))
        return [tuple(r) for r in await cur.fetchall()]


async def read_estimates_after(dsn, after_id: int, since_ts: int, limit: int = 20000) -> list[tuple]:
    """v0.3.66: (id, src_gateway, src_id, ts, user, group, model, tokens, request_id, quality)
    from the priority_estimates mirror, id > after_id and ts >= since_ts, ascending id. `dsn`
    may be a SharedSnapshot (its transaction)."""
    async with _connection(dsn) as con:
        if after_id <= 0:
            cur = await con.execute("select min(id) from priority_estimates where ts >= %s", (int(since_ts),))
            first = (await cur.fetchone())[0]
            if first is None:
                return []
            after_id = int(first) - 1
        cur = await con.execute(
            "select id, src_gateway, src_id, ts, username, grp, model, tokens, request_id, quality "
            "from priority_estimates "
            "where id > %s and ts >= %s order by id limit %s", (int(after_id), int(since_ts), int(limit)))
        return [tuple(r) for r in await cur.fetchall()]


async def read_coverage(snap, since_ts: int) -> dict:
    """History readiness: rows per source in the window, from the pass's snapshot, and every
    gateway's latest mirror audit (priority_sources, schema v14). {"usage": {src: n},
    "estimates": {src: n}, "sources": {src: {...}}}; a row without a source counts under ""."""
    async with _connection(snap) as con:
        out = {}
        for key, table in (("usage", "usage"), ("estimates", "priority_estimates")):
            cur = await con.execute(f"select coalesce(src_gateway, ''), count(*) from {table} "
                                    "where ts >= %s group by 1", (int(since_ts),))
            out[key] = {r[0]: int(r[1]) for r in await cur.fetchall()}
        cur = await con.execute("select src_gateway, gateway_id, checked_at, cut_ts, current_through, "
                                "local_usage, pg_usage, local_estimates, pg_estimates from priority_sources")
        out["sources"] = {r[0]: {"gateway_id": r[1], "checked_at": int(r[2]), "cut": int(r[3]),
                                 "current_through": None if r[4] is None else int(r[4]),
                                 "local_usage": int(r[5]), "pg_usage": int(r[6]),
                                 "local_estimates": int(r[7]), "pg_estimates": int(r[8])}
                          for r in await cur.fetchall()}
        return out


async def audit_source(dsn: str, src_gateway: str, gateway_id: str, since_ts: int, cut_ts: int,
                       local: dict, now: int) -> dict:
    """History readiness: this gateway's mirror audit. `local` = {"usage": (count, sum of
    rowids), "estimates": (count, sum)} of its own SQLite rows with since <= ts <= cut. The
    same digest of its rows in Postgres (src_id = rowid, same ts) proves every one of them was
    mirrored; only then does current_through advance to `cut` (an idle gateway advances it
    too, without traffic). Upserted to the WRITER dsn; one transaction."""
    import psycopg
    out = {"since": int(since_ts), "cut": int(cut_ts)}
    async with await psycopg.AsyncConnection.connect(
            dsn, autocommit=False, connect_timeout=CONNECT_TIMEOUT, application_name="llm-gateway:priority-audit",
            options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}") as con:
        matched = True
        for key, table in (("usage", "usage"), ("estimates", "priority_estimates")):
            cur = await con.execute(f"select count(*), coalesce(sum(src_id), 0) from {table} "
                                    "where src_gateway = %s and ts >= %s and ts <= %s",
                                    (src_gateway, int(since_ts), int(cut_ts)))
            n, s = await cur.fetchone()
            ln, ls = local[key]
            out[f"local_{key}"], out[f"pg_{key}"] = int(ln), int(n)
            matched = matched and (int(n), int(s)) == (int(ln), int(ls))
        cur = await con.execute(
            "insert into priority_sources as p (src_gateway, gateway_id, checked_at, since_ts, cut_ts, "
            "local_usage, pg_usage, local_estimates, pg_estimates, current_through) "
            "values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "on conflict (src_gateway) do update set gateway_id = excluded.gateway_id, "
            "checked_at = excluded.checked_at, since_ts = excluded.since_ts, cut_ts = excluded.cut_ts, "
            "local_usage = excluded.local_usage, pg_usage = excluded.pg_usage, "
            "local_estimates = excluded.local_estimates, pg_estimates = excluded.pg_estimates, "
            "current_through = greatest(excluded.current_through, p.current_through) "   # never moves back
            "returning current_through",
            (src_gateway, gateway_id, int(now), int(since_ts), int(cut_ts), out["local_usage"], out["pg_usage"],
             out["local_estimates"], out["pg_estimates"], int(cut_ts) if matched else None))
        ct = (await cur.fetchone())[0]
        await con.commit()
    out["matched"], out["current_through"] = matched, (None if ct is None else int(ct))
    return out


async def reconcile_estimates(dsn: str, src_gateway: str, rows: list[tuple]) -> dict:
    """v0.3.66 review: make the Postgres mirror hold every local estimate in `rows`
    ((id, ts, group, user, model, tokens[, request_id]) from this host's SQLite, the active window).
    Reads which (src_gateway, src_id) are already there and inserts the rest in one
    transaction (idempotent: ON CONFLICT DO NOTHING); the COMMIT is the delivery
    acknowledgement. Catches what the fire-and-forget mirror queue dropped (queue
    full, Postgres down) and estimates written before the mirror existed. Writes go
    to the WRITER dsn (the primary), never to a history replica."""
    import psycopg
    out = {"local": len(rows), "present": 0, "pushed": 0}
    if not rows:
        return out
    ids = [int(r[0]) for r in rows]
    async with await psycopg.AsyncConnection.connect(
            dsn, autocommit=False, connect_timeout=CONNECT_TIMEOUT, application_name="llm-gateway:priority-mirror",
            options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}") as con:
        cur = await con.execute("select src_id from priority_estimates where src_gateway = %s and src_id = any(%s)",
                                (src_gateway, ids))
        have = {int(r[0]) for r in await cur.fetchall()}
        missing = [r for r in rows if int(r[0]) not in have]
        if missing:
            async with con.cursor() as c:
                await c.executemany(
                    "insert into priority_estimates (ts, grp, username, model, tokens, src_gateway, src_id, request_id) "
                    "values (%s,%s,%s,%s,%s,%s,%s,%s) on conflict (src_gateway, src_id) where src_id is not null "
                    "do nothing",
                    [(int(r[1]), r[2], r[3], r[4], int(r[5]), src_gateway, int(r[0]), r[6] if len(r) > 6 else None)
                     for r in missing])
        await con.commit()
    out["present"], out["pushed"] = len(have), len(missing)
    return out


def _scheme_where(scheme: bool | None) -> str:
    if scheme is True:
        return " and substr(coalesce(token_prefix, ''), 1, 4) = 'lgu_'"
    if scheme is False:
        return " and substr(coalesce(token_prefix, ''), 1, 4) <> 'lgu_'"
    return ""


async def read_user_rows(dsn: str, user: str, group: str, since: int, until: int,
                         limit: int = 200_000, scheme: bool | None = None) -> list[tuple]:
    """v0.4.2 portal foundation: one (group, user)'s rows in [since, until) from the mirror,
    which holds BOTH gateways' rows (each request recorded once by the gateway that served
    it; the unique (src_gateway, src_id) index keeps a replayed mirror write from
    duplicating it). Same column order as UsageDB.WINDOW_COLS. Bounded: a statement
    timeout, a connect timeout and a row limit; the caller treats any error as
    "mirror unreadable" and falls back to its local ledger, labelled partial."""
    import psycopg
    async with await psycopg.AsyncConnection.connect(
            dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT, application_name="llm-gateway:portal",
            options="-c statement_timeout=5000") as con:
        cur = await con.execute(
            "select ts, model, requested_model, token_prefix, prompt_tokens, completion_tokens, cached_tokens, "
            "latency_ms, status, usage_quality, error_class, t_dispatched_ms, t_first_output_ms, "
            "case when stream is null then null when stream then 1 else 0 end, src_gateway, src_id "
            "from usage where username = %s and grp = %s and ts >= %s and ts < %s"
            + _scheme_where(scheme) + " order by ts desc limit %s",
            (user, group, int(since), int(until), int(limit)))
        return [tuple(r) for r in await cur.fetchall()]      # WINDOW_COLS + (src_gateway, src_id)


async def read_group_rows(dsn: str, group: str, since: int, until: int,
                          limit: int = 200_000) -> list[tuple]:
    """One group's rows in [since, until) from the Postgres mirror, in UsageDB.GROUP_WINDOW_COLS
    order plus (src_gateway, src_id)."""
    import psycopg
    async with await psycopg.AsyncConnection.connect(
            dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT, application_name="llm-gateway:portal-group",
            options="-c statement_timeout=8000") as con:
        cur = await con.execute(
            "select ts, grp, username, model, requested_model, token_prefix, prompt_tokens, completion_tokens, "
            "cached_tokens, latency_ms, status, usage_quality, error_class, t_dispatched_ms, t_first_output_ms, "
            "case when stream is null then null when stream then 1 else 0 end, src_gateway, src_id "
            "from usage where grp = %s and ts >= %s and ts < %s order by ts desc limit %s",
            (group, int(since), int(until), int(limit)))
        return [tuple(r) for r in await cur.fetchall()]      # GROUP_WINDOW_COLS + (src_gateway, src_id)


async def read_all_groups_rows(dsn: str, since: int, until: int,
                               limit: int = 200_000) -> list[tuple]:
    """All groups' rows in [since, until) from the Postgres mirror (superadmin view), in
    UsageDB.GROUP_WINDOW_COLS order plus (src_gateway, src_id)."""
    import psycopg
    async with await psycopg.AsyncConnection.connect(
            dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT, application_name="llm-gateway:portal-all-groups",
            options="-c statement_timeout=10000") as con:
        cur = await con.execute(
            "select ts, grp, username, model, requested_model, token_prefix, prompt_tokens, completion_tokens, "
            "cached_tokens, latency_ms, status, usage_quality, error_class, t_dispatched_ms, t_first_output_ms, "
            "case when stream is null then null when stream then 1 else 0 end, src_gateway, src_id "
            "from usage where ts >= %s and ts < %s order by ts desc limit %s",
            (int(since), int(until), int(limit)))
        return [tuple(r) for r in await cur.fetchall()]      # GROUP_WINDOW_COLS + (src_gateway, src_id)

