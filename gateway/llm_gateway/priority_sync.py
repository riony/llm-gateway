"""The priority tracker's history reads as plain functions of their inputs (history readiness,
docs/PRIORITY_HISTORY_READINESS.md). main.py wires them into the gateway's ledger loop with its
own readers; the two-gateway tests drive them directly against a disposable Postgres.

  local_read     this host's ledger and estimates, cursor by cursor; reaching the end of both
                 is what makes local history current
  shared_pass    both gateways' rows from Postgres: pages, the window's rows per source and
                 every gateway's mirror audit from ONE snapshot, so the tracker can tell
                 whether the pass read every window row the snapshot holds
  source_audit   this host proves its own Postgres mirror complete up to a cut, which is how
                 the other gateway knows it may trust this host's rows
"""
from __future__ import annotations

import asyncio
import logging
import re
import time

log = logging.getLogger("llm_gateway")


def scrub(e: BaseException, dsn: str | None) -> str:
    """The error type and a message without the DSN or a password (the DSN holds one)."""
    msg = str(e).replace(dsn, "<dsn>") if dsn else str(e)
    msg = re.sub(r"://[^@/\s]+@", "://***@", re.sub(r"password=\S+", "password=***", msg))
    return f"{type(e).__name__}: {msg}" if msg else type(e).__name__


async def local_read(tr, usage_db, page_rows: int) -> int:
    """One read of this host's ledger and estimates after the tracker's cursors (the first
    read replays the window). Raises on a read error; the caller records it."""
    after, est_after, since = tr.local_query()
    rows = await asyncio.to_thread(usage_db.rows_after, after, since, page_rows)
    est = await asyncio.to_thread(usage_db.estimates_after, est_after, since, page_rows)
    n = tr.ingest(rows) + tr.ingest_estimates(est)
    if n and tr.accounting["ledger_rows"] + tr.accounting["estimate_rows"] == n:
        log.info("priority: replayed %d ledger records since %s", n, since)
    if len(rows) < page_rows and len(est) < page_rows:
        tr.local_read_ok()                     # this read reached the ledger's end
    return n


async def shared_pass(tr, dsn: str, *, page_rows: int, timeout: float, retry_seconds: int,
                      snapshot, read_usage, read_estimates, read_cover) -> bool:
    """One shared pass (incremental, or the full window when due), paged, all of it under
    `timeout`. Pages already read stay counted if a later one fails; identities make the
    next pass's re-read free. True when every page was read."""
    t0 = time.monotonic()
    after, since, full = tr.shared_query()
    est_after = tr.shared_est_after()
    tr.shared_begin(full=full, since=since)
    got = {"pages": 0, "read": 0, "added": 0, "est_added": 0}
    cover = None

    async def _pass():
        nonlocal after, est_after, cover
        async with snapshot(dsn) as snap:
            while True:
                rows = await read_usage(snap, after, since, page_rows)
                got["pages"] += 1
                got["read"] += len(rows)
                got["added"] += tr.ingest_shared(rows)
                if len(rows) < page_rows:
                    break
                after = rows[-1][0]
            while True:                        # v0.3.66: the mirrored estimates, same deadline
                rows = await read_estimates(snap, est_after, since, page_rows)
                got["pages"] += 1
                got["read"] += len(rows)
                got["est_added"] += tr.ingest_shared_estimates(rows)
                if len(rows) < page_rows:
                    break
                est_after = rows[-1][0]
            cover = await read_cover(snap, since)

    try:
        await asyncio.wait_for(_pass(), timeout=timeout)
    except Exception as e:                     # incl. the overall timeout (TimeoutError)
        tr.shared_failed(scrub(e, dsn), seconds=round(time.monotonic() - t0, 3))
        log.warning("priority: shared history read failed (%s); next try in %d s",
                    type(e).__name__, retry_seconds)
        return False
    tr.shared_pass_ok(full=full, coverage=cover, since=since, seconds=round(time.monotonic() - t0, 3), **got)
    if cover is not None and not tr.history["shared"]["complete"]:
        log.warning("priority: shared pass (%s) missed window rows %s; next pass is full",
                    "full" if full else "incremental", tr.history["shared"]["gaps"])
    if got["added"]:
        log.info("priority: %d shared ledger records added (%s pass, %s)", got["added"],
                 "full" if full else "incremental", tr.history["shared"]["reason"])
    return True


async def source_audit(tr, usage_db, dsn: str, gateway_id: str, *, timeout: float, grace: int,
                       retry_seconds: int, audit, now: int | None = None) -> dict | None:
    """Prove this host's Postgres mirror holds every one of its usage and estimate rows in the
    window up to `grace` seconds ago (count and rowid sum on both sides) and publish the result
    (priority_sources). Writer dsn, bounded. The result, or None on failure."""
    tr.audit_started()
    t0 = time.monotonic()
    now = int(time.time()) if now is None else int(now)
    since, cut = tr.window_start(now), now - grace
    try:
        local = await asyncio.to_thread(usage_db.mirror_digest, since, cut)
        res = await asyncio.wait_for(audit(dsn, tr.local_source, gateway_id or "", since, cut, local, now),
                                     timeout=timeout)
    except Exception as e:                     # incl. the deadline
        tr.audit_failed(scrub(e, dsn), seconds=round(time.monotonic() - t0, 3))
        log.warning("priority: mirror audit failed (%s); next try in %d s", type(e).__name__, retry_seconds)
        return None
    res["seconds"] = round(time.monotonic() - t0, 3)
    tr.audit_ok(res)
    if not res["matched"]:
        log.warning("priority: mirror audit: Postgres lacks rows of this host (usage %d local / %d mirrored, "
                    "estimates %d / %d); verified through %s", res["local_usage"], res["pg_usage"],
                    res["local_estimates"], res["pg_estimates"], res["current_through"])
    return res
