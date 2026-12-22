"""Phase B slice B2.1 -- account-wide concurrency slots (schema v12, docs/B2_SLOTS.md).

Same conventions as db/scheme.py: a short-lived connection per call with hard connect, lock
and statement bounds; every failure surfaces as SlotStoreError, so "the store cannot answer"
is never confused with "the slot is taken". Every write is a compare-and-set: the holder's own
writes on (account, model, generation, holder), the reconciler's and the operator's on
(account, model, generation, state). Database time only.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

log = logging.getLogger("llm_gateway.db.slots")
CONNECT_TIMEOUT = 3
LOCK_TIMEOUT_MS = 2000
STATEMENT_TIMEOUT_MS = 5000
IDLE_IN_TRANSACTION_MS = 10000
_OPTIONS = (f"-c lock_timeout={LOCK_TIMEOUT_MS} -c statement_timeout={STATEMENT_TIMEOUT_MS} "
            f"-c idle_in_transaction_session_timeout={IDLE_IN_TRANSACTION_MS}")
_COLUMNS = ("account_id, model, request_id, generation, holder, state, route, worker, "
            "extract(epoch from now() - acquired_at)::float8, "
            "extract(epoch from now() - renewed_at)::float8, uncertain_reason")


class SlotStoreError(Exception):
    """Store unreachable or a statement failed. Never 'the slot is taken'."""


@dataclass(frozen=True)
class Held:
    """The slot is taken: what the refused request is told (its own account's slot)."""
    state: str
    age_seconds: float


async def _conn(dsn: str, *, autocommit: bool = True):
    import psycopg
    return await psycopg.AsyncConnection.connect(dsn, autocommit=autocommit, connect_timeout=CONNECT_TIMEOUT,
                                                 application_name="llm-gateway:slots", options=_OPTIONS)


def _err(e: Exception) -> SlotStoreError:
    return SlotStoreError((str(e).splitlines() or [type(e).__name__])[0][:300])


def _row(r) -> dict:
    return {"account_id": str(r[0]), "model": r[1], "request_id": r[2], "generation": int(r[3]),
            "holder": r[4], "state": r[5], "route": r[6], "worker": r[7],
            "age_seconds": round(float(r[8]), 1), "renewed_ago_seconds": round(float(r[9]), 1),
            "uncertain_reason": r[10]}


async def _event(con, account_id, model, request_id, generation, event: str, actor: str, detail: dict) -> None:
    await con.execute("insert into scheme_slot_events (account_id, model, request_id, generation, event, actor, detail) "
                      "values (%s, %s, %s, %s, %s, %s, %s::jsonb)",
                      (account_id, model, request_id, generation, event, actor, json.dumps(detail, sort_keys=True)))


async def acquire(dsn: str, account_id: str, model: str, *, request_id: str, holder: str, route: str,
                  charge: dict | None = None):
    """The generation (int) if this request now holds the slot, else Held. A slot released
    between the refused insert and the read is tried again (bounded). `charge` (schema v13):
    the numbers a crash release charges -- grp, request_ref, est_prompt_tokens,
    est_max_tokens, est_tokens; never content."""
    c = charge or {}
    try:
        async with await _conn(dsn) as con:
            for _ in range(3):
                cur = await con.execute(
                    "insert into scheme_slots (account_id, model, request_id, generation, holder, state, route, "
                    "grp, request_ref, est_prompt_tokens, est_max_tokens, est_tokens) "
                    "values (%s, %s, %s, nextval('scheme_slot_generation'), %s, 'reserved', %s, %s, %s, %s, %s, %s) "
                    "on conflict (account_id, model) do nothing returning generation",
                    (account_id, model, request_id, holder, route, c.get("grp"), c.get("request_ref"),
                     c.get("est_prompt_tokens"), c.get("est_max_tokens"), c.get("est_tokens")))
                row = await cur.fetchone()
                if row is not None:
                    return int(row[0])
                cur = await con.execute(
                    "select state, extract(epoch from now() - acquired_at)::float8 from scheme_slots "
                    "where account_id = %s and model = %s", (account_id, model))
                held = await cur.fetchone()
                if held is not None:
                    return Held(state=held[0], age_seconds=float(held[1]))
            raise SlotStoreError("slot changed hands repeatedly during acquire")
    except SlotStoreError:
        raise
    except Exception as e:
        raise _err(e) from e


async def mark_dispatched(dsn: str, account_id: str, model: str, generation: int, holder: str, worker: str) -> bool:
    """Write-ahead, before the upstream send. False: the slot is no longer this holder's
    reserved slot (an operator released it) -- the request must not be sent."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute(
                "update scheme_slots set state = 'dispatched', dispatched_at = now(), worker = %s, renewed_at = now() "
                "where account_id = %s and model = %s and generation = %s and holder = %s and state = 'reserved'",
                (worker, account_id, model, generation, holder))
            return cur.rowcount == 1
    except Exception as e:
        raise _err(e) from e


async def release(dsn: str, account_id: str, model: str, generation: int, holder: str) -> bool:
    """The holder's release. False: already gone, or fenced (not this holder's generation)."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute(
                "delete from scheme_slots where account_id = %s and model = %s and generation = %s and holder = %s",
                (account_id, model, generation, holder))
            return cur.rowcount == 1
    except Exception as e:
        raise _err(e) from e


async def mark_uncertain(dsn: str, account_id: str, model: str, generation: int, holder: str, reason: str) -> bool:
    """The holder lost the upstream before its end: the slot stays held until evidence."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            cur = await con.execute(
                "update scheme_slots set state = 'uncertain', uncertain_reason = %s "
                "where account_id = %s and model = %s and generation = %s and holder = %s "
                "and state in ('reserved', 'dispatched') returning request_id, request_ref",
                (reason[:200], account_id, model, generation, holder))
            row = await cur.fetchone()
            if row is not None:
                await _event(con, account_id, model, row[0], generation, "uncertain", holder,
                             {"reason": reason[:200], "request_ref": row[1]})
            await con.commit()
            return row is not None
    except Exception as e:
        raise _err(e) from e


async def renew(dsn: str, holder: str, request_ids: list[str]) -> int:
    """Liveness of the requests this gateway instance still owns -- only those, by request id
    (review of ef032d4, finding 5): a row nobody owns any more (an acquire whose reply was
    lost) stops being renewed and ages out. Never releases anything."""
    if not request_ids:
        return 0
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("update scheme_slots set renewed_at = now() "
                                    "where holder = %s and request_id = any(%s)", (holder, list(request_ids)))
            return cur.rowcount
    except Exception as e:
        raise _err(e) from e


async def release_attempt(dsn: str, account_id: str, model: str, request_id: str, holder: str) -> bool:
    """An acquire whose outcome is unknown (the reply was lost): whatever it inserted was never
    dispatched -- no request ever held it -- so it goes. True when the store answered
    (row removed or never there), whichever it was."""
    try:
        async with await _conn(dsn) as con:
            await con.execute(
                "delete from scheme_slots where account_id = %s and model = %s and request_id = %s "
                "and holder = %s and state = 'reserved'", (account_id, model, request_id, holder))
            return True
    except Exception as e:
        raise _err(e) from e


async def reconcile_dead_holders(dsn: str, dead_seconds: float, actor: str) -> dict:
    """Rows whose holder stopped renewing: a RESERVED one was provably never dispatched
    (dispatch is write-ahead) and is released; a DISPATCHED one becomes uncertain."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            cur = await con.execute(
                "delete from scheme_slots where state = 'reserved' and renewed_at < now() - make_interval(secs => %s) "
                "returning account_id, model, request_id, generation, holder, request_ref", (dead_seconds,))
            freed = await cur.fetchall()
            for a, m, rid, gen, h, ref in freed:
                await _event(con, a, m, rid, gen, "auto_released", actor,
                             {"evidence": "holder_dead_never_dispatched", "holder": h, "request_ref": ref})
            cur = await con.execute(
                "update scheme_slots set state = 'uncertain', uncertain_reason = 'holder_lost' "
                "where state = 'dispatched' and renewed_at < now() - make_interval(secs => %s) "
                "returning account_id, model, request_id, generation, holder, request_ref", (dead_seconds,))
            lost = await cur.fetchall()
            for a, m, rid, gen, h, ref in lost:
                await _event(con, a, m, rid, gen, "uncertain", actor,
                             {"reason": "holder_lost", "holder": h, "request_ref": ref})
            await con.commit()
            return {"auto_released": len(freed), "uncertain": len(lost)}
    except Exception as e:
        raise _err(e) from e


async def uncertain_slots(dsn: str) -> list[dict]:
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute(f"select {_COLUMNS} from scheme_slots where state = 'uncertain' order by acquired_at")
            return [_row(r) for r in await cur.fetchall()]
    except Exception as e:
        raise _err(e) from e


_FREED = ("request_id, state, worker, holder, grp, request_ref, est_tokens, "
          "extract(epoch from coalesce(dispatched_at, acquired_at))::bigint")


async def _charge(con, account_id: str, model: str, generation: int, freed) -> int:
    """B4 follow-up (schema v13): the freed slot's priority charge, in the releasing
    transaction. Only a slot that was dispatched (or uncertain) is charged, never a
    reservation; at most once per generation (the unique ('slot', generation) key, and only
    the transaction whose delete found the row gets here). Returns the tokens charged."""
    _rid, state, _worker, _holder, grp, ref, tokens, at = freed
    if state not in ("dispatched", "uncertain") or not grp or not tokens or int(tokens) <= 0:
        return 0
    cur = await con.execute(
        "insert into priority_estimates (ts, grp, username, model, tokens, src_gateway, src_id, request_id, quality) "
        "values (%s, %s, %s, %s, %s, 'slot', %s, %s, 'slot_release') "
        "on conflict (src_gateway, src_id) where src_id is not null do nothing",
        (int(at), grp, str(account_id), model, int(tokens), int(generation), ref))
    return int(tokens) if cur.rowcount == 1 else 0


async def release_with_evidence(dsn: str, account_id: str, model: str, generation: int, evidence: str,
                                actor: str) -> bool:
    """An UNCERTAIN slot whose execution is proven over (e.g. the worker's job finished). Its
    priority charge is written in the same transaction (_charge)."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            cur = await con.execute(
                "delete from scheme_slots where account_id = %s and model = %s and generation = %s "
                f"and state = 'uncertain' returning {_FREED}",
                (account_id, model, generation))
            row = await cur.fetchone()
            if row is not None:
                charged = await _charge(con, account_id, model, generation, row)
                await _event(con, account_id, model, row[0], generation, "auto_released", actor,
                             {"evidence": evidence, "worker": row[2], "charged_tokens": charged,
                              "request_ref": row[5]})
            await con.commit()
            return row is not None
    except Exception as e:
        raise _err(e) from e


async def list_slots(dsn: str, account_id: str | None = None) -> list[dict]:
    try:
        async with await _conn(dsn) as con:
            if account_id is None:
                cur = await con.execute(f"select {_COLUMNS} from scheme_slots order by acquired_at")
            else:
                cur = await con.execute(f"select {_COLUMNS} from scheme_slots where account_id = %s order by model",
                                        (account_id,))
            return [_row(r) for r in await cur.fetchall()]
    except Exception as e:
        raise _err(e) from e


async def counts(dsn: str) -> dict:
    """Rows by state and the oldest uncertain age, for /health."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute(
                "select state, count(*), max(extract(epoch from now() - acquired_at))::float8 "
                "from scheme_slots group by state")
            out = {"reserved": 0, "dispatched": 0, "uncertain": 0, "oldest_uncertain_seconds": None}
            for state, n, oldest in await cur.fetchall():
                out[state] = int(n)
                if state == "uncertain":
                    out["oldest_uncertain_seconds"] = round(float(oldest), 1)
            return out
    except Exception as e:
        raise _err(e) from e


async def operator_release(dsn: str, account_id: str, model: str, generation: int, *, actor: str, reason: str,
                           evidence: str | None, state: str) -> dict | None:
    """Fenced by the generation AND the state the operator saw and confirmed (review of
    ef032d4, finding 3: a reserved slot that dispatched during the prompt must not go on the
    reserved-slot confirmation). Without evidence it is recorded as overriding the
    one-request guarantee. None: the slot changed or is gone."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            cur = await con.execute(
                "delete from scheme_slots where account_id = %s and model = %s and generation = %s and state = %s "
                f"returning {_FREED}", (account_id, model, generation, state))
            row = await cur.fetchone()
            charged = 0
            if row is not None:
                charged = await _charge(con, account_id, model, generation, row)
                await _event(con, account_id, model, row[0], generation, "operator_released", actor,
                             {"reason": reason[:300], "evidence": evidence, "state_was": row[1], "worker": row[2],
                              "holder": row[3], "overrides_guarantee": evidence is None and row[1] != "reserved",
                              "charged_tokens": charged, "request_ref": row[5]})
            await con.commit()
            return None if row is None else {"request_id": row[0], "state_was": row[1], "worker": row[2],
                                             "charged_tokens": charged}
    except Exception as e:
        raise _err(e) from e
