"""B4 follow-up (schema v13, docs/B2_SLOTS.md section 3a): the priority cost of a request whose
gateway died survives the crash -- against a throwaway loopback Postgres (CI job test-postgres).

  CHARGE     freeing a dispatched / uncertain slot on evidence or by an operator writes ONE
             estimate in the same transaction: ('slot', generation), quality slot_release,
             the request id, the charge stored at acquire, dated at dispatch
  NEVER      a reservation is never charged (dead-holder cleanup, operator release); neither is
             the holder's own release (its gateway records the request itself)
  ATOMIC     a failure between the delete and the charge rolls both back: the slot is still
             held and nothing is charged; the retry charges exactly once
  RACE       competing releases of one generation (two gateways' reconcilers, an operator)
             charge exactly once; a stale generation charges nothing
  BOTH       two gateways' scorers reading the shared history agree; reported usage of the
             same request, arriving later, replaces the estimate on both
"""
import asyncio

import pytest

from test_db import DSN, _psql

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"
M = "glm-5.3"
CHARGE = {"grp": "scheme-users", "request_ref": "req_crash0001", "est_prompt_tokens": 1200,
          "est_max_tokens": None, "est_tokens": 21200}


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture(autouse=True)
def clean():
    from llm_gateway.db import migrate
    assert migrate(DSN) >= 13
    _psql("truncate scheme_slot_events, scheme_slots, scheme_accounts cascade")
    _psql("delete from priority_estimates where src_gateway = 'slot' or request_id like %s", ("req_crash%",))
    _psql("delete from usage where request_id like %s", ("req_crash%",))
    for acct, name in ((A, "alice"), (B, "bob")):
        _psql("insert into scheme_accounts (account_id, username) values (%s, %s)", (acct, name))


def _slot(state="uncertain", account=A, holder="gw-a", charge=CHARGE):
    """A slot of `account` in `state` (reserved / dispatched / uncertain); its generation."""
    from llm_gateway.db import slots as S
    gen = _run(S.acquire(DSN, account, M, request_id=holder.ljust(32, "0")[:32], holder=holder,
                         route="v1/chat/completions", charge=charge))
    if state in ("dispatched", "uncertain"):
        assert _run(S.mark_dispatched(DSN, account, M, gen, holder, "91000"))
    if state == "uncertain":
        assert _run(S.mark_uncertain(DSN, account, M, gen, holder, "holder_lost"))
    return gen


def _charges():
    return _psql("select src_gateway, src_id, grp, username, model, tokens, request_id, quality from "
                 "priority_estimates where src_gateway = 'slot' order by id")


def test_migration_is_v13_and_idempotent():
    from llm_gateway.db import migrate
    assert migrate(DSN) == migrate(DSN) >= 13


def test_release_on_evidence_charges_once_in_the_same_transaction():
    from llm_gateway.db import slots as S
    gen = _slot("uncertain")
    assert _run(S.release_with_evidence(DSN, A, M, gen, "job_gone", "gw-b"))
    assert _charges() == [("slot", gen, "scheme-users", A, M, 21200, "req_crash0001", "slot_release")]
    ev = _psql("select detail->>'charged_tokens' from scheme_slot_events where generation = %s "
               "and event = 'auto_released'", (gen,))
    assert ev == [("21200",)]
    assert not _run(S.release_with_evidence(DSN, A, M, gen, "job_gone", "gw-b"))      # a retry: nothing more
    assert len(_charges()) == 1


def test_operator_release_of_a_dispatched_slot_charges_once():
    from llm_gateway.db import slots as S
    gen = _slot("dispatched")
    got = _run(S.operator_release(DSN, A, M, gen, actor="op", reason="worker hung", evidence=None,
                                  state="dispatched"))
    assert got["charged_tokens"] == 21200 and len(_charges()) == 1


def test_reservations_and_the_holders_own_release_are_never_charged():
    from llm_gateway.db import slots as S
    gen = _slot("reserved")
    assert _run(S.operator_release(DSN, A, M, gen, actor="op", reason="stuck", evidence=None,
                                   state="reserved"))["charged_tokens"] == 0
    _slot("reserved", account=B)
    _psql("update scheme_slots set renewed_at = now() - interval '1 hour'")
    assert _run(S.reconcile_dead_holders(DSN, 60, "gw-b"))["auto_released"] == 1
    gen = _slot("dispatched")
    assert _run(S.release(DSN, A, M, gen, "gw-a"))                       # the request finished normally
    gen = _slot("dispatched", charge=None)                               # a slot written before v13
    assert _run(S.operator_release(DSN, A, M, gen, actor="op", reason="x", evidence="job gone",
                                   state="dispatched"))["charged_tokens"] == 0
    assert _charges() == []


def test_a_failure_while_settling_rolls_the_release_back(monkeypatch):
    from llm_gateway.db import slots as S
    gen = _slot("uncertain")

    async def boom(*a, **k):
        raise RuntimeError("gateway died mid-settlement")
    real = S._charge
    monkeypatch.setattr(S, "_charge", boom)
    with pytest.raises(S.SlotStoreError):
        _run(S.release_with_evidence(DSN, A, M, gen, "job_gone", "gw-b"))
    assert _psql("select state from scheme_slots where generation = %s", (gen,)) == [("uncertain",)]
    assert _charges() == []
    monkeypatch.setattr(S, "_charge", real)
    assert _run(S.release_with_evidence(DSN, A, M, gen, "job_gone", "gw-b"))
    assert len(_charges()) == 1


def test_competing_releases_charge_exactly_once():
    from llm_gateway.db import slots as S
    gen = _slot("uncertain")

    async def race():
        return await asyncio.gather(
            S.release_with_evidence(DSN, A, M, gen, "job_gone", "gw-a2"),
            S.release_with_evidence(DSN, A, M, gen, "job_gone", "gw-b"),
            S.operator_release(DSN, A, M, gen, actor="op", reason="r", evidence="job gone", state="uncertain"),
            return_exceptions=True)
    got = _run(race())
    assert sum(1 for g in got if g is True or isinstance(g, dict)) == 1, got
    assert len(_charges()) == 1
    stale = _run(S.operator_release(DSN, A, M, gen, actor="op", reason="r", evidence=None, state="uncertain"))
    assert stale is None and len(_charges()) == 1


def _tracker(source):
    from types import SimpleNamespace
    from llm_gateway.priority import PriorityTracker, parse_settings
    cfg = SimpleNamespace(priority=parse_settings({"mode": "enforce", "groups": ["scheme-users"]}),
                          admission_opt_out_groups=(), groups={"scheme-users": None},
                          shared_worker_groups=lambda g: (g,))
    t = PriorityTracker(cfg)
    t.local_source = source
    return t


def _read_shared(t):
    from llm_gateway.db.usage_read import read_estimates_after, read_usage_after
    import time
    since = int(time.time()) - 86400
    t.ingest_shared_estimates(_run(read_estimates_after(DSN, 0, since)))
    t.ingest_shared(_run(read_usage_after(DSN, 0, since)))


def test_both_gateways_see_the_charge_and_reported_usage_replaces_it():
    from llm_gateway.db import slots as S
    gen = _slot("uncertain")
    assert _run(S.release_with_evidence(DSN, A, M, gen, "job_gone", "gw-b"))
    a, b = _tracker("gw-a"), _tracker("gw-b")
    for t in (a, b):
        _read_shared(t)
    key = ("scheme-users", A, M)
    assert 20000 < a.score(key) <= 21200 and abs(a.score(key) - b.score(key)) < 1
    assert a.accounting["slot_release_estimates"] == 1 and a.accounting["slot_release_tokens"] == 21200
    # the stalled holder finishes after all and its reported usage lands in the shared ledger
    _psql("insert into usage (ts, username, grp, token_prefix, model, prompt_tokens, completion_tokens, "
          "cached_tokens, latency_ms, status, request_id, usage_quality, src_gateway, src_id) values "
          "(extract(epoch from now())::bigint, %s, 'scheme-users', 'lgu_x', %s, 100, 10, 0, 5, 200, "
          "'req_crash0001', 'reported', 'gw-a', 424242)", (A, M))
    fresh = _tracker("gw-c")                                    # a scorer reading both in one pass
    for t in (a, b, fresh):
        _read_shared(t)
        assert 139 < t.score(key) <= 140                        # 100 + 4 x 10, the estimate is gone
