"""Phase B slice B2.1: the slot store (schema v12) against a throwaway loopback Postgres (CI job
test-postgres; refuses anything else, like test_db.py).

  RACE       many simultaneous acquires of one key: exactly one holder; the rest see it held
  FENCE      generations never repeat; every holder write is a compare-and-set, so a stale
             holder cannot dispatch, release or mark the next holder's slot
  DEAD       a dead holder's reserved rows are released (never dispatched), its dispatched
             rows become uncertain; both leave an event
  EVIDENCE   only an uncertain slot is released with evidence
  OPERATOR   fenced by the generation AND state shown; recorded as overriding the guarantee
             when there is no evidence and the slot was sent; a reserved slot that dispatches
             during the confirmation is not released (review of ef032d4, finding 3)
  ORPHAN     an acquire whose reply was lost is removed by its request id, and renewals touch
             only live requests, so an orphan ages out (review of ef032d4, finding 5)
"""
import asyncio

import pytest

from test_db import DSN, _psql

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture(autouse=True)
def clean():
    from llm_gateway.db import migrate
    assert migrate(DSN) >= 12 and migrate(DSN) >= 12
    _psql("truncate scheme_slot_events, scheme_slots, scheme_accounts cascade")
    for acct, name in ((A, "alice"), (B, "bob")):
        _psql("insert into scheme_accounts (account_id, username) values (%s, %s)", (acct, name))


def _acq(holder="gw-a", account=A, model="glm-5.3"):
    from llm_gateway.db import slots as S
    return _run(S.acquire(DSN, account, model, request_id=holder.ljust(32, "0")[:32], holder=holder,
                          route="v1/chat/completions"))


def test_migration_is_v12_and_idempotent():
    from llm_gateway.db import migrate
    assert migrate(DSN) == migrate(DSN) >= 12


def test_simultaneous_acquires_have_exactly_one_winner():
    from llm_gateway.db import slots as S

    async def race():
        return await asyncio.gather(*[S.acquire(DSN, A, "glm-5.3", request_id=f"{i:032d}", holder=f"gw-{i}",
                                                route="v1/chat/completions") for i in range(12)])
    got = _run(race())
    winners = [g for g in got if isinstance(g, int)]
    assert len(winners) == 1 and all(isinstance(g, S.Held) and g.state == "reserved"
                                     for g in got if not isinstance(g, int))
    assert _psql("select count(*) from scheme_slots")[0][0] == 1


def test_generations_never_repeat_and_holder_writes_are_fenced():
    from llm_gateway.db import slots as S
    g1 = _acq("gw-a")
    assert _run(S.mark_dispatched(DSN, A, "glm-5.3", g1, "gw-b", "91000.PBS_SERVER")) is False   # not the holder
    assert _run(S.mark_dispatched(DSN, A, "glm-5.3", g1, "gw-a", "91000.PBS_SERVER")) is True
    assert _run(S.mark_dispatched(DSN, A, "glm-5.3", g1, "gw-a", "91000.PBS_SERVER")) is False   # no longer reserved
    assert _run(S.release(DSN, A, "glm-5.3", g1, "gw-a")) is True
    g2 = _acq("gw-a")
    assert g2 > g1
    # the old generation can no longer touch the new holder's slot
    assert _run(S.release(DSN, A, "glm-5.3", g1, "gw-a")) is False
    assert _run(S.mark_uncertain(DSN, A, "glm-5.3", g1, "gw-a", "late")) is False
    assert _psql("select generation, state from scheme_slots")[0] == (g2, "reserved")


def test_uncertain_is_held_and_recorded():
    from llm_gateway.db import slots as S
    g = _acq()
    _run(S.mark_dispatched(DSN, A, "glm-5.3", g, "gw-a", "91000.PBS_SERVER"))
    assert _run(S.mark_uncertain(DSN, A, "glm-5.3", g, "gw-a", "upstream read failed: ReadError")) is True
    held = _acq("gw-b")
    assert isinstance(held, S.Held) and held.state == "uncertain"
    assert _psql("select event, detail->>'reason' from scheme_slot_events") == [("uncertain", "upstream read failed: ReadError")]


def test_dead_holders_are_reconciled_with_events():
    from llm_gateway.db import slots as S
    g1 = _acq("gw-dead", account=A)
    _run(S.mark_dispatched(DSN, A, "glm-5.3", g1, "gw-dead", "91000.PBS_SERVER"))
    _acq("gw-dead", account=B)                                    # reserved, never sent
    _acq("gw-live", account=A, model="qwen3.8-27b-fp8")
    _psql("update scheme_slots set renewed_at = now() - interval '1 hour' where holder = 'gw-dead'")
    assert _run(S.renew(DSN, "gw-live", ["gw-live".ljust(32, "0")])) == 1
    got = _run(S.reconcile_dead_holders(DSN, 120, "gw-live"))
    assert got == {"auto_released": 1, "uncertain": 1}
    rows = dict(((r[0], r[1]), r[2]) for r in _psql("select account_id::text, model, state from scheme_slots"))
    assert rows == {(A, "glm-5.3"): "uncertain", (A, "qwen3.8-27b-fp8"): "reserved"}
    ev = sorted(r[0] for r in _psql("select event from scheme_slot_events"))
    assert ev == ["auto_released", "uncertain"]
    assert _run(S.reconcile_dead_holders(DSN, 120, "gw-live")) == {"auto_released": 0, "uncertain": 0}


def test_evidence_releases_only_uncertain_slots():
    from llm_gateway.db import slots as S
    g = _acq()
    _run(S.mark_dispatched(DSN, A, "glm-5.3", g, "gw-a", "91000.PBS_SERVER"))
    assert _run(S.release_with_evidence(DSN, A, "glm-5.3", g, "job 91000 finished", "gw-a")) is False
    _run(S.mark_uncertain(DSN, A, "glm-5.3", g, "gw-a", "holder_lost"))
    assert [s["worker"] for s in _run(S.uncertain_slots(DSN))] == ["91000.PBS_SERVER"]
    assert _run(S.release_with_evidence(DSN, A, "glm-5.3", g, "job 91000 finished", "gw-b")) is True
    assert _psql("select count(*) from scheme_slots")[0][0] == 0


def test_operator_release_is_fenced_and_audited():
    from llm_gateway.db import slots as S
    g = _acq()
    _run(S.mark_dispatched(DSN, A, "glm-5.3", g, "gw-a", "91000.PBS_SERVER"))
    assert _run(S.operator_release(DSN, A, "glm-5.3", g + 1, actor="admin:x", reason="r", evidence=None,
                                   state="dispatched")) is None
    assert _run(S.operator_release(DSN, A, "glm-5.3", g, actor="admin:x", reason="r", evidence=None,
                                   state="reserved")) is None            # not the state confirmed
    out = _run(S.operator_release(DSN, A, "glm-5.3", g, actor="admin:x", reason="stuck", evidence=None,
                                  state="dispatched"))
    assert out["state_was"] == "dispatched"
    ev = _psql("select event, actor, detail->>'overrides_guarantee' from scheme_slot_events")
    assert ev == [("operator_released", "admin:x", "true")]


def test_counts_and_listing():
    from llm_gateway.db import slots as S
    g = _acq(account=A)
    _run(S.mark_dispatched(DSN, A, "glm-5.3", g, "gw-a", "91000.PBS_SERVER"))
    _acq(account=B)
    c = _run(S.counts(DSN))
    assert (c["reserved"], c["dispatched"], c["uncertain"]) == (1, 1, 0)
    mine = _run(S.list_slots(DSN, A))
    assert [(s["model"], s["state"], s["worker"]) for s in mine] == [("glm-5.3", "dispatched", "91000.PBS_SERVER")]
    assert len(_run(S.list_slots(DSN))) == 2


def test_a_slot_that_dispatches_during_the_operators_prompt_is_not_released(monkeypatch):
    from types import SimpleNamespace
    from llm_gateway import scheme_cli as CLI
    from llm_gateway.db import slots as S
    g = _acq()
    monkeypatch.setattr(CLI, "_dsn", lambda args: DSN)
    monkeypatch.setattr(CLI, "_resolve_account", lambda dsn, a: {"account_id": A, "username": "alice"})
    monkeypatch.setattr(CLI, "_actor", lambda: "admin:test")
    prompts = []

    def confirm(prompt):                       # the request is sent while the operator reads
        prompts.append(prompt)
        assert _run(S.mark_dispatched(DSN, A, "glm-5.3", g, "gw-a", "91000.PBS_SERVER"))
        return "yes"
    monkeypatch.setattr("builtins.input", confirm)
    args = SimpleNamespace(account=A, model="glm-5.3", evidence=None, reason="unsent reservation", yes=False)
    assert CLI.cmd_slot_release(None, args) == 3 and len(prompts) == 1
    assert _psql("select state from scheme_slots") == [("dispatched",)]
    assert _psql("select count(*) from scheme_slot_events")[0][0] == 0


def test_renew_touches_only_live_requests():
    from llm_gateway.db import slots as S
    _acq("gw-a", account=A)
    _acq("gw-a", account=B)
    _psql("update scheme_slots set renewed_at = now() - interval '1 hour'")
    assert _run(S.renew(DSN, "gw-a", ["gw-a".ljust(32, "0")[:32]])) == 2   # both rows share the test rid
    _psql("update scheme_slots set renewed_at = now() - interval '1 hour'")
    assert _run(S.renew(DSN, "gw-a", [])) == 0
    assert _run(S.renew(DSN, "gw-a", ["x" * 32])) == 0


def test_an_acquire_whose_reply_was_lost_is_reclaimed(monkeypatch):
    from llm_gateway import slots as M
    from llm_gateway.db import slots as S
    original = S.acquire

    async def lost_reply(*a, **kw):
        result = await original(*a, **kw)
        await asyncio.sleep(10)
        return result
    monkeypatch.setattr(S, "acquire", lost_reply)

    async def go():
        svc = M.SlotService(M.SlotSettings(mode="enforce", store_seconds=0.5), DSN, holder="gw-live")
        with pytest.raises(M.SlotRefused):
            await svc.acquire(A, "glm-5.3", "v1/chat/completions", "sglang")
        assert not svc._active and _psql("select count(*) from scheme_slots")[0][0] == 1
        await svc.tick()
    asyncio.run(go())
    assert _psql("select count(*) from scheme_slots")[0][0] == 0
