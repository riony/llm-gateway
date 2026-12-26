"""Phase 2 lease CAS semantics — against the loopback throwaway Postgres only."""
import asyncio, os, time
import pytest
from test_db import DSN, _psql   # loopback guard + helper

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")


@pytest.fixture(autouse=True)
def clean():
    from llm_gateway.db import migrate
    migrate(DSN); _psql("truncate submit_leases")


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_first_acquire_wins_second_is_denied_with_holder_info():
    from llm_gateway.db import leases as L
    async def go():
        ok1, l1 = await L.acquire(DSN, "flash", "gateway-a.1", 60)
        ok2, l2 = await L.acquire(DSN, "flash", "STANDBY_HOST.2", 60)
        return ok1, l1, ok2, l2
    ok1, l1, ok2, l2 = _run(go())
    assert ok1 and l1.owner == "gateway-a.1" and l1.remaining > 50
    assert not ok2 and l2.owner == "gateway-a.1"          # denied, and told WHO holds it


def test_reacquire_by_owner_extends_and_release_only_by_owner():
    from llm_gateway.db import leases as L
    async def go():
        await L.acquire(DSN, "flash", "gateway-a.1", 5)
        ok, l = await L.acquire(DSN, "flash", "gateway-a.1", 60)        # our own -> extend
        stranger = await L.release(DSN, "flash", "STANDBY_HOST.2")
        mine = await L.release(DSN, "flash", "gateway-a.1")
        gone = await L.find(DSN, "flash")
        return ok, l.remaining, stranger, mine, gone
    ok, rem, stranger, mine, gone = _run(go())
    assert ok and rem > 50 and stranger is False and mine is True and gone is None


def test_expired_lease_is_taken_over():
    from llm_gateway.db import leases as L
    _psql("insert into submit_leases (served_name, slot, owner, expires_at) values ('flash',0,'dead.9', now() - interval '1 second')")
    async def go():
        assert await L.find(DSN, "flash") is None               # expired == not held
        return await L.acquire(DSN, "flash", "STANDBY_HOST.2", 60)
    ok, l = _run(go())
    assert ok and l.owner == "STANDBY_HOST.2"


def test_ten_concurrent_acquires_exactly_one_winner():
    """The property the file marker never had."""
    from llm_gateway.db import leases as L
    async def go():
        res = await asyncio.gather(*[L.acquire(DSN, "pro", f"gw.{i}", 60) for i in range(10)])
        return [ok for ok, _ in res]
    wins = _run(go())
    assert sum(wins) == 1, wins


def test_slots_are_independent():
    from llm_gateway.db import leases as L
    async def go():
        a = await L.acquire(DSN, "flash", "gateway-a.1", 60, slot=0)
        b = await L.acquire(DSN, "flash", "gateway-a.1", 60, slot=1)   # replica #2 can boot concurrently
        c = await L.acquire(DSN, "flash", "STANDBY_HOST.2", 60, slot=1)
        return a[0], b[0], c[0]
    assert _run(go()) == (True, True, False)


def test_orphan_reap_only_dead_pids_on_this_host():
    from llm_gateway.db import leases as L
    async def go():
        await L.acquire(DSN, "a", "hostA.111", 600)
        await L.acquire(DSN, "b", "hostA.222", 600)
        await L.acquire(DSN, "c", "hostB.333", 600)
        n = await L.reap_orphans(DSN, "hostA", pid_alive=lambda pid: pid == 222)
        return n, await L.find(DSN, "a"), (await L.find(DSN, "b")).owner, (await L.find(DSN, "c")).owner
    n, a, b, c = _run(go())
    assert n == 1 and a is None and b == "hostA.222" and c == "hostB.333"


def test_list_prefix_is_literal_and_skips_expired():
    from llm_gateway.db import leases as L
    _psql("insert into submit_leases (served_name, slot, owner, expires_at) "
          "values ('prewalltime_failed:3', 0, 'prewalltime-failed#x', now() - interval '1 second')")
    async def go():
        await L.acquire(DSN, "prewalltime_failed:1", "prewalltime-failed#a", 600)
        await L.acquire(DSN, "prewalltime_failed:2", "prewalltime-failed#b", 600)
        await L.acquire(DSN, "prewalltimeXfailed:9", "o", 600)       # '_' must not act as a wildcard
        await L.acquire(DSN, "replace:1", "o", 600)
        return [(l.served_name, l.owner) for l in await L.list_prefix(DSN, "prewalltime_failed:")]
    assert _run(go()) == [("prewalltime_failed:1", "prewalltime-failed#a"),
                          ("prewalltime_failed:2", "prewalltime-failed#b")]


def test_orphan_reap_keeps_a_pre_walltime_failure_record():
    """The record outlives the gateway process that failed (its op id embeds a dead pid)."""
    from llm_gateway.db import leases as L
    async def go():
        await L.acquire(DSN, "prewalltime_failed:5", "prewalltime-failed#hostA.111#ab", 600)
        await L.acquire(DSN, "replace:5", "hostA.111#ab", 600)
        n = await L.reap_orphans(DSN, "hostA", pid_alive=lambda pid: False)
        return n, await L.find(DSN, "prewalltime_failed:5"), await L.find(DSN, "replace:5")
    n, record, lease = _run(go())
    assert n == 1 and record is not None and lease is None


def test_fenced_acquire_writes_only_while_the_fence_is_held():
    from llm_gateway.db import leases as L
    async def go():
        await L.acquire(DSN, "replace:7", "op#1", 600)
        held = await L.acquire_fenced(DSN, "prewalltime_failed:7", "prewalltime-failed#op#1", 600,
                                      fence="replace:7", fence_owner="op#1", grp="g")
        other = await L.acquire_fenced(DSN, "prewalltime_failed:8", "prewalltime-failed#op#2", 600,
                                       fence="replace:7", fence_owner="op#2")
        return held, other, await L.find(DSN, "prewalltime_failed:8")
    held, other, missing = _run(go())
    assert held[0] and held[1].owner == "prewalltime-failed#op#1" and held[1].grp == "g"
    assert other == (False, None) and missing is None


def test_fenced_acquire_after_the_fence_expired_writes_nothing():
    from llm_gateway.db import leases as L
    _psql("insert into submit_leases (served_name, slot, owner, expires_at) "
          "values ('replace:7', 0, 'op#1', now() - interval '1 second')")
    async def go():
        res = await L.acquire_fenced(DSN, "prewalltime_failed:7", "prewalltime-failed#op#1", 600,
                                     fence="replace:7", fence_owner="op#1")
        return res, await L.find(DSN, "prewalltime_failed:7")
    assert _run(go()) == ((False, None), None)


def test_fenced_acquire_reports_another_holder():
    from llm_gateway.db import leases as L
    async def go():
        await L.acquire(DSN, "replace:7", "op#1", 600)
        await L.acquire(DSN, "prewalltime_failed:7", "prewalltime-failed#op#0", 600)
        return await L.acquire_fenced(DSN, "prewalltime_failed:7", "prewalltime-failed#op#1", 600,
                                      fence="replace:7", fence_owner="op#1")
    ok, holder = _run(go())
    assert not ok and holder.owner == "prewalltime-failed#op#0"


@pytest.mark.parametrize("change", ["update submit_leases set owner = 'op#2' where served_name = 'replace:7'",
                                    "delete from submit_leases where served_name = 'replace:7'"])
def test_fenced_acquire_waits_for_a_fence_change_in_progress_then_writes_nothing(change):
    """The fence is read under a row lock (review of 26b7f51): a takeover or release of the
    fence that is not committed yet makes the write wait, and once it commits the write sees
    it and writes nothing. A plain read would see the old owner and write at once."""
    import psycopg
    from llm_gateway.db import leases as L
    async def go():
        await L.acquire(DSN, "replace:7", "op#1", 600)
        async with await psycopg.AsyncConnection.connect(DSN) as other:          # one open transaction
            await other.execute(change)
            write = asyncio.create_task(L.acquire_fenced(
                DSN, "prewalltime_failed:7", "prewalltime-failed#op#1", 600, fence="replace:7", fence_owner="op#1"))
            await asyncio.sleep(1.0)
            waited = not write.done()
            await other.commit()
            res = await asyncio.wait_for(write, 15)
        return waited, res, await L.find(DSN, "prewalltime_failed:7")
    waited, res, record = _run(go())
    assert waited and res == (False, None) and record is None


def test_unreachable_db_raises_lease_error_not_something_else():
    from llm_gateway.db import leases as L
    with pytest.raises(L.LeaseError):
        _run(L.acquire("postgresql://nobody@127.0.0.1:1/none", "x", "o", 5))


# ------------------------------------------ registry wrappers (dual mode) ----
from unittest.mock import AsyncMock, patch
from test_rbac import test_env  # noqa: F401


def _registry(test_env, mode):
    from llm_gateway.workers import WorkerRegistry
    cfg = test_env["cfg"]; cfg.postgres_dsn = DSN; cfg.submit_lease_mode = mode
    cfg.gateway_id = "hostT.4242"; cfg.cold_start_max_seconds = 30
    reg = WorkerRegistry(cfg=cfg, ssh=AsyncMock())
    return reg


def test_shadow_marker_is_authoritative_and_disagreement_is_counted(test_env):
    from llm_gateway.db import leases as L
    reg = _registry(test_env, "shadow")
    async def go():
        # marker says nothing pending; lease says a peer holds it -> disagree, marker wins
        await L.acquire(DSN, "glm-5.2", "peer.1", 60)
        with patch.object(reg, "_marker_find", AsyncMock(return_value=None)):
            pending = await reg.find_pending_submit("glm-5.2")
        # marker claim proceeds in shadow even though the lease is denied (logged as ERROR)
        with patch.object(reg, "_marker_claim", AsyncMock(return_value={"gateway_id": "hostT.4242"})):
            payload = await reg.claim_submit_marker("glm-5.2")
        return pending, payload, reg.lease_stats
    pending, payload, st = _run(go())
    assert pending is None and payload["lease"] == "denied"
    assert st["mode"] == "shadow" and st["disagree"] == 1 and st["acquire_denied"] == 1


def test_enforce_denied_raises_and_pending_reports_lease_holder(test_env):
    from llm_gateway.db import leases as L
    from llm_gateway.workers import SubmitLeaseHeld
    reg = _registry(test_env, "enforce")
    async def go():
        await L.acquire(DSN, "glm-5.2", "peer.1", 60)
        with patch.object(reg, "_marker_find", AsyncMock(return_value=None)):
            pending = await reg.find_pending_submit("glm-5.2")      # lease authoritative
        with patch.object(reg, "_marker_claim", AsyncMock()) as mc:
            try:
                await reg.claim_submit_marker("glm-5.2"); raised = None
            except SubmitLeaseHeld as e:
                raised = e
            assert mc.await_count == 0                                # never wrote a marker
        return pending, raised
    pending, raised = _run(go())
    assert pending["gateway_id"] == "peer.1" and pending["via"] == "lease"
    assert raised is not None and raised.holder["gateway_id"] == "peer.1"


def test_enforce_acquire_then_release_clears_both(test_env):
    from llm_gateway.db import leases as L
    reg = _registry(test_env, "enforce")
    async def go():
        # v0.3.47: the lease owner is <gateway_id>#<claim_id>, and the marker payload
        # carries that claim id (the store's own _marker_claim always sets one).
        with patch.object(reg, "_marker_claim",
                          AsyncMock(side_effect=lambda served, claim_id=None:
                                    {"gateway_id": "hostT.4242", "claim_id": claim_id})), \
             patch.object(reg, "_marker_release", AsyncMock()) as mr:
            p = await reg.claim_submit_marker("glm-5.2")
            held = await L.find(DSN, "glm-5.2")
            await reg.release_submit_marker("glm-5.2", p)
            return p, held.owner, await L.find(DSN, "glm-5.2"), mr.await_count
    p, owner, after, released = _run(go())
    assert p["lease"] == "acquired" and owner == f"hostT.4242#{p['claim_id']}"
    assert after is None and released == 1


def test_enforce_db_unreachable_refuses_claim_but_can_read_existing_marker(test_env):
    from llm_gateway.job_control import ControlUnavailable
    reg = _registry(test_env, "enforce")
    reg.cfg.postgres_dsn = "postgresql://nobody@127.0.0.1:1/none"
    async def go():
        with patch.object(reg, "_marker_find", AsyncMock(return_value={"gateway_id": "x"})), \
             patch.object(reg, "_marker_claim", AsyncMock()) as claim:
            assert await reg.find_pending_submit("glm-5.2") == {"gateway_id": "x"}
            with pytest.raises(ControlUnavailable):
                await reg.claim_submit_marker("glm-5.2")
            claim.assert_not_awaited()
    _run(go())


# Gateway containment probes use this disposable store, never the replica.
def test_job_control_probe_preserves_every_lease():
    from llm_gateway.job_control import probe_writable
    from llm_gateway.db import leases as L
    _run(L.acquire(DSN, "existing", "test.1", 60))
    before = _psql("select * from submit_leases")
    _run(probe_writable(DSN))
    assert _psql("select * from submit_leases") == before


def test_job_control_probe_rejects_read_only_transaction(monkeypatch):
    import psycopg
    from llm_gateway.job_control import probe_writable
    connect = psycopg.AsyncConnection.connect
    async def readonly(*args, **kwargs):
        kwargs['options'] += ' -c default_transaction_read_only=on'
        return await connect(*args, **kwargs)
    monkeypatch.setattr(psycopg.AsyncConnection, 'connect', readonly)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        _run(probe_writable(DSN))


def test_job_control_probe_lock_wait_is_bounded():
    import psycopg
    from llm_gateway.job_control import probe_writable
    with psycopg.connect(DSN) as conn:
        conn.execute("lock table submit_leases in access exclusive mode")
        started = time.monotonic()
        with pytest.raises(psycopg.errors.LockNotAvailable):
            _run(probe_writable(DSN))
        assert time.monotonic() - started < 3
        conn.rollback()
