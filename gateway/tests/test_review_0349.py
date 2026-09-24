"""v0.3.49 regression tests for the 2026-09-18 review of v0.3.48.

1 "not ready right now" is not "never served"; 2 the last-worker guard is group-scoped;
3 the predecessor can die DURING the rollback drain; 4 the local marker cache follows what
was just published; 5 cleanup survives a cancelled caller and stays tracked; 6 a marker
delete that exits non-zero is a failure.
No cluster, no Postgres, no network."""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway import workers as W
from llm_gateway.db import leases as L
from llm_gateway.workers import WorkerRegistry
from test_review_0344 import _cfg, _wi  # noqa: F401
from test_review_0348 import FakeLeases, _lease_registry  # noqa: F401

_real_sleep = asyncio.sleep


def _run(c):
    return asyncio.run(c)


def _st(**kw):
    st = {"old": "90000", "new": "90001", "served": "glm-5.3", "models": ["glm-5.3"],
          "group": "gateway-admin", "phase": "draining", "op": "gw#op"}
    st.update(kw)
    return st


def _reg(cache, **cfgkw):
    reg = WorkerRegistry(cfg=_cfg(**cfgkw), ssh=SimpleNamespace())
    reg.refresh = AsyncMock(return_value=cache)
    reg._replace_extend = AsyncMock(return_value=True)
    reg._replace_marker_write = AsyncMock(return_value=True)
    reg._peer_inflight = AsyncMock(return_value=(0, []))
    reg._qdel = AsyncMock(return_value=(0, ""))
    return reg


OLD = {"90000": _wi(90000)}
NEW = {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")}


# ============================================================ 1: evidence, not absence
def test_a_successor_that_never_served_is_cancelled_outright():
    reg = _reg(dict(OLD))
    st = _st(phase="booting")
    _run(reg._roll_back_successor(st, 300, []))
    reg._qdel.assert_awaited_once_with("90001")
    assert st["successor"].startswith("cancelled before it served")
    reg._replace_marker_write.assert_not_called()


@pytest.mark.parametrize("evidence", ["cutover", "local inflight", "peer inflight", "unreachable peer"])
def test_a_successor_that_may_have_served_takes_the_coordinated_path(evidence):
    """Its registry entry is gone, but something says it served: drain and publish first."""
    reg = _reg(dict(OLD))
    st = _st()
    if evidence == "cutover":
        st["successor_ready_at"] = "2026-09-18T09:00:00+00:00"
    elif evidence == "local inflight":
        reg._inflight["90001"] = 2
    elif evidence == "peer inflight":
        reg._peer_inflight = AsyncMock(side_effect=lambda jid, urls: (2, []) if jid == "90001" else (0, []))
    else:
        reg._peer_inflight = AsyncMock(return_value=(0, ["https://standby/health"]))
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        _run(reg._roll_back_successor(st, 0, ["https://standby/health"]))
    assert st["phase"] == "rolling_back"
    reg._replace_marker_write.assert_awaited()                       # published before anything
    reg._qdel.assert_awaited_once_with("90001")
    assert st["successor"].startswith("cancelled after drain")


# ============================================================ 2: group-scoped alternatives
def _other_group_worker(jid, group, served="glm-5.3"):
    w = _wi(jid, served=served, group=group, started="2026-09-18T00:00:00+08:00")
    return w


def test_another_groups_worker_is_not_an_alternative():
    """The reviewer's tenants: A's successor must not be cancelled because B has one."""
    cache = {"90001": _other_group_worker(90001, "tenant-A"), "3": _other_group_worker(3, "tenant-B")}
    reg = _reg(cache, shared_worker_groups=lambda g: {g})
    st = _st(group="tenant-A", successor_ready_at="earlier")
    _run(reg._roll_back_successor(st, 300, []))
    reg._qdel.assert_not_called()
    assert st["successor"].startswith("kept: the only ready worker tenant-A can use")
    assert "90001" not in reg._reserved


def test_a_consented_providers_worker_is_an_alternative():
    cache = {"90001": _other_group_worker(90001, "tenant-A"), "3": _other_group_worker(3, "provider")}
    reg = _reg(cache, shared_worker_groups=lambda g: {g, "provider"})
    st = _st(group="tenant-A", successor_ready_at="earlier")
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        _run(reg._roll_back_successor(st, 0, []))
    reg._qdel.assert_awaited_once_with("90001")


# ============================================================ 3: re-check during the drain
def test_predecessor_dying_during_the_drain_keeps_the_successor():
    reg = _reg({**OLD, **NEW})
    st = _st(successor_ready_at="earlier")
    polls = {"n": 0}

    async def peer(jid, urls):
        polls["n"] += 1
        if polls["n"] == 1:
            reg.refresh = AsyncMock(return_value=dict(NEW))          # the predecessor dies mid-drain
        return 1, []                                                 # keep the drain looping
    reg._peer_inflight = AsyncMock(side_effect=peer)
    clock = {"t": 1000.0}

    async def sleep(s):
        clock["t"] += s
        await _real_sleep(0)
    with patch.object(W, "time", SimpleNamespace(monotonic=lambda: clock["t"], time=time.time)), \
            patch.object(W.asyncio, "sleep", sleep):
        _run(reg._roll_back_successor(st, 300, ["https://standby/health"]))
    reg._qdel.assert_not_called()
    assert "became the only ready worker" in st["successor"]
    assert "90001" not in reg._reserved


def test_predecessor_dying_just_before_the_qdel_keeps_the_successor():
    reg = _reg({**OLD, **NEW})
    st = _st(successor_ready_at="earlier")
    calls = {"n": 0}
    base = reg.refresh

    async def refresh(force=False):
        calls["n"] += 1
        if force and calls["n"] > 1:                                 # the final pre-qdel read
            return dict(NEW)
        return await base(force)
    reg.refresh = refresh
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        _run(reg._roll_back_successor(st, 0, []))
    reg._qdel.assert_not_called()
    assert st["successor"].startswith("kept: it is the only ready worker")


# ============================================================ 4: local view follows the publish
def test_publishing_a_marker_updates_the_local_cache_at_once():
    reg = WorkerRegistry(cfg=_cfg(cluster_registry_dir="/reg"),
                         ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))
    st = _st(phase="draining")
    assert _run(reg._replace_marker_write("90000", st, 300)) is True
    assert reg._shared_replace["90000"]["phase"] == "draining"
    assert reg._retiring_jids() == {"90000"}
    st["phase"] = "rolling_back"
    assert _run(reg._replace_marker_write("90000", st, 300)) is True
    assert reg._shared_replace["90000"]["phase"] == "rolling_back"
    assert reg._retiring_jids() == set() and reg._reserved_jids() == {"90001"}
    _run(reg._replace_marker_remove("90000", st["op"]))
    assert reg._shared_replace == {}


def test_routing_after_a_published_rollback_prefers_the_predecessor():
    reg = _reg({**OLD, **NEW})
    reg._shared_replace = {"90000": {"old": "90000", "new": "90001", "phase": "draining"}}
    reg._replace_marker_write = WorkerRegistry._replace_marker_write.__get__(reg)
    reg.ssh = SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", "")))
    st = _st(successor_ready_at="earlier")
    picked = {}

    async def qdel(jid):
        picked["jid"] = reg._jid(await reg.find_ready("glm-5.3", "gateway-admin"))
        return 0, ""
    reg._qdel = AsyncMock(side_effect=qdel)
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        _run(reg._roll_back_successor(st, 0, []))
    assert picked["jid"] == "90000", "local routing must follow the rolling_back marker it just wrote"


# ============================================================ 5: cleanup survives cancellation
def test_a_disconnect_during_the_claim_still_releases_the_lease_and_tracks_it():
    db = FakeLeases()
    reg = _lease_registry()
    started = asyncio.Event()

    async def marker(served, claim_id=None):
        started.set()
        await asyncio.sleep(3600)
    reg._marker_claim = marker

    async def go():
        with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release):
            task = asyncio.create_task(reg.claim_submit_marker("m"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await _real_sleep(0.05)                                  # the shielded release finishes
    _run(go())
    assert db.owner is None, "the lease must be released even though the caller went away"
    assert reg._job_claims == {} or not [k for k in reg._job_claims if k.startswith("nojob:")]


def test_an_unreleasable_claim_without_a_job_is_swept_later():
    db = FakeLeases()
    reg = _lease_registry()
    reg._marker_claim = AsyncMock(side_effect=RuntimeError("marker gone"))
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", AsyncMock(side_effect=L.LeaseError("db down"))):
        with pytest.raises(RuntimeError, match="marker gone"):
            _run(reg.claim_submit_marker("m"))
    key = [k for k in reg._job_claims if k.startswith("nojob:")]
    assert key and db.owner is not None
    reg.refresh = AsyncMock(return_value={})
    reg.pbs_job_status = AsyncMock(side_effect=AssertionError("a claim with no job must not be looked up in PBS"))
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release):
        assert _run(reg._sweep_job_claims()) == 1
    assert db.owner is None and reg._job_claims == {}


def test_a_cancelled_sweep_puts_the_claims_back():
    db = FakeLeases()
    reg = _lease_registry()
    started = asyncio.Event()

    async def slow_release(served, payload):
        started.set()
        await asyncio.sleep(3600)

    async def go():
        with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release):
            payload = await reg.claim_submit_marker("m")
            reg._track_claim("42", "m", payload)
            reg._marker_release = slow_release
            task = asyncio.create_task(reg._release_job_claims("42", "finished job"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    _run(go())
    assert "42" in reg._job_claims, "a cancelled sweep must not drop the claim it was releasing"


# ============================================================ 6: a failed delete is a failure
def test_a_marker_delete_that_exits_non_zero_is_not_a_release():
    db = FakeLeases()
    reg = _lease_registry()
    reg.ssh = SimpleNamespace(exec_remote=AsyncMock(return_value=(1, "", "rm: read-only file system")))
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release):
        payload = _run(reg.claim_submit_marker("m"))
        reg._track_claim("42", "m", payload)
        reg._marker_release = WorkerRegistry._marker_release.__get__(reg)
        assert _run(reg.release_submit_marker("m", payload)) is False
    assert "42" in reg._job_claims
    reg.ssh.exec_remote = AsyncMock(return_value=(0, "", ""))
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release):
        assert _run(reg.release_submit_marker("m", payload)) is True
    assert reg._job_claims == {}
