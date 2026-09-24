"""v0.3.53 regression tests for the 2026-09-18 review of v0.3.49.

1 readiness of ANY model is evidence the successor served, and ownership is confirmed
before every cancellation; 2 an in-flight scrape cannot undo a newer local publish, and a
local marker removal is operation-scoped; 3 synthetic claim keys stay verbatim; 4 a claim
whose marker write may have landed is compensated on both halves; 5 a blank-group worker
is not an alternative for an explicit group.
No cluster, no Postgres, no network."""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway import workers as W
from llm_gateway.db import leases as L
from llm_gateway.workers import WorkerInfo, WorkerRegistry
from test_review_0344 import _cfg, _cohost_cfg, _drive, _replace_reg, _wi  # noqa: F401
from test_review_0348 import FakeLeases, _lease_registry  # noqa: F401
from test_review_0349 import OLD, NEW, _reg, _st  # noqa: F401

_real_sleep = asyncio.sleep


def _run(c):
    return asyncio.run(c)


# ============================================================ 1: partial readiness is evidence
def test_a_model_that_was_ready_counts_as_having_served():
    """A cohost successor readied model a, then lost it while b booted: not 'never served'."""
    reg = _reg(dict(OLD))
    st = _st(first_ready_at="2026-09-18T09:00:00+00:00")
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        _run(reg._roll_back_successor(st, 0, []))
    assert st["phase"] == "rolling_back"
    reg._replace_marker_write.assert_awaited()                 # coordinated path, not a bare qdel
    reg._qdel.assert_awaited_once_with("90001")
    assert st["successor"].startswith("cancelled after drain")


def test_the_boot_loop_records_the_first_ready_model():
    cfg = _cohost_cfg(models=("a", "b"))
    old = {"90000__a": _wi(90000, served="a", group="course-101"),
           "90000__b": _wi(90000, served="b", group="course-101")}
    reg = _replace_reg(old, cfg=cfg,                            # only model a ever readies
                       successor_ready=lambda i: {"90001__a": _wi(90001, served="a", group="course-101",
                                                                 started="2026-09-17T02:00:00+08:00")})
    reg._qdel = AsyncMock(return_value=(0, ""))
    _, st = _run(_drive(reg))
    assert st["failed_at"] == "booting" and st.get("first_ready_at")
    assert st["successor"].startswith("cancelled after drain") or "left running" in st["successor"]


def test_no_cancellation_once_ownership_is_gone():
    reg = _reg(dict(OLD))
    reg._replace_extend = AsyncMock(return_value=False)          # another operation owns it now
    st = _st(phase="booting")
    _run(reg._roll_back_successor(st, 0, []))
    reg._qdel.assert_not_called()
    assert "ownership was lost" in st["successor"]


def test_ownership_lost_during_the_drain_stops_the_qdel():
    reg = _reg({**OLD, **NEW})
    st = _st(successor_ready_at="earlier")
    calls = {"n": 0}

    async def extend(jid, s, ttl):
        calls["n"] += 1
        return calls["n"] <= 1                                   # publish ok, pre-qdel check fails
    reg._replace_extend = AsyncMock(side_effect=extend)
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        _run(reg._roll_back_successor(st, 0, []))
    reg._qdel.assert_not_called()
    assert "ownership was lost during the drain" in st["successor"]


# ============================================================ 2: publishes beat stale scrapes
def _scrape(markers: list[dict], workers: list[dict] | None = None) -> str:
    body = "\n---END---\n".join(json.dumps(w) for w in (workers or []))
    return body + "\n===REPLACE===\n" + "\n---END---\n".join(json.dumps(m) for m in markers) + "\n---END---\n"


def test_a_scrape_that_started_earlier_cannot_undo_a_publish():
    started = asyncio.Event()
    deliver = asyncio.Event()
    stale = {"old": "1", "new": "2", "phase": "draining", "op": "op1",
             "expires_epoch": int(time.time()) + 600}

    async def ssh(argv, timeout=10.0):
        if "find " in argv[-1]:
            started.set()
            await deliver.wait()
            return 0, _scrape([stale]), ""
        return 0, "", ""
    reg = WorkerRegistry(cfg=_cfg(registry_cache_seconds=60, cluster_registry_dir="/reg"),
                         ssh=SimpleNamespace(exec_remote=ssh))
    reg._gc_forwards_locked = AsyncMock()

    async def go():
        reg._shared_replace = {"1": dict(stale)}
        scrape = asyncio.create_task(reg.refresh(force=True))
        await started.wait()
        st = {"old": "1", "new": "2", "phase": "rolling_back", "op": "op1",
              "served": "m", "models": ["m"], "group": "A"}
        assert await reg._replace_marker_write("1", st, 300) is True
        assert reg._shared_replace["1"]["phase"] == "rolling_back"
        deliver.set()
        await scrape
    _run(go())
    assert reg._shared_replace["1"]["phase"] == "rolling_back", "the older scrape must not restore draining"


def test_a_removal_during_a_scrape_stays_removed():
    started = asyncio.Event()
    deliver = asyncio.Event()
    marker = {"old": "1", "new": "2", "phase": "draining", "op": "op1",
              "expires_epoch": int(time.time()) + 600}

    async def ssh(argv, timeout=10.0):
        if "find " in argv[-1]:
            started.set()
            await deliver.wait()
            return 0, _scrape([marker]), ""
        return 0, "", ""
    reg = WorkerRegistry(cfg=_cfg(registry_cache_seconds=60, cluster_registry_dir="/reg"),
                         ssh=SimpleNamespace(exec_remote=ssh))
    reg._gc_forwards_locked = AsyncMock()

    async def go():
        reg._shared_replace = {"1": dict(marker)}
        scrape = asyncio.create_task(reg.refresh(force=True))
        await started.wait()
        await reg._replace_marker_remove("1", "op1")
        deliver.set()
        await scrape
    _run(go())
    assert "1" not in reg._shared_replace


def test_a_local_removal_is_operation_scoped():
    reg = WorkerRegistry(cfg=_cfg(cluster_registry_dir="/reg"),
                         ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))
    reg._shared_replace = {"1": {"old": "1", "new": "2", "phase": "draining", "op": "NEW_OWNER"}}
    _run(reg._replace_marker_remove("1", "OLD_OWNER"))
    assert "1" in reg._shared_replace, "an operation that lost ownership must not erase the new marker"
    _run(reg._replace_marker_remove("1", "NEW_OWNER"))
    assert reg._shared_replace == {}


# ============================================================ 3: synthetic keys stay verbatim
def test_claims_of_models_sharing_a_prefix_do_not_collide():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    reg._track_claim("nojob:glm-5.3:aaaa", "glm-5.3", {"gateway_id": "g", "claim_id": "aaaa"})
    reg._track_claim("nojob:glm-5.2:bbbb", "glm-5.2", {"gateway_id": "g", "claim_id": "bbbb"})
    assert sorted(reg._job_claims) == ["nojob:glm-5.2:bbbb", "nojob:glm-5.3:aaaa"]
    reg._track_claim("67045.PBS_SERVER", "glm-5.3", {"gateway_id": "g", "claim_id": "cccc"})
    assert "67045" in reg._job_claims, "a real PBS id still loses its suffix"


def test_a_failed_release_of_one_model_does_not_overwrite_another():
    owners = {}                                                  # the real table is keyed per model

    async def acquire(dsn, served, owner, ttl, slot=0, grp=None):
        if owners.get(served) not in (None, owner):
            return False, L.Lease(served, 0, owners[served], None, time.time(), time.time() + ttl)
        owners[served] = owner
        return True, L.Lease(served, 0, owner, None, time.time(), time.time() + ttl)
    reg = _lease_registry()
    reg._marker_claim = AsyncMock(side_effect=TimeoutError("marker write did not answer"))
    reg._marker_release = AsyncMock(side_effect=TimeoutError("still unreachable"))
    with patch.object(L, "acquire", acquire), patch.object(L, "release", AsyncMock(side_effect=L.LeaseError("db down"))):
        for model in ("glm-5.3", "glm-5.2"):
            with pytest.raises(TimeoutError):
                _run(reg.claim_submit_marker(model))
    keys = sorted(reg._job_claims)
    assert len(keys) == 2 and all(k.startswith("nojob:glm-5.") for k in keys)
    assert sorted(m for v in reg._job_claims.values() for m in v["claims"]) == ["glm-5.2", "glm-5.3"]


# ============================================================ 4: both halves compensated
def test_a_lost_reply_after_a_marker_write_removes_the_marker_too(tmp_path):
    """The write lands on the head, the reply is lost: the marker must not survive."""
    calls = {"n": 0}

    async def local_exec(argv, timeout=10.0):
        import subprocess
        calls["n"] += 1
        p = subprocess.run(argv, capture_output=True, text=True)
        if "mv " in argv[-1] and calls["n"] == 1:
            raise TimeoutError("SSH reply lost after the remote write completed")
        return p.returncode, p.stdout, p.stderr
    cfg = _cfg(cluster_registry_dir=str(tmp_path), submit_lease_mode="off", postgres_dsn="",
               gateway_id="unit.7", cold_start_max_seconds=3600)
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=local_exec))
    with pytest.raises(TimeoutError):
        _run(reg.claim_submit_marker("glm-5.3"))
    from pathlib import Path
    assert not Path(reg._marker_path("glm-5.3")).exists(), "the phantom marker must be removed"
    assert _run(reg.find_pending_submit("glm-5.3")) is None
    assert reg._job_claims == {}


def test_a_lost_reply_keeps_tracking_until_both_halves_confirm():
    db = FakeLeases()
    reg = _lease_registry()
    reg._marker_claim = AsyncMock(side_effect=TimeoutError("reply lost"))
    reg._marker_release = AsyncMock(side_effect=TimeoutError("head still unreachable"))
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release):
        with pytest.raises(TimeoutError):
            _run(reg.claim_submit_marker("m"))
        assert [k for k in reg._job_claims if k.startswith("nojob:m:")]
        reg._marker_release = AsyncMock()                       # the head comes back
        reg.refresh = AsyncMock(return_value={})
        assert _run(reg._sweep_job_claims()) == 1
    assert reg._job_claims == {} and db.owner is None


# ============================================================ 5: blank group is not an alternative
def test_a_blank_group_worker_is_not_an_alternative_for_an_explicit_group():
    def w(jid, group):
        return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model="m", served_model_name="m", host="h", port=1,
                          state="ready", started_at="2026-09-18T00:00:00+08:00", last_activity=0,
                          idle_timeout_minutes=0, group=group)
    reg = WorkerRegistry(cfg=_cfg(shared_worker_groups=lambda g: {g}), ssh=SimpleNamespace())
    cache = {"2": w(2, "A"), "3": w(3, "")}
    assert reg._alternatives_missing(cache, ["m"], "2", "A") == ["m"]
    reg.refresh = AsyncMock(return_value=cache)
    assert [reg._jid(x) for x in _run(reg.find_candidates("m", "A"))] == ["2"]   # routing agrees
