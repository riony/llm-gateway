"""v0.3.54 regression tests for the 2026-09-18 review of v0.3.53.

1 the Postgres-down fallback compensates a claim like every other path;
2 a removal record only suppresses the marker it actually removed, so a newer
  operation's marker survives an overlapping scrape.
No cluster, no Postgres, no network."""
import asyncio
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway.db import leases as L
from llm_gateway.workers import WorkerRegistry
from test_review_0344 import _cfg  # noqa: F401


def _run(c):
    return asyncio.run(c)


def _local_reg(tmp_path, **cfgkw):
    """A registry whose 'SSH' runs the generated commands locally in tmp_path."""
    calls = {"n": 0, "lose_reply_on_mv": False}

    async def local_exec(argv, timeout=10.0):
        calls["n"] += 1
        p = subprocess.run(argv, capture_output=True, text=True)
        if calls["lose_reply_on_mv"] and "mv " in argv[-1]:
            calls["lose_reply_on_mv"] = False
            assert p.returncode == 0, "the remote write must have landed"
            raise TimeoutError("SSH reply lost after the remote write completed")
        return p.returncode, p.stdout, p.stderr
    cfg = _cfg(cluster_registry_dir=str(tmp_path), gateway_id="unit.7", cold_start_max_seconds=3600, **cfgkw)
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=local_exec))
    return reg, calls


# ============================================================ 1: the DB-down fallback
@pytest.mark.parametrize("mode", ["enforce", "shadow"])
def test_a_lost_reply_in_the_database_down_fallback_leaves_no_phantom_marker(tmp_path, mode):
    reg, calls = _local_reg(tmp_path, submit_lease_mode=mode, postgres_dsn="postgresql://down")
    calls["lose_reply_on_mv"] = True
    with patch.object(L, "acquire", AsyncMock(side_effect=L.LeaseError("connection refused"))), \
            patch.object(L, "find", AsyncMock(side_effect=L.LeaseError("connection refused"))):
        with pytest.raises(TimeoutError):
            _run(reg.claim_submit_marker("glm-5.3"))
        assert not Path(reg._marker_path("glm-5.3")).exists(), "a claim that never happened must leave no marker"
        assert _run(reg.find_pending_submit("glm-5.3")) is None
    assert reg._job_claims == {}
    assert reg.lease_stats["db_errors"] >= 1                      # the outage is still counted


def test_the_fallback_keeps_tracking_when_the_cleanup_also_fails(tmp_path):
    reg, calls = _local_reg(tmp_path, submit_lease_mode="enforce", postgres_dsn="postgresql://down")
    reg._marker_claim = AsyncMock(side_effect=TimeoutError("reply lost"))
    reg._marker_release = AsyncMock(side_effect=TimeoutError("head still unreachable"))
    with patch.object(L, "acquire", AsyncMock(side_effect=L.LeaseError("connection refused"))):
        with pytest.raises(TimeoutError):
            _run(reg.claim_submit_marker("glm-5.3"))
    assert [k for k in reg._job_claims if k.startswith("nojob:glm-5.3:")]
    reg._marker_release = AsyncMock()
    reg.refresh = AsyncMock(return_value={})
    with patch.object(L, "release", AsyncMock(return_value=True)):     # the head and DB are back
        assert _run(reg._sweep_job_claims()) == 1
    assert reg._job_claims == {}


def test_the_ordinary_claim_paths_are_unchanged(tmp_path):
    reg, _ = _local_reg(tmp_path, submit_lease_mode="off", postgres_dsn="")
    payload = _run(reg.claim_submit_marker("glm-5.3"))
    assert Path(reg._marker_path("glm-5.3")).exists() and payload["claim_id"]
    assert _run(reg.release_submit_marker("glm-5.3", payload)) is True
    assert not Path(reg._marker_path("glm-5.3")).exists()


# ============================================================ 2: removal records are scoped
def _marker(op, phase="draining", jid="1", new="2"):
    return {"old": jid, "new": new, "phase": phase, "op": op, "group": "A",
            "expires_epoch": int(time.time()) + 600}


def _scrape_reply(markers):
    return "\n===REPLACE===\n" + "\n---END---\n".join(json.dumps(m) for m in markers) + "\n---END---\n"


def test_removing_our_marker_still_suppresses_a_stale_scrape():
    started, deliver = asyncio.Event(), asyncio.Event()
    mine = _marker("op1")

    async def ssh(argv, timeout=10.0):
        if "find " in argv[-1]:
            started.set()
            await deliver.wait()
            return 0, _scrape_reply([mine]), ""
        return 0, "", ""
    reg = WorkerRegistry(cfg=_cfg(registry_cache_seconds=60, cluster_registry_dir="/reg"),
                         ssh=SimpleNamespace(exec_remote=ssh))
    reg._gc_forwards_locked = AsyncMock()

    async def go():
        reg._shared_replace = {"1": dict(mine)}
        scrape = asyncio.create_task(reg.refresh(force=True))
        await started.wait()
        await reg._replace_marker_remove("1", "op1")
        deliver.set()
        await scrape
    _run(go())
    assert "1" not in reg._shared_replace


def test_a_new_owners_marker_survives_our_removal_record():
    """The reviewer's case: our cache is stale, the remote rm correctly keeps the new
    owner's file, and the scrape that reports it must not be discarded by our record."""
    started, deliver = asyncio.Event(), asyncio.Event()
    newer = _marker("NEW_OWNER")

    async def ssh(argv, timeout=10.0):
        if "find " in argv[-1]:
            started.set()
            await deliver.wait()
            return 0, _scrape_reply([newer]), ""
        return 0, "", ""                                   # the owner-scoped rm deletes nothing
    reg = WorkerRegistry(cfg=_cfg(registry_cache_seconds=60, cluster_registry_dir="/reg"),
                         ssh=SimpleNamespace(exec_remote=ssh))
    reg._gc_forwards_locked = AsyncMock()

    async def go():
        reg._shared_replace = {}                            # we know nothing about it locally
        scrape = asyncio.create_task(reg.refresh(force=True))
        await started.wait()
        await reg._replace_marker_remove("1", "OLD_OWNER")
        deliver.set()
        await scrape
    _run(go())
    assert reg._shared_replace.get("1", {}).get("op") == "NEW_OWNER"
    assert reg._retiring_jids() == {"1"}, "the new owner's predecessor stays out of routing"


def test_a_known_new_owner_marker_is_left_alone_and_records_nothing():
    reg = WorkerRegistry(cfg=_cfg(cluster_registry_dir="/reg"),
                         ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))
    reg._shared_replace = {"1": _marker("NEW_OWNER")}
    _run(reg._replace_marker_remove("1", "OLD_OWNER"))
    assert reg._shared_replace["1"]["op"] == "NEW_OWNER"
    assert "1" not in reg._local_marker_writes
    _run(reg._replace_marker_remove("1", "NEW_OWNER"))
    assert reg._shared_replace == {} and reg._local_marker_writes["1"]["kind"] == "remove"


def test_an_unscoped_removal_still_suppresses_anything_the_scrape_finds():
    reg = WorkerRegistry(cfg=_cfg(cluster_registry_dir="/reg"),
                         ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))
    _run(reg._replace_marker_remove("1"))                   # no op given: a blanket removal
    rec = reg._local_marker_writes["1"]
    assert rec["kind"] == "remove" and rec["op"] is None
    merged = reg._merge_replace_markers({"1": _marker("ANY")}, rec["at"] - 1)
    assert merged == {}
