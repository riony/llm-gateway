"""v0.3.48 regression tests for the 2026-09-18 review of v0.3.47.

1 a failed marker write gives the submit lease back; 2 a release attempts marker AND
lease and stays tracked until both succeed; 3 a rollback never cancels the only ready
worker; 4 a rollback cancels nothing it cannot first publish (or no longer owns);
5 revoke scopes by group inside the locked transaction.
No cluster, no Postgres, no network: leases are a fake CAS, SSH is mocked."""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway.db import leases as L
from llm_gateway.tokens import TokenStore
from llm_gateway.workers import SubmitLeaseHeld, WorkerRegistry
from test_review_0344 import _cfg, _drive, _replace_reg, _wi  # noqa: F401


def _run(c):
    return asyncio.run(c)


def _succ(i):
    return {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")}


# ---------------------------------------------------------------- fake lease table
class FakeLeases:
    """The CAS semantics of submit_leases: take it if free, expired, or already yours."""

    def __init__(self):
        self.owner = None
        self.releases = []

    async def acquire(self, dsn, served, owner, ttl, slot=0, grp=None):
        if self.owner and self.owner != owner:
            return False, L.Lease(served, 0, self.owner, None, time.time(), time.time() + ttl)
        self.owner = owner
        return True, L.Lease(served, 0, owner, None, time.time(), time.time() + ttl)

    async def release(self, dsn, served, owner, slot=0):
        self.releases.append(owner)
        if self.owner == owner:
            self.owner = None
            return True
        return False

    async def find(self, dsn, served, slot=0):
        return L.Lease(served, 0, self.owner, None, time.time(), time.time() + 3600) if self.owner else None


def _lease_registry():
    cfg = _cfg(postgres_dsn="postgresql://fake", submit_lease_mode="enforce", gateway_id="unit.7",
               cold_start_max_seconds=3600)
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace())
    # The lease store is faked below; model its writable prerequisite too.
    reg.job_control.check_database = AsyncMock(return_value=(True, ""))
    reg._marker_claim = AsyncMock(side_effect=lambda served, claim_id=None: {"gateway_id": "unit.7", "claim_id": claim_id})
    reg._marker_release = AsyncMock()
    reg._marker_find = AsyncMock(return_value=None)
    return reg


# ============================================================ 1: compensate a failed claim
def test_marker_write_failure_gives_the_lease_back():
    db = FakeLeases()
    reg = _lease_registry()
    good = reg._marker_claim
    reg._marker_claim = AsyncMock(side_effect=RuntimeError("failed to write submit marker: read-only registry"))
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release), patch.object(L, "find", db.find):
        with pytest.raises(RuntimeError, match="submit marker"):
            _run(reg.claim_submit_marker("m"))
        assert db.owner is None, "the lease must not outlive a claim that never happened"
        assert _run(reg.find_pending_submit("m")) is None
        reg._marker_claim = good
        payload = _run(reg.claim_submit_marker("m"))          # the next attempt is not blocked
    assert payload["lease"] == "acquired" and db.owner.endswith("#" + payload["claim_id"])


def test_a_failed_compensation_is_logged_and_the_original_error_wins(caplog):
    db = FakeLeases()
    reg = _lease_registry()
    reg._marker_claim = AsyncMock(side_effect=RuntimeError("marker gone"))
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", AsyncMock(side_effect=L.LeaseError("db down"))), \
            patch.object(L, "find", db.find):
        with pytest.raises(RuntimeError, match="marker gone"):
            _run(reg.claim_submit_marker("m"))
    assert any("submit lease after a failed marker write" in r.getMessage() and "failed" in r.getMessage()
               for r in caplog.records)
    # v0.3.49: a compensation that did not confirm stays tracked, so the sweep retries it
    assert [k for k in reg._job_claims if k.startswith("nojob:")]


def test_a_denied_lease_releases_nothing():
    db = FakeLeases()
    db.owner = "peer.1#abc"
    reg = _lease_registry()
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release), patch.object(L, "find", db.find):
        with pytest.raises(SubmitLeaseHeld):
            _run(reg.claim_submit_marker("m"))
    assert db.owner == "peer.1#abc" and db.releases == []


# ============================================================ 2: release both halves
def test_marker_release_failure_still_releases_the_lease_and_keeps_the_claim_tracked():
    db = FakeLeases()
    reg = _lease_registry()
    with patch.object(L, "acquire", db.acquire), patch.object(L, "release", db.release), patch.object(L, "find", db.find):
        payload = _run(reg.claim_submit_marker("m"))
        reg._track_claim("42", "m", payload)
        reg._marker_release = AsyncMock(side_effect=TimeoutError("SSH operation timed out"))
        assert _run(reg.release_submit_marker("m", payload)) is False
        assert db.owner is None, "the lease release must not be skipped by a marker failure"
        assert "42" in reg._job_claims, "an incomplete release stays tracked for the sweep"
        reg._marker_release = AsyncMock()
        assert _run(reg.release_submit_marker("m", payload)) is True
        assert reg._job_claims == {}


def test_lease_release_failure_keeps_the_claim_tracked():
    db = FakeLeases()
    reg = _lease_registry()
    with patch.object(L, "acquire", db.acquire), patch.object(L, "find", db.find):
        payload = _run(reg.claim_submit_marker("m"))
        reg._track_claim("42", "m", payload)
        with patch.object(L, "release", AsyncMock(side_effect=L.LeaseError("db down"))):
            assert _run(reg.release_submit_marker("m", payload)) is False
        assert "42" in reg._job_claims and reg.lease_stats["db_errors"] >= 1


def test_the_sweep_keeps_retrying_claims_it_could_not_release():
    reg = WorkerRegistry(cfg=_cfg(cold_start_max_seconds=600), ssh=SimpleNamespace())
    reg.refresh = AsyncMock(return_value={})
    reg.pbs_job_status = AsyncMock(return_value={"jobid": "9.PBS_SERVER", "state": "F", "comment": "", "exec_vnode": ""})
    reg._track_claim("9", "m", {"gateway_id": "g", "claim_id": "c"})
    reg.release_submit_marker = AsyncMock(return_value=False)
    assert _run(reg._sweep_job_claims()) == 0
    assert "9" in reg._job_claims
    reg.release_submit_marker = AsyncMock(return_value=True)
    assert _run(reg._sweep_job_claims()) == 1
    assert reg._job_claims == {}


# ============================================================ 3/4: conditional rollback
def _rollback_reg(**kw):
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=_succ, **kw)
    reg._qdel = AsyncMock(return_value=(0, ""))
    return reg


def test_rollback_keeps_a_successor_that_is_the_only_ready_worker():
    reg = _rollback_reg()
    new_only = {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")}

    async def write(jid, st, ttl):
        if st["phase"] == "draining":
            reg.refresh = AsyncMock(return_value=dict(new_only))      # the predecessor died
            return False
        return True
    reg._replace_marker_write = AsyncMock(side_effect=write)
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "draining"
    reg._qdel.assert_not_called()
    assert st["successor"].startswith("kept: the only ready worker")
    assert "90001" not in reg._reserved, "the surviving worker must be routable"


def test_rollback_keeps_a_ready_successor_it_cannot_publish():
    reg = _rollback_reg()
    reg._replace_marker_write = AsyncMock(side_effect=lambda jid, st, ttl: st["phase"] == "booting")
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed"
    reg._qdel.assert_not_called()
    assert st["successor"].startswith("left running")
    assert "90001" not in reg._reserved


def test_rollback_does_not_touch_the_marker_or_the_job_once_ownership_is_lost():
    reg = _rollback_reg()
    writes = []

    async def write(jid, st, ttl):
        writes.append(st["phase"])
        return True
    reg._replace_marker_write = AsyncMock(side_effect=write)
    reg._replace_extend = AsyncMock(return_value=False)               # another operation owns it now
    _, st = _run(_drive(reg))
    assert st["failed_at"] == "draining"
    assert writes == ["booting"], "a lost operation must not overwrite the new owner's marker"
    reg._qdel.assert_not_called()
    assert st["successor"].startswith("left running")


def test_rollback_cancels_a_successor_that_never_served():
    reg = _replace_reg({"90000": _wi(90000)}, cfg=_cfg(cold_start_max_seconds=30))   # never becomes ready
    reg._qdel = AsyncMock(return_value=(0, ""))
    _, st = _run(_drive(reg))
    assert st["failed_at"] == "booting"
    reg._qdel.assert_awaited_once_with("90001")
    assert st["successor"].startswith("cancelled before it served")


def test_rollback_still_drains_and_cancels_when_it_can_publish():
    reg = _rollback_reg()
    published = []

    async def write(jid, st, ttl):
        published.append(st["phase"])
        return st["phase"] != "draining"                              # cutover fails, rollback publishes
    reg._replace_marker_write = AsyncMock(side_effect=write)
    reg._inflight["90001"] = 1

    def on_sleep(_t):
        if reg._replacements.get("90000", {}).get("phase") == "rolling_back":
            reg._inflight.pop("90001", None)
    _, st = _run(_drive(reg, on_sleep=on_sleep))
    assert "rolling_back" in published
    reg._qdel.assert_awaited_once_with("90001")
    assert st["successor"].startswith("cancelled after drain")
    assert st["successor_inflight_at_cancel"] == {"here": 0, "peers": 0, "unreachable": []}


# ============================================================ 5: revoke scoped in the transaction
def test_store_revoke_by_user_can_be_scoped_to_one_group(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    a, _ = store.issue("student1", group="cs101")
    b, _ = store.issue("student1", group="gateway-admin")
    assert store.revoke(user="student1", group="cs101") == 1
    assert store.verify(a) is None and store.verify(b) is not None
    assert store.revoke(user="student1") == 1                          # unscoped still reaches the rest
    assert store.verify(b) is None
    entry = [json.loads(l) for l in (tmp_path / "tokens.json.audit").read_text().splitlines()
             if json.loads(l)["action"] == "revoke"][0]
    assert entry["group"] == "cs101"


from test_rbac import test_env, client, hdr  # noqa: E402,F401


def test_owner_revoke_cannot_reach_a_token_issued_into_another_group_mid_call(client, test_env):
    """The reviewer's race: the scope check passes, a superadmin issues the same username
    into another group, then the owner's revoke runs. It must touch only its own group."""
    cfg = test_env["cfg"]
    store = cfg.token_store
    original = store.revoke
    other = {}

    def racing_revoke(**kw):
        if "token" not in other:
            other["token"], _ = store.issue("student1", group="gateway-admin", role="member")
        return original(**kw)
    store.revoke = racing_revoke
    try:
        r = client.post("/v1/admin/tokens/revoke", headers=hdr(test_env["tokens"]["project_owner"]),
                        json={"user": "student1"})
        assert r.status_code == 200, r.text
        assert store.verify(other["token"]) is not None, "another group's token was revoked"
        assert r.json()["revoked"] == 1
    finally:
        store.revoke = original


def test_superadmin_revoke_is_still_unscoped(client, test_env):
    store = test_env["cfg"].token_store
    tok, _ = store.issue("student1", group="cs101")
    r = client.post("/v1/admin/tokens/revoke", headers=hdr(test_env["tokens"]["superadmin"]),
                    json={"user": "student1"})
    assert r.status_code == 200 and r.json()["revoked"] >= 1
    assert store.verify(tok) is None
