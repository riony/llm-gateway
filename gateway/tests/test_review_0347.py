"""v0.3.47 regression tests for the 2026-09-17 review of v0.3.46.

1 rollback must not cut a successor's active streams (successor unroutable until cutover,
  drained before cancel); 2 one claim's release never deletes a newer claim; 3 successor
readiness from one registry snapshot; 4 token file recovery and metadata errors; 5 token
lock waits never stall authentication or the event loop; 6 memory compared in exact KiB;
7 the duplicate guard knows a group's renamed launch TOML.
No cluster, no Postgres, no network."""
import asyncio
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from starlette.requests import Request

from llm_gateway import workers as W
from llm_gateway.auth import verify_request_ctx
from llm_gateway.tokens import TokenStore
from llm_gateway.workers import SubmitLeaseHeld, WorkerRegistry
from test_review_0344 import _cfg, _cohost_cfg, _drive, _replace_reg, _wi  # noqa: F401

_real_sleep = asyncio.sleep
GATEWAY_DIR = str(Path(__file__).resolve().parents[1])


def _run(c):
    return asyncio.run(c)


def _succ(i):
    return {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")}


# ============================================================ 1: rollback never cuts streams
def test_successor_gets_no_traffic_before_cutover():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=_succ)
    picks = []

    async def write(jid, st, ttl):
        if st["phase"] == "booting":
            picks.append(reg._jid(await reg.find_ready("glm-5.3", "gateway-admin")))
        if st["phase"] == "draining":
            picks.append(("reserved at publish", "90001" in reg._reserved))
        return True

    async def forward(served, w):
        picks.append(("at forward swap", "90001" in reg._reserved, "90000" in reg._retiring))
    reg._replace_marker_write = AsyncMock(side_effect=write)
    reg._open_forward = AsyncMock(side_effect=forward)
    _, st = _run(_drive(reg))
    assert st["phase"] == "done"
    assert picks[0] == "90000", "a ready successor must not take requests before cutover"
    assert ("reserved at publish", True) in picks
    assert ("at forward swap", False, True) in picks
    assert reg._reserved == set()


def test_rollback_drains_the_successor_before_cancelling_it():
    """The reviewer's scenario: two streams already on the successor when publishing fails."""
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=_succ)
    reg._inflight["90001"] = 2
    events = []

    async def write(jid, st, ttl):
        events.append(("marker", st["phase"]))
        return st["phase"] in ("booting", "rolling_back")

    async def qdel(jid):
        events.append(("qdel", jid, reg._inflight.get(jid, 0)))
        return 0, ""

    def on_sleep(_t):
        if reg._replacements.get("90000", {}).get("phase") == "rolling_back" and reg._inflight.get("90001"):
            reg._inflight["90001"] -= 1                   # one stream completes per tick
            if not reg._inflight["90001"]:
                reg._inflight.pop("90001")
    reg._replace_marker_write = AsyncMock(side_effect=write)
    reg._qdel = AsyncMock(side_effect=qdel)
    _, st = _run(_drive(reg, on_sleep=on_sleep))
    assert st["phase"] == "failed" and st["failed_at"] == "draining"
    assert ("marker", "rolling_back") in events
    assert events[-1] == ("qdel", "90001", 0), "the successor is cancelled only once its streams finished"
    assert st["successor"].startswith("cancelled after drain")
    assert st["successor_inflight_at_cancel"] == {"here": 0, "peers": 0, "unreachable": []}


def test_rollback_waits_for_peer_streams_on_the_successor_too():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=_succ, peers=["https://standby/health"])
    reg._replace_marker_write = AsyncMock(side_effect=lambda jid, st, ttl: st["phase"] in ("booting", "rolling_back"))
    counts = iter([2, 1, 0, 0, 0, 0, 0, 0])
    reg._peer_inflight = AsyncMock(side_effect=lambda jid, urls: (next(counts), []) if jid == "90001" else (0, []))
    reg._qdel = AsyncMock(return_value=(0, ""))
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed"
    assert reg._peer_inflight.await_count >= 3
    reg._qdel.assert_awaited_once_with("90001")


def test_peers_hold_a_successor_out_until_the_marker_says_cutover():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    cache = {"1": _wi(1, started="2026-09-17T01:00:00+08:00"), "2": _wi(2, started="2026-09-17T02:00:00+08:00")}
    reg.refresh = AsyncMock(return_value=cache)
    for phase, expect in (("submitting", ["1"]), ("booting", ["1"]), ("rolling_back", ["1"]),
                          ("draining", ["2"]), ("retiring", ["2"])):
        reg._shared_replace = {"1": {"old": "1", "new": "2", "phase": phase}}
        got = [reg._jid(w) for w in _run(reg.find_candidates("glm-5.3", "gateway-admin"))]
        assert got == expect, (phase, got)


def test_reserved_successor_still_serves_when_the_predecessor_is_gone():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    reg.refresh = AsyncMock(return_value={"2": _wi(2)})
    reg._reserved.add("2")
    assert [reg._jid(w) for w in _run(reg.find_candidates("glm-5.3", "gateway-admin"))] == ["2"]


# ============================================================ 2: claims owned per submission
def _local_registry(tmp_path):
    async def local_exec(argv, timeout=10.0):
        p = subprocess.run(argv, capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr
    return WorkerRegistry(cfg=_cfg(cluster_registry_dir=str(tmp_path)), ssh=SimpleNamespace(exec_remote=local_exec))


def test_old_job_sweep_never_deletes_a_newer_claim(tmp_path):
    """The reviewer's scenario, on real marker files: the first claim is released on
    ready, the same gateway claims again for a new job, then the old job is swept."""
    reg = _local_registry(tmp_path)

    async def go():
        first = await reg.claim_submit_marker("glm-5.3")
        reg._track_claim("1", "glm-5.3", first)
        await reg.release_submit_marker("glm-5.3", first)
        assert "1" not in reg._job_claims, "an explicit release untracks the claim"
        second = await reg.claim_submit_marker("glm-5.3")
        reg._track_claim("2", "glm-5.3", second)
        reg._job_claims["1"] = {"at": time.monotonic(), "claims": {"glm-5.3": first}}   # stale entry anyway
        reg.refresh = AsyncMock(return_value={"1": _wi(1)})
        reg.pbs_job_status = AsyncMock(side_effect=lambda jid: {"jobid": jid, "state": "F" if jid == "1" else "R",
                                                                "comment": "", "exec_vnode": ""})
        await reg._sweep_job_claims()
        return first, second
    first, second = _run(go())
    marker = Path(reg._marker_path("glm-5.3"))
    assert first["claim_id"] != second["claim_id"]
    assert marker.exists() and json.loads(marker.read_text())["claim_id"] == second["claim_id"]
    assert "2" in reg._job_claims


def test_lease_owner_carries_the_claim_and_release_matches_it():
    from llm_gateway.db import leases as L
    reg = WorkerRegistry(cfg=_cfg(postgres_dsn="postgresql://x", submit_lease_mode="enforce", gateway_id="gateway-a.7"),
                         ssh=SimpleNamespace())
    reg._marker_claim = AsyncMock(side_effect=lambda served, claim_id=None: {"gateway_id": "gateway-a.7", "claim_id": claim_id})
    reg._marker_release = AsyncMock()
    acquired, released = [], []

    async def acquire(dsn, served, owner, ttl, slot=0, grp=None):
        acquired.append(owner)
        return True, None

    async def release(dsn, served, owner, slot=0):
        released.append(owner)
        return True
    with patch.object(L, "acquire", AsyncMock(side_effect=acquire)), patch.object(L, "release", AsyncMock(side_effect=release)):
        payload = _run(reg.claim_submit_marker("glm-5.3"))
        _run(reg.release_submit_marker("glm-5.3", payload))
    assert acquired == [f"gateway-a.7#{payload['claim_id']}"] and released == acquired


def test_lease_payload_and_orphan_pid_parse_understand_claim_ids():
    from llm_gateway.db import leases as L
    lease = L.Lease(served_name="m", slot=0, owner="gateway-a.3397126#ab12", grp=None, acquired_at=1, expires_at=2)
    p = WorkerRegistry._lease_as_payload(lease)
    assert p["gateway_id"] == "gateway-a.3397126" and p["claim_id"] == "ab12"
    assert L.owner_pid("gateway-a.3397126#ab12") == 3397126
    assert L.owner_pid("gateway-a.3397126") == 3397126
    assert L.owner_pid("garbage") is None


def test_marker_release_matches_the_claim_id_not_just_the_gateway(tmp_path):
    reg = _local_registry(tmp_path)
    marker = Path(reg._marker_path("m"))

    async def go():
        a = await reg.claim_submit_marker("m")
        b = await reg.claim_submit_marker("m")            # same gateway, newer claim overwrote the file
        await reg.release_submit_marker("m", a)
        assert marker.exists(), "releasing claim a must not delete claim b"
        await reg.release_submit_marker("m", b)
        assert not marker.exists()
    _run(go())


def test_streaming_boot_polls_when_the_lease_is_held():
    reg = WorkerRegistry(cfg=_cfg(keepalive_interval_seconds=1, cold_start_max_seconds=30), ssh=SimpleNamespace())
    w = _wi(5)
    ready_after = {"n": 0}

    async def find_ready(served, group=None, shared=None):
        ready_after["n"] += 1
        return w if ready_after["n"] > 3 else None
    reg.find_ready = find_ready
    reg._submit_blocked_by_live_forward = AsyncMock(return_value=False)
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.find_inflight_job = AsyncMock(return_value=None)
    reg.claim_submit_marker = AsyncMock(side_effect=SubmitLeaseHeld("glm-5.3", {"gateway_id": "peer"}))
    reg._submit = AsyncMock()
    reg._open_forward = AsyncMock(return_value="FWD")
    reg._check_boot_alive = AsyncMock()

    async def go():
        phases = []
        with patch.object(W.asyncio, "sleep", AsyncMock()):
            async for phase, fwd in reg.ensure_ready_iter(SimpleNamespace(served_name="glm-5.3", name="glm-5.3"),
                                                          SimpleNamespace(name="gateway-admin")):
                phases.append((phase, fwd))
        return phases
    phases = _run(go())
    assert phases[-1] == ("ready", "FWD") and ("failed", None) not in phases
    reg._submit.assert_not_called()


def test_prewalltime_submit_failure_releases_only_its_own_claim():
    reg = WorkerRegistry(cfg=_cfg(replacement_lead_seconds=900, models={"glm-5.3": SimpleNamespace(served_name="glm-5.3")}),
                         ssh=SimpleNamespace())
    reg.refresh = AsyncMock(return_value={"1": _wi(1)})
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.find_inflight_job = AsyncMock(return_value=None)   # v0.3.63: loop defers to PBS too
    reg._walltime_seconds_for = lambda served, w: 3600
    reg._worker_remaining_seconds = lambda w, s: 60.0
    payload = {"gateway_id": "g", "claim_id": "c1"}
    reg.claim_submit_marker = AsyncMock(return_value=payload)
    reg._submit = AsyncMock(side_effect=RuntimeError("qsub failed"))
    reg.release_submit_marker = AsyncMock()
    assert _run(reg._maybe_submit_replacements()) == 0
    reg.release_submit_marker.assert_awaited_once_with("glm-5.3", payload)


# ============================================================ 3: one snapshot
def test_successor_ready_reads_one_snapshot():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    reg.refresh = AsyncMock(side_effect=[{"1a": _wi(1, served="a")}, {"1b": _wi(1, served="b")}])
    got = _run(reg._successor_ready(["a", "b"], "1", force=True))
    assert set(got) == {"a"} and reg.refresh.await_count == 1


def test_drain_tick_refreshes_once_for_all_models():
    cfg = _cohost_cfg(models=("a", "b", "c"))
    old = {f"90000__{m}": _wi(90000, served=m, group="course-101") for m in "abc"}
    reg = _replace_reg(old, cfg=cfg, successor_ready=lambda i: {f"90001__{m}": _wi(90001, served=m, group="course-101",
                                                                                 started="2026-09-17T02:00:00+08:00")
                                                                for m in "abc"})
    reg._inflight["90000"] = 1
    counts = {"refresh_in_drain": 0}
    orig = reg.refresh

    async def refresh(force=False):
        if reg._replacements.get("90000", {}).get("phase") == "draining":
            counts["refresh_in_drain"] += 1
        return await orig(force)
    reg.refresh = refresh
    ticks = {"n": 0}

    def on_sleep(_t):
        if reg._replacements.get("90000", {}).get("phase") == "draining":
            ticks["n"] += 1
            if ticks["n"] == 3:
                reg._inflight.pop("90000", None)
    _, st = _run(_drive(reg, on_sleep=on_sleep))
    assert st["phase"] == "done"
    assert counts["refresh_in_drain"] <= ticks["n"] + 1, counts


# ============================================================ 4: token file recovery
def _req(token=None):
    return Request({"type": "http", "headers": [(b"authorization", f"Bearer {token}".encode())] if token else []})


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_store_recovers_once_read_permission_is_restored(tmp_path):
    p = tmp_path / "tokens.json"
    tok, _ = TokenStore(p).issue("u")
    p.chmod(0)
    try:
        store = TokenStore(p)
        assert store.available() is False
    finally:
        p.chmod(0o600)
    assert store.verify(tok) is not None and store.available() is True


def test_metadata_errors_use_the_last_good_list_or_503(tmp_path):
    p = tmp_path / "tokens.json"
    store = TokenStore(p)
    tok, _ = store.issue("u")
    cfg = SimpleNamespace(token_store=store, bearer_tokens=[], default_group="gateway-admin", allow_anonymous=False)
    original = Path.stat

    def failing_stat(path, *a, **kw):
        if Path(path) == p:
            raise PermissionError("synthetic stat failure")
        return original(path, *a, **kw)
    with patch.object(Path, "stat", failing_stat):
        assert verify_request_ctx(_req(tok), cfg).user == "u"          # last good list
        assert store.available() is True
    q = tmp_path / "other.json"
    q.write_text('{"tokens": []}')
    never = TokenStore(q)
    with patch.object(Path, "stat", lambda path, *a, **kw: (_ for _ in ()).throw(OSError(5, "EIO"))
                      if Path(path) == q else original(path, *a, **kw)):
        never._loaded_ok = False
        cfg2 = SimpleNamespace(token_store=never, bearer_tokens=[], default_group="gateway-admin", allow_anonymous=False)
        with pytest.raises(HTTPException) as e:
            verify_request_ctx(_req("lgw_" + "z" * 32), cfg2)
        assert e.value.status_code == 503


def test_same_unreadable_file_is_retried_after_30s(tmp_path):
    import llm_gateway.tokens as T
    p = tmp_path / "tokens.json"
    p.write_text("{")
    clock = {"t": 1000.0}
    with patch.object(T.time, "monotonic", lambda: clock["t"]):
        store = TokenStore(p)
        assert store.available() is False
        good = json.dumps({"tokens": []})
        st = p.stat()
        p.write_text(good[:1])                                     # same size, same bytes as "{"
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        calls = {"n": 0}
        orig_read = Path.read_text

        def counting_read(self, *a, **kw):
            if self == p:
                calls["n"] += 1
            return orig_read(self, *a, **kw)
        with patch.object(Path, "read_text", counting_read):
            store.available()
            store.available()
            before = calls["n"]
            clock["t"] += 31
            store.available()
        assert calls["n"] == before + 1


# ============================================================ 5: lock waits off the hot paths
def _hold_lock(path: Path):
    code = textwrap.dedent("""
        import fcntl, os, sys
        fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        print("locked", flush=True)
        sys.stdin.readline()
    """)
    return subprocess.Popen([sys.executable, "-c", code, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def test_verification_is_not_blocked_while_a_mutation_waits_for_the_file_lock(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    tok, _ = store.issue("u")
    holder = _hold_lock(store.lock_path)
    try:
        assert holder.stdout.readline().strip() == "locked"
        done = threading.Event()
        t = threading.Thread(target=lambda: (store.issue("v"), done.set()), daemon=True)
        t.start()
        time.sleep(0.2)
        assert not done.is_set()
        t0 = time.monotonic()
        assert store.verify(tok) is not None
        assert time.monotonic() - t0 < 0.1, "verify must not queue behind a mutation waiting for the file lock"
        holder.stdin.write("\n")
        holder.stdin.flush()
        assert done.wait(5)
    finally:
        holder.kill()
        holder.wait()


from test_rbac import test_env  # noqa: E402,F401


def test_admin_token_issue_does_not_stall_the_event_loop(test_env):
    from llm_gateway.webadmin import register_admin_routes
    cfg = test_env["cfg"]
    app = FastAPI()
    register_admin_routes(app, cfg)
    holder = _hold_lock(cfg.token_store.lock_path)

    async def go():
        assert holder.stdout.readline().strip() == "locked"
        ticks, stop = [], asyncio.Event()

        async def heartbeat():
            while not stop.is_set():
                ticks.append(time.monotonic())
                await asyncio.sleep(0.005)
        hb = asyncio.create_task(heartbeat())

        async def release_later():
            await asyncio.sleep(0.45)
            holder.stdin.write("\n")
            holder.stdin.flush()
        rel = asyncio.create_task(release_later())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/v1/admin/tokens", json={"user": "synthetic-issued", "role": "member"},
                                  headers={"Authorization": "Bearer " + test_env["tokens"]["superadmin"]})
        await rel
        stop.set()
        await hb
        return r.status_code, max(b - a for a, b in zip(ticks, ticks[1:]))
    try:
        status, gap = _run(go())
    finally:
        holder.kill()
        holder.wait()
    assert status == 200
    assert gap < 0.15, f"event loop stalled {gap:.3f}s while the admin issue waited for the token lock"


# ============================================================ 6: memory in exact KiB
def _node(total_kib, used_kib, cpus=40):
    return json.dumps({"nodes": {"node01": {"state": "free", "resources_available": {
        "ngpus": 8, "ncpus": 100, "Qlist": "SCHEDULER_QUEUE", "mem": f"{total_kib}kb"}, "resources_assigned": {
        "ngpus": 7, "ncpus": 100 - cpus, "mem": f"{used_kib}kb"}}}})


def test_a_node_short_by_a_fraction_of_a_gib_is_refused():
    total = 2113276116
    need = 304 * 1024 ** 2
    used = int(1711.75 * 1024 ** 2)                                   # 303.627 GiB free
    assert total - used < need
    assert WorkerRegistry._free_nodes(_node(total, used), "SCHEDULER_QUEUE", 1, 36, need) == []
    assert len(WorkerRegistry._free_nodes(_node(total, total - need), "SCHEDULER_QUEUE", 1, 36, need)) == 1   # exactly enough


# ============================================================ 7: renamed launch TOML
def test_duplicate_guard_matches_a_renamed_group_launch_toml():
    base = "/x/models/qwen3-4b.toml"
    launch = "/scratch/models/cohost-qwen3-4b.toml"
    grp = SimpleNamespace(name="course-101", toml_overrides={"qwen3-4b": launch})
    job = {"job_state": "Q", "comment": "", "qtime": "",
           "Variable_List": {"MODEL_TOMLS": f"{launch}:/scratch/models/gemma-3-12b.toml", "WORKER_GROUP": "course-101"}}
    reg = WorkerRegistry(cfg=_cfg(groups={"course-101": grp}),
                         ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, json.dumps({"Jobs": {"7.PBS_SERVER": job}}), ""))))
    reg.refresh = AsyncMock(return_value={})
    spec = SimpleNamespace(name="qwen3-4b", served_name="qwen3-4b", toml_path=base)
    got = _run(reg.find_inflight_job(spec, "course-101"))
    assert got is not None and got["jobid"] == "7.PBS_SERVER"


@pytest.fixture(autouse=True)
def _writable_job_control_for_mocked_store(monkeypatch):
    # Store semantics are faked in this module; outage guards have their own suite.
    monkeypatch.setattr("llm_gateway.job_control.probe_writable", AsyncMock())
