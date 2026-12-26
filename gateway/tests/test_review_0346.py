"""v0.3.46 regression tests for the 2026-09-17 verification of v0.3.44 (remaining gaps),
plus the never-started-stream leak found while checking it.

Each block names the gap it pins. No cluster, no Postgres, no network: remote calls are
AsyncMocks or canned PBS replies; httpx is patched or given a fake transport."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from llm_gateway import proxy as proxy_mod
from llm_gateway import workers as W
from llm_gateway.workers import LocalForward, WorkerInfo, WorkerRegistry
from test_review_0344 import _cfg, _cohost_cfg, _drive, _replace_reg, _wi  # noqa: F401

_real_sleep = asyncio.sleep


def _run(c):
    return asyncio.run(c)


def _succ(i):
    return {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")}


# ============================================================ 1: never retire onto a dead successor
def test_successor_dying_mid_drain_keeps_the_predecessor_and_cancels_the_successor():
    old = {"90000": _wi(90000)}
    reg = _replace_reg(old, successor_ready=_succ, peers=["https://standby/health"])
    reg._qdel = AsyncMock(return_value=(0, ""))

    async def peer(jid, urls):                       # the successor dies while we drain
        reg.refresh = AsyncMock(return_value=dict(old))
        return 1, []
    reg._peer_inflight = AsyncMock(side_effect=peer)
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "draining"
    assert "lost readiness" in st["error"]
    assert st["predecessor"] == "still running; routable again"
    reg.stop_worker.assert_not_called()
    reg._qdel.assert_awaited_once_with("90001")
    assert "90000" not in reg._retiring


def test_successor_not_ready_at_the_fresh_pre_retire_check_blocks_the_qdel():
    old = {"90000": _wi(90000)}
    reg = _replace_reg(old, successor_ready=_succ)
    reg._qdel = AsyncMock(return_value=(0, ""))
    calls = {"forced": 0}
    orig = reg.refresh

    async def refresh(force=False):
        if force and reg._replacements.get("90000", {}).get("phase") == "retiring":
            calls["forced"] += 1
            return dict(old)                          # fresh read: the successor is gone
        return await orig(force)
    reg.refresh = refresh
    _, st = _run(_drive(reg))
    assert calls["forced"] == 1
    assert st["phase"] == "failed" and st["failed_at"] == "retiring" and "not ready at retirement" in st["error"]
    reg.stop_worker.assert_not_called()


def test_cohost_readiness_is_one_snapshot_not_latched():
    """Snapshots alternate between 'a ready' and 'b ready': never both in one read, so the
    replacement must not cut over (v0.3.46 latched; v0.3.47 read each model separately)."""
    cfg = _cohost_cfg(models=("a", "b"))
    old = {"90000__a": _wi(90000, served="a", group="course-101"), "90000__b": _wi(90000, served="b", group="course-101")}
    reg = _replace_reg(old, cfg=cfg,
                       successor_ready=lambda i: {("90001__a" if i % 2 else "90001__b"):
                                                  _wi(90001, served=("a" if i % 2 else "b"), group="course-101",
                                                      started="2026-09-17T02:00:00+08:00")})
    reg._qdel = AsyncMock(return_value=(0, ""))
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "booting"
    reg.stop_worker.assert_not_called()
    reg._open_forward.assert_not_called()


# ============================================================ 2: publish before acting
def test_draining_not_published_means_no_reroute_no_qdel_and_retries():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=_succ)
    reg._qdel = AsyncMock(return_value=(0, ""))
    writes = []

    async def write(jid, st, ttl):
        writes.append(st["phase"])
        return st["phase"] == "booting"               # booting ok, every later write fails
    reg._replace_marker_write = AsyncMock(side_effect=write)
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "draining" and "could not publish" in st["error"]
    assert writes.count("draining") == 3
    reg._open_forward.assert_not_called()
    reg.stop_worker.assert_not_called()
    assert "90000" not in reg._retiring                # the predecessor is routable again
    # v0.3.48: the successor is READY and rolling_back cannot be published either, so it is
    # kept (a visible duplicate) rather than cancelled under peers that still route to it.
    reg._qdel.assert_not_called()
    assert st["successor"].startswith("left running")


def test_retiring_not_published_blocks_the_qdel():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=_succ)
    reg._replace_marker_write = AsyncMock(side_effect=lambda jid, st, ttl: st["phase"] != "retiring")
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "retiring"
    reg.stop_worker.assert_not_called()


def test_lost_lease_blocks_progress():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=_succ)
    reg._replace_extend = AsyncMock(return_value=False)
    reg._qdel = AsyncMock(return_value=(0, ""))
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "draining"
    reg.stop_worker.assert_not_called()


# ============================================================ 4: ownership = Postgres lease
def _lease_reg():
    reg = _replace_reg({"90000": _wi(90000)}, cfg=_cfg(postgres_dsn="postgresql://x", submit_lease_mode="enforce"))
    # The lease store is faked below; model its writable prerequisite too.
    reg.job_control.check_database = AsyncMock(return_value=(True, ""))
    reg._replace_claim = W.WorkerRegistry._replace_claim.__get__(reg)
    return reg


def test_replace_ownership_uses_the_lease_with_a_unique_operation_owner():
    from llm_gateway.db import leases as L
    reg = _lease_reg()
    owners = []

    async def acquire(dsn, served, owner, ttl, slot=0, grp=None):
        owners.append((served, owner))
        return True, None
    with patch.object(L, "acquire", AsyncMock(side_effect=acquire)):
        st = _run(reg._replace_claim("90000", {"op": "gateway-a.1#aa", "group": "gateway-admin"}, 600))
    assert st is None and owners == [("replace:90000", "gateway-a.1#aa")]
    reg._replace_marker_claim.assert_not_called()


def test_lease_held_by_another_operation_refuses():
    from llm_gateway.db import leases as L
    reg = _lease_reg()
    holder = L.Lease(served_name="replace:90000", slot=0, owner="gateway-a.2#bb", grp=None, acquired_at=0, expires_at=9e12)
    with patch.object(L, "acquire", AsyncMock(return_value=(False, holder))):
        with pytest.raises(RuntimeError, match="already in progress on gateway-a.2"):
            _run(reg.replace_worker("90000"))
    reg._submit.assert_not_called()


def test_lease_database_unreachable_refuses():
    from llm_gateway.db import leases as L
    reg = _lease_reg()
    with patch.object(L, "acquire", AsyncMock(side_effect=L.LeaseError("connection refused"))):
        with pytest.raises(RuntimeError, match="cannot take the replacement lease"):
            _run(reg.replace_worker("90000"))
    reg._submit.assert_not_called()


def test_two_operations_reclaiming_an_expired_lease_get_one_winner():
    """The lease CAS in SQL terms: an expired row is taken over by exactly one owner.
    Modelled with a lock-serialized fake of the statement's semantics."""
    from llm_gateway.db import leases as L
    rows, lock = {"replace:90000": ("dead#op", -1.0)}, asyncio.Lock()

    async def acquire(dsn, served, owner, ttl, slot=0, grp=None):
        async with lock:
            cur = rows.get(served)
            if cur is None or cur[1] < 0 or cur[0] == owner:
                rows[served] = (owner, 1.0)
                return True, None
            return False, L.Lease(served_name=served, slot=0, owner=cur[0], grp=None, acquired_at=0, expires_at=9e12)

    async def go():
        a, b = _lease_reg(), _lease_reg()
        with patch.object(L, "acquire", AsyncMock(side_effect=acquire)):
            return await asyncio.gather(a._replace_claim("90000", {"op": "A#1"}, 600),
                                        b._replace_claim("90000", {"op": "B#2"}, 600))
    res = _run(go())
    assert sorted(r is None for r in res) == [False, True]


def test_marker_removal_is_scoped_to_the_operation():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))
    _run(reg._replace_marker_remove("90000", "gateway-a.1#aa"))
    cmd = reg.ssh.exec_remote.await_args.args[0][-1]
    assert 'grep -qF \'"op":"gateway-a.1#aa"\'' in cmd and "then rm -f" in cmd
    assert '"op"' in WorkerRegistry._marker_body({"op": "gateway-a.1#aa", "old": "90000"}, 60)


def test_marker_removal_leaves_another_operations_marker(tmp_path):
    """Run the generated command against real files (scratch dir, no SSH)."""
    import subprocess
    marker = tmp_path / "90000.replace"
    reg = WorkerRegistry(cfg=_cfg(cluster_registry_dir=str(tmp_path)), ssh=SimpleNamespace())

    async def local_exec(argv, timeout=10.0):
        p = subprocess.run(argv, capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr
    reg.ssh.exec_remote = local_exec
    marker.write_text(WorkerRegistry._marker_body({"old": "90000", "op": "B#2", "phase": "draining"}, 60))
    _run(reg._replace_marker_remove("90000", "A#1"))
    assert marker.exists()
    _run(reg._replace_marker_remove("90000", "B#2"))
    assert not marker.exists()


# ============================================================ 3: in-flight counts owned by requests
def _cohost_fwds():
    a = LocalForward(local_port=40001, served_name="A", worker=_wi(1, served="A", group="tenant"))
    b = LocalForward(local_port=40002, served_name="B", worker=_wi(1, served="B", group="tenant"))
    return a, b


def test_evicting_one_cohost_tunnel_keeps_other_requests_counted():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(cancel_forward=AsyncMock()))
    a, b = _cohost_fwds()
    reg._replica_forwards = {("1", "A"): a, ("1", "B"): b}
    reg.inflight_begin(a)
    assert _run(proxy_mod._register_forward_failure(reg, b, immediate=True)) is True
    assert reg._replica_forwards == {("1", "A"): a}
    assert reg._inflight == {"1": 1}
    reg.inflight_end(a)
    assert reg._inflight == {}


def test_replica_gc_of_a_dead_job_leaves_counts_to_their_requests():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(cancel_forward=AsyncMock()))
    a, _ = _cohost_fwds()
    reg._replica_forwards = {("1", "A"): a}
    reg._inflight = {"1": 1}
    reg._cache = {"2__A": _wi(2, served="A")}
    reg._live_pbs_jobids = AsyncMock(return_value={"2"})
    _run(reg._gc_forwards_locked())
    assert reg._replica_forwards == {} and reg._inflight == {"1": 1}


class _Scanner:
    def __init__(self):
        self.finished = []

    def feed(self, chunk):
        pass

    def finish(self, status):
        if not self.finished:
            self.finished.append(status)


class _Up:
    status_code = 200
    headers = {"content-type": "application/json"}

    def __init__(self):
        self.closed = False

    async def aiter_raw(self):
        yield b'{"choices": []}'

    async def aclose(self):
        self.closed = True


def test_client_gone_before_the_response_starts_leaks_nothing(monkeypatch):
    """Found 2026-09-17 while verifying: Starlette (ASGI spec 2.3, what uvicorn advertises)
    cancels the send task before the body iterator starts when the client already left."""
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(cancel_forward=AsyncMock()))
    fwd = LocalForward(local_port=40001, served_name="m", worker=_wi(7, served="m"))
    up, scanner = _Up(), _Scanner()
    closed = {"client": False}

    async def send_up(self, req, stream=True):
        return up

    async def aclose(self):
        closed["client"] = True
    monkeypatch.setattr(httpx.AsyncClient, "send", send_up)
    monkeypatch.setattr(httpx.AsyncClient, "aclose", aclose)

    async def go():
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", fwd, b"{}", {},
                                                 SimpleNamespace(upstream_request_timeout=5),
                                                 scanner=scanner, registry=reg)
        assert reg._inflight == {"7": 1}

        async def receive():
            return {"type": "http.disconnect"}

        async def send(msg):
            await _real_sleep(0)
        await resp({"type": "http", "asgi": {"spec_version": "2.3"}, "method": "POST", "path": "/"}, receive, send)
    _run(go())
    assert reg._inflight == {}
    assert scanner.finished == [499]
    assert up.closed and closed["client"]


def test_full_response_through_the_guard_is_accounted_once(monkeypatch):
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(cancel_forward=AsyncMock()))
    fwd = LocalForward(local_port=40001, served_name="m", worker=_wi(7, served="m"))
    fwd.consecutive_failures = 2
    up, scanner = _Up(), _Scanner()

    async def send_up(self, req, stream=True):
        return up
    monkeypatch.setattr(httpx.AsyncClient, "send", send_up)
    sent = []

    async def go():
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", fwd, b"{}", {},
                                                 SimpleNamespace(upstream_request_timeout=5),
                                                 scanner=scanner, registry=reg)
        pending = asyncio.Event()

        async def receive():
            await pending.wait()                     # client stays connected
            return {"type": "http.disconnect"}

        async def send(msg):
            sent.append(msg["type"])
        await resp({"type": "http", "asgi": {"spec_version": "2.3"}, "method": "POST", "path": "/"}, receive, send)
    _run(go())
    assert "http.response.body" in sent
    assert scanner.finished == [200] and reg._inflight == {} and fwd.consecutive_failures == 0


def test_cancel_before_upstream_headers_records_499_and_closes_the_client(monkeypatch):
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(cancel_forward=AsyncMock()))
    fwd = LocalForward(local_port=40001, served_name="m", worker=_wi(7, served="m"))
    scanner = _Scanner()
    closed = {"client": False}
    started = asyncio.Event()

    async def send_up(self, req, stream=True):
        started.set()
        await asyncio.Event().wait()

    async def aclose(self):
        closed["client"] = True
    monkeypatch.setattr(httpx.AsyncClient, "send", send_up)
    monkeypatch.setattr(httpx.AsyncClient, "aclose", aclose)

    async def go():
        task = asyncio.create_task(proxy_mod.proxy_passthrough(
            "POST", "/v1/chat/completions", fwd, b"{}", {}, SimpleNamespace(upstream_request_timeout=5),
            scanner=scanner, registry=reg))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    _run(go())
    assert reg._inflight == {} and scanner.finished == [499] and closed["client"]


def test_coldstart_generator_that_never_started_still_records_the_request():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    scanner = _Scanner()

    async def go():
        resp = await proxy_mod.proxy_with_coldstart_sse("POST", "/v1/chat/completions",
                                                        SimpleNamespace(served_name="m"), reg, b"{}", {},
                                                        SimpleNamespace(upstream_request_timeout=5,
                                                                        cold_start_max_seconds=5),
                                                        scanner=scanner)

        async def receive():
            return {"type": "http.disconnect"}

        async def send(msg):
            await _real_sleep(0)
        await resp({"type": "http", "asgi": {"spec_version": "2.3"}, "method": "POST", "path": "/"}, receive, send)
    _run(go())
    assert scanner.finished == [499] and reg._inflight == {}


# ============================================================ 6: peer replies must be real counters
@pytest.mark.parametrize("status,body", [
    (503, {"error": "unavailable"}),
    (200, {"status": "ok"}),                                          # no routing counters
    (200, {"routing": {"inflight": {}}}),                             # no process identity
    (200, {"routing": {"inflight": []}, "process": {"pid": 1}}),      # wrong type
])
def test_peer_replies_without_valid_counters_are_unknown_not_zero(monkeypatch, status, body):
    async def get(self, url):
        return httpx.Response(status, json=body)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    assert _run(reg._peer_inflight("90000", ["https://peer/health"])) == (0, ["https://peer/health"])


def test_valid_peer_reply_is_counted(monkeypatch):
    async def get(self, url):
        return httpx.Response(200, json={"routing": {"inflight": {"90000": 3}}, "process": {"pid": 77}})
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    assert _run(reg._peer_inflight("90000", ["https://peer/health"])) == (3, [])


# ============================================================ 7: the real cohost job shape
@pytest.mark.parametrize("value,kib", [("100gb", 100 * 1024 ** 2), ("2113276116kb", 2113276116), ("512mb", 512 * 1024),
                                       ("2048mb", 2048 * 1024), ("2tb", 2 * 1024 ** 3), ("1000", 1000 * 1024 ** 2),
                                       ("1073741824b", 1024 ** 2), ("", 0), (None, 0), ("junk", 0)])
def test_kib_parser(value, kib):
    assert WorkerRegistry._kib(value) == kib


def _course(tmp_path, shapes):
    names = list(shapes)
    specs, overrides = {}, {}
    for n, (g, c, m) in shapes.items():
        base = tmp_path / f"{n}.toml"
        base.write_text('[pbs]\ngpus_per_node = 8\nncpus = 96\nmem = "1000gb"\n')
        pinned = tmp_path / f"sc_{n}.toml"
        pinned.write_text(f'[pbs]\ngpus_per_node = {g}\nncpus = {c}\nmem = "{m}"\n')
        specs[n] = SimpleNamespace(name=n, served_name=n, toml_path=base)
        overrides[n] = str(pinned)
    grp = SimpleNamespace(name="course-101", pbs_project="course", models=names, placement="cohost",
                          effective_queue=lambda _s: "SCHEDULER_QUEUE", toml_overrides=overrides)
    return specs, grp


def test_cohost_shape_uses_launch_tomls_and_sums_cpus_and_memory(tmp_path):
    specs, grp = _course(tmp_path, {"qwen3.6-35b": (1, 12, "120gb"), "gemma-3-12b": (1, 8, "80gb"),
                                    "qwen3-4b": (1, 8, "64gb"), "qwen3-embedding": (1, 8, "40gb")})
    reg = WorkerRegistry(cfg=SimpleNamespace(groups={"course-101": grp}, models=specs), ssh=SimpleNamespace())
    assert reg._job_shape(specs["qwen3-4b"], grp) == (1, 1, 36, 304 * 1024 ** 2)
    solo = SimpleNamespace(name="solo", served_name="solo", toml_path=tmp_path / "gemma-3-12b.toml")
    assert reg._job_shape(solo, None) == (1, 8, 96, 1000 * 1024 ** 2)


def test_cohost_capacity_refuses_a_node_without_the_cores_or_memory(tmp_path):
    specs, grp = _course(tmp_path, {"qwen3.6-35b": (1, 12, "120gb"), "gemma-3-12b": (1, 8, "80gb"),
                                    "qwen3-4b": (1, 8, "64gb"), "qwen3-embedding": (1, 8, "40gb")})
    jobs = json.dumps({"Jobs": {"1.PBS_SERVER": {"job_state": "R", "project": "course", "Resource_List": {"ngpus": 1}}}})

    def node(free_cpus, free_mem_kb):
        return json.dumps({"nodes": {"node01": {"state": "free", "resources_available": {
            "ngpus": 8, "ncpus": 100, "Qlist": "SCHEDULER_QUEUE", "mem": "2113276116kb"}, "resources_assigned": {
            "ngpus": 7, "ncpus": 100 - free_cpus, "mem": f"{2113276116 - free_mem_kb}kb"}}}})
    cfg = SimpleNamespace(groups={"course-101": grp}, models=specs)
    for free_cpus, free_mem_gb, ok in ((12, 400, False), (40, 100, False), (40, 400, True)):
        reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(side_effect=[
            (0, "Server: cluster1\n    max_run_res.ngpus = [p:course=2]", ""), (0, jobs, ""),
            (0, node(free_cpus, free_mem_gb * 1024 ** 2), "")])))
        cap = _run(reg.pbs_capacity(specs["qwen3-4b"], grp))
        assert cap["ok"] is ok, (free_cpus, free_mem_gb, cap)
        if not ok:
            assert cap["reason"] == "no_node" and "36 cores, 304 GB" in cap["detail"]


# ============================================================ 8: duplicate guard per model
def test_half_booted_cohost_is_a_boot_in_flight_for_the_loading_model():
    toml = "/x/models/course-101/qwen3-4b.toml"
    job = {"job_state": "R", "Variable_List": {"MODEL_TOMLS": f"/x/gemma-3-12b.toml:{toml}", "WORKER_GROUP": "course-101"}}
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, json.dumps({"Jobs": {"7.PBS_SERVER": job}}), ""))))
    reg.refresh = AsyncMock(return_value={"7__gemma-3-12b": _wi(7, served="gemma-3-12b", group="course-101")})
    want = SimpleNamespace(name="qwen3-4b", served_name="qwen3-4b", toml_path=toml)
    got = _run(reg.find_inflight_job(want, "course-101"))
    assert got is not None and got["jobid"] == "7.PBS_SERVER"
    reg.refresh = AsyncMock(return_value={"7__qwen3-4b": _wi(7, served="qwen3-4b", group="course-101")})
    assert _run(reg.find_inflight_job(want, "course-101")) is None       # this model is ready: not a boot


# ============================================================ 5: sibling claims follow the job
def _claims_reg(states=None):
    reg = WorkerRegistry(cfg=_cfg(cold_start_max_seconds=600), ssh=SimpleNamespace())
    reg.release_submit_marker = AsyncMock()
    reg.refresh = AsyncMock(return_value={})
    reg.pbs_job_status = AsyncMock(side_effect=lambda jid: (states or {}).get(jid))
    return reg


def test_claims_of_a_failed_job_are_released_by_the_sweep():
    reg = _claims_reg({"90001": {"jobid": "90001.PBS_SERVER", "state": "F", "comment": "", "exec_vnode": ""}})
    reg._track_claim("90001.PBS_SERVER", "qwen3-4b", {"gateway_id": "g"})
    reg._track_claim("90001", "gemma-3-12b", {"gateway_id": "g"})
    assert _run(reg._sweep_job_claims()) == 2
    assert reg._job_claims == {}
    assert sorted(c.args[0] for c in reg.release_submit_marker.await_args_list) == ["gemma-3-12b", "qwen3-4b"]


def test_claims_of_a_job_still_loading_are_kept():
    reg = _claims_reg({"90001": {"jobid": "90001.PBS_SERVER", "state": "R", "comment": "", "exec_vnode": ""}})
    reg.refresh = AsyncMock(return_value={"90001__qwen3-4b": _wi(90001, served="qwen3-4b")})
    reg._track_claim("90001", "qwen3-4b", {"gateway_id": "g"})
    reg._track_claim("90001", "gemma-3-12b", {"gateway_id": "g"})
    assert _run(reg._sweep_job_claims()) == 0
    reg.release_submit_marker.assert_not_called()
    reg.refresh = AsyncMock(return_value={"90001__qwen3-4b": _wi(90001, served="qwen3-4b"),
                                          "90001__gemma-3-12b": _wi(90001, served="gemma-3-12b")})
    assert _run(reg._sweep_job_claims()) == 2                          # every claimed model ready
    assert reg._job_claims == {}


def test_held_and_exiting_jobs_release_their_claims():
    for st in ({"state": "H", "comment": "job held, too many failed attempts to run"}, {"state": "E", "comment": ""}):
        reg = _claims_reg({"5": {"jobid": "5.PBS_SERVER", "exec_vnode": "", **st}})
        reg._track_claim("5", "m", {"gateway_id": "g"})
        assert _run(reg._sweep_job_claims()) == 1


def test_real_cohost_submit_tracks_sibling_claims(test_env):
    import dataclasses
    cfg = test_env["cfg"]
    group = dataclasses.replace(cfg.groups["cs101"], models=("glm-5.2", "glm-5.2-mini"), placement="cohost")
    cfg.groups["cs101"] = group
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "90001.PBS_SERVER\n", ""))))
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.claim_submit_marker = AsyncMock(side_effect=lambda s: {"gateway_id": "g", "served": s})
    reg._admission_check = AsyncMock()
    reg._pick_pinned_host = AsyncMock(return_value=None)
    jid = _run(reg._submit(cfg.models["glm-5.2"], group))
    assert jid == "90001.PBS_SERVER"
    assert list(reg._job_claims["90001"]["claims"]) == ["glm-5.2-mini"]


from test_rbac import test_env  # noqa: E402,F401


def test_failed_replacement_cancels_the_successor_and_sweeps_its_claims():
    reg = _replace_reg({"90000": _wi(90000)}, cfg=_cfg(cold_start_max_seconds=30))
    reg._qdel = AsyncMock(return_value=(0, ""))
    reg.pbs_job_status = AsyncMock(return_value={"jobid": "90001.PBS_SERVER", "state": "E", "comment": "", "exec_vnode": ""})
    reg.release_submit_marker = AsyncMock()
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "booting" and st["predecessor"] == "untouched"
    reg._qdel.assert_awaited_once_with("90001")
    assert st["successor"].startswith("cancelled")
    assert reg._job_claims == {}                                       # the primary claim went with it


def test_prewalltime_successor_claim_is_tracked():
    reg = WorkerRegistry(cfg=_cfg(replacement_lead_seconds=900, models={"glm-5.3": SimpleNamespace(served_name="glm-5.3")}),
                         ssh=SimpleNamespace())
    reg.refresh = AsyncMock(return_value={"1": _wi(1)})
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.find_inflight_job = AsyncMock(return_value=None)   # v0.3.63: loop defers to PBS too
    reg._walltime_seconds_for = lambda served, w: 3600
    reg._worker_remaining_seconds = lambda w, s: 60.0
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "g"})
    reg._submit = AsyncMock(return_value="2.PBS_SERVER")
    assert _run(reg._maybe_submit_replacements()) == 1
    assert reg._job_claims["2"]["claims"] == {"glm-5.3": {"gateway_id": "g"}}
