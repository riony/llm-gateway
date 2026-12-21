"""v0.3.43 operator replacement (make-before-break): POST /v1/admin/workers/{jid}/replace
submits a successor with reason="replacement", waits for it to be ready, routes new
requests to it, drains the predecessor's in-flight requests and only then qdels it.
The predecessor is never touched until the successor is ready. No cluster, no sleep."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import pytest
from llm_gateway import workers as W
from llm_gateway.workers import WorkerRegistry, WorkerInfo

_real_sleep = asyncio.sleep     # patched below on the shared module: never recurse into the patch


def _wi(jid, served="glm-5.3", group="gateway-admin", state="ready", started="2026-09-17T01:00:00+08:00"):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="10.0.0.1",
                      port=30000, state=state, started_at=started, last_activity=1,
                      idle_timeout_minutes=0, group=group)


def _cfg(passive=False, cold=60, grace=300):
    return SimpleNamespace(passive=passive, cold_start_max_seconds=cold, graceful_shutdown_seconds=grace,
                           registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off",
                           postgres_dsn="", submit_lease_mode="off", replacement_lead_seconds=0,
                           models={"glm-5.3": SimpleNamespace(name="glm-5.3", served_name="glm-5.3")},
                           groups={"gateway-admin": SimpleNamespace(name="gateway-admin")},
                           shared_worker_groups=lambda g: {g})


def _reg(cfg=None, cache=None, ready_after=1):
    """Registry with the cluster mocked out. `ready_after` = how many refreshes until
    the successor 90001 shows up ready (the old worker 90000 is ready throughout)."""
    reg = WorkerRegistry(cfg=cfg or _cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))
    base = cache if cache is not None else {"90000": _wi(90000)}
    calls = {"n": 0}

    async def refresh(force=False):
        calls["n"] += 1
        out = dict(base)
        if calls["n"] > ready_after and "90001" not in out and ready_after >= 0:
            out["90001"] = _wi(90001, started="2026-09-17T02:00:00+08:00")
        reg._cache = out
        return out
    reg.refresh = refresh
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "t"})
    reg.release_submit_marker = AsyncMock()
    reg._submit = AsyncMock(return_value="90001.PBS_SERVER")
    reg._check_boot_alive = AsyncMock()
    reg._open_forward = AsyncMock()
    reg.stop_worker = AsyncMock(return_value={"qdel": "ok", "stopped": True})
    # v0.3.44 hooks: shared-dir replace marker, capacity pre-check, peer drain
    reg._replace_marker_claim = AsyncMock(return_value=None)
    reg._replace_marker_write = AsyncMock()
    reg._replace_marker_remove = AsyncMock()
    reg.pbs_capacity = AsyncMock(return_value={"ok": True, "reason": None, "detail": ""})
    reg._peer_inflight = AsyncMock(return_value=(0, []))
    return reg


async def _no_sleep(_s):
    await _real_sleep(0)


def _run(coro):
    return asyncio.run(coro)


async def _replace_and_finish(reg, jid="90000", **kw):
    with patch.object(W.asyncio, "sleep", _no_sleep):
        st = await reg.replace_worker(jid, **kw)
        task = reg._replacement_tasks.get(jid)
        if task:
            await task
    return st, reg._replacements[jid]


# ---- refusals: nothing is submitted, nothing is stopped ---------------------

def test_unknown_worker_is_lookup_error():
    reg = _reg()
    with pytest.raises(LookupError):
        _run(reg.replace_worker("77777"))
    reg._submit.assert_not_called()


def test_non_numeric_id_rejected():
    reg = _reg()
    with pytest.raises(ValueError):
        _run(reg.replace_worker("90000.PBS_SERVER; rm -rf"))


def test_not_ready_worker_refused():
    reg = _reg(cache={"90000": _wi(90000, state="booting")})
    with pytest.raises(RuntimeError, match="not ready"):
        _run(reg.replace_worker("90000"))
    reg._submit.assert_not_called()


def test_passive_gateway_refuses():
    reg = _reg(cfg=_cfg(passive=True))
    with pytest.raises(RuntimeError, match="passive"):
        _run(reg.replace_worker("90000"))


def test_pending_submit_refuses():
    reg = _reg()
    reg.find_pending_submit = AsyncMock(return_value={"gateway_id": "other"})
    with pytest.raises(RuntimeError, match="already in flight"):
        _run(reg.replace_worker("90000"))
    reg._submit.assert_not_called()


def test_submit_failure_releases_marker_and_leaves_old_alone():
    reg = _reg()
    reg._submit = AsyncMock(side_effect=RuntimeError("qsub: PBSE_NORELYMOM"))
    with pytest.raises(RuntimeError):
        _run(reg.replace_worker("90000"))
    reg.release_submit_marker.assert_awaited_once()
    reg.stop_worker.assert_not_called()
    assert "90000" not in reg._replacements


# ---- the happy path, in order ----------------------------------------------

def test_make_before_break_sequence():
    reg = _reg(ready_after=2)
    order = []
    reg._open_forward = AsyncMock(side_effect=lambda served, w: order.append(("forward", reg._jid(w))))
    reg.stop_worker = AsyncMock(side_effect=lambda jid, **kw: order.append(("stop", jid)) or {"qdel": "ok", "stopped": True})
    st0, st = _run(_replace_and_finish(reg))
    # submitted as a replacement (ceiling-exempt), returned immediately in phase booting
    reg._submit.assert_awaited_once()
    assert reg._submit.await_args.kwargs.get("reason") == "replacement"
    assert st0["phase"] == "booting" and st0["new"] == "90001" and st0["old"] == "90000"
    # forward swapped to the successor BEFORE the predecessor was stopped
    assert order == [("forward", "90001"), ("stop", "90000")]
    assert st["phase"] == "done" and st["qdel"] == "ok" and st["inflight_at_retire"] == 0
    assert st["successor_ready_at"] and st["updated_at"]
    reg.release_submit_marker.assert_awaited_once()      # released once the successor is ready
    assert "90000" not in reg._retiring                   # cleared when finished


def test_drain_waits_for_inflight_then_retires():
    reg = _reg(ready_after=1)
    reg._inflight["90000"] = 2
    seen = []

    async def sleep(_s):
        # each drain tick, one in-flight request completes
        if reg._replacements.get("90000", {}).get("phase") == "draining" and reg._inflight.get("90000"):
            seen.append(reg._inflight["90000"])
            reg.inflight_end(SimpleNamespace(worker=_wi(90000)))
        await _real_sleep(0)

    async def go():
        with patch.object(W.asyncio, "sleep", sleep):
            await reg.replace_worker("90000")
            await reg._replacement_tasks["90000"]
    _run(go())
    st = reg._replacements["90000"]
    assert seen == [2, 1], "stop_worker must wait for in-flight to reach zero"
    assert st["phase"] == "done" and st["inflight_at_retire"] == 0
    reg.stop_worker.assert_awaited_once()
    assert reg.stop_worker.await_args.args == ("90000",)       # v0.5.3: + progress=st


def test_drain_timeout_retires_anyway_and_records_count():
    reg = _reg(ready_after=1, cfg=_cfg(grace=0))       # drain_timeout 0 -> one check, then retire
    reg._inflight["90000"] = 3
    _, st = _run(_replace_and_finish(reg))
    assert st["phase"] == "done" and st["inflight_at_retire"] == 3
    reg.stop_worker.assert_awaited_once()
    assert reg.stop_worker.await_args.args == ("90000",)       # v0.5.3: + progress=st


def test_explicit_drain_timeout_overrides_config():
    reg = _reg(ready_after=1)
    st0, _ = _run(_replace_and_finish(reg, drain_timeout_seconds=42))
    assert st0["drain_timeout_seconds"] == 42


def test_retiring_worker_gets_no_new_requests_while_draining():
    """While the old worker drains, find_candidates must skip it even though the
    registry still lists it ready — new requests land on the successor only."""
    reg = _reg(ready_after=0)
    async def go():
        reg._retiring.add("90000")
        await reg.refresh()
        c = await reg.find_candidates("glm-5.3", "gateway-admin")
        return [reg._jid(w) for w in c]
    assert _run(go()) == ["90001"]


# ---- successor failure: predecessor untouched ------------------------------

def test_successor_dies_leaves_old_worker_untouched():
    reg = _reg(ready_after=-1)                           # never becomes ready
    reg._check_boot_alive = AsyncMock(side_effect=RuntimeError("PBS job 90001 ended (F) during boot"))
    _, st = _run(_replace_and_finish(reg))
    assert st["phase"] == "failed" and "90001" in st["error"]
    reg.stop_worker.assert_not_called()
    reg._open_forward.assert_not_called()
    reg.release_submit_marker.assert_awaited_once()      # marker never leaks
    assert "90000" not in reg._retiring


def test_successor_timeout_leaves_old_worker_untouched():
    reg = _reg(ready_after=-1, cfg=_cfg(cold=0))
    _, st = _run(_replace_and_finish(reg))
    assert st["phase"] == "failed" and "not ready within" in st["error"]
    reg.stop_worker.assert_not_called()


def test_double_replace_refused_while_in_progress_and_allowed_after():
    reg = _reg(ready_after=-1, cfg=_cfg(cold=0))
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            await reg.replace_worker("90000")
            with pytest.raises(RuntimeError, match="already in progress"):
                await reg.replace_worker("90000")
            await reg._replacement_tasks["90000"]         # -> failed (terminal)
            st = await reg.replace_worker("90000")        # terminal: allowed again
            await reg._replacement_tasks["90000"]
            return st
    assert _run(go())["phase"] == "booting"


def test_status_view_is_a_copy():
    reg = _reg()
    reg._replacements["1"] = {"phase": "done"}
    v = reg.replacements_status()
    v["1"]["phase"] = "x"
    assert reg._replacements["1"]["phase"] == "done"


# ---- admin route: auth, scoping, status codes ------------------------------

from test_rbac import test_env, client, hdr  # noqa: E402,F401


def _patch_registry(client, *, replace=None, cache=None):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(return_value=cache or {})
    if replace is not None:
        reg.replace_worker = AsyncMock(side_effect=replace) if isinstance(replace, Exception) \
            else AsyncMock(return_value=replace)
    return reg


def test_route_superadmin_202(client, test_env):
    st = {"old": "90000", "new": "90001", "served": "glm-5.2", "group": "gateway-admin", "phase": "booting"}
    reg = _patch_registry(client, replace=st)
    r = client.post("/v1/admin/workers/90000/replace?drain_timeout_seconds=30",
                    headers=hdr(test_env["tokens"]["superadmin"]))
    assert r.status_code == 202, r.text
    assert r.json()["new"] == "90001"
    reg.replace_worker.assert_awaited_once_with("90000", 30)


def test_route_maps_registry_errors(client, test_env):
    h = hdr(test_env["tokens"]["superadmin"])
    for exc, code in ((LookupError("nope"), 404), (RuntimeError("busy"), 409), (ValueError("bad"), 400)):
        _patch_registry(client, replace=exc)
        assert client.post("/v1/admin/workers/90000/replace", headers=h).status_code == code
    assert client.post("/v1/admin/workers/abc/replace", headers=h).status_code == 400
    assert client.post("/v1/admin/workers/1/replace?drain_timeout_seconds=99999", headers=h).status_code == 400


def test_route_owner_scoped_to_own_group(client, test_env):
    h = hdr(test_env["tokens"]["project_owner"])
    _patch_registry(client, replace={"phase": "booting"}, cache={"90000": _wi(90000, group="gateway-admin")})
    assert client.post("/v1/admin/workers/90000/replace", headers=h).status_code == 403
    _patch_registry(client, replace={"phase": "booting"}, cache={})
    assert client.post("/v1/admin/workers/90000/replace", headers=h).status_code == 404
    reg = _patch_registry(client, replace={"phase": "booting", "group": "cs101"},
                          cache={"90000": _wi(90000, group="cs101")})
    assert client.post("/v1/admin/workers/90000/replace", headers=h).status_code == 202
    reg.replace_worker.assert_awaited_once()


def test_route_member_forbidden(client, test_env):
    r = client.post("/v1/admin/workers/90000/replace", headers=hdr(test_env["tokens"]["member"]))
    assert r.status_code == 403


def test_status_route_and_health(client, test_env):
    reg = client.app.state.registry
    reg._replacements["90000"] = {"old": "90000", "new": "90001", "phase": "draining", "group": "cs101"}
    assert client.get("/v1/admin/workers/90000/replace",
                      headers=hdr(test_env["tokens"]["project_owner"])).json()["phase"] == "draining"
    assert client.get("/v1/admin/workers/90000/replace",
                      headers=hdr(test_env["tokens"]["superadmin"])).status_code == 200
    assert client.get("/v1/admin/workers/55555/replace",
                      headers=hdr(test_env["tokens"]["superadmin"])).status_code == 404
    reg._replacements["90000"]["group"] = "gateway-admin"
    assert client.get("/v1/admin/workers/90000/replace",
                      headers=hdr(test_env["tokens"]["project_owner"])).status_code == 403
    assert client.get("/health").json()["replacements"]["90000"]["phase"] == "draining"
