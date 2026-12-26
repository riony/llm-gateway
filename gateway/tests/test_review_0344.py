"""v0.3.44 regression tests for the 2026-09-17 external review of v0.3.43 (findings 3-10)
and the course-101 replacement that queued behind its project cap (59192 -> 67384).

Each block names the finding it pins. No cluster, no Postgres, no shared SSH socket:
every remote call is a per-test AsyncMock or a canned PBS reply."""
import asyncio
import json
import time as _time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from llm_gateway import proxy as proxy_mod
from llm_gateway import workers as W
from llm_gateway.workers import LocalForward, WorkerInfo, WorkerRegistry

_real_sleep = asyncio.sleep


def _run(c):
    return asyncio.run(c)


def _wi(jid, served="glm-5.3", group="gateway-admin", state="ready", started="2026-09-17T01:00:00+08:00", port=30000):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="10.0.0.1",
                      port=port, state=state, started_at=started, last_activity=1,
                      idle_timeout_minutes=0, group=group, reg_file=f"{jid}__{served}.json")


def _cfg(**kw):
    base = dict(passive=False, cold_start_max_seconds=60, graceful_shutdown_seconds=300,
                registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off",
                postgres_dsn="", submit_lease_mode="off", replacement_lead_seconds=0,
                forward_port_low=40000, forward_port_high=40100, gateway_id="gw-test",
                models={"glm-5.3": SimpleNamespace(name="glm-5.3", served_name="glm-5.3")},
                groups={"gateway-admin": SimpleNamespace(name="gateway-admin", placement="separate", models=("glm-5.3",))},
                shared_worker_groups=lambda g: {g})
    base.update(kw)
    return SimpleNamespace(**base)


# ============================================================ finding 3: diagnostics ownership
from test_rbac import test_env, client, hdr  # noqa: E402,F401


@pytest.mark.parametrize("route", ["/v1/admin/workers/90000/logs", "/v1/admin/workers/90000/pbs-stats"])
def test_owner_cannot_read_another_groups_worker_and_no_ssh_runs(client, test_env, route):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(return_value={"90000__glm-5.2": _wi(90000, served="glm-5.2", group="gateway-admin")})
    reg.ssh.exec_remote = AsyncMock(return_value=(0, "secret log line", ""))
    for tok in ("project_owner", "project_admin"):
        r = client.get(route, headers=hdr(test_env["tokens"][tok]))
        assert r.status_code == 403, (tok, r.status_code)
    reg.ssh.exec_remote.assert_not_awaited()


@pytest.mark.parametrize("route", ["/v1/admin/workers/90000/logs", "/v1/admin/workers/90000/pbs-stats"])
def test_finished_job_ownership_comes_from_job_history(client, test_env, route):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(return_value={})
    reg.ssh.exec_remote = AsyncMock(return_value=(0, "log", ""))
    h = hdr(test_env["tokens"]["project_owner"])                       # group cs101
    client.app.state.usage_db.job_group = lambda jid: "gateway-admin"
    assert client.get(route, headers=h).status_code == 403
    client.app.state.usage_db.job_group = lambda jid: None
    assert client.get(route, headers=h).status_code == 404
    client.app.state.usage_db.job_group = lambda jid: "cs101"
    assert client.get(route, headers=h).status_code not in (403, 404)
    assert client.get(route, headers=hdr(test_env["tokens"]["superadmin"])).status_code not in (403, 404)


def test_usage_db_job_group_reads_latest_history_row(tmp_path):
    from llm_gateway.usage import UsageDB
    db = UsageDB(tmp_path / "u.db")
    assert db.job_group("123") is None
    db.record_job_event(jobid="123.PBS_SERVER", jobid_short="123", group_name="lab-a", pbs_project="p",
                        model="m", served_name="m", state="submitted")
    assert db.job_group("123") == "lab-a"


# ============================================================ finding 4: cohost replica tunnels
def test_cohost_replica_forwards_are_per_model():
    a_old = _wi(1, served="qwen3-4b", port=31001, started="2026-09-17T01:00:00+08:00")
    b_old = _wi(1, served="gemma-3-12b", port=31002, started="2026-09-17T01:00:00+08:00")
    a_new = _wi(2, served="qwen3-4b", port=32001, started="2026-09-17T02:00:00+08:00")
    b_new = _wi(2, served="gemma-3-12b", port=32002, started="2026-09-17T02:00:00+08:00")
    cache = {"1__a": a_old, "1__b": b_old, "2__a": a_new, "2__b": b_new}
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(open_forward=AsyncMock(), cancel_forward=AsyncMock()))
    reg.refresh = AsyncMock(return_value=cache)
    ports = iter(range(40001, 40100))
    reg._pick_local_port = lambda: next(ports)

    async def go():
        await reg._open_forward("qwen3-4b", a_new)
        await reg._open_forward("gemma-3-12b", b_new)
        ra = await reg._open_forward("qwen3-4b", a_old)          # replica of job 1, model A
        rb = await reg._open_forward("gemma-3-12b", b_old)       # replica of job 1, model B
        return ra, rb
    ra, rb = _run(go())
    assert ra is not rb and ra.local_port != rb.local_port
    assert rb.served_name == "gemma-3-12b" and rb.worker.port == 31002
    assert set(reg._replica_forwards) == {("1", "qwen3-4b"), ("1", "gemma-3-12b")}
    assert set(reg.routing_status()["replica_forwards"]) == {"1:qwen3-4b", "1:gemma-3-12b"}


def test_wedged_cohost_replica_evicts_only_its_own_model():
    a = LocalForward(local_port=40010, served_name="qwen3-4b", worker=_wi(1, served="qwen3-4b"))
    b = LocalForward(local_port=40011, served_name="gemma-3-12b", worker=_wi(1, served="gemma-3-12b"))
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(cancel_forward=AsyncMock()))
    reg._replica_forwards = {("1", "qwen3-4b"): a, ("1", "gemma-3-12b"): b}
    assert _run(proxy_mod._register_forward_failure(reg, b, immediate=True)) is True
    assert list(reg._replica_forwards) == [("1", "qwen3-4b")]


# ============================================================ finding 5: cross-gateway retire + drain
def test_replace_markers_parse_skips_expired_and_malformed():
    now = int(_time.time())
    text = "\n---END---\n".join([
        json.dumps({"old": "1", "phase": "draining", "expires_epoch": now + 60}),
        json.dumps({"old": "2", "phase": "draining", "expires_epoch": now - 1}),
        "{not json", json.dumps({"old": "x", "expires_epoch": now + 60}), ""])
    assert list(WorkerRegistry._parse_replace_markers(text)) == ["1"]


def test_shared_marker_from_another_gateway_stops_routing_to_the_predecessor():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    cache = {"1": _wi(1, started="2026-09-17T01:00:00+08:00"), "2": _wi(2, started="2026-09-17T00:00:00+08:00")}
    reg.refresh = AsyncMock(return_value=cache)
    reg._shared_replace = {"1": {"old": "1", "phase": "booting"}}
    assert [reg._jid(w) for w in _run(reg.find_candidates("glm-5.3", "gateway-admin"))] == ["1", "2"]
    reg._shared_replace = {"1": {"old": "1", "phase": "draining"}}
    assert [reg._jid(w) for w in _run(reg.find_candidates("glm-5.3", "gateway-admin"))] == ["2"]


def test_retiring_worker_still_routes_when_it_is_the_only_one_left():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    reg.refresh = AsyncMock(return_value={"1": _wi(1)})
    reg._shared_replace = {"1": {"old": "1", "phase": "draining"}}
    assert [reg._jid(w) for w in _run(reg.find_candidates("glm-5.3", "gateway-admin"))] == ["1"]


def test_refresh_reads_markers_and_keeps_registry_parsing():
    now = int(_time.time())
    out = (json.dumps({"jobid": "5.PBS_SERVER", "served_model_name": "glm-5.3", "state": "ready", "host": "h", "port": 1})
           + "\n---END---\n\n===REPLACE===\n"
           + json.dumps({"old": "5", "new": "6", "phase": "draining", "expires_epoch": now + 60}) + "\n---END---\n")
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, out, ""))))
    cache = _run(reg.refresh(force=True))
    assert list(cache) == ["5__glm-5.3"] and reg._shared_replace["5"]["new"] == "6"
    assert "*.replace" in reg.ssh.exec_remote.await_args.args[0][-1]


def test_failed_scrape_keeps_the_last_markers():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(255, "", "ssh down"))))
    reg._shared_replace = {"5": {"old": "5", "phase": "draining"}}
    reg._cache = {"5__glm-5.3": _wi(5)}
    _run(reg.refresh(force=True))
    assert "5" in reg._shared_replace


def test_peer_health_urls_merge_failover_peer():
    reg = WorkerRegistry(cfg=_cfg(peer_health_urls=["https://a/health"], failover_peer_health_url="https://b/health"),
                         ssh=SimpleNamespace())
    assert reg._peer_health_urls() == ["https://a/health", "https://b/health"]
    reg.cfg.failover_peer_health_url = "https://a/health"
    assert reg._peer_health_urls() == ["https://a/health"]


def test_peer_inflight_counts_reachable_and_lists_unreachable(monkeypatch):
    async def fake_get(self, url):
        if "down" in url:
            raise httpx.ConnectError("refused")
        return SimpleNamespace(status_code=200, json=lambda: {"routing": {"inflight": {"7": 2, "8": 5}},
                                                               "process": {"pid": 4242}})
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace())
    assert _run(reg._peer_inflight("7", ["https://up/health", "https://down/health"])) == (2, ["https://down/health"])
    assert _run(reg._peer_inflight("7", [])) == (0, [])


def test_config_parses_peer_health_urls():
    from llm_gateway.config import GatewayConfig, _apply
    cfg = GatewayConfig()
    _apply(cfg, {"gateway": {"peer_health_urls": ["https://<standby-host>:8443/health", " "]}})
    assert cfg.peer_health_urls == ["https://<standby-host>:8443/health"]
    _apply(cfg, {"gateway": {"peer_health_urls": "https://x/health"}})
    assert cfg.peer_health_urls == ["https://x/health"]


# -------- replace harness (fake clock: sleeping advances monotonic time, never the event loop)
def _replace_reg(cache, cfg=None, successor_ready=None, peers=()):
    """successor_ready: callable(refresh_count) -> dict of extra cache entries."""
    reg = WorkerRegistry(cfg=cfg or _cfg(peer_health_urls=list(peers)), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))
    n = {"i": 0}

    async def refresh(force=False):
        n["i"] += 1
        out = dict(cache)
        if successor_ready:
            out.update(successor_ready(n["i"]))
        reg._cache = out
        return out
    reg.refresh = refresh
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "t"})
    reg.release_submit_marker = AsyncMock()
    reg._submit = AsyncMock(return_value="90001.PBS_SERVER")
    reg._check_boot_alive = AsyncMock()
    reg._open_forward = AsyncMock()
    reg.stop_worker = AsyncMock(return_value={"qdel": "qdel rc=0: ok", "stopped": True})
    reg._replace_marker_claim = AsyncMock(return_value=None)
    reg._replace_marker_write = AsyncMock()
    reg._replace_marker_remove = AsyncMock()
    reg.pbs_capacity = AsyncMock(return_value={"ok": True, "reason": None, "detail": ""})
    reg._peer_inflight = AsyncMock(return_value=(0, []))
    return reg


async def _drive(reg, jid="90000", on_sleep=None, **kw):
    clock = {"t": 1000.0}

    async def sleep(s):
        clock["t"] += s
        if on_sleep:
            on_sleep(clock["t"])
        await _real_sleep(0)
    fake_time = SimpleNamespace(monotonic=lambda: clock["t"], time=_time.time)
    with patch.object(W.asyncio, "sleep", sleep), patch.object(W, "time", fake_time):
        st = await reg.replace_worker(jid, **kw)
        t = reg._replacement_tasks.get(jid)
        if t:
            await t
    return st, reg._replacements.get(jid)


def test_drain_waits_for_peer_inflight_before_qdel():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=lambda i: {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")},
                       peers=["https://standby/health"])
    seq = iter([(3, []), (1, []), (0, []), (0, []), (0, []), (0, [])])
    reg._peer_inflight = AsyncMock(side_effect=lambda jid, urls: next(seq))
    _, st = _run(_drive(reg))
    assert st["phase"] == "done" and st["peer_inflight_at_retire"] == 0
    assert reg._peer_inflight.await_count >= 3
    reg.stop_worker.assert_awaited_once()
    assert reg.stop_worker.await_args.args == ("90000",)       # v0.5.3: + progress=st


def test_unreachable_peer_holds_the_drain_until_timeout_then_records_it():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=lambda i: {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")},
                       peers=["https://standby/health"])
    reg._peer_inflight = AsyncMock(return_value=(0, ["https://standby/health"]))
    _, st = _run(_drive(reg, drain_timeout_seconds=30))
    assert st["phase"] == "done" and st["peers_unreachable"] == ["https://standby/health"]
    assert reg._peer_inflight.await_count >= 6                       # ~30 s at 5 s ticks, not one look


def test_drain_with_peers_waits_one_refresh_before_trusting_a_zero():
    cfg = _cfg(peer_health_urls=["https://standby/health"], registry_cache_seconds=5)
    reg = _replace_reg({"90000": _wi(90000)}, cfg=cfg,
                       successor_ready=lambda i: {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")})
    _, st = _run(_drive(reg))
    assert st["phase"] == "done"
    assert reg._peer_inflight.await_count >= 3                       # settle = 5 + 5 s, polled every 5 s


def test_shared_marker_written_before_forward_swap_and_removed_at_end():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=lambda i: {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")})
    order = []
    reg._replace_marker_write = AsyncMock(side_effect=lambda jid, st, ttl: order.append(("marker", st["phase"])) or True)
    reg._open_forward = AsyncMock(side_effect=lambda s, w: order.append(("forward", reg._jid(w))))
    reg._replace_marker_remove = AsyncMock(side_effect=lambda jid, op=None: order.append(("remove", jid)))
    _run(_drive(reg))
    assert order == [("marker", "booting"), ("marker", "draining"), ("forward", "90001"),
                     ("marker", "retiring"), ("remove", "90000")]


def test_marker_held_by_another_gateway_refuses_without_submitting():
    reg = _replace_reg({"90000": _wi(90000)})
    reg._replace_marker_claim = AsyncMock(return_value={"gateway_id": "gateway-a.a", "phase": "booting", "new": "90005"})
    with pytest.raises(RuntimeError, match="already in progress on gateway-a.a"):
        _run(reg.replace_worker("90000"))
    reg._submit.assert_not_called()
    reg.claim_submit_marker.assert_not_called()


def test_shared_marker_seen_on_refresh_refuses():
    reg = _replace_reg({"90000": _wi(90000)})
    orig = reg.refresh

    async def refresh(force=False):
        out = await orig(force)
        reg._shared_replace = {"90000": {"old": "90000", "phase": "draining", "gateway_id": "peer"}}
        return out
    reg.refresh = refresh
    with pytest.raises(RuntimeError, match="already in progress on peer"):
        _run(reg.replace_worker("90000"))
    reg._submit.assert_not_called()


def test_draining_gateway_refuses():
    reg = _replace_reg({"90000": _wi(90000)})
    reg.draining = True
    with pytest.raises(RuntimeError, match="draining"):
        _run(reg.replace_worker("90000"))


def test_submit_failure_removes_the_shared_marker():
    reg = _replace_reg({"90000": _wi(90000)})
    reg._submit = AsyncMock(side_effect=RuntimeError("qsub failed"))
    with pytest.raises(RuntimeError):
        _run(reg.replace_worker("90000"))
    assert reg._replace_marker_remove.await_count == 1 and reg._replace_marker_remove.await_args.args[0] == "90000"
    reg.release_submit_marker.assert_awaited_once()


# ============================================================ finding 6: cohost replacement
def _cohost_cfg(models=("qwen3-4b", "gemma-3-12b"), placement="cohost"):
    return _cfg(models={m: SimpleNamespace(name=m, served_name=m) for m in models},
                groups={"course-101": SimpleNamespace(name="course-101", placement=placement, models=tuple(models))})


def test_cohost_replacement_waits_for_every_model_before_retiring():
    old = {"90000__qwen3-4b": _wi(90000, served="qwen3-4b", group="course-101"),
           "90000__gemma-3-12b": _wi(90000, served="gemma-3-12b", group="course-101")}

    def successor(i):          # qwen ready from refresh 2, gemma only from refresh 6
        out = {}
        if i >= 2:
            out["90001__qwen3-4b"] = _wi(90001, served="qwen3-4b", group="course-101", started="2026-09-17T02:00:00+08:00")
        if i >= 6:
            out["90001__gemma-3-12b"] = _wi(90001, served="gemma-3-12b", group="course-101", started="2026-09-17T02:00:00+08:00")
        return out
    reg = _replace_reg(old, cfg=_cohost_cfg(), successor_ready=successor)
    events = []
    reg._open_forward = AsyncMock(side_effect=lambda s, w: events.append(("forward", s)))
    reg.stop_worker = AsyncMock(side_effect=lambda jid, **kw: events.append(("stop", jid)) or {"qdel": "ok", "stopped": True})
    st0, st = _run(_drive(reg))
    assert st0["models"] == ["gemma-3-12b", "qwen3-4b"]
    assert st["phase"] == "done"
    assert events[-1] == ("stop", "90000")
    assert sorted(e[1] for e in events if e[0] == "forward") == ["gemma-3-12b", "qwen3-4b"]


def test_cohost_successor_still_loading_at_deadline_fails_and_never_qdels():
    old = {"90000__qwen3-4b": _wi(90000, served="qwen3-4b", group="course-101"),
           "90000__gemma-3-12b": _wi(90000, served="gemma-3-12b", group="course-101")}
    reg = _replace_reg(old, cfg=_cohost_cfg(),
                       successor_ready=lambda i: {"90001__qwen3-4b": _wi(90001, served="qwen3-4b", group="course-101",
                                                                        started="2026-09-17T02:00:00+08:00")})
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "booting" and "gemma-3-12b" in st["error"]
    assert st["predecessor"] == "untouched"
    reg.stop_worker.assert_not_called()
    reg._open_forward.assert_not_called()


def test_multi_model_job_refused_when_successor_would_drop_a_model():
    old = {"90000__qwen3-4b": _wi(90000, served="qwen3-4b", group="course-101"),
           "90000__gemma-3-12b": _wi(90000, served="gemma-3-12b", group="course-101")}
    reg = _replace_reg(old, cfg=_cohost_cfg(placement="separate"))
    with pytest.raises(RuntimeError, match="would drop"):
        _run(reg.replace_worker("90000"))
    reg._submit.assert_not_called()


# ============================================================ course-101 15:48: successor would queue
def test_successor_that_would_queue_is_refused_up_front():
    reg = _replace_reg({"90000": _wi(90000)})
    reg.pbs_capacity = AsyncMock(return_value={"ok": False, "reason": "project_cap",
                                               "detail": "project PBS_PROJECT_COURSE has 4/4 GPUs in use"})
    with pytest.raises(RuntimeError, match="would queue, not start"):
        _run(reg.replace_worker("90000"))
    reg._replace_marker_claim.assert_not_called()
    reg._submit.assert_not_called()


def test_failure_records_the_phase_it_failed_in():
    reg = _replace_reg({"90000": _wi(90000)}, successor_ready=lambda i: {"90001": _wi(90001, started="2026-09-17T02:00:00+08:00")})
    reg.stop_worker = AsyncMock(return_value={"qdel": "qdel rc=35: busy", "stopped": False, "error": "job still queued or running"})
    _, st = _run(_drive(reg))
    assert st["phase"] == "failed" and st["failed_at"] == "retiring"
    # v0.5.3 (2026-10-19 default-group-small replacement): a failure AFTER the cutover no longer makes
    # the predecessor routable again or removes the marker -- it stays excluded everywhere
    # (a retire_failed marker) and POST .../retire finishes it with the same successor
    assert st["predecessor"].startswith("excluded from routing") and st["retire_pending"] is True
    assert "90000" in reg._retire_parked          # (this harness fakes the clock only while driving)
    assert reg._replace_marker_remove.await_count == 0
    assert reg._replace_marker_write.await_args.args[1]["phase"] == "retire_failed"


# ============================================================ finding 7: confirmed qdel
def _pbs_reply(state=None, rc=0, err=""):
    if rc != 0:
        return (0, f"__ERR__={err}\n__RC__={rc}\n", "")
    return (0, json.dumps({"Jobs": {"7.PBS_SERVER": {"job_state": state}}}) + "\n__RC__=0\n", "")


@pytest.mark.parametrize("reply,expect", [
    (_pbs_reply("R"), False), (_pbs_reply("Q"), False), (_pbs_reply("H"), False),
    (_pbs_reply("E"), False), (_pbs_reply("F"), True), (_pbs_reply("X"), True),
    (_pbs_reply(rc=153, err="qstat: Unknown Job Id 7.PBS_SERVER"), True),
    (_pbs_reply(rc=15010, err="qstat: cannot connect to server"), None),
    ((255, "", "ssh: connect refused"), None),
])
def test_pbs_job_gone_parses_real_reply_shapes(reply, expect):
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=reply)))
    assert _run(reg._pbs_job_gone("7")) is expect


def test_qdel_parses_exit_status_and_ssh_failure():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "qdel: Unknown Job Id 1.PBS_SERVER\n__RC__=153\n", ""))))
    assert _run(reg._qdel("1")) == (153, "qdel: Unknown Job Id 1.PBS_SERVER")
    reg.ssh.exec_remote = AsyncMock(return_value=(255, "", "ssh: timeout"))
    assert _run(reg._qdel("1")) == (None, "ssh: timeout")


def _stop_reg(gone_seq, qdel_rc=0):
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", "")),
                                                         cancel_forward=AsyncMock()))
    reg.refresh = AsyncMock(return_value={"7": _wi(7)})
    reg._qdel = AsyncMock(return_value=(qdel_rc, "") if qdel_rc is not None else (None, "ssh down"))
    seq = iter(gone_seq)
    reg._pbs_job_state = AsyncMock(return_value="R")
    reg._STOP_GRACE_SECONDS = 0
    reg._pbs_job_state.side_effect = lambda jid: "F" if next(seq, False) else "R"
    reg._finalize_worker_exit = AsyncMock()
    fwd = LocalForward(local_port=40001, served_name="glm-5.3", worker=_wi(7))
    reg._forwards[("glm-5.3", "gateway-admin")] = fwd
    return reg


async def _stop(reg, jid="7"):
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        return await reg.stop_worker(jid)


def test_qdel_that_leaves_the_job_running_is_not_reported_stopped():
    reg = _stop_reg([False] * 6)
    res = _run(_stop(reg))
    assert res["stopped"] is False and "could not confirm" in res["error"]
    assert [c.kwargs.get("force", c.args[1] if len(c.args) > 1 else False) for c in reg._qdel.await_args_list] == [False]
    assert ("glm-5.3", "gateway-admin") in reg._forwards                 # nothing torn down
    rm_calls = [c for c in reg.ssh.exec_remote.await_args_list if "rm -f" in c.args[0][-1]]
    assert rm_calls == []


def test_qdel_with_unknown_outcome_does_not_poll_or_clean_up():
    reg = _stop_reg([], qdel_rc=None)
    res = _run(_stop(reg))
    assert res["stopped"] is False and "could not confirm" in res["error"]
    reg._pbs_job_state.assert_awaited_once_with("7")


def test_confirmed_exit_cleans_up_after_delete():
    reg = _stop_reg([False, True])
    res = _run(_stop(reg))
    assert res["stopped"] is True
    assert reg._forwards == {}
    assert any("rm -f" in c.args[0][-1] for c in reg.ssh.exec_remote.await_args_list)
    assert reg._qdel.await_count == 1                                 # no force needed


def test_delete_route_returns_502_when_not_stopped(client, test_env):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(return_value={})
    reg.stop_worker = AsyncMock(return_value={"jobid": "7", "stopped": False, "error": "job still queued or running"})
    r = client.delete("/v1/workers/7", headers=hdr(test_env["tokens"]["superadmin"]))
    assert r.status_code == 502 and r.json()["stopped"] is False


# ============================================================ finding 8: concurrent replace
def test_two_concurrent_replace_requests_submit_once():
    reg = _replace_reg({"90000": _wi(90000)})
    gate = asyncio.Event()

    async def slow_submit(spec, grp, reason="request"):
        await gate.wait()
        return "90001.PBS_SERVER"
    reg._submit = AsyncMock(side_effect=slow_submit)
    # the background task must not finish during the test: successor never ready
    reg.cfg.cold_start_max_seconds = 10**6

    async def go():
        a = asyncio.create_task(reg.replace_worker("90000"))
        b = asyncio.create_task(reg.replace_worker("90000"))
        await _real_sleep(0.01)
        gate.set()
        res = await asyncio.gather(a, b, return_exceptions=True)
        for t in reg._replacement_tasks.values():
            t.cancel()
        return res
    res = _run(go())
    ok = [r for r in res if isinstance(r, dict)]
    errs = [r for r in res if isinstance(r, RuntimeError)]
    assert len(ok) == 1 and len(errs) == 1 and "already in progress" in str(errs[0])
    assert reg._submit.await_count == 1


# ============================================================ finding 9: cohost duplicate guard
TOML = "/home/CLUSTER_USER/llm-gateway/models/course-101/qwen3-4b.toml"


def test_variable_list_tomls_reads_both_producers():
    assert WorkerRegistry._variable_list_tomls({"MODEL_TOML": "/m/a.toml"}) == ["a.toml"]
    assert WorkerRegistry._variable_list_tomls({"MODEL_TOML": "/m/a.toml,/m/b.toml"}) == ["a.toml", "b.toml"]
    assert WorkerRegistry._variable_list_tomls(
        {"MODEL_TOMLS": "/m/course-101/qwen3-4b.toml:/m/course-101/qwen3-embedding-0.6b.toml"}) == ["qwen3-4b.toml", "qwen3-embedding-0.6b.toml"]
    assert WorkerRegistry._variable_list_tomls({}) == []


def test_queued_cohost_job_is_seen_by_the_duplicate_guard():
    # shape verified live on 67402 (LLM_MULTI, course-101) 2026-09-17
    job = {"Job_Name": "LLM_MULTI", "job_state": "Q", "comment": "Not Running: would exceed project limit",
           "qtime": "Thu Sep 17 15:48:29 2026",
           "Variable_List": {"MODEL_TOMLS": f"/x/gemma-3-12b.toml:{TOML}:/x/qwen3-embedding-0.6b.toml",
                             "WORKER_GROUP": "course-101"}}
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, json.dumps({"Jobs": {"67384.PBS_SERVER": job}}), ""))))
    reg.refresh = AsyncMock(return_value={})
    spec = SimpleNamespace(name="qwen3-4b", served_name="qwen3-4b", toml_path=TOML)
    got = _run(reg.find_inflight_job(spec, "course-101"))
    assert got is not None and got["jobid"] == "67384.PBS_SERVER"


# ============================================================ finding 10: stream outcomes
class _Scanner:
    def __init__(self):
        self.finished = []

    def feed(self, chunk):
        pass

    def finish(self, status):
        if not self.finished:
            self.finished.append(status)


class _Upstream:
    def __init__(self, chunks, fail_after=None, status=200):
        self.chunks, self.fail_after, self.status_code = chunks, fail_after, status
        self.headers = {"content-type": "text/event-stream"}

    async def aiter_raw(self):
        for i, c in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise httpx.ReadError("peer closed connection without sending complete message body")
            yield c

    async def aclose(self):
        pass


def _passthrough(monkeypatch, upstream, reg):
    async def send(self, req, stream=True):
        return upstream
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    fwd = LocalForward(local_port=40009, served_name="glm-5.3", worker=_wi(9))
    fwd.consecutive_failures = 1
    scanner = _Scanner()
    cfg = SimpleNamespace(upstream_request_timeout=5)
    resp = _run(proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", fwd, b"{}", {}, cfg,
                                            scanner=scanner, registry=reg))
    return resp, fwd, scanner


def _proxy_reg():
    reg = WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(cancel_forward=AsyncMock()))
    return reg


def test_complete_stream_resets_counter_and_records_upstream_status(monkeypatch):
    reg = _proxy_reg()
    resp, fwd, scanner = _passthrough(monkeypatch, _Upstream([b"data: {}\n\n", b"data: [DONE]\n\n"]), reg)

    async def consume():
        return [c async for c in resp.body_iterator]
    assert len(_run(consume())) == 2
    assert scanner.finished == [200] and fwd.consecutive_failures == 0 and reg._inflight == {}


def test_upstream_failure_mid_stream_is_502_and_counts_against_the_forward(monkeypatch):
    reg = _proxy_reg()
    resp, fwd, scanner = _passthrough(monkeypatch, _Upstream([b"data: {}\n\n", b"data: {}\n\n"], fail_after=1), reg)

    async def consume():
        got = []
        with pytest.raises(httpx.ReadError):
            async for c in resp.body_iterator:
                got.append(c)
        return got
    assert len(_run(consume())) == 1
    assert scanner.finished == [502] and fwd.consecutive_failures == 2 and reg._inflight == {}


def test_client_cancel_mid_stream_is_499_and_leaves_the_counter_alone(monkeypatch):
    reg = _proxy_reg()
    resp, fwd, scanner = _passthrough(monkeypatch, _Upstream([b"data: {}\n\n", b"data: {}\n\n", b"data: [DONE]\n\n"]), reg)

    async def consume():
        it = resp.body_iterator
        await it.__anext__()
        await it.aclose()
    _run(consume())
    assert scanner.finished == [499] and fwd.consecutive_failures == 1


def test_client_close_right_after_done_counts_as_complete(monkeypatch):
    reg = _proxy_reg()
    resp, fwd, scanner = _passthrough(monkeypatch, _Upstream([b"data: {}\n\n", b"data: [DONE]\n\n", b""]), reg)

    async def consume():
        it = resp.body_iterator
        await it.__anext__()
        await it.__anext__()
        await it.aclose()
    _run(consume())
    assert scanner.finished == [200] and fwd.consecutive_failures == 0


def test_coldstart_mid_stream_failure_is_502_with_an_inband_error(monkeypatch):
    fwd = LocalForward(local_port=40010, served_name="glm-5.3", worker=_wi(10))
    fwd.consecutive_failures = 0
    reg = _proxy_reg()

    async def ensure_ready_iter(spec, group):
        yield "ready", fwd
    reg.ensure_ready_iter = ensure_ready_iter
    upstream = _Upstream([b"data: {}\n\n", b"data: {}\n\n"], fail_after=1)

    async def send(self, req, stream=True):
        return upstream
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    scanner = _Scanner()
    cfg = SimpleNamespace(upstream_request_timeout=5, cold_start_max_seconds=60)
    spec = SimpleNamespace(served_name="glm-5.3")
    resp = _run(proxy_mod.proxy_with_coldstart_sse("POST", "/v1/chat/completions", spec, reg, b"{}", {}, cfg,
                                                   scanner=scanner))

    async def consume():
        return b"".join([c async for c in resp.body_iterator])
    body = _run(consume())
    assert b"upstream_stream_error" in body
    assert scanner.finished == [502] and fwd.consecutive_failures == 1 and reg._inflight == {}
