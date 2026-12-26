"""v0.3.59 review (2026-09-28): the admission contract, end to end.

  1. a registry read that failed or raised is an UNKNOWN ceiling -- never a
     refusal on a last-good fallback cache, never a 500 -- and the independent
     capacity checks are still evaluated;
  2. the preflight evaluates the group a submit is actually made for (the
     default group when the requested one does not serve the model);
  3. an unknown capacity result lets a replacement proceed: it is not "would
     queue" and never advice to delete the healthy predecessor;
  4. the preflight reads the registry without refresh()'s side effects (no
     Postgres mirror, no history finalization, no forward GC, no log copy);
  5. malformed nested PBS values make the affected check unknown -- never
     counted as 0 or as a missing node, never an exception;
  6. a configured start deadline of 0 is reported as disabled, not as 300 s.
Uses the REAL refresh / registry_view / endpoint with mocked SSH, Postgres and
usage (the first round's tests replaced refresh and missed 1 and 4).
"""
import asyncio
import dataclasses
import json
import time
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from llm_gateway.workers import LocalForward, WorkerInfo, WorkerRegistry
from test_v0359_admission_preflight import (BF, FREE, _check, _group, _jobs, _nodes, _reg, _spec,  # noqa: F401
                                            client, env)
import test_replace_worker as R


def _run(c):
    return asyncio.run(c)


def _wi(jid, served="qwen3-235b-a22b-fp8", group="lab-a", state="ready"):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="h", port=1, state=state,
                      started_at="", last_activity=1, idle_timeout_minutes=0, walltime_seconds=0, group=group,
                      reg_file=f"{jid}.json")


def _real_refresh(reg, find_result):
    """The real refresh() over a scripted SSH: `find_result` answers the registry scrape."""
    reg.refresh = MethodType(WorkerRegistry.refresh, reg)
    reg._gc_forwards_locked = AsyncMock()

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "):
            if isinstance(find_result, BaseException):
                raise find_result
            return find_result
        if "qstat -Bf" in cmd: return 0, BF, ""
        if "qstat -f -F json" in cmd: return 0, _jobs(), ""
        if "pbsnodes" in cmd: return 0, FREE, ""
        raise AssertionError("unexpected command " + cmd)
    reg.ssh.exec_remote = remote


# ------------------------------------------------------------------ 1. registry failures
def test_a_failed_registry_read_is_unknown_not_a_stale_refusal(tmp_path):
    reg = _reg()
    _real_refresh(reg, (255, "", "simulated registry read failed"))
    reg._cache = {"1__qwen3-235b-a22b-fp8": _wi(1)}
    reg._cache_at = time.monotonic() - 10                 # a 10 s-old fallback: older than the 5 s TTL
    v = _run(reg.admission_verdict(_spec(tmp_path), _group()))
    mw = _check(v, "max_workers")
    assert mw["result"] == "unknown" and "last known 1 live" in mw["detail"], v
    assert v["sources"]["registry"]["ok"] is False and "rc=255" in v["sources"]["registry"]["error"]
    assert v["decision"] == "unknown"
    _run(reg._admission_check(_spec(tmp_path), _group()))                 # enforce: submits, counts
    assert reg.admission_stats["unknown"] == {"lab-a:qwen3-235b-a22b-fp8:max_workers": 1}
    assert reg.admission_stats["refusals"] == {}
    # control: a successful read with no live worker is a verified allow
    _real_refresh(reg, (0, "\n===REPLACE===\n", ""))
    assert _run(reg.admission_verdict(_spec(tmp_path), _group()))["decision"] == "allowed"


def test_a_registry_timeout_is_unknown_and_capacity_still_decides(tmp_path):
    reg = _reg()
    _real_refresh(reg, TimeoutError("synthetic registry timeout"))
    _run(reg._admission_check(_spec(tmp_path), _group()))                 # no exception escapes
    assert reg.admission_stats["unknown"] == {"lab-a:qwen3-235b-a22b-fp8:max_workers": 1}
    reg = _reg()                                                          # project at its cap, registry down
    _real_refresh(reg, TimeoutError("synthetic registry timeout"))
    full = _jobs(("PBS_PROJECT_COURSE_B", "R", 4))

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "): raise TimeoutError("synthetic registry timeout")
        if "qstat -Bf" in cmd: return 0, BF, ""
        if "qstat -f -F json" in cmd: return 0, full, ""
        return 0, FREE, ""
    reg.ssh.exec_remote = remote
    v = _run(reg.admission_verdict(_spec(tmp_path), _group()))
    assert v["decision"] == "refused" and _check(v, "project_cap")["result"] == "refused"
    assert _check(v, "max_workers")["result"] == "unknown"


def test_the_preflight_answers_200_through_a_registry_timeout(client):
    reg = client.app.state.registry
    reg._cache, reg._cache_at = {}, 0

    async def remote(argv, **kw):
        if argv[-1].startswith("find "): raise TimeoutError("synthetic registry timeout")
        return 0, (BF if "qstat -Bf" in argv[-1] else _jobs() if "qstat -f -F json" in argv[-1] else FREE), ""
    reg.ssh.exec_remote = remote
    c = TestClient(client.app, raise_server_exceptions=False)
    r = c.get("/v1/admin/capacity", params={"model": "qwen3-4b"},
              headers={"Authorization": "Bearer " + client.toks["sp_owner"]})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["decision"] == "unknown" and _check(b, "max_workers")["result"] == "unknown"
    assert "TimeoutError" in b["sources"]["registry"]["error"]


# ------------------------------------------------------------------ 2. same submit group
def test_preflight_and_submit_evaluate_the_same_default_group(client, env):
    cfg, _ = env
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"], pbs_project="PBS_PROJECT_COURSE_B",
                                                   queue="SCHEDULER_QUEUE")
    reg = client.app.state.registry
    full = _jobs(("PBS_PROJECT_COURSE_B", "R", 4))

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "): return 0, "\n===REPLACE===\n", ""
        if "qstat -Bf" in cmd: return 0, BF, ""
        if "qstat -f -F json" in cmd: return 0, full, ""
        if "pbsnodes" in cmd: return 0, FREE, ""
        raise AssertionError("the preflight/admission must not run " + cmd)
    reg.ssh.exec_remote = remote
    b = client.get("/v1/admin/capacity", params={"model": "hunyuan-video-1.5"},
                   headers={"Authorization": "Bearer " + client.toks["super"]}).json()
    assert b["boot_group"] == "gateway-admin" and b["facts"]["project"] == "PBS_PROJECT_COURSE_B", b
    assert b["decision"] == "refused" and "4/4" in _check(b, "project_cap")["detail"]
    with pytest.raises(RuntimeError, match="4/4"):                       # the real submit agrees
        client.portal.call(reg._submit_inner, cfg.models["hunyuan-video-1.5"], None)


def test_route_only_on_the_resolved_default_group_is_refused(client, env):
    cfg, _ = env
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"],
                                                   routed_models=("hunyuan-video-1.5",))
    # the superadmin's own group: hunyuan is route-only there, so its own boot is refused
    b = client.get("/v1/admin/capacity", params={"model": "hunyuan-video-1.5"},
                   headers={"Authorization": "Bearer " + client.toks["super"]}).json()
    assert b["decision"] == "refused" and b["checks"][0]["check"] == "route_only"
    # another group that neither serves nor routes it (v0.3.61): not available there
    b = client.get("/v1/admin/capacity", params={"model": "hunyuan-video-1.5", "group": "lab-a"},
                   headers={"Authorization": "Bearer " + client.toks["super"]}).json()
    assert b["decision"] == "refused" and b["checks"][0]["check"] == "not_served"


# ------------------------------------------------------------------ 3. replacement
class _PastTheGuard(Exception):
    pass


def test_unknown_capacity_does_not_block_a_replacement(tmp_path):
    cap = _run(_reg(bf="", jobs="", nodes="").pbs_capacity(_spec(tmp_path), _group()))
    assert cap["decision"] == "unknown"
    reg = R._reg(ready_after=-1)
    reg.pbs_capacity = AsyncMock(return_value=cap)
    reg._replace_claim = AsyncMock(side_effect=_PastTheGuard())
    with pytest.raises(_PastTheGuard):
        _run(reg.replace_worker("90000"))
    reg.pbs_capacity = AsyncMock(return_value={"decision": "refused", "ok": False, "reason": "no_node",
                                               "detail": "no free node", "checks": []})
    with pytest.raises(RuntimeError, match="would queue"):               # a verified refusal still refuses
        _run(reg.replace_worker("90000"))


# ------------------------------------------------------------------ 4. read-only preflight
def test_the_preflight_has_no_refresh_side_effects(client):
    reg = client.app.state.registry
    stale = _wi(17, served="glm-5.3", group="gateway-admin")
    reg._cache = {"17__glm-5.3": stale}
    reg._cache_at = 0                                                     # stale: the read-only scrape runs
    reg._forwards[("glm-5.3", "gateway-admin")] = LocalForward(local_port=19001, served_name="glm-5.3", worker=stale)
    reg.pg = SimpleNamespace(delete_worker=Mock(), upsert_worker=Mock())
    reg.usage_db = SimpleNamespace(finalize_job=Mock())
    reg.refresh = AsyncMock(side_effect=AssertionError("the preflight must not call refresh()"))
    reg.ssh.cancel_forward = AsyncMock()
    stopped = dict(dataclasses.asdict(stale), state="stopped")
    cmds = []

    async def remote(argv, **kw):
        cmd = argv[-1]
        cmds.append(cmd)
        if cmd.startswith("find "): return 0, json.dumps(stopped) + "\n---END---\n===REPLACE===\n", ""
        if "qstat -Bf" in cmd: return 0, BF, ""
        if "qstat -f -F json" in cmd: return 0, _jobs(), ""
        if "pbsnodes" in cmd: return 0, FREE, ""
        raise AssertionError("unexpected command " + cmd)
    reg.ssh.exec_remote = remote
    before = (dict(reg._cache), reg._cache_at, dict(reg._forwards), json.dumps(reg.registry_stats, sort_keys=True))
    r = client.get("/v1/admin/capacity", params={"model": "qwen3-4b"},
                   headers={"Authorization": "Bearer " + client.toks["sp_owner"]})
    assert r.status_code == 200 and r.json()["read_only"] is True, r.text
    assert r.json()["sources"]["registry"]["source"] == "shared storage" and r.json()["sources"]["registry"]["ok"]
    assert (dict(reg._cache), reg._cache_at, dict(reg._forwards),
            json.dumps(reg.registry_stats, sort_keys=True)) == before
    reg.pg.upsert_worker.assert_not_called(); reg.pg.delete_worker.assert_not_called()
    reg.usage_db.finalize_job.assert_not_called(); reg.ssh.cancel_forward.assert_not_awaited()
    assert all(c.startswith("find ") or "qstat" in c or "pbsnodes" in c for c in cmds), cmds


# ------------------------------------------------------------------ 5. nested PBS values
def test_malformed_nested_pbs_values_are_unknown(tmp_path):
    spec, grp = _spec(tmp_path), _group()
    # control: valid 4/4 refuses a 4-GPU worker
    assert _run(_reg(jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 4))).pbs_capacity(spec, grp))["decision"] == "refused"
    cap = _run(_reg(jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", "not-an-int"))).pbs_capacity(spec, grp))
    assert _check(cap, "project_cap")["result"] == "unknown" and cap["facts"]["project_gpus_in_use"] is not None
    assert cap["sources"]["qstat_jobs"]["invalid"] == ["PBS_PROJECT_COURSE_B"]
    cap = _run(_reg(jobs=json.dumps({"Jobs": {"70000.PBS_SERVER": None}})).pbs_capacity(spec, grp))
    assert _check(cap, "project_cap")["result"] == "unknown"               # no AttributeError
    # another project's malformed job does not blur this project's verified count
    cap = _run(_reg(jobs=_jobs(("other", "R", "x"), ("PBS_PROJECT_COURSE_B", "R", 4))).pbs_capacity(spec, grp))
    assert _check(cap, "project_cap")["result"] == "refused"
    # a CPU job with no ngpus is a legitimate 0
    cpu = json.dumps({"Jobs": {"1.PBS_SERVER": {"job_state": "R", "project": "PBS_PROJECT_COURSE_B", "Resource_List": {"ncpus": 4}}}})
    assert _check(_run(_reg(jobs=cpu).pbs_capacity(spec, grp)), "project_cap")["result"] == "allowed"
    nodes = json.loads(FREE)
    nodes["nodes"]["node09"]["resources_available"]["ngpus"] = "not-an-int"
    cap = _run(_reg(nodes=json.dumps(nodes)).pbs_capacity(spec, grp))
    assert _check(cap, "no_node")["result"] == "unknown" and cap["decision"] == "unknown"
    assert cap["sources"]["pbsnodes"]["invalid"] == ["node09"]
    # an unreadable node beside enough good ones does not matter
    both = json.loads(_nodes(node09=("free", 8, 100, "SCHEDULER_QUEUE"), node10=("free", 8, 100, "SCHEDULER_QUEUE")))
    both["nodes"]["node10"]["resources_assigned"]["ncpus"] = None
    assert _check(_run(_reg(nodes=json.dumps(both)).pbs_capacity(spec, grp)), "no_node")["result"] == "allowed"


# ------------------------------------------------------------------ 6. disabled deadline
def test_a_disabled_start_deadline_is_reported_as_disabled(client):
    reg = client.app.state.registry
    reg.cfg.boot_start_deadline_seconds = 0

    async def broken(argv, **kw):
        return 255, "", "simulated PBS failure"
    reg.ssh.exec_remote = broken
    b = client.get("/v1/admin/capacity", params={"model": "qwen3-4b"},
                   headers={"Authorization": "Bearer " + client.toks["sp_owner"]}).json()
    assert b["decision"] == "unknown" and "not cancelled" in b["a_submit_now_would"] and "300" not in b["a_submit_now_would"]
    st = client.get("/health").json()["admission"]
    assert st["start_deadline_seconds"] == 0 and st["unknown_backstop"].startswith("none")
    reg.cfg.boot_start_deadline_seconds = 300
    assert "after 300 s" in reg.unknown_backstop()


def test_every_capacity_consumer_resolves_the_submit_group(client, env):
    """The evaluator and pbs_capacity themselves resolve None to the default group, so the
    replacement guard and any direct caller agree with _submit_inner (not just the endpoint)."""
    cfg, _ = env
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"], pbs_project="PBS_PROJECT_COURSE_B")
    reg = client.app.state.registry
    full = _jobs(("PBS_PROJECT_COURSE_B", "R", 4))

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "): return 0, "\n===REPLACE===\n", ""
        return 0, (BF if "qstat -Bf" in cmd else full if "qstat -f -F json" in cmd else FREE), ""
    reg.ssh.exec_remote = remote
    spec = cfg.models["hunyuan-video-1.5"]
    cap = client.portal.call(reg.pbs_capacity, spec, None)
    assert cap["facts"]["project"] == "PBS_PROJECT_COURSE_B" and cap["decision"] == "refused"
    v = client.portal.call(reg.admission_verdict, spec, None)
    assert v["group"] == "gateway-admin" and v["decision"] == "refused"
