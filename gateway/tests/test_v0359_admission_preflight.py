"""v0.3.59: three-valued admission and the read-only preflight (item 4, 2026-09-28).

  * every capacity check is allowed, refused or unknown; a PBS read that failed,
    returned nothing or did not parse is UNKNOWN -- never a refusal and never
    verified capacity (before: empty output was ok=True, an unparseable job list
    counted 0 GPUs in use = "within cap", an unparseable node list read as "no
    free node");
  * an unknown verdict submits in every mode and is counted separately (owner
    decision 2026-09-28); a verified refusal still wins over an unknown;
  * a stale registry snapshot makes the per-model ceiling unknown;
  * a boot with no group resolves to the default group, as _submit_inner does;
    with no default group, the model TOML's own project/queue;
  * GET /v1/admin/capacity answers what a submit would be told, reads only, and
    never touches the counters.
No cluster: PBS output shapes are replayed (the live formats were checked
read-only on 2026-09-28: "Server: cluster1", JSON with Jobs / nodes).
"""
import asyncio
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from llm_gateway.workers import WorkerRegistry, WorkerInfo

BF = "Server: cluster1\n    server_state = Active\n    max_run_res.ngpus = [p:PBS_PROJECT_COURSE_B=4]\n" \
     "    max_run_res.ngpus = [p:PBS_PROJECT=8]\n"


def _jobs(*rows):
    return json.dumps({"timestamp": 1, "pbs_server": "cluster1", "Jobs": {
        f"{70000 + i}.PBS_SERVER": {"job_state": st, "project": p, "Resource_List": {"ngpus": n}}
        for i, (p, st, n) in enumerate(rows)}})


def _nodes(**nodes):
    return json.dumps({"timestamp": 1, "nodes": {
        name: {"state": st, "resources_available": {"ngpus": 8, "ncpus": 100, "Qlist": q},
               "resources_assigned": {"ngpus": 8 - g, "ncpus": 100 - c}}
        for name, (st, g, c, q) in nodes.items()}})


FREE = _nodes(node09=("free", 8, 100, "SCHEDULER_QUEUE"))


def _spec(tmp_path, gpus=4, ncpus=48, name="qwen3-235b-a22b-fp8", project=None, queue=None, missing=False):
    t = tmp_path / f"{name}.toml"
    if not missing:
        extra = (f'project="{project}"\n' if project else "") + (f'queue="{queue}"\n' if queue else "")
        t.write_text(f'[model]\nname="{name}"\n[pbs]\nnodes=1\ngpus_per_node={gpus}\nncpus={ncpus}\n{extra}')
    return SimpleNamespace(name=name, served_name=name, toml_path=t)


def _group(name="lab-a", project="PBS_PROJECT_COURSE_B", queue="SCHEDULER_QUEUE"):
    return SimpleNamespace(name=name, pbs_project=project, queue=queue, max_workers_per_model=1,
                           effective_queue=lambda served: queue, routed_models=(), models=(), placement="separate")


def _reg(mode="enforce", bf=BF, jobs=None, nodes=FREE, rc=0, raises=None, cache=None, fresh=True):
    cfg = SimpleNamespace(registry_cache_seconds=5, cluster_registry_dir="/reg", registry_mode="off",
                          postgres_dsn="", submit_lease_mode="off", passive=False, cold_start_max_seconds=600,
                          keepalive_interval_seconds=1, groups={}, models={}, admission_control=mode,
                          boot_start_deadline_seconds=300, shared_worker_groups=lambda g: {g})
    jobs = _jobs() if jobs is None else jobs
    calls = []

    async def exec_remote(argv, timeout=20.0):
        cmd = argv[-1]
        calls.append(cmd)
        if raises:
            raise raises
        if "qstat -Bf" in cmd: return (rc, bf, "")
        if "qstat -f -F json" in cmd: return (rc, jobs, "")
        if "pbsnodes" in cmd: return (rc, nodes, "")
        return (0, "", "")
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(side_effect=exec_remote)))
    reg.refresh = AsyncMock(return_value=cache or {})
    reg._cache_at = time.monotonic() if fresh else time.monotonic() - 3600
    reg.calls = calls
    return reg


def _run(c):
    return asyncio.run(c)


def _check(cap, name):
    return next(c for c in cap["checks"] if c["check"] == name)


# ------------------------------------------------------------------ unknown is unknown
@pytest.mark.parametrize("label,kw,unknown_check", [
    ("qstat -Bf empty", dict(bf=""), "project_cap"),
    ("qstat -Bf without a Server block", dict(bf="garbage\n"), "project_cap"),
    ("job list empty", dict(jobs=""), "project_cap"),
    ("job list unparseable", dict(jobs="{not json"), "project_cap"),
    ("node list empty", dict(nodes=""), "no_node"),
    ("node list unparseable", dict(nodes="<html>"), "no_node"),
    ("node list without nodes", dict(nodes=json.dumps({"timestamp": 1})), "no_node"),
    ("every read rc!=0", dict(rc=255), "project_cap"),
])
def test_a_failed_read_is_unknown_never_a_verdict(tmp_path, label, kw, unknown_check):
    cap = _run(_reg(**kw).pbs_capacity(_spec(tmp_path), _group()))
    assert cap["decision"] == "unknown" and cap["ok"] is None and cap["reason"] == "query_failed", (label, cap)
    assert _check(cap, unknown_check)["result"] == "unknown", (label, cap["checks"])
    bad = [s for s in cap["sources"].values() if not s["ok"]]
    assert bad and all(s["error"] and s["at"] for s in bad), (label, cap["sources"])


def test_the_two_old_misreadings_are_gone(tmp_path):
    # unparseable job list: was used=0 -> "within cap" for a project at its cap
    cap = _run(_reg(jobs="{not json").pbs_capacity(_spec(tmp_path), _group()))
    assert _check(cap, "project_cap")["result"] == "unknown"
    # unparseable node list: was [] -> "no free node" -> a refusal in enforce mode
    cap = _run(_reg(nodes="<html>").pbs_capacity(_spec(tmp_path), _group()))
    assert _check(cap, "no_node")["result"] == "unknown" and cap["decision"] != "refused"


def test_an_ssh_failure_is_unknown(tmp_path):
    cap = _run(_reg(raises=OSError("mux: Session open refused by peer")).pbs_capacity(_spec(tmp_path), _group()))
    assert cap["decision"] == "unknown" and "Session open refused" in cap["sources"]["qstat_Bf"]["error"]


def test_a_verified_refusal_wins_over_an_unknown(tmp_path):
    reg = _reg(jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 4)), nodes="<html>")
    cap = _run(reg.pbs_capacity(_spec(tmp_path, gpus=4), _group()))
    assert cap["decision"] == "refused" and cap["reason"] == "project_cap" and "4/4" in cap["detail"]
    assert _check(cap, "no_node")["result"] == "unknown"


def test_verified_allowed_reports_its_facts(tmp_path):
    reg = _reg(jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 0)), nodes=_nodes(node09=("free", 8, 100, "SCHEDULER_QUEUE"),
                                                                      node05=("free", 8, 100, "SCHEDULER_QUEUE_DEDICATED")))
    cap = _run(reg.pbs_capacity(_spec(tmp_path, gpus=4, ncpus=48), _group()))
    assert cap["decision"] == "allowed" and cap["ok"] is True and cap["reason"] is None
    f = cap["facts"]
    assert f["project"] == "PBS_PROJECT_COURSE_B" and f["project_gpu_cap"] == 4 and f["project_gpus_in_use"] == 0
    assert f["suitable_nodes"] == [{"node": "node09", "free_gpus": 8}] and f["nodes_needed"] == 1
    assert f["shape"]["gpus_per_node"] == 4 and f["shape"]["ncpus"] == 48 and f["shape"]["exact"] is True
    assert f["node_constraints"]["queue_in_Qlist"] == "SCHEDULER_QUEUE"
    assert all(s["ok"] for s in cap["sources"].values())


def test_an_unreadable_launch_toml_is_an_unknown_shape(tmp_path):
    cap = _run(_reg().pbs_capacity(_spec(tmp_path, missing=True), _group()))
    assert cap["decision"] == "unknown" and cap["reason"] == "shape_unknown"
    assert cap["facts"]["shape"]["exact"] is False


def test_no_group_uses_the_model_tomls_project_and_queue(tmp_path):
    spec = _spec(tmp_path, gpus=1, project="PBS_PROJECT", queue="SCHEDULER_QUEUE")
    reg = _reg(jobs=_jobs(("PBS_PROJECT", "R", 8)))
    cap = _run(reg.pbs_capacity(spec, None))
    assert cap["facts"]["project"] == "PBS_PROJECT" and cap["facts"]["queue"] == "SCHEDULER_QUEUE"
    assert cap["decision"] == "refused" and cap["reason"] == "project_cap" and "8/8" in cap["detail"]


# ------------------------------------------------------------------ the submit path
def test_enforce_submits_on_unknown_and_counts_it_separately(tmp_path):
    reg = _reg(mode="enforce", bf="", jobs="", nodes="")
    _run(reg._admission_check(_spec(tmp_path), _group()))                 # no exception: unknown submits
    assert reg.admission_stats["unknown"] == {"lab-a:qwen3-235b-a22b-fp8:project_cap": 1}
    assert reg.admission_stats["refusals"] == {} and reg.admission_stats["would_refuse"] == {}


def test_enforce_still_refuses_a_verified_refusal(tmp_path):
    reg = _reg(mode="enforce", jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 4)))
    with pytest.raises(RuntimeError, match="would queue"):
        _run(reg._admission_check(_spec(tmp_path), _group()))
    assert reg.admission_stats["refusals"] == {"lab-a:qwen3-235b-a22b-fp8:project_cap": 1}
    assert reg.admission_stats["unknown"] == {}


def test_a_stale_registry_makes_the_ceiling_unknown(tmp_path):
    w = WorkerInfo(jobid="1.PBS_SERVER", model="m", served_model_name="qwen3-235b-a22b-fp8", host="h", port=1, state="ready",
                   started_at="", last_activity=1, idle_timeout_minutes=0, walltime_seconds=0, group="lab-a",
                   reg_file="1.json")
    reg = _reg(cache={"1.json": w}, fresh=False)
    v = _run(reg.admission_verdict(_spec(tmp_path), _group()))
    mw = _check(v, "max_workers")
    assert mw["result"] == "unknown" and "last known 1 live" in mw["detail"] and v["decision"] == "unknown"
    assert v["sources"]["registry"]["ok"] is False
    reg = _reg(cache={"1.json": w}, fresh=True)                           # fresh: a verified refusal
    assert _check(_run(reg.admission_verdict(_spec(tmp_path), _group())), "max_workers")["result"] == "refused"


def test_status_names_the_unknown_policy():
    st = _reg().admission_status()
    assert st["unknown_policy"] == "submit" and st["unknown"] == {}


# ------------------------------------------------------------------ the endpoint
def _group_toml(name, project, models, routed=(), aliases=""):
    fmt = lambda xs: ", ".join(f'"{x}"' for x in xs)
    return f"""
[group]
name = "{name}"
pbs_project = "{project}"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = [{fmt(models)}]
routed_models = [{fmt(routed)}]
{aliases}
idle_timeout_minutes = 60
"""


@pytest.fixture
def env():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "models").mkdir(); (tmp / "groups").mkdir()
    for name, gpus, project in (("glm-5.3", 8, "PBS_PROJECT"), ("qwen3-4b", 1, "PBS_PROJECT"),
                                ("hunyuan-video-1.5", 1, "PBS_PROJECT")):
        (tmp / "models" / f"{name}.toml").write_text(f"""
[model]
name = "{name}"
[backend]
name = "sglang"
[pbs]
project = "{project}"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = {gpus}
ncpus = 12
mem = "100gb"
walltime = "12:00:00"
[gateway]
served_model_name = "{name}"
idle_timeout_minutes = 30
""")
    (tmp / "groups" / "gateway-admin.toml").write_text(_group_toml("gateway-admin", "PBS_PROJECT", ["glm-5.3", "qwen3-4b"]))
    (tmp / "groups" / "lab-a.toml").write_text(_group_toml(
        "lab-a", "PBS_PROJECT_COURSE_B", ["qwen3-4b"], routed=["glm-5.3"], aliases='aliases = { small = "qwen3-4b" }'))
    cfgf = tmp / "config.toml"
    cfgf.write_text(f"""
[gateway]
bind_host = "127.0.0.1"
bind_port = 8080
admission_control = "enforce"
[cluster]
user = "test"
host = "localhost"
[models]
dir = "{tmp / 'models'}"
[groups]
dir = "{tmp / 'groups'}"
[auth]
tokens_file = "{tmp / 'tokens.json'}"
""")
    old = os.environ.get("LLM_GATEWAY_CONFIG"); os.environ["LLM_GATEWAY_CONFIG"] = str(cfgf)
    from llm_gateway.config import load as load_config
    cfg = load_config(str(cfgf))
    st = cfg.token_store
    toks = {"super": st.issue("root", group="gateway-admin", role="owner")[0],
            "sp_owner": st.issue("so", group="lab-a", role="owner")[0],
            "sp_member": st.issue("sm", group="lab-a", role="member")[0]}
    yield cfg, toks
    if old: os.environ["LLM_GATEWAY_CONFIG"] = old
    else: os.environ.pop("LLM_GATEWAY_CONFIG", None)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def client(env):
    import llm_gateway.usage as usage_mod
    from llm_gateway.main import build_app
    cfg, toks = env
    orig = usage_mod.UsageDB.__init__
    usage_mod.UsageDB.__init__ = lambda self, path: orig(self, Path(tempfile.mktemp(suffix=".db")))
    app = build_app(cfg)
    with TestClient(app) as c:
        c.app, c.toks, c.calls = app, toks, []
        reg = app.state.registry

        async def exec_remote(argv, timeout=20.0):
            cmd = argv[-1]
            c.calls.append(cmd)
            if "qstat -Bf" in cmd: return (0, BF, "")
            if "qstat -f -F json" in cmd: return (0, _jobs(("PBS_PROJECT_COURSE_B", "R", 2)), "")
            if "pbsnodes" in cmd: return (0, FREE, "")
            return (0, "", "")
        reg.ssh.exec_remote = exec_remote
        reg.refresh = AsyncMock(return_value={})
        reg._cache_at = time.monotonic()
        yield c
    usage_mod.UsageDB.__init__ = orig


def _get(c, who, **params):
    h = {"Authorization": f"Bearer {c.toks[who]}"} if who else {}
    return c.get("/v1/admin/capacity", params=params, headers=h)


def test_preflight_access(client):
    assert _get(client, None, model="qwen3-4b").status_code == 401
    assert _get(client, "sp_member", model="qwen3-4b").status_code == 403
    assert _get(client, "sp_owner", model="qwen3-4b", group="gateway-admin").status_code == 403
    assert _get(client, "sp_owner", model="qwen3-4b").status_code == 200
    assert _get(client, "super", model="qwen3-4b", group="lab-a").status_code == 200
    assert _get(client, "sp_owner", model="glm-5.2-not-here").status_code == 404


def test_preflight_answers_what_a_submit_would_be_told(client):
    r = _get(client, "sp_owner", model="small")                          # alias in the caller's group
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["model"] == "qwen3-4b" and b["boot_group"] == "lab-a" and b["read_only"] is True
    assert b["decision"] == "allowed" and b["a_submit_now_would"] == "submit" and b["mode"] == "enforce"
    assert {c["check"] for c in b["checks"]} == {"max_workers", "project_cap", "no_node"}
    assert b["facts"]["project"] == "PBS_PROJECT_COURSE_B" and b["facts"]["project_gpus_in_use"] == 2
    assert b["facts"]["shape"]["ncpus"] == 12 and b["facts"]["shape"]["mem_gb"] == 100.0
    assert set(b["sources"]) == {"qstat_Bf", "qstat_jobs", "pbsnodes", "registry"}


def test_preflight_is_read_only(client):
    before = json.dumps(client.app.state.registry.admission_stats, sort_keys=True)
    for model, group in (("qwen3-4b", None), ("hunyuan-video-1.5", "gateway-admin"), ("glm-5.3", "gateway-admin")):
        assert _get(client, "super", model=model, **({"group": group} if group else {})).status_code == 200
    assert client.calls, "the preflight must read PBS"
    for cmd in client.calls:
        assert not re.search(r"\b(qsub|qdel|qalter|qrun|qhold|qrls|qmove|qsig|rm|mv|kill)\b", cmd), cmd
    assert json.dumps(client.app.state.registry.admission_stats, sort_keys=True) == before, "counters touched"


def test_preflight_route_only_and_default_path(client):
    b = _get(client, "sp_owner", model="glm-5.3").json()                  # route-only for lab-a
    assert b["decision"] == "refused" and b["checks"][0]["check"] == "route_only" and b["boot_path"].startswith("none")
    b = _get(client, "super", model="hunyuan-video-1.5").json()          # no group serves it: the default group
    assert b["boot_group"] == "gateway-admin" and b["boot_path"].startswith("default group gateway-admin")
    assert b["facts"]["project"] == "PBS_PROJECT" and b["decision"] == "allowed"


def test_preflight_reports_unknown_honestly(client):
    async def broken(argv, timeout=20.0):
        return (255, "", "mux_client_request_session: session request failed")
    client.app.state.registry.ssh.exec_remote = broken
    b = _get(client, "sp_owner", model="qwen3-4b").json()
    assert b["decision"] == "unknown" and "counted as unknown" in b["a_submit_now_would"]
    assert b["facts"]["project_gpus_in_use"] is None and b["facts"]["suitable_nodes"] is None
    assert all(not b["sources"][k]["ok"] for k in ("qstat_Bf", "qstat_jobs", "pbsnodes"))
