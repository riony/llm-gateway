"""v0.3.40 admission control: a cold-boot submit that would QUEUE (project GPU cap, no free
node) or DUPLICATE (max_workers_per_model) is refused in enforce mode and only logged in
warn mode; a submitted job still queued after boot_start_deadline_seconds is qdel'd and the
boot fails. Real PBS output shapes (qstat -Bf, qstat -f -F json, pbsnodes -a -F json) are
replayed; no cluster, no Postgres."""
import asyncio, json, time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import pytest
from llm_gateway import workers as W
from llm_gateway.workers import WorkerRegistry, WorkerInfo

QSTAT_BF = """Server cluster1
    server_state = Active
    max_run_res.ngpus = [p:PBS_PROJECT_COURSE_B=4]
    max_run_res.ngpus = [p:PBS_PROJECT_OTHER=16]
    max_run_res.ngpus = [p:ds_hpc_trial=16]
    resources_default.walltime = 02:00:00
"""


def _jobs(*rows):
    d = {}
    for i, (project, state, ngpus) in enumerate(rows):
        d[f"{70000 + i}.PBS_SERVER"] = {"job_state": state, "project": project, "Resource_List": {"ngpus": ngpus, "ncpus": 12}}
    return json.dumps({"Jobs": d})


def _nodes(**nodes):
    d = {}
    for name, (state, free_g, free_c, qlist) in nodes.items():
        d[name] = {"state": state, "resources_available": {"ngpus": 8, "ncpus": 100, "Qlist": qlist},
                   "resources_assigned": {"ngpus": 8 - free_g, "ncpus": 100 - free_c}}
    return json.dumps({"nodes": d})


def _spec(tmp_path, gpus=4, ncpus=48, nodes=1, name="qwen3-235b-a22b-fp8"):
    t = tmp_path / f"{name}.toml"
    t.write_text(f'[model]\nname="{name}"\n[pbs]\nnodes={nodes}\ngpus_per_node={gpus}\nncpus={ncpus}\n')
    return SimpleNamespace(name=name, served_name=name, toml_path=t)


def _group(name="lab-a", project="PBS_PROJECT_COURSE_B", queue="SCHEDULER_QUEUE", limit=1):
    return SimpleNamespace(name=name, pbs_project=project, queue=queue, max_workers_per_model=limit,
                           effective_queue=lambda served: queue, routed_models=(), models=(), placement="separate")


def _reg(tmp_path, mode="enforce", bf=QSTAT_BF, jobs="{}", nodes="{}", cache=None, deadline=300):
    cfg = SimpleNamespace(registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off",
                          postgres_dsn="", submit_lease_mode="off", passive=False, cold_start_max_seconds=600,
                          keepalive_interval_seconds=1, groups={}, models={}, admission_control=mode,
                          boot_start_deadline_seconds=deadline, shared_worker_groups=lambda g: {g})
    async def exec_remote(argv, timeout=20.0):
        cmd = argv[-1]
        if "qstat -Bf" in cmd: return (0, bf, "")
        if "qstat -f -F json" in cmd and "qselect" not in cmd: return (0, jobs, "")
        if "pbsnodes" in cmd: return (0, nodes, "")
        if "qdel" in cmd: return (0, "", "")
        return (0, "{}", "")
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(side_effect=exec_remote)))
    async def _fresh_scrape(*a, **k):
        # a mocked refresh is a SUCCESSFUL scrape: record it like the real one does, so the
        # admission verdict sees a read made now (with registry_cache_seconds=0 a cache hit
        # is fresh for ~1 ms only -- a timing flake on a slow runner, CI 2026-10-02)
        reg._cache_at = time.monotonic()
        reg._note_refresh(True, None, "shared storage")
        return cache or {}
    reg.refresh = AsyncMock(side_effect=_fresh_scrape)
    reg._cache_at = time.monotonic()
    return reg


def _live(jid, served, group="lab-a", state="ready"):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="h", port=1, state=state,
                      started_at="", last_activity=1, idle_timeout_minutes=0, walltime_seconds=0, group=group, reg_file=f"{jid}.json")


def _run(c):
    return asyncio.run(c)


def test_parsers_replay_real_shapes():
    assert WorkerRegistry._parse_project_caps(QSTAT_BF) == {"PBS_PROJECT_COURSE_B": 4, "PBS_PROJECT_OTHER": 16, "ds_hpc_trial": 16}
    used = WorkerRegistry._gpus_in_use_by_project(_jobs(("PBS_PROJECT_COURSE_B", "R", 1), ("PBS_PROJECT_COURSE_B", "R", 2),
                                                        ("PBS_PROJECT_COURSE_B", "Q", 4), ("PBS_PROJECT", "R", 8)))
    assert used == {"PBS_PROJECT_COURSE_B": 3, "PBS_PROJECT": 8}          # queued jobs do not count
    free = WorkerRegistry._free_nodes(_nodes(node05=("free", 4, 52, "SCHEDULER_QUEUE_DEDICATED"), node06=("free", 8, 100, "SCHEDULER_QUEUE,SCHEDULER_QUEUE_DEDICATED"),
                                             node07=("down", 8, 100, "SCHEDULER_QUEUE_DEDICATED"), node09=("free", 8, 100, "SCHEDULER_QUEUE")), "SCHEDULER_QUEUE_DEDICATED", 4, 48)
    assert [n for n, _ in free] == ["node06", "node05"]                     # freest first; down and wrong-queue excluded


def test_capacity_project_cap(tmp_path):
    reg = _reg(tmp_path, jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 1), ("PBS_PROJECT_COURSE_B", "R", 1), ("PBS_PROJECT_COURSE_B", "R", 1)),
               nodes=_nodes(node09=("free", 8, 100, "SCHEDULER_QUEUE")))
    cap = _run(reg.pbs_capacity(_spec(tmp_path, gpus=4), _group()))
    assert cap["ok"] is False and cap["reason"] == "project_cap" and "3/4" in cap["detail"]


def test_capacity_no_node_and_ok(tmp_path):
    reg = _reg(tmp_path, jobs=_jobs(), nodes=_nodes(node09=("free", 2, 100, "SCHEDULER_QUEUE"), node05=("free", 8, 100, "SCHEDULER_QUEUE_DEDICATED")))
    cap = _run(reg.pbs_capacity(_spec(tmp_path, gpus=4), _group()))
    assert cap["ok"] is False and cap["reason"] == "no_node"
    reg = _reg(tmp_path, jobs=_jobs(), nodes=_nodes(node09=("free", 4, 60, "SCHEDULER_QUEUE")))
    assert _run(reg.pbs_capacity(_spec(tmp_path, gpus=4), _group()))["ok"] is True


def test_capacity_query_failure_never_refuses(tmp_path):
    reg = _reg(tmp_path, bf="", jobs="", nodes="")
    cap = _run(reg.pbs_capacity(_spec(tmp_path), _group()))
    # v0.3.59: unknown -- neither a refusal nor verified capacity (was ok=True)
    assert cap["decision"] == "unknown" and cap["ok"] is None and cap["reason"] == "query_failed"


def test_project_without_a_cap_only_checks_nodes(tmp_path):
    reg = _reg(tmp_path, jobs=_jobs(("PBS_PROJECT", "R", 100)), nodes=_nodes(node09=("free", 8, 100, "SCHEDULER_QUEUE")))
    assert _run(reg.pbs_capacity(_spec(tmp_path, gpus=8, ncpus=96), _group(project="PBS_PROJECT")))["ok"] is True


def test_enforce_refuses_and_counts(tmp_path):
    reg = _reg(tmp_path, jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 4)), nodes=_nodes(node09=("free", 8, 100, "SCHEDULER_QUEUE")))
    with pytest.raises(RuntimeError, match="would queue"):
        _run(reg._admission_check(_spec(tmp_path, gpus=4), _group()))
    assert reg.admission_stats["refusals"] == {"lab-a:qwen3-235b-a22b-fp8:project_cap": 1}


def test_warn_mode_logs_only(tmp_path):
    reg = _reg(tmp_path, mode="warn", jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 4)), nodes=_nodes(node09=("free", 8, 100, "SCHEDULER_QUEUE")))
    _run(reg._admission_check(_spec(tmp_path, gpus=4), _group()))          # no exception
    assert reg.admission_stats["would_refuse"] == {"lab-a:qwen3-235b-a22b-fp8:project_cap": 1}
    assert reg.admission_stats["refusals"] == {}


def test_off_mode_skips_everything(tmp_path):
    reg = _reg(tmp_path, mode="off", jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 4)))
    _run(reg._admission_check(_spec(tmp_path, gpus=4), _group()))
    reg.ssh.exec_remote.assert_not_called()


def test_max_workers_per_model_ceiling(tmp_path):
    served = "glm-5.3"
    cache = {"64723.json": _live("64723", served, group="gateway-admin")}
    grp = _group(name="gateway-admin", project="PBS_PROJECT", queue="SCHEDULER_QUEUE_DEDICATED", limit=1)
    reg = _reg(tmp_path, jobs=_jobs(), nodes=_nodes(node05=("free", 8, 100, "SCHEDULER_QUEUE_DEDICATED")), cache=cache)
    reg._accept_groups = lambda g: {"gateway-admin"}
    with pytest.raises(RuntimeError, match="1 live worker"):
        _run(reg._admission_check(_spec(tmp_path, gpus=8, ncpus=96, name=served), grp))
    grp.max_workers_per_model = 2                                       # canary window
    _run(reg._admission_check(_spec(tmp_path, gpus=8, ncpus=96, name=served), grp))
    # a booting worker counts as live too
    cache["64724.json"] = _live("64724", served, group="gateway-admin", state="pending")
    with pytest.raises(RuntimeError, match="2 live worker"):
        _run(reg._admission_check(_spec(tmp_path, gpus=8, ncpus=96, name=served), grp))


def test_duplicates_status_lists_overflow(tmp_path):
    served = "glm-5.3"
    cache = {"1.json": _live("1", served, group="gateway-admin"), "2.json": _live("2", served, group="gateway-admin")}
    reg = _reg(tmp_path, cache=cache)
    reg.cfg.groups = {"gateway-admin": SimpleNamespace(name="gateway-admin", models=(served,), max_workers_per_model=1)}
    reg._accept_groups = lambda g: {"gateway-admin"}
    reg._cache = cache                        # v0.3.58: from the last snapshot, never a refresh
    assert reg.duplicates_status() == [{"group": "gateway-admin", "model": served, "live": ["1", "2"], "allowed": 1}]
    reg.cfg.groups["gateway-admin"].max_workers_per_model = 2
    assert reg.duplicates_status() == []
    reg.refresh.assert_not_awaited()


def test_start_deadline_qdels_a_job_still_queued(tmp_path):
    reg = _reg(tmp_path, deadline=300)
    queued = {"jobid": "64689.PBS_SERVER", "state": "Q", "exec_vnode": "",
              "comment": "Not Running: would exceed project PBS_PROJECT_COURSE_B's limit on resource ngpus", "run_count": 0}
    # v0.3.60: a cancellation counts only once PBS confirms the job left the queue
    reg.pbs_job_status = AsyncMock(side_effect=[queued, dict(queued, state="F")])
    since = W.time.monotonic() - 301
    with pytest.raises(RuntimeError, match="did not start within 300s.*was cancelled"):
        _run(reg._check_boot_alive("qwen3-235b-a22b-fp8", "64689.PBS_SERVER", since))
    reg.pbs_job_status = AsyncMock(return_value=queued)
    assert any("qdel 64689" in c.args[0][-1] for c in reg.ssh.exec_remote.call_args_list)
    assert reg.admission_stats["start_deadline_kills"] == 1
    # before the deadline, or with no known submit time, or when running: nothing happens
    _run(reg._check_boot_alive("x", "64689.PBS_SERVER", W.time.monotonic() - 10))
    _run(reg._check_boot_alive("x", "64689.PBS_SERVER", None))
    reg.pbs_job_status = AsyncMock(return_value={"jobid": "64689.PBS_SERVER", "state": "R", "exec_vnode": "", "comment": "", "run_count": 1})
    _run(reg._check_boot_alive("x", "64689.PBS_SERVER", since))
    assert reg.admission_stats["start_deadline_kills"] == 1


def test_ensure_ready_fails_fast_on_start_deadline(tmp_path):
    spec = _spec(tmp_path, gpus=4)
    reg = _reg(tmp_path, mode="off", deadline=60)
    reg.find_ready = AsyncMock(return_value=None)
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.find_inflight_job = AsyncMock(return_value=None)
    reg._submit_blocked_by_live_forward = AsyncMock(return_value=False)
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "me"})
    reg.release_submit_marker = AsyncMock()
    reg._submit = AsyncMock(return_value="64689.PBS_SERVER")
    reg.pbs_job_status = AsyncMock(return_value={"jobid": "64689.PBS_SERVER", "state": "Q", "exec_vnode": "", "comment": "limit", "run_count": 0})
    t0 = W.time.monotonic()
    clock = iter(t0 + 20 * i for i in range(1000))
    with patch.object(W.asyncio, "sleep", AsyncMock()), patch.object(W.time, "monotonic", side_effect=lambda: next(clock)):
        with pytest.raises(RuntimeError, match="did not start within 60s"):
            _run(reg.ensure_ready(spec, None))
    reg.release_submit_marker.assert_called()


def test_replacement_submit_bypasses_the_ceiling_but_not_capacity(tmp_path):
    served = "glm-5.3"
    cache = {"64723.json": _live("64723", served, group="gateway-admin")}          # predecessor still ready
    grp = _group(name="gateway-admin", project="PBS_PROJECT", queue="SCHEDULER_QUEUE_DEDICATED", limit=1)
    reg = _reg(tmp_path, jobs=_jobs(), nodes=_nodes(node05=("free", 8, 100, "SCHEDULER_QUEUE_DEDICATED")), cache=cache)
    reg._accept_groups = lambda g: {"gateway-admin"}
    spec = _spec(tmp_path, gpus=8, ncpus=96, name=served)
    with pytest.raises(RuntimeError, match="live worker"):
        _run(reg._admission_check(spec, grp))                         # a user request: refused
    _run(reg._admission_check(spec, grp, reason="replacement"))       # pre-walltime successor: allowed
    reg2 = _reg(tmp_path, jobs=_jobs(), nodes=_nodes(node05=("free", 4, 100, "SCHEDULER_QUEUE_DEDICATED")), cache=cache)
    reg2._accept_groups = lambda g: {"gateway-admin"}
    with pytest.raises(RuntimeError, match="no free node"):
        _run(reg2._admission_check(spec, grp, reason="replacement"))  # but capacity still applies


def test_replacement_loop_passes_the_reason(tmp_path):
    import inspect
    src = inspect.getsource(WorkerRegistry._maybe_submit_replacements)
    assert 'reason="replacement"' in src


def test_duplicates_gauge_ignores_booting_successor(tmp_path):
    served = "glm-5.3"
    cache = {"1.json": _live("1", served, group="gateway-admin"), "2.json": _live("2", served, group="gateway-admin", state="pending")}
    reg = _reg(tmp_path, cache=cache)
    reg.cfg.groups = {"gateway-admin": SimpleNamespace(name="gateway-admin", models=(served,), max_workers_per_model=1)}
    reg._accept_groups = lambda g: {"gateway-admin"}
    reg._cache = cache
    assert reg.duplicates_status() == []
