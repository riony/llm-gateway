"""Duplicate-submit guard that does not expire (2026-09-14): lab-a's
qwen3-235b piled up 16 PBS jobs, one an hour, because the time-limited submit
marker/lease lapsed while the first job sat queued behind the project's GPU cap.
PBS is the authority now. No cluster, no Postgres: ssh/qstat and the registry are
mocked per test (never a shared SSH control socket)."""
import asyncio, json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from llm_gateway.workers import WorkerRegistry, WorkerInfo

TOML = "/home/CLUSTER_USER/llm-gateway/models/qwen3-235b-a22b-fp8.toml"
SPEC = SimpleNamespace(name="qwen3-235b-a22b-fp8", served_name="qwen3-235b-a22b-fp8", toml_path=TOML)
LIMIT = "Not Running: would exceed project PBS_PROJECT_COURSE_B's limit on resource ngpus in complex"


def _job(state, toml=TOML, group="lab-a", comment=""):
    vl = {"MODEL_TOML": toml}
    if group is not None:
        vl["WORKER_GROUP"] = group
    return {"Job_Name": "LLM_X", "job_state": state, "comment": comment, "qtime": "Mon Sep 14 08:47:32 2026",
            "Variable_List": vl}


def _qstat(jobs: dict, rc=0):
    return (rc, json.dumps({"Jobs": jobs}), "")


def _reg(exec_result, ready_jobids=()):
    cfg = SimpleNamespace(registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off",
                          postgres_dsn="", submit_lease_mode="off", passive=False,
                          cold_start_max_seconds=1, keepalive_interval_seconds=1,
                          groups={}, shared_worker_groups=lambda g: {g})
    ssh = SimpleNamespace(exec_remote=AsyncMock(return_value=exec_result))
    reg = WorkerRegistry(cfg=cfg, ssh=ssh)
    cache = {j: WorkerInfo(jobid=f"{j}.PBS_SERVER", model="m", served_model_name=SPEC.served_name, host="h", port=1,
                           state="ready", started_at="", last_activity=1, idle_timeout_minutes=0,
                           walltime_seconds=0, group="lab-a", reg_file=f"{j}.json") for j in ready_jobids}
    reg.refresh = AsyncMock(return_value=cache)
    return reg


def _run(c):
    return asyncio.run(c)


def test_queued_job_for_same_model_and_group_is_in_flight():
    reg = _reg(_qstat({"64651.PBS_SERVER": _job("Q", comment=LIMIT), "63825.PBS_SERVER": _job("Q", comment=LIMIT)}))
    got = _run(reg.find_inflight_job(SPEC, "lab-a"))
    assert got["jobid"] == "63825.PBS_SERVER"          # oldest wins
    assert reg._queued_behind_limit(got)


@pytest.mark.parametrize("job, group", [
    (_job("Q", group="lab-b"), "lab-a"),                                   # other group's job
    (_job("Q", toml="/x/models/glm-5.3.toml"), "lab-a"),                    # other model
    (_job("H", comment="job held, too many failed attempts to run"), "lab-a"),  # system hold never runs
    (_job("F"), "lab-a"),                                                   # finished
])
def test_non_matching_or_dead_jobs_do_not_count(job, group):
    assert _run(_reg(_qstat({"1.PBS_SERVER": job})).find_inflight_job(SPEC, group)) is None


def test_running_job_counts_only_while_not_ready():
    booting = _reg(_qstat({"70.PBS_SERVER": _job("R")}), ready_jobids=())
    assert _run(booting.find_inflight_job(SPEC, "lab-a"))["jobid"] == "70.PBS_SERVER"
    live = _reg(_qstat({"70.PBS_SERVER": _job("R")}), ready_jobids=("70",))
    assert _run(live.find_inflight_job(SPEC, "lab-a")) is None


def test_cohost_comma_toml_list_matches():
    job = _job("Q", toml="/m/qwen3-4b.toml," + TOML)
    assert _run(_reg(_qstat({"5.PBS_SERVER": job})).find_inflight_job(SPEC, "lab-a"))["jobid"] == "5.PBS_SERVER"


def test_query_failure_does_not_block_boots():
    assert _run(_reg((1, "", "ssh: timeout")).find_inflight_job(SPEC, "lab-a")) is None
    assert _run(_reg((0, "not json", "")).find_inflight_job(SPEC, "lab-a")) is None


# What `qstat -f -F json -u user` really returned on the the GPU cluster head (rc 0): the plain
# job table. v0.3.36 used that command and never parsed a reply.
PBS_TABLE = ("\ngaas: \n                                                            Req'd  Req'd   Elap\n"
             "Job ID          Username Queue    Jobname    SessID NDS TSK Memory Time  S Time\n"
             "--------------- -------- -------- ---------- ------ --- --- ------ ----- - -----\n"
             "64651.PBS_SERVER      operator.yo* SCHEDULER_QUEUE   LLM_QWEN3*    --    1  48  1000g 336:0 Q   -- \n")


def test_table_output_is_a_failed_query_not_a_crash():
    assert _run(_reg((0, PBS_TABLE, "")).find_inflight_job(SPEC, "lab-a")) is None
    assert _run(_reg((0, "[]", "")).find_inflight_job(SPEC, "lab-a")) is None


def test_query_uses_qselect_ids_never_json_with_u():
    reg = _reg(_qstat({}))
    _run(reg.find_inflight_job(SPEC, "lab-a"))
    cmd = reg.ssh.exec_remote.call_args.args[0][-1]
    assert "qselect -u" in cmd and "-F json $ids" in cmd
    assert "-F json -u" not in cmd


def test_valid_json_with_nonzero_rc_still_counts():
    # a listed job ended between qselect and qstat: qstat exits nonzero but still
    # prints the other jobs
    reg = _reg(_qstat({"64651.PBS_SERVER": _job("Q", comment=LIMIT)}, rc=153))
    assert _run(reg.find_inflight_job(SPEC, "lab-a"))["jobid"] == "64651.PBS_SERVER"


def test_no_jobs_at_all_is_none():
    assert _run(_reg((0, "{}\n", "")).find_inflight_job(SPEC, "lab-a")) is None


def _wire_for_boot(reg):
    reg.find_ready = AsyncMock(return_value=None)
    reg._submit_blocked_by_live_forward = AsyncMock(return_value=False)
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "g"})
    reg.release_submit_marker = AsyncMock()
    reg._submit = AsyncMock(return_value="99.PBS_SERVER")
    return reg


def test_ensure_ready_fails_fast_and_never_submits_behind_a_limit():
    reg = _wire_for_boot(_reg(_qstat({"63825.PBS_SERVER": _job("Q", comment=LIMIT)})))
    group = SimpleNamespace(name="lab-a")
    with pytest.raises(RuntimeError, match="already queued as PBS job 63825"):
        _run(reg.ensure_ready(SPEC, group))
    reg._submit.assert_not_awaited()
    reg.claim_submit_marker.assert_not_awaited()


def test_ensure_ready_polls_a_booting_job_instead_of_submitting():
    reg = _wire_for_boot(_reg(_qstat({"70.PBS_SERVER": _job("R")})))
    with pytest.raises(TimeoutError):
        _run(reg.ensure_ready(SPEC, SimpleNamespace(name="lab-a")))
    reg._submit.assert_not_awaited()


def test_ensure_ready_iter_fails_fast_behind_a_limit():
    reg = _wire_for_boot(_reg(_qstat({"63825.PBS_SERVER": _job("Q", comment=LIMIT)})))

    async def go():
        return [p async for p, _ in reg.ensure_ready_iter(SPEC, SimpleNamespace(name="lab-a"))]
    assert _run(go()) == ["failed"]
    reg._submit.assert_not_awaited()


def test_no_inflight_job_still_submits():
    reg = _wire_for_boot(_reg(_qstat({})))
    with pytest.raises(TimeoutError):
        _run(reg.ensure_ready(SPEC, SimpleNamespace(name="lab-a")))
    reg._submit.assert_awaited_once()
