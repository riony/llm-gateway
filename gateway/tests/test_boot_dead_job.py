"""v0.3.39: a boot that polls for a PBS job which died or was held fails fast, and the
next submit is pinned away from the node where the start failed.

2026-09-13: a crash-reboot task polled find_ready for 64133 after PBS held it ("too many
failed attempts to run", exit -3 x21 on g03) and deleted it, blocking every further
reboot for the 3600 s cold-start ceiling; every resubmission landed on g03 again.
No cluster, no Postgres: ssh and the registry are mocked per test."""
import asyncio, json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import pytest
from llm_gateway import workers as W
from llm_gateway.workers import WorkerRegistry

HELD = "job held, too many failed attempts to run and terminated"


def _status(state, comment="", exec_vnode="", jobid="64133.PBS_SERVER"):
    return {"jobid": jobid, "state": state, "comment": comment, "exec_vnode": exec_vnode, "run_count": 21}


def _cfg(tmp_path, nodes=1, gpus=4, ncpus=48):
    toml = tmp_path / "m.toml"
    toml.write_text(f'[model]\nname="m"\n[pbs]\nnodes={nodes}\ngpus_per_node={gpus}\nncpus={ncpus}\n')
    spec = SimpleNamespace(name="m", served_name="m", toml_path=toml)
    cfg = SimpleNamespace(registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off",
                          postgres_dsn="", submit_lease_mode="off", passive=False, cold_start_max_seconds=600,
                          keepalive_interval_seconds=1, groups={}, models={"m": spec},
                          shared_worker_groups=lambda g: {g})
    return cfg, spec


def _reg(cfg, exec_result=(0, "{}", "")):
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=exec_result)))
    reg.refresh = AsyncMock(return_value={})
    return reg


def _run(c):
    return asyncio.run(c)


@pytest.mark.parametrize("status, dead", [
    (_status("R"), False),
    (_status("Q", "Not Running: would exceed project X's limit on resource ngpus"), False),
    (_status("H", HELD), True),
    (_status("H", "user hold"), False),
    (_status("F", "Job run at ... and terminated"), True),
    (_status("X"), True),
    (None, False),
])
def test_start_failure_classification(status, dead):
    assert (WorkerRegistry._start_failure(status) is not None) is dead


def test_pbs_job_status_parses_qstat_json(tmp_path):
    cfg, _ = _cfg(tmp_path)
    js = json.dumps({"Jobs": {"64133.PBS_SERVER": {"job_state": "H", "comment": HELD, "run_count": 21,
                                             "estimated": {"exec_vnode": "(COMPUTE_NODE_g03:ncpus=48:ngpus=4)"}}}})
    reg = _reg(cfg, (0, js, ""))
    st = _run(reg.pbs_job_status("64133"))
    assert st["state"] == "H" and "g03" in st["exec_vnode"]
    assert "qstat -x -f -F json 64133" in reg.ssh.exec_remote.call_args.args[0][-1]
    assert _run(_reg(cfg, (0, "not json", "")).pbs_job_status("64133")) is None


def test_check_boot_alive_raises_and_records_node(tmp_path):
    cfg, _ = _cfg(tmp_path)
    reg = _reg(cfg)
    reg.pbs_job_status = AsyncMock(return_value=_status("H", HELD, "(COMPUTE_NODE_g03:ncpus=48:ngpus=4:mem=1000gb)"))
    with pytest.raises(RuntimeError, match="failed to start"):
        _run(reg._check_boot_alive("m", "64133.PBS_SERVER"))
    assert "COMPUTE_NODE_g03" in reg._bad_nodes
    # unknown jobid or a live job: no exception
    reg.pbs_job_status = AsyncMock(return_value=_status("R"))
    _run(reg._check_boot_alive("m", "64133.PBS_SERVER"))
    _run(reg._check_boot_alive("m", None))


def test_ensure_ready_fails_fast_when_the_job_is_held(tmp_path):
    cfg, spec = _cfg(tmp_path)
    reg = _reg(cfg)
    reg.find_ready = AsyncMock(return_value=None)
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.find_inflight_job = AsyncMock(return_value=None)
    reg._submit_blocked_by_live_forward = AsyncMock(return_value=False)
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "me"})
    reg.release_submit_marker = AsyncMock()
    reg._submit = AsyncMock(return_value="64133.PBS_SERVER")
    reg.pbs_job_status = AsyncMock(return_value=_status("H", HELD, "(COMPUTE_NODE_g03:ncpus=48)"))
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        with pytest.raises(RuntimeError, match="64133"):
            _run(reg.ensure_ready(spec, None))
    reg.pbs_job_status.assert_called()                 # checked the job it submitted
    assert reg.find_ready.call_count < 20              # failed at the first 30 s check, not after 600 s
    reg.release_submit_marker.assert_called()          # marker released on a real failure
    assert "COMPUTE_NODE_g03" in reg._bad_nodes


def test_ensure_ready_iter_yields_failed_when_the_job_is_held(tmp_path):
    cfg, spec = _cfg(tmp_path)
    reg = _reg(cfg)
    reg.find_ready = AsyncMock(return_value=None)
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.find_inflight_job = AsyncMock(return_value=None)
    reg._submit_blocked_by_live_forward = AsyncMock(return_value=False)
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "me"})
    reg.release_submit_marker = AsyncMock()
    reg._submit = AsyncMock(return_value="64133.PBS_SERVER")
    reg.pbs_job_status = AsyncMock(return_value=_status("F", "terminated"))

    async def run():
        events = []
        t = W.time.monotonic
        with patch.object(W.asyncio, "sleep", AsyncMock()), \
             patch.object(W.time, "monotonic", side_effect=[t() + 40 * i for i in range(200)]):
            async for ev in reg.ensure_ready_iter(spec, None):
                events.append(ev[0])
                if ev[0] in ("failed", "ready", "timeout"):
                    break
        return events
    events = _run(run())
    assert events[0] == "queued" and events[-1] == "failed"


def test_polling_a_pending_job_from_another_gateway_also_checks_it(tmp_path):
    cfg, spec = _cfg(tmp_path)
    reg = _reg(cfg)
    reg.find_ready = AsyncMock(return_value=None)
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.find_inflight_job = AsyncMock(return_value={"jobid": "64133.PBS_SERVER", "state": "R", "comment": "", "qtime": ""})
    reg._submit_blocked_by_live_forward = AsyncMock(return_value=False)
    reg._submit = AsyncMock()
    reg.pbs_job_status = AsyncMock(return_value=_status("F", "ended"))
    with patch.object(W.asyncio, "sleep", AsyncMock()):
        with pytest.raises(RuntimeError, match="64133"):
            _run(reg.ensure_ready(spec, None))
    reg._submit.assert_not_called()


def _pbsnodes(**nodes):
    d = {}
    for name, (state, free_g, free_c, qlist) in nodes.items():
        d[name] = {"state": state, "resources_available": {"ngpus": 8, "ncpus": 100, "Qlist": qlist},
                   "resources_assigned": {"ngpus": 8 - free_g, "ncpus": 100 - free_c}}
    return json.dumps({"nodes": d})


def test_pick_pinned_host_avoids_bad_nodes_and_needs_capacity(tmp_path):
    cfg, spec = _cfg(tmp_path, gpus=4, ncpus=48)
    js = _pbsnodes(**{"COMPUTE_NODE_g03": ("free", 8, 100, "SCHEDULER_QUEUE_DEDICATED"), "COMPUTE_NODE_g05": ("free", 4, 52, "SCHEDULER_QUEUE_DEDICATED"),
                      "COMPUTE_NODE_g06": ("free", 2, 76, "SCHEDULER_QUEUE_DEDICATED"), "COMPUTE_NODE_g07": ("down", 8, 100, "SCHEDULER_QUEUE_DEDICATED"),
                      "COMPUTE_NODE_g09": ("free", 8, 100, "SCHEDULER_QUEUE")})
    reg = _reg(cfg, (0, js, ""))
    assert _run(reg._pick_pinned_host(spec, "SCHEDULER_QUEUE_DEDICATED")) is None      # no bad node: never pin
    reg._bad_nodes["COMPUTE_NODE_g03"] = W.time.monotonic()
    assert _run(reg._pick_pinned_host(spec, "SCHEDULER_QUEUE_DEDICATED")) == "COMPUTE_NODE_g05"   # g03 bad, g07 down, g06 too small, g09 wrong queue
    reg._bad_nodes["COMPUTE_NODE_g05"] = W.time.monotonic()
    assert _run(reg._pick_pinned_host(spec, "SCHEDULER_QUEUE_DEDICATED")) is None      # nothing suitable: unpinned submit
    reg._bad_nodes["COMPUTE_NODE_g03"] = W.time.monotonic() - 7200      # expired entry is dropped
    _run(reg._pick_pinned_host(spec, "SCHEDULER_QUEUE_DEDICATED"))
    assert "COMPUTE_NODE_g03" not in reg._bad_nodes


def test_pick_pinned_host_never_pins_multi_node_jobs(tmp_path):
    cfg, spec = _cfg(tmp_path, nodes=2)
    reg = _reg(cfg, (0, _pbsnodes(**{"COMPUTE_NODE_g05": ("free", 8, 100, "SCHEDULER_QUEUE_DEDICATED")}), ""))
    reg._bad_nodes["COMPUTE_NODE_g03"] = W.time.monotonic()
    assert _run(reg._pick_pinned_host(spec, "SCHEDULER_QUEUE_DEDICATED")) is None
