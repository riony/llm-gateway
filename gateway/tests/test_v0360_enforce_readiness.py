"""v0.3.60 enforce-readiness review (2026-09-28): three fixes before enforce.

  1. SPLIT: admission evaluates the launcher's 2 x 4 fallback for a single-model
     1 x 8-GPU job and chooses the launch shape; the submit passes it to
     worker_submit.sh (--force-split / --no-split), so admission and launch agree.
     A pinned host never splits. The real launcher (dry run) honours the flags.
  2. DEADLINE: the queued-boot deadline is a background sweep over every queued job
     carrying the gateway's LLMGW_SUBMITTED_BY marker, timed by PBS's own qtime --
     independent of the request that submitted it (replacements, disconnected
     clients, adopted jobs, restarts). A cancellation counts only when PBS confirms
     it; an unconfirmed one is reported and retried. Unmarked jobs are never touched.
  3. ISSUES: the registry verdict decides on every issue, not the first 20 shown.
No cluster: PBS output is replayed; the launcher runs with --dry-run and a qsub
that fails the test if called.
"""
import asyncio
import dataclasses
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_gateway import workers as W
from llm_gateway.workers import WorkerRegistry
from test_rbac import test_env  # noqa: F401
from test_v0359_admission_preflight import BF, _check, _group, _jobs, _reg, _spec, client, env  # noqa: F401
from test_v0359_registry_completeness import _rec, _scrape
from test_v0359_review import _real_refresh

REPO = Path(__file__).resolve().parents[2]


def _run(c):
    return asyncio.run(c)


def _node(free_g, free_c, free_mem_gb, q="SCHEDULER_QUEUE"):
    kb = 2147483648
    return {"state": "free", "resources_available": {"ngpus": 8, "ncpus": 100, "mem": f"{kb}kb", "Qlist": q},
            "resources_assigned": {"ngpus": 8 - free_g, "ncpus": 100 - free_c,
                                   "mem": f"{kb - free_mem_gb * 1024 ** 2}kb"}}


def _spec8(tmp_path, name="glm8"):
    t = tmp_path / f"{name}.toml"
    t.write_text(f'[model]\nname="{name}"\n[pbs]\nnodes=1\ngpus_per_node=8\nncpus=96\nmem="2000gb"\n')
    return SimpleNamespace(name=name, served_name=name, toml_path=t)


# ================================================================== 1. split
def test_admission_takes_the_launchers_split_fallback(tmp_path):
    half = json.dumps({"nodes": {"node06": _node(4, 48, 1024), "node07": _node(4, 48, 1024)}})
    cap = _run(_reg(nodes=half).pbs_capacity(_spec8(tmp_path), _group(project="PBS_PROJECT")))
    assert cap["decision"] == "allowed" and cap["facts"]["launch_shape"] == "split", cap["checks"]
    assert "2 x 4 split fits" in _check(cap, "no_node")["detail"]
    full = json.dumps({"nodes": {"node06": _node(8, 100, 2048)}})
    cap = _run(_reg(nodes=full).pbs_capacity(_spec8(tmp_path), _group(project="PBS_PROJECT")))
    assert cap["decision"] == "allowed" and cap["facts"]["launch_shape"] == "single"
    one_half = json.dumps({"nodes": {"node06": _node(4, 48, 1024)}})
    cap = _run(_reg(nodes=one_half).pbs_capacity(_spec8(tmp_path), _group(project="PBS_PROJECT")))
    assert cap["decision"] == "refused" and "split does not fit either" in _check(cap, "no_node")["detail"]
    # a half-free node short of the halved memory is not a split chunk (worker_submit: GB // 2)
    thin = json.dumps({"nodes": {"node06": _node(4, 48, 999), "node07": _node(4, 48, 1024)}})
    assert _run(_reg(nodes=thin).pbs_capacity(_spec8(tmp_path), _group(project="PBS_PROJECT")))["decision"] == "refused"
    # only single-model 1 x 8 jobs split
    four = _spec(tmp_path, gpus=4, ncpus=48)
    assert _run(_reg(nodes=half).pbs_capacity(four, _group(project="PBS_PROJECT")))["facts"]["split_eligible"] is False


def _submit_cmd(test_env, verdict, pin=None):
    cfg = test_env["cfg"]
    grp = dataclasses.replace(cfg.groups["cs101"], models=("glm-5.2",), routed_models=(), placement="separate")
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "90001.PBS_SERVER\n", ""))))
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.claim_submit_marker = AsyncMock(side_effect=lambda s: {"gateway_id": "g", "served": s})
    reg._admission_check = AsyncMock(return_value=verdict)
    reg._pick_pinned_host = AsyncMock(return_value=pin)
    _run(reg._submit_inner(cfg.models["glm-5.2"], grp))
    return next(c.args[0][-1] for c in reg.ssh.exec_remote.call_args_list if "worker_submit.sh" in c.args[0][-1])


def test_the_submit_passes_the_shape_admission_chose(test_env):
    v = lambda shape: {"decision": "allowed", "facts": {"launch_shape": shape, "split_eligible": True}}
    assert " --force-split" in _submit_cmd(test_env, v("split"))
    single = _submit_cmd(test_env, v("single"))
    assert " --no-split" in single and "--force-split" not in single
    pinned = _submit_cmd(test_env, v("split"), pin="node09")        # a pinned host is one chunk
    assert " --no-split" in pinned and "--force-split" not in pinned and "--hosts" in pinned
    unknown = _submit_cmd(test_env, {"decision": "unknown", "facts": None})
    assert "split" not in unknown.replace("worker_submit", "")              # the launcher's own probe decides
    assert "split" not in _submit_cmd(test_env, None).replace("worker_submit", "")   # admission off
    assert "LLMGW_SUBMITTED_BY=" in single                                  # every gateway submit is marked


def _launcher(tmp_path, *flags, env_extra=None):
    bindir = tmp_path / "bin"; bindir.mkdir(exist_ok=True)
    (bindir / "pbsnodes").write_text(
        '#!/bin/bash\ncase "$1" in node06|node07) ;; *) exit 1 ;; esac\ncat <<EOF\n$1\n'
        '    state = free\n    resources_available.ngpus = 8\n    resources_assigned.ngpus = 4\n'
        '    resources_available.ncpus = 100\n    resources_assigned.ncpus = 52\n'
        '    resources_available.mem = 2147483648kb\n    resources_assigned.mem = 1073741824kb\nEOF\n')
    (bindir / "qsub").write_text('#!/bin/bash\necho "qsub must not run in a dry run" >&2\nexit 99\n')
    for f in bindir.iterdir():
        f.chmod(0o755)
    toml = tmp_path / "review8.toml"
    toml.write_text('[model]\nname = "review8"\n[pbs]\nproject = "PBS_PROJECT"\nqueue = "SCHEDULER_QUEUE"\nnodes = 1\n'
                    'gpus_per_node = 8\nncpus = 96\nmem = "2000gb"\nwalltime = "12:00:00"\n'
                    '[gateway]\nidle_timeout_minutes = 20\n')
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "LLM_GATEWAY_HOME": str(tmp_path), "LANG": "C.UTF-8",
           "REGISTRY_DIR": str(tmp_path / "registry"), **(env_extra or {})}
    return subprocess.run(["/bin/bash", str(REPO / "scripts/worker_submit.sh"), str(toml), "--dry-run",
                           "--group", "review", *flags], env=env, capture_output=True, text=True, timeout=20)


def test_the_real_launcher_honours_the_flags_and_the_marker(tmp_path):
    split = _launcher(tmp_path, "--force-split", env_extra={"LLMGW_SUBMITTED_BY": "gateway-a"})
    assert split.returncode == 0, split.stderr
    assert "select=2:ncpus=48:ngpus=4:mpiprocs=1:mem=1000gb" in split.stderr
    assert "LLMGW_SUBMITTED_BY=gateway-a" in split.stderr
    # the probe alone would split here (two half-free nodes); --no-split keeps the whole node
    probe = _launcher(tmp_path)
    assert "select=2:ncpus=48:ngpus=4" in probe.stderr and "LLMGW_SUBMITTED_BY" not in probe.stderr
    nosplit = _launcher(tmp_path, "--no-split")
    assert "select=1:ncpus=96:ngpus=8:mpiprocs=1:mem=2000gb" in nosplit.stderr, nosplit.stderr
    bad = _launcher(tmp_path, env_extra={"LLMGW_SUBMITTED_BY": "a,b"})
    assert bad.returncode != 0 and "LLMGW_SUBMITTED_BY" in bad.stderr


# ================================================================== 2. deadline
NOW = 1_800_000_000


def _qtime(age):
    return time.strftime("%a %b %d %H:%M:%S %Y", time.localtime(NOW - age))


def _qjob(age, marked=True, state="Q", model="/m/glm8.toml"):
    vl = {"MODEL_TOML": model}
    if marked:
        vl["LLMGW_SUBMITTED_BY"] = "gateway-a"
    return {"job_state": state, "qtime": _qtime(age), "comment": "Not Running: waiting", "Variable_List": vl}


def _sweep_reg(jobs, after_qdel="F", sweep_rc=0, deadline=300):
    reg = _reg(mode="warn")
    reg.cfg.boot_start_deadline_seconds = deadline
    reg.cfg.cluster_user = "svc-llmgw"
    cmds = []

    async def remote(argv, **kw):
        cmd = argv[-1]
        cmds.append(cmd)
        if "qselect" in cmd:
            return (sweep_rc, json.dumps({"timestamp": NOW, "Jobs": jobs}) if sweep_rc == 0 else "", "boom")
        if "qdel" in cmd:
            return 0, "", ""
        raise AssertionError("unexpected " + cmd)
    reg.ssh.exec_remote = remote
    reg.pbs_job_status = AsyncMock(side_effect=lambda jid: {"jobid": jid, "state": after_qdel, "comment": "",
                                                            "exec_vnode": "", "run_count": 0})
    reg.cmds = cmds
    return reg


def test_the_sweep_cancels_only_overdue_gateway_boots_and_confirms():
    jobs = {"1.PBS_SERVER": _qjob(400), "2.PBS_SERVER": _qjob(400, marked=False), "3.PBS_SERVER": _qjob(100),
            "4.PBS_SERVER": _qjob(400, state="R")}
    reg = _sweep_reg(jobs)
    out = _run(reg._sweep_queued_boots())
    qdels = [c for c in reg.cmds if "qdel" in c]
    assert len(qdels) == 1 and "qdel 1" in qdels[0], reg.cmds          # never the unmarked, young or running job
    assert out == {**out, "ok": True, "gateway_jobs_queued": 2, "overdue": 1, "cancelled": 1}
    assert reg.admission_stats["start_deadline_kills"] == 1
    st = reg.admission_status()["boot_deadline"]
    assert st["last_sweep"]["cancelled"] == 1 and st["cancel_failures"] == {}


def test_an_unconfirmed_cancel_is_reported_and_retried_not_counted():
    reg = _sweep_reg({"1.PBS_SERVER": _qjob(400)}, after_qdel="Q")               # qdel "succeeded", job still queued
    _run(reg._sweep_queued_boots())
    assert reg.admission_stats["start_deadline_kills"] == 0
    f = reg.admission_status()["boot_deadline"]["cancel_failures"]["1"]
    assert f["attempts"] == 1 and "still Q" in f["last_error"]
    _run(reg._sweep_queued_boots())                                        # the next sweep retries
    assert reg.boot_deadline_state["cancel_failures"]["1"]["attempts"] == 2
    reg.pbs_job_status = AsyncMock(return_value={"jobid": "1.PBS_SERVER", "state": "F", "comment": "", "exec_vnode": ""})
    _run(reg._sweep_queued_boots())
    assert reg.boot_deadline_state["cancel_failures"] == {} and reg.admission_stats["start_deadline_kills"] == 1


def test_an_unreadable_pbs_is_best_effort_and_visible():
    reg = _sweep_reg({"1.PBS_SERVER": _qjob(400)}, sweep_rc=255)
    out = _run(reg._sweep_queued_boots())
    assert out["ok"] is False and not [c for c in reg.cmds if "qdel" in c]
    assert reg.admission_status()["boot_deadline"]["last_sweep"]["ok"] is False
    assert "best effort" in reg.unknown_backstop()


def test_a_disabled_deadline_sweeps_nothing():
    reg = _sweep_reg({"1.PBS_SERVER": _qjob(4000)}, deadline=0)
    assert _run(reg._sweep_queued_boots())["skipped"] == "deadline disabled" and reg.cmds == []


def test_an_adopted_boot_is_timed_by_pbs_qtime():
    reg = _reg(mode="warn")
    reg.cfg.boot_start_deadline_seconds = 300
    queued = {"jobid": "7.PBS_SERVER", "state": "Q", "comment": "waiting", "exec_vnode": "", "queued_s": 400.0}
    reg.pbs_job_status = AsyncMock(side_effect=[queued, dict(queued, state="F")])
    with pytest.raises(RuntimeError, match="was cancelled"):
        _run(reg._check_boot_alive("m", "7.PBS_SERVER", None))                   # since=None: adopted
    reg.pbs_job_status = AsyncMock(return_value=queued)                    # qdel does not take
    with pytest.raises(RuntimeError, match="NOT confirmed"):
        _run(reg._check_boot_alive("m", "7.PBS_SERVER", None))
    assert reg.admission_stats["start_deadline_kills"] == 1


def test_pbs_job_status_reports_the_queued_age():
    reg = _reg()
    doc = {"timestamp": NOW, "Jobs": {"9.PBS_SERVER": {"job_state": "Q", "qtime": _qtime(333)}}}
    reg.ssh.exec_remote = AsyncMock(return_value=(0, json.dumps(doc), ""))
    assert abs(_run(reg.pbs_job_status("9"))["queued_s"] - 333) < 2


def test_the_sweep_runs_on_every_replacement_loop_tick():
    import inspect
    assert "await self._sweep_queued_boots()" in inspect.getsource(WorkerRegistry.replacement_loop)


# ================================================================== 3. issues
SERVED = "qwen3-235b-a22b-fp8"


def test_the_21st_issue_still_decides(tmp_path):
    bad = [_rec(100 + i, served=f"other-{i}", port="corrupt") for i in range(20)] + [_rec(2, port="corrupt")]
    reg = _reg()
    _real_refresh(reg, _scrape(*bad))
    v = _run(reg.admission_verdict(_spec(tmp_path), _group()))
    assert _check(v, "max_workers")["result"] == "unknown", v["checks"]
    assert v["sources"]["registry"]["issues_total"] == 21 and len(v["sources"]["registry"]["issues"]) == 20


def test_the_21st_issue_still_decides_in_the_preflight(client):
    reg = client.app.state.registry
    reg._cache, reg._cache_at = {}, 0
    bad = [_rec(100 + i, served=f"other-{i}", port="corrupt") for i in range(20)] + [_rec(2, served="qwen3-4b", port="corrupt")]

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "): return _scrape(*bad)
        from test_v0359_admission_preflight import FREE
        return 0, (BF if "qstat -Bf" in cmd else _jobs() if "qstat -f -F json" in cmd else FREE), ""
    reg.ssh.exec_remote = remote
    b = client.get("/v1/admin/capacity", params={"model": "qwen3-4b"},
                   headers={"Authorization": "Bearer " + client.toks["sp_owner"]}).json()
    assert _check(b, "max_workers")["result"] == "unknown", b["checks"]


# ================================================================== per-group opt-out
def test_opt_out_is_parsed_from_the_gateway_config(tmp_path):
    from llm_gateway.config import load as load_config
    for raw, want in (('["course-101", "lab-a"]', ("course-101", "lab-a")), ('"course-101"', ("course-101",)),
                      ("[1, 2]", ()), ("", ())):
        cfgf = tmp_path / "config.toml"
        line = f"admission_opt_out_groups = {raw}\n" if raw else ""
        cfgf.write_text(f"[gateway]\n{line}[cluster]\nuser = \"t\"\nhost = \"localhost\"\n"
                        f"[models]\ndir = \"{tmp_path}\"\n[groups]\ndir = \"{tmp_path}\"\n")
        assert load_config(str(cfgf)).admission_opt_out_groups == want, raw


def test_an_opted_out_group_is_logged_never_refused_under_enforce(tmp_path):
    full = _jobs(("PBS_PROJECT_COURSE_B", "R", 4))
    reg = _reg(mode="enforce", jobs=full)
    reg.cfg.admission_opt_out_groups = ("lab-a",)
    _run(reg._admission_check(_spec(tmp_path), _group()))                  # lab-a: no exception
    assert reg.admission_stats["would_refuse"] == {"lab-a:qwen3-235b-a22b-fp8:project_cap": 1}
    assert reg.admission_stats["refusals"] == {}
    other = _reg(mode="enforce", jobs=full)
    other.cfg.admission_opt_out_groups = ("course-101",)                        # a different group opted out
    with pytest.raises(RuntimeError, match="would queue"):
        _run(other._admission_check(_spec(tmp_path), _group()))
    assert reg.admission_status()["opt_out_groups"] == ["lab-a"]


def test_the_sweep_never_cancels_an_opted_out_groups_boot():
    sc = _qjob(400); sc["Variable_List"]["WORKER_GROUP"] = "course-101"
    sp = _qjob(400); sp["Variable_List"]["WORKER_GROUP"] = "lab-a"
    reg = _sweep_reg({"1.PBS_SERVER": sc, "2.PBS_SERVER": sp})
    reg.cfg.admission_opt_out_groups = ("course-101",)
    out = _run(reg._sweep_queued_boots())
    qdels = [c for c in reg.cmds if "qdel" in c]
    assert len(qdels) == 1 and "qdel 2" in qdels[0], reg.cmds
    assert out["skipped_opted_out"] == 1 and out["cancelled"] == 1


def test_the_preflight_reports_the_opt_out(client, env):
    cfg, _ = env
    cfg.admission_opt_out_groups = ("lab-a",)
    reg = client.app.state.registry
    full = _jobs(("PBS_PROJECT_COURSE_B", "R", 4))

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "): return 0, "\n===REPLACE===\n", ""
        from test_v0359_admission_preflight import FREE
        return 0, (BF if "qstat -Bf" in cmd else full if "qstat -f -F json" in cmd else FREE), ""
    reg.ssh.exec_remote = remote
    b = client.get("/v1/admin/capacity", params={"model": "qwen3-4b"},
                   headers={"Authorization": "Bearer " + client.toks["sp_owner"]}).json()
    assert b["mode"] == "enforce" and b["decision"] == "refused" and b["opted_out"] is True
    assert "opted out of enforcement" in b["a_submit_now_would"]
    assert client.get("/health").json()["admission"]["opt_out_groups"] == ["lab-a"]


# ================================================================== v0.3.61 preflight group answer
def test_a_superadmin_asking_about_another_group_gets_that_groups_answer(client):
    reg = client.app.state.registry
    calls = []

    async def remote(argv, **kw):
        calls.append(argv[-1])
        from test_v0359_admission_preflight import FREE
        cmd = argv[-1]
        if cmd.startswith("find "): return 0, "\n===REPLACE===\n", ""
        return 0, (BF if "qstat -Bf" in cmd else _jobs() if "qstat -f -F json" in cmd else FREE), ""
    reg.ssh.exec_remote = remote
    hdr = {"Authorization": "Bearer " + client.toks["super"]}
    # lab-a neither serves nor routes hunyuan-video-1.5: a lab-a request is a 404
    b = client.get("/v1/admin/capacity", params={"model": "hunyuan-video-1.5", "group": "lab-a"}, headers=hdr).json()
    assert b["decision"] == "refused" and b["checks"][0]["check"] == "not_served" and b["boot_group"] is None
    assert "404" in b["a_submit_now_would"] and calls == [], "nothing is read for an unavailable model"
    # the superadmin's own group (explicitly or by default) still shows its own default-group boot
    for params in ({"model": "hunyuan-video-1.5"}, {"model": "hunyuan-video-1.5", "group": "gateway-admin"}):
        b = client.get("/v1/admin/capacity", params=params, headers=hdr).json()
        assert b["boot_group"] == "gateway-admin" and b["decision"] == "allowed", (params, b["checks"])
    # a group that serves the model is evaluated as before
    b = client.get("/v1/admin/capacity", params={"model": "qwen3-4b", "group": "lab-a"}, headers=hdr).json()
    assert b["boot_group"] == "lab-a" and b["boot_path"] == "group"
