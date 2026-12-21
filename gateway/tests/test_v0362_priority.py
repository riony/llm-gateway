"""v0.3.62 request priority: per-user fair share by decaying usage (priority.py).

Owner decision 2026-10-07: heavy users of a model are deprioritised when its worker
is full, by a score that halves every hour; admins start higher; one listed account
is permanently first; only the default-group groups (and groups sharing their workers) are in
scope, never course-101. Shipped in observe; enforce sets the SGLang `priority` field and
launches workers with --enable-priority-scheduling.

  levels/decay/cost/in-flight -- the score and the level it maps to
  scope                      -- default-group groups + workers' sharers; opted-out never
  observe vs enforce         -- through the real proxy path against a fake worker
  submit + launcher          -- the env the gateway passes, worker_submit.sh (dry
                                run) and sglang.sh's launch line
No cluster: SSH is mocked (conftest), the launcher runs with --dry-run.
"""
import asyncio
import dataclasses
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from fake_worker import FakeWorker
from llm_gateway.priority import (INFLIGHT_MAX_AGE_SECONDS, PrioritySettings, PriorityTracker,
                                  history_dsn, parse_settings)
from llm_gateway.workers import WorkerInfo, WorkerRegistry
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)

REPO = Path(__file__).resolve().parents[2]
T0 = 1_800_000_000.0
SITE = ("gateway-admin", "default-group", "lab-b")


class _Cfg:
    """The production group layout: gateway-admin's workers are shared with default-group, lab-b
    and lab-a; course-101 and demo-lab keep their own."""
    def __init__(self, **kw):
        self.groups = {g: None for g in ("gateway-admin", "default-group", "lab-b", "lab-a", "course-101", "demo-lab")}
        self.admission_opt_out_groups = ("course-101",)
        self.priority = PrioritySettings(**{"mode": "observe", "groups": SITE, **kw})

    def shared_worker_groups(self, g):
        return {g, "gateway-admin"} if g in ("default-group", "lab-b", "lab-a") else {g}


def _spec(name="glm-5.2", backend="sglang"):
    return SimpleNamespace(served_name=name, backend_name=backend)


# ============================================================ score and level
def _row(rid, ts, user, group, model, prompt=0, completion=0, cached=0):
    return (rid, ts, user, group, model, prompt, completion, cached)


def test_levels_follow_the_adopted_table():
    tr = PriorityTracker(_Cfg())
    #         score: (user, admin)
    table = {0: (20, 30), 50_000: (20, 30), 99_999: (20, 30), 100_000: (15, 25), 999_999: (15, 25),
             1_000_000: (10, 20), 10_000_000: (5, 15), 100_000_000: (0, 10), 10**12: (0, 0)}
    for score, (user, admin) in table.items():
        assert (tr.level("user", score), tr.level("admin", score)) == (user, admin), score
    assert tr.level("permanent", 10**12) == 100


def test_the_score_halves_every_hour():
    tr = PriorityTracker(_Cfg())
    tr.ingest([_row(1, T0, "u", "default-group", "m", prompt=1_000_000)])
    who = dict(user="u", role="member", group="default-group", model="m")
    assert tr.decide(**who, now=T0).priority == 10
    assert tr.score(("default-group", "u", "m"), T0 + 3600) == pytest.approx(500_000)
    assert tr.decide(**who, now=T0 + 3600).priority == 15
    assert tr.decide(**who, now=T0 + 4 * 3600).priority == 20
    tr.ingest([_row(2, T0 + 3600, "u", "default-group", "m", prompt=1_000_000)])     # decays, then adds
    assert tr.score(("default-group", "u", "m"), T0 + 3600) == pytest.approx(1_500_000)


def test_cost_counts_uncached_prompt_and_weighted_output():
    tr = PriorityTracker(_Cfg())
    assert tr.cost(prompt=1000, completion=100, cached=400) == 600 + 4 * 100
    assert tr.cost(prompt=10, completion=0, cached=50) == 0           # never negative
    assert PriorityTracker(_Cfg(output_token_weight=1)).cost(prompt=5, completion=5) == 10


def test_requests_in_flight_count_at_once_and_stale_ones_expire():
    tr = PriorityTracker(_Cfg())
    who = dict(user="u", role="member", group="default-group", model="m")
    hs = [tr.reserve(**who, now=T0)[1] for _ in range(30)]
    d = tr.decide(**who, now=T0)
    assert (d.inflight, d.score, d.priority) == (30, 600_000, 15)     # 30 x 20k
    assert tr.decide(**{**who, "user": "v"}, now=T0).priority == 20  # per user
    for h in hs:
        tr.end(h, found=True, now=T0)                                 # cost arrives via the ledger
    assert tr.decide(**who, now=T0).priority == 20
    tr.reserve(**who, now=T0)                                         # never finished
    later = T0 + INFLIGHT_MAX_AGE_SECONDS + 1
    assert tr.inflight(("default-group", "u", "m"), later) == 0
    tr.prune(later)
    assert tr._inflight == {}


def test_admins_start_higher_and_permanent_needs_a_protected_identity():
    tr = PriorityTracker(_Cfg(permanent_users=("svc-llmgw",), permanent_tokens=("lgw_PERMTOK1",)))
    tr.ingest([_row(1, T0, "svc-llmgw", "gateway-admin", "m", prompt=10**9)])
    for role in ("owner", "admin", "dev"):
        assert tr.decide(user="ta", role=role, group="gateway-admin", model="m", now=T0).priority == 30
    assert tr.decide(user="s", role="member", group="gateway-admin", model="m", now=T0).priority == 20
    su = tr.decide(user="svc-llmgw", role="owner", group="gateway-admin", model="m", superadmin=True, now=T0)
    assert (su.basis, su.priority) == ("permanent", 100)
    # the same NAME on a token a group owner could issue is not permanent
    assert tr.decide(user="svc-llmgw", role="member", group="gateway-admin", model="m", now=T0).basis == "user"
    assert tr.decide(user="svc-llmgw", role="owner", group="lab-a", model="m", now=T0).basis == "admin"
    tok = tr.decide(user="bot", role="member", group="default-group", model="m", token_prefix="lgw_PERMTOK1", now=T0)
    assert tok.priority == 100                                        # a listed token record


# ===================================================================== scope
def test_scope_is_the_hpcc_groups_and_their_workers_sharers_never_course():
    tr = PriorityTracker(_Cfg())
    assert {g for g in tr.cfg.groups if tr.scored(g)} == {"gateway-admin", "default-group", "lab-b", "lab-a"}
    listed = PriorityTracker(_Cfg(groups=SITE + ("course-101",)))          # even if listed
    assert not listed.scored("course-101") and not listed.in_scope("course-101")
    off = PriorityTracker(_Cfg(mode="off"))
    assert not off.scored("gateway-admin") and off.in_scope("gateway-admin")  # off still neutralises
    assert not PriorityTracker(_Cfg(groups=())).in_scope("gateway-admin")


def test_only_enforce_launches_and_only_for_listed_groups_and_sglang_models():
    on = PriorityTracker(_Cfg(mode="enforce", models=("glm-5.2",)))
    assert on.launches_with_priority("gateway-admin", [_spec()])
    assert on.launches_with_priority("default-group", [_spec()])
    assert not on.launches_with_priority("lab-a", [_spec()])       # its own workers: untouched
    assert not PriorityTracker(_Cfg(mode="enforce", models=("glm-5.2",), groups=SITE + ("course-101",))
                               ).launches_with_priority("course-101", [_spec()])
    assert not on.launches_with_priority("gateway-admin", [_spec("qwen3-4b")])        # not in models
    # B2.2: vLLM runs priority scheduling via --scheduling-policy priority (vllm.sh); the
    # v0.3.62 comment "vLLM errors on it" predates vLLM 0.31, which accepts it (B2 contract 3.1)
    assert on.launches_with_priority("gateway-admin", [_spec(backend="vllm")])
    assert not on.launches_with_priority("gateway-admin", [_spec(backend="comfyui")])
    assert not on.launches_with_priority("gateway-admin", [_spec(), _spec("qwen3-4b")])  # cohost: all or none
    assert PriorityTracker(_Cfg(mode="enforce", models=("*",))).launches_with_priority(
        "gateway-admin", [_spec("qwen3-4b")])
    assert not PriorityTracker(_Cfg(models=("*",))).launches_with_priority("gateway-admin", [_spec()])  # observe
    assert on.launch_env() == ("LLMGW_PRIORITY_SCHEDULING=1 LLMGW_PRIORITY_PREEMPT_THRESHOLD=50 "
                               "LLMGW_PRIORITY_DEFAULT=20 ")


def test_settings_parse_with_safe_fallbacks():
    assert parse_settings(None).mode == "off" and parse_settings({}).mode == "off"
    s = parse_settings({"mode": "Enforce", "groups": "gateway-admin", "models": ["glm-5.2", "qwen3-4b"],
                        "permanent_users": ["svc-llmgw"], "permanent_tokens": ["lgw_AbCdEfGh", "x"],
                        "history_host": "127.0.0.1:5432", "half_life_seconds": 1800})
    assert (s.mode, s.groups, s.models, s.permanent_users, s.permanent_tokens, s.history_host,
            s.half_life_seconds) == ("enforce", ("gateway-admin",), ("glm-5.2", "qwen3-4b"), ("svc-llmgw",),
                                     ("lgw_AbCdEfGh",), "127.0.0.1:5432", 1800.0)
    bad = parse_settings({"mode": "enforced", "groups": [1], "half_life_seconds": 0,
                          "output_token_weight": "x", "preemption_threshold": 0,
                          "history_host": "a b; rm"})
    assert (bad.mode, bad.groups, bad.half_life_seconds, bad.output_token_weight,
            bad.preemption_threshold, bad.history_host) == ("off", (), 3600.0, 4.0, 50, "")
    d = PrioritySettings()
    assert (d.user_base, d.admin_base, d.permanent_priority, d.preemption_threshold, d.step,
            d.scale_tokens, d.inflight_cost_tokens) == (20, 30, 100, 50, 5, 10000.0, 20000.0)


def test_history_dsn_swaps_only_the_host():
    dsn = "postgresql://llmgw:s3cr@t%40x@GATEWAY_IP:5432/llmgw?sslmode=disable"
    assert history_dsn(dsn, "127.0.0.1:5433") == "postgresql://llmgw:s3cr@t%40x@127.0.0.1:5433/llmgw?sslmode=disable"
    assert history_dsn(dsn, "") == dsn and history_dsn("", "h") == ""


def test_the_ledger_is_read_once_per_record_and_only_for_scope():
    tr = PriorityTracker(_Cfg())
    assert tr.local_query(now=T0) == (0, 0, int(T0 - 6 * 3600))        # first read replays the window
    rows = [_row(5, T0 - 7200, "u", "default-group", "m", prompt=400_000),    # 2 h old -> 100k
            _row(6, T0 - 3600, "u", "default-group", "m", prompt=200_000),    # 1 h old -> 100k
            _row(7, T0 - 60, "x", "course-101", "m", prompt=10**9),      # never scored
            _row(8, T0 - 60, "y", "demo-lab", "m", prompt=10**9)]
    assert tr.ingest(rows) == 2 and tr.cursor == 8
    assert tr.ingest(rows) == 0                                       # same records: nothing
    assert tr.score(("default-group", "u", "m"), T0) == pytest.approx(200_000, rel=1e-3)
    assert not any(k[0] in ("course-101", "demo-lab") for k in tr._ledger)
    assert tr.local_query() == (8, 0, int(T0 - 6 * 3600))
    assert tr.table(now=T0)[0]["basis"] == "user" and tr.table(now=T0)[0]["role_seen"] is False


# ====================================================== through the proxy path
def _ready(fw, group="gateway-admin", flagged=False, jobid="99998.PBS_SERVER"):
    return WorkerInfo(jobid=jobid, model="glm-5.2", served_model_name="glm-5.2",
                      host="127.0.0.1", port=fw.port, state="ready",
                      started_at="2026-10-07T00:00:00+08:00", last_activity=int(time.time()),
                      idle_timeout_minutes=60, walltime_seconds=3600, group=group,
                      priority_scheduling=flagged)


@pytest.fixture
def worker(client):
    """A FLAGGED gateway-admin worker (it registered priority_scheduling)."""
    fw = FakeWorker().start()
    reg = client.app.state.registry
    fw.info = _ready(fw, flagged=True)
    with patch.object(reg, "find_ready", AsyncMock(side_effect=lambda *a, **k: fw.info)), \
         patch.object(reg.ssh, "open_forward", AsyncMock(return_value=None)), \
         patch.object(reg, "_pick_local_port", lambda: fw.port):
        yield fw
    fw.stop()


def _set(client, **kw):
    cfg = client.app.state.priority.cfg
    cfg.priority = PrioritySettings(**{"mode": "observe", "groups": ("gateway-admin",),
                                       "permanent_users": ("operator",), **kw})
    client.app.state.priority.local_read_ok()          # history readiness: the ledger was read to its end


def _chat(client, token, path="/v1/chat/completions", **extra):
    body = {"model": "glm-5.2", "messages": [{"role": "user", "content": "hi"}], **extra}
    return client.post(path, headers=hdr(token), json=body)


def _settle(client):
    """Wait for the scanner to finish the requests, then read the ledger once."""
    tr = client.app.state.priority
    for _ in range(40):
        if not tr._inflight:
            break
        time.sleep(0.05)
    for _ in range(40):                                               # the ledger writes are async too
        client.portal.call(client.app.state.priority_sync_once)
        a = tr.accounting
        if a["ledger_rows"] >= a["reported"] and a["estimate_rows"] >= a["estimated"]:
            return
        time.sleep(0.05)


def test_observe_sends_no_level_but_a_managed_worker_never_takes_the_clients(client, test_env, worker):
    _set(client)
    tok = test_env["tokens"]
    assert _chat(client, tok["member_other"], priority=99).status_code == 200    # gateway-admin member
    assert worker.requests[-1]["body"]["priority"] == 20                          # neutral, not 99
    worker.info = _ready(worker, flagged=False)
    assert _chat(client, tok["member_other"]).status_code == 200
    assert "priority" not in worker.requests[-1]["body"]                          # unflagged: untouched
    _settle(client)
    tr = client.app.state.priority
    assert tr.decisions == 2 and tr.injected == 0 and not tr._inflight
    assert tr.score(("gateway-admin", "student2", "glm-5.2")) == pytest.approx(2 * (7 + 4 * 5), rel=1e-3)
    h = client.get("/health").json()["priority"]
    assert h["mode"] == "observe" and h["decisions"] == 2 and h["by_level"] == {"20": 2}
    assert h["accounting"]["reported"] == 2 and h["accounting"]["ledger_rows"] == 2
    assert h["loop"] == "running"
    assert "student2" not in json.dumps(h) and "operator" not in json.dumps(h)       # no names on /health


def test_enforce_sends_levels_to_managed_workers_only(client, test_env, worker):
    _set(client, mode="enforce", models=("glm-5.2",))
    tok = test_env["tokens"]
    _chat(client, tok["member_other"], priority=99)                   # a client cannot promote itself
    assert worker.requests[-1]["body"]["priority"] == 20
    _chat(client, tok["superadmin"])                                  # operator: superadmin + listed
    assert worker.requests[-1]["body"]["priority"] == 100
    _chat(client, tok["member_other"], path="/v1/messages")           # no field on this route
    assert "priority" not in worker.requests[-1]["body"]
    _chat(client, tok["member"], priority=7)                          # cs101 (out of scope) reaching a
    assert worker.requests[-1]["body"]["priority"] == 20              # flagged worker: neutral, never 7
    worker.info = _ready(worker, group="cs101", flagged=False)        # an ordinary worker
    _chat(client, tok["member"])                                      # out of scope: untouched
    assert "priority" not in worker.requests[-1]["body"]
    _chat(client, tok["member"], priority=7)
    assert worker.requests[-1]["body"]["priority"] == 7
    _chat(client, tok["member_other"])                                # in scope, unflagged: no level
    assert "priority" not in worker.requests[-1]["body"]
    tr = client.app.state.priority
    assert tr.injected == 2 and tr.decisions == 4


def test_enforce_leaves_models_outside_the_list_neutral(client, test_env, worker):
    _set(client, mode="enforce", models=("qwen3-4b",))
    _chat(client, test_env["tokens"]["member_other"])
    assert worker.requests[-1]["body"]["priority"] == 20              # flagged worker: neutral


def test_heavy_use_lowers_the_level_on_the_next_request(client, test_env, worker):
    _set(client, mode="enforce", models=("glm-5.2",))
    tr = client.app.state.priority
    tr.ingest([_row(10**9, time.time(), "student2", "gateway-admin", "glm-5.2", prompt=2_000_000)])
    _chat(client, test_env["tokens"]["member_other"])
    assert worker.requests[-1]["body"]["priority"] == 10


def test_the_admin_view_confirms_the_permanent_account(client, test_env, worker):
    _set(client)
    tok = test_env["tokens"]
    _chat(client, tok["member_other"]); _chat(client, tok["superadmin"])
    _settle(client)
    v = client.get("/v1/admin/priority", headers=hdr(tok["superadmin"])).json()
    assert v["caller"]["user"] == "operator" and v["caller"]["basis"] == "permanent"
    assert v["caller"]["base_priority"] == 100 and v["permanent_users"] == ["operator"]
    assert v["caller"]["models"][0]["priority"] == 100
    assert [r["user"] for r in v["users"]] == ["operator", "student2"]
    assert client.get("/v1/admin/priority", headers=hdr(tok["member"])).status_code == 403
    ta = client.get("/v1/admin/priority", headers=hdr(tok["project_admin"])).json()
    assert ta["users"] == [] and ta["permanent_users"] is None and ta["caller"]["scored"] is False


# =========================================================== submit + launcher
VERIFY_BINDING = {"operation": "a" * 32, "model_sha256": "b" * 64, "deadline_seconds": 900}


def _submit_full(test_env, group, mode="enforce", models=("glm-5.2",), reason="request", verified=False):
    """(worker_submit.sh command, tracker) for one submit through _submit. verified: with the
    binding replace_worker passes for a gated replacement (a keyed launch, files checked)."""
    cfg = test_env["cfg"]
    cfg.priority = PrioritySettings(mode=mode, groups=("gateway-admin",), models=models)
    grp = dataclasses.replace(cfg.groups[group], models=("glm-5.2",), routed_models=(), placement="separate")
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "90002.PBS_SERVER\n", ""))))
    reg.priority = PriorityTracker(cfg)
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg._admission_check = AsyncMock(return_value=None)
    reg._pick_pinned_host = AsyncMock(return_value=None)
    if not verified:
        asyncio.run(reg._submit(cfg.models["glm-5.2"], grp, reason))
    else:
        reg._check_verification_launch_files = AsyncMock(return_value=None)
        reg._check_cluster_worker_secret = AsyncMock(return_value=None)
        keyed = SimpleNamespace(launch_decision=lambda g, s: "keyed", launch_env=lambda: "", keyed_launches=0)
        with patch.object(WorkerRegistry, "worker_auth", property(lambda self: keyed)):
            asyncio.run(reg._submit(cfg.models["glm-5.2"], grp, "replacement", verification=dict(VERIFY_BINDING)))
    cmd = next(c.args[0][-1] for c in reg.ssh.exec_remote.call_args_list if "worker_submit.sh" in c.args[0][-1])
    return cmd, reg.priority


def _submit_cmd(test_env, group, **kw):
    return _submit_full(test_env, group, **kw)[0]


def test_the_submit_carries_the_flag_only_in_enforce_for_listed_groups(test_env):
    on, tr = _submit_full(test_env, "gateway-admin", verified=True)
    assert "LLMGW_PRIORITY_SCHEDULING=1 LLMGW_PRIORITY_PREEMPT_THRESHOLD=50 LLMGW_PRIORITY_DEFAULT=20 " in on
    assert "LLMGW_VERIFY_OP=" + "a" * 32 in on
    assert (tr.launch_flagged, tr.launch_withheld) == (1, 0)
    assert "LLMGW_PRIORITY" not in _submit_cmd(test_env, "cs101", verified=True)
    assert "LLMGW_PRIORITY" not in _submit_cmd(test_env, "gateway-admin", mode="observe", verified=True)
    assert "LLMGW_PRIORITY" not in _submit_cmd(test_env, "gateway-admin", models=("qwen3-4b",), verified=True)


@pytest.mark.parametrize("reason", ["request", "replacement"])
def test_enforce_starts_every_unverified_launch_neutral_and_counts_it(test_env, caplog, reason):
    """Only a verified replacement is flagged. A request cold start, a crash reboot and an admin
    boot (reason "request") or an unverified renewal (reason "replacement", no binding) of an
    in-scope model start neutral in enforce, so the first priority-enabled worker cannot serve
    before verification and the approval policy."""
    cmd, tr = _submit_full(test_env, "gateway-admin", reason=reason)
    assert "LLMGW_PRIORITY" not in cmd
    assert (tr.launch_flagged, tr.launch_withheld) == (0, 1)
    st = tr.status()
    assert st["launch_flagged_submits"] == 0 and st["launch_flag_withheld"] == 1
    assert "priority scheduling WITHHELD" in caplog.text and f"reason={reason}" in caplog.text


def test_nothing_is_withheld_where_nothing_would_be_flagged(test_env):
    for kw in ({"mode": "observe"}, {"models": ("qwen3-4b",)}):
        _, tr = _submit_full(test_env, "gateway-admin", **kw)
        assert (tr.launch_flagged, tr.launch_withheld) == (0, 0)
    _, tr = _submit_full(test_env, "cs101")
    assert (tr.launch_flagged, tr.launch_withheld) == (0, 0)


def test_launch_priority_decision():
    on = PriorityTracker(_Cfg(mode="enforce", models=("glm-5.2",)))
    assert on.launch_priority("gateway-admin", [_spec()], verified=False) == "withheld"
    assert on.launch_priority("gateway-admin", [_spec()], verified=True) == "flagged"
    assert on.launch_priority("lab-a", [_spec()], verified=True) is None
    assert PriorityTracker(_Cfg(models=("glm-5.2",))).launch_priority("gateway-admin", [_spec()], verified=True) is None
    assert (on.launch_flagged, on.launch_withheld) == (1, 1)


def _launcher(tmp_path, env_extra):
    bindir = tmp_path / "bin"; bindir.mkdir(exist_ok=True)
    (bindir / "qsub").write_text('#!/bin/bash\necho "qsub must not run in a dry run" >&2\nexit 99\n')
    (bindir / "qsub").chmod(0o755)
    toml = tmp_path / "prio1.toml"
    toml.write_text('[model]\nname = "prio1"\n[pbs]\nproject = "PBS_PROJECT"\nqueue = "SCHEDULER_QUEUE"\nnodes = 1\n'
                    'gpus_per_node = 1\nncpus = 12\nmem = "100gb"\nwalltime = "01:00:00"\n'
                    '[gateway]\nidle_timeout_minutes = 20\n')
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "LLM_GATEWAY_HOME": str(tmp_path), "LANG": "C.UTF-8",
           "REGISTRY_DIR": str(tmp_path / "registry"), **env_extra}
    return subprocess.run(["/bin/bash", str(REPO / "scripts/worker_submit.sh"), str(toml), "--dry-run",
                           "--group", "review"], env=env, capture_output=True, text=True, timeout=20)


def test_the_real_launcher_passes_the_priority_env(tmp_path):
    on = _launcher(tmp_path, {"LLMGW_PRIORITY_SCHEDULING": "1", "LLMGW_PRIORITY_PREEMPT_THRESHOLD": "50",
                              "LLMGW_PRIORITY_DEFAULT": "20"})
    assert on.returncode == 0, on.stderr
    assert ("LLMGW_PRIORITY_SCHEDULING=1,LLMGW_PRIORITY_PREEMPT_THRESHOLD=50,"
            "LLMGW_PRIORITY_DEFAULT=20") in on.stderr.replace("\\,", ",")    # the dry run prints %q
    off = _launcher(tmp_path, {})
    assert off.returncode == 0 and "LLMGW_PRIORITY" not in off.stderr
    for bad in ({"LLMGW_PRIORITY_SCHEDULING": "yes"},
                {"LLMGW_PRIORITY_SCHEDULING": "1", "LLMGW_PRIORITY_DEFAULT": "20,X=1"}):
        r = _launcher(tmp_path, bad)
        assert r.returncode != 0 and "LLMGW_PRIORITY" in r.stderr, r.stderr


def _sglang_line(tmp_path, env_extra):
    hpc_env = tmp_path / "hpc_env.sh"
    hpc_env.write_text('IB_HCA=mlx5_0\nMPI_IFACE=lo\nAPPTAINER_BINDS=""\n')
    log = tmp_path / "sglang.log"
    script = (f'source "{REPO}/pbs/_backends/sglang.sh"\n'
              '_sglang_apptainer_cmd() { echo echo; }\n'
              'sglang_launch_server >/dev/null\nwait\n')
    user = f"llmgw-prio-test-{os.getpid()}"       # sglang.sh makes /tmp/llm-gateway-cache-$USER when sourced
    env = {"PATH": "/usr/bin:/bin", "USER": user, "HOME": str(tmp_path), "HPC_ENV": str(hpc_env),
           "VLLM_LOG": str(log), "HEAD_IP": "127.0.0.1", "PORT": "30000", "TP": "1", "MAX_LEN": "4096",
           "GPU_MEM_UTIL": "0.8", "WEIGHTS_DIR": "/w", "SERVED_NAME": "m", "SGLANG_SIF": "/s.sif",
           **env_extra}
    try:
        r = subprocess.run(["/bin/bash", "-c", script], env=env, capture_output=True, text=True, timeout=20)
    finally:
        shutil.rmtree(f"/tmp/llm-gateway-cache-{user}", ignore_errors=True)
    assert r.returncode == 0, r.stderr
    return log.read_text()


def test_sglang_launches_with_priority_scheduling_only_when_asked(tmp_path):
    on = _sglang_line(tmp_path, {"LLMGW_PRIORITY_SCHEDULING": "1", "LLMGW_PRIORITY_PREEMPT_THRESHOLD": "50",
                                 "LLMGW_PRIORITY_DEFAULT": "20"})
    assert ("--enable-priority-scheduling --priority-scheduling-preemption-threshold 50 "
            "--default-priority-value 20") in on, on
    assert "priority" not in _sglang_line(tmp_path, {})
