"""Phase B slice B2a: per-job keys for gateway-launched SGLang workers (PLAN 14.4a).

  HELPER     pbs/_backends/llmgw_worker_key.py derives the SAME key and fingerprint as the
             gateway; refuses an unsafe secret (others can read it, a symlink, too short), a
             fingerprint mismatch, a bad job id, an unsafe output directory; files are 0600
  REDACT     pbs/_backends/llmgw_redact.py removes the key and api_key=... values; keeps
             api_key=None and every other byte; never stops draining when the log fails
  WORKER     worker.pbs's derivation block (extracted, run by bash): keyed SGLang only;
             identity jobs keep their key; a mismatch or unreadable secret stops the job
  LAUNCH     sglang_launch_server: UNKEYED launches are byte-identical to v0.5.0 (course-101's
             worker_multi.pbs shares this function); keyed: log redacted, header overrides
             on, $! is the server and not the filter
  SUBMIT     worker_submit.sh validates and passes the path and fingerprint; refuses them
             for a cohost (multi-model) job
  GATEWAY    [worker_auth] parsing; keyed launches only for listed groups, one SGLang model,
             a configured secret; the cluster copy's fingerprint is checked first and a
             mismatch refuses the launch; the bearer and the proxy: a keyed worker gets its
             key and no client credential, every worker loses client x-override-* headers
"""
import asyncio
import ast
import dataclasses
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_gateway import workerauth as wa
from llm_gateway.proxy import _upstream_headers
from llm_gateway.workers import WorkerInfo, WorkerRegistry
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)

REPO = Path(__file__).resolve().parents[2]
BACKENDS = REPO / "pbs" / "_backends"
KEYHELPER = BACKENDS / "llmgw_worker_key.py"
REDACT = BACKENDS / "llmgw_redact.py"
WORKER_PBS = (REPO / "pbs" / "worker.pbs").read_text()
SECRET = "s" * 40 + "0123456789abcdef0123456789abcdef"


def _secret_file(tmp_path, text=SECRET, mode=0o600, name="worker-key.secret"):
    p = tmp_path / name
    p.write_text(text + "\n")
    p.chmod(mode)
    return p


def _keydir(tmp_path, name="kd"):
    d = tmp_path / name
    d.mkdir()
    d.chmod(0o700)
    return d


def _helper(*args):
    return subprocess.run([sys.executable, str(KEYHELPER), *map(str, args)], capture_output=True, text=True,
                          timeout=20)


# ------------------------------------------------------------------ helper
def test_helper_and_gateway_derive_the_same_key_and_fingerprint(tmp_path):
    sf, kd = _secret_file(tmp_path), _keydir(tmp_path)
    fp = wa.fingerprint(SECRET)
    p = _helper("derive", sf, "12345.PBS_SERVER-pbs01", kd, fp)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == fp and SECRET not in p.stdout + p.stderr
    key = (kd / "key").read_text().strip()
    assert key == wa.job_key(SECRET, "12345")
    assert (kd / "hdr").read_text() == f"Authorization: Bearer {key}\n"
    for f in ("key", "hdr"):
        assert stat.S_IMODE((kd / f).stat().st_mode) == 0o600
    assert _helper("fingerprint", sf).stdout.strip() == fp
    assert wa.job_key(SECRET, "12346") != key                   # per job


@pytest.mark.parametrize("case", ["readable", "symlink", "short", "mismatch", "badjob", "openoutdir", "missing"])
def test_helper_refuses_unsafe_inputs(tmp_path, case):
    sf, kd = _secret_file(tmp_path), _keydir(tmp_path)
    args = ["derive", sf, "12345", kd, wa.fingerprint(SECRET)]
    if case == "readable":
        sf.chmod(0o644)
    elif case == "symlink":
        link = tmp_path / "link.secret"
        link.symlink_to(sf)
        args[1] = link
    elif case == "short":
        _secret_file(tmp_path, text="tooshort")
    elif case == "mismatch":
        args[4] = "0" * 16
    elif case == "badjob":
        args[2] = "12;rm"
    elif case == "openoutdir":
        kd.chmod(0o755)
    elif case == "missing":
        args[1] = tmp_path / "absent"
    p = _helper(*args)
    assert p.returncode == 2 and p.stderr.startswith("llmgw_worker_key:"), (case, p.stderr)
    assert not (kd / "key").exists() and SECRET not in p.stderr


def test_node_scripts_are_python36_syntax():
    for f in (KEYHELPER, REDACT, BACKENDS / "llmgw_listener.py", BACKENDS / "vllm_auth" / "llmgw_vllm_auth.py"):
        ast.parse(f.read_text(), feature_version=(3, 6))


# ------------------------------------------------------------------ redaction
KEY = "k3ykeyvalue0123456789abcdef0123456789abcdef"


def _redact(data: bytes, key=KEY):
    env = dict(os.environ, LLMGW_TEST_KEY=key)
    return subprocess.run([sys.executable, str(REDACT), "LLMGW_TEST_KEY"], input=data, capture_output=True,
                          env=env, timeout=20)


def test_redaction_removes_the_key_and_api_key_values():
    data = (f"server_args=ServerArgs(model_path='/w', api_key='{KEY}', admin_api_key=None, port=30000)\n"
            f"a stray {KEY} mention\n"
            f'json {{"api_key": 1}} api_key="{KEY}x" admin_api_key=\'other-secret\'\n'
            "plain line \xe9\n").encode()
    p = _redact(data)
    out = p.stdout.decode()
    assert p.returncode == 0 and KEY not in out and "other-secret" not in out
    assert "api_key='[redacted]'" in out and "admin_api_key=None" in out
    assert "a stray [redacted] mention" in out and "plain line \xe9" in out and '"api_key": 1' in out
    assert out.count("\n") == 4


def test_redaction_keeps_draining_when_the_log_cannot_be_written(tmp_path):
    """The server must never block or see a broken pipe because of the filter."""
    p = subprocess.Popen([sys.executable, str(REDACT), "LLMGW_TEST_KEY"], stdin=subprocess.PIPE,
                         stdout=open("/dev/full", "wb"), env=dict(os.environ, LLMGW_TEST_KEY=KEY))
    p.stdin.write(b"line\n" * 200000)                          # far more than any pipe buffer
    p.stdin.close()
    assert p.wait(timeout=30) == 0


# ------------------------------------------------------------------ worker.pbs block
def _derivation_block() -> str:
    start = WORKER_PBS.index("# B2a (v0.5.1): a gateway-launched SGLang job")
    end = WORKER_PBS.index("# ============================ Boot")
    return WORKER_PBS[start:end]


def _run_block(tmp_path, **env_extra):
    script = tmp_path / "block.sh"
    script.write_text("set -u\n" + _derivation_block()
                      + 'echo "KEYFILE=${LLMGW_WORKER_KEY_FILE:-} HDR=${LLMGW_WORKER_HDR_FILE:-} DIR=${LLMGW_KEY_DIR:-}"\n')
    env = {"PATH": "/usr/bin:/bin", "BACKEND": "sglang", "BACKEND_DIR": str(BACKENDS), "PBS_JOBID": "54321.PBS_SERVER",
           "TMPDIR": str(tmp_path), **{k: str(v) for k, v in env_extra.items()}}
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)


def test_worker_derives_its_key_for_sglang(tmp_path):
    sf = _secret_file(tmp_path)
    r = _run_block(tmp_path, LLMGW_WORKER_KEY_SECRET_FILE=sf, LLMGW_WORKER_KEY_FP=wa.fingerprint(SECRET))
    assert r.returncode == 0, r.stderr
    vals = dict(x.split("=", 1) for x in r.stdout.strip().splitlines()[-1].split())
    try:
        assert Path(vals["KEYFILE"]).read_text().strip() == wa.job_key(SECRET, "54321")
        assert stat.S_IMODE(Path(vals["DIR"]).stat().st_mode) == 0o700
        assert "[worker-key] ON" in r.stdout and SECRET not in r.stdout
    finally:
        shutil.rmtree(vals["DIR"], ignore_errors=True)


def test_worker_refuses_to_start_unprotected(tmp_path):
    sf = _secret_file(tmp_path)
    r = _run_block(tmp_path, LLMGW_WORKER_KEY_SECRET_FILE=sf, LLMGW_WORKER_KEY_FP="0" * 16)
    assert r.returncode == 1 and "refusing to start unprotected" in r.stdout
    r = _run_block(tmp_path, LLMGW_WORKER_KEY_SECRET_FILE=tmp_path / "absent")
    assert r.returncode == 1


def test_worker_key_only_for_sglang_and_never_over_an_identity_key(tmp_path):
    sf = _secret_file(tmp_path)
    r = _run_block(tmp_path, BACKEND="comfyui", LLMGW_WORKER_KEY_SECRET_FILE=sf)
    assert r.returncode == 0 and "not supported" in r.stdout and "KEYFILE= " in r.stdout
    r = _run_block(tmp_path, LLMGW_WORKER_KEY_SECRET_FILE=sf, LLMGW_WORKER_KEY_FILE="/id/key",
                   LLMGW_WORKER_HDR_FILE="/id/hdr")
    assert r.returncode == 0 and "KEYFILE=/id/key HDR=/id/hdr DIR=" in r.stdout
    r = _run_block(tmp_path)
    assert r.returncode == 0 and "KEYFILE= HDR= DIR=" in r.stdout


def test_registry_record_carries_only_a_flag():
    m = re.search(r'"worker_key":\s+bool\(os\.environ\.get\("LLMGW_WORKER_KEY_FILE", ""\)\)', WORKER_PBS)
    assert m, "worker.pbs must register worker_key as a flag"


# ------------------------------------------------------------------ sglang_launch_server
FAKE_SERVER = r'''#!/bin/bash
echo "$$" > "$PIDFILE"
echo "server_args=ServerArgs(api_key='${APPTAINERENV_LLMGW_WORKER_KEY:-none}', admin_api_key=None)"
echo "overrides=${APPTAINERENV_SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES:-off} argv=$*" >&2
sleep 0.3
'''


def _launch(tmp_path, sglang_sh: Path, env_extra, fake=False):
    hpc_env = tmp_path / "hpc_env.sh"
    hpc_env.write_text('IB_HCA=mlx5_0\nMPI_IFACE=lo\nAPPTAINER_BINDS=""\n')
    log = tmp_path / "sglang.log"
    runner = "echo"
    if fake:
        f = tmp_path / "fake.sh"
        f.write_text(FAKE_SERVER)
        f.chmod(0o755)
        runner = str(f)
    script = (f'source "{sglang_sh}"\n'
              f'_sglang_apptainer_cmd() {{ echo {runner}; }}\n'
              'sglang_launch_server >/dev/null\necho "VLLM_PID=$VLLM_PID" > "$TMPOUT"\nwait\nsleep 0.3\n')
    user = f"llmgw-b2a-test-{os.getpid()}"
    env = {"PATH": "/usr/bin:/bin", "USER": user, "HOME": str(tmp_path), "HPC_ENV": str(hpc_env),
           "VLLM_LOG": str(log), "HEAD_IP": "127.0.0.1", "PORT": "30000", "TP": "1", "MAX_LEN": "4096",
           "GPU_MEM_UTIL": "0.8", "WEIGHTS_DIR": "/w", "SERVED_NAME": "m", "SGLANG_SIF": "/s.sif",
           "PIDFILE": str(tmp_path / "server.pid"), "TMPOUT": str(tmp_path / "launch.out"), **env_extra}
    try:
        r = subprocess.run(["/bin/bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)
    finally:
        shutil.rmtree(f"/tmp/llm-gateway-cache-{user}", ignore_errors=True)
    assert r.returncode == 0, r.stderr
    return log.read_text(), (tmp_path / "launch.out").read_text()


@pytest.mark.parametrize("env_extra", [
    {},
    {"LLMGW_PRIORITY_SCHEDULING": "1", "LLMGW_PRIORITY_PREEMPT_THRESHOLD": "50", "LLMGW_PRIORITY_DEFAULT": "20"},
    {"PP": "2"},
])
def test_unkeyed_launch_is_byte_identical_to_v050(tmp_path, env_extra):
    """course-101's worker_multi.pbs calls this same function; nothing may change for it."""
    old = tmp_path / "old_sglang.sh"
    old.write_text(subprocess.run(["git", "-C", str(REPO), "show", "v0.5.0:pbs/_backends/sglang.sh"],
                                  capture_output=True, text=True, check=True).stdout)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    new_log, _ = _launch(tmp_path / "a", BACKENDS / "sglang.sh", env_extra)
    old_log, _ = _launch(tmp_path / "b", old, env_extra)
    assert new_log == old_log and "--api-key" not in new_log


def test_keyed_launch_redacts_and_enables_header_overrides(tmp_path):
    log, out = _launch(tmp_path, BACKENDS / "sglang.sh", {"APPTAINERENV_LLMGW_WORKER_KEY": KEY}, fake=True)
    assert KEY not in log and "api_key='[redacted]'" in log
    assert "overrides=1" in log and "python3 -c" in log
    server_pid = (tmp_path / "server.pid").read_text().strip()
    assert out.strip() == f"VLLM_PID={server_pid}"           # $! is the server, not the filter


# ------------------------------------------------------------------ worker_submit.sh
def _submit(tmp_path, env_extra, tomls=1):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "qsub").write_text('#!/bin/bash\necho "qsub must not run in a dry run" >&2\nexit 99\n')
    (bindir / "qsub").chmod(0o755)
    paths = []
    for i in range(tomls):
        t = tmp_path / f"wk{i}.toml"
        t.write_text(f'[model]\nname = "wk{i}"\n[pbs]\nproject = "PBS_PROJECT"\nqueue = "SCHEDULER_QUEUE"\nnodes = 1\n'
                     'gpus_per_node = 1\nncpus = 12\nmem = "100gb"\nwalltime = "01:00:00"\n'
                     '[gateway]\nidle_timeout_minutes = 20\n')
        paths.append(str(t))
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "LLM_GATEWAY_HOME": str(tmp_path), "LANG": "C.UTF-8",
           "REGISTRY_DIR": str(tmp_path / "registry"), **env_extra}
    return subprocess.run(["/bin/bash", str(REPO / "scripts/worker_submit.sh"), ",".join(paths), "--dry-run",
                           "--group", "review"], env=env, capture_output=True, text=True, timeout=20)


def test_submit_passes_the_secret_path_and_fingerprint(tmp_path):
    fp = wa.fingerprint(SECRET)
    on = _submit(tmp_path, {"LLMGW_WORKER_KEY_SECRET_FILE": "/home/x/.config/llm-gateway/worker-key.secret",
                            "LLMGW_WORKER_KEY_FP": fp})
    assert on.returncode == 0, on.stderr
    flat = on.stderr.replace("\\,", ",")
    assert f"LLMGW_WORKER_KEY_SECRET_FILE=/home/x/.config/llm-gateway/worker-key.secret,LLMGW_WORKER_KEY_FP={fp}" in flat
    off = _submit(tmp_path, {})
    assert off.returncode == 0 and "LLMGW_WORKER_KEY" not in off.stderr
    for bad in ({"LLMGW_WORKER_KEY_SECRET_FILE": "relative/path", "LLMGW_WORKER_KEY_FP": fp},
                {"LLMGW_WORKER_KEY_SECRET_FILE": "/p,X=1", "LLMGW_WORKER_KEY_FP": fp},
                {"LLMGW_WORKER_KEY_SECRET_FILE": "/p", "LLMGW_WORKER_KEY_FP": "nothex"},
                {"LLMGW_WORKER_KEY_FP": fp}):
        r = _submit(tmp_path, bad)
        assert r.returncode != 0 and "LLMGW_WORKER_KEY" in r.stderr, (bad, r.stderr)


def test_submit_refuses_a_key_for_a_cohost_job(tmp_path):
    r = _submit(tmp_path, {"LLMGW_WORKER_KEY_SECRET_FILE": "/p", "LLMGW_WORKER_KEY_FP": wa.fingerprint(SECRET)},
                tomls=2)
    assert r.returncode != 0 and "cohost" in r.stderr


# ------------------------------------------------------------------ gateway
def test_settings_parse():
    assert wa.parse_settings(None) == wa.WorkerAuthSettings()
    s = wa.parse_settings({"groups": ["gateway-admin"], "secret_file": "/a/s", "cluster_secret_file": "/b/s"})
    assert s.groups == ("gateway-admin",) and s.configured
    # present but invalid: an error, never "no keys" (review of f453bf1, finding 1)
    for raw, groups, refuse_all in (({"groups": ["gateway-admin"]}, ("gateway-admin",), False),     # no secret
                                    ({"groups": "bad name", "secret_file": "/a", "cluster_secret_file": "/b"}, (), True),
                                    ({"groups": ["x"], "secret_file": "/a", "cluster_secret_file": "~/relative"},
                                     ("x",), False)):
        s = wa.parse_settings(raw)
        assert s.error and not s.configured and s.groups == groups and s.refuse_all is refuse_all
    s = wa.parse_settings({"secret_file": "/a/s", "cluster_secret_file": "/b/s"})          # serve only
    assert s.groups == () and s.configured


def test_runtime_secret_rules_and_rotation(tmp_path):
    sf = _secret_file(tmp_path)
    rt = wa.WorkerAuth(wa.WorkerAuthSettings(groups=("g",), secret_file=str(sf), cluster_secret_file="/c"))
    assert rt.key_for("777") == wa.job_key(SECRET, "777") and rt.local_fingerprint() == wa.fingerprint(SECRET)
    sf.chmod(0o640)
    with pytest.raises(RuntimeError):
        wa.WorkerAuth(rt.settings).key_for("777")
    sf.chmod(0o600)
    time.sleep(0.01)
    _secret_file(tmp_path, text="t" * 64)                    # rotated in place
    assert rt.key_for("777") == wa.job_key("t" * 64, "777")


def _registry(test_env, tmp_path, groups=("gateway-admin",), cluster_fp=None, jid="90002.PBS_SERVER"):
    cfg = test_env["cfg"]
    sf = _secret_file(tmp_path)
    cfg.worker_auth = wa.WorkerAuthSettings(groups=groups, secret_file=str(sf), cluster_secret_file="/nfs/wk.secret")
    fp = cluster_fp or wa.fingerprint(SECRET)

    async def exec_remote(argv, **kw):
        cmd = argv[-1] if argv[0] == "bash" else " ".join(argv)
        if "llmgw_worker_key.py" in cmd and "fingerprint" in cmd:
            return 0, fp + "\n", ""
        return 0, jid + "\n", ""
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(side_effect=exec_remote)))
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg._admission_check = AsyncMock(return_value=None)
    reg._pick_pinned_host = AsyncMock(return_value=None)
    return reg, cfg


def _submit_cmds(reg, cfg, group, model="glm-5.2", placement="separate"):
    grp = dataclasses.replace(cfg.groups[group], models=(model,), routed_models=(), placement=placement)
    asyncio.run(reg._submit_inner(cfg.models[model], grp))
    return [c.args[0] for c in reg.ssh.exec_remote.call_args_list]


def test_keyed_launch_checks_the_cluster_copy_then_passes_path_and_fingerprint(test_env, tmp_path):
    reg, cfg = _registry(test_env, tmp_path)
    calls = _submit_cmds(reg, cfg, "gateway-admin")
    assert "fingerprint" in calls[0] and calls[0][-1] == "/nfs/wk.secret"
    submit = calls[-1][-1]
    assert f"LLMGW_WORKER_KEY_SECRET_FILE=/nfs/wk.secret LLMGW_WORKER_KEY_FP={wa.fingerprint(SECRET)} " in submit
    assert SECRET not in submit and reg.worker_auth.keyed_launches == 1
    n = len(reg.ssh.exec_remote.call_args_list)
    _submit_cmds(reg, cfg, "gateway-admin")                     # checked recently: not again
    assert len(reg.ssh.exec_remote.call_args_list) == n + 1


def test_a_cluster_secret_mismatch_refuses_the_launch(test_env, tmp_path):
    reg, cfg = _registry(test_env, tmp_path, cluster_fp="0" * 16)
    with pytest.raises(RuntimeError) as e:
        _submit_cmds(reg, cfg, "gateway-admin")
    assert "keyed launch refused" in str(e.value)
    assert not any("worker_submit.sh" in str(c.args[0]) for c in reg.ssh.exec_remote.call_args_list)


def test_unlisted_groups_and_other_backends_launch_as_before(test_env, tmp_path):
    reg, cfg = _registry(test_env, tmp_path)
    assert "LLMGW_WORKER_KEY" not in _submit_cmds(reg, cfg, "cs101")[-1][-1]
    spec = dataclasses.replace(cfg.models["glm-5.2"], backend_name="comfyui")
    cfg.models["glm-5.2"] = spec
    assert "LLMGW_WORKER_KEY" not in _submit_cmds(reg, cfg, "gateway-admin")[-1][-1]
    grp = dataclasses.replace(cfg.groups["gateway-admin"], placement="cohost")
    assert reg.worker_auth.launches_keyed(grp, [cfg.models["glm-5.2"], cfg.models["glm-5.2-mini"]]) is False


def _worker(**kw):
    d = dict(jobid="90002.PBS_SERVER", model="glm-5.2", served_model_name="glm-5.2", host="10.0.0.1", port=30000,
             state="ready", started_at="", last_activity=None, idle_timeout_minutes=60, group="gateway-admin",
             reg_file="90002.json")
    d.update(kw)
    return WorkerInfo(**d)


def test_bearer_and_proxy_headers(test_env, tmp_path):
    reg, _cfg = _registry(test_env, tmp_path)
    keyed, plain = _worker(worker_key=True), _worker(worker_key=False)
    assert reg.worker_bearer(keyed) == wa.job_key(SECRET, "90002") and reg.worker_bearer(plain) is None
    client_hdrs = {"Authorization": "Bearer lgw_client", "x-api-key": "lgw_client", "Content-Type": "application/json",
                   "x-override-rid": "aaaa", "X-Override-Priority": "100", "x-request-id": "req_1"}
    out = _upstream_headers(client_hdrs, SimpleNamespace(worker=keyed), reg)
    assert out["Authorization"] == f"Bearer {wa.job_key(SECRET, '90002')}"
    assert "x-api-key" not in out and not any(k.lower().startswith("x-override-") for k in out)
    assert out["x-request-id"] == "req_1" and out["Content-Type"] == "application/json"
    out = _upstream_headers(client_hdrs, SimpleNamespace(worker=plain), reg)
    assert out["Authorization"] == "Bearer lgw_client" and out["x-api-key"] == "lgw_client"   # unchanged
    assert not any(k.lower().startswith("x-override-") for k in out)                           # always stripped
    # a keyed worker with no usable secret on this gateway: no client credential either
    reg.cfg.worker_auth = wa.WorkerAuthSettings()
    out = _upstream_headers(client_hdrs, SimpleNamespace(worker=keyed), reg)
    assert "Authorization" not in out and "x-api-key" not in out


def test_registry_rows_carry_the_flag(test_env, tmp_path):
    """Both registry sources -- the shared storage files and the self-registered Postgres rows."""
    reg, _ = _registry(test_env, tmp_path)
    row = {"jobid": "90003.PBS_SERVER", "model": "m", "served_model_name": "m", "host": "h", "port": 1,
           "state": "ready", "grp": "gateway-admin", "reg_file": "90003.json", "worker_key": True}
    db = reg._cache_from_rows([row, dict(row, jobid="90004.PBS_SERVER", reg_file="90004.json", worker_key=False)])
    assert sorted(w.worker_key for w in db.values()) == [False, True]
    rec = dict(row, group="gateway-admin", started_at="", idle_timeout_minutes=60, walltime_seconds=0)
    rec.pop("grp")
    fs, issues = reg._parse_registry_chunks(json.dumps(rec) + "\n---END---\n", count=False)
    assert not issues and next(iter(fs.values())).worker_key is True


def test_health_and_self_registration(client, test_env):
    h = client.get("/health").json()
    assert h["worker_auth"]["groups"] == [] and h["worker_auth"]["error"] is None
    assert "secret" not in json.dumps(h["worker_auth"]).replace("secret_fingerprint", "")


def test_self_registration_records_the_flag(test_env, client, tmp_path):
    cfg = test_env["cfg"]
    sf = tmp_path / "reg.secret"
    sf.write_text("s3cret-for-tests")
    sf.chmod(0o600)
    cfg.worker_registration_secret_file = str(sf)
    seen = []
    client.app.state.pg.dsn = "postgresql://never-connected"      # enables the route; the writer is a spy
    client.app.state.pg.upsert_worker = lambda wi, source="mirror": seen.append((wi, source))
    rec = {"jobid": "91001.PBS_SERVER", "model": "glm-5.2", "served_model_name": "glm-5.2", "host": "10.0.0.9",
           "port": 30001, "state": "ready", "started_at": "", "idle_timeout_minutes": 60, "walltime_seconds": 0,
           "group": "gateway-admin", "reg_file": "91001.json", "worker_key": True}
    r = client.post("/v1/workers/register", json=rec, headers={"Authorization": "Bearer s3cret-for-tests"})
    assert r.status_code == 200, r.text
    assert seen and seen[-1][0].worker_key is True and seen[-1][1] == "self"
    client.post("/v1/workers/register", json=dict(rec, worker_key="yes"),
                headers={"Authorization": "Bearer s3cret-for-tests"})
    assert seen[-1][0].worker_key is False                    # only a real true counts


# ------------------------------------------------------------------ review of f453bf1
def test_an_invalid_section_refuses_the_launches_it_would_key(test_env, tmp_path):
    """Finding 1: gateway-admin listed without cluster_secret_file used to submit UNKEYED."""
    reg, cfg = _registry(test_env, tmp_path)
    cfg.worker_auth = wa.parse_settings({"groups": ["gateway-admin"], "secret_file": str(tmp_path / "s")})
    assert cfg.worker_auth.error and not cfg.worker_auth.configured
    with pytest.raises(RuntimeError) as e:
        _submit_cmds(reg, cfg, "gateway-admin")
    assert "refused" in str(e.value)
    assert not any("worker_submit.sh" in str(c.args[0]) for c in reg.ssh.exec_remote.call_args_list)
    assert "LLMGW_WORKER_KEY" not in _submit_cmds(reg, cfg, "cs101")[-1][-1]     # unaffected group
    # an unusable group list: every keyable launch is refused; a cohost launch is not keyable
    cfg.worker_auth = wa.parse_settings({"groups": ["bad name"], "secret_file": "/a", "cluster_secret_file": "/b"})
    assert cfg.worker_auth.refuse_all
    with pytest.raises(RuntimeError):
        _submit_cmds(reg, cfg, "cs101")
    grp = dataclasses.replace(cfg.groups["cs101"], placement="cohost")
    assert reg.worker_auth.launch_decision(grp, [cfg.models["glm-5.2"], cfg.models["glm-5.2-mini"]]) == "unkeyed"


def test_only_absent_or_disabled_keeps_legacy_launches():
    for raw in (None, {"enabled": False, "groups": ["gateway-admin"]}, {"enabled": False, "groups": "bad name"}):
        s = wa.parse_settings(raw)
        assert not s.error and not s.refuse_all and s.groups == ()
    for raw, refuse_all in (({"enabled": "no"}, True), ("not a table", True),
                            ({"groups": ["gateway-admin"], "secret_file": "/a", "cluster_secret_file": "rel"}, False)):
        s = wa.parse_settings(raw)
        assert s.error and s.refuse_all is refuse_all, raw


def test_health_reports_an_invalid_section(client, test_env):
    client.app.state.registry.cfg.worker_auth = wa.parse_settings({"groups": ["gateway-admin"]})
    h = client.get("/health").json()["worker_auth"]
    assert h["config_error"] and h["configured"] is False


def test_permissions_are_checked_on_every_use(tmp_path):
    """Finding 2: chmod 0644 after the first load kept serving the cached secret."""
    sf = _secret_file(tmp_path)
    rt = wa.WorkerAuth(wa.WorkerAuthSettings(groups=("g",), secret_file=str(sf), cluster_secret_file="/c"))
    assert rt.key_for("777") == wa.job_key(SECRET, "777")
    sf.chmod(0o644)
    with pytest.raises(RuntimeError):
        rt.key_for("777")
    assert rt.local_fingerprint() is None
    with pytest.raises(RuntimeError):
        rt.launch_env()
    sf.chmod(0o600)
    assert rt.key_for("777") == wa.job_key(SECRET, "777")
    link = tmp_path / "link.secret"
    link.symlink_to(sf)
    with pytest.raises(RuntimeError):
        wa.WorkerAuth(wa.WorkerAuthSettings(secret_file=str(link), cluster_secret_file="/c")).key_for("1")


def test_helper_state_verb(tmp_path):
    assert _helper("state", tmp_path / "absent").stdout.strip() == "ABSENT"
    sf = _secret_file(tmp_path)
    assert _helper("state", sf).stdout.strip() == "FP " + wa.fingerprint(SECRET)
    sf.chmod(0o644)
    assert _helper("state", sf).stdout.startswith("UNREADABLE")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "s").write_text(SECRET)
    locked.chmod(0o000)
    try:
        if os.geteuid() != 0:
            assert _helper("state", locked / "s").stdout.startswith("UNREADABLE")   # never "absent"
    finally:
        locked.chmod(0o700)


@pytest.fixture
def pushenv(tmp_path, monkeypatch):
    """worker-auth push/check against a LOCAL 'cluster': the real remote script runs in bash."""
    from llm_gateway import workerauth_cli as cli
    local = _secret_file(tmp_path, name="local.secret")
    remote = tmp_path / "cluster" / "worker-key.secret"
    cfg = SimpleNamespace(worker_auth=wa.WorkerAuthSettings(secret_file=str(local), cluster_secret_file=str(remote)),
                          cluster_llm_gateway_home=str(REPO), cluster_user="u", cluster_host="head")

    def fake_ssh(_cfg, command, *, stdin=None, timeout=30):
        return subprocess.run(["bash", "-c", command], input=stdin, capture_output=True, text=True, timeout=timeout)
    monkeypatch.setattr(cli, "_cfg", lambda args: cfg)
    monkeypatch.setattr(cli, "_ssh", fake_ssh)
    return SimpleNamespace(cli=cli, cfg=cfg, local=local, remote=remote,
                           args=lambda replace=False: SimpleNamespace(config=None, replace=replace))


def test_push_creates_an_absent_secret(pushenv, capsys):
    p = pushenv
    assert p.cli.cmd_push(None, p.args()) == 0
    assert p.remote.read_text().strip() == SECRET and stat.S_IMODE(p.remote.stat().st_mode) == 0o600
    assert SECRET not in capsys.readouterr().out
    assert p.cli.cmd_check(None, p.args()) == 0
    assert p.cli.cmd_push(None, p.args()) == 0                        # already there: nothing to do


def test_push_never_overwrites_an_unreadable_secret(pushenv, capsys):
    """Finding 3: a different secret whose permissions make the helper refuse it was overwritten."""
    p = pushenv
    p.remote.parent.mkdir()
    p.remote.write_text("o" * 64 + "\n")
    p.remote.chmod(0o644)
    for replace in (False, True):
        assert p.cli.cmd_push(None, p.args(replace=replace)) == 4
        assert p.remote.read_text().strip() == "o" * 64                  # untouched
    assert "NOT WRITTEN" in capsys.readouterr().out


def test_push_replaces_a_different_secret_only_when_asked(pushenv):
    p = pushenv
    p.remote.parent.mkdir()
    p.remote.write_text("o" * 64 + "\n")
    p.remote.chmod(0o600)
    assert p.cli.cmd_push(None, p.args()) == 3 and p.remote.read_text().strip() == "o" * 64
    assert p.cli.cmd_push(None, p.args(replace=True)) == 0 and p.remote.read_text().strip() == SECRET


def test_push_rechecks_the_destination_before_writing(pushenv):
    """The remote script refuses when the destination is no longer in the state the operator
    saw: a file appeared where it expected ABSENT, or a different secret replaced the one shown."""
    p = pushenv
    p.remote.parent.mkdir()
    p.remote.write_text("n" * 64 + "\n")
    p.remote.chmod(0o600)
    for expect in ("ABSENT", wa.fingerprint("o" * 64)):
        script = (p.cli._PUSH_SCRIPT.replace("__P__", str(p.remote)).replace("__H__", str(KEYHELPER))
                  .replace("__E__", expect))
        r = subprocess.run(["bash", "-c", script], input=SECRET + "\n", capture_output=True, text=True, timeout=30)
        assert r.returncode == 12 and "written" not in r.stdout, (expect, r.stdout)
        assert p.remote.read_text().strip() == "n" * 64
    assert not list(p.remote.parent.glob("*.new.*"))                     # temporary files cleaned up


def test_push_refuses_when_the_cluster_cannot_be_asked(pushenv, monkeypatch):
    p = pushenv
    monkeypatch.setattr(p.cli, "_ssh", lambda *a, **k: SimpleNamespace(returncode=255, stdout="", stderr="no route"))
    assert p.cli.cmd_push(None, p.args(replace=True)) == 4 and not p.remote.exists()


def test_a_fifo_secret_is_refused_promptly(tmp_path):
    """Review of 270addb: open() came before the regular-file check, so a FIFO in place of the
    secret blocked `state` and `fingerprint` (and would stall a launch's setup)."""
    fifo = tmp_path / "fifo.secret"
    os.mkfifo(fifo, 0o600)
    for verb in ("state", "fingerprint"):
        t0 = time.monotonic()
        p = _helper(verb, fifo)                                   # 20 s timeout in _helper
        assert time.monotonic() - t0 < 5
        assert ("UNREADABLE" in p.stdout or p.returncode == 2) and "not a regular file" in p.stdout + p.stderr
    kd = _keydir(tmp_path)
    p = _helper("derive", fifo, "12345", kd)
    assert p.returncode == 2 and not (kd / "key").exists()
    rt = wa.WorkerAuth(wa.WorkerAuthSettings(secret_file=str(fifo), cluster_secret_file="/c"))
    t0 = time.monotonic()
    with pytest.raises(RuntimeError):
        rt.key_for("1")
    assert time.monotonic() - t0 < 5


@pytest.mark.parametrize("header", ["Authorization", "x-api-key", "api-key", "proxy-authorization",
                                    "AUTHORIZATION", "X-Api-Key", "Api-Key", "Proxy-Authorization"])
def test_no_client_credential_header_reaches_a_keyed_worker(test_env, tmp_path, header):
    """Activation runbook, stage 4: a successful request proves only that the worker got VALID
    authentication, not that the client's credential was withheld. Every header the gateway or
    a proxy treats as a credential is stripped for a keyed worker, whatever its case; synthetic
    credentials only."""
    reg, _cfg = _registry(test_env, tmp_path)
    synthetic = "synthetic-client-credential-" + header.lower()
    out = _upstream_headers({header: synthetic, "Content-Type": "application/json"},
                            SimpleNamespace(worker=_worker(worker_key=True)), reg)
    assert synthetic not in json.dumps(out)
    assert out["Authorization"] == f"Bearer {wa.job_key(SECRET, '90002')}"
    assert [k for k in out if k.lower() in ("authorization", "x-api-key", "api-key", "proxy-authorization")] \
        == ["Authorization"]
