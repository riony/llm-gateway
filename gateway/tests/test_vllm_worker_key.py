"""v0.5.4: per-job worker keys for gateway-launched vLLM text workers.

vLLM's own --api-key guards only /v1, /v2, /inference and /cohere (vllm-v0.31.0,
GUARDED_PREFIX); /invocations, /tokenize, /pause, /collective_rpc and the rest stay open. A
keyed vLLM job therefore puts pbs/_backends/vllm_auth/llmgw_vllm_auth.py in front of every
route through vLLM's own --middleware option.

  MIDDLEWARE  every HTTP request and websocket needs exactly one "Bearer <key>"; only
              GET/HEAD /health and /metrics are open; lifespan passes; no or a short key
              stops the server; the same through Starlette's add_middleware(cls) (vLLM's call)
  SHIM        the launcher's shim refuses without the key, appends --middleware in memory,
              and puts the middleware's directory on the path of the server AND of the
              processes it spawns; the key never appears in the argv
  LAUNCH      vllm_launch_server: UNKEYED launches are byte-identical to v0.5.3; keyed: the
              middleware directory bound read-only, the shim, log redacted, $! is the server;
              an unusable middleware directory refuses the launch
  READINESS   vllm_wait_server_ready (extracted, run by bash against real local servers):
              ready only when /v1/models AND /version refuse an anonymous request, the port
              is the job's own, and the key is accepted; a server with vLLM's own /v1-only
              key is NOT ready and never receives the key; no key file: unchanged
  WORKER      worker.pbs derives a key for vllm (not for other backends), accepts it in the
              identity block, and watches the listener through the backend-neutral name
  GATEWAY     keyable: one SGLang model, or one vLLM text model; never a vLLM media model,
              vllm_omni or a cohost job; a keyed vLLM launch carries the secret path
"""
import asyncio
import ast
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_gateway import workerauth as wa
from test_b2a_worker_auth import KEY, SECRET, _registry, _run_block, _secret_file, _submit_cmds
from test_rbac import test_env  # noqa: F401 (fixture)
from test_v040_worker_key import Server, _function

REPO = Path(__file__).resolve().parents[2]
BACKENDS = REPO / "pbs" / "_backends"
AUTH_DIR = BACKENDS / "vllm_auth"
VLLM_SH = (BACKENDS / "vllm.sh").read_text()
SGLANG_SH = (BACKENDS / "sglang.sh").read_text()
WORKER_PBS = (REPO / "pbs" / "worker.pbs").read_text()

sys.path.insert(0, str(AUTH_DIR))
import llmgw_vllm_auth as va  # noqa: E402


# ================================================================= MIDDLEWARE
def _mw(monkeypatch, key=KEY):
    monkeypatch.setenv("LLMGW_WORKER_KEY", key)
    calls = []

    async def app(scope, receive, send):
        calls.append(scope)
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"inner"})
    return va.WorkerKeyMiddleware(app), calls


def _call(mw, kind="http", path="/v1/models", method="GET", headers=()):
    scope = {"type": kind, "path": path, "headers": [(k.encode(), v.encode()) for k, v in headers]}
    if kind == "http":
        scope["method"] = method
    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(msg):
        sent.append(msg)
    asyncio.run(mw(scope, receive, send))
    return sent


def _status(sent):
    return next((m.get("status") for m in sent if m["type"] == "http.response.start"), None)


def test_the_middleware_needs_a_real_key(monkeypatch):
    for bad in ("", "short", " " + KEY, KEY + "\n"):
        monkeypatch.setenv("LLMGW_WORKER_KEY", bad)
        with pytest.raises(RuntimeError, match="refusing to start without the worker key"):
            va.WorkerKeyMiddleware(None)
    monkeypatch.delenv("LLMGW_WORKER_KEY")
    with pytest.raises(RuntimeError):
        va.WorkerKeyMiddleware(None)


ROUTES = ["/v1/models", "/v1/chat/completions", "/version", "/invocations", "/tokenize", "/detokenize",
          "/pause", "/resume", "/sleep", "/wake_up", "/collective_rpc", "/update_weights",
          "/reset_prefix_cache", "/server_info", "/classify", "/abort_requests", "/load", "/scale_elastic_ep",
          "/health/", "/Health", "//health", "/metricsx", "/nonexistent"]


@pytest.mark.parametrize("path", ROUTES)
def test_every_route_needs_the_key(monkeypatch, path):
    mw, calls = _mw(monkeypatch)
    for method in ("GET", "POST", "OPTIONS", "PUT", "DELETE"):
        for headers in ((), (("authorization", "Bearer wrong-key-0123456789"),),
                        (("authorization", f"Basic {KEY}"),), (("authorization", f"Bearer  {KEY}"),),
                        (("authorization", f"Bearer {KEY}"), ("authorization", f"Bearer {KEY}")),
                        (("x-api-key", KEY),)):
            sent = _call(mw, path=path, method=method, headers=headers)
            assert _status(sent) == 401, (path, method, headers)
            assert json.loads(sent[1]["body"]) == {"error": "Unauthorized"}
    assert calls == []
    for scheme in ("Bearer", "bearer", "BEARER"):
        assert _status(_call(mw, path=path, method="POST", headers=(("Authorization", f"{scheme} {KEY}"),))) == 200
    assert len(calls) == 3


def test_only_get_health_and_metrics_are_open(monkeypatch):
    mw, calls = _mw(monkeypatch)
    for path in ("/health", "/metrics", "/metrics/"):
        for method in ("GET", "HEAD"):
            assert _status(_call(mw, path=path, method=method)) == 200
        for method in ("POST", "PUT", "DELETE", "OPTIONS"):
            assert _status(_call(mw, path=path, method=method)) == 401
    assert len(calls) == 6


def test_websockets_need_the_key_and_lifespan_passes(monkeypatch):
    mw, calls = _mw(monkeypatch)
    for path in ("/v1/realtime", "/health"):
        assert _call(mw, kind="websocket", path=path) == [{"type": "websocket.close", "code": 1008}]
    assert calls == []
    _call(mw, kind="websocket", path="/v1/realtime", headers=(("authorization", f"Bearer {KEY}"),))
    _call(mw, kind="lifespan", path="")
    assert [c["type"] for c in calls] == ["websocket", "lifespan"]


def test_through_starlette_as_vllm_adds_it(monkeypatch):
    """vLLM's init_entrypoints_middleware: app.add_middleware(imported) -- the class alone."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    monkeypatch.setenv("LLMGW_WORKER_KEY", KEY)
    app = FastAPI()
    for path in ("/health", "/metrics", "/version", "/v1/models", "/invocations"):
        app.add_api_route(path, (lambda: {"ok": True}), methods=["GET", "POST"])
    app.add_middleware(va.WorkerKeyMiddleware)
    with TestClient(app) as c:                                       # lifespan runs through it
        assert c.get("/health").status_code == 200 and c.get("/metrics").status_code == 200
        for path in ("/version", "/v1/models", "/invocations", "/docs", "/openapi.json"):
            assert c.get(path).status_code == 401, path
            assert c.post(path, headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.post("/invocations", headers={"Authorization": f"Bearer {KEY}"}).json() == {"ok": True}


# ======================================================================= SHIM
def _shim(auth_dir: Path) -> str:
    start = VLLM_SH.index("_LLMGW_VLLM_SHIM='") + len("_LLMGW_VLLM_SHIM='")
    src = VLLM_SH[start:VLLM_SH.index("'\n", start)]
    assert src.count('"/opt/llmgw-vllm-auth"') == 1
    return src.replace('"/opt/llmgw-vllm-auth"', repr(str(auth_dir)))


def _fake_vllm(tmp_path):
    root = tmp_path / "site"
    pkg = root / "vllm" / "entrypoints" / "openai"
    pkg.mkdir(parents=True)
    for d in (root / "vllm", root / "vllm" / "entrypoints", pkg):
        (d / "__init__.py").write_text("")
    out = tmp_path / "out.json"
    # what vLLM does: parse argv, import each --middleware in the server AND in spawned
    # API-server processes (a fresh interpreter that inherits only the environment)
    (pkg / "api_server.py").write_text(
        "import importlib, json, os, subprocess, sys\n"
        "argv = sys.argv\n"
        "mw = argv[argv.index('--middleware') + 1]\n"
        "mod, cls = mw.rsplit('.', 1)\n"
        "getattr(importlib.import_module(mod), cls)\n"
        "child = subprocess.run([sys.executable, '-c', 'import importlib; importlib.import_module(%r)' % mod])\n"
        "cmdline = open('/proc/self/cmdline', 'rb').read().replace(b'\\0', b' ').decode()\n"
        f"json.dump({{'argv': argv, 'cmdline': cmdline, 'child_rc': child.returncode,"
        f" 'pythonpath': os.environ.get('PYTHONPATH')}}, open({str(out)!r}, 'w'))\n")
    return root, out


def test_the_shim_adds_the_middleware_for_every_api_server_process(tmp_path):
    root, out = _fake_vllm(tmp_path)
    env = dict(os.environ, PYTHONPATH=str(root), LLMGW_WORKER_KEY=KEY)
    p = subprocess.run([sys.executable, "-c", _shim(AUTH_DIR), "--model", "/w", "--port", "30001"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    o = json.loads(out.read_text())
    assert o["argv"][1:] == ["--model", "/w", "--port", "30001", "--middleware", "llmgw_vllm_auth.WorkerKeyMiddleware"]
    assert KEY not in o["cmdline"] and KEY not in " ".join(o["argv"])
    assert o["child_rc"] == 0                                         # a spawned process imports it too
    assert o["pythonpath"].split(os.pathsep) == [str(AUTH_DIR), str(root)]


def test_the_shim_refuses_without_the_key_or_the_middleware(tmp_path):
    root, out = _fake_vllm(tmp_path)
    env = dict(os.environ, PYTHONPATH=str(root))
    env.pop("LLMGW_WORKER_KEY", None)
    p = subprocess.run([sys.executable, "-c", _shim(AUTH_DIR), "--port", "1"], env=env, capture_output=True,
                       text=True, timeout=60)
    assert p.returncode != 0 and "refusing to start without the worker key" in p.stderr
    env["LLMGW_WORKER_KEY"] = KEY
    p = subprocess.run([sys.executable, "-c", _shim(tmp_path / "not-bound"), "--port", "1"], env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode != 0 and "llmgw_vllm_auth" in p.stderr
    assert not out.exists()                                           # vLLM never started


# ===================================================================== LAUNCH
FAKE_SERVER = r'''#!/bin/bash
echo "$$" > "$PIDFILE"
python3 -c 'import json, sys; print("ARGV=" + json.dumps(sys.argv[1:]))' "$@"
echo "non-default args: api_key='${APPTAINERENV_LLMGW_WORKER_KEY:-none}' and ${APPTAINERENV_LLMGW_WORKER_KEY:-none}"
sleep 0.3
'''


def _launch(tmp_path, vllm_sh: Path, env_extra):
    hpc_env = tmp_path / "hpc_env.sh"
    hpc_env.write_text('IB_HCA=mlx5_0\nMPI_IFACE=lo\nAPPTAINER_BINDS=""\n')
    log = tmp_path / "vllm.log"
    fake = tmp_path / "fake.sh"
    fake.write_text(FAKE_SERVER)
    fake.chmod(0o755)
    script = (f'source "{vllm_sh}"\n'
              f'_vllm_apptainer_cmd() {{ echo {fake} --cleanenv; }}\n'
              'vllm_launch_server >"$TMPOUT.log" || exit 3\necho "VLLM_PID=$VLLM_PID" > "$TMPOUT"\nwait\nsleep 0.3\n')
    user = f"llmgw-vllmkey-test-{os.getpid()}"
    env = {"PATH": "/usr/bin:/bin", "USER": user, "HOME": str(tmp_path), "HPC_ENV": str(hpc_env),
           "VLLM_LOG": str(log), "VLLM_HOST_IP": "127.0.0.1", "HEAD_IP": "127.0.0.1", "PORT": "30000", "TP": "4", "PP": "1",
           "MAX_LEN": "4096", "GPU_MEM_UTIL": "0.9", "WEIGHTS_DIR": "/w", "SERVED_NAME": "m",
           "VLLM_SIF": "/v.sif", "NNODES": "1", "PIDFILE": str(tmp_path / "server.pid"),
           "TMPOUT": str(tmp_path / "launch.out"), **env_extra}
    try:
        r = subprocess.run(["/bin/bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)
    finally:
        shutil.rmtree(f"/tmp/llm-gateway-cache-{user}", ignore_errors=True)
    return r, (log.read_text() if log.exists() else ""), tmp_path / "launch.out"


MEDIUM = {"ENFORCE_EAGER": "0", "LINEAR_BACKEND": "auto", "ENABLE_AUTO_TOOL_CHOICE": "true",
          "TOOL_CALL_PARSER": "deepseek_v41", "REASONING_PARSER": "deepseek_v41", "TEMPERATURE_DEFAULT": "1.0",
          "TOP_P_DEFAULT": "0.95",
          "CUSTOM_ARGS": "--tokenizer-mode deepseek_v41 --language-model-only "
                         "--engram-config '{\"cpu_offload\":true}'"}


@pytest.mark.parametrize("env_extra", [
    {},
    MEDIUM,
    {"ENABLE_KV_OFFLOAD": "true", "KV_OFFLOAD_SIZE_GB": "100", "KV_CACHE_DTYPE": "fp8", "MAX_NUM_SEQS": "8",
     "ENABLE_PREFIX_CACHING": "true", "MOE_BACKEND": "triton", "ENABLE_THINKING_DEFAULT": "true"},
    {"PP": "2", "NNODES": "2"},
])
def test_unkeyed_launch_is_byte_identical_to_v053(tmp_path, env_extra):
    old = tmp_path / "old_vllm.sh"
    old.write_text(subprocess.run(["git", "-C", str(REPO), "show", "v0.5.3:pbs/_backends/vllm.sh"],
                                  capture_output=True, text=True, check=True).stdout)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    r1, new_log, _ = _launch(tmp_path / "a", BACKENDS / "vllm.sh", env_extra)
    r2, old_log, _ = _launch(tmp_path / "b", old, env_extra)
    assert r1.returncode == 0 and r2.returncode == 0, r1.stderr + r2.stderr
    new_log = new_log.replace(str(tmp_path / "a"), "T")
    old_log = old_log.replace(str(tmp_path / "b"), "T")
    assert new_log == old_log and "--middleware" not in new_log
    assert '"python3", "-m", "vllm.entrypoints.openai.api_server"' in new_log


def test_keyed_launch_binds_the_middleware_runs_the_shim_and_redacts(tmp_path):
    r, log, out = _launch(tmp_path, BACKENDS / "vllm.sh", {**MEDIUM, "APPTAINERENV_LLMGW_WORKER_KEY": KEY})
    assert r.returncode == 0, r.stderr
    assert KEY not in log and "api_key='[redacted]'" in log and "and [redacted]" in log
    args = json.loads(next(x for x in log.splitlines() if x.startswith("ARGV="))[5:])
    sif = args.index("/v.sif")
    assert args[sif - 2:sif] == ["--bind", f"{AUTH_DIR}:/opt/llmgw-vllm-auth:ro"]
    assert args[sif + 1] == "python3" and args[sif + 2] == "-c" and "llmgw_vllm_auth" in args[sif + 3]
    assert args[sif + 4:sif + 6] == ["--model", "/w"] and args[-2:] == ["--port", "30000"]
    assert "worker key: ON" in Path(f"{out}.log").read_text()
    server_pid = (tmp_path / "server.pid").read_text().strip()
    assert out.read_text().strip() == f"VLLM_PID={server_pid}"        # $! is the server, not the filter


def test_keyed_launch_refuses_an_unusable_middleware_directory(tmp_path):
    odd = tmp_path / "x:y"
    shutil.copytree(BACKENDS, odd)
    r, log, out = _launch(tmp_path, odd / "vllm.sh", {"APPTAINERENV_LLMGW_WORKER_KEY": KEY})
    assert r.returncode == 3 and "unusable middleware directory" in r.stderr + r.stdout
    assert not out.exists() and not (tmp_path / "server.pid").exists()


# ================================================================== READINESS
def _ready_check(tmp_path, port, job_pid, hdr_text=None, timeout=4):
    script = tmp_path / "ready.sh"
    script.write_text("set -u\n" + _function(VLLM_SH, "_vllm_log") + "\n"
                      + _function(VLLM_SH, "vllm_listener_is_ours") + "\n"
                      + _function(VLLM_SH, "vllm_wait_server_ready") + "\nvllm_wait_server_ready\n")
    env = dict(os.environ, HEAD_IP="127.0.0.1", PORT=str(port), READY_TIMEOUT_S=str(timeout),
               VLLM_LOG=str(tmp_path / "vllm.log"), VLLM_PID=str(job_pid), _LLMGW_BACKEND_HERE=str(BACKENDS))
    if hdr_text is not None:
        hdr = tmp_path / "w.hdr"
        hdr.write_text(hdr_text)
        hdr.chmod(0o600)
        env["LLMGW_WORKER_HDR_FILE"] = str(hdr)
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=60)


def test_readiness_needs_the_key_on_every_route_and_the_jobs_own_port(tmp_path):
    K = "K1"
    hdr = f"Authorization: Bearer {K}\n"
    strict = Server(tmp_path, "strict", "enforce", key=K)              # llmgw_vllm_auth in front
    v1only = Server(tmp_path, "v1only", "v1only", key=K)               # vLLM's own key alone
    squat = Server(tmp_path, "squat", "enforce", key="SOMEONE-ELSES")
    job = subprocess.Popen(["sleep", "60"])
    try:
        r = _ready_check(tmp_path, strict.port, strict.pid, hdr)
        assert r.returncode == 0 and "worker key enforced on every route" in r.stdout, r.stdout + r.stderr
        assert f"Bearer {K}" in strict.auth_headers()
        r = _ready_check(tmp_path, v1only.port, v1only.pid, hdr)       # its own process, its own port
        assert r.returncode == 1 and "did not become ready" in r.stdout
        assert f"Bearer {K}" not in v1only.auth_headers()             # the key never reached it
        r = _ready_check(tmp_path, squat.port, job.pid, hdr)
        assert r.returncode == 1 and "not held by this job's server" in r.stderr
        assert f"Bearer {K}" not in squat.auth_headers()
        open_ = Server(tmp_path, "open", "open")
        try:
            r = _ready_check(tmp_path, open_.port, job.pid)            # no key file: unchanged
            assert r.returncode == 0 and "worker key" not in r.stdout
        finally:
            open_.close()
    finally:
        job.kill(); strict.close(); v1only.close(); squat.close()


# ===================================================================== WORKER
def test_worker_derives_a_key_for_vllm_only_among_the_others(tmp_path):
    sf = _secret_file(tmp_path)
    r = _run_block(tmp_path, BACKEND="vllm", LLMGW_WORKER_KEY_SECRET_FILE=sf,
                   LLMGW_WORKER_KEY_FP=wa.fingerprint(SECRET))
    assert r.returncode == 0 and "[worker-key] ON" in r.stdout, r.stderr
    vals = dict(x.split("=", 1) for x in r.stdout.strip().splitlines()[-1].split())
    try:
        assert Path(vals["KEYFILE"]).read_text().strip() == wa.job_key(SECRET, "54321")
    finally:
        shutil.rmtree(vals["DIR"], ignore_errors=True)
    for backend in ("vllm_omni", "meralion_asr", "comfyui", "trtllm"):
        r = _run_block(tmp_path, BACKEND=backend, LLMGW_WORKER_KEY_SECRET_FILE=sf)
        assert r.returncode == 0 and "not supported" in r.stdout and "KEYFILE= " in r.stdout, backend


def test_worker_accepts_a_vllm_key_and_watches_the_listener_by_the_neutral_name():
    boot = WORKER_PBS[WORKER_PBS.index("# ============================ Boot"):]
    assert 'sglang|vllm) ;;' in boot
    assert "vllm_listener_is_ours >/dev/null 2>&1" in boot and "sglang_listener_is_ours" not in boot
    assert 'vllm_listener_is_ours()   { sglang_listener_is_ours "$@"; }' in SGLANG_SH
    assert "vllm_listener_is_ours() {" in VLLM_SH


def test_node_side_python_is_36_compatible():
    for f in (BACKENDS / "llmgw_listener.py", AUTH_DIR / "llmgw_vllm_auth.py"):
        ast.parse(f.read_text(), feature_version=(3, 6))
    assert sorted(p.name for p in AUTH_DIR.iterdir() if p.name != "__pycache__") == ["llmgw_vllm_auth.py"]


# ==================================================================== GATEWAY
def _spec(backend, model_type="text"):
    return SimpleNamespace(backend_name=backend, model_type=model_type)


def test_keyable():
    assert wa.WorkerAuth.keyable([_spec("sglang")]) and wa.WorkerAuth.keyable([_spec("vllm")])
    assert wa.WorkerAuth.keyable([_spec("VLLM")])
    for specs in ([_spec("vllm", "image_gen")], [_spec("vllm", "video_gen")], [_spec("vllm", "audio_asr")],
                  [_spec("vllm", "image_gen_native")], [_spec("vllm_omni")], [_spec("meralion_asr")],
                  [_spec("comfyui")], [_spec("vllm"), _spec("vllm")], []):
        assert not wa.WorkerAuth.keyable(specs), specs


def test_a_keyed_vllm_launch_carries_the_secret_path(test_env, tmp_path):
    reg, cfg = _registry(test_env, tmp_path)
    cfg.models["glm-5.2"] = dataclasses.replace(cfg.models["glm-5.2"], backend_name="vllm")
    submit = _submit_cmds(reg, cfg, "gateway-admin")[-1][-1]
    assert "LLMGW_WORKER_KEY_SECRET_FILE=/nfs/wk.secret" in submit and reg.worker_auth.keyed_launches == 1
    cfg.models["glm-5.2"] = dataclasses.replace(cfg.models["glm-5.2"], model_type="image_gen")
    assert "LLMGW_WORKER_KEY" not in _submit_cmds(reg, cfg, "gateway-admin")[-1][-1]
    assert "LLMGW_WORKER_KEY" not in _submit_cmds(reg, cfg, "cs101")[-1][-1]
