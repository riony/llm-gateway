"""v0.4.0 per-job worker key and its listener (reviews of 725fbdc and f2cc64f).

An identity worker's SGLang enforces HMAC(group registration secret, claim). The key is
only ever sent to a listener PROVEN to be the job's own server, and the proof is made
where it can be made -- on the node, by the job, from the kernel's socket tables -- before
the key is sent. The gateway sends no credential to check a listener.

  SHIM       the launcher's shim appends --api-key from the environment: in SGLang's argv in
             memory, never /proc/<pid>/cmdline, gone from the environment before children
  READINESS  sglang_wait_server_ready + sglang_listener_is_ours (extracted from
             pbs/_backends/sglang.sh, run by bash against real local HTTP servers): ready
             only when the port's listening socket is held by the job's own process tree
             AND it enforces this key; a squatter -- presence-only, or enforcing its own key
             -- is refused and NEVER receives the key; without a key file: unchanged
  PROBE      the gateway's listener check sends no credential at all (401 expected)
  PROXY      identity worker: every client credential header (Authorization, x-api-key)
             is replaced by the worker key; any other worker: headers exactly as before
  REGISTER   worker.pbs AND worker_multi.pbs (course-101's launcher) self_register: the
             registration secret reaches curl through a 0600 header file, never its argv
             nor worker_multi's xtrace log, rewritten from the CURRENT secret every time;
             real curl delivers exactly the old request to a local server
  SPLIT      identity groups are never admitted or launched as the 2 x 4 split
"""
import asyncio
import hashlib
import hmac
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_gateway import identity as ident
from llm_gateway.proxy import _upstream_headers
from test_v040_identity import _ready, _run, _submitted

REPO = Path(__file__).resolve().parents[2]
BACKENDS = REPO / "pbs" / "_backends"            # v0.5.4: llmgw_listener.py lives here
SGLANG_SH = (REPO / "pbs" / "_backends" / "sglang.sh").read_text()
WORKER_PBS = (REPO / "pbs" / "worker.pbs").read_text()
WORKER_MULTI = (REPO / "pbs" / "worker_multi.pbs").read_text()


def _shim() -> str:
    m = re.search(r"_LLMGW_SGLANG_SHIM='(.*?)'\n", SGLANG_SH, re.S)
    assert m, "shim not found in sglang.sh"
    return m.group(1)


def _function(src: str, name: str) -> str:
    start = src.index(f"{name}() {{")
    line_end = src.index("\n", start)
    if src[start:line_end].rstrip().endswith("}"):          # one-line function
        return src[start:line_end + 1]
    end = src.index("\n}\n", start)
    return src[start:end + 3]


# ======================================================================= SHIM
def test_the_shim_passes_the_key_in_memory_only(tmp_path):
    pkg = tmp_path / "sglang"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "launch_server.py").write_text(
        "import json, os, sys\n"
        "cmdline = open('/proc/self/cmdline', 'rb').read().replace(b'\\0', b' ').decode()\n"
        "child = os.popen('env').read()\n"
        f"json.dump({{'argv': sys.argv, 'cmdline': cmdline, 'env_key': 'LLMGW_WORKER_KEY' in os.environ,"
        f" 'child_env_has_key': 'LLMGW_WORKER_KEY' in child}}, open({str(tmp_path / 'out.json')!r}, 'w'))\n")
    env = dict(os.environ, PYTHONPATH=str(tmp_path), LLMGW_WORKER_KEY="k3y-only-in-env")
    p = subprocess.run([sys.executable, "-c", _shim(), "--model-path", "/w", "--port", "30001"],
                       env=env, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["argv"][1:] == ["--model-path", "/w", "--port", "30001", "--api-key", "k3y-only-in-env"]
    assert "k3y-only-in-env" not in out["cmdline"]                   # what other users on the node see
    assert out["env_key"] is False and out["child_env_has_key"] is False
    env.pop("LLMGW_WORKER_KEY")
    p = subprocess.run([sys.executable, "-c", _shim(), "--port", "1"], env=env, capture_output=True, text=True,
                       timeout=30)
    assert p.returncode != 0 and "refusing to start without the worker key" in p.stderr


# ================================================================== READINESS
SERVER = r'''
import http.server, json, sys
mode, key, rec, portfile, served = sys.argv[1:6]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        auth = self.headers.get("Authorization")
        with open(rec, "a") as fh:
            fh.write(json.dumps(auth) + "\n")
        ok = (mode == "open" or (mode == "presence" and bool(auth))
              or (mode == "enforce" and auth == "Bearer " + key)
              # v0.5.4: vLLM's own --api-key (only /v1-style paths are guarded)
              or (mode == "v1only" and (not self.path.startswith("/v1") or auth == "Bearer " + key)))
        body = json.dumps({"data": [{"id": served}]} if ok else {"error": "Unauthorized"}).encode()
        self.send_response(200 if ok else 401)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
open(portfile, "w").write(str(srv.server_address[1]))
srv.serve_forever()
'''


class Server:
    """A real HTTP server in its OWN process (so a job's process tree can hold it, or not)."""
    def __init__(self, tmp, name, mode, key="", served="qwen3-4b"):
        self.rec, portfile = tmp / f"{name}.rec", tmp / f"{name}.port"
        script = tmp / "srv.py"
        script.write_text(SERVER)
        self.p = subprocess.Popen([sys.executable, str(script), mode, key, str(self.rec), str(portfile), served])
        for _ in range(100):
            if portfile.exists() and portfile.read_text():
                break
            time.sleep(0.05)
        self.port = int(portfile.read_text())
        self.pid = self.p.pid

    def auth_headers(self):
        return [json.loads(x) for x in self.rec.read_text().splitlines()] if self.rec.exists() else []

    def close(self):
        self.p.kill()
        self.p.wait()


def _ready_check(tmp_path, port, job_pid, hdr_text=None, timeout=4):
    script = tmp_path / "ready.sh"
    script.write_text("set -u\n" + _function(SGLANG_SH, "_sglang_log") + "\n"
                      + _function(SGLANG_SH, "sglang_listener_is_ours") + "\n"
                      + _function(SGLANG_SH, "sglang_wait_server_ready") + "\nsglang_wait_server_ready\n")
    env = dict(os.environ, HEAD_IP="127.0.0.1", PORT=str(port), READY_TIMEOUT_S=str(timeout),
               VLLM_LOG=str(tmp_path / "vllm.log"), VLLM_PID=str(job_pid), _LLMGW_BACKEND_HERE=str(BACKENDS))
    if hdr_text is not None:
        hdr = tmp_path / "w.hdr"
        hdr.write_text(hdr_text)
        hdr.chmod(0o600)
        env["LLMGW_WORKER_HDR_FILE"] = str(hdr)
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=60)


def test_readiness_sends_the_key_only_to_the_jobs_own_server(tmp_path):
    K = "K1"
    good = Server(tmp_path, "good", "enforce", key=K)                # the job's own server
    presence = Server(tmp_path, "presence", "presence")             # squatter: any header
    other = Server(tmp_path, "other", "enforce", key="SOMEONE-ELSES")
    job = subprocess.Popen(["sleep", "60"])                         # a job that does NOT hold those ports
    hdr = f"Authorization: Bearer {K}\n"
    try:
        r = _ready_check(tmp_path, good.port, good.pid, hdr)
        assert r.returncode == 0 and "worker key enforced" in r.stdout, r.stdout + r.stderr
        assert f"Bearer {K}" in good.auth_headers()
        for squat in (presence, other):
            r = _ready_check(tmp_path, squat.port, job.pid, hdr)
            assert r.returncode == 1 and "did not become ready" in r.stdout
            assert "not held by this job's server" in r.stderr
            assert f"Bearer {K}" not in squat.auth_headers()          # the key never reached it
        open_ = Server(tmp_path, "open", "open")
        try:
            r = _ready_check(tmp_path, open_.port, job.pid)            # no key file: the v0.3.66 path
            assert r.returncode == 0 and "worker key" not in r.stdout
        finally:
            open_.close()
    finally:
        job.kill(); good.close(); presence.close(); other.close()


def test_the_listener_check_needs_a_listener(tmp_path):
    job = subprocess.Popen(["sleep", "60"])
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    try:
        p = subprocess.run(["bash", "-c", _function(SGLANG_SH, "sglang_listener_is_ours") + "\nsglang_listener_is_ours"],
                           env=dict(os.environ, PORT=str(free), VLLM_PID=str(job.pid),
                                    _LLMGW_BACKEND_HERE=str(BACKENDS)),
                           capture_output=True, text=True, timeout=30)
        assert p.returncode != 0 and "nothing listens" in p.stderr
    finally:
        job.kill()


# ====================================================================== PROBE
def test_the_gateway_listener_check_sends_no_credential(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    enforcing = Server(tmp_path, "e", "enforce", key="whatever")
    open_ = Server(tmp_path, "o", "open")
    try:
        for srv, want in ((enforcing, None), (open_, "without a key")):
            reg.ssh.open_forward = AsyncMock()
            reg.ssh.cancel_forward = AsyncMock()
            reg._pick_local_port = lambda p=srv.port: p
            got = _run(reg._probe_worker_enforces_key(_ready()))
            assert (got is None) if want is None else (want in got), got
            assert srv.auth_headers() == [None]                     # not even a wrong key
            reg.ssh.cancel_forward.assert_awaited()
    finally:
        enforcing.close(); open_.close()


# ====================================================================== PROXY
def test_the_proxy_sends_the_worker_key_never_a_client_credential(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    reg._identities[rec.jobid_short] = rec
    client = {"Authorization": "Bearer lgw_client_token", "x-api-key": "lgw_client_xkey", "API-Key": "x",
              "Content-Type": "application/json", "Host": "x"}
    h = _upstream_headers(client, SimpleNamespace(worker=_ready()), reg)
    assert h == {"Content-Type": "application/json", "Authorization": f"Bearer {reg._worker_key_for(rec)}"}
    admin = SimpleNamespace(worker=_ready(group="gateway-admin", jid="5.PBS_SERVER"))
    admin.worker.reg_file = "5.json"
    assert _upstream_headers(client, admin, reg) == {"Authorization": "Bearer lgw_client_token",
                                                     "x-api-key": "lgw_client_xkey", "API-Key": "x",
                                                     "Content-Type": "application/json"}      # unchanged
    unknown = SimpleNamespace(worker=_ready(jid="91099.PBS_SERVER"))      # identity worker, no record here
    assert set(_upstream_headers(client, unknown, reg)) == {"Content-Type"}


# =================================================================== REGISTER
def test_the_registration_secret_never_reaches_curls_argv(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("SYNTHETIC_GROUP_REGISTRATION_SECRET\n")
    secret.chmod(0o600)
    reg_file = tmp_path / "reg.json"
    reg_file.write_text("{}")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    out = tmp_path / "curl.json"
    curl = fakebin / "curl"
    curl.write_text("#!" + sys.executable + "\nimport json, os, sys, stat\n"
                    "hdr = [a[1:] for a in sys.argv if a.startswith('@') and not a.endswith('.json')][0]\n"
                    f"json.dump({{'cmdline': open('/proc/self/cmdline','rb').read().decode(errors='replace'),"
                    f" 'hdr': open(hdr).read(), 'mode': stat.S_IMODE(os.stat(hdr).st_mode)}}, open({str(out)!r}, 'w'))\n")
    curl.chmod(0o755)
    fns = (_function(WORKER_PBS, "_reg_header_file") + _function(WORKER_PBS, "_reg_note")
           + _function(WORKER_PBS, "_reg_int") + _function(WORKER_PBS, "self_register"))
    p = subprocess.run(["bash", "-c", "set -u\n" + fns + "\nself_register\n"], capture_output=True, text=True,
                       timeout=30, env=dict(os.environ, PATH=f"{fakebin}:/usr/bin:/bin", TMPDIR=str(tmp_path),
                                            LLMGW_REG_URL="https://gw.invalid/v1/workers/register",
                                            LLMGW_REG_SECRET_FILE=str(secret), REG_FILE=str(reg_file),
                                            VLLM_LOG=str(tmp_path / "log")))
    assert p.returncode == 0, p.stderr
    got = json.loads(out.read_text())
    assert "SYNTHETIC_GROUP_REGISTRATION_SECRET" not in got["cmdline"]
    assert got["hdr"] == "Authorization: Bearer SYNTHETIC_GROUP_REGISTRATION_SECRET\n" and got["mode"] == 0o600



def test_each_registration_sends_the_current_secret(tmp_path):
    """Review of fb36069, finding 5: the header is rewritten from the secret file before
    every registration (a rotation takes effect at the next heartbeat, one 0600 file
    reused); an emptied or unreadable secret skips the registration, never resends a
    stale one."""
    secret = tmp_path / "secret"
    secret.write_text("SYNTHETIC_OLD\n")
    secret.chmod(0o600)
    reg_file = tmp_path / "reg.json"
    reg_file.write_text("{}")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    out = tmp_path / "sent"
    curl = fakebin / "curl"
    curl.write_text("#!" + sys.executable + "\nimport os, stat, sys\n"
                    "hdr = [a[1:] for a in sys.argv if a.startswith('@') and not a.endswith('.json')][0]\n"
                    f"open({str(out)!r}, 'a').write(hdr + ' ' + oct(stat.S_IMODE(os.stat(hdr).st_mode)) + ' '"
                    " + open(hdr).read())\n")
    curl.chmod(0o755)
    fns = (_function(WORKER_PBS, "_reg_header_file") + _function(WORKER_PBS, "_reg_note")
           + _function(WORKER_PBS, "_reg_int") + _function(WORKER_PBS, "self_register"))
    script = ("set -u\n" + fns + "\nself_register\n"
              'printf "SYNTHETIC_NEW\\n" > "$LLMGW_REG_SECRET_FILE"\nself_register\n'
              ': > "$LLMGW_REG_SECRET_FILE"\nself_register\n'
              'chmod 000 "$LLMGW_REG_SECRET_FILE"\nself_register\n')
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                       env=dict(os.environ, PATH=f"{fakebin}:/usr/bin:/bin", TMPDIR=str(tmp_path),
                                LLMGW_REG_URL="https://gw.invalid/v1/workers/register",
                                LLMGW_REG_SECRET_FILE=str(secret), REG_FILE=str(reg_file),
                                VLLM_LOG=str(tmp_path / "log")))
    assert p.returncode == 0, p.stderr
    sent = [line.split(" ", 2) for line in out.read_text().splitlines()]
    assert [x[2] for x in sent] == ["Authorization: Bearer SYNTHETIC_OLD", "Authorization: Bearer SYNTHETIC_NEW"]
    assert sent[0][0] == sent[1][0] and {x[1] for x in sent} == {"0o600"}     # one private file, rewritten



def test_worker_multi_keeps_the_secret_out_of_argv_and_its_trace(tmp_path):
    """Owner-approved 2026-10-16: worker_multi.pbs runs under set -x, which printed the
    curl line -- secret included -- into the job log on every registration."""
    secret = tmp_path / "secret"
    secret.write_text("SYNTHETIC_MULTI_OLD\n")
    secret.chmod(0o600)
    reg_file = tmp_path / "59999__m.json"
    reg_file.write_text("{}")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    out = tmp_path / "sent"
    curl = fakebin / "curl"
    curl.write_text("#!" + sys.executable + "\nimport os, stat, sys\n"
                    "hdr = [a[1:] for a in sys.argv if a.startswith('@') and not a.endswith('.json')][0]\n"
                    f"open({str(out)!r}, 'a').write(open('/proc/self/cmdline','rb').read().decode(errors='replace')"
                    " + '|' + oct(stat.S_IMODE(os.stat(hdr).st_mode)) + '|' + open(hdr).read())\n")
    curl.chmod(0o755)
    fns = _function(WORKER_MULTI, "_reg_header_file") + _function(WORKER_MULTI, "self_register")
    script = ("set -euo pipefail\nset -x\n" + fns + f'\nself_register "{reg_file}"\n'
              '{ set +x; } 2>/dev/null; printf "SYNTHETIC_MULTI_NEW\\n" > "$LLMGW_REG_SECRET_FILE"; set -x\n'
              f'self_register "{reg_file}"\ncase "$-" in *x*) echo XTRACE_STILL_ON ;; esac\n')
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                       env=dict(os.environ, PATH=f"{fakebin}:/usr/bin:/bin", TMPDIR=str(tmp_path),
                                LLMGW_REG_URL="https://gw.invalid/v1/workers/register",
                                LLMGW_REG_SECRET_FILE=str(secret), VLLM_LOG=str(tmp_path / "log")))
    assert p.returncode == 0, p.stderr
    calls = out.read_text().strip().split("\n")
    assert [c.split("|", 2)[2] for c in calls] == ["Authorization: Bearer SYNTHETIC_MULTI_OLD",
                                                    "Authorization: Bearer SYNTHETIC_MULTI_NEW"]
    assert all("SYNTHETIC_MULTI" not in c.split("|", 2)[0] for c in calls)     # never in curl's argv
    assert {c.split("|", 2)[1] for c in calls} == {"0o600"}
    assert "SYNTHETIC_MULTI" not in p.stderr and "+ " in p.stderr               # traced, but not the secret
    assert "XTRACE_STILL_ON" in p.stdout                                        # the script's trace resumes


SINK = r'''
import http.server, json, sys
rec, portfile = sys.argv[1:]
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        with open(rec, "a") as f:
            f.write(json.dumps({"auth": self.headers.get("Authorization"), "ctype": self.headers.get("Content-Type"),
                                "path": self.path, "body": body}) + "\n")
        self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", 0), H)
open(portfile, "w").write(str(s.server_address[1]))
s.serve_forever()
'''


@pytest.mark.parametrize("launcher", ["worker.pbs", "worker_multi.pbs"])
def test_real_curl_delivers_the_same_registration(tmp_path, launcher):
    """Real curl (-H @file) against a local server: the same Authorization header, content
    type, path and body the old argv form sent."""
    src = WORKER_PBS if launcher == "worker.pbs" else WORKER_MULTI
    secret = tmp_path / "secret"
    secret.write_text("SYNTHETIC_REAL_CURL\n")
    secret.chmod(0o600)
    reg_file = tmp_path / "reg.json"
    reg_file.write_text('{"jobid": "59999.PBS_SERVER", "state": "ready"}')
    (tmp_path / "sink.py").write_text(SINK)
    rec, pf = tmp_path / "rec", tmp_path / "port"
    srv = subprocess.Popen([sys.executable, str(tmp_path / "sink.py"), str(rec), str(pf)])
    try:
        for _ in range(200):
            if pf.exists() and pf.read_text():
                break
            time.sleep(0.02)
        url = f"http://127.0.0.1:{pf.read_text()}/v1/workers/register"
        fns = _function(src, "_reg_header_file") + _function(src, "self_register")
        if launcher == "worker.pbs":                                    # v0.5.7: the outcome log helper
            fns = _function(src, "_reg_note") + _function(src, "_reg_int") + fns
        call = "self_register" if launcher == "worker.pbs" else f'self_register "{reg_file}"'
        p = subprocess.run(["bash", "-c", "set -euo pipefail\n" + fns + "\n" + call + "\n"],
                           capture_output=True, text=True, timeout=30,
                           env=dict(os.environ, TMPDIR=str(tmp_path), LLMGW_REG_URL=url,
                                    LLMGW_REG_SECRET_FILE=str(secret), REG_FILE=str(reg_file),
                                    VLLM_LOG=str(tmp_path / "log")))
        assert p.returncode == 0, p.stderr
        got = json.loads(rec.read_text().splitlines()[0])
        assert got == {"auth": "Bearer SYNTHETIC_REAL_CURL", "ctype": "application/json",
                       "path": "/v1/workers/register", "body": reg_file.read_text()}
    finally:
        srv.kill()
        srv.wait()


# ====================================================================== SPLIT
def test_identity_groups_are_never_admitted_as_a_split(tmp_path):
    from test_v0359_admission_preflight import _group, _reg as _areg
    from test_v0360_enforce_readiness import _node, _spec8
    half = json.dumps({"nodes": {"node06": _node(4, 48, 1024), "node07": _node(4, 48, 1024)}})
    admin = _group(project="PBS_PROJECT")
    assert _run(_areg(nodes=half).pbs_capacity(_spec8(tmp_path), admin))["facts"]["launch_shape"] == "split"
    idg = _group(project="PBS_PROJECT")
    idg.uses_identity = True
    cap = _run(_areg(nodes=half).pbs_capacity(_spec8(tmp_path), idg))
    assert cap["facts"]["split_eligible"] is False and cap["facts"]["launch_shape"] != "split"
