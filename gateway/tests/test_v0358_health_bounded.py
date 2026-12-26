"""v0.3.58: /health never waits on the cluster (incident 2026-09-26 10:11-10:28).

The cluster1 head stopped accepting SSH sessions for ~15 min. /health awaited the SSH
master check (up to 10 s) and a registry refresh over SSH (queued behind the
replacement loop's stuck scrape on _cache_lock, up to 30 s), so:
  * gateway-a's watchdog (3 probes x 15 s) restarted a healthy primary 5 times in
    14 minutes, each restart briefly refusing connections;
  * the standby's failover probe (5 s) saw the primary as down and promoted
    itself to active for 16 minutes.
Now /health reads cluster state from the last probe / snapshot and says how old
it is. These tests fail (time out) on v0.3.57.
"""
import asyncio
import concurrent.futures
import inspect
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from llm_gateway.workers import WorkerInfo


@pytest.fixture
def env():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "models").mkdir(); (tmp / "groups").mkdir()
    (tmp / "models" / "glm-5.3.toml").write_text("""
[model]
name = "glm-5.3"
[backend]
name = "sglang"
[pbs]
project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 8
ncpus = 96
mem = "1000gb"
walltime = "12:00:00"
[gateway]
served_model_name = "glm-5.3"
idle_timeout_minutes = 60
""")
    (tmp / "groups" / "owner.toml").write_text("""
[group]
name = "owner"
pbs_project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["glm-5.3"]
idle_timeout_minutes = 60
""")
    cfgf = tmp / "config.toml"
    cfgf.write_text(f"""
[gateway]
bind_host = "127.0.0.1"
bind_port = 8080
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
    cfg.token_store.issue("op", group="owner", role="member")
    yield cfg
    if old: os.environ["LLM_GATEWAY_CONFIG"] = old
    else: os.environ.pop("LLM_GATEWAY_CONFIG", None)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def client(env):
    import llm_gateway.usage as usage_mod
    from llm_gateway.main import build_app
    orig = usage_mod.UsageDB.__init__
    usage_mod.UsageDB.__init__ = lambda self, path: orig(self, Path(tempfile.mktemp(suffix=".db")))
    app = build_app(env)
    with TestClient(app) as c:
        c.app = app
        yield c
    usage_mod.UsageDB.__init__ = orig


def _hang(seconds=20.0):
    async def f(*a, **kw):
        await asyncio.sleep(seconds)
        return True
    return f


def _get_within(client, path, limit):
    """GET in a worker thread; a hung handler fails the test at `limit` seconds."""
    ex = concurrent.futures.ThreadPoolExecutor(1)
    try:
        t0 = time.monotonic()
        r = ex.submit(client.get, path).result(timeout=limit)
        return r, time.monotonic() - t0
    finally:
        ex.shutdown(wait=False)


def _live(jid, served, group="owner", state="ready"):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="h", port=1, state=state,
                      started_at="", last_activity=1, idle_timeout_minutes=0, walltime_seconds=0, group=group,
                      reg_file=f"{jid}.json")


def test_health_answers_while_the_head_hangs(client):
    app = client.app
    app.state.ssh.check = _hang()                     # a wedged control master
    app.state.registry.refresh = _hang()              # a scrape stuck on the head
    app.state.registry.ssh.exec_remote = _hang()
    r, took = _get_within(client, "/health", limit=4.0)
    assert r.status_code == 200, r.text
    # well inside both consumers' limits: failover's peer probe (5 s), the watchdog (15 s)
    assert took < 2.0, f"/health took {took:.1f}s with the head unresponsive"
    assert "cluster" in r.json()


def test_health_reports_the_last_probe_and_its_age(client):
    app = client.app
    h = client.get("/health").json()                 # the startup probe ran
    assert h["cluster"]["ssh_master"] is True and h["cluster"]["ssh_checked_age_s"] is not None
    assert h["loops"]["ssh_probe"] == "running"
    app.state.ssh.check = AsyncMock(return_value=False)
    assert client.portal.call(app.state.probe_ssh) is False
    h = client.get("/health").json()
    assert h["status"] == "degraded" and h["ssh_master"] is False
    assert h["cluster"]["ssh_master"] is False and h["cluster"]["ssh_error"] == "control master check failed"
    assert h["cluster"]["ssh_checked_age_s"] < 5
    app.state.ssh.check = AsyncMock(side_effect=OSError("boom"))
    client.portal.call(app.state.probe_ssh)
    h = client.get("/health").json()
    assert h["cluster"]["ssh_master"] is False and "OSError" in h["cluster"]["ssh_error"]
    app.state.ssh.check = AsyncMock(return_value=True)
    client.portal.call(app.state.probe_ssh)
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["ssh_master"] is True and h["cluster"]["ssh_error"] is None


def test_duplicates_come_from_the_snapshot_without_a_refresh(client):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(side_effect=AssertionError("/health must not refresh the registry"))
    reg._cache = {"1.json": _live("1", "glm-5.3"), "2.json": _live("2", "glm-5.3")}
    reg._cache_at = time.monotonic() - 42
    h = client.get("/health").json()
    assert h["duplicates"] == [{"group": "owner", "model": "glm-5.3", "live": ["1", "2"], "allowed": 1}]
    assert 41 <= h["cluster"]["registry_snapshot_age_s"] < 60
    reg.refresh.assert_not_awaited()


def test_health_handler_never_awaits(client):
    """A structural guard: anything awaited in /health can stall on the cluster."""
    ep = next(r.endpoint for r in client.app.routes if getattr(r, "path", None) == "/health")
    body = inspect.getsource(ep)
    code = "\n".join(l for l in body.splitlines() if not l.strip().startswith("#"))
    assert "await " not in code, "/health must read cached state only"


def _ssh_module(path=None):
    """A private copy of llm_gateway/ssh.py: conftest replaces the package's
    SSHMaster.check for the whole session."""
    import importlib.util
    import sys
    path = path or Path(__file__).resolve().parents[1] / "llm_gateway" / "ssh.py"
    name = f"ssh_unpatched_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                  # @dataclass resolves its module through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _cancel_mid_check(mod, tmp_path, monkeypatch):
    """Start check() against a fake ssh that hangs, cancel it as shutdown does,
    and return the child's pid."""
    fake = tmp_path / "bin"; fake.mkdir()
    pidf = tmp_path / "pid"
    (fake / "ssh").write_text(f'#!/bin/sh\necho $$ > {pidf}\nexec sleep 30\n')
    (fake / "ssh").chmod(0o700)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")
    m = mod.SSHMaster(user="u", host="h", control_path=str(tmp_path / "never.sock"))

    async def run():
        t = asyncio.create_task(m.check())
        for _ in range(250):
            if pidf.exists() and pidf.read_text().strip():
                break
            await asyncio.sleep(0.02)
        pid = int(pidf.read_text())
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        return pid
    return asyncio.run(run())


def test_cancelled_ssh_check_kills_and_reaps_its_child(tmp_path, monkeypatch):
    """Shutdown cancels an in-flight probe after 5 s, inside check()'s own 10 s
    timeout; the ssh child must not outlive the cancelled task (v0.3.58 review)."""
    pid = _cancel_mid_check(_ssh_module(), tmp_path, monkeypatch)
    try:
        os.kill(pid, 0)                     # a zombie (killed, not reaped) still accepts signal 0
    except ProcessLookupError:
        return
    os.kill(pid, 9)
    raise AssertionError(f"ssh child {pid} outlived the cancelled check()")
