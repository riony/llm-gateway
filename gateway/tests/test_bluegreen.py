"""v0.3.22 blue-green restarts: reuse-port listener, SIGTERM drain flag,
replacement loop hand-off to the successor instance."""
import asyncio
import signal
import socket
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_gateway.config import GatewayConfig
from llm_gateway.main import _DrainingServer, bind_listen_socket
from llm_gateway.workers import WorkerRegistry
import uvicorn


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_two_instances_share_the_port_with_reuse_port():
    port = _free_port()
    a = bind_listen_socket("127.0.0.1", port, reuse_port=True)
    a.listen(16)
    try:
        b = bind_listen_socket("127.0.0.1", port, reuse_port=True)
        b.listen(16)
        b.close()
    finally:
        a.close()


def test_legacy_listener_blocks_the_cutover():
    """A listener without SO_REUSEPORT (the pre-v0.3.22 unit) cannot be joined:
    the first cutover from the legacy unit is a restart, documented as such."""
    port = _free_port()
    a = bind_listen_socket("127.0.0.1", port, reuse_port=False)
    a.listen(16)                                   # the legacy unit is serving
    try:
        with pytest.raises(OSError):
            b = bind_listen_socket("127.0.0.1", port, reuse_port=True)
            b.listen(16)
    finally:
        a.close()


def _accepted_by(listeners, port, n=60):
    """Open n connections; count which listener accepted each."""
    for s in listeners:
        s.setblocking(False)
    got = [0] * len(listeners)
    for _ in range(n):
        c = socket.create_connection(("127.0.0.1", port), timeout=2)
        for _try in range(200):
            hit = False
            for i, s in enumerate(listeners):
                try:
                    conn, _ = s.accept()
                except BlockingIOError:
                    continue
                conn.close(); got[i] += 1; hit = True
                break
            if hit:
                break
            time.sleep(0.005)
        c.close()
    return got


def test_a_bound_successor_takes_no_connection_until_it_listens():
    """Handover readiness: bind_listen_socket no longer listens. The kernel splits new
    connections only between LISTENING sockets, so a successor that has bound the port
    while its startup (and join gate) runs receives none; once it listens, it gets a share."""
    port = _free_port()
    a = bind_listen_socket("127.0.0.1", port, reuse_port=True)
    a.listen(64)
    b = bind_listen_socket("127.0.0.1", port, reuse_port=True)   # successor: bound, starting up
    try:
        assert _accepted_by([a, b], port) == [60, 0]
        b.listen(64)                                              # startup done: uvicorn listens
        got = _accepted_by([a, b], port)
        assert sum(got) == 60 and got[1] > 0
    finally:
        a.close(); b.close()


def test_a_bound_socket_alone_refuses_connections():
    """Cold start: nothing listens until startup returns (connections are refused, not
    queued into a backlog nobody accepts from)."""
    port = _free_port()
    b = bind_listen_socket("127.0.0.1", port, reuse_port=True)
    try:
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
    finally:
        b.close()


def test_sigterm_sets_draining_then_normal_exit():
    reg = SimpleNamespace(draining=False)
    state = SimpleNamespace(registry=reg)
    cfg = uvicorn.Config(app=lambda *_: None, timeout_graceful_shutdown=7)
    srv = _DrainingServer(cfg, state)
    srv.handle_exit(signal.SIGTERM, None)
    assert reg.draining is True
    assert srv.should_exit is True
    # A second signal does not un-drain or crash.
    srv.handle_exit(signal.SIGTERM, None)
    assert reg.draining is True


def test_replacement_loop_hands_off_when_draining():
    cfg = GatewayConfig()
    cfg.replacement_check_interval_seconds = 1
    reg = WorkerRegistry(cfg=cfg, ssh=AsyncMock())
    reg._reap_stale_registry = AsyncMock(return_value=0)
    reg._maybe_submit_replacements = AsyncMock(return_value=0)
    reg.draining = True
    stop = asyncio.Event()
    asyncio.run(asyncio.wait_for(reg.replacement_loop(stop), timeout=2))
    reg._reap_stale_registry.assert_not_called()
    reg._maybe_submit_replacements.assert_not_called()


def test_replacement_loop_runs_when_not_draining():
    cfg = GatewayConfig()
    cfg.replacement_check_interval_seconds = 1
    reg = WorkerRegistry(cfg=cfg, ssh=AsyncMock())
    reg._reap_stale_registry = AsyncMock(return_value=0)
    reg._maybe_submit_replacements = AsyncMock(return_value=0)
    stop = asyncio.Event()

    async def run():
        t = asyncio.create_task(reg.replacement_loop(stop))
        await asyncio.sleep(0.2)
        stop.set()
        await asyncio.wait_for(t, timeout=2)

    asyncio.run(run())
    reg._reap_stale_registry.assert_called()


def test_config_keys_parse(tmp_path):
    from llm_gateway.config import _apply
    cfg = GatewayConfig()
    _apply(cfg, {"gateway": {"reuse_port": False, "graceful_shutdown_seconds": 42}})
    assert cfg.reuse_port is False and cfg.graceful_shutdown_seconds == 42
    _apply(cfg, {"gateway": {"graceful_shutdown_seconds": -5}})
    assert cfg.graceful_shutdown_seconds == 0


# ---- v0.3.23: a draining instance must leave the shared SSH master running ----
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from test_routed_models import test_env  # noqa: F401  (fixture reuse; tests dir is on sys.path)


@contextmanager
def _lifespan_app(cfg):
    import llm_gateway.usage as usage_mod
    from llm_gateway.main import build_app
    _orig_init = usage_mod.UsageDB.__init__

    def _mock_init(self, path):
        import tempfile as _tf
        _orig_init(self, Path(_tf.mktemp(suffix=".db")))

    usage_mod.UsageDB.__init__ = _mock_init
    try:
        app = build_app(cfg)
        calls = []

        async def mock_start(self): pass
        async def mock_check(self): return True
        async def mock_stop(self): calls.append("stop")

        with patch("llm_gateway.ssh.SSHMaster.start", mock_start), \
             patch("llm_gateway.ssh.SSHMaster.check", mock_check), \
             patch("llm_gateway.ssh.SSHMaster.stop", mock_stop):
            yield app, calls
    finally:
        usage_mod.UsageDB.__init__ = _orig_init


def test_draining_shutdown_leaves_ssh_master_alive(test_env):
    with _lifespan_app(test_env["cfg"]) as (app, calls):
        with TestClient(app):
            app.state.registry.draining = True
        assert calls == []


def test_plain_shutdown_still_stops_ssh_master(test_env):
    with _lifespan_app(test_env["cfg"]) as (app, calls):
        with TestClient(app):
            pass
        assert calls == ["stop"]


# ---- v0.8.1: shutdown drains usage records and estimates, then stops the mirror; no close ----
def _trace_shutdown(app, calls):
    pg_stop = app.state.pg.stop
    db = app.state.usage_db
    real_wait_idle = db.wait_idle
    hooks = {"wait_idle": []}

    async def stop(*a, **kw):
        calls.append("pg.stop")
        await pg_stop(*a, **kw)

    async def wait_idle(timeout=10.0):
        calls.append("wait_idle")
        for h in hooks["wait_idle"]:
            h()
        return await real_wait_idle(timeout)

    app.state.pg.stop, db.wait_idle = stop, wait_idle
    db.close = lambda: calls.append("close")
    return hooks


def test_shutdown_drains_then_stops_the_mirror_and_leaves_the_writer_to_exit(test_env):
    with _lifespan_app(test_env["cfg"]) as (app, calls):
        with TestClient(app):
            _trace_shutdown(app, calls)
        assert calls == ["wait_idle", "pg.stop", "stop"]


def test_shutdown_waits_for_an_estimate_in_flight_before_stopping_the_mirror(test_env):
    """The estimate is blocked in the executor until shutdown is already waiting; before
    v0.8.1 wait_idle did not count estimates and the mirror stopped first."""
    import threading
    with _lifespan_app(test_env["cfg"]) as (app, calls):
        release = threading.Event()

        def slow_estimate(**kw):
            if not release.wait(30):
                calls.append("estimate never released")
                return
            time.sleep(0.3)
            calls.append("estimate mirrored")

        with TestClient(app) as c:
            hooks = _trace_shutdown(app, calls)
            hooks["wait_idle"].append(release.set)
            app.state.usage_db.record_estimate = slow_estimate
            c.portal.call(lambda: app.state.persist_estimate("g", "u", "m", 5, request_id="r1"))
            assert app.state.usage_db.pending == 1
        assert calls == ["wait_idle", "estimate mirrored", "pg.stop", "stop"]
        assert app.state.usage_db.pending == 0


def test_startup_ends_with_the_join_gate_and_health_reports_it(test_env):
    """Handover readiness: serve() hands the join gate in; it is the LAST startup step (uvicorn
    listens once startup returns), with the priority loop already running while it waits."""
    with _lifespan_app(test_env["cfg"]) as (app, calls):
        seen = []

        async def gate():
            seen.append(getattr(app.state, "priority_task", None) is not None)
            return {"result": "ready", "waited_s": 2.5, "reason": None}
        app.state.join_gate = gate
        with TestClient(app) as c:
            assert seen == [True]
            assert c.get("/health").json()["process"]["join"] == {"result": "ready", "waited_s": 2.5,
                                                                  "reason": None}


def test_a_stop_while_waiting_to_join_fails_startup(test_env):
    """A stop during the wait ends startup, so uvicorn never creates the server (never listens)."""
    from llm_gateway.handover import JoinAborted
    with _lifespan_app(test_env["cfg"]) as (app, calls):
        async def gate():
            raise JoinAborted("stop requested while waiting")
        app.state.join_gate = gate
        with pytest.raises(JoinAborted):
            with TestClient(app):
                pass


def test_without_serve_there_is_no_join_gate(test_env):
    with _lifespan_app(test_env["cfg"]) as (app, calls):
        with TestClient(app) as c:
            assert c.get("/health").json()["process"]["join"] is None


def test_draining_registry_submits_no_replacements():
    """v0.3.29: symmetry with crash-reboot — a draining instance never qsubs a
    successor even if a worker is at its walltime."""
    cfg = GatewayConfig()
    cfg.replacement_lead_seconds = 900
    reg = WorkerRegistry(cfg=cfg, ssh=AsyncMock())
    reg.refresh = AsyncMock(side_effect=AssertionError("refresh must not run while draining"))
    reg.draining = True
    assert asyncio.run(reg._maybe_submit_replacements()) == 0
