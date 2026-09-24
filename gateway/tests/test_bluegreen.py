"""v0.3.22 blue-green restarts: reuse-port listener, SIGTERM drain flag,
replacement loop hand-off to the successor instance."""
import asyncio
import signal
import socket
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
    try:
        b = bind_listen_socket("127.0.0.1", port, reuse_port=True)
        b.close()
    finally:
        a.close()


def test_legacy_listener_blocks_the_cutover():
    """A listener without SO_REUSEPORT (the pre-v0.3.22 unit) cannot be joined:
    the first cutover from the legacy unit is a restart, documented as such."""
    port = _free_port()
    a = bind_listen_socket("127.0.0.1", port, reuse_port=False)
    try:
        with pytest.raises(OSError):
            bind_listen_socket("127.0.0.1", port, reuse_port=True)
    finally:
        a.close()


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


def test_draining_registry_submits_no_replacements():
    """v0.3.29: symmetry with crash-reboot — a draining instance never qsubs a
    successor even if a worker is at its walltime."""
    cfg = GatewayConfig()
    cfg.replacement_lead_seconds = 900
    reg = WorkerRegistry(cfg=cfg, ssh=AsyncMock())
    reg.refresh = AsyncMock(side_effect=AssertionError("refresh must not run while draining"))
    reg.draining = True
    assert asyncio.run(reg._maybe_submit_replacements()) == 0
