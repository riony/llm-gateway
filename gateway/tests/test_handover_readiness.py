"""Handover readiness (docs/HANDOVER_READINESS.md): the join gate a successor instance passes
before it listens on the shared port, its status file for llm-gateway-ctl, and the config."""
import asyncio
import errno
import json
import socket
from types import SimpleNamespace

import pytest

from llm_gateway.config import GatewayConfig, PrioritySettings, _apply
from llm_gateway.handover import (NO_WAIT_SUFFIX, InstanceStatus, JoinAborted, probe_peer,
                                  readiness_in_force, wait_to_join)


class FakeTracker:
    """history_ready() turns true after `ready_after` polls (None = never)."""

    def __init__(self, ready_after=0, reason="shared history not read completely for more than 120 s"):
        self.calls, self.ready_after, self._reason = 0, ready_after, reason

    def history_ready(self, now=None):
        self.calls += 1
        return self.ready_after is not None and self.calls > self.ready_after

    def history_reason(self, now=None):
        return None if self.ready_after is not None and self.calls > self.ready_after else self._reason


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    async def sleep(self, s):
        self.t += s
        await asyncio.sleep(0)                 # yield, as a real sleep does


def _cfg(mode="auto", enforce=True, models=("glm-5.3",), scheme=False):
    cfg = GatewayConfig()
    cfg.handover_wait = mode
    cfg.priority = PrioritySettings(mode="enforce" if enforce else "observe", models=list(models))
    cfg.scheme = SimpleNamespace(enabled=scheme)
    return cfg


def _run(coro):
    """The fake clock makes every wait instant; a real-time bound turns a gate that never
    returns (a broken exit) into a failure instead of a hung suite."""
    return asyncio.run(asyncio.wait_for(coro, 5))


def _gate(cfg, tr, status, clock, **kw):
    return wait_to_join(cfg, tr, status, clock=clock, sleep=clock.sleep, poll=1.0, **kw)


# -- when readiness is in force ------------------------------------------------------

@pytest.mark.parametrize("enforce,models,scheme,expected", [
    (True, ["glm-5.3"], False, True),     # enforced levels on a model
    (True, [], False, False),             # enforce with no models sends no levels
    (False, ["glm-5.3"], False, False),   # observe never sends a level
    (False, [], True, True),              # the scheme refuses when not ready
])
def test_readiness_in_force(enforce, models, scheme, expected):
    assert readiness_in_force(_cfg(enforce=enforce, models=models, scheme=scheme)) is expected


# -- the gate ------------------------------------------------------------------------

def test_with_a_peer_serving_the_successor_waits_until_history_is_ready(tmp_path):
    clock, tr = Clock(), FakeTracker(ready_after=5)
    st = InstanceStatus(tmp_path, "b")
    out = _run(_gate(_cfg(), tr, st, clock, peer=lambda: True))
    assert out["result"] == "ready" and out["waited_s"] == 5.0 and out["reason"] is None
    doc = json.loads((tmp_path / "b.json").read_text())
    assert doc["state"] == "joining" and doc["join"]["result"] == "ready" and doc["ready"] is True


def test_while_waiting_the_status_file_says_why(tmp_path):
    clock, tr = Clock(), FakeTracker(ready_after=None)
    st = InstanceStatus(tmp_path, "b")
    seen = []

    async def watch():
        task = asyncio.ensure_future(_gate(_cfg(), tr, st, clock, peer=lambda: True))
        for _ in range(20):
            await asyncio.sleep(0)
        seen.append(json.loads((tmp_path / "b.json").read_text()))
        task.cancel()

    _run(watch())
    assert seen[0]["state"] == "waiting" and seen[0]["ready"] is False
    assert "shared history" in seen[0]["reason"] and seen[0]["waited_s"] > 0


def test_nobody_serving_means_join_at_once_even_when_not_ready(tmp_path):
    """Never leave the port unserved: a cold start or a restart joins immediately."""
    clock, tr = Clock(), FakeTracker(ready_after=None)
    out = _run(_gate(_cfg(), tr, InstanceStatus(tmp_path, "a"), clock, peer=lambda: False))
    assert out["result"] == "no_peer" and out["waited_s"] == 0.0 and "shared history" in out["reason"]


def test_peer_leaving_while_waiting_ends_the_wait(tmp_path):
    clock, tr = Clock(), FakeTracker(ready_after=None)
    answers = iter([True, True, True, False])
    out = _run(_gate(_cfg(), tr, InstanceStatus(tmp_path, "b"), clock, peer=lambda: next(answers)))
    assert out["result"] == "no_peer" and out["waited_s"] == 3.0


def test_a_stop_while_waiting_aborts_without_joining(tmp_path):
    clock, tr = Clock(), FakeTracker(ready_after=None)
    stops = iter([False, False, True])
    st = InstanceStatus(tmp_path, "b")
    with pytest.raises(JoinAborted):
        _run(_gate(_cfg(), tr, st, clock, peer=lambda: True, should_stop=lambda: next(stops)))
    assert json.loads((tmp_path / "b.json").read_text())["state"] == "aborted"


def test_ready_first_wins_over_a_concurrent_stop(tmp_path):
    clock, tr = Clock(), FakeTracker(ready_after=0)
    out = _run(_gate(_cfg(), tr, InstanceStatus(tmp_path, "b"), clock, peer=lambda: True,
                     should_stop=lambda: True))
    assert out["result"] == "ready"


@pytest.mark.parametrize("mode,enforce,result", [
    ("never", True, "disabled"),
    ("auto", False, "not_required"),       # observe with no models: production today
])
def test_modes_that_do_not_wait(tmp_path, mode, enforce, result):
    clock, tr = Clock(), FakeTracker(ready_after=None)
    peer_calls = []
    out = _run(_gate(_cfg(mode=mode, enforce=enforce, models=["m"] if enforce else []), tr,
                     InstanceStatus(tmp_path, "b"), clock, peer=lambda: peer_calls.append(1) or True))
    assert out["result"] == result and out["waited_s"] == 0.0 and peer_calls == []


def test_always_waits_in_observe_too(tmp_path):
    clock, tr = Clock(), FakeTracker(ready_after=2)
    out = _run(_gate(_cfg(mode="always", enforce=False, models=[]), tr, InstanceStatus(tmp_path, "b"),
                     clock, peer=lambda: True))
    assert out["result"] == "ready" and out["waited_s"] == 2.0


def test_operator_override_skips_the_wait(tmp_path):
    (tmp_path / f"b{NO_WAIT_SUFFIX}").write_text("")
    clock, tr = Clock(), FakeTracker(ready_after=None)
    out = _run(_gate(_cfg(), tr, InstanceStatus(tmp_path, "b"), clock, peer=lambda: True))
    assert out["result"] == "override"


def test_the_override_names_one_instance(tmp_path):
    (tmp_path / f"a{NO_WAIT_SUFFIX}").write_text("")       # for @a only
    clock, tr = Clock(), FakeTracker(ready_after=1)
    out = _run(_gate(_cfg(), tr, InstanceStatus(tmp_path, "b"), clock, peer=lambda: True))
    assert out["result"] == "ready"


# -- status file -----------------------------------------------------------------------

def test_no_instance_name_means_no_file(tmp_path):
    st = InstanceStatus(tmp_path, "")
    st.write(state="waiting")
    assert st.path is None and list(tmp_path.iterdir()) == []


def test_status_write_failure_never_stops_a_start(tmp_path, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    st = InstanceStatus(blocker / "sub", "b")
    st.write(state="waiting")                         # logs, does not raise
    assert "not written" in caplog.text


def test_status_file_is_replaced_atomically(tmp_path):
    st = InstanceStatus(tmp_path, "b")
    st.write(state="starting")
    st.write(state="listening", listening_at=1)
    doc = json.loads((tmp_path / "b.json").read_text())
    assert doc["state"] == "listening" and doc["instance"] == "b" and "pid" in doc
    assert [p.name for p in tmp_path.iterdir()] == ["b.json"]


# -- peer probe --------------------------------------------------------------------------

def test_probe_sees_a_listener_and_a_refusal():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    try:
        assert probe_peer("127.0.0.1", port) == (False, None)   # bound, not listening: refused
        s.listen(4)
        assert probe_peer("127.0.0.1", port) == (True, None)
        assert probe_peer("0.0.0.0", port) == (True, None)      # wildcard binds probe loopback
    finally:
        s.close()


# -- P2 (review of 6118223): a probe that cannot tell is not proof that nobody serves ----------

PROBE_ERRORS = [TimeoutError("probe timed out"), OSError(errno.EMFILE, "Too many open files")]


@pytest.mark.parametrize("err", PROBE_ERRORS)
def test_a_failed_probe_is_unknown_not_absence(monkeypatch, err):
    def fail(*a, **kw):
        raise err
    monkeypatch.setattr(socket, "create_connection", fail)
    state, note = probe_peer("127.0.0.1", 12345)
    assert state is None and type(err).__name__ in note


def _stop_after(n):
    calls = []
    return lambda: calls.append(1) or len(calls) > n


@pytest.mark.parametrize("err", PROBE_ERRORS)
def test_a_failed_probe_keeps_an_unready_successor_waiting(tmp_path, monkeypatch, err):
    """The reviewer's reproduction: the real probe failing (timeout, EMFILE) returned no_peer and
    joined unready. Now it keeps waiting until the controller stops it."""
    def fail(*a, **kw):
        raise err
    monkeypatch.setattr(socket, "create_connection", fail)
    cfg = _cfg(mode="always")
    cfg.bind_host, cfg.bind_port = "127.0.0.1", 12345
    clock, st = Clock(), InstanceStatus(tmp_path, "b")
    with pytest.raises(JoinAborted):
        _run(_gate(cfg, FakeTracker(ready_after=None), st, clock, should_stop=_stop_after(3)))
    doc = json.loads((tmp_path / "b.json").read_text())
    assert doc["state"] == "aborted"


def test_a_listener_with_a_full_accept_queue_is_not_absent(tmp_path):
    """A busy old instance whose accept queue is full drops new SYNs: the probe times out. That
    must not read as 'nobody serves', or an unready successor takes over (bypassed in 0.5 s)."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    clients = []
    try:
        for _ in range(2):                                  # fill the queue; never accept
            clients.append(socket.create_connection(server.getsockname(), timeout=1))
        port = server.getsockname()[1]
        state, note = probe_peer("127.0.0.1", port)
        assert state is None and "timed out" in note.lower()
        cfg = _cfg(mode="always")
        cfg.bind_host, cfg.bind_port = "127.0.0.1", port
        st = InstanceStatus(tmp_path, "b")
        seen = []
        orig_write = st.write
        st.write = lambda **f: (seen.append(f), orig_write(**f))
        with pytest.raises(JoinAborted):
            _run(_gate(cfg, FakeTracker(ready_after=None), st, Clock(), should_stop=_stop_after(2)))
        assert server.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1
        waiting = [f for f in seen if f.get("state") == "waiting"]
        assert waiting and waiting[0]["peer"] == "unknown"
        assert "cannot tell whether another instance serves the port" in waiting[0]["reason"]
    finally:
        for c in clients:
            c.close()
        server.close()


def test_an_unknown_probe_still_joins_once_history_is_ready(tmp_path):
    clock, tr = Clock(), FakeTracker(ready_after=3)
    out = _run(_gate(_cfg(), tr, InstanceStatus(tmp_path, "b"), clock, peer=lambda: (None, "TimeoutError")))
    assert out["result"] == "ready" and out["waited_s"] == 3.0


def test_unknown_then_refused_joins_as_no_peer(tmp_path):
    clock, tr = Clock(), FakeTracker(ready_after=None)
    answers = iter([(None, "TimeoutError"), (None, "TimeoutError"), (False, None)])
    out = _run(_gate(_cfg(), tr, InstanceStatus(tmp_path, "a"), clock, peer=lambda: next(answers)))
    assert out["result"] == "no_peer" and out["waited_s"] == 2.0


def test_the_override_still_wins_over_an_unknown_probe(tmp_path):
    (tmp_path / f"b{NO_WAIT_SUFFIX}").write_text("")
    calls = []
    out = _run(_gate(_cfg(), FakeTracker(ready_after=None), InstanceStatus(tmp_path, "b"), Clock(),
                     peer=lambda: calls.append(1) or (None, "TimeoutError")))
    assert out["result"] == "override" and calls == []


# -- config ------------------------------------------------------------------------------

def test_config_parses_handover_wait_and_status_dir():
    cfg = GatewayConfig()
    assert cfg.handover_wait == "auto" and cfg.instance_status_dir.endswith("instances")
    _apply(cfg, {"gateway": {"handover_wait": "Always", "instance_status_dir": "/tmp/x"}})
    assert cfg.handover_wait == "always" and cfg.instance_status_dir == "/tmp/x"
    _apply(cfg, {"gateway": {"handover_wait": "sometimes"}})
    assert cfg.handover_wait == "auto"
