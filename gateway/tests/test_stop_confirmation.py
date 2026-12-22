"""Isolated PBS stop state machine: no cluster, real jobs or wall-clock grace waits."""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway import workers as W
from llm_gateway.job_control import ControlUnavailable
from llm_gateway.ssh import SSHConnectionError
from test_review_0344 import _cfg, _stop_reg, _wi
from test_rbac import client, test_env, hdr  # noqa: F401


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def monotonic(self):
        return self.now


def exercise(states, *, qdel=None, cleanup=None, timeout=None):
    """Run the real wait/stop code with deterministic PBS and a local fake clock."""
    reg = _stop_reg([])
    reg._STOP_GRACE_SECONDS = W.WorkerRegistry._STOP_GRACE_SECONDS
    if timeout is not None:
        reg._STOP_TIMEOUT_SECONDS = timeout
    clock = Clock()
    if callable(states):
        reg._pbs_job_state = AsyncMock(side_effect=lambda jid: states(clock.now))
    else:
        it = iter(states)
        last = [None]
        def state(jid):
            last[0] = next(it, last[0])
            if isinstance(last[0], BaseException):
                raise last[0]
            return last[0]
        reg._pbs_job_state = AsyncMock(side_effect=state)
    if qdel is not None:
        reg._qdel = AsyncMock(side_effect=qdel)
    if cleanup is not None:
        reg.ssh.exec_remote = AsyncMock(side_effect=cleanup)
    progress = {}
    with patch.object(W, "time", SimpleNamespace(monotonic=clock.monotonic, time=time.time)), \
            patch.object(W.asyncio, "sleep", clock.sleep):
        result = asyncio.run(reg.stop_worker("7", progress))
    return reg, result, clock, progress


@pytest.mark.parametrize("initial", ["E", "R"])
def test_exiting_job_gets_no_forced_delete_and_only_cleans_after_finished(initial):
    reg, result, clock, _ = exercise(lambda t: initial if t == 0 else ("E" if t < 185 else "F"))
    assert result["stopped"] is True
    assert clock.now >= 185
    assert reg._qdel.await_count == (0 if initial == "E" else 1)
    assert all(not c.kwargs.get("force") for c in reg._qdel.await_args_list)
    assert not reg._forwards


@pytest.mark.parametrize("states", [["E"], ["R", "E"], ["R", "E", "R"]])
def test_exiting_never_means_ended_even_if_a_later_read_says_running(states):
    reg, result, clock, _ = exercise(states)
    assert result["stopped"] is False and "could not confirm" in result["error"]
    assert clock.now == 240
    assert all(not c.kwargs.get("force") for c in reg._qdel.await_args_list)
    assert reg._forwards
    reg.ssh.exec_remote.assert_not_awaited()


def test_still_active_after_full_grace_never_gets_an_automatic_forced_delete():
    reg, result, clock, _ = exercise(["R"])
    assert result["stopped"] is False and clock.now == 240
    assert "no forced delete" in result["qdel"]
    assert reg._qdel.await_count == 1
    assert not reg._qdel.await_args.kwargs.get("force")
    assert reg._forwards


@pytest.mark.parametrize("states", [[None], ["R", None], ["R", TimeoutError()]])
def test_unknown_state_or_confirmation_timeout_never_escalates_or_cleans(states):
    reg, result, _, _ = exercise(states)
    assert not result["stopped"] and "could not confirm" in result["error"]
    assert all(not c.kwargs.get("force") for c in reg._qdel.await_args_list)
    reg.ssh.exec_remote.assert_not_awaited()
    assert reg._forwards


def test_lost_delete_reply_is_unconfirmed_and_keeps_forwards():
    reg, result, _, progress = exercise(["R"], qdel=TimeoutError())
    assert not result["stopped"] and "TimeoutError" in result["qdel"]
    assert progress["step"] == "stop:qdel"
    assert reg._qdel.await_count == 1
    assert reg._forwards
    reg.ssh.exec_remote.assert_not_awaited()


@pytest.mark.parametrize("state", ["F", "X", "missing"])
def test_retry_after_job_ended_is_idempotent_without_another_delete(state):
    reg, result, _, _ = exercise([state])
    assert result["stopped"] is True
    reg._qdel.assert_not_awaited()
    assert not reg._forwards


def test_cleanup_timeout_distinguishes_confirmed_end_from_unconfirmed_cleanup():
    reg, result, _, progress = exercise(["F"], cleanup=TimeoutError())
    assert not result["stopped"] and result["job_ended"] and result["cleanup_pending"]
    assert progress["step"] == "stop:cleanup"
    reg._qdel.assert_not_awaited()
    assert reg._forwards


@pytest.mark.parametrize("error", [asyncio.CancelledError(), ControlUnavailable("test authority unavailable"),
                                  RuntimeError("not an SSH connection failure")])
def test_cancellation_and_authority_refusal_are_not_swallowed(error):
    with pytest.raises(type(error)):
        exercise(["R"], qdel=error)


def test_total_confirmation_deadline_bounds_even_a_hung_remote():
    async def hung(*args, **kwargs):
        await asyncio.Future()
    reg, result, _, _ = exercise(["R"], qdel=hung, timeout=0.01)
    assert not result["stopped"] and "TimeoutError" in result["qdel"]
    reg.ssh.exec_remote.assert_not_awaited()


@pytest.mark.parametrize("body", [{}, {"Jobs": []}, {"Jobs": [1]}, {"Jobs": {"7.x": {}}},
    {"Jobs": {"7.x": {"job_state": "bogus"}}}, {"Jobs": {"7.x": None}}, {"Jobs": {"8.x": {"job_state": "F"}}}])
def test_malformed_or_nonmatching_pbs_state_is_not_authority_to_force(body):
    reg = W.WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(
        return_value=(0, json.dumps(body) + "\n__RC__=0\n", ""))))
    assert asyncio.run(reg._pbs_job_state("7")) is None


def test_state_reader_rejects_non_numeric_ids_before_dispatch():
    ssh = SimpleNamespace(exec_remote=AsyncMock())
    reg = W.WorkerRegistry(cfg=_cfg(), ssh=ssh)
    with pytest.raises(ValueError):
        asyncio.run(reg._pbs_job_state("7;bad"))
    ssh.exec_remote.assert_not_awaited()


@pytest.mark.parametrize("stage", ["qdel", "qstat", "cleanup"])
@pytest.mark.parametrize("error_type", [TimeoutError, SSHConnectionError])
def test_http_timeout_is_502_unconfirmed_not_500(client, test_env, stage, error_type):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(return_value={"7": _wi(7)})
    reg._pbs_job_state = AsyncMock(side_effect=["F"] if stage == "cleanup" else
                                   ["R", error_type()] if stage == "qstat" else ["R"])
    reg._qdel = AsyncMock(side_effect=error_type()) if stage == "qdel" else AsyncMock(return_value=(0, ""))
    reg.ssh.exec_remote = AsyncMock(side_effect=error_type())
    # Only cleanup has the two-second trap grace; preserve the real event-loop sleep.
    with patch.object(reg, "_STOP_POLL_INTERVAL", 0):
        response = client.delete("/v1/workers/7", headers=hdr(test_env["tokens"]["superadmin"]))
    assert response.status_code == 502
    assert response.json()["stopped"] is False
    if stage == "cleanup":
        assert response.json()["job_ended"] is True


@pytest.mark.parametrize("role", ["superadmin", "project_owner"])
@pytest.mark.parametrize("error_type", [TimeoutError, SSHConnectionError])
def test_registry_timeout_before_delete_returns_unconfirmed(client, test_env, role, error_type):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(side_effect=error_type())
    reg._qdel = AsyncMock()
    response = client.delete("/v1/workers/7", headers=hdr(test_env["tokens"][role]))
    assert response.status_code == 502 and not response.json()["stopped"]
    assert "no delete sent" in str(response.json())
    reg._qdel.assert_not_awaited()


def test_identity_ownership_reconnect_failure_refuses_before_delete(client, test_env):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(return_value={"7": _wi(7, group="cs101")})
    reg.identity_context = lambda *args: True
    reg.authoritative_group = AsyncMock(side_effect=SSHConnectionError("reconnect unavailable"))
    reg._qdel = AsyncMock()
    response = client.delete("/v1/workers/7", headers=hdr(test_env["tokens"]["project_owner"]))
    assert response.status_code == 502 and not response.json()["stopped"]
    reg._qdel.assert_not_awaited()


def test_identity_delete_timeout_is_unconfirmed_without_admin_fallback():
    reg = _stop_reg([])
    rec = SimpleNamespace(jobid_short="7", account="synthetic")
    master = SimpleNamespace(exec_remote=AsyncMock(side_effect=TimeoutError()))
    reg._master_for_record = AsyncMock(return_value=master)
    rc, note = asyncio.run(reg._identity_qdel(rec))
    assert rc is None and "unconfirmed" in note and "TimeoutError" in note
    reg.ssh.exec_remote.assert_not_awaited()


def test_real_delete_dispatch_timeout_is_unconfirmed_without_cleanup_or_force():
    reg = W.WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock()))
    reg.refresh = AsyncMock(return_value={"7": _wi(7)})
    reg._identity_for_job = AsyncMock(return_value=None)
    async def remote(argv, **kwargs):
        if "qstat" in argv[-1]:
            return 0, '{"Jobs":{"7.PBS_SERVER":{"job_state":"R"}}}\n__RC__=0\n', ""
        assert "qdel" in argv[-1] and "-W force" not in argv[-1]
        raise TimeoutError()
    reg.ssh.exec_remote.side_effect = remote
    result = asyncio.run(reg.stop_worker("7"))
    assert not result["stopped"] and "TimeoutError" in result["qdel"]
    assert reg.ssh.exec_remote.await_count == 2
