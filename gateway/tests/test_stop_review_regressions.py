"""Regressions from review of 6982df8: no real SSH, sockets or PBS.

Real wrapper methods are captured before conftest patches them. Every wrapper
uses an explicit tmp_path socket and a fake subprocess factory.
"""
import asyncio
import json
from types import SimpleNamespace, MethodType
from unittest.mock import AsyncMock, Mock, patch

import pytest
from llm_gateway import workers as W
from llm_gateway.ssh import SSHMaster, SSHConnectionError
from test_review_0344 import _cfg, _wi

REAL_EXEC = SSHMaster.exec_remote
REAL_START = SSHMaster.start
REAL_STOP = SSHMaster.stop
REAL_CHECK = SSHMaster.check


def test_reconnect_start_timeout_returns_unconfirmed(tmp_path):
    async def go():
        master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path / 'fake.sock'))
        master.check = AsyncMock(return_value=False)
        master.ensure_alive = MethodType(REAL_START, master)
        master.exec_remote = MethodType(REAL_EXEC, master)
        proc = SimpleNamespace(wait=AsyncMock(side_effect=[TimeoutError(), 0]), kill=Mock(), returncode=0)
        reg = W.WorkerRegistry(cfg=_cfg(), ssh=master)
        with patch('asyncio.create_subprocess_exec', AsyncMock(return_value=proc)):
            note, gone = await reg._qdel_confirmed('7')
        assert gone is None and 'unconfirmed' in note
    asyncio.run(go())


def test_outer_confirmation_timeout_reaps_ssh_child(tmp_path):
    async def go():
        killed = False
        async def hang():
            if killed:
                return b'', b''
            await asyncio.Future()
        def kill():
            nonlocal killed
            killed = True
        master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path / 'fake.sock'))
        master.ensure_alive = AsyncMock()
        master.exec_remote = MethodType(REAL_EXEC, master)
        proc = SimpleNamespace(communicate=hang, kill=Mock(side_effect=kill), wait=AsyncMock(), returncode=None)
        reg = W.WorkerRegistry(cfg=_cfg(), ssh=master)
        reg._STOP_TIMEOUT_SECONDS = 0.01
        with patch('asyncio.create_subprocess_exec', AsyncMock(return_value=proc)):
            _, gone = await reg._qdel_confirmed('7')
        assert gone is None
        proc.kill.assert_called_once()
        proc.wait.assert_awaited_once()
    asyncio.run(go())


def test_retiring_marker_outlives_long_stop_on_peer():
    async def go():
        now = [1000.0]
        marker = {}
        observations = []
        reg = W.WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock()))
        peer = W.WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock()))
        st = {'old':'7','new':'8','served':'glm-5.3','models':['glm-5.3'],
              'group':'gateway-admin','phase':'retiring','op':'test#one'}
        reg._successor_ready = AsyncMock(return_value={'glm-5.3':_wi(8)})
        reg._replace_extend = AsyncMock(return_value=True)
        async def publish(jid, status, ttl):
            marker.update(reg._marker_fields(status, ttl))
            return True
        reg._replace_marker_write = publish
        async def refresh(**kwargs):
            now[0] += 14  # within the registry scrape's 15 s timeout
            return {'7':_wi(7)}
        reg.refresh = refresh
        first = [True]
        async def state(jid):
            if first[0]:
                first[0] = False
                now[0] += 19  # within qstat's 20 s timeout
                return 'R'
            return 'E'
        reg._pbs_job_state = state
        async def delete(jid, force=False):
            assert not force
            now[0] += 29  # within qdel's 30 s timeout
            return 0, ''
        reg._qdel = delete
        async def sleep(seconds):
            now[0] += seconds
            peer._shared_replace = peer._parse_replace_markers(json.dumps(marker))
            observations.append((now[0], '7' in peer._retiring_jids()))
        clock = SimpleNamespace(time=lambda:now[0], monotonic=lambda:now[0])
        with patch.object(W, 'time', clock), patch.object(W.asyncio, 'sleep', sleep):
            with pytest.raises(RuntimeError, match='not confirmed'):
                await reg._retire_predecessor_now(st)
            assert now[0] == 1302
            assert all(excluded for _,excluded in observations), observations[-3:]
            # Even a failed recovery-marker write must not reopen peer routing.
            reg._replace_marker_write = AsyncMock(return_value=False)
            st['predecessor'] = 'excluded'
            await reg._keep_retire_pending('7', st)
            now[0] += 300
            peer._shared_replace = peer._parse_replace_markers(json.dumps(marker))
            assert '7' in peer._retiring_jids()
    asyncio.run(go())


@pytest.mark.parametrize('method', [REAL_START, REAL_STOP, REAL_CHECK, REAL_EXEC])
def test_cancel_during_reconnect_or_exec_reaps_child_and_propagates(tmp_path, method):
    async def go():
        master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path / 'fake.sock'))
        master.check = AsyncMock(return_value=False)
        master.ensure_alive = AsyncMock()
        entered, release_reap, reaping = asyncio.Event(), asyncio.Event(), asyncio.Event()
        killed = False
        async def wait():
            if not killed:
                entered.set()
                await asyncio.Future()
            reaping.set()
            await release_reap.wait()
            return 0
        async def communicate():
            if killed:
                return b'', b''
            entered.set()
            await asyncio.Future()
        def kill():
            nonlocal killed
            killed = True
        proc = SimpleNamespace(wait=AsyncMock(side_effect=wait), kill=Mock(side_effect=kill),
                               communicate=communicate, returncode=None)
        with patch('asyncio.create_subprocess_exec', AsyncMock(return_value=proc)):
            task = asyncio.create_task(method(master, ['true']) if method is REAL_EXEC else method(master))
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            await asyncio.wait_for(reaping.wait(), 1)
            task.cancel()  # another cancellation cannot abandon the child
            await asyncio.sleep(0)
            assert not task.done()
            release_reap.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
        proc.kill.assert_called_once()
        assert proc.wait.await_count >= 1
    asyncio.run(go())


@pytest.mark.parametrize('rc,alive', [(255, False), (0, False)])
def test_failed_reconnect_has_typed_failure(tmp_path, rc, alive):
    async def go():
        master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path / 'fake.sock'))
        master.check = AsyncMock(return_value=alive)
        proc = SimpleNamespace(wait=AsyncMock(return_value=rc), returncode=rc)
        with patch('asyncio.create_subprocess_exec', AsyncMock(return_value=proc)):
            with pytest.raises(SSHConnectionError):
                await REAL_START(master)
    asyncio.run(go())


@pytest.mark.parametrize("spawn_delay", [0, 0.15])
def test_outer_timeout_drains_full_child_pipes(tmp_path, spawn_delay):
    """Start the local child before timing cleanup; no SSH executable is invoked."""
    import sys
    from async_test_wait import bounded

    async def go():
        master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path / 'fake.sock'))
        master.ensure_alive = AsyncMock()
        # Process startup is not the behavior under test. Even when it takes more
        # than 100 ms, the timeout must exercise cleanup of an existing child.
        await asyncio.sleep(spawn_delay)
        child = await asyncio.create_subprocess_exec(
            sys.executable, '-c',
            'import os,time; os.write(2,b"ready\\n"); os.write(1,b"x"*1000000); time.sleep(60)',
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            assert await bounded(child.stderr.readline(), "local child ready") == b"ready\n"
            with patch('asyncio.create_subprocess_exec', AsyncMock(return_value=child)):
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(REAL_EXEC(master, ['synthetic']), .1)
            assert child.returncode is not None
        finally:
            if child.returncode is None:
                child.kill()
            await bounded(child.communicate(), "local child cleanup")
            await bounded(child.wait(), "local child reaped")
    asyncio.run(go())
