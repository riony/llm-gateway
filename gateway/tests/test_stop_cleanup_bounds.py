"""Stricter variants of two d79a83e regressions (fake subprocesses only; no SSH, sockets or PBS)."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from llm_gateway import ssh as S
from llm_gateway.ssh import SSHMaster

REAL_EXEC = SSHMaster.exec_remote


@pytest.fixture(autouse=True)
def short_cleanup(monkeypatch):
    monkeypatch.setattr(S, "_CLEANUP_TIMEOUT_SECONDS", 0.1)


def _master(tmp_path):
    m = SSHMaster(user="synthetic", host="invalid.test", control_path=str(tmp_path / "fake.sock"))
    m.ensure_alive = AsyncMock()
    return m


def test_second_cancel_does_not_abandon_reaping(tmp_path):
    """The reap must still finish after a second cancellation, given several loop turns."""
    async def go():
        killed, reaped = False, []
        entered, release = asyncio.Event(), asyncio.Event()
        async def communicate():
            if killed:
                return b"", b""
            entered.set()
            await asyncio.Future()
        async def wait():
            await release.wait()
            reaped.append(True)
            return 0
        def kill():
            nonlocal killed
            killed = True
        proc = SimpleNamespace(communicate=communicate, wait=wait, kill=Mock(side_effect=kill), returncode=None)
        with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            task = asyncio.create_task(REAL_EXEC(_master(tmp_path), ["true"]))
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            for _ in range(5):
                await asyncio.sleep(0)
            task.cancel()
            for _ in range(20):
                await asyncio.sleep(0)
            assert not task.done(), "a second cancellation abandoned the child before it was reaped"
            release.set()
            try:
                await asyncio.wait_for(task, 1)
            except asyncio.CancelledError:
                pass
        assert reaped == [True]
    asyncio.run(go())


def test_wait_needs_the_drain_after_kill(tmp_path):
    """Model a paused pipe transport: wait() completes only once the pipes are read after the kill."""
    async def go():
        killed, drained = False, asyncio.Event()
        async def communicate():
            if killed:
                drained.set()
                return b"", b""
            await asyncio.Future()
        async def wait():
            await drained.wait()
            return 0
        def kill():
            nonlocal killed
            killed = True
        proc = SimpleNamespace(communicate=communicate, wait=wait, kill=Mock(side_effect=kill), returncode=None)
        with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            try:
                await asyncio.wait_for(asyncio.wait_for(REAL_EXEC(_master(tmp_path), ["true"]), 0.05), 2)
            except TimeoutError:
                pass
        assert drained.is_set(), "reaping waited without draining the pipes"
    asyncio.run(go())


@pytest.mark.parametrize('repeated_cancel', [False, True])
def test_never_closing_pipes_have_a_fixed_cleanup_deadline(tmp_path, caplog, repeated_cancel):
    async def go():
        entered, release = asyncio.Event(), asyncio.Event()
        killed = False
        async def communicate():
            if not killed:
                entered.set()
                await asyncio.Future()
            await release.wait()  # inherited write end never closes by itself
            return b'', b''
        def kill():
            nonlocal killed
            killed = True
        transport = SimpleNamespace(close=Mock())
        proc = SimpleNamespace(communicate=communicate, wait=AsyncMock(return_value=0),
                               kill=Mock(side_effect=kill), _transport=transport, returncode=None)
        with patch('asyncio.create_subprocess_exec', AsyncMock(return_value=proc)):
            task = asyncio.create_task(REAL_EXEC(_master(tmp_path), ['true']))
            await asyncio.wait_for(entered.wait(), 1)
            start = asyncio.get_running_loop().time()
            task.cancel()
            try:
                # asyncio.wait does not wait forever for a cancellation-resistant task.
                for _ in range(60):
                    await asyncio.sleep(.005)
                    if task.done():
                        break
                    if repeated_cancel:
                        task.cancel()
                assert task.done(), 'cleanup ignored its fixed deadline'
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert asyncio.get_running_loop().time() - start < .4
                transport.close.assert_called_once()
                assert 'cleanup unconfirmed' in caplog.text
            finally:
                release.set()  # let a broken implementation exit as well
                try:
                    await task
                except asyncio.CancelledError:
                    pass
    asyncio.run(go())
