"""The hang guards must fail with evidence, including broken cancellation."""
import asyncio
from types import SimpleNamespace

import pytest

from async_test_wait import bounded
from test_b2_slots import _settle


def test_missing_send_signal_fails_with_phase_and_task_stack():
    async def go():
        with pytest.raises(AssertionError) as exc:
            await bounded(asyncio.Event().wait(), "upstream send entered", timeout=.01)
        assert "upstream send entered" in str(exc.value)
        assert "Task " in str(exc.value)
        assert "wait" in str(exc.value)
    asyncio.run(go())


def test_settlement_stall_is_bounded_and_named():
    async def go():
        task = asyncio.create_task(asyncio.Event().wait(), name="synthetic-stuck-settlement")
        svc = SimpleNamespace(_tasks={task})
        with pytest.raises(AssertionError, match="slot background settlement") as exc:
            await _settle(svc, timeout=.01)
        assert "synthetic-stuck-settlement" in str(exc.value)
        assert task.cancelled()
    asyncio.run(go())


def test_cancellation_resistant_task_cannot_hide_deadline():
    async def go():
        release = asyncio.Event()
        entered = asyncio.Event()
        async def stuck():
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await release.wait()
        task = asyncio.create_task(stuck(), name="synthetic-resistant-child")
        await bounded(entered.wait(), "test child entered")
        start = asyncio.get_running_loop().time()
        try:
            with pytest.raises(AssertionError, match="client cancellation returned") as exc:
                await bounded(task, "client cancellation returned", timeout=.01)
            assert "synthetic-resistant-child" in str(exc.value)
            assert asyncio.get_running_loop().time() - start < .5
        finally:
            release.set()
            await bounded(task, "release synthetic child")
    asyncio.run(go())


def test_normal_result_exception_and_cancellation_are_preserved():
    async def go():
        async def result():
            return 42
        async def failed():
            raise ValueError("synthetic")
        assert await bounded(result(), "result") == 42
        with pytest.raises(ValueError, match="synthetic"):
            await bounded(failed(), "error")
        task = asyncio.create_task(asyncio.Event().wait())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await bounded(task, "cancelled")
    asyncio.run(go())
