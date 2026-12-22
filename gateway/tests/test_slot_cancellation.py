"""Cancellation at store completion must propagate without losing cleanup."""
import asyncio

import httpx
import pytest

from async_test_wait import bounded
from llm_gateway import proxy as proxy_mod
from llm_gateway.db import slots as S
from test_b2_slots import fake, aborts, _svc, _settle, _run, _json_up, _fwd, CFG, CHAT, A  # noqa: F401
from test_review_0344 import _Scanner, _proxy_reg


@pytest.mark.parametrize("at_completion", [False, True])
def test_cancel_as_dispatch_mark_completes_is_not_lost(fake, monkeypatch, aborts, at_completion):
    gate, sent = {}, []

    async def send(self, req, stream=True):
        sent.append(1)
        await gate["ev"].wait()
        return _json_up()
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    original = S.mark_dispatched

    async def mark(*a, **k):
        if not at_completion:
            gate["marked"].set()
            await asyncio.Event().wait()
        r = await original(*a, **k)
        gate["t"].cancel()            # the client leaves in the iteration the mark completes
        return r
    monkeypatch.setattr(S, "mark_dispatched", mark)
    reg = _proxy_reg()

    async def go():
        gate["ev"], gate["marked"] = asyncio.Event(), asyncio.Event()
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        t = asyncio.ensure_future(proxy_mod.proxy_passthrough(
            "POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG, scanner=_Scanner(), registry=reg, slot=slot))
        gate["t"] = t
        try:
            if not at_completion:
                await bounded(gate["marked"].wait(), "dispatch mark entered")
                t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await bounded(t, "client cancellation returned")
            assert not sent
            # The handler releases this reservation: dispatch did not reach send.
            assert slot.state == "reserved"
            await slot.done("never_dispatched")
            assert not fake.rows
        finally:
            gate["ev"].set()
            if not t.done():
                t.cancel()
            await bounded(asyncio.gather(t, return_exceptions=True), "request cleanup")
            await _settle(svc)
    _run(go())


@pytest.mark.parametrize("operation", ["acquire", "release", "mark_uncertain", "release_attempt"])
@pytest.mark.parametrize("at_completion", [False, True])
def test_store_cancellation_keeps_recoverable_bookkeeping(fake, monkeypatch, operation, at_completion):
    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        if operation == "acquire":
            await slot.done()
        elif operation == "mark_uncertain":
            await slot.dispatch("123", True)
        elif operation == "release_attempt":
            svc._attempts = [(A, slot.model, slot.request_id), ("other", slot.model, "other-id")]
        entered = asyncio.Event()
        original = getattr(S, operation)
        task = None

        async def interrupted(*args, **kwargs):
            if at_completion:
                result = await original(*args, **kwargs)
                task.cancel()
                return result
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(S, operation, interrupted)
        call = {"acquire": lambda: svc.acquire(A, slot.model, CHAT, "sglang"),
                "release": slot.done,
                "mark_uncertain": lambda: slot.lost("test"),
                "release_attempt": svc.tick}[operation]
        task = asyncio.create_task(call())
        try:
            if not at_completion:
                await bounded(entered.wait(), "store entered")
                task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await bounded(task, "store cancellation")
            if operation in ("acquire", "release_attempt"):
                assert len(svc._attempts) == (2 if operation == "release_attempt" else 1)
            else:
                assert len(svc._pending) == 1
            monkeypatch.setattr(S, operation, original)
            await svc.tick()
            assert not svc._attempts and not svc._pending
            if operation == "mark_uncertain":
                assert fake.rows[(A, slot.model)]["state"] == "uncertain"
            else:
                assert (A, slot.model) not in fake.rows
        finally:
            task.cancel()
            await bounded(asyncio.gather(task, return_exceptions=True), "cleanup")
    _run(go())


def test_cancel_pending_write_batch_keeps_unvisited_entries(fake, monkeypatch):
    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        svc._pending = [("release", slot, "first"), ("release", slot, "second")]
        original = S.release
        entered = asyncio.Event()

        async def held(*a, **k):
            entered.set()
            await asyncio.Event().wait()
        monkeypatch.setattr(S, "release", held)
        task = asyncio.create_task(svc.tick())
        try:
            await bounded(entered.wait(), "release entered")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await bounded(task, "tick cancelled")
            assert len(svc._pending) == 2
            monkeypatch.setattr(S, "release", original)
            await svc.tick()
            assert not svc._pending
        finally:
            task.cancel()
            await bounded(asyncio.gather(task, return_exceptions=True), "cleanup")
    _run(go())


def test_service_wait_completion_does_not_swallow_cancel(fake):
    async def go():
        svc = _svc()
        task = None

        class Stop:
            done = False

            def is_set(self):
                return self.done

            async def wait(self):
                self.done = True
                task.cancel()
                return True

        task = asyncio.create_task(svc.run(Stop()))
        try:
            with pytest.raises(asyncio.CancelledError):
                await bounded(task, "service cancellation")
        finally:
            task.cancel()
            await bounded(asyncio.gather(task, return_exceptions=True), "cleanup")
    _run(go())
