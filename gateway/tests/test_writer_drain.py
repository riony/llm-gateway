"""v0.3.28: a draining instance must not lose the last usage rows. Shutdown
waits for record() calls still running on the executor; a mirror put that
arrives after the writer stopped is counted, not silently queued."""
import asyncio
import threading
import time
from pathlib import Path
from unittest.mock import patch

from llm_gateway.db import PgWriter
from llm_gateway.usage import UsageDB, UsageScanner


def test_put_after_stop_is_counted_not_queued(caplog):
    w = PgWriter(dsn="postgresql://x", queue_max=8, gateway_id="t.1")

    async def run():
        await w.start()
        w._task.cancel()                      # no real DB: kill the drain task
        with __import__("contextlib").suppress(BaseException):
            await w._task
        await w.stop(timeout=0.2)
        w._put("insert 1", (), "usage")
        return w.skipped_not_ready, w._q.qsize()

    skipped, qsize = asyncio.run(run())
    assert skipped == 1 and qsize <= 1        # only the stop sentinel may sit there
    assert any("after the writer stopped" in r.getMessage() for r in caplog.records)


def test_scanner_finish_tracks_pending_and_wait_idle(tmp_path):
    db = UsageDB(tmp_path / "u.db")
    gate = threading.Event()
    real = db.record

    def slow_record(**kw):
        gate.wait(2.0)
        return real(**kw)

    db.record = slow_record

    async def run():
        sc = UsageScanner(db, user="u", group="g", token_prefix="p", model="m")
        sc.finish(200)
        assert db.pending == 1
        left = await db.wait_idle(0.2)
        assert left == 1                      # still blocked
        gate.set()
        left = await db.wait_idle(2.0)
        return left

    assert asyncio.run(run()) == 0
    assert db.pending == 0


def test_wait_idle_is_immediate_when_nothing_pending(tmp_path):
    db = UsageDB(tmp_path / "u.db")
    t0 = time.monotonic()
    assert asyncio.run(db.wait_idle(5.0)) == 0
    assert time.monotonic() - t0 < 0.5
