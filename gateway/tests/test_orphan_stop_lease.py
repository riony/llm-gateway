"""Two active registries, fake time and a shared fake lease table; no PBS or DB."""
import asyncio
from unittest.mock import AsyncMock, patch

from llm_gateway.db import leases as L
from test_replacement_verification import configured


def test_orphan_sweep_lease_outlives_a_long_stop(tmp_path):
    async def go():
        a, _, _ = configured(tmp_path / 'a')
        b, _, _ = configured(tmp_path / 'b')
        for reg in (a, b):
            reg.cfg.submit_lease_mode = 'enforce'
            reg.cfg.postgres_dsn = 'synthetic-not-connected'
        now, held = [0.0], {}
        async def acquire(dsn, key, owner, ttl, **kw):
            current = held.get(key)
            if current and current[1] > now[0]:
                return False, current[0]
            held[key] = (owner, now[0] + ttl)
            return True, None
        async def release(dsn, key, owner):
            if held.get(key, (None,))[0] == owner:
                held.pop(key)
        async def slow_stop(jid):
            now[0] = 330.0
            assert await b._sweep_orphaned_verifying() == 0
            b.stop_worker.assert_not_awaited()
            return {'stopped': True}
        a.stop_worker = AsyncMock(side_effect=slow_stop)
        with patch.object(L, 'find', AsyncMock(return_value=None)), \
                patch.object(L, 'acquire', acquire), patch.object(L, 'release', release):
            assert await a._sweep_orphaned_verifying() == 1
            assert not held
    asyncio.run(go())


def test_orphan_sweep_stop_is_bounded_before_lease_release(tmp_path):
    async def go():
        reg, _, _ = configured(tmp_path)
        reg.cfg.submit_lease_mode = 'enforce'
        reg.cfg.postgres_dsn = 'synthetic-not-connected'
        reg._ORPHAN_STOP_TIMEOUT_SECONDS = .01
        cancelled = asyncio.Event()
        async def hang(jid):
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
        async def released(*args):
            assert cancelled.is_set()
        reg.stop_worker = AsyncMock(side_effect=hang)
        with patch.object(L, 'find', AsyncMock(return_value=None)), \
                patch.object(L, 'acquire', AsyncMock(return_value=(True, None))) as acquire, \
                patch.object(L, 'release', AsyncMock(side_effect=released)) as release:
            task = asyncio.create_task(reg._sweep_orphaned_verifying())
            try:
                done, _ = await asyncio.wait({task}, timeout=.3)
                assert task in done, 'orphan stop outlived its operation deadline'
                assert task.result() == 0
            finally:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            assert acquire.await_args.args[3] > reg._ORPHAN_STOP_TIMEOUT_SECONDS + 5
            release.assert_awaited_once()
    asyncio.run(go())
