"""v0.3.63 regression: the pre-walltime replacement loop must defer to PBS.

The submit marker/lease is TIME-LIMITED (TTL = cold_start_max + 60 s) and the
loop re-claims it every cycle, so a successor queued behind a scheduler limit
(project GPU cap, full queue) was followed by a fresh duplicate once the TTL
lapsed — job 68707's cohost successors queued 80 duplicate jobs, one per TTL,
2026-10-03..10-07, on top of a stale-DB expiry that was already in the past.
PBS is the authority: while any queued/booting job for the same model+group
exists, the loop must not qsub.

No cluster, no Postgres: ssh/registry mocked per test.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from llm_gateway.workers import WorkerRegistry, WorkerInfo


def _wi(jid, served="glm-5.3", group="gateway-admin"):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="h", port=1,
                      state="ready", started_at="2026-10-01T00:00:00+08:00", last_activity=1,
                      idle_timeout_minutes=0, walltime_seconds=3600, group=group)


def _reg():
    cfg = SimpleNamespace(passive=False, replacement_lead_seconds=900,
                          models={"glm-5.3": SimpleNamespace(served_name="glm-5.3")},
                          groups={"gateway-admin": SimpleNamespace(name="gateway-admin")},
                          registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off",
                          postgres_dsn="", submit_lease_mode="off", cold_start_max_seconds=1,
                          keepalive_interval_seconds=1, shared_worker_groups=lambda g: {g})
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace())
    reg.refresh = AsyncMock(return_value={"1": _wi(1)})
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg._walltime_seconds_for = lambda served, w: 3600
    reg._worker_remaining_seconds = lambda w, s: 60.0
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "g"})
    reg._submit = AsyncMock(return_value="2.PBS_SERVER")
    return reg


def test_loop_skips_when_a_successor_is_already_queued():
    reg = _reg()
    reg.find_inflight_job = AsyncMock(return_value={"jobid": "6.PBS_SERVER", "state": "Q",
                                                    "comment": "cap", "qtime": ""})
    assert asyncio.run(reg._maybe_submit_replacements()) == 0
    reg._submit.assert_not_awaited()
    reg.claim_submit_marker.assert_not_awaited()


def test_loop_submits_when_pbs_holds_nothing():
    reg = _reg()
    reg.find_inflight_job = AsyncMock(return_value=None)
    assert asyncio.run(reg._maybe_submit_replacements()) == 1
    reg._submit.assert_awaited_once()


def test_loop_consults_pbs_with_the_workers_group():
    reg = _reg()
    reg.find_inflight_job = AsyncMock(return_value=None)
    asyncio.run(reg._maybe_submit_replacements())
    served_arg, group_arg = reg.find_inflight_job.call_args.args
    assert served_arg.served_name == "glm-5.3" and group_arg == "gateway-admin"


def test_loop_survives_a_query_exception():
    """A raised exec error (ssh master wedged) must not abort the pass: proceed
    without the PBS guard, exactly like the request path's tolerance."""
    reg = _reg()
    reg.find_inflight_job = AsyncMock(side_effect=RuntimeError("ssh wedged"))
    assert asyncio.run(reg._maybe_submit_replacements()) == 1
    reg._submit.assert_awaited_once()


def test_loop_stays_quiet_without_a_pbs_query_far_from_walltime():
    reg = _reg()
    reg._worker_remaining_seconds = lambda w, s: 100000.0
    reg.find_inflight_job = AsyncMock(side_effect=AssertionError("must not query when far from walltime"))
    assert asyncio.run(reg._maybe_submit_replacements()) == 0