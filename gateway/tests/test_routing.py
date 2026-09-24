"""Phase 3b (v0.3.27): least-request routing over a replica set, per-worker
replica forwards that never touch the primary, in-flight accounting kept by
the proxy. No cluster, no Postgres."""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from llm_gateway.workers import WorkerRegistry, WorkerInfo, LocalForward


def _wi(jid, served="glm-5.3", group="gateway-admin", state="ready", started=None, walltime=0):
    started = started or "2026-09-05T09:00:00+08:00"
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="10.0.0.9",
                      port=30000 + jid, state=state, started_at=started, last_activity=1,
                      idle_timeout_minutes=0, walltime_seconds=walltime, group=group, reg_file=f"{jid}.json")


def _cfg(lead=900):
    return SimpleNamespace(
        registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off", postgres_dsn="",
        submit_lease_mode="off", passive=False, cold_start_max_seconds=1, replacement_lead_seconds=lead,
        forward_port_low=40000, forward_port_high=40100,
        groups={"gateway-admin": SimpleNamespace(name="gateway-admin")}, models={},
        shared_worker_groups=lambda g: {g, "gateway-admin"},
    )


def _reg(cache, lead=900):
    reg = WorkerRegistry(cfg=_cfg(lead), ssh=SimpleNamespace(open_forward=AsyncMock(), cancel_forward=AsyncMock()))
    reg.refresh = AsyncMock(return_value=cache)
    return reg


def _run(c):
    return asyncio.run(c)


OLD, NEW = "2026-09-05T09:00:00+08:00", "2026-09-06T09:00:00+08:00"


def test_single_candidate_unchanged():
    reg = _reg({"1": _wi(1)})
    assert _run(reg.find_ready("glm-5.3", "gateway-admin")).jobid == "1.PBS_SERVER"


def test_ties_go_to_the_newest_worker():
    reg = _reg({"1": _wi(1, started=OLD), "2": _wi(2, started=NEW)})
    assert _run(reg.find_ready("glm-5.3", "gateway-admin")).jobid == "2.PBS_SERVER"
    assert reg.routing_stats["replica_picks"] == 0


def test_least_inflight_wins_over_newest():
    reg = _reg({"1": _wi(1, started=OLD), "2": _wi(2, started=NEW)})
    reg._inflight["2"] = 3
    assert _run(reg.find_ready("glm-5.3", "gateway-admin")).jobid == "1.PBS_SERVER"
    assert reg.routing_stats["replica_picks"] == 1
    reg._inflight["1"] = 3
    assert _run(reg.find_ready("glm-5.3", "gateway-admin")).jobid == "2.PBS_SERVER"   # tie -> newest again


def test_worker_near_walltime_is_skipped_while_another_exists():
    almost = (datetime.now(timezone.utc) - timedelta(hours=11, minutes=55)).isoformat(timespec="seconds")
    old = _wi(1, started=almost, walltime=12 * 3600)         # 5 min left, lead 15 min
    new = _wi(2, started=datetime.now(timezone.utc).isoformat(timespec="seconds"), walltime=12 * 3600)
    reg = _reg({"1": old, "2": new})
    reg._inflight["2"] = 10                                    # busier, but the other is dying
    assert _run(reg.find_ready("glm-5.3", "gateway-admin")).jobid == "2.PBS_SERVER"
    assert reg.routing_stats["walltime_skips"] == 1
    # alone, the dying worker is still used (better than nothing)
    reg = _reg({"1": old})
    assert _run(reg.find_ready("glm-5.3", "gateway-admin")).jobid == "1.PBS_SERVER"


def test_scope_still_enforced_on_candidates():
    reg = _reg({"1": _wi(1, group="course-101", started=NEW), "2": _wi(2, group="gateway-admin", started=OLD)})
    assert _run(reg.find_ready("glm-5.3", "lab-b", shared={"lab-b", "gateway-admin"})).jobid == "2.PBS_SERVER"
    assert _run(reg.find_ready("glm-5.3", "lab-b", shared={"lab-b"})) is None


def test_inflight_bookkeeping():
    reg = _reg({})
    f = LocalForward(local_port=1, served_name="m", worker=_wi(7))
    reg.inflight_begin(f); reg.inflight_begin(f)
    assert reg._inflight == {"7": 2}
    reg.inflight_end(f); reg.inflight_end(f); reg.inflight_end(f)
    assert reg._inflight == {}
    reg.inflight_begin(None); reg.inflight_end(None)


def test_replica_forward_never_swaps_the_primary():
    cache = {"1": _wi(1, started=OLD), "2": _wi(2, started=NEW)}
    reg = _reg(cache)
    reg._pick_local_port = lambda: 40001 + len(reg._forwards) + len(reg._replica_forwards)

    async def go():
        prim = await reg._open_forward("glm-5.3", cache["2"])       # newest -> primary
        rep = await reg._open_forward("glm-5.3", cache["1"])        # older -> replica
        again = await reg._open_forward("glm-5.3", cache["1"])      # cached replica (probe fails on a closed port -> reopened)
        return prim, rep, again

    prim, rep, again = _run(go())
    assert reg._forwards[("glm-5.3", "gateway-admin")] is prim and prim.worker.jobid == "2.PBS_SERVER"
    assert rep.worker.jobid == "1.PBS_SERVER" and ("1", "glm-5.3") in reg._replica_forwards
    assert reg._draining_forwards == []                              # no demotion happened
    assert reg.ssh.open_forward.await_count >= 2


def test_replica_reuses_primary_tunnel_when_it_points_at_the_same_worker():
    cache = {"1": _wi(1, started=OLD), "2": _wi(2, started=NEW)}
    reg = _reg(cache)
    prim = LocalForward(local_port=40050, served_name="glm-5.3", worker=cache["1"])
    reg._forwards[("glm-5.3", "gateway-admin")] = prim                 # nothing has touched job 2 yet
    got = _run(reg._open_forward("glm-5.3", cache["1"]))
    assert got is prim and reg._replica_forwards == {}
    reg.ssh.open_forward.assert_not_awaited()


def test_stop_worker_drops_replica_forward_and_inflight():
    cache = {"1": _wi(1, started=OLD), "2": _wi(2, started=NEW)}
    reg = _reg(cache)
    reg._replica_forwards[("1", "glm-5.3")] = LocalForward(local_port=40060, served_name="glm-5.3", worker=cache["1"])
    reg._inflight["1"] = 2
    reg.ssh.exec_remote = AsyncMock(return_value=(0, "", ""))
    reg._finalize_worker_exit = AsyncMock()
    reg._qdel_confirmed = AsyncMock(return_value=("qdel rc=0: ok", True))
    _run(reg.stop_worker("1"))
    # v0.3.46: counts belong to the requests (each ends its own), never reset on stop
    assert reg._replica_forwards == {} and reg._inflight == {"1": 2}
    reg.ssh.cancel_forward.assert_awaited()


def test_proxy_releases_inflight_on_connect_failure(monkeypatch):
    from llm_gateway import proxy as proxy_mod
    reg = _reg({})
    f = LocalForward(local_port=1, served_name="m", worker=_wi(9))

    async def boom(self, req, stream=True):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx.AsyncClient, "send", boom)
    cfg = SimpleNamespace(upstream_request_timeout=5)
    with pytest.raises(Exception):
        _run(proxy_mod.proxy_passthrough("POST", "/v1/x", f, b"{}", {}, cfg, scanner=None, registry=reg))
    assert reg._inflight == {}


def test_routing_status_shape():
    reg = _reg({})
    reg._inflight["3"] = 1
    st = reg.routing_status()
    assert st == {"inflight": {"3": 1}, "replica_forwards": {}, "replica_picks": 0, "walltime_skips": 0}


# ---- v0.3.29: replica forwards are ejected by the bounded-failure path ------
def test_wedged_replica_forward_is_evicted_after_limit():
    from llm_gateway import proxy as proxy_mod
    cache = {"1": _wi(1, started=OLD), "2": _wi(2, started=NEW)}
    reg = _reg(cache)
    rep = LocalForward(local_port=40070, served_name="glm-5.3", worker=cache["1"])
    reg._replica_forwards[("1", "glm-5.3")] = rep
    reg._inflight["1"] = 1

    async def go():
        r1 = await proxy_mod._register_forward_failure(reg, rep, immediate=False)
        r2 = await proxy_mod._register_forward_failure(reg, rep, immediate=False)
        r3 = await proxy_mod._register_forward_failure(reg, rep, immediate=False)
        return r1, r2, r3

    assert _run(go()) == (False, False, True)
    assert reg._replica_forwards == {} and reg._inflight == {"1": 1}   # v0.3.46: eviction keeps counts
    assert rep.consecutive_failures == 0
    reg.ssh.cancel_forward.assert_awaited_once()


def test_dead_replica_forward_is_evicted_immediately():
    from llm_gateway import proxy as proxy_mod
    cache = {"1": _wi(1, started=OLD), "2": _wi(2, started=NEW)}
    reg = _reg(cache)
    rep = LocalForward(local_port=40071, served_name="glm-5.3", worker=cache["1"])
    reg._replica_forwards[("1", "glm-5.3")] = rep
    assert _run(proxy_mod._register_forward_failure(reg, rep, immediate=True)) is True
    assert reg._replica_forwards == {}


def test_primary_forward_ejection_unchanged():
    from llm_gateway import proxy as proxy_mod
    cache = {"2": _wi(2, started=NEW)}
    reg = _reg(cache)
    prim = LocalForward(local_port=40072, served_name="glm-5.3", worker=cache["2"])
    reg._forwards[("glm-5.3", "gateway-admin")] = prim
    assert _run(proxy_mod._register_forward_failure(reg, prim, immediate=True)) is True
    assert reg._forwards == {}
    # a forward the registry does not hold at all: nothing to evict
    stray = LocalForward(local_port=40073, served_name="glm-5.3", worker=cache["2"])
    assert _run(proxy_mod._register_forward_failure(reg, stray, immediate=True)) is False
