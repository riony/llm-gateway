"""Duplicate-boot guards (2026-09-07, jobs 59010 / 59510): the stale-cache
submit guard must honour cross-group sharing, and the shared storage scrape must carry a
worker forward when its file could not be read. No cluster, no Postgres."""
import asyncio, functools, json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from llm_gateway.workers import WorkerRegistry, WorkerInfo, LocalForward


def _wi(jid, served="glm-5.3", group="gateway-admin", state="ready"):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="10.0.0.9",
                      port=30000, state=state, started_at="2026-09-05T09:00:00+08:00", last_activity=1,
                      idle_timeout_minutes=0, walltime_seconds=0, group=group, reg_file=f"{jid}.json")


def _cfg(groups=("gateway-admin", "lab-b", "default-group"), sharing=None):
    sharing = sharing if sharing is not None else {"lab-b": {"lab-b", "gateway-admin"}, "default-group": {"default-group", "gateway-admin"}}
    return SimpleNamespace(
        registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off", postgres_dsn="",
        submit_lease_mode="off", passive=False, cold_start_max_seconds=1, keepalive_interval_seconds=1,
        groups={g: SimpleNamespace(name=g) for g in groups},
        shared_worker_groups=lambda g: set(sharing.get(g, {g})),
    )


def _registry(cfg, exec_results):
    """exec_results: list of (rc, out, err) consumed in order (last one repeats)."""
    ssh = SimpleNamespace(exec_remote=AsyncMock(side_effect=lambda *a, **k: exec_results.pop(0) if len(exec_results) > 1 else exec_results[0]))
    return WorkerRegistry(cfg=cfg, ssh=ssh)


def _run(coro):
    return asyncio.run(coro)


def _chunks(*docs):
    return "".join(json.dumps(d) + "\n---END---\n" for d in docs)


# ---------------------------------------------------------------- sharing-aware guard

def test_guard_sees_provider_forward_for_consumer_boot():
    """lab-b boots glm-5.3 while gateway-admin's 58433 (shared with lab-b) has a live forward."""
    reg = _registry(_cfg(), [(0, "58433\n", "")])
    reg._forwards[("glm-5.3", "gateway-admin")] = LocalForward(local_port=1, served_name="glm-5.3", worker=_wi("58433"))
    accept = reg._accept_groups("lab-b")
    assert accept == {"lab-b", "gateway-admin"}
    assert _run(reg._submit_blocked_by_live_forward("glm-5.3", "lab-b", accept)) is True
    # pre-fix behaviour (group-only) is exactly what let 59010 through
    assert _run(reg._submit_blocked_by_live_forward("glm-5.3", "lab-b", {"lab-b"})) is False


def test_guard_ignores_unshared_group_but_refuses_unknown_owner():
    reg = _registry(_cfg(), [(0, "58433\n", "")])
    reg._forwards[("glm-5.3", "gateway-admin")] = LocalForward(local_port=1, served_name="glm-5.3", worker=_wi("58433"))
    # course-101-style: a separate group with NO sharing may legitimately boot its own worker
    assert _run(reg._submit_blocked_by_live_forward("glm-5.3", "course-101", {"course-101"})) is False
    # 59510 case: the owner's group file was dropped from config -> ownership unknown -> block
    reg2 = _registry(_cfg(groups=("lab-b", "default-group"), sharing={"lab-b": {"lab-b"}}), [(0, "58433\n", "")])
    reg2._forwards[("glm-5.3", "gateway-admin")] = LocalForward(local_port=1, served_name="glm-5.3", worker=_wi("58433"))
    assert _run(reg2._submit_blocked_by_live_forward("glm-5.3", "lab-b", reg2._accept_groups("lab-b"))) is True


def test_guard_not_blocked_when_pbs_says_dead():
    reg = _registry(_cfg(), [(0, "1\n", "")])          # 58433 absent from qstat
    reg._forwards[("glm-5.3", "gateway-admin")] = LocalForward(local_port=1, served_name="glm-5.3", worker=_wi("58433"))
    assert _run(reg._submit_blocked_by_live_forward("glm-5.3", "lab-b", {"lab-b", "gateway-admin"})) is False


def test_ensure_ready_returns_provider_worker_instead_of_submitting():
    """End to end through ensure_ready: the shared provider's ready worker is found and no submit happens."""
    reg = _registry(_cfg(), [(0, _chunks({"jobid": "58433.PBS_SERVER", "model": "glm-5.3", "served_model_name": "glm-5.3",
                                          "host": "10.0.0.9", "port": 30000, "state": "ready", "started_at": "x",
                                          "group": "gateway-admin", "idle_timeout_minutes": 0}), "")])
    reg._submit = AsyncMock(side_effect=AssertionError("must not submit"))
    reg._open_forward = AsyncMock(side_effect=lambda served, w: LocalForward(local_port=1, served_name=served, worker=w))
    spec = SimpleNamespace(served_name="glm-5.3", name="glm-5.3")
    fwd = _run(reg.ensure_ready(spec, SimpleNamespace(name="lab-b")))
    assert fwd.worker.jobid == "58433.PBS_SERVER" and fwd.worker.group == "gateway-admin"


# ---------------------------------------------------------------- read-error carry-forward

def test_refresh_carries_forward_unreadable_file():
    good = {"jobid": "58433.PBS_SERVER", "model": "glm-5.3", "served_model_name": "glm-5.3", "host": "10.0.0.9",
            "port": 30000, "state": "ready", "started_at": "x", "group": "gateway-admin", "reg_file": "58433.json"}
    other = dict(good, jobid="51755.PBS_SERVER", served_model_name="flash", model="flash", reg_file="51755.json")
    results = [
        (0, _chunks(good, other), ""),
        (0, _chunks({"_read_error": "/reg/58433.json"}, other), "cat: /reg/58433.json: Stale file handle"),
        (0, _chunks(other), ""),
    ]
    reg = _registry(_cfg(), results)
    c1 = _run(reg.refresh(force=True)); assert "58433__glm-5.3" in c1
    c2 = _run(reg.refresh(force=True))
    assert "58433__glm-5.3" in c2 and c2["58433__glm-5.3"].state == "ready", "must carry the last-known entry"
    assert reg.registry_stats["read_errors"] == 1
    c3 = _run(reg.refresh(force=True))
    assert "58433__glm-5.3" not in c3, "a file that is genuinely gone is not carried twice"


def test_refresh_partial_chunk_with_sentinel_is_treated_as_read_error():
    good = {"jobid": "58433.PBS_SERVER", "model": "glm-5.3", "served_model_name": "glm-5.3", "host": "h", "port": 1,
            "state": "ready", "started_at": "x", "group": "gateway-admin", "reg_file": "58433.json"}
    partial = '{"jobid": "58433.g{"_read_error": "/reg/58433.json"}\n---END---\n'
    reg = _registry(_cfg(), [(0, _chunks(good), ""), (0, partial, "")])
    _run(reg.refresh(force=True))
    c2 = _run(reg.refresh(force=True))
    assert "58433__glm-5.3" in c2 and reg.registry_stats["read_errors"] == 1


# ---------------------------------------------------------------- v0.3.14 follow-ups

def test_retry_after_unknown_owner_block_routes_to_that_worker():
    """59510-shaped: owner group dropped from config. The guard blocks the submit AND
    the retry lookup must still find the healthy worker instead of 503-ing."""
    cfg = _cfg(groups=("lab-b", "default-group"), sharing={"lab-b": {"lab-b"}})
    scrape = _chunks({"jobid": "58433.PBS_SERVER", "model": "glm-5.3", "served_model_name": "glm-5.3",
                      "host": "10.0.0.9", "port": 30000, "state": "ready", "started_at": "x",
                      "group": "gateway-admin", "idle_timeout_minutes": 0})
    def exec_remote(argv, **kw):
        return (0, "58433\n", "") if "qstat" in " ".join(argv) else (0, scrape, "")
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(side_effect=exec_remote)))
    reg._forwards[("glm-5.3", "gateway-admin")] = LocalForward(local_port=1, served_name="glm-5.3", worker=_wi("58433"))
    reg._submit = AsyncMock(side_effect=AssertionError("must not submit"))
    reg._open_forward = AsyncMock(side_effect=lambda served, w: LocalForward(local_port=1, served_name=served, worker=w))
    assert reg._accept_for_retry("glm-5.3", {"lab-b"}) == {"lab-b", "gateway-admin"}
    fwd = _run(reg.ensure_ready(SimpleNamespace(served_name="glm-5.3", name="glm-5.3"), SimpleNamespace(name="lab-b")))
    assert fwd.worker.jobid == "58433.PBS_SERVER"


def test_scrape_skips_are_counted_not_silent():
    good = {"jobid": "1.PBS_SERVER", "model": "m", "served_model_name": "m", "host": "h", "port": 1, "state": "ready",
            "started_at": "x", "group": "g", "reg_file": "1.json"}
    out = _chunks(good, {"model": "no-jobid"}) + "{not json\n---END---\n"
    reg = _registry(_cfg(), [(0, out, "")])
    c = _run(reg.refresh(force=True))
    assert list(c) == ["1__m"] and reg.registry_stats["bad_chunks"] == 2
