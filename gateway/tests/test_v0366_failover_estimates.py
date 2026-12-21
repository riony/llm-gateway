"""v0.3.66: (1) a standby never promotes while its own cluster SSH is down; (2) request-
priority estimates are mirrored to Postgres and read back by identity, so they survive
a cross-host failover (the last durability gate before priority enforce).

(1) Failover completeness (2026-10-11): the STANDBY_HOST standby's cluster SSH was broken
for six days after the 10-02 upgrade. A standby that cannot reach the cluster cannot
serve a single worker, and if it cannot reach the peer either, its own network is the
likelier fault: promotion is HELD until SSH is healthy, logged once, shown on /health.
"""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_gateway import failover as fo
from llm_gateway.priority import PriorityTracker
from llm_gateway.usage import UsageDB
from test_v0362_priority import T0, _Cfg


def _app(ok, age=1.0, remote=(0, "", "")):
    """remote: what a round trip through the master returns, or an exception to raise."""
    ex = AsyncMock(side_effect=remote) if isinstance(remote, BaseException) else AsyncMock(return_value=remote)
    return SimpleNamespace(state=SimpleNamespace(
        ssh_status={"ok": ok, "at": time.monotonic() - age, "error": None if ok else "control master check failed"},
        ssh_probe_seconds=15, ssh=SimpleNamespace(exec_remote=ex)))


def _cfg():
    return SimpleNamespace(postgres_dsn="postgresql://test@127.0.0.1:1/test", passive=True, failover_peer_health_url="http://peer/health",
                           failover_check_interval_seconds=2, failover_promote_after_seconds=0,
                           failover_demote_after_seconds=999, load_groups=lambda: None)


def _run_loop(app, cfg, ticks=2):
    async def go():
        stop = asyncio.Event()
        n = {"i": 0}

        async def peer_down(url):
            n["i"] += 1
            if n["i"] > ticks:
                stop.set()
            return False
        with patch("llm_gateway.job_control.probe_writable", AsyncMock()), patch.object(fo, "_peer_healthy", peer_down), patch.object(fo, "write_role_file"), \
             patch.object(fo, "_tick_wait", AsyncMock(return_value=None)):
            await fo.failover_loop(app, cfg, stop)
    asyncio.run(go())


def test_a_standby_with_its_own_ssh_down_does_not_promote():
    app, cfg = _app(ok=False), _cfg()
    _run_loop(app, cfg)
    assert cfg.passive is True
    st = app.state.failover_status
    assert st["promoted"] is False and st["held"].startswith("own cluster SSH is down")


def test_a_stale_ssh_probe_holds_too_and_a_healthy_one_promotes():
    app, cfg = _app(ok=True, age=600), _cfg()                 # probe 10 min old: unknown
    _run_loop(app, cfg)
    assert cfg.passive is True and app.state.failover_status["held"].startswith("own cluster SSH probe is stale")
    app, cfg = _app(ok=True), _cfg()
    _run_loop(app, cfg)
    st = app.state.failover_status
    assert cfg.passive is False and (st["promoted"], st["held"]) == (True, None) and st["remote"]["ok"] is True
    app.state.ssh.exec_remote.assert_awaited_with(["true"], timeout=fo.REMOTE_CHECK_SECONDS)


def test_a_hold_is_logged_once_not_every_tick(caplog):
    app, cfg = _app(ok=True, age=600), _cfg()
    with caplog.at_level("CRITICAL", logger="llm_gateway.failover"):
        _run_loop(app, cfg, ticks=5)
    assert sum("NOT promoting" in r.message for r in caplog.records) == 1


def test_estimates_are_mirrored_with_their_rowid(tmp_path):
    db = UsageDB(tmp_path / "u.db")
    db.pg = MagicMock()
    db.record_estimate(group="gateway-admin", user="u", model="m", tokens=1800)
    kw = db.pg.record_estimate.call_args.kwargs
    rid = db.estimates_after(0, 0)[-1][0]
    assert (kw["src_id"], kw["tokens"], kw["group"], kw["user"]) == (rid, 1800, "gateway-admin", "u")


def test_the_writer_sql_keys_estimates_by_source_identity():
    from llm_gateway.db import PgWriter
    w = PgWriter(dsn="", gateway_id="STANDBY_HOST.123")
    with patch.object(w, "_put") as put:
        w.record_estimate(ts=1, group="g", user="u", model="m", tokens=5, src_id=9)
    sql, params = put.call_args.args
    assert "insert into priority_estimates" in sql and "on conflict (src_gateway, src_id)" in sql
    assert params[-3:] == ("STANDBY_HOST", 9, None)                     # + request_id (B4 follow-up)


def test_a_mirrored_estimate_and_its_local_copy_count_once():
    tr = PriorityTracker(_Cfg())
    tr.local_source = "STANDBY_HOST"
    tr.ingest_estimates([(7, T0, "gateway-admin", "u", "m", 1800)], now=T0)              # read locally first
    shared = [(31, "STANDBY_HOST", 7, T0, "u", "gateway-admin", "m", 1800),                   # its mirrored copy
              (32, "gateway-a", 7, T0, "u", "gateway-admin", "m", 500),                # the OTHER host's #7
              (33, "gateway-a", 8, T0, "x", "course-101", "m", 10**9)]                  # never scored
    assert tr.ingest_shared_estimates(shared, now=T0) == 1
    assert tr.score(("gateway-admin", "u", "m"), T0) == 2300 and tr.shared_est_cursor == 33
    assert tr.ingest_shared_estimates(shared, now=T0) == 0                             # a re-read is free


def test_a_promoted_standby_gets_the_primarys_estimates(tmp_path):
    """The failover case the gate is about: the standby's own ledger has none of the
    primary's estimates; the shared pass brings them in."""
    tr = PriorityTracker(_Cfg())
    tr.local_source = "STANDBY_HOST"
    after_u, since, full = tr.shared_query(now=T0)
    assert full and tr.shared_est_after() == 0
    tr.ingest_shared_estimates([(1, "gateway-a", 4, T0 - 60, "u", "gateway-admin", "m", 2_000_000)], now=T0)
    assert tr.decide(user="u", role="member", group="gateway-admin", model="m", now=T0).priority == 10



# review of 77ce7a6 (2026-10-12) -----------------------------------------------
def test_a_live_master_with_dead_remote_sessions_does_not_promote_then_recovers():
    """`ssh -O check` only proves the local master answers; the bounded round trip
    proves remote sessions work. Black-holed transport: hold. Recovery: promote."""
    app, cfg = _app(ok=True, remote=TimeoutError("remote transport blackholed")), _cfg()
    _run_loop(app, cfg)
    st = app.state.failover_status
    assert cfg.passive is True and st["promoted"] is False
    assert st["held"].startswith("cluster round trip timed out") and st["remote"]["ok"] is False
    app.state.ssh.exec_remote = AsyncMock(return_value=(255, "", "Connection closed"))
    _run_loop(app, cfg)
    assert cfg.passive is True and app.state.failover_status["held"] == "cluster round trip failed (rc=255)"
    app.state.ssh.exec_remote = AsyncMock(return_value=(0, "", ""))                  # recovered
    _run_loop(app, cfg)
    assert cfg.passive is False and app.state.failover_status["promoted"] is True


def test_the_round_trip_is_bounded():
    async def hang(*a, **k):
        await asyncio.Event().wait()
    app = _app(ok=True)
    app.state.ssh.exec_remote = hang
    with patch.object(fo, "REMOTE_CHECK_SECONDS", 0.05):
        ok, why = asyncio.run(fo._remote_round_trip(app))
    assert ok is False and "timed out" in why


def test_a_dropped_mirror_write_and_preupgrade_estimates_are_reconciled(tmp_path):
    """The reviewer's two cases: a full mirror queue drops the write; an estimate saved
    before the mirror existed is never offered. The 60 s reconcile pushes both."""
    from llm_gateway.db import PgWriter
    db = UsageDB(tmp_path / "u.db")
    db.record_estimate(group="gateway-admin", user="u", model="m", tokens=2_000_000)    # pre-upgrade: no mirror
    w = PgWriter(dsn="postgresql://fake@127.0.0.1:1/fake", queue_max=1, gateway_id="primary.1")
    w._q = asyncio.Queue(maxsize=1); w._q.put_nowait(("occupied", ()))
    db.pg = w
    db.record_estimate(group="gateway-admin", user="u", model="m", tokens=7)            # dropped: queue full
    assert w.dropped == 1
    pushed = {}

    async def fake_reconcile(dsn, src, rows):
        pushed.update({r[0]: r for r in rows})
        return {"local": len(rows), "present": 0, "pushed": len(rows)}
    tr = PriorityTracker(_Cfg()); tr.local_source = "primary"
    rows = db.estimates_after(0, tr.window_start())
    res = asyncio.run(fake_reconcile("dsn", tr.local_source, rows))
    tr.mirror_ok(res)
    assert sorted(pushed) == [1, 2] and tr.history["estimate_mirror"]["pending"] == 0


def test_mirror_status_is_reported_apart_from_durability():
    tr = PriorityTracker(_Cfg())
    h = tr.status()["history"]
    assert h["estimates_durable"] == "this host (sqlite)" and h["estimate_mirror"] is None
    assert h["estimate_reconcile_interval_seconds"] == 60          # a cadence, not a loss bound
    tr.mirror_started()
    tr.mirror_failed("OperationalError: connection refused", pending=12)
    m = tr.status()["history"]["estimate_mirror"]
    assert (m["ok"], m["pending"]) == (False, 12)
    assert tr.mirror_due(time.time() + 61) and not tr.mirror_due(time.time())
