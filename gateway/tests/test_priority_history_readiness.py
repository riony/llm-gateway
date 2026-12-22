"""History readiness (docs/PRIORITY_HISTORY_READINESS.md): in enforce, a caller's level reaches a
worker only while the history behind it is complete and current. Unit level, fixed clock; the
two-gateway Postgres cases are test_priority_history_pg.py.

  START      not ready until the local ledger was read to its end and, with a shared history,
             a complete FULL pass; an empty or partial read proves nothing
  COVERAGE   a pass whose snapshot holds window rows it never read is incomplete: not ready,
             the next pass is full and due at once; a later page success alone never restores
  FAILURE    a failed pass keeps the rows it read for scoring, makes history not ready and the
             next pass full; recovery needs a complete full pass, not an incremental one
  AGE        local, shared and full-pass ages each remove readiness on their own
  SOURCES    every other gateway with rows in the window, or an audit inside it, must have a
             verified mirror no older than the budget; this host, crash charges and rows
             without a source are never asked for one
  FALLBACK   not ready in enforce: every request on a managed worker gets the neutral base,
             the permanent user's too; nothing is injected; scheme requests are refused
  INFLIGHT   equal durable history gives equal scores on two gateways; in-flight requests are
             each gateway's own and add to its decision only
"""
import logging
from types import SimpleNamespace

import pytest

from llm_gateway import priority as P
from llm_gateway.priority import PriorityTracker
from test_v0362_priority import T0, _Cfg, _spec

SINCE = int(T0 - P.REBUILD_HALF_LIVES * 3600)
WORKER = SimpleNamespace(priority_scheduling=True, worker_key=True, group="gateway-admin", jobid="91001.PBS_SERVER")
SG = _spec()


def _t(shared=True, **kw):
    t = PriorityTracker(_Cfg(mode=kw.pop("mode", "enforce"), models=("glm-5.2",),
                             permanent_users=("svc-llmgw",), **kw))
    t.local_source = "gw-a"
    t.shared_expected = shared
    return t


def _usage(pid, src, src_id, ts=T0 - 60, user="heavy", prompt=10**7):
    return (pid, src, src_id, int(ts), user, "gateway-admin", "glm-5.2", prompt, 0, 0, None, "reported")


def _audit(ct=T0 - 20, checked=T0 - 5):
    return {"gateway_id": "x.1", "checked_at": int(checked), "cut": int(ct or checked), "current_through": ct,
            "local_usage": 1, "pg_usage": 1, "local_estimates": 0, "pg_estimates": 0}


def _cover(usage=None, estimates=None, sources=None):
    return {"usage": usage or {}, "estimates": estimates or {}, "sources": sources or {}}


def _pass(t, rows, cover, now=T0):
    """One shared pass as priority_sync.shared_pass applies it: plan, read, check."""
    after, since, full = t.shared_query(now)
    t.shared_begin(full=full, since=since)
    t.ingest_shared(rows, now=now)
    t.shared_pass_ok(full=full, pages=1, read=len(rows), added=0, now=now, coverage=cover, since=since)
    return full


def _ready_tracker(now=T0):
    t = _t()
    t.local_read_ok(now)
    rows = [_usage(1, "gw-b", 7)]
    assert _pass(t, rows, _cover({"gw-b": 1}, sources={"gw-b": _audit(ct=now - 20)}), now)
    assert t.history_ready(now), t.history_reason(now)
    return t


# ------------------------------------------------------------------ start
def test_a_fresh_gateway_is_not_ready_until_its_ledger_was_read_to_the_end():
    t = _t(shared=False)
    assert not t.history_ready(T0) and "local" in t.readiness["reason"]
    t.local_read_ok(T0)
    assert t.history_ready(T0)


def test_with_shared_history_it_waits_for_a_complete_full_pass():
    t = _t()
    t.local_read_ok(T0)
    assert not t.history_ready(T0) and "full pass" in t.readiness["reason"]
    assert _pass(t, [], _cover())                                  # the first pass is full
    assert t.history_ready(T0)


def test_pages_without_a_snapshot_check_never_count_for_readiness():
    t = _t()
    t.local_read_ok(T0)
    after, since, full = t.shared_query(T0)
    t.shared_pass_ok(full=full, pages=1, read=0, added=0, now=T0)   # no coverage
    assert t.history["shared"]["ok"] and not t.history["shared"]["complete"]
    assert not t.history_ready(T0)


# ------------------------------------------------------------------ coverage
def test_a_row_the_snapshot_holds_but_the_pass_missed_makes_history_incomplete():
    t = _ready_tracker()
    now = T0 + P.SHARED_INTERVAL_SECONDS
    # an incremental pass reads row 3 but the snapshot holds 3 rows of gw-b in the window
    # (row 2 committed late, below the cursor's overlap)
    assert not _pass(t, [_usage(3, "gw-b", 9, ts=now - 5)], _cover({"gw-b": 3}, sources={"gw-b": _audit(ct=now - 20)}), now)
    assert not t.history_ready(now) and t.history["shared"]["gaps"] == {"usage:gw-b": 1}
    assert t.shared_reason == "coverage" and t.shared_due(now)     # at once, not in 30 s
    assert t.shared_query(now)[2] is True                          # and FULL


def test_the_full_pass_reads_the_whole_snapshot_and_restores_readiness():
    t = _ready_tracker()
    now = T0 + P.SHARED_INTERVAL_SECONDS
    _pass(t, [_usage(3, "gw-b", 9, ts=now - 5)], _cover({"gw-b": 3}, sources={"gw-b": _audit(ct=now - 20)}), now)
    rows = [_usage(1, "gw-b", 7), _usage(2, "gw-b", 8, ts=now - 50), _usage(3, "gw-b", 9, ts=now - 5)]
    t.local_read_ok(now + 1)
    assert _pass(t, rows, _cover({"gw-b": 3}, sources={"gw-b": _audit(ct=now - 20)}), now + 1)
    assert t.history_ready(now + 1) and t.history["shared"]["gaps"] == {}


def test_an_incomplete_full_pass_makes_the_next_pass_full_but_not_at_once():
    t = _ready_tracker()
    now = T0 + P.SHARED_RECONCILE_SECONDS                          # a scheduled full pass ...
    t.local_read_ok(now)
    assert _pass(t, [], _cover({"gw-b": 2}, sources={"gw-b": _audit(ct=now - 20)}), now)
    assert not t.history_ready(now)                                # ... that came back short
    assert not t.shared_due(now + 1) and t.shared_query(now + 30)[2] is True


def test_a_gap_in_estimates_counts_like_a_gap_in_usage():
    t = _ready_tracker()
    now = T0 + P.SHARED_INTERVAL_SECONDS
    _pass(t, [], _cover({"gw-b": 1}, estimates={"gw-b": 2}, sources={"gw-b": _audit(ct=now - 20)}), now)
    assert t.history["shared"]["gaps"] == {"estimates:gw-b": 2} and not t.history_ready(now)


def test_rows_that_left_the_window_are_forgotten_and_never_counted_missing():
    t = _ready_tracker()
    later = T0 + P.REBUILD_HALF_LIVES * 3600                       # row 1 (T0 - 60) has left the window
    t.local_read_ok(later)
    _pass(t, [], _cover({}, sources={"gw-b": _audit(ct=later - 20, checked=later - 5)}), later)
    assert t._seen == {} and t.history_ready(later)


# ------------------------------------------------------------------ failure and recovery
def test_a_failed_pass_keeps_its_rows_but_recovery_needs_a_complete_full_pass():
    t = _ready_tracker()
    key = ("gateway-admin", "heavy", "glm-5.2")
    before = t.score(key, T0)
    now = T0 + P.SHARED_INTERVAL_SECONDS
    after, since, full = t.shared_query(now)
    t.shared_begin(full=full, since=since)
    t.ingest_shared([_usage(2, "gw-b", 8, ts=now - 3)], now=now)    # page 1 read, page 2 fails
    t.shared_failed("OperationalError: server closed the connection", now=now)
    assert t.score(key, now) > before * 0.99                       # what was read still counts
    assert not t.history_ready(now) and "OperationalError" in t.readiness["reason"]
    assert t.shared_query(now + 30)[2] is True                     # the retry is FULL
    t2 = _ready_tracker()                                          # an incremental success alone ...
    t2.shared_failed("x", now=now)
    t2._force_full = False
    assert not _pass(t2, [], _cover({"gw-b": 1}, sources={"gw-b": _audit(ct=now - 20)}), now)
    assert not t2.history_ready(now)                               # ... does not restore it


def test_recovery_does_not_oscillate_on_individual_page_successes():
    t = _ready_tracker()
    now = T0 + 40
    t.shared_failed("x", now=now)
    flips = t.readiness["transitions"]
    for i in range(3):                                             # pages read, pass never checked
        t.ingest_shared([_usage(10 + i, "gw-b", 20 + i, ts=now)], now=now + i)
        assert not t.history_ready(now + i)
    assert t.readiness["transitions"] == flips + 1


# ------------------------------------------------------------------ age
@pytest.mark.parametrize("what,limit", [("local", P.READY_LOCAL_SECONDS), ("shared", P.READY_SHARED_SECONDS)])
def test_age_alone_removes_readiness(what, limit):
    t = _ready_tracker()
    if what == "shared":
        t.local_read_ok(T0 + limit + 1)
    assert t.history_ready(T0 + limit - 1) or what == "shared"
    assert not t.history_ready(T0 + limit + 1)


def test_incremental_passes_do_not_stand_in_for_the_full_reconciliation():
    t = _ready_tracker()
    now = T0
    for step in range(1, 30):
        now = T0 + step * 30
        t.local_read_ok(now)
        t._shared_full_at = now                                    # keep every pass incremental
        _pass(t, [], _cover({"gw-b": 1}, sources={"gw-b": _audit(ct=now - 20, checked=now - 5)}), now)
    assert now - T0 > P.READY_FULL_SECONDS
    assert not t.history_ready(now) and "full pass" in t.readiness["reason"]


# ------------------------------------------------------------------ sources
def test_another_gateway_without_a_mirror_audit_is_not_trusted():
    t = _t()
    t.local_read_ok(T0)
    _pass(t, [_usage(1, "gw-b", 7)], _cover({"gw-b": 1}))
    assert not t.history_ready(T0) and t.readiness["reason"] == "source gw-b: no mirror audit"


def test_a_stale_or_failing_mirror_audit_is_not_trusted():
    t = _t()
    t.local_read_ok(T0)
    _pass(t, [_usage(1, "gw-b", 7)], _cover({"gw-b": 1}, sources={"gw-b": _audit(ct=T0 - P.READY_SHARED_SECONDS - 1)}))
    assert not t.history_ready(T0) and "gw-b: mirror not verified" in t.readiness["reason"]
    t2 = _t()
    t2.local_read_ok(T0)
    _pass(t2, [_usage(1, "gw-b", 7)], _cover({"gw-b": 1}, sources={"gw-b": _audit(ct=None)}))
    assert not t2.history_ready(T0)


def test_a_gateway_whose_mirror_never_delivered_is_known_by_its_audit():
    """No rows of gw-b in Postgres proves nothing while gw-b audits (and fails) inside the window."""
    t = _t()
    t.local_read_ok(T0)
    _pass(t, [], _cover({}, sources={"gw-b": _audit(ct=None, checked=T0 - 5)}))
    assert not t.history_ready(T0) and "gw-b" in t.readiness["reason"]


def test_an_audit_older_than_the_window_is_ignored():
    t = _t()
    t.local_read_ok(T0)
    _pass(t, [], _cover({}, sources={"gw-old": _audit(ct=SINCE - 100, checked=SINCE - 100)}))
    assert t.history_ready(T0)


def test_this_host_crash_charges_and_sourceless_rows_need_no_audit():
    t = _t()
    t.local_read_ok(T0)
    rows = [_usage(1, "gw-a", 7), _usage(2, "", None)]
    _pass(t, rows, _cover({"gw-a": 1, "": 1}, estimates={"slot": 0}))
    assert t.history_ready(T0)


# ------------------------------------------------------------------ fallback at the wire
def _decision(t, now, **who):
    return t.decide(group="gateway-admin", model="glm-5.2", now=now, **who)


def test_not_ready_in_enforce_sends_everyone_the_neutral_base():
    t = _t()                                                       # never read: not ready
    perm = _decision(t, T0, user="svc-llmgw", role="owner", superadmin=True)
    heavy = _decision(t, T0, user="heavy", role="member")
    assert perm.priority == 100
    assert t._wire_level(SG, perm, WORKER) == 20                   # permanent loses preemption too
    assert t._wire_level(SG, heavy, WORKER) == 20
    assert t.injected == 0 and t.readiness["fallbacks"] == 2


def test_ready_in_enforce_sends_the_callers_level():
    t = _ready_tracker()
    heavy = _decision(t, T0, user="heavy", role="member")
    assert heavy.priority < 20
    assert t._wire_level(SG, heavy, WORKER) == heavy.priority and t.injected == 1
    assert t.readiness["fallbacks"] == 0


def test_observe_mode_is_unchanged_and_counts_no_fallback():
    t = _t(mode="observe")
    d = _decision(t, T0, user="heavy", role="member")
    assert t._wire_level(SG, d, WORKER) == 20 and t.readiness["fallbacks"] == 0


def test_the_body_carrier_gets_the_neutral_base_while_not_ready():
    import json
    t = _t()
    d = _decision(t, T0, user="svc-llmgw", role="owner", superadmin=True)
    out = t.body_for(b'{"model":"glm-5.2","messages":[],"priority":999}', spec=SG,
                     path="v1/chat/completions", group="gateway-admin", decision=d, worker=WORKER)
    assert json.loads(out)["priority"] == 20


def test_scheme_requests_are_refused_never_sent_at_the_neutral_base():
    cfg = _Cfg(mode="enforce", models=("glm-5.2",), groups=("gateway-admin", "scheme-users"))
    cfg.groups["scheme-users"] = None
    t = PriorityTracker(cfg)
    d = t.decide(user="acct-1", role=None, group="scheme-users", model="glm-5.2", scheme=True, now=T0)
    why = t.scheme_refusal(spec=SG, path="v1/chat/completions", group="scheme-users", decision=d, worker=WORKER)
    assert why and "current priority history" in why and t.readiness["scheme_refused"] == 1
    t.local_read_ok()
    assert t.scheme_refusal(spec=SG, path="v1/chat/completions", group="scheme-users", decision=d,
                            worker=WORKER) is None


def test_transitions_are_logged_once(caplog):
    t = _ready_tracker()
    caplog.set_level(logging.INFO, logger="llm_gateway.priority")
    caplog.clear()
    for i in range(3):
        t.history_ready(T0 + P.READY_SHARED_SECONDS + 1 + i)
    t.local_read_ok(T0 + 200)
    _pass(t, [], _cover({"gw-b": 1}, sources={"gw-b": _audit(ct=T0 + 180, checked=T0 + 195)}), T0 + 200)
    for i in range(3):
        t.history_ready(T0 + 200 + i)
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("NOT READY" in m for m in msgs) == 1 and sum(m.endswith("READY") and "NOT" not in m for m in msgs) == 1


# ------------------------------------------------------------------ two gateways, same history
def test_equal_durable_history_gives_equal_scores_and_inflight_stays_local():
    a, b = _t(), _t()
    b.local_source = "gw-b"
    rows = [_usage(i, "gw-a" if i % 2 else "gw-b", 100 + i, ts=T0 - 7 * i, prompt=10**5 * i) for i in range(1, 9)]
    for t, order in ((a, rows), (b, list(reversed(rows)))):
        t.ingest_shared(order, now=T0)
    key = ("gateway-admin", "heavy", "glm-5.2")
    assert a.score(key, T0) == pytest.approx(b.score(key, T0), abs=1e-6)
    d_a, _h = a.reserve(user="heavy", role="member", group="gateway-admin", model="glm-5.2", now=T0)
    d_b = b.decide(user="heavy", role="member", group="gateway-admin", model="glm-5.2", now=T0)
    assert a.score(key, T0) == pytest.approx(b.score(key, T0), abs=1e-6)   # durable history: equal
    assert a.decide(user="heavy", role="member", group="gateway-admin", model="glm-5.2", now=T0).inflight == 1
    assert d_b.inflight == 0                                              # A's request is A's own


def test_health_reports_readiness_without_user_names():
    t = _t()
    st = t.status()["readiness"]
    assert st["ready"] is False and st["required_shared"] is True and "budgets" in st
    assert "heavy" not in str(st) and "operator" not in str(st)
