"""B4 follow-up (owner decision 2026-10-23, docs/B2_SLOTS.md section 3a): the priority cost of a
request whose gateway died survives the crash. Unit level (the store is test_b4_crash_charge_pg.py).

  FORMULA    prompt estimate + the in-flight charge, capped at the weighted output asked for
  ONCE       records that name their request count once per request: reported usage replaces
             any estimate, the larger of two estimates counts, in every arrival order;
             re-reads change nothing; unreported usage rows do not replace an estimate;
             estimates without a request id keep the old behaviour
  ACQUIRE    a scheme request's slot carries numbers only (request id, group, prompt estimate,
             max_tokens, charge), never content
  LEDGER     the local estimate table gains request_id (an old file is migrated)
"""
import itertools
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from llm_gateway.priority import PriorityTracker, parse_settings

NOW = time.time()
KEY = ("scheme-users", "acct-1", "glm-5.3")


def _t():
    cfg = SimpleNamespace(priority=parse_settings({"mode": "enforce", "groups": ["scheme-users"]}),
                          admission_opt_out_groups=(), groups={"scheme-users": None},
                          shared_worker_groups=lambda g: (g,))
    t = PriorityTracker(cfg)
    t.local_source = "gw-a"
    return t


# ------------------------------------------------------------------ formula
@pytest.mark.parametrize("prompt,max_tokens,want", [
    (1000, None, 21000),          # unknown output: the in-flight charge
    (1000, 100, 1400),            # capped at 4 x max_tokens
    (1000, 100000, 21000),
    (0, None, 20000),
])
def test_crash_charge(prompt, max_tokens, want):
    assert _t().crash_charge(prompt, max_tokens) == want


@pytest.mark.parametrize("body,want", [
    (b'{"max_tokens": 64}', 64), (b'{"max_completion_tokens": 7}', 7), (b'{"max_output_tokens": 9}', 9),
    (b'{"max_tokens": true}', None), (b'{"max_tokens": 0}', None), (b'{}', None), (b'not json', None),
    (b'[1]', None), (None, None),
])
def test_requested_max_tokens(body, want):
    assert PriorityTracker.requested_max_tokens(body) == want


# ------------------------------------------------------------------ one record per request
def _usage(pid, ref, quality="reported", prompt=100, completion=10):
    return (pid, "gw-a", pid, NOW, "acct-1", "scheme-users", "glm-5.3", prompt, completion, 0, ref, quality)


def _slot_est(pid, ref, tokens=21000):
    return (pid, "slot", 900 + pid, NOW, "acct-1", "scheme-users", "glm-5.3", tokens, ref, "slot_release")


def _own_est(rid, ref, tokens=3000):
    return (rid, NOW, "scheme-users", "acct-1", "glm-5.3", tokens, ref)


FEEDS = {
    "slot": lambda t: t.ingest_shared_estimates([_slot_est(1, "req_1")], now=NOW),
    "own": lambda t: t.ingest_estimates([_own_est(1, "req_1")], now=NOW),
    "usage": lambda t: t.ingest_shared([_usage(1, "req_1")], now=NOW),
}


@pytest.mark.parametrize("order", list(itertools.permutations(FEEDS)))
def test_reported_usage_replaces_every_estimate_in_any_order(order):
    t = _t()
    for name in order:
        FEEDS[name](t)
    assert t.score(KEY, NOW) == pytest.approx(140)               # 100 + 4 x 10


@pytest.mark.parametrize("order", [("slot", "own"), ("own", "slot")])
def test_of_two_estimates_the_larger_counts(order):
    t = _t()
    for name in order:
        FEEDS[name](t)
    assert t.score(KEY, NOW) == pytest.approx(21000)
    for name in order:                                           # re-reads change nothing
        FEEDS[name](t)
    assert t.score(KEY, NOW) == pytest.approx(21000)


def test_an_unreported_usage_row_does_not_replace_the_estimate():
    t = _t()
    FEEDS["slot"](t)
    t.ingest_shared([_usage(1, "req_1", quality="unreported", prompt=0, completion=0)], now=NOW)
    assert t.score(KEY, NOW) == pytest.approx(21000)


def test_estimates_without_a_request_id_keep_adding_up():
    t = _t()
    t.ingest_estimates([(1, NOW, "scheme-users", "acct-1", "glm-5.3", 500),
                        (2, NOW, "scheme-users", "acct-1", "glm-5.3", 700)], now=NOW)
    assert t.score(KEY, NOW) == pytest.approx(1200)


# a mirror row read before an earlier backfill's missing request_id was repaired (review of 41cc5fe)
def _shared_own(pid, src_id, ref, tokens=40_000, ts=NOW):
    return (pid, "gw-a", src_id, ts, "acct-1", "scheme-users", "glm-5.3", tokens, ref, None)


@pytest.mark.parametrize("usage_first", [True, False])
def test_an_estimate_read_without_its_request_id_converges_once_the_id_appears(usage_first):
    t = _t()
    t.local_source = "gw-b"
    usage = lambda: t.ingest_shared([_usage(1, "req_r", prompt=300_000, completion=0)], now=NOW)
    if usage_first:
        usage()
    t.ingest_shared_estimates([_shared_own(5, 9, None)], now=NOW)          # the lossy copy: counted plain
    if not usage_first:
        usage()
    assert t.score(KEY, NOW) == pytest.approx(340_000)                      # double: what the review saw
    for _ in range(2):                                                      # the repaired row, re-read twice
        t.ingest_shared_estimates([_shared_own(5, 9, "req_r")], now=NOW)
    assert t.score(KEY, NOW) == pytest.approx(300_000)                      # usage replaced it, once
    assert t.accounting["estimates_reidentified"] == 1
    hl = t.settings.half_life_seconds
    assert t.score(KEY, NOW + hl) == pytest.approx(150_000)                 # nothing left behind to decay


def test_a_local_estimate_read_after_its_lossy_shared_copy_counts_per_request():
    t = _t()                                                                # local_source gw-a
    t.ingest_shared_estimates([_shared_own(5, 9, None, tokens=3_000)], now=NOW)
    t.ingest_estimates([(9, NOW, "scheme-users", "acct-1", "glm-5.3", 3_000, "req_l")], now=NOW)
    t.ingest_shared_estimates([_slot_est(6, "req_l", tokens=21_000)], now=NOW)
    assert t.score(KEY, NOW) == pytest.approx(21_000)                       # the larger of the two, once


def test_usage_read_without_its_request_id_later_replaces_the_estimate():
    t = _t()
    FEEDS["slot"](t)
    t.ingest_shared([_usage(1, None)], now=NOW)                             # first read: no request id
    assert t.score(KEY, NOW) == pytest.approx(21_000 + 140)
    t.ingest_shared([_usage(1, "req_1")], now=NOW)                          # the repaired copy
    assert t.score(KEY, NOW) == pytest.approx(140)


def test_one_record_per_request_scores_as_before_request_ids():
    """Slots off (today): each request leaves reported usage OR an unreported usage row plus
    one estimate, so naming the request changes no score at deploy (v0.7.0 release notes)."""
    def feed(t, named):
        ref = (lambda i: f"req_{i}") if named else (lambda i: None)
        usage, ests = [], []
        for i in range(1, 41):
            ts = NOW - 97 * i
            if i % 3:
                usage.append((i, ts, "acct-1", "scheme-users", "glm-5.3", 800 + i, 50 + i, 100, ref(i), "reported"))
            else:
                usage.append((i, ts, "acct-1", "scheme-users", "glm-5.3", 0, 0, 0, ref(i), "unreported"))
                ests.append((i, ts, "scheme-users", "acct-1", "glm-5.3", 2000 + i, ref(i)))
        t.ingest(usage, now=NOW)
        t.ingest_estimates(ests, now=NOW)
        return t
    named, before = feed(_t(), True), feed(_t(), False)
    for later in (0, 1800, 7200):
        assert named.score(KEY, NOW + later) == pytest.approx(before.score(KEY, NOW + later))
    assert named.accounting["estimates_superseded"] == 0
    assert named.table(now=NOW) == before.table(now=NOW)


def test_slot_release_charges_are_labelled_decay_and_age_out():
    t = _t()
    t.ingest_shared_estimates([_slot_est(1, "req_1")], now=NOW)
    assert t.accounting["slot_release_estimates"] == 1 and t.accounting["slot_release_tokens"] == 21000
    hl = t.settings.half_life_seconds
    assert t.score(KEY, NOW + hl) == pytest.approx(10500)        # the existing decay policy
    assert any(r["user"] == "acct-1" and r["score"] == 21000 for r in t.table(now=NOW))
    t.prune(now=NOW + 100 * hl)
    assert t._req_est == {} and t._req_by_key == {} and t.score(KEY, NOW + 100 * hl) == 0


# ------------------------------------------------------------------ the slot carries numbers only
from test_rbac import client, hdr, test_env  # noqa: E402,F401 (fixtures)
from test_scheme_b1 import scheme_client, _row  # noqa: E402,F401 (fixtures)
from test_b2_slots import fake, slot_app, _chat  # noqa: E402,F401 (fixtures)


def test_a_scheme_slot_carries_the_charge_inputs_and_no_content(slot_app, fake):
    secret = "the prompt text must never reach the slot store"
    r = slot_app.env.c.post("/v1/chat/completions", headers=hdr(slot_app.a),
                            json={"model": "glm-5.2", "max_tokens": 64,
                                  "messages": [{"role": "user", "content": secret}]})
    assert r.status_code == 200
    got = fake.last_charge
    assert set(got) == {"grp", "request_ref", "est_prompt_tokens", "est_max_tokens", "est_tokens"}
    assert got["grp"] == "scheme-users" and got["est_max_tokens"] == 64
    assert got["est_tokens"] == got["est_prompt_tokens"] + 256 and got["est_prompt_tokens"] > 0
    assert got["request_ref"] and secret not in json.dumps(got)


# ------------------------------------------------------------------ local ledger
def test_the_local_estimate_table_gains_request_id(tmp_path):
    from llm_gateway.usage import UsageDB
    p = tmp_path / "usage.db"
    con = sqlite3.connect(p)                                     # a pre-B4 file
    con.executescript("CREATE TABLE priority_estimates (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, "
                      "grp TEXT NOT NULL, user TEXT NOT NULL, model TEXT NOT NULL, tokens INTEGER NOT NULL);"
                      "INSERT INTO priority_estimates (ts, grp, user, model, tokens) VALUES (1, 'g', 'u', 'm', 5);")
    con.close()
    db = UsageDB(p)
    db.record_estimate(group="g", user="u", model="m", tokens=7, request_id="req_x")
    rows = db.estimates_after(0, 0)
    assert [r[5:] for r in rows] == [(5, None), (7, "req_x")]


# review of 1a4c668, finding 2: equal-cost estimates dated differently kept the first arrival's date
def _est_feeds(records):
    """records: (kind, cost, age seconds) for ONE request -> feed callables."""
    feeds = []
    for i, (kind, cost, age) in enumerate(records):
        if kind == "slot":
            row = list(_slot_est(10 + i, "req_t", cost))
            row[3] = NOW - age
            feeds.append(lambda t, row=tuple(row): t.ingest_shared_estimates([row], now=NOW))
        else:
            row = list(_own_est(10 + i, "req_t", cost))
            row[1] = NOW - age
            feeds.append(lambda t, row=tuple(row): t.ingest_estimates([row], now=NOW))
    return feeds


@pytest.mark.parametrize("records,expect", [
    ([("slot", 21000, 300), ("own", 21000, 0)], 21000 * 0.5 ** (300 / 3600)),       # the reviewer's case
    ([("slot", 21000, 0), ("own", 21000, 300)], 21000 * 0.5 ** (300 / 3600)),
    ([("slot", 21000, 300), ("own", 21000, 0), ("own", 9000, 900)], 21000 * 0.5 ** (300 / 3600)),
    ([("slot", 8000, 600), ("own", 21000, 60), ("slot", 21000, 30)], 21000 * 0.5 ** (60 / 3600)),
])
def test_the_kept_estimate_and_its_date_do_not_depend_on_arrival_order(records, expect):
    feeds = _est_feeds(records)
    scores = set()
    for order in itertools.permutations(range(len(feeds))):
        t = _t()
        for i in order:
            feeds[i](t)
        scores.add(round(t.score(KEY, NOW), 6))
    assert len(scores) == 1 and scores.pop() == pytest.approx(expect)
