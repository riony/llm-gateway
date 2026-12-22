"""History readiness with two gateways against a throwaway loopback Postgres (CI job test-postgres;
docs/PRIORITY_HISTORY_READINESS.md). Each gateway is its real parts: a SQLite ledger, its Postgres
mirror writer (PgWriter), a PriorityTracker and the reads of priority_sync -- the functions the
gateway's ledger loop runs. Failures are injected into the test connections only.

  CONVERGE   both gateways' usage, estimates and a later reported usage of the same request,
             read in different orders: one record set, equal scores at a fixed time, both ready
  REPLAY     a pass that fails on a later page keeps what it read, is not ready and sends the
             neutral base; the following full pass restores readiness
  STALL      a gateway whose mirror stops delivering is trusted only up to its last verified
             audit: past the budget the other gateway is not ready, and a row that never reached
             Postgres keeps it so until it is there; an idle gateway stays verified
  ORDER      a row committed out of id order, below the incremental pass's overlap, is seen as a
             gap by the next pass's snapshot, which forces a full pass; counted once
  DENIED     the history reader losing SELECT on the audit table while the writer still writes:
             not ready, the error visible
  OUTAGE     history reads failing (closed port) make it not ready at once; the next complete
             full pass after they return restores it; a restart starts not ready
  CHARGE     crash charges (source 'slot') need no audit and count once on both gateways
  GAPS       `gateway-admin pg-mirror-gaps` lists exactly the rows behind an unmatched audit,
             read-only; after the reviewed repair it lists none and the audit matches
  REPAIR     the documented repair is the real `gateway-admin pg-backfill` command: it keeps an
             estimate's request id, restores one an earlier backfill dropped, and a gateway that
             already counted the id-less copy converges at its next full pass (review of 41cc5fe)
"""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from test_db import DSN, _psql

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")

KEY = ("gateway-admin", "heavy", "glm-5.2")
WORKER = SimpleNamespace(priority_scheduling=True, worker_key=True, group="gateway-admin", jobid="91001.PBS_SERVER")
SG = SimpleNamespace(served_name="glm-5.2", backend_name="sglang")


@pytest.fixture(autouse=True)
def clean():
    from llm_gateway.db import migrate
    assert migrate(DSN) >= 14
    _psql("truncate usage, priority_estimates, priority_sources")


@pytest.fixture
def loop():
    lp = asyncio.new_event_loop()
    yield lp
    lp.close()


class Gateway:
    def __init__(self, name, tmp_path, loop, *, page_rows=20000):
        from llm_gateway.db import PgWriter
        from llm_gateway.priority import PriorityTracker
        from llm_gateway.usage import UsageDB
        from test_v0362_priority import _Cfg
        self.loop, self.page_rows, self.history_dsn = loop, page_rows, DSN
        self.db = UsageDB(tmp_path / f"{name}.db")
        self.pg = PgWriter(dsn=DSN, gateway_id=f"{name}.1")
        self.db.pg = self.pg
        loop.run_until_complete(self.pg.start())
        self.tr = self.new_tracker()
        self.reads = {}

    def new_tracker(self):
        from llm_gateway.priority import PriorityTracker
        from test_v0362_priority import _Cfg
        tr = PriorityTracker(_Cfg(mode="enforce", models=("glm-5.2",), permanent_users=("svc-llmgw",)))
        tr.local_source = self.pg.src_gateway
        tr.shared_expected = True
        return tr

    def use(self, user="heavy", prompt=200_000, completion=0, quality="reported", ref=None, estimate=None):
        """One request served here: its usage row (and estimate), mirrored."""
        self.db.record(user=user, group="gateway-admin", token_prefix="lgw_test", model="glm-5.2",
                       prompt_tokens=prompt, completion_tokens=completion, cached_tokens=0, latency_ms=5,
                       status=200, request_id=ref, usage_quality=quality)
        if estimate is not None:
            self.db.record_estimate(group="gateway-admin", user=user, model="glm-5.2", tokens=estimate,
                                    request_id=ref)
        self.flush()

    def flush(self, timeout=10.0):
        async def go():
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                done = self.pg.written + self.pg.noop + self.pg.errors
                if self.pg._q.qsize() == 0 and done >= sum(self.pg.enqueued.values()):
                    return
                await asyncio.sleep(0.02)
            raise AssertionError(f"mirror did not drain: {self.pg.status()}")
        self.loop.run_until_complete(go())

    def audit(self, grace=0):
        from llm_gateway import priority_sync
        from llm_gateway.db.usage_read import audit_source
        return self.loop.run_until_complete(priority_sync.source_audit(
            self.tr, self.db, DSN, self.pg.gateway_id, timeout=30, grace=grace, retry_seconds=30,
            audit=audit_source))

    def sync(self, **readers):
        """The ledger loop's reads: local, then one shared pass (readers overridable)."""
        from llm_gateway import priority_sync
        from llm_gateway.db import usage_read as R
        rd = {"snapshot": R.shared_snapshot, "read_usage": R.read_usage_after,
              "read_estimates": R.read_estimates_after, "read_cover": R.read_coverage, **readers}

        async def go():
            await priority_sync.local_read(self.tr, self.db, self.page_rows)
            return await priority_sync.shared_pass(self.tr, self.history_dsn, page_rows=self.page_rows,
                                                   timeout=30, retry_seconds=30, **rd)
        return self.loop.run_until_complete(go())

    def wire(self, user="heavy"):
        d = self.tr.decide(user=user, role="member", group="gateway-admin", model="glm-5.2")
        return self.tr._wire_level(SG, d, WORKER)

    def stop(self):
        self.loop.run_until_complete(self.pg.stop())


@pytest.fixture
def two(tmp_path, loop):
    gws = [Gateway("gw-a", tmp_path, loop), Gateway("gw-b", tmp_path, loop)]
    yield gws
    for g in gws:
        g.stop()


def _backfill(gw, tmp_path, monkeypatch):
    """The operator's repair, as documented: `gateway-admin pg-backfill` run for `gw`'s host."""
    from llm_gateway import admin
    from llm_gateway.db import backfill as bf
    monkeypatch.setattr(bf, "HOST", gw.pg.src_gateway)                       # the host the command runs on
    tokens = tmp_path / "tokens.json"
    if not tokens.exists():
        tokens.write_text('{"tokens": []}')
    assert admin.main(["--tokens-file", str(tokens), "pg-backfill", "--dsn", DSN, "--usage-db", str(gw.db.path)]) == 0


def _estimates(src):
    return _psql("select src_id, request_id, tokens from priority_estimates where src_gateway = %s order by src_id",
                 (src,))


def _ready_both(a, b):
    for g in (a, b):
        g.audit()
    for g in (a, b):
        assert g.sync()
        assert g.tr.history_ready(), g.tr.history_reason()


# ------------------------------------------------------------------ converge
def test_two_gateways_converge_on_one_record_set_and_equal_scores(two):
    a, b = two
    a.use(prompt=1_000_000, ref="req_a1")                                     # reported on A
    a.use(prompt=0, quality="unreported", ref="req_x", estimate=40_000)       # A estimated req_x ...
    b.use(prompt=300_000, ref="req_x")                                        # ... B reported it later
    b.use(prompt=0, quality="unreported", ref="req_b2", estimate=70_000)
    _ready_both(a, b)
    now = time.time()
    assert a.tr.score(KEY, now) == pytest.approx(b.tr.score(KEY, now), abs=1e-6)
    expect = (1_000_000 + 300_000 + 70_000) * 0.5 ** (0 / 3600)               # req_x: usage replaced the estimate
    assert a.tr.score(KEY, now) == pytest.approx(expect, rel=1e-3)
    known = lambda g: {k for k in g.tr._known if k[0] in ("gw-a", "gw-b")}
    assert known(a) == known(b)
    for g in (a, b):                                                          # replays change nothing
        g.tr._force_full = True
        assert g.sync()
    assert a.tr.score(KEY, now) == pytest.approx(b.tr.score(KEY, now), abs=1e-6)
    assert a.wire() == b.wire() < 20                                           # both enforce the same level
    for g in (a, b):                                                          # timings for the live check
        assert g.tr.history["shared"]["seconds"] >= 0 and g.tr.history["mirror_audit"]["seconds"] >= 0
        assert g.tr.history["shared"]["rows_read"] >= 4


# ------------------------------------------------------------------ replay
def test_a_pass_that_fails_on_a_later_page_is_not_ready_until_a_full_pass(tmp_path, loop):
    a = Gateway("gw-a", tmp_path, loop)
    b = Gateway("gw-b", tmp_path, loop, page_rows=3)
    try:
        for i in range(7):
            a.use(prompt=100_000 + i)
        a.audit()
        from llm_gateway.db import usage_read as R
        calls = {"n": 0}

        async def third_page_fails(snap, after, since, limit):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("connection to postgresql://llmgw:secret@127.0.0.1/llmgw lost")
            return await R.read_usage_after(snap, after, since, limit)
        assert not b.sync(read_usage=third_page_fails)
        assert b.tr.score(KEY) > 0                                            # pages read still count
        assert not b.tr.history_ready() and "secret" not in b.tr.readiness["reason"]
        assert b.wire() == 20 and b.tr.injected == 0                          # neutral, nothing enforced
        assert b.sync()                                                       # the retry is full
        assert b.tr.history["shared"]["pass"] == "full" and b.tr.history_ready()
        assert b.wire() < 20
    finally:
        a.stop()
        b.stop()


# ------------------------------------------------------------------ stall
def test_a_stalled_mirror_is_trusted_only_up_to_its_last_verified_audit(two, monkeypatch, tmp_path):
    from llm_gateway import priority as P
    monkeypatch.setattr(P, "READY_SHARED_SECONDS", 3)
    a, b = two
    a.use(prompt=500_000)
    _ready_both(a, b)
    a.db.pg = None                                                            # A's mirror stops delivering
    time.sleep(1.1)
    a.db.record(user="heavy", group="gateway-admin", token_prefix="lgw_test", model="glm-5.2",
                prompt_tokens=9_000_000, completion_tokens=0, cached_tokens=0, latency_ms=5, status=200)
    res = a.audit()
    assert res["matched"] is False and res["local_usage"] == 2 and res["pg_usage"] == 1
    assert b.sync() and b.tr.history_ready()                                  # inside the budget
    time.sleep(3.2)
    a.audit()                                                                 # still unmatched: no advance
    assert b.sync()                                                           # Postgres reads fine ...
    assert not b.tr.history_ready() and b.tr.readiness["reason"].startswith("source gw-a")
    assert b.wire() == 20                                                     # ... but A is not verified
    a.db.pg = a.pg                                                            # the mirror is back,
    a.audit()                                                                 # but the lost row is not
    b.sync()
    assert not b.tr.history_ready()
    _backfill(a, tmp_path, monkeypatch)                                        # the operator's repair
    assert a.audit()["matched"]
    b.tr._force_full = True
    assert b.sync() and b.tr.history_ready()
    time.sleep(3.2)                                                           # idle: no traffic at all
    a.audit()
    b.audit()
    assert b.sync() and b.tr.history_ready(), b.tr.history_reason()


# ------------------------------------------------------------------ order
def test_a_row_committed_out_of_id_order_is_found_by_the_next_snapshot(two, monkeypatch):
    import psycopg
    from llm_gateway import priority as P
    monkeypatch.setattr(P, "SHARED_OVERLAP_IDS", 2)
    a, b = two
    a.use(prompt=1_000)
    _ready_both(a, b)
    held = psycopg.connect(DSN)                                               # takes an id, commits late
    held.execute("insert into usage (ts, username, grp, token_prefix, model, prompt_tokens, completion_tokens, "
                 "cached_tokens, latency_ms, status, src_gateway, src_id, usage_quality) values "
                 "(%s,'heavy','gateway-admin','x','glm-5.2',4000000,0,0,1,200,'gw-late',1,'reported')",
                 (int(time.time()),))
    for i in range(5):
        a.use(prompt=1_000 + i)
    a.audit()
    assert b.sync() and b.tr.history["shared"]["pass"] == "incremental"
    held.commit()
    held.close()
    _psql("insert into priority_sources (src_gateway, gateway_id, checked_at, since_ts, cut_ts, local_usage, "
          "pg_usage, local_estimates, pg_estimates, current_through) values ('gw-late','gw-late.1',%s,0,%s,1,1,0,0,%s)",
          (int(time.time()), int(time.time()), int(time.time())))
    assert b.sync() and b.tr.history["shared"]["pass"] == "incremental"
    assert b.tr.history["shared"]["gaps"] == {"usage:gw-late": 1} and not b.tr.history_ready()
    assert b.tr.shared_reason == "coverage" and b.tr.shared_due()
    score_before = b.tr.score(KEY)
    assert b.sync() and b.tr.history["shared"]["pass"] == "full" and b.tr.history_ready()
    assert b.tr.score(KEY) == pytest.approx(score_before + 4_000_000, rel=1e-3)
    b.tr._force_full = True
    b.sync()
    assert b.tr.score(KEY) == pytest.approx(score_before + 4_000_000, rel=1e-3)   # once


# ------------------------------------------------------------------ denied
def test_losing_select_on_the_history_is_not_ready_while_the_writer_still_writes(two):
    from llm_gateway.db import usage_read as R
    a, b = two
    _psql("do $$ begin create role llmgw_hist_ro nologin; exception when duplicate_object then null; end $$")
    _psql("grant select on usage, priority_estimates to llmgw_hist_ro")
    _psql("revoke select on priority_sources from llmgw_hist_ro")
    a.use(prompt=10_000)
    _ready_both(a, b)

    class RestrictedSnapshot(R.SharedSnapshot):
        async def connection(self):
            con = await super().connection()
            if not getattr(self, "_role", False):
                await con.execute("set local role llmgw_hist_ro")
                self._role = True
            return con
    assert b.sync(snapshot=RestrictedSnapshot) is False
    assert not b.tr.history_ready() and "InsufficientPrivilege" in b.tr.readiness["reason"]
    assert a.audit()["matched"]                                               # writes still succeed
    assert b.wire() == 20
    assert b.sync() and b.tr.history_ready()                                  # privilege back: full pass


# ------------------------------------------------------------------ outage
def test_a_history_outage_is_not_ready_at_once_and_recovers_after_a_full_pass(two):
    a, b = two
    a.use(prompt=10_000)
    _ready_both(a, b)
    b.history_dsn = "postgresql://llmgw@127.0.0.1:1/llmgw"                    # reads fail; nothing stopped
    assert b.sync() is False and not b.tr.history_ready()
    assert b.tr.history["shared"]["ok"] is False and b.wire() == 20
    a.use(prompt=20_000)                                                      # legacy service goes on
    a.audit()
    b.history_dsn = DSN
    assert b.sync() and b.tr.history["shared"]["pass"] == "full" and b.tr.history_ready()


def test_a_restarted_gateway_starts_not_ready_and_waits_for_its_reads(two):
    a, b = two
    a.use(prompt=10_000)
    b.use(prompt=10_000)
    _ready_both(a, b)
    b.tr = b.new_tracker()                                                    # restart: empty memory
    assert not b.tr.history_ready() and b.wire() == 20
    b.tr.request_shared("promotion")                                          # promotion asks for history now
    assert b.sync() and b.tr.history_ready()


# ------------------------------------------------------------------ charge
def test_crash_charges_need_no_audit_and_count_once_on_both(two):
    a, b = two
    a.use(prompt=0, quality="unreported", ref="req_crash9", estimate=3_000)
    _psql("insert into priority_estimates (ts, grp, username, model, tokens, src_gateway, src_id, request_id, quality) "
          "values (%s,'gateway-admin','heavy','glm-5.2',21000,'slot',77,'req_crash9','slot_release')", (int(time.time()),))
    _ready_both(a, b)
    now = time.time()
    for g in (a, b):
        assert g.tr.score(KEY, now) == pytest.approx(21_000, rel=1e-3)        # the larger estimate, once
    st = json.dumps(b.tr.readiness_status())
    assert "slot" not in st and "heavy" not in st


# ------------------------------------------------------------------ gaps
def test_mirror_gaps_lists_exactly_the_missing_rows_read_only(two, tmp_path, capsys, monkeypatch):
    from llm_gateway import admin
    a, _b = two
    a.use(prompt=1_000)
    a.db.pg = None                                                            # the next row never reaches Postgres
    a.db.record(user="heavy", group="gateway-admin", token_prefix="lgw_test", model="glm-5.2",
                prompt_tokens=7_777, completion_tokens=0, cached_tokens=0, latency_ms=5, status=200)
    a.db.record_estimate(group="gateway-admin", user="heavy", model="glm-5.2", tokens=55, request_id="req_gap")
    a.db.pg = a.pg
    before = _psql("select count(*) from usage")[0][0], _psql("select count(*) from priority_estimates")[0][0]
    tokens = tmp_path / "tokens.json"
    tokens.write_text('{"tokens": []}')
    argv = ["--tokens-file", str(tokens), "pg-mirror-gaps", "--dsn", DSN, "--usage-db", str(a.db.path),
            "--src", "gw-a", "--grace", "0"]
    assert admin.main(argv) == 1
    out = capsys.readouterr().out
    assert "prompt_tokens=7777" in out and "tokens=55" in out and "MIRROR GAPS: 2 row(s)" in out
    assert (_psql("select count(*) from usage")[0][0], _psql("select count(*) from priority_estimates")[0][0]) == before
    assert a.audit()["matched"] is False
    _backfill(a, tmp_path, monkeypatch)                                        # the operator's reviewed repair
    capsys.readouterr()
    assert admin.main(argv) == 0 and "MIRROR GAPS: none" in capsys.readouterr().out
    assert a.audit()["matched"] is True
    assert _estimates("gw-a")[-1][1:] == ("req_gap", 55)                       # the repaired row keeps its id


# ------------------------------------------------------------------ repair
def test_the_documented_backfill_keeps_estimate_request_ids_and_both_gateways_agree(two, tmp_path, monkeypatch):
    """The review's reproduction (41cc5fe): an estimate lost from the mirror, then reported usage of
    the same request; the documented repair must not break the one-record-per-request rule."""
    from llm_gateway.db.usage_read import reconcile_estimates
    a, b = two
    a.db.pg = None
    a.db.record_estimate(group="gateway-admin", user="heavy", model="glm-5.2", tokens=40_000, request_id="req_repair")
    a.db.pg = a.pg
    a.use(prompt=300_000, ref="req_repair")
    _backfill(a, tmp_path, monkeypatch)
    assert [r[1:] for r in _estimates("gw-a")] == [("req_repair", 40_000)]
    a.loop.run_until_complete(reconcile_estimates(DSN, "gw-a", a.db.estimates_after(0, 0)))   # changes nothing
    assert [r[1:] for r in _estimates("gw-a")] == [("req_repair", 40_000)]
    _ready_both(a, b)
    now = time.time()
    assert a.tr.score(KEY, now) == pytest.approx(300_000, rel=1e-3)
    assert b.tr.score(KEY, now) == pytest.approx(a.tr.score(KEY, now), abs=1e-6)


def test_backfill_repairs_a_null_id_row_and_a_gateway_that_cached_it_converges(two, tmp_path, monkeypatch):
    """An earlier backfill left the estimate without its request id, and gateway B already counted
    that copy (340,000 against A's 300,000). The real command restores the id from A's local
    record and keeps every set id; B converges at its next FULL pass (an incremental pass past
    the overlap does not re-read the row), A is unchanged, both stay ready throughout."""
    from llm_gateway import priority as P
    monkeypatch.setattr(P, "SHARED_OVERLAP_IDS", 0)
    a, b = two
    a.use(prompt=0, quality="unreported", ref="req_keep", estimate=5_000)    # mirrored with its id
    a.db.pg = None
    a.db.record_estimate(group="gateway-admin", user="heavy", model="glm-5.2", tokens=40_000, request_id="req_null")
    a.db.pg = a.pg
    lost = a.db.estimates_after(0, 0)[-1]
    _psql("insert into priority_estimates (ts, grp, username, model, tokens, src_gateway, src_id, request_id) "
          "values (%s,'gateway-admin','heavy','glm-5.2',40000,'gw-a',%s,null)", (lost[1], lost[0]))   # as the old backfill wrote it
    a.use(prompt=300_000, ref="req_null")
    _ready_both(a, b)
    now = time.time()
    assert a.tr.score(KEY, now) == pytest.approx(305_000, rel=1e-3)
    assert b.tr.score(KEY, now) == pytest.approx(345_000, rel=1e-3)          # the cached double count
    _backfill(a, tmp_path, monkeypatch)
    assert [r[1:] for r in _estimates("gw-a")] == [("req_keep", 5_000), ("req_null", 40_000)]
    for g in (a, b):
        g.audit()
    a.use(prompt=1, ref="req_new")                                             # moves the cursor past the row
    assert b.sync() and b.tr.history["shared"]["pass"] == "incremental"
    assert b.tr.score(KEY) > a.tr.score(KEY) + 30_000                         # not re-read yet
    b.tr._shared_full_at = 0.0                                                 # the scheduled reconciliation (<= 10 min)
    assert b.sync() and b.tr.history["shared"]["pass"] == "full"
    assert a.sync()
    now = time.time()
    assert b.tr.score(KEY, now) == pytest.approx(a.tr.score(KEY, now), abs=1e-6)
    assert a.tr.score(KEY, now) == pytest.approx(305_001, rel=1e-3)
    assert b.tr.accounting["estimates_reidentified"] == 1
    assert a.tr.history_ready() and b.tr.history_ready()
    _backfill(a, tmp_path, monkeypatch)                                        # a second run changes nothing
    assert [r[1:] for r in _estimates("gw-a")] == [("req_keep", 5_000), ("req_null", 40_000)]

