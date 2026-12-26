"""Phase 1 DB layer — runs only when a Postgres is reachable (LLMGW_TEST_DSN);
skipped otherwise so CI without a database stays green."""
import asyncio, json, os, time, types
import pytest

# The DSN must NOT carry the password: pytest prints call arguments on assertion
# failure, and a secret in a DSN string would land in CI logs and transcripts.
# Put the password in PGPASSWORD (libpq reads it) and keep the DSN clean.
DSN = os.environ.get("LLMGW_TEST_DSN", "")
# Tests TRUNCATE tables. They must never point at a real primary: refuse any
# host that is not loopback unless explicitly allowed (CI service containers
# are loopback too). Added 2026-09-07 after the suite was run against production.
if DSN:
    _host = DSN.split("@")[-1].split("/")[0].split(":")[0]
    if _host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("LLMGW_TEST_ALLOW_REMOTE"):
        raise SystemExit(f"refusing to run destructive DB tests against non-loopback host {_host!r}")
    # Loopback is not proof of a throwaway database: the workstation's replica and
    # gateway-a's primary both listen on 127.0.0.1:5432 (2026-09-25). The caller must
    # declare the target disposable; CI does, for its service container.
    if not os.environ.get("LLMGW_TEST_DB_DISPOSABLE"):
        raise SystemExit("refusing to run destructive DB tests: set LLMGW_TEST_DB_DISPOSABLE=1, and only "
                         "for a throwaway database (loopback also reaches the real replica and primary)")
# A password is "user:secret@" before the host. (Until 2026-09-25 this was an
# assert that could never fire: it looked for "@" in the text BEFORE the "@".)
# Not an assert: pytest's assertion rewriting would print the value it rejects.
_rest = DSN.split("//", 1)[-1]
if "@" in _rest and ":" in _rest.split("@", 1)[0]:
    raise SystemExit("LLMGW_TEST_DSN must not embed a password — use PGPASSWORD")
pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")


def _psql(sql, params=()):
    import psycopg
    with psycopg.connect(DSN, autocommit=True) as c:
        cur = c.execute(sql, params)
        return cur.fetchall() if cur.description else None


@pytest.fixture(scope="module", autouse=True)
def schema():
    from llm_gateway.db import migrate
    v = migrate(DSN); assert v >= 2 and migrate(DSN) == v   # idempotent, current version
    # TRUNCATE bypasses row triggers by design — fine for tests; in production the
    # app role must not hold TRUNCATE on token_audit (see schema.sql).
    _psql("truncate usage, job_history, workers, submit_leases, tokens, token_audit, priority_estimates restart identity")


def _run_writer(fn):
    from llm_gateway.db import PgWriter
    async def go():
        w = PgWriter(dsn=DSN, gateway_id="test")
        await w.start()
        fn(w)
        for _ in range(100):
            await asyncio.sleep(0.05)
            if w._q.empty() and w.written + w.errors >= 1:
                break
        await asyncio.sleep(0.1)
        w.was_connected = w.connected            # stop() clears connected
        await w.stop()
        return w
    return asyncio.new_event_loop().run_until_complete(go())


def test_disabled_writer_is_a_noop():
    from llm_gateway.db import PgWriter
    w = PgWriter(dsn="")
    w.record_usage(ts=1, user="u", group="g", token_prefix="p", model="m", prompt_tokens=1,
                   completion_tokens=1, cached_tokens=0, latency_ms=1, status=200, jobid="", requested_model=None)
    assert w.status()["enabled"] is False and w.dropped == 0


def test_usage_written_off_loop_and_idempotent_by_src_id():
    def put(w):
        for _ in range(2):                                      # same src_id twice -> one row
            w.record_usage(ts=int(time.time()), user="u", group="g", token_prefix="lgw_test", model="m",
                           prompt_tokens=3, completion_tokens=5, cached_tokens=0, latency_ms=10,
                           status=200, jobid="1", requested_model="m", src_id=42)
    w = _run_writer(put)
    assert w.was_connected and w.written == 1 and w.noop == 1 and w.errors == 0   # 2nd insert = conflict no-op
    assert _psql("select count(*), max(prompt_tokens) from usage where src_id=42") == [(1, 3)]


def test_token_upsert_and_append_only_audit():
    rec = types.SimpleNamespace(prefix="lgw_testtok1", hash="h"*64, user="alice", group="cs101", role="member",
                                label="lab", allowed_models=["lab-b-small"],
                                created_at="2026-09-06T00:00:00+08:00", revoked_at=None)
    def put(w):
        w.upsert_token(rec)
        rec.revoked_at = "2026-09-06T01:00:00+08:00"; w.upsert_token(rec)
        w.audit({"ts": "2026-09-06T01:00:00+08:00", "action": "revoke", "actor": "cli:test",
                 "user": "alice", "prefix": "lgw_testtok1", "reason": "test"})
    w = _run_writer(put)
    assert w.errors == 0
    assert _psql("select revoked_at is not null, allowed_models from tokens where prefix=%s", ("lgw_testtok1",)) == [(True, ["lab-b-small"])]
    assert _psql("select details->>'reason' from token_audit where prefix=%s", ("lgw_testtok1",)) == [("test",)]
    import psycopg
    with pytest.raises(psycopg.errors.RaiseException):
        _psql("delete from token_audit where prefix=%s", ("lgw_testtok1",))


def test_worker_upsert_delete():
    w_info = types.SimpleNamespace(reg_file="99999.json", jobid="99999.PBS_SERVER", model="fake", served_model_name="fake",
                                   host="10.0.0.1", port=1234, state="ready", started_at="x", last_activity=1,
                                   idle_timeout_minutes=0, walltime_seconds=10, group="gateway-admin")
    def put(w):
        w.upsert_worker(w_info); w_info.state = "stopped"; w.upsert_worker(w_info); w.delete_worker("99999.json")
    w = _run_writer(put)
    assert w.errors == 0 and _psql("select count(*) from workers") == [(0,)]


def test_worker_requeue_refreshes_started_at_and_walltime():
    """v0.3.63 (2026-10-07): a requeued worker_multi job (new STARTED_AT) must
    update started_at / walltime_seconds on conflict — they were insert-only, so
    job 68707's DB row kept its Sep 19 start after a Sep 30 requeue and the
    replacement loop qsub'd against an already-past expiry (80 duplicates).
    Empty/zero incoming values must never clobber what is already known."""
    w_info = types.SimpleNamespace(reg_file="68707__m.json", jobid="68707.PBS_SERVER", model="m", served_model_name="m",
                                   host="10.0.0.1", port=1234, state="ready", started_at="2026-09-19T18:02:40+08:00",
                                   last_activity=1, idle_timeout_minutes=0, walltime_seconds=1209600, group="course-101")
    def put(w):
        w.upsert_worker(w_info, source="self")
        w_info.started_at = "2026-09-30T17:05:14+08:00"; w.upsert_worker(w_info, source="self")   # requeued
        w_info.started_at = ""; w_info.walltime_seconds = 0; w.upsert_worker(w_info, source="self")   # old-schema payload
    w = _run_writer(put)
    assert w.errors == 0
    assert _psql("select started_at, walltime_seconds from workers where reg_file='68707__m.json'") == \
        [("2026-09-30T17:05:14+08:00", 1209600)]


def test_queue_full_drops_and_counts_never_blocks():
    from llm_gateway.db import PgWriter
    async def go():
        w = PgWriter(dsn="postgresql://nobody:x@127.0.0.1:1/none", queue_max=3)   # unreachable
        await w.start()
        t0 = time.perf_counter()
        for i in range(10):
            w.delete_worker(f"{i}.json")
        assert time.perf_counter() - t0 < 0.05                 # enqueue is O(1), never awaits
        assert w.dropped == 7 and w.status()["queued"] == 3
        await asyncio.sleep(0.3)
        assert w.connected is False and w.errors >= 1          # unreachable is reported, not hidden
        await w.stop()
    asyncio.new_event_loop().run_until_complete(go())


# ------------------------------------------ end-to-end through the gateway ----
from test_rbac import test_env, client, hdr          # noqa: E402,F401
from test_contract import fake_worker                # noqa: E402,F401


@pytest.fixture
def pg_env(test_env):
    """Enable the mirror on the test config BEFORE the client fixture builds the app."""
    test_env["cfg"].postgres_dsn = DSN
    _psql("truncate usage, workers, tokens restart identity")
    return test_env


def test_gateway_mirrors_usage_and_tokens_end_to_end(pg_env, client, fake_worker):
    r = client.post("/v1/chat/completions", headers=hdr(pg_env["tokens"]["member"]),
                    json={"model": "glm-5.2", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    body = client.get("/health").json()
    assert body["postgres"]["enabled"] is True
    for _ in range(60):                                  # SQLite (executor) -> queue -> PG
        rows = _psql("select prompt_tokens, completion_tokens, src_id from usage")
        if rows:
            break
        time.sleep(0.05)
    assert rows and rows[0][:2] == (7, 5) and rows[0][2] is not None, rows
    # a token-store write (issue) mirrors every record + an audit row
    store = pg_env["cfg"].token_store
    _, rec = store.issue("pgtest", group="cs101", role="member", allowed_models=["glm-5.2"])
    for _ in range(60):
        got = _psql("select allowed_models from tokens where prefix=%s", (rec.prefix,))
        if got:
            break
        time.sleep(0.05)
    assert got == [(["glm-5.2"],)]
    # The audit line is a SEPARATE queued write from the token upsert: seeing the
    # token row does not mean the audit row has drained yet. Poll it too (CI flaked
    # on exactly this on 2026-09-07: master run red, tag run green, same SHA).
    for _ in range(60):
        n = _psql("select count(*) from token_audit where prefix=%s and action='issue'", (rec.prefix,))
        if n == [(1,)]:
            break
        time.sleep(0.05)
    assert n == [(1,)]


# --------------------------------------------------- backfill + parity ----
def test_backfill_is_idempotent_and_parity_holds(tmp_path):
    from llm_gateway.db.backfill import backfill, parity
    from llm_gateway.usage import UsageDB
    from llm_gateway.tokens import TokenStore
    _psql("truncate usage, job_history, tokens, token_audit, priority_estimates restart identity")
    db = UsageDB(tmp_path / "usage.db")
    for i in range(23):
        db.record(user="u", group="g", token_prefix="lgw_bf", model="m", prompt_tokens=i, completion_tokens=2*i,
                  cached_tokens=0, latency_ms=5, status=200, jobid="1", requested_model="m")
    store = TokenStore(tmp_path / "tokens.json")
    _, a = store.issue("alice", group="g", role="member"); _, b = store.issue("bob", group="g", role="admin")
    store.revoke(prefix=b.prefix)
    import io
    out = io.StringIO()
    r1 = backfill(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=out)
    r2 = backfill(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=out)   # second run: nothing new
    assert r1["usage"] == 23 and r2["usage"] == 0
    # token-sync repair (I5): backfill no longer imports audit lines; pg-audit-reconcile does, with
    # a provenance line (issue, issue, revoke + the audit_reconcile summary)
    assert r1["audit_new"] == 0 and r2["audit_new"] == 0
    assert _psql("select count(*) from usage") == [(23,)] and _psql("select count(*) from token_audit") == [(0,)]
    assert parity(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=out) is False   # 3 lines missing
    from llm_gateway import audit_reconcile as ar
    from llm_gateway.tokens import _iso_now
    st = ar.dry_run(DSN, store)
    assert len(st["missing"]) == 3
    ar.apply(DSN, store, expect=3, file_sha256=st["sha256"], reason="test", actor="cli:test", now_iso=_iso_now)
    assert _psql("select count(*) from token_audit") == [(4,)]
    assert parity(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=out) is True
    # drift detection: one more SQLite row not yet mirrored -> parity must fail
    db.record(user="u", group="g", token_prefix="lgw_bf", model="m", prompt_tokens=1, completion_tokens=1,
              cached_tokens=0, latency_ms=5, status=200, jobid="1", requested_model="m")
    assert parity(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=out) is False
    assert backfill(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=out)["usage"] == 1
    assert parity(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=out) is True


def test_backfill_fills_history_below_live_mirrored_rows(tmp_path):
    """The live mirror writes NEW rows (high src_id) before a backfill runs.
    The backfill must still fill everything below them (regression: max(src_id)
    resume skipped 1.45 M rows in production on 2026-09-07)."""
    from llm_gateway.db.backfill import backfill, parity
    from llm_gateway.usage import UsageDB
    from llm_gateway.tokens import TokenStore
    _psql("truncate usage, job_history, tokens, token_audit, priority_estimates restart identity")
    db = UsageDB(tmp_path / "usage.db"); TokenStore(tmp_path / "tokens.json")
    for i in range(10):
        db.record(user="u", group="g", token_prefix="p", model="m", prompt_tokens=1, completion_tokens=1,
                  cached_tokens=0, latency_ms=1, status=200, jobid="1", requested_model="m")
    # simulate the live mirror: only the newest row (src_id 10) already in PG
    import socket
    _psql("insert into usage (ts, username, grp, token_prefix, model, prompt_tokens, completion_tokens, status, src_gateway, src_id) "
          "values (extract(epoch from now())::bigint,'u','g','p','m',1,1,200,%s,10)", (socket.gethostname(),))   # the live mirror's row 10
    import io
    assert backfill(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=io.StringIO())["usage"] == 9
    assert _psql("select count(*) from usage") == [(10,)]
    assert parity(DSN, tmp_path / "usage.db", tmp_path / "tokens.json", out=io.StringIO()) is True


def test_two_writers_same_src_id_both_persist():
    """Regression for the review finding: gateway-a and the standby each have SQLite
    rowids starting at 1. Rows with the same src_id from different gateways must
    both land; the same (gateway, src_id) twice must dedupe (counted as noop)."""
    from llm_gateway.db import PgWriter
    _psql("truncate usage restart identity")
    def put(w):
        for gw in ("gateway-a", "STANDBY_HOST", "STANDBY_HOST"):
            w.gateway_id = f"{gw}.123"
            w.record_usage(ts=int(time.time()), user="u", group="g", token_prefix="p", model="m", prompt_tokens=1,
                           completion_tokens=1, cached_tokens=0, latency_ms=1, status=200, jobid="", requested_model=None, src_id=1)
    w = _run_writer(put)
    assert w.errors == 0 and w.written == 2 and w.noop == 1
    assert _psql("select src_gateway from usage where src_id=1 order by 1") == [("gateway-a",), ("STANDBY_HOST",)]


def test_job_history_upsert_updates_in_place():
    from llm_gateway.db import PgWriter
    _psql("truncate job_history restart identity")
    row = {"jobid": "77.PBS_SERVER", "jobid_short": "77", "group_name": "g", "model": "m", "served_name": "m", "state": "ready"}
    def put(w):
        w.gateway_id = "gateway-a.1"
        w.upsert_job_history(row, 5)
        row["state"] = "stopped"; row["end_reason"] = "walltime"
        w.upsert_job_history(row, 5)
    w = _run_writer(put)
    assert w.errors == 0
    assert _psql("select count(*), max(state), max(end_reason) from job_history where src_id=5") == [(1, "stopped", "walltime")]


def test_usage_db_job_events_are_mirrored(tmp_path):
    """End to end through UsageDB: record_job_event + finalize_job -> one PG row, final state."""
    from llm_gateway.db import PgWriter
    from llm_gateway.usage import UsageDB
    _psql("truncate job_history restart identity")
    db = UsageDB(tmp_path / "usage.db")
    async def go():
        w = PgWriter(dsn=DSN, gateway_id="gateway-a.9"); await w.start(); db.pg = w
        db.record_job_event(jobid="88.PBS_SERVER", jobid_short="88", group_name="g", pbs_project="p", model="m",
                            served_name="m", state="ready", host="h", started_at="2026-09-07T00:00:00")
        db.finalize_job(jobid_short="88", end_reason="idle_timeout")
        for _ in range(60):
            await asyncio.sleep(0.05)
            if w._q.empty() and w.written >= 2: break
        await asyncio.sleep(0.1); await w.stop()
        return w
    w = asyncio.new_event_loop().run_until_complete(go())
    assert w.errors == 0
    assert _psql("select count(*), max(state), max(end_reason) from job_history where jobid_short='88'") == [(1, "stopped", "idle_timeout")]


def test_the_writer_applies_the_schema_on_connect():
    """v0.3.62 review: a column added while Postgres was unreachable at start-up must
    exist before the first write naming it, or every worker upsert is dropped."""
    _psql("alter table workers drop column if exists priority_scheduling")
    w_info = types.SimpleNamespace(reg_file="99998.json", jobid="99998.PBS_SERVER", model="fake", served_model_name="fake",
                                   host="10.0.0.1", port=1234, state="ready", started_at="x", last_activity=1,
                                   idle_timeout_minutes=0, walltime_seconds=10, group="gateway-admin",
                                   priority_scheduling=True)
    w = _run_writer(lambda w: w.upsert_worker(w_info, source="self"))
    assert w.errors == 0
    assert _psql("select priority_scheduling from workers where reg_file='99998.json'") == [(True,)]
    _psql("delete from workers where reg_file='99998.json'")


def test_shared_usage_reads_carry_stable_identities_and_merge_once():
    """v0.3.62 review: the priority tracker merges Postgres rows with this host's
    ledger by (src_gateway, src_id): a mirrored copy of a local record is the same
    record; the cursor resumes; nothing is cleared."""
    from llm_gateway.db.usage_read import read_usage_after
    from llm_gateway.priority import PriorityTracker
    from test_v0362_priority import _Cfg
    _psql("truncate usage restart identity")
    now = int(time.time())

    def put(w):
        for gw, sid in (("gateway-a", 1), ("STANDBY_HOST", 1), ("gateway-a", 2)):
            w.gateway_id = f"{gw}.9"
            w.record_usage(ts=now, user="u", group="gateway-admin", token_prefix="p", model="m", prompt_tokens=100,
                           completion_tokens=0, cached_tokens=0, latency_ms=1, status=200, jobid="",
                           requested_model=None, src_id=sid)
    assert _run_writer(put).errors == 0
    loop = asyncio.new_event_loop()
    rows = loop.run_until_complete(read_usage_after(DSN, 0, now - 60))
    assert [(r[1], r[2]) for r in rows] == [("gateway-a", 1), ("STANDBY_HOST", 1), ("gateway-a", 2)]
    assert [r[0] for r in rows] == sorted(r[0] for r in rows) and rows[0][3:6] == (now, "u", "gateway-admin")
    assert loop.run_until_complete(read_usage_after(DSN, rows[1][0], now - 60)) == rows[2:]   # resumes
    tr = PriorityTracker(_Cfg())
    tr.local_source = "gateway-a"
    tr.ingest([(2, now, "u", "gateway-admin", "m", 100, 0, 0)])           # this host's record 2, read locally
    assert tr.ingest_shared(rows) == 2                                  # gateway-a/1 and STANDBY_HOST/1; not gateway-a/2
    assert tr.ingest_shared(rows) == 0                                  # an overlap re-read adds nothing
    assert tr.score(("gateway-admin", "u", "m"), now) == pytest.approx(300)


def test_estimates_round_trip_through_the_mirror():
    """v0.3.66: an estimate written by PgWriter comes back from read_estimates_after with
    its (src_gateway, src_id) identity; the same identity twice is one row."""
    from llm_gateway.db.usage_read import read_estimates_after
    _psql("truncate priority_estimates restart identity")
    now = int(time.time())

    def put(w):
        for gw, sid in (("gateway-a", 1), ("STANDBY_HOST", 1), ("STANDBY_HOST", 1)):
            w.gateway_id = f"{gw}.9"
            w.record_estimate(ts=now, group="gateway-admin", user="u", model="m", tokens=1800, src_id=sid)
    w = _run_writer(put)
    assert w.errors == 0
    rows = asyncio.new_event_loop().run_until_complete(read_estimates_after(DSN, 0, now - 60))
    assert [(r[1], r[2], r[7]) for r in rows] == [("gateway-a", 1, 1800), ("STANDBY_HOST", 1, 1800)]


def test_reconcile_pushes_missing_estimates_once_and_backfill_parity_cover_them(tmp_path):
    """v0.3.66 review: the anti-entropy reconcile inserts exactly the local estimates the
    mirror lacks (idempotent); backfill and parity include priority_estimates."""
    from llm_gateway.db.usage_read import reconcile_estimates, read_estimates_after
    from llm_gateway.db.backfill import HOST, backfill, parity
    from llm_gateway.usage import UsageDB
    _psql("truncate priority_estimates restart identity")
    now = int(time.time())
    rows = [(1, now, "gateway-admin", "u", "m", 100), (2, now, "gateway-admin", "u", "m", 200)]
    loop = asyncio.new_event_loop()
    assert loop.run_until_complete(reconcile_estimates(DSN, "gw-a", rows[:1]))["pushed"] == 1
    r = loop.run_until_complete(reconcile_estimates(DSN, "gw-a", rows))
    assert (r["present"], r["pushed"]) == (1, 1)
    assert loop.run_until_complete(reconcile_estimates(DSN, "gw-a", rows))["pushed"] == 0
    got = loop.run_until_complete(read_estimates_after(DSN, 0, now - 60))
    assert sorted((g[1], g[2], g[7]) for g in got) == [("gw-a", 1, 100), ("gw-a", 2, 200)]
    db = UsageDB(tmp_path / "u.db")
    db.record_estimate(group="gateway-admin", user="v", model="m", tokens=5)
    tok = tmp_path / "tokens.json"; tok.write_text('{"tokens": []}')
    _psql("truncate usage, job_history, tokens, token_audit, priority_estimates restart identity")
    backfill(DSN, tmp_path / "u.db", tok)
    assert _psql("select username, tokens from priority_estimates where src_gateway = %s", (HOST,)) == [("v", 5)]
    import io
    buf = io.StringIO()
    parity(DSN, tmp_path / "u.db", tok, out=buf)
    assert "priority_estimates rows" in buf.getvalue()


def test_read_user_rows_filters_scheme_vs_legacy_before_limit():
    """read_user_rows filters lgu_ vs non-lgu_ rows in SQL before ORDER BY ts DESC LIMIT."""
    from llm_gateway.db.usage_read import read_user_rows
    from llm_gateway.usage import UsageDB
    _psql("truncate usage restart identity")
    now = int(time.time())
    account_id = "c3dc2d52-3433-49c0-a3eb-5361f7aa22de"

    def put(w):
        w.gateway_id = "gateway-a.1"
        # Older legacy row (ts = now - 30)
        w.record_usage(
            ts=now - 30, user=account_id, group="cs101", token_prefix="lgw_legacy",
            model="glm-5.2", prompt_tokens=11, completion_tokens=0, cached_tokens=0,
            latency_ms=10, status=200, jobid="", requested_model=None, src_id=1,
        )
        # Three newer scheme rows (ts = now - 20..now - 18) that would fill limit=2 if unfiltered
        for i in range(3):
            w.record_usage(
                ts=now - 20 + i, user=account_id, group="cs101", token_prefix=f"lgu_sch{i}",
                model="glm-5.2", prompt_tokens=777, completion_tokens=0, cached_tokens=0,
                latency_ms=10, status=200, jobid="", requested_model=None, src_id=2 + i,
            )
        # Three even newer legacy rows (ts = now - 10..now - 8) that would fill limit=2 for scheme if unfiltered
        for i in range(3):
            w.record_usage(
                ts=now - 10 + i, user=account_id, group="cs101", token_prefix=f"lgw_new{i}",
                model="glm-5.2", prompt_tokens=22, completion_tokens=0, cached_tokens=0,
                latency_ms=10, status=200, jobid="", requested_model=None, src_id=10 + i,
            )

    assert _run_writer(put).errors == 0
    loop = asyncio.new_event_loop()
    tok_idx = UsageDB.WINDOW_COLS.index("token_prefix")

    sch_rows = loop.run_until_complete(
        read_user_rows(DSN, account_id, "cs101", now - 60, now + 10, limit=2, scheme=True)
    )
    assert len(sch_rows) == 2
    assert [r[tok_idx] for r in sch_rows] == ["lgu_sch2", "lgu_sch1"]

    leg_rows = loop.run_until_complete(
        read_user_rows(DSN, account_id, "cs101", now - 60, now + 10, limit=4, scheme=False)
    )
    assert len(leg_rows) == 4
    assert [r[tok_idx] for r in leg_rows] == ["lgw_new2", "lgw_new1", "lgw_new0", "lgw_legacy"]


# ------------------------------------------------ token-sync repair (2026-11) ----
# Scenarios A1-A23 of an internal plan (revision 3) that need
# Postgres. Unit-level cases are in test_token_reconcile.py.
import shutil as _shutil
from datetime import datetime as _dt, timezone as _tz

_PAST = "2000-01-01T00:00:00+00:00"


def _ts_reset():
    _psql("truncate tokens, token_audit restart identity")


def _reconciler(store, mode="on", since=_PAST, dsn=None):
    from llm_gateway.token_reconcile import TokenReconciler
    return TokenReconciler(store, dsn or DSN, mode, since, grace=0.0)


def _pass(rec):
    return asyncio.new_event_loop().run_until_complete(rec.run_pass())


def _assert_pg_equals_file(store):
    from llm_gateway.token_reconcile import instant
    import hashlib
    for r in store.list_all():
        got = _psql("select username, grp, role, coalesce(label,''), allowed_models, revoked_at, md5(hash) "
                    "from tokens where prefix=%s", (r.prefix,))
        assert got and got[0][:5] == (r.user, r.group, r.role, r.label or "", r.allowed_models), r.prefix
        assert instant(got[0][5]) == instant(r.revoked_at), r.prefix
        assert got[0][6] == hashlib.md5(r.hash.encode()).hexdigest(), r.prefix


def _audit_dupes():
    return _psql("select count(*) - count(distinct src_hash), "
                 "count(*) - count(distinct (ts, action, actor, username, prefix, details::text)) from token_audit")[0]


def test_tsr_direct_mutations_converge_once_and_a_second_pass_is_quiet(tmp_path):
    """A3/A6/A9: mutations that never reached Postgres (the CLI, a lost queue) converge in one pass."""
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")                 # no writer: what the CLI does
    _, a = store.issue("alice", group="g", role="member", allowed_models=["m"])
    tok_b, b = store.issue("bob", group="g", role="admin")
    store.revoke(prefix=b.prefix)
    store.set_allowed_models(a.prefix, ["m", "n"])
    rec = _reconciler(store)
    last = _pass(rec)
    assert rec.status["last_error"] is None, rec.status
    assert last["tokens_upserted"] == 2 and last["audit_delivered"] == 4, last
    _assert_pg_equals_file(store)
    assert _audit_dupes() == (0, 0)
    last2 = _pass(rec)
    assert last2["tokens_upserted"] == 0 and last2["audit_delivered"] == 0 and last2["tokens_differing"] == 0
    assert store.verify(tok_b) is None


def test_tsr_backlog_before_the_cutoff_is_never_delivered_by_the_reconciler(tmp_path):
    """A14 / I5."""
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    store.issue("old")
    from datetime import timedelta as _td
    since_dt = _dt.now(_tz.utc).replace(microsecond=0) + _td(seconds=1)     # whole second (review r1 #3)
    while _dt.now(_tz.utc) < since_dt:
        time.sleep(0.05)
    since = since_dt.isoformat()
    store.issue("new")
    last = _pass(_reconciler(store, since=since))
    assert last["audit_backlog"] == 1 and last["audit_delivered"] == 1, last
    assert _psql("select username from token_audit") == [("new",)]
    last = _pass(_reconciler(store, since=None))                  # no cutoff: "on" runs as observe
    assert last.get("would_upsert") == 0 and last["audit_backlog"] == 1 and last["would_deliver"] == 0


def test_tsr_dropped_live_writes_converge_without_duplicates(tmp_path):
    """A4: queue_max=1 drops most live writes; one pass repairs, no duplicate audit rows."""
    from llm_gateway.db import PgWriter
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")

    async def go():
        w = PgWriter(dsn=DSN, queue_max=1, gateway_id="test")
        await w.start()
        store.pg = w
        recs = [store.issue(f"u{i}")[1] for i in range(10)]
        for r in recs[:5]:
            store.revoke(prefix=r.prefix)
        await asyncio.sleep(1.0)
        await w.stop()
        return w
    w = asyncio.new_event_loop().run_until_complete(go())
    assert w.dropped > 0
    store.pg = None
    last = _pass(_reconciler(store))
    assert rec_ok(last)
    _assert_pg_equals_file(store)
    assert _psql("select count(*) from token_audit") == [(15,)] and _audit_dupes() == (0, 0)


def rec_ok(last):
    return last.get("write_errors", 0) == 0


def test_tsr_unreachable_postgres_then_back(tmp_path):
    """A5: a class name only while Postgres is unreachable; converges when it is back."""
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    store.issue("x")
    rec = _reconciler(store, dsn="postgresql://postgres@127.0.0.1:1/postgres")
    _pass(rec)
    assert rec.status["last_error"] in ("OperationalError", "OperationalError/08006", "OperationalError/08001"), rec.status
    rec.dsn = DSN
    last = _pass(rec)
    assert rec.status["last_error"] is None and last["tokens_upserted"] == 1 and last["audit_delivered"] == 1


def test_tsr_restored_file_has_its_revocation_reapplied_and_observe_writes_nothing(tmp_path):
    """A7: tokens.json restored to a pre-revocation copy."""
    from llm_gateway.token_reconcile import instant
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    path = tmp_path / "tokens.json"
    store = TokenStore(path)
    tok, a = store.issue("victim")
    _pass(_reconciler(store))
    _shutil.copy2(path, tmp_path / "old.json")
    store.revoke(prefix=a.prefix)
    _pass(_reconciler(store))
    pg_rev = _psql("select revoked_at from tokens where prefix=%s", (a.prefix,))[0][0]
    assert pg_rev is not None
    os.replace(tmp_path / "old.json", path)                      # the restore
    assert store.verify(tok) is not None                         # the hole this closes
    before = path.read_bytes(); n_audit = _psql("select count(*) from token_audit")
    last = _pass(_reconciler(store, mode="observe"))
    assert last["would_reapply"] == 1 and path.read_bytes() == before
    assert _psql("select count(*) from token_audit") == n_audit
    last = _pass(_reconciler(store))
    assert last["reapplied"] == 1, last
    assert store.verify(tok) is None
    assert instant(store.list_all()[0].revoked_at) == instant(pg_rev)
    assert _psql("select revoked_at is not null from tokens where prefix=%s", (a.prefix,)) == [(True,)]
    assert _psql("select count(*) from token_audit where action='revoke_reapplied' and prefix=%s", (a.prefix,)) == [(1,)]
    assert _pass(_reconciler(store))["reapplied"] == 0


def test_tsr_postgres_reset_is_redelivered_without_duplicates(tmp_path):
    """A8: Postgres set back to before a revocation (row active, audit rows gone)."""
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    _, a = store.issue("a"); store.revoke(prefix=a.prefix)
    _pass(_reconciler(store))
    _psql("update tokens set revoked_at = null"); _psql("truncate token_audit restart identity")
    last = _pass(_reconciler(store))
    assert last["tokens_upserted"] == 1 and last["audit_delivered"] == 2
    _assert_pg_equals_file(store)
    assert _audit_dupes() == (0, 0)


def test_tsr_guarded_upsert_keeps_revocations_identities_and_newer_rows():
    """A13, I3, I9: the shared statement at SQL level. The T0 guard is driven with T0 before and
    after a row's updated_at, standing in for a live write that lands after or before the
    reconciler's snapshot."""
    import psycopg
    from llm_gateway.db import TOKEN_UPSERT_SQL, TOKEN_UPSERT_SQL_AT, token_params
    _ts_reset()
    r = types.SimpleNamespace(prefix="lgw_guard001", hash="h" * 64, user="u", group="g", role="member", label=None,
                              allowed_models=[], created_at="2026-11-01T00:00:00+00:00",
                              revoked_at="2026-11-02T00:00:00+00:00")
    with psycopg.connect(DSN, autocommit=True) as c:
        assert c.execute(TOKEN_UPSERT_SQL, token_params(r)).rowcount == 1
        r.revoked_at = None; r.role = "admin"                    # a stale file: active again
        assert c.execute(TOKEN_UPSERT_SQL, token_params(r)).rowcount == 1
        assert c.execute("select revoked_at is not null, role from tokens").fetchall() == [(True, "admin")]
        r.hash = "x" * 64                                        # same prefix, different identity
        assert c.execute(TOKEN_UPSERT_SQL, token_params(r)).rowcount == 0
        assert c.execute("select hash from tokens").fetchone()[0] == "h" * 64
        r.hash = "h" * 64; r.role = "owner"
        t0 = c.execute("select now() - interval '1 hour'").fetchone()[0]
        assert c.execute(TOKEN_UPSERT_SQL_AT, token_params(r) + (t0,)).rowcount == 0   # a newer live write wins
        t0 = c.execute("select now() + interval '1 second'").fetchone()[0]
        assert c.execute(TOKEN_UPSERT_SQL_AT, token_params(r) + (t0,)).rowcount == 1
    # the live mirror uses the same statement: a stale record cannot clear the revocation
    r.revoked_at = None
    w = _run_writer(lambda w: w.upsert_token(r))
    assert w.errors == 0 and _psql("select revoked_at is not null from tokens") == [(True,)]


def test_tsr_resurrection_repair_leaves_a_conflicting_token_alone(tmp_path):
    """A18 / B3."""
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    _, a = store.issue("a"); _, b = store.issue("b")
    _pass(_reconciler(store))
    _psql("update tokens set revoked_at = now() where prefix=%s", (a.prefix,))
    _psql("update tokens set hash = %s where prefix=%s", ("z" * 64, b.prefix))
    b_before = _psql("select hash, updated_at, revoked_at from tokens where prefix=%s", (b.prefix,))
    last = _pass(_reconciler(store))
    assert last["reapplied"] == 1 and last["hash_conflicts"] == 1, last
    assert _psql("select hash, updated_at, revoked_at from tokens where prefix=%s", (b.prefix,)) == b_before
    assert [r.prefix for r in store.list_all() if r.revoked_at] == [a.prefix]


def test_tsr_backfill_cannot_clear_a_revocation_or_replace_an_identity(tmp_path):
    """A17 / B2."""
    from llm_gateway.db.backfill import backfill
    from llm_gateway.tokens import TokenStore
    import io
    _ts_reset()
    path = tmp_path / "tokens.json"
    store = TokenStore(path)
    _, a = store.issue("a")
    _, b = store.issue("b")
    _shutil.copy2(path, tmp_path / "old.json")
    store.revoke(prefix=a.prefix)
    _pass(_reconciler(store))
    _psql("truncate token_audit restart identity")
    old = json.loads((tmp_path / "old.json").read_text())
    old["tokens"].append(dict(old["tokens"][0], prefix="lgw_extra001", hash="q" * 64))
    old["tokens"][0]["role"] = "owner"
    assert old["tokens"][1]["prefix"] == b.prefix
    old["tokens"][1]["hash"] = "w" * 64                          # same prefix, different identity
    old["tokens"][1]["role"] = "admin"
    (tmp_path / "old.json").write_text(json.dumps(old))
    from llm_gateway.usage import UsageDB
    UsageDB(tmp_path / "u.db")
    out = io.StringIO()
    res = backfill(DSN, tmp_path / "u.db", tmp_path / "old.json", out=out)
    assert res["audit_new"] == 0 and _psql("select count(*) from token_audit") == [(0,)]
    assert _psql("select revoked_at is not null, role from tokens where prefix=%s", (a.prefix,)) == [(True, "owner")]
    assert _psql("select hash from tokens where prefix=%s", (a.prefix,))[0][0] == a.hash
    assert _psql("select hash, role from tokens where prefix=%s", (b.prefix,)) == [(b.hash, "member")]
    assert res["token_conflicts"] == [b.prefix] and f"token {b.prefix}: NOT written" in out.getvalue()
    assert "w" * 64 not in out.getvalue() and b.hash not in out.getvalue()


def test_tsr_purge_keeps_revocations_until_postgres_holds_them(tmp_path, monkeypatch):
    """A19 / B4: direct revoke -> purge keeps it -> reconcile -> purge removes it -> an older
    file restored -> the reconciler re-applies the revocation from Postgres."""
    from llm_gateway import admin
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    path = tmp_path / "tokens.json"
    cfgf = tmp_path / "gw.toml"; cfgf.write_text("[gateway]\npassive = false\n")
    monkeypatch.setattr(admin, "ROLE_FILE", tmp_path / "role")
    cli = lambda *a: admin.main(["--config", str(cfgf), "--tokens-file", str(path), *a])
    store = TokenStore(path)
    tok, a = store.issue("a")
    _shutil.copy2(path, tmp_path / "old.json")
    store.revoke(prefix=a.prefix)
    assert cli("purge-revoked", "--dsn", DSN) == 0
    assert [r.prefix for r in TokenStore(path).list_all()] == [a.prefix]          # kept: not durable
    _pass(_reconciler(store))
    assert cli("purge-revoked", "--dsn", DSN) == 0
    assert TokenStore(path).list_all() == []
    os.replace(tmp_path / "old.json", path)
    store = TokenStore(path)
    assert store.verify(tok) is not None
    assert _pass(_reconciler(store))["reapplied"] == 1
    assert store.verify(tok) is None


def test_tsr_pg_audit_reconcile_refusals_failure_and_retry(tmp_path):
    """A12: dry run, refusals, a Postgres failure after the provenance append, a clean retry."""
    from llm_gateway import audit_reconcile as ar
    from llm_gateway.tokens import TokenStore, _iso_now
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    _, a = store.issue("a"); store.issue("b"); store.revoke(prefix=a.prefix)
    st = ar.dry_run(DSN, store)
    assert len(st["missing"]) == 3 and st["pg_only"] == [] and st["legacy"] == 0
    kw = dict(reason="test", actor="cli:test", now_iso=_iso_now)
    with pytest.raises(RuntimeError, match="sha256"):
        ar.apply(DSN, store, expect=3, file_sha256="0" * 64, **kw)
    with pytest.raises(RuntimeError, match="missing now"):
        ar.apply(DSN, store, expect=2, file_sha256=st["sha256"], **kw)
    real = ar.audit_row

    def failing(entry):                         # a database error after the provenance append
        if entry.get("action") == "audit_reconcile":
            return ("select 1/0", ())
        return real(entry)
    ar.audit_row = failing
    try:
        with pytest.raises(ar.ApplyFailed, match="rolled back.*IS in the audit file"):
            ar.apply(DSN, store, expect=3, file_sha256=st["sha256"], **kw)
    finally:
        ar.audit_row = real
    assert _psql("select count(*) from token_audit") == [(0,)]                    # rolled back
    st = ar.dry_run(DSN, store)
    assert len(st["missing"]) == 4                                               # + the first summary
    import psycopg

    def commit_lost(self):
        raise psycopg.OperationalError("injected: connection lost during commit")
    orig_commit = psycopg.Connection.commit
    psycopg.Connection.commit = commit_lost
    try:
        with pytest.raises(ar.ApplyFailed, match="OUTCOME UNKNOWN") as ei:
            ar.apply(DSN, store, expect=4, file_sha256=st["sha256"], **kw)
    finally:
        psycopg.Connection.commit = orig_commit
    assert "injected" not in str(ei.value)                                      # class only
    assert _psql("select count(*) from token_audit") == [(0,)]                    # not committed
    st = ar.dry_run(DSN, store)
    assert len(st["missing"]) == 5                                               # + the second summary
    res = ar.apply(DSN, store, expect=5, file_sha256=st["sha256"], **kw)
    assert res["inserted"] == 6 and _audit_dupes() == (0, 0)
    st = ar.dry_run(DSN, store)
    assert st["missing"] == [] and st["pg_only"] == []
    with pytest.raises(RuntimeError, match="nothing to deliver"):
        ar.apply(DSN, store, expect=0, file_sha256=st["sha256"], **kw)
    _psql("insert into token_audit (ts, action, actor, src_hash) values (now(), 'issue', 'x', %s)", ("f" * 64,))
    store.issue("c")
    st = ar.dry_run(DSN, store)
    with pytest.raises(RuntimeError, match="not in the file"):
        ar.apply(DSN, store, expect=1, file_sha256=st["sha256"], **kw)
    # the lock is respected and bounded: another holder makes apply wait, then give up
    import subprocess, sys as _sys
    holder = subprocess.Popen([_sys.executable, "-c",
                               "import fcntl,os,sys,time; fd=os.open(sys.argv[1], os.O_RDWR|os.O_CREAT, 0o600); "
                               "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(30)",
                               str(store.lock_path)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        old = ar.LOCK_TIMEOUT_SECONDS; ar.LOCK_TIMEOUT_SECONDS = 0.5
        try:
            with pytest.raises(TimeoutError):
                ar.apply(DSN, store, expect=1, file_sha256=st["sha256"], **kw)
        finally:
            ar.LOCK_TIMEOUT_SECONDS = old
    finally:
        holder.kill(); holder.wait()


def test_tsr_legacy_rows_suspend_audit_replay_but_not_token_state(tmp_path):
    """A23 / N2."""
    from llm_gateway import audit_reconcile as ar
    from llm_gateway.tokens import TokenStore, _iso_now
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    _, a = store.issue("a")
    e = json.loads(store.audit_path.read_text().splitlines()[0])
    _psql("insert into token_audit (ts, action, actor, username, prefix, details) values (%s,%s,%s,%s,%s,'{}'::jsonb)",
          (e["ts"], e["action"], e["actor"], e["user"], e["prefix"]))
    last = _pass(_reconciler(store))
    assert last["audit_legacy_rows"] == 1 and last["audit_delivered"] == 0 and last["tokens_upserted"] == 1
    assert _psql("select count(*) from token_audit") == [(1,)]
    # review r1 #2: a re-applied revocation is repaired in the file, but its audit line waits too
    _psql("update tokens set revoked_at = now() where prefix=%s", (a.prefix,))
    last = _pass(_reconciler(store))
    assert last["reapplied"] == 1 and last["audit_delivered"] == 0, last
    assert store.list_all()[0].revoked_at is not None
    assert _psql("select count(*) from token_audit") == [(1,)]
    assert "revoke_reapplied" in store.audit_path.read_text()
    st = ar.dry_run(DSN, store)
    with pytest.raises(RuntimeError, match="legacy"):
        ar.apply(DSN, store, expect=len(st["missing"]), file_sha256=st["sha256"], reason="t", actor="cli:t",
                 now_iso=_iso_now)


def test_tsr_parity_names_each_difference_by_identity(tmp_path):
    """A11 / R4."""
    import io
    from llm_gateway.db.backfill import parity
    from llm_gateway.tokens import TokenStore
    from llm_gateway.usage import UsageDB
    _psql("truncate usage, job_history, priority_estimates restart identity")
    _ts_reset()
    UsageDB(tmp_path / "u.db")
    store = TokenStore(tmp_path / "tokens.json")
    recs = [store.issue(f"u{i}")[1] for i in range(5)]
    _pass(_reconciler(store))
    out = io.StringIO()
    assert parity(DSN, tmp_path / "u.db", tmp_path / "tokens.json", out=out) is True, out.getvalue()
    _psql("update tokens set role='admin' where prefix=%s", (recs[0].prefix,))
    _psql("update tokens set hash=%s where prefix=%s", ("y" * 64, recs[1].prefix))
    _psql("delete from tokens where prefix=%s", (recs[2].prefix,))
    _psql("insert into tokens (prefix, hash, username, grp, role, created_at) values ('lgw_retained', %s, 'old', 'g', 'member', now())", ("r" * 64,))
    _psql("insert into token_audit (ts, action, actor, src_hash) values (now(), 'issue', 'x', %s)", ("p" * 64,))
    store.issue("late")
    store.revoke(prefix=recs[3].prefix)          # revoked in both, at different instants, AND a role diff
    _psql("update tokens set revoked_at = now() - interval '1 day', role = 'admin' where prefix=%s", (recs[3].prefix,))
    out = io.StringIO()
    assert parity(DSN, tmp_path / "u.db", tmp_path / "tokens.json", out=out, audit_since=_PAST) is False
    text = out.getvalue()
    assert f"token {recs[0].prefix}: differs in role" in text
    assert f"token {recs[1].prefix}: HASH CONFLICT" in text
    assert f"token {recs[2].prefix}: missing in postgres" in text
    assert "tokens retained in postgres only" in text and "token lgw_retained: retained in postgres only" in text
    # 6 in the file; recs 0-3 and "late" differ; recs[3] is in two categories and counts once
    assert "postgres=             1" in text.split("tokens equal by identity")[1].splitlines()[0], text
    assert f"token {recs[3].prefix}: differs in role" in text and f"token {recs[3].prefix}: revoked in both" in text
    assert "not in the file" in text and "missing in postgres" in text
    for r in store.list_all():
        assert r.hash not in text
    assert "y" * 64 not in text and "p" * 64 not in text


def test_tsr_gateway_api_paths_mirror_once_each(pg_env, client):
    """A1/A2: issue, POST revoke and both DELETE branches each give exactly one audit row."""
    _ts_reset()
    sa = hdr(pg_env["tokens"]["superadmin"])
    r = client.post("/v1/admin/tokens", headers=sa, json={"user": "apiuser", "group": "cs101", "role": "member"})
    assert r.status_code == 200, r.text
    p1 = r.json()["prefix"]
    r = client.post("/v1/admin/tokens", headers=sa, json={"user": "apiuser2", "group": "cs101", "role": "member"})
    p2 = r.json()["prefix"]
    r = client.post("/v1/admin/tokens", headers=sa, json={"user": "apiuser3", "group": "cs101", "role": "member"})
    p3 = r.json()["prefix"]
    assert client.post("/v1/admin/tokens/revoke", headers=sa, json={"prefix": p1}).json()["revoked"] == 1
    assert client.delete(f"/v1/admin/users/{p2}", headers=sa).status_code == 200
    assert client.delete(f"/v1/admin/users/{p3}", headers=hdr(pg_env["tokens"]["project_admin"])).status_code == 200
    want = {("issue", p1), ("issue", p2), ("issue", p3), ("revoke", p1), ("revoke", p2), ("revoke_scoped", p3)}
    for _ in range(100):
        rows = _psql("select action, coalesce(details->'tokens'->>0, prefix) from token_audit")
        if set(rows) >= want and len(rows) == 6:
            break
        time.sleep(0.05)
    assert sorted(rows) == sorted(want) and _audit_dupes() == (0, 0)
    for _ in range(100):
        if _psql("select count(*) from tokens where prefix in (%s,%s,%s) and revoked_at is not null", (p1, p2, p3)) == [(3,)]:
            break
        time.sleep(0.05)
    _assert_pg_equals_file(pg_env["cfg"].token_store)


@pytest.fixture
def standby_env(pg_env):
    pg_env["cfg"].passive = True                     # configured passive, before the app is built
    return pg_env


def test_tsr_promoted_standby_never_writes_the_token_mirror(standby_env, client):
    """A10 / B1: after promotion the API accepts token changes, but nothing reaches Postgres."""
    _ts_reset()
    cfg = standby_env["cfg"]
    assert cfg.token_store.pg is None
    body = client.get("/health").json()
    assert body["postgres"]["token_reconcile"] == {"mode": "standby"}
    cfg.passive = False                              # runtime promotion
    r = client.post("/v1/admin/tokens", headers=hdr(standby_env["tokens"]["superadmin"]),
                    json={"user": "promoted", "group": "cs101", "role": "member"})
    assert r.status_code == 200, r.text
    assert any(t.user == "promoted" for t in cfg.token_store.list_all())
    time.sleep(1.0)
    assert _psql("select count(*) from tokens") == [(0,)] and _psql("select count(*) from token_audit") == [(0,)]


def test_tsr_reconciler_runs_on_the_primary_with_priority_off(pg_env, client):
    """A20 / A16: own loop (priority is off in the test config); /health carries no secret."""
    cfg = pg_env["cfg"]
    assert cfg.priority.mode == "off"
    for _ in range(100):
        tr_ = client.get("/health").json()["postgres"]["token_reconcile"]
        if tr_.get("passes", 0) >= 1 and tr_.get("last_ok"):
            break
        time.sleep(0.05)
    assert tr_["effective_mode"] == "observe" and tr_["last_error"] is None, tr_
    text = client.get("/health").text
    for r in cfg.token_store.list_all():
        assert r.hash not in text


def test_tsr_a_unique_violation_never_leaks_the_hash(tmp_path, caplog):
    """A16 / B8: a forced unique violation is logged as a class/SQLSTATE only."""
    import logging
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    _, a = store.issue("a")
    _psql("insert into tokens (prefix, hash, username, grp, role, created_at) values ('lgw_other001', %s, 'o', 'g', 'member', now())",
          (a.hash,))
    caplog.set_level(logging.INFO, logger="llm_gateway.token_reconcile")
    rec = _reconciler(store)
    last = _pass(rec)
    assert last["write_errors"] == 1 and last["tokens_upserted"] == 0
    assert "UniqueViolation/23505" in caplog.text and a.hash not in caplog.text
    assert a.hash not in json.dumps(rec.health())


def _pg_fingerprint():
    return (_psql("select prefix, hash, revoked_at, updated_at from tokens order by prefix"),
            _psql("select count(*) from token_audit"))


def test_tsr_a_bad_file_or_trail_ends_the_pass_with_no_write(tmp_path):
    """A21: corrupt tokens.json after a good load, then an unreadable .audit: no Postgres write, no
    file write, the error class only."""
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    path = tmp_path / "tokens.json"
    store = TokenStore(path)
    _, a = store.issue("a")
    _pass(_reconciler(store))
    store.issue("b")                                           # pending work the bad pass must not do
    good = path.read_bytes()
    before = _pg_fingerprint()
    path.write_text("{corrupt")
    rec = _reconciler(store)
    _pass(rec)
    assert rec.status["last_error"] in ("RuntimeError", "Error"), rec.status
    assert _pg_fingerprint() == before and path.read_text() == "{corrupt"
    path.write_bytes(good)
    store.audit_path.chmod(0)
    try:
        _pass(rec)
        assert rec.status["last_error"] in ("PermissionError", "Error"), rec.status
        assert _pg_fingerprint() == before and path.read_bytes() == good
    finally:
        store.audit_path.chmod(0o600)
    assert _pass(rec)["tokens_upserted"] == 1 and rec.status["last_error"] is None


def test_tsr_a_held_lock_gives_lock_busy_and_no_later_file_write(tmp_path):
    """A22 at pass level: another process holds the tokens lock while a revocation needs re-applying."""
    import subprocess, sys as _sys
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    path = tmp_path / "tokens.json"
    store = TokenStore(path)
    tok, a = store.issue("a")
    _pass(_reconciler(store))
    _psql("update tokens set revoked_at = now() where prefix=%s", (a.prefix,))
    before = path.read_bytes()
    holder = subprocess.Popen([_sys.executable, "-c",
                               "import fcntl,os,sys,time; fd=os.open(sys.argv[1], os.O_RDWR|os.O_CREAT, 0o600); "
                               "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(30)",
                               str(store.lock_path)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        from llm_gateway.token_reconcile import TokenReconciler
        rec = TokenReconciler(store, DSN, "on", _PAST, grace=0.0, file_lock_timeout=0.5)
        t0 = time.monotonic()
        last = _pass(rec)
        assert time.monotonic() - t0 < 5
        assert last["lock_busy"] == 1 and last["reapplied"] == 0, last
    finally:
        holder.kill(); holder.wait()
    time.sleep(0.3)
    assert path.read_bytes() == before                         # nothing deferred past the timeout
    assert store.verify(tok) is not None
    assert _pass(rec)["reapplied"] == 1 and store.verify(tok) is None


def test_tsr_a_reapply_at_the_cutoff_is_delivered_or_replayed(tmp_path, monkeypatch):
    """Review r1 #3 / r2 note 2: the re-apply's audit line is stamped exactly at the whole-second
    cutoff (fixed clock); the immediate insert fails once, and the next pass delivers the line (it
    is not stranded as backlog)."""
    import psycopg
    from llm_gateway import token_reconcile as trm
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    tok, a = store.issue("a")
    since = _dt.now(_tz.utc).replace(microsecond=0)
    _pass(_reconciler(store, since=_PAST))
    _psql("update tokens set revoked_at = now() where prefix=%s", (a.prefix,))
    real = trm.TokenReconciler._write

    async def fail_reapplied(con, last, sql, params):
        if "revoke_reapplied" in params:
            raise psycopg.OperationalError("injected")
        return await real(con, last, sql, params)
    monkeypatch.setattr(trm.TokenReconciler, "_write", staticmethod(fail_reapplied))
    rec = _reconciler(store, since=since.isoformat())
    while _dt.now(_tz.utc) < since:                             # the cutoff must be in the past
        time.sleep(0.05)
    import llm_gateway.tokens as tokmod
    monkeypatch.setattr(tokmod, "_iso_now", lambda: since.isoformat(timespec="seconds"))
    last = _pass(rec)
    assert (last["reapplied"], rec.status["last_error"]) == (1, "OperationalError"), (last, rec.status)
    assert store.verify(tok) is None
    assert _psql("select count(*) from token_audit where action='revoke_reapplied'") == [(0,)]
    line = json.loads(store.audit_path.read_text().splitlines()[-1])
    assert line["action"] == "revoke_reapplied" and line["ts"] == since.isoformat(timespec="seconds")
    monkeypatch.setattr(trm.TokenReconciler, "_write", staticmethod(real))
    last = _pass(rec)
    assert last["audit_delivered"] == 1 and last["audit_backlog"] == 0, last     # issue line delivered earlier
    assert _psql("select ts from token_audit where action='revoke_reapplied'") == [(since,)]


def test_tsr_stop_during_a_pass_writes_nothing_more_and_rolls_back(tmp_path, monkeypatch):
    """Review r1 #1: the stop flag is honoured between statements; the pass's writes roll back."""
    from llm_gateway import token_reconcile as trm
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    store = TokenStore(tmp_path / "tokens.json")
    for i in range(5):
        store.issue(f"u{i}")
    rec = _reconciler(store)
    real, calls = trm.TokenReconciler._write, []

    async def stop_after_first(con, last, sql, params):
        calls.append(1)
        n = await real(con, last, sql, params)
        rec.stop.set()
        return n
    monkeypatch.setattr(trm.TokenReconciler, "_write", staticmethod(stop_after_first))
    last = _pass(rec)
    assert len(calls) == 1 and last["aborted"] == "stopping", last
    assert _psql("select count(*) from tokens") == [(0,)] and _psql("select count(*) from token_audit") == [(0,)]


def test_tsr_shutdown_during_a_lock_wait_finishes_the_pass_without_a_file_write(tmp_path):
    """Review r1 #1 / A22: shutdown while the re-apply waits for a held lock. shutdown() returns
    after the bounded wait, the pass has finished, and the file is unchanged, also after the
    holder releases."""
    import subprocess, sys as _sys
    from llm_gateway.token_reconcile import TokenReconciler
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    path = tmp_path / "tokens.json"
    store = TokenStore(path)
    tok, a = store.issue("a")
    _pass(_reconciler(store))
    _psql("update tokens set revoked_at = now() where prefix=%s", (a.prefix,))
    before = path.read_bytes()
    holder = subprocess.Popen([_sys.executable, "-c",
                               "import fcntl,os,sys,time; fd=os.open(sys.argv[1], os.O_RDWR|os.O_CREAT, 0o600); "
                               "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(30)",
                               str(store.lock_path)], stdout=subprocess.PIPE, text=True)
    rec = TokenReconciler(store, DSN, "on", _PAST, grace=0.0, file_lock_timeout=1.0, interval=3600)
    try:
        assert holder.stdout.readline().strip() == "held"

        async def go():
            task = asyncio.create_task(rec.loop(asyncio.Event()))
            for _ in range(100):                                # until the pass is in the lock wait
                await asyncio.sleep(0.02)
                if rec._in_pass and rec.status["passes"] == 1:
                    break
            await asyncio.sleep(0.3)
            t0 = time.monotonic()
            outcome = await rec.shutdown(task, wait=10)
            return outcome, time.monotonic() - t0, task.done()
        outcome, took, done = asyncio.new_event_loop().run_until_complete(go())
    finally:
        holder.kill(); holder.wait()
    assert outcome == "finished" and done and took < 5, (outcome, took)
    assert rec.status["last"]["lock_busy"] == 1 and rec.status["last"]["reapplied"] == 0
    time.sleep(0.3)
    assert path.read_bytes() == before and store.verify(tok) is not None


def test_tsr_shutdown_waits_for_a_stalled_reapply_that_passed_its_stop_check(tmp_path):
    """Review r2 #1: the re-apply passed its stop check and stalls inside the file write beyond
    every shutdown deadline. shutdown() does not return until it finishes; afterwards nothing
    changes on disk."""
    import threading
    from llm_gateway.token_reconcile import TokenReconciler
    from llm_gateway.tokens import TokenStore
    _ts_reset()
    path = tmp_path / "tokens.json"
    store = TokenStore(path)
    tok, a = store.issue("a")
    _pass(_reconciler(store))
    _psql("update tokens set revoked_at = now() where prefix=%s", (a.prefix,))
    entered, release = threading.Event(), threading.Event()
    real_write = store._write_locked
    on_disk = path.read_bytes()

    def stalled_write(*args, **kw):          # called by reapply_revocation after its stop check
        entered.set()
        release.wait(30)
        return real_write(*args, **kw)
    store._write_locked = stalled_write
    rec = TokenReconciler(store, DSN, "on", _PAST, grace=0.0, interval=3600)

    async def go():
        task = asyncio.create_task(rec.loop(asyncio.Event()))
        await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
        sd = asyncio.create_task(rec.shutdown(task, wait=0.2, cancel_wait=0.2, worker_warn=0.1))
        await asyncio.sleep(1.0)                                 # well past wait + cancel_wait
        early = sd.done()
        unchanged = path.read_bytes() == on_disk                # the stalled write has not landed
        release.set()
        outcome = await asyncio.wait_for(sd, 10)
        return early, unchanged, outcome
    early, unchanged, outcome = asyncio.new_event_loop().run_until_complete(go())
    assert not early and unchanged, (early, unchanged)
    assert "waited for the file worker" in outcome, outcome
    after = path.read_bytes()
    assert store.verify(tok) is None and "revoke_reapplied" in store.audit_path.read_text()
    time.sleep(0.3)
    assert path.read_bytes() == after
    with pytest.raises(RuntimeError):                             # no file work after shutdown
        asyncio.new_event_loop().run_until_complete(rec._in_thread(lambda: None))
