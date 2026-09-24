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
assert "@" not in DSN.split("//", 1)[-1].split("@")[0] or ":" not in DSN.split("//", 1)[-1].split("@")[0], \
    "LLMGW_TEST_DSN must not embed a password — use PGPASSWORD"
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
    _psql("truncate usage, job_history, workers, submit_leases, tokens, token_audit restart identity")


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
    _psql("truncate usage, job_history, tokens, token_audit restart identity")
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
    assert r1["audit_new"] == 3 and r2["audit_new"] == 0                            # issue, issue, revoke
    assert _psql("select count(*) from usage") == [(23,)] and _psql("select count(*) from token_audit") == [(3,)]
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
    _psql("truncate usage, job_history, tokens, token_audit restart identity")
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
    """Regression for the review finding: GATEWAY_HOST and the standby each have SQLite
    rowids starting at 1. Rows with the same src_id from different gateways must
    both land; the same (gateway, src_id) twice must dedupe (counted as noop)."""
    from llm_gateway.db import PgWriter
    _psql("truncate usage restart identity")
    def put(w):
        for gw in ("GATEWAY_HOST", "STANDBY_HOST", "STANDBY_HOST"):
            w.gateway_id = f"{gw}.123"
            w.record_usage(ts=int(time.time()), user="u", group="g", token_prefix="p", model="m", prompt_tokens=1,
                           completion_tokens=1, cached_tokens=0, latency_ms=1, status=200, jobid="", requested_model=None, src_id=1)
    w = _run_writer(put)
    assert w.errors == 0 and w.written == 2 and w.noop == 1
    assert _psql("select src_gateway from usage where src_id=1 order by 1") == [("GATEWAY_HOST",), ("STANDBY_HOST",)]


def test_job_history_upsert_updates_in_place():
    from llm_gateway.db import PgWriter
    _psql("truncate job_history restart identity")
    row = {"jobid": "77.PBS_SERVER", "jobid_short": "77", "group_name": "g", "model": "m", "served_name": "m", "state": "ready"}
    def put(w):
        w.gateway_id = "GATEWAY_HOST.1"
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
        w = PgWriter(dsn=DSN, gateway_id="GATEWAY_HOST.9"); await w.start(); db.pg = w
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
