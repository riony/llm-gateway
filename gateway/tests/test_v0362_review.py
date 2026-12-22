"""v0.3.62 review of 08e0963 (2026-10-07): nine reproduced gaps, each now a guard.

  1 identity      -- a group owner's same-name token never gets permanent priority
  2 admin view    -- a same-name admin in another group sees none of the victim's rows
  3 accounting    -- a stream that reports no usage is estimated, and counted as such
  4 bursts        -- simultaneous requests are charged in flight as they are decided
  5 replay        -- the ledger is read once per record: live + replay never overlap
  6 failover      -- promotion replays shared history; unreachable = reported, retried
  7 rollback      -- a flagged worker never receives a client-chosen priority
  8 scope         -- the level goes only to the worker that registered the flag
  9 caller level  -- the admin view computes the caller with their current token
The reviewer's scenarios (/tmp/llmgw-review-v0362/test_review.py) with the
assertions turned to the intended behaviour.
"""
import asyncio
import dataclasses
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastapi.responses import JSONResponse

from llm_gateway.priority import SHARED_INTERVAL_SECONDS, PriorityTracker
from llm_gateway.usage import UsageScanner
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)
from test_v0362_priority import T0, _Cfg, _chat, _ready, _row, _set, _settle, worker  # noqa: F401


def _share_with_cs101(cfg):
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"], shared_with=("cs101",))
    cfg.groups["cs101"] = dataclasses.replace(cfg.groups["cs101"], shares_workers_with=("gateway-admin",))


def _issue(client, test_env, issuer, **body):
    r = client.post("/v1/admin/tokens", headers=hdr(test_env["tokens"][issuer]), json=body)
    assert r.status_code == 200, r.text
    return r.json()


# 1 ---------------------------------------------------------------------------
def test_a_group_owner_cannot_mint_permanent_priority(client, test_env, worker):
    _set(client, mode="enforce", models=("glm-5.2",), permanent_users=("svc-llmgw", "operator"))
    _share_with_cs101(test_env["cfg"])
    fake = _issue(client, test_env, "project_owner", user="svc-llmgw", role="member")
    assert fake["group"] == "cs101"
    assert _chat(client, fake["token"]).status_code == 200
    assert worker.requests[-1]["body"]["priority"] == 20               # not 100
    owner = _issue(client, test_env, "project_owner", user="operator", role="owner")   # cs101 owner named operator
    _chat(client, owner["token"])
    assert worker.requests[-1]["body"]["priority"] == 30               # an admin, not permanent
    _chat(client, test_env["tokens"]["superadmin"])                    # the real superadmin token
    assert worker.requests[-1]["body"]["priority"] == 100


def test_a_listed_token_record_is_permanent_whatever_its_role(client, test_env, worker):
    member = _issue(client, test_env, "superadmin", user="agent", role="member")
    _set(client, mode="enforce", models=("glm-5.2",), permanent_tokens=(member["token"][:12],))
    _chat(client, member["token"])
    assert worker.requests[-1]["body"]["priority"] == 100
    other = _issue(client, test_env, "superadmin", user="agent", role="member")    # same name, new token
    _chat(client, other["token"])
    assert worker.requests[-1]["body"]["priority"] == 20


# 2 ---------------------------------------------------------------------------
def test_a_same_name_admin_elsewhere_sees_nothing_of_the_victim(client, test_env):
    _set(client)
    tr = client.app.state.priority
    tr.ingest([_row(10**9, time.time(), "victim", "gateway-admin", "glm-5.2", prompt=777)])
    impostor = _issue(client, test_env, "project_owner", user="victim", role="admin")
    data = client.get("/v1/admin/priority", headers=hdr(impostor["token"])).json()
    assert data["caller"]["group"] == "cs101"
    assert data["caller"]["models"] == [] and data["users"] == []
    assert "777" not in json.dumps({k: v for k, v in data.items() if k != "status"})


# 3 ---------------------------------------------------------------------------
def test_a_stream_without_usage_is_estimated_and_counted():
    tr = PriorityTracker(_Cfg())
    d, hid = tr.reserve(user="u", role="member", group="default-group", model="m", now=T0)
    scanner = UsageScanner(Mock(), user="u", group="default-group", token_prefix="fake", model="m")
    got = []
    scanner.on_finish = lambda c, _st: got.append(tr.end(
        hid, found=c.found, prompt_est=4000 // 4,
        completion_est=max(0, scanner.events - scanner.done_events), now=T0))
    for _ in range(200):
        scanner.feed(b'data: {"choices":[{"delta":{"content":"generated words "}}]}\n\n')
    scanner.feed(b"data: [DONE]\n\n")
    scanner.finish(200)
    assert got == [("default-group", "u", "m", 1000 + 4 * 200)]                  # to persist
    assert tr.inflight(("default-group", "u", "m"), T0) == 0
    assert tr.accounting["estimated"] == 1 and tr.accounting["estimated_tokens"] == 1800
    tr.ingest_estimates([(1, T0, "default-group", "u", "m", 1800)])               # counted when read back
    tr.ingest_estimates([(1, T0, "default-group", "u", "m", 1800)])               # ... once
    assert tr.score(("default-group", "u", "m"), T0) == 1800


def test_a_disconnect_before_any_usage_is_estimated_through_the_gateway(client, test_env, worker):
    _set(client)
    worker.prompt_tokens = worker.completion_tokens = 0
    tr = client.app.state.priority
    with patch("llm_gateway.usage.UsageScanner._extract", side_effect=ValueError("garbled")):
        _chat(client, test_env["tokens"]["member_other"])
    _settle(client)
    assert tr.accounting["estimated"] == 1 and tr.score(("gateway-admin", "student2", "glm-5.2")) > 0
    assert client.get("/health").json()["priority"]["accounting"]["estimated"] == 1


# 4 ---------------------------------------------------------------------------
def test_a_simultaneous_burst_sees_itself(client, test_env, worker):
    _set(client, mode="enforce", models=("glm-5.2",))
    reg = client.app.state.registry
    levels, n = [], 24
    flagged = _ready(worker, flagged=True)

    async def run():
        arrivals, lookup_gate, forward_gate = 0, asyncio.Event(), asyncio.Event()

        async def ready(*a, **k):
            nonlocal arrivals
            arrivals += 1
            if arrivals == n:
                lookup_gate.set()
            await asyncio.wait_for(lookup_gate.wait(), 5)
            return flagged

        async def proxy(method, path, fwd, body, headers, cfg, **kw):
            levels.append(json.loads(body)["priority"])
            if len(levels) == n:
                forward_gate.set()
            await asyncio.wait_for(forward_gate.wait(), 5)
            kw["scanner"].finish(200)
            return JSONResponse({"ok": True})

        with patch.object(reg, "find_ready", ready), \
             patch.object(reg, "_open_forward", AsyncMock(return_value=SimpleNamespace(worker=flagged))), \
             patch("llm_gateway.main.proxy_passthrough", proxy):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app),
                                         base_url="http://test") as ac:
                res = await asyncio.gather(*[
                    ac.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member_other"]),
                            json={"model": "glm-5.2", "messages": [{"role": "user", "content": "hello"}]})
                    for _ in range(n)])
        assert all(r.status_code == 200 for r in res)
    client.portal.call(run)
    assert sorted(levels, reverse=True) == [20] * 5 + [15] * 19        # k-th sees k-1 x 20k in flight
    assert not client.app.state.priority._inflight


def test_a_request_refused_before_any_worker_releases_its_charge(client, test_env):
    _set(client)
    reg = client.app.state.registry
    tr = client.app.state.priority
    with patch.object(reg, "find_ready", AsyncMock(return_value=None)), \
         patch.object(reg, "ensure_ready", AsyncMock(side_effect=TimeoutError("boot timed out"))):
        r = _chat(client, test_env["tokens"]["member_other"])
    assert r.status_code == 504
    assert not tr._inflight and tr.accounting["released_unforwarded"] == 1


# 5 ---------------------------------------------------------------------------
def test_live_finish_and_replay_count_a_request_once(client, test_env, worker):
    _set(client)
    tr = client.app.state.priority
    assert _chat(client, test_env["tokens"]["member_other"]).status_code == 200
    _settle(client)
    key = ("gateway-admin", "student2", "glm-5.2")
    assert tr.score(key) == pytest.approx(27, rel=0.01)
    client.portal.call(client.app.state.priority_sync_once)            # read again: nothing new
    rows = client.app.state.usage_db.rows_after(0, 0)
    tr.ingest(rows)                                                    # a replay of the same records
    assert tr.score(key) == pytest.approx(27, rel=0.01)


# 6 ---------------------------------------------------------------------------
@pytest.fixture
def shared_dsn(client, test_env):
    """A configured (fake) shared history. The app's own background loop must not race
    the test with a real read: reads are stubbed and not due until a test asks."""
    cfg = test_env["cfg"]
    old = cfg.postgres_dsn
    cfg.postgres_dsn = "postgresql://u:pw@h:5432/db"
    client.app.state.priority._shared_tried = time.time()
    client.app.state.priority._mirror_tried = time.time()
    with patch("llm_gateway.main.read_usage_after", AsyncMock(return_value=[])), \
         patch("llm_gateway.main.read_estimates_after", AsyncMock(return_value=[])), \
         patch("llm_gateway.main.read_coverage", AsyncMock(return_value=None)), \
         patch("llm_gateway.main.audit_source", AsyncMock(side_effect=OSError("no test database"))), \
         patch("llm_gateway.main.reconcile_estimates", AsyncMock(return_value={"local": 0, "present": 0, "pushed": 0})):
        yield
    cfg.postgres_dsn = old


def _local(client, user, prompt, age=10):
    db = client.app.state.usage_db
    db.record(user=user, group="gateway-admin", token_prefix="fake", model="glm-5.2", prompt_tokens=prompt,
              completion_tokens=0, cached_tokens=0, latency_ms=1, status=200)
    with db._connect() as con:
        con.execute("update usage set ts = ? where user = ?", (int(time.time()) - age, user))
    return db.rows_after(0, 0)[-1][0]


def _sync(client, **kw):
    client.portal.call(lambda: client.app.state.priority_sync_once(**kw))


def test_promotion_adds_the_primarys_history_and_never_counts_a_record_twice(client, test_env, shared_dsn):
    _set(client)
    tr = client.app.state.priority
    rid = _local(client, "student2", 2_000_000)                         # served by THIS host
    _sync(client)
    key = ("gateway-admin", "student2", "glm-5.2")
    assert tr.score(key) == pytest.approx(2_000_000, rel=5e-3)
    now = int(time.time())
    shared = [(41, "gateway-a", 7, now - 600, "student1x", "gateway-admin", "glm-5.2", 3_000_000, 0, 0),
              (42, tr.local_source, rid, now - 10, "student2", "gateway-admin", "glm-5.2", 2_000_000, 0, 0),
              (43, "gateway-a", 8, now - 60, "x", "course-101", "glm-5.2", 10**9, 0, 0)]
    with patch("llm_gateway.main.read_usage_after", AsyncMock(return_value=shared)) as read:
        _sync(client, promoted=True, wait_shared=True)
    assert read.await_count == 1
    assert tr.score(key) == pytest.approx(2_000_000, rel=5e-3)          # its mirrored copy: same record
    assert tr.score(("gateway-admin", "student1x", "glm-5.2")) == pytest.approx(3_000_000 * 0.5 ** (600 / 3600),
                                                                          rel=5e-3)   # 10 min old
    assert tr.history["shared"]["ok"] and tr.history["shared"]["rows_added"] == 1
    assert tr.shared_cursor == 43 and tr.shared_reason is None


def test_a_lagging_mirror_delays_rows_but_never_erases_known_usage(client, test_env, shared_dsn):
    _set(client)
    tr = client.app.state.priority
    rid = _local(client, "student2", 2_000_000)
    _sync(client)
    key = ("gateway-admin", "student2", "glm-5.2")
    assert tr.score(key) == pytest.approx(2_000_000, rel=5e-3)
    with patch("llm_gateway.main.read_usage_after", AsyncMock(return_value=[])):       # lagging: nothing yet
        _sync(client, promoted=True, wait_shared=True)
    assert tr.history["shared"]["ok"] and tr.score(key) == pytest.approx(2_000_000, rel=5e-3)
    late = [(9, tr.local_source, rid, int(time.time()) - 10, "student2", "gateway-admin", "glm-5.2", 2_000_000, 0, 0),
            (10, "gateway-a", 3, int(time.time()) - 5, "student2", "gateway-admin", "glm-5.2", 500_000, 0, 0)]
    tr.request_shared("test")
    with patch("llm_gateway.main.read_usage_after", AsyncMock(return_value=late)):      # caught up
        _sync(client, wait_shared=True)
    assert tr.score(key) == pytest.approx(2_500_000, rel=5e-3)          # only the primary's row is new


def test_a_stalled_shared_read_never_stops_local_accounting(client, test_env, shared_dsn):
    _set(client)
    tr = client.app.state.priority

    async def hung(*a, **k):
        await asyncio.Event().wait()

    async def run():
        with patch("llm_gateway.main.read_usage_after", hung), \
             patch("llm_gateway.main.SHARED_TIMEOUT_SECONDS", 0.2):
            await client.app.state.priority_sync_once(promoted=True)     # returns at once
            _local(client, "student2", 300_000)
            await client.app.state.priority_sync_once()                  # local still read
            assert tr.score(("gateway-admin", "student2", "glm-5.2")) == pytest.approx(300_000, rel=5e-3)
            await asyncio.wait_for(client.app.state.priority_shared_task, 2)
    client.portal.call(run)
    h = tr.history["shared"]
    assert h["ok"] is False and "Timeout" in h["error"] and h["reason"] == "promotion"


def test_unreachable_shared_history_is_reported_scrubbed_and_retried(client, test_env, shared_dsn):
    _set(client)
    tr = client.app.state.priority
    with patch("llm_gateway.main.read_usage_after",
               AsyncMock(side_effect=OSError("connection to postgresql://u:pw@h:5432/db refused"))):
        _sync(client, promoted=True, wait_shared=True)
    h = client.get("/health").json()["priority"]["history"]
    assert h["shared"]["ok"] is False and h["shared_pending"] == "promotion"
    assert "pw" not in h["shared"]["error"]                            # credentials scrubbed
    assert not tr.shared_due(time.time() + 5) and tr.shared_due(time.time() + SHARED_INTERVAL_SECONDS)


def test_the_ledger_loop_notices_a_promotion(client, test_env):
    _set(client)
    cfg = test_env["cfg"]
    cfg.passive = True
    sync = AsyncMock()

    async def run():
        stop = asyncio.Event()
        with patch.object(client.app.state, "priority_sync_once", sync):
            task = asyncio.create_task(client.app.state.priority_ledger_loop(stop, interval=0.02))
            await asyncio.sleep(0.1)
            cfg.passive = False                                        # the failover loop promotes
            await asyncio.sleep(0.1)
            stop.set()
            await task
    client.portal.call(run)
    assert any(c.kwargs.get("promoted") for c in sync.await_args_list)


# 7 ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["observe", "off"])
def test_after_a_rollback_a_flagged_worker_never_gets_the_clients_priority(client, test_env, worker, mode):
    _set(client, mode=mode)
    _chat(client, test_env["tokens"]["member_other"], priority=1000000)
    assert worker.requests[-1]["body"]["priority"] == 20
    _chat(client, test_env["tokens"]["member_other"], path="/v1/responses")   # Responses defaults to 0
    assert worker.requests[-1]["body"]["priority"] == 20


# 8 ---------------------------------------------------------------------------
def test_a_sharing_groups_own_worker_gets_no_level(client, test_env, worker):
    _set(client, mode="enforce", models=("glm-5.2",))
    _share_with_cs101(test_env["cfg"])
    worker.info = _ready(worker, group="cs101", flagged=False)         # cs101's own worker
    _chat(client, test_env["tokens"]["member"])
    assert "priority" not in worker.requests[-1]["body"]
    worker.info = _ready(worker, group="cs101", flagged=True)          # a flag outside the listed groups:
    tr = client.app.state.priority
    tr.ingest([_row(10**9, time.time(), "student1", "cs101", "glm-5.2", prompt=2_000_000)])
    _chat(client, test_env["tokens"]["member"])
    assert worker.requests[-1]["body"]["priority"] == 20               # neutral, not the level (10)
    worker.info = _ready(worker, group="gateway-admin", flagged=True)     # the provider's flagged worker
    _chat(client, test_env["tokens"]["member"])
    assert worker.requests[-1]["body"]["priority"] == 10               # the caller's level


def test_a_narrowed_scope_still_neutralises_a_flagged_worker(client, test_env, worker):
    _set(client, mode="enforce", models=("glm-5.2",), groups=("default-group",))   # gateway-admin no longer listed
    _chat(client, test_env["tokens"]["member"], priority=1000000)      # cs101: out of scope now
    assert worker.requests[-1]["body"]["priority"] == 20


def test_estimates_leave_inline_media_out():
    img = b'{"messages":[{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,' \
          + b"A" * 400_000 + b'"}},{"type":"text","text":"describe"}]}]}'
    assert PriorityTracker.prompt_estimate(img) < 50
    assert PriorityTracker.prompt_estimate(b"x" * 4000) == 1000


# 9 ---------------------------------------------------------------------------
def test_the_callers_level_is_computed_with_their_current_token(client, test_env):
    _set(client, permanent_users=("svc-llmgw",))
    tr = client.app.state.priority
    tr.ingest([_row(10**9, time.time(), "operator", "gateway-admin", "glm-5.2", prompt=200_000)])
    data = client.get("/v1/admin/priority", headers=hdr(test_env["tokens"]["superadmin"])).json()
    assert data["caller"]["basis"] == "admin" and data["caller"]["superadmin"] is True
    [m] = data["caller"]["models"]
    assert (m["model"], m["inflight"], m["priority"]) == ("glm-5.2", 0, 25)
    assert m["score"] == pytest.approx(200_000, rel=1e-3)
    nxt = tr.decide(user="operator", role="owner", group="gateway-admin", model="glm-5.2", superadmin=True)
    assert nxt.priority == 25


# second review (a700086) ------------------------------------------------------
def test_the_flag_survives_registration_and_the_db_row(client, test_env, tmp_path, worker):
    """Registration -> PgWriter SQL -> a DB row -> WorkerInfo keeps priority_scheduling
    (the real Postgres round trip is tests/test_registration.py, in the PG CI job)."""
    from llm_gateway.db import PgWriter
    from llm_gateway.workers import WorkerRegistry
    _set(client, mode="enforce", models=("glm-5.2",))
    cfg = test_env["cfg"]
    secret = tmp_path / "reg.secret"; secret.write_text("s3cret-for-tests")
    cfg.worker_registration_secret_file = str(secret)
    rec = dict(jobid="1000.test", model="glm-5.2", served_model_name="glm-5.2", host="localhost", port=32000,
               state="ready", group="gateway-admin", reg_file="1000.json", priority_scheduling=True)
    pg = Mock(enabled=True)
    with patch.object(client.app.state, "pg", pg):
        r = client.post("/v1/workers/register", json=rec, headers={"Authorization": "Bearer s3cret-for-tests"})
    assert r.status_code == 200
    wi = pg.upsert_worker.call_args.args[0]
    assert wi.priority_scheduling is True
    writer = PgWriter(dsn="", gateway_id="review")
    with patch.object(writer, "_put") as put:
        writer.upsert_worker(wi, source="self")
    sql, params = put.call_args.args
    cols = [c.strip() for c in sql.split("insert into workers (", 1)[1].split(")", 1)[0].split(",")]
    row = dict(zip(cols, params))
    assert row["priority_scheduling"] is True and "priority_scheduling=excluded.priority_scheduling" in sql
    row["grp"] = row.pop("group", row.get("grp"))
    restored = next(iter(WorkerRegistry._cache_from_rows([row]).values()))
    assert restored.priority_scheduling is True
    worker.info = restored.__class__(**{**restored.__dict__, "port": worker.port})
    _chat(client, test_env["tokens"]["superadmin"])                    # the permanent request
    assert worker.requests[-1]["body"]["priority"] == 100


def test_a_failed_cold_boot_is_released_not_estimated(client, test_env):
    _set(client)
    reg = client.app.state.registry

    async def failed(*a, **k):
        yield "failed", None

    with patch.object(reg, "find_ready", AsyncMock(return_value=None)), \
         patch.object(reg, "ensure_ready_iter", failed), \
         patch("llm_gateway.proxy.httpx.AsyncClient") as backend:
        r = _chat(client, test_env["tokens"]["member_other"], stream=True,
                  messages=[{"role": "user", "content": "x" * 400_000}])
    assert r.status_code == 200 and "boot_failed" in r.text
    backend.assert_not_called()
    tr = client.app.state.priority
    _settle(client)
    a = tr.accounting
    assert not tr._inflight and a["estimated"] == 0 and a["released_unforwarded"] == 1
    assert tr.score(("gateway-admin", "student2", "glm-5.2")) == 0


def test_a_refused_connection_is_released_not_estimated(client, test_env, worker):
    _set(client)
    worker.stop()                                                      # nothing listens any more
    r = _chat(client, test_env["tokens"]["member_other"])
    assert r.status_code == 502
    _settle(client)
    a = client.app.state.priority.accounting
    assert a["estimated"] == 0 and a["released_unforwarded"] == 1


def test_estimates_survive_a_hand_over(client, test_env, worker):
    """A usage-less stream's estimate is persisted; a fresh tracker on the same host
    (the next blue-green instance) reads it back."""
    _set(client)
    worker.prompt_tokens = worker.completion_tokens = 0
    with patch("llm_gateway.usage.UsageScanner._extract", side_effect=ValueError("garbled")):
        _chat(client, test_env["tokens"]["member_other"], stream=True)
    _settle(client)
    key = ("gateway-admin", "student2", "glm-5.2")
    tr = client.app.state.priority
    before = tr.score(key)
    assert before > 0 and tr.accounting["estimate_rows"] == 1
    fresh = PriorityTracker(test_env["cfg"])
    fresh.local_source = tr.local_source
    after, est_after, since = fresh.local_query()
    db = client.app.state.usage_db
    fresh.ingest(db.rows_after(after, since)); fresh.ingest_estimates(db.estimates_after(est_after, since))
    assert fresh.score(key) == pytest.approx(before, rel=1e-3)
    assert db.report(by="user") == [] or all(r["prompt"] == 0 for r in db.report(by="user"))   # never in usage


# third review (2a65472) -------------------------------------------------------
def _pg(pid, sid, ts, tokens, user="u", src="peer"):
    return (pid, src, sid, ts, user, "gateway-admin", "m", tokens, 0, 0)


@pytest.mark.parametrize("order", ["newer_first", "older_first"])
def test_an_older_record_never_rewinds_a_newer_score(order):
    tr = PriorityTracker(_Cfg())
    tr.local_source = "local"
    local = lambda: tr.ingest([(1, T0, "u", "gateway-admin", "m", 120_000, 0, 0)], now=T0)
    shared = lambda: tr.ingest_shared([_pg(1, 1, T0 - 3600, 40_000)], now=T0)
    for step in ((local, shared) if order == "newer_first" else (shared, local)):
        step()
    assert tr.score(("gateway-admin", "u", "m"), T0) == pytest.approx(140_000)
    assert tr.decide(group="gateway-admin", user="u", role="member", model="m", now=T0).priority == 15


def test_any_arrival_order_gives_the_exact_decayed_sum():
    import random
    recs = [(i + 1, T0 - random.Random(i).randint(0, 5 * 3600), 1000 * (i + 1)) for i in range(40)]
    exact = sum(c * 0.5 ** ((T0 - ts) / 3600) for _, ts, c in recs)
    for seed in range(5):
        tr = PriorityTracker(_Cfg())
        order = recs[:]
        random.Random(seed).shuffle(order)
        tr.ingest_shared([_pg(pid, pid, ts, c) for pid, ts, c in order], now=T0)
        assert tr.score(("gateway-admin", "u", "m"), T0) == pytest.approx(exact, rel=1e-9)


def test_a_full_pass_finds_a_commit_far_below_the_cursor():
    tr = PriorityTracker(_Cfg())
    db = [_pg(2001, 2001, T0, 1, user="other")]

    def run_pass(now):
        after, since, full = tr.shared_query(now=now)
        tr.ingest_shared([r for r in db if r[0] > after and r[3] >= since], now=now)
        tr.shared_pass_ok(full=full, pages=1, read=0, added=0, now=now)
        return full

    assert run_pass(T0) is True                                         # the first pass is full
    db.insert(0, _pg(1, 1, T0, 2_000_000))                              # id 1 commits late
    for dt in (30, 60, 300):
        assert run_pass(T0 + dt) is False                               # incremental: below the overlap
    assert tr.score(("gateway-admin", "u", "m"), T0 + 300) == 0
    assert run_pass(T0 + 600) is True                                   # the 10-minute full pass
    assert tr.score(("gateway-admin", "u", "m"), T0 + 600) == pytest.approx(2_000_000 * 0.5 ** (600 / 3600))
    assert tr.history["shared"]["pass"] == "full" and tr.history["shared"]["last_full_at"] == int(T0 + 600)


def test_the_shared_pass_pages_through_the_window(client, test_env, shared_dsn):
    _set(client)
    tr = client.app.state.priority
    now = int(time.time())
    db = [_pg(i, i, now - 60, 10, user=f"u{i % 3}") for i in range(1, 8)]
    calls = []

    async def read(dsn, after, since, limit):
        calls.append(after)
        return [r for r in db if r[0] > after and r[3] >= since][:limit]

    with patch("llm_gateway.main.read_usage_after", read), patch("llm_gateway.main.SHARED_PAGE_ROWS", 3):
        _sync(client, promoted=True, wait_shared=True)
    assert calls == [0, 3, 6]                                           # 3 + 3 + 1 rows
    h = tr.history["shared"]
    assert (h["ok"], h["pass"], h["pages"], h["rows_read"], h["rows_added"]) == (True, "full", 4, 7, 7)  # +1 estimates page (v0.3.66)


def test_an_idle_standby_prunes_from_the_loop():
    tr = PriorityTracker(_Cfg())
    for hour in range(25):
        at = T0 + hour * 3600
        tr.shared_query(now=at)
        tr.ingest_shared([_pg(hour + 1, hour + 1, at, 100)], now=at)
        tr.housekeeping(now=at)                                         # what the ledger loop does
    edge = tr.window_start(T0 + 24 * 3600)
    assert tr._ends == 0 and all(ts >= edge for ts in tr._known.values())
    assert len(tr._known) == 7                                          # the six-hour window only
    assert not tr.housekeeping(now=T0 + 24 * 3600 + 10)                 # at most once a minute


def test_the_ledger_loop_runs_housekeeping_without_traffic(client, test_env):
    _set(client)
    tr = client.app.state.priority
    with patch.object(tr, "prune", wraps=tr.prune) as prune:
        tr._housekept = 0.0                                             # a minute has passed
        _sync(client)
    assert prune.call_count >= 1                                        # (the app's own loop may also tick)


# reviewer's checks on 2a70882 (2026-10-07) ------------------------------------
@pytest.mark.parametrize("failure", ["error", "timeout"])
def test_a_failed_page_keeps_what_was_counted_reports_and_retries_once(client, test_env, shared_dsn, failure):
    """A full pass that fails (error or the pass deadline) after its first page keeps the
    records already counted, reports the failure without marking a full pass done, and
    the retry finishes the window without counting anything twice."""
    _set(client)
    tr = client.app.state.priority
    now = int(time.time())
    rows = [_pg(i, i, now, 100_000) for i in range(1, 8)]
    calls, state = [], {"fail": True}

    async def read(dsn, after, since, limit):
        calls.append(after)
        if state["fail"] and after == 3:
            if failure == "timeout":
                await asyncio.Event().wait()
            raise OSError("synthetic page failure")
        return [r for r in rows if r[0] > after and r[3] >= since][:limit]

    with patch("llm_gateway.main.read_usage_after", read), \
         patch("llm_gateway.main.SHARED_PAGE_ROWS", 3), \
         patch("llm_gateway.main.SHARED_TIMEOUT_SECONDS", 0.15):
        _sync(client, promoted=True, wait_shared=True)
        assert calls == [0, 3]
        h = tr.history["shared"]
        assert h["ok"] is False and h["last_full_at"] is None
        assert tr.score(("gateway-admin", "u", "m")) == pytest.approx(300_000, rel=0.002)
        assert len(tr._known) == 3
        state["fail"] = False
        calls.clear()
        _sync(client, promoted=True, wait_shared=True)
        assert calls == [0, 3, 6]
        h = tr.history["shared"]
        assert (h["ok"], h["pass"], h["pages"], h["rows_added"]) == (True, "full", 4, 4)   # +1 estimates page (v0.3.66)
        assert h["last_full_at"] is not None
        assert tr.score(("gateway-admin", "u", "m")) == pytest.approx(700_000, rel=0.002)
        assert len(tr._known) == 7



def test_the_loop_reconciles_the_estimate_mirror_to_the_writer_dsn(client, test_env, shared_dsn):
    """v0.3.66 review: every 60 s the loop pushes local estimates the mirror lacks, to the
    WRITER dsn (never the history replica), and reports it on /health."""
    _set(client)
    tr = client.app.state.priority
    db = client.app.state.usage_db
    db.record_estimate(group="gateway-admin", user="u", model="glm-5.2", tokens=1800)
    seen = {}

    async def fake(dsn, src, rows):
        seen.update(dsn=dsn, src=src, ids=[r[0] for r in rows])
        return {"local": len(rows), "present": 0, "pushed": len(rows)}
    test_env["cfg"].priority = dataclasses.replace(test_env["cfg"].priority, history_host="10.9.9.9:5432")
    tr._mirror_tried = 0.0
    with patch("llm_gateway.main.reconcile_estimates", fake):
        _sync(client, wait_shared=True)
    assert seen["dsn"] == "postgresql://u:pw@h:5432/db" and seen["src"] == tr.local_source and seen["ids"]
    m = client.get("/health").json()["priority"]["history"]["estimate_mirror"]
    assert (m["ok"], m["pushed"], m["pending"]) == (True, len(seen["ids"]), 0)
    with patch("llm_gateway.main.reconcile_estimates", AsyncMock(side_effect=OSError("down pw"))):
        tr._mirror_tried = 0.0
        _sync(client, wait_shared=True)
    m = client.get("/health").json()["priority"]["history"]["estimate_mirror"]
    assert m["ok"] is False and m["pending"] == len(seen["ids"]) and m["last_ok_at"]



# review of 05b388d (2026-10-12) -----------------------------------------------
def _bulk_estimates(client, n):
    import sqlite3
    now = int(time.time())
    con = sqlite3.connect(client.app.state.usage_db.path)
    con.executemany("INSERT INTO priority_estimates (ts, grp, user, model, tokens) VALUES (?,?,?,?,?)",
                    [(now - 10, "gateway-admin", "u", "glm-5.2", 10)] * n)
    con.commit(); con.close()


def test_the_reconcile_confirms_every_page_beyond_20000(client, test_env, shared_dsn):
    """The reviewer's case: 20,001 local estimates. One 20,000-row read skipped the last
    and still said pending 0; every row must now be confirmed, page by page."""
    _set(client)
    tr = client.app.state.priority
    _bulk_estimates(client, 20_001)
    seen = []

    async def fake(dsn, src, rows):
        seen.extend(r[0] for r in rows)
        return {"local": len(rows), "present": 0, "pushed": len(rows)}
    tr._mirror_tried = 0.0
    with patch("llm_gateway.main.reconcile_estimates", fake):
        _sync(client, wait_shared=True)
    assert len(seen) == len(set(seen)) == 20_001
    m = tr.history["estimate_mirror"]
    assert (m["ok"], m["local"], m["pushed"], m["pending"], m["pages"]) == (True, 20_001, 20_001, 0, 5)


@pytest.mark.parametrize("failure", ["error", "deadline"])
def test_a_reconcile_failing_part_way_reports_what_is_unconfirmed(client, test_env, shared_dsn, failure):
    _set(client)
    tr = client.app.state.priority
    _bulk_estimates(client, 7)
    pages = []

    async def flaky(dsn, src, rows):
        pages.append(len(rows))
        if len(pages) == 2:
            if failure == "deadline":
                await asyncio.Event().wait()
            raise OSError("mirror down")
        return {"local": len(rows), "present": len(rows), "pushed": 0}
    tr._mirror_tried = 0.0
    with patch("llm_gateway.main.reconcile_estimates", flaky), patch("llm_gateway.main.MIRROR_PAGE_ROWS", 3), \
         patch("llm_gateway.main.SHARED_TIMEOUT_SECONDS", 0.3):
        _sync(client, wait_shared=True)
    m = tr.history["estimate_mirror"]
    assert pages[:2] == [3, 3] and m["ok"] is False and m["pending"] == 4     # 7 local, 3 confirmed
