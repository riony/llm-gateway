"""v0.4.2 portal foundation, layers 2-4: the usage window, the status view and the
read-only browser portal (the internal user-platform plan; item 14 gates).

  WINDOW    own usage over 1h/24h/7d/30d in hour/day buckets; cached tokens a component;
            unreported and unknown quality counted, never zero-cost; mirror first,
            local ledger labelled partial; 60 s cache; bounded rows
  STATUS    the models the caller can use (aliases one hop, route-only vs bootable,
            consented sharing), state from the SNAPSHOT only: ready | booting | cold |
            unavailable | unknown (stale); no hosts, job ids or other tenants; an
            alias-only token never learns the canonical name; no refresh is triggered
  PORTAL    a session from a token posted once (never a URL); HttpOnly SameSite=Strict
            cookie on /portal only; read-only; the same views as the bearer endpoints;
            CSRF on POSTs; a revoked token ends the session; sign out everywhere;
            scope: same-name users in different groups see nothing of each other
"""
import dataclasses
import json
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway import portal_api
from llm_gateway.portal import COOKIE, SessionStore
from llm_gateway.usage import UsageDB
from llm_gateway.workers import WorkerInfo
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)

COLS = UsageDB.WINDOW_COLS
NOW = 1_800_000_000


@pytest.fixture(autouse=True)
def _own_sessions_db(test_env):
    """Each test gets its own session store (the conftest env var is the suite-wide guard)."""
    test_env["cfg"].portal_sessions_db = str(test_env["tmpdir"] / "portal-sessions.db")


def _row(ts, model="glm-5.2", prefix="lgw_a", prompt=10, completion=5, cached=0, latency=100, status=200,
         quality="reported", err=None, disp=None, first=None, stream=1, requested=None):
    d = {"ts": ts, "model": model, "requested_model": requested, "token_prefix": prefix, "prompt_tokens": prompt,
         "completion_tokens": completion, "cached_tokens": cached, "latency_ms": latency, "status": status,
         "usage_quality": quality, "error_class": err, "t_dispatched_ms": disp, "t_first_output_ms": first,
         "stream": stream}
    return tuple(d[c] for c in COLS)


# ------------------------------------------------------------------ window (pure)
def test_window_aggregates_by_model_token_bucket_and_quality():
    rows = [_row(NOW - 100, cached=4, disp=10, first=60, latency=200),
            _row(NOW - 200, model="glm-5.2-mini", prefix="lgw_b", prompt=20, latency=400, disp=5, first=105),
            _row(NOW - 4000, status=502, err="upstream", quality="unreported", prompt=0, completion=0),
            _row(NOW - 5000, quality=None, err=None, status=200, latency=50),        # pre-v0.4.2 row
            _row(NOW - 90000)]                                                    # outside 24 h
    w = portal_api.usage_window(rows, COLS, range_key="24h", bucket="hour", now=NOW, source="mirror", partial=False)
    assert w["total"]["requests"] == 4 and w["total"]["errors"] == 1
    assert w["total"]["prompt_tokens"] == 40 and w["total"]["cached_tokens"] == 4        # a component, not added
    assert w["total"]["completion_tokens"] == 15
    assert w["by_model"]["glm-5.2"]["requests"] == 3 and w["by_model"]["glm-5.2-mini"]["requests"] == 1
    assert w["by_token"]["lgw_a"]["requests"] == 3 and w["by_token"]["lgw_b"]["requests"] == 1
    assert w["usage_quality"] == {"reported": 2, "unreported": 1, "unknown": 1}
    assert w["errors_by_class"] == {"upstream": 1}
    assert [b["requests"] for b in w["buckets"]] == [2, 2]                               # oldest first
    assert all(b["ts"] % 3600 == 0 for b in w["buckets"])
    lat = w["by_model"]["glm-5.2"]["latency_ms"]
    assert lat["n"] == 2 and lat["p50"] == 50 and lat["p95"] == 200                       # errors excluded
    ttft = w["total"]["ttft_ms"]
    assert ttft == {"p50": 50, "p95": 100, "n": 2, "estimate": True}
    assert w["until"] == NOW + 1 and w["since"] == w["until"] - 86400 and w["source"] == "mirror"
    assert w["partial"] is False


def test_window_rejects_nothing_silently_and_handles_empty():
    w = portal_api.usage_window([], COLS, range_key="1h", bucket="day", now=NOW, source="local", partial=True)
    assert w["total"]["requests"] == 0 and w["buckets"] == [] and w["partial"] is True
    assert w["total"]["latency_ms"] == {"p50": None, "p95": None, "n": 0}


def _seed(db, user, group, n=3, **kw):
    for i in range(n):
        db.record(user=user, group=group, token_prefix="lgw_x", model="glm-5.2", prompt_tokens=10, completion_tokens=5,
                  cached_tokens=1, latency_ms=100, status=200, usage_quality="reported", **kw)


def test_me_usage_window_from_local_ledger_is_partial_and_cached(client, test_env):
    db = client.app.state.usage_db
    _seed(db, "student1", "cs101")
    _seed(db, "student1", "gateway-admin", n=5)                         # same name, other group: invisible
    r = client.get("/v1/me/usage?range=24h&bucket=hour", headers=hdr(test_env["tokens"]["member"]))
    assert r.status_code == 200
    body = r.json()
    assert "current_month" in body and "recent_requests" in body         # unchanged fields
    w = body["window"]
    assert w["total"]["requests"] == 3 and w["source"] == "local" and w["partial"] is True
    assert w["usage_quality"]["reported"] == 3
    _seed(db, "student1", "cs101", n=2)
    again = client.get("/v1/me/usage?range=24h&bucket=hour", headers=hdr(test_env["tokens"]["member"])).json()
    assert again["window"]["total"]["requests"] == 3                     # 60 s cache
    client.app.state.portal_cache.clear()
    fresh = client.get("/v1/me/usage?range=24h", headers=hdr(test_env["tokens"]["member"])).json()
    assert fresh["window"]["total"]["requests"] == 5
    assert client.get("/v1/me/usage?range=2h", headers=hdr(test_env["tokens"]["member"])).status_code == 400
    assert "window" not in client.get("/v1/me/usage", headers=hdr(test_env["tokens"]["member"])).json()


def test_me_usage_window_prefers_the_mirror_and_falls_back(client, test_env):
    cfg = client.app.state.cfg
    cfg.postgres_dsn = client.app.state.pg.dsn = "postgresql://unused@127.0.0.1:1/none"
    db = client.app.state.usage_db
    _seed(db, "student1", "cs101", n=1)
    mine = client.app.state.pg.src_gateway
    local_id = sqlite3.connect(db.path).execute("select max(id) from usage").fetchone()[0]
    other = (int(time.time()) - 10, "glm-5.2", None, "lgw_a", 7, 5, 0, 100, 200, "reported", "ok", None, None, 1)
    mirror_rows = [other + ("other-gateway", 99), _row(int(time.time()) - 20, prompt=7) + (mine, local_id)]
    with patch("llm_gateway.db.usage_read.read_user_rows", AsyncMock(return_value=mirror_rows)) as rd:
        w = client.get("/v1/me/usage?range=1h", headers=hdr(test_env["tokens"]["member"])).json()["window"]
    assert rd.call_args.args[1:3] == ("student1", "cs101")
    assert rd.call_args.kwargs == {"scheme": False}
    # every local row is in the mirror: complete, both gateways' rows counted once each
    assert w["source"] == "mirror" and w["partial"] is False and w["completeness"] == "complete"
    assert w["total"]["requests"] == 2 and w["coverage"]["local_rows_missing_from_mirror"] == 0
    client.app.state.portal_cache.clear()
    with patch("llm_gateway.db.usage_read.read_user_rows", AsyncMock(side_effect=OSError("down"))):
        w = client.get("/v1/me/usage?range=1h", headers=hdr(test_env["tokens"]["member"])).json()["window"]
    assert w["source"] == "local" and w["partial"] is True and w["total"]["requests"] == 1
    cfg.postgres_dsn = client.app.state.pg.dsn = ""


def test_a_readable_mirror_that_lacks_local_rows_is_partial_and_reconciled(client, test_env):
    """Review of a5881e8, finding 3: a successful read is not completeness."""
    cfg = client.app.state.cfg
    cfg.postgres_dsn = client.app.state.pg.dsn = "postgresql://unused@127.0.0.1:1/none"
    _seed(client.app.state.usage_db, "student1", "cs101", n=3)
    with patch("llm_gateway.db.usage_read.read_user_rows", AsyncMock(return_value=[])):
        w = client.get("/v1/me/usage?range=24h", headers=hdr(test_env["tokens"]["member"])).json()["window"]
    assert w["total"]["requests"] == 3 and w["partial"] is True and w["completeness"] == "partial"
    assert w["source"] == "mirror+local" and w["coverage"] == {"local_rows": 3, "mirror_rows": 0,
                                                                "local_rows_missing_from_mirror": 3,
                                                                "peer_gateway": "none"}
    cfg.postgres_dsn = client.app.state.pg.dsn = ""


def test_with_a_peer_gateway_a_covered_local_ledger_is_still_not_complete(client, test_env):
    """Review of 63161ba, finding 2: the peer's unmirrored rows are unknowable here."""
    cfg = client.app.state.cfg
    cfg.postgres_dsn = client.app.state.pg.dsn = "postgresql://unused@127.0.0.1:1/none"
    cfg.peer_health_urls = ["https://standby.invalid:8443/health"]
    try:
        with patch("llm_gateway.db.usage_read.read_user_rows", AsyncMock(return_value=[])):
            w = client.get("/v1/me/usage?range=24h", headers=hdr(test_env["tokens"]["member"])).json()["window"]
        assert w["total"]["requests"] == 0 and w["completeness"] == "unknown" and w["partial"] is True
        assert w["coverage"]["peer_gateway"] == "unknown" and w["coverage"]["local_rows_missing_from_mirror"] == 0
    finally:
        cfg.peer_health_urls = []
        cfg.postgres_dsn = client.app.state.pg.dsn = ""


# ------------------------------------------------------------------ status view
def _w(served, state="ready", group="gateway-admin", jid="50001.PBS_SERVER", host="10.0.0.1"):
    return WorkerInfo(jobid=jid, model=served, served_model_name=served, host=host, port=30000, state=state,
                      started_at="2026-10-16T10:00:00+08:00", last_activity=None, idle_timeout_minutes=30, group=group)


def _snapshot(client, *workers, age=1.0):
    reg = client.app.state.registry
    reg._cache = {f"{w.jobid.split('.')[0]}__{w.served_model_name}": w for w in workers}
    reg._cache_at = time.monotonic() - age
    return reg


def test_status_shows_the_callers_models_from_the_snapshot_only(client, test_env):
    reg = _snapshot(client, _w("glm-5.2", group="cs101", jid="1.PBS_SERVER"), _w("glm-5.2", state="pending", group="cs101",
                                                                             jid="2.PBS_SERVER", host="pending"))
    reg.refresh = AsyncMock(side_effect=AssertionError("status must never refresh"))
    reg._inflight = {"1": 3}
    r = client.get("/v1/status", headers=hdr(test_env["tokens"]["member"]))
    assert r.status_code == 200
    s = r.json()
    assert s["stale"] is False and s["snapshot_age_s"] is not None
    m = {e["id"]: e for e in s["models"]}
    assert list(m) == ["glm-5.2"]                                    # cs101 serves only glm-5.2
    e = m["glm-5.2"]
    assert e["state"] == "ready" and e["ready_workers"] == 1 and e["booting_workers"] == 1
    assert e["gateway_inflight"] == 3 and e["boot"] == "launch-if-none" and e["served"] is None
    assert "host" not in e and "jobid" not in e and "10.0.0.1" not in r.text and "50001" not in r.text
    reg.refresh.assert_not_called()


def test_status_states_cold_unavailable_booting_unknown(client, test_env):
    cfg = client.app.state.cfg
    cfg.groups["cs101"] = dataclasses.replace(cfg.groups["cs101"], models=("glm-5.2",), routed_models=("glm-5.2-mini",),
                                              aliases={"cs101-small": "glm-5.2-mini", "cs101-big": "glm-5.2"},
                                              shares_workers_with=("gateway-admin",))
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"], shared_with=("cs101",))
    _snapshot(client)                                                       # empty snapshot, fresh
    m = {e["id"]: e for e in client.get("/v1/status", headers=hdr(test_env["tokens"]["member"])).json()["models"]}
    assert m["glm-5.2"]["state"] == "cold" and m["cs101-big"]["state"] == "cold"
    assert m["glm-5.2-mini"]["state"] == "unavailable" and m["glm-5.2-mini"]["boot"] == "route-only"
    assert m["cs101-small"]["state"] == "unavailable" and m["cs101-small"]["served"] is None   # alias stays opaque
    # a provider's booting worker counts for the consumer; another tenant's does not
    _snapshot(client, _w("glm-5.2-mini", state="pending", group="gateway-admin", host="pending"),
              _w("glm-5.2", group="other-tenant", jid="9.PBS_SERVER"))
    m = {e["id"]: e for e in client.get("/v1/status", headers=hdr(test_env["tokens"]["member"])).json()["models"]}
    assert m["cs101-small"]["state"] == "booting" and m["glm-5.2"]["state"] == "cold"
    # a stale snapshot is unknown, never idle or ready
    _snapshot(client, _w("glm-5.2", group="cs101"), age=600)
    s = client.get("/v1/status", headers=hdr(test_env["tokens"]["member"])).json()
    assert s["stale"] is True and all(e["state"] == "unknown" for e in s["models"])
    # superadmin sees every served model and alias targets
    _snapshot(client)
    s = client.get("/v1/status", headers=hdr(test_env["tokens"]["superadmin"])).json()
    assert {e["id"] for e in s["models"]} >= {"glm-5.2", "glm-5.2-mini"}


def test_status_agrees_with_routing_about_blank_or_foreign_groups(client, test_env):
    """Review of a5881e8, finding 4: one selector for status and find_ready."""
    reg = _snapshot(client, _w("glm-5.2", group="", jid="7.PBS_SERVER"))
    reg.refresh = AsyncMock(return_value=reg._cache)
    assert client.portal.call(reg.find_ready, "glm-5.2", "cs101", {"cs101"}) is None
    m = {e["id"]: e for e in client.get("/v1/status", headers=hdr(test_env["tokens"]["member"])).json()["models"]}
    assert m["glm-5.2"]["state"] == "cold" and m["glm-5.2"]["ready_workers"] == 0
    # a retiring predecessor with a routable successor: status shows what routing picks
    reg = _snapshot(client, _w("glm-5.2", group="cs101", jid="1.PBS_SERVER"), _w("glm-5.2", group="cs101", jid="2.PBS_SERVER"))
    reg._retiring.add("1")
    m = {e["id"]: e for e in client.get("/v1/status", headers=hdr(test_env["tokens"]["member"])).json()["models"]}
    assert m["glm-5.2"]["state"] == "ready" and m["glm-5.2"]["ready_workers"] == 1
    assert reg._identity_tasks == {}                                     # no confirmation scheduled by a read


def test_usage_never_shows_an_alias_only_token_its_canonical_name(client, test_env):
    """Review of a5881e8, finding 2: usage labels follow the caller's permitted names."""
    cfg = client.app.state.cfg
    cfg.groups["cs101"] = dataclasses.replace(cfg.groups["cs101"], aliases={"course-large": "glm-5.2"})
    token, rec = cfg.token_store.issue("alias-user", group="cs101", role="member", allowed_models=["course-large"])
    db = client.app.state.usage_db
    db.record(user="alias-user", group="cs101", token_prefix=rec.prefix, model="glm-5.2", requested_model="course-large",
              prompt_tokens=10, completion_tokens=5, cached_tokens=0, latency_ms=100, status=200, usage_quality="reported")
    db.record(user="alias-user", group="cs101", token_prefix=rec.prefix, model="glm-5.2", requested_model=None,
              prompt_tokens=1, completion_tokens=1, cached_tokens=0, latency_ms=100, status=200, usage_quality="reported")
    body = client.get("/v1/me/usage?range=24h", headers=hdr(token)).text
    w = json.loads(body)["window"]
    assert "glm-5.2" not in body and set(w["by_model"]) == {"course-large", "other"}
    # the unrestricted member of the same group sees the served name for a direct call
    db.record(user="student1", group="cs101", token_prefix="lgw_x", model="glm-5.2", requested_model=None,
              prompt_tokens=1, completion_tokens=1, cached_tokens=0, latency_ms=1, status=200)
    w2 = client.get("/v1/me/usage?range=24h", headers=hdr(test_env["tokens"]["member"])).json()["window"]
    assert set(w2["by_model"]) == {"glm-5.2"}
    # the 60 s cache is per projection: a second token of the SAME (group, user) with an
    # allow-list must not be served the unrestricted token's window (and vice versa)
    locked, _ = cfg.token_store.issue("student1", group="cs101", role="member", allowed_models=["course-large"])
    body = client.get("/v1/me/usage?range=24h", headers=hdr(locked)).text
    assert "glm-5.2" not in body and set(json.loads(body)["window"]["by_model"]) == {"other"}
    w2b = client.get("/v1/me/usage?range=24h", headers=hdr(test_env["tokens"]["member"])).json()["window"]
    assert set(w2b["by_model"]) == {"glm-5.2"}
    # superadmin sees served names
    db.record(user="operator", group="gateway-admin", token_prefix="lgw_s", model="glm-5.2", requested_model="x-alias",
              prompt_tokens=1, completion_tokens=1, cached_tokens=0, latency_ms=1, status=200)
    w3 = client.get("/v1/me/usage?range=24h", headers=hdr(test_env["tokens"]["superadmin"])).json()["window"]
    assert set(w3["by_model"]) == {"glm-5.2"}


def test_portal_session_store_work_never_blocks_the_event_loop(tmp_path):
    """Review of a5881e8, finding 1: a held SQLite lock delays the portal request, not
    the loop; past the bound the portal answers 503."""
    import asyncio, sqlite3 as sq, threading
    from fastapi import FastAPI
    from starlette.requests import Request
    from llm_gateway.portal import register_portal_routes, COOKIE, SESSION_OP_SECONDS
    from llm_gateway.tokens import TokenStore
    tokens = TokenStore(tmp_path / "tokens.json")
    token, rec = tokens.issue("u", group="g", role="member")
    cfg = SimpleNamespace(portal_sessions_db=str(tmp_path / "sessions.db"), token_store=tokens, default_group="g")
    app = FastAPI()
    register_portal_routes(app, cfg)
    secret, _ = app.state.portal_sessions.create(rec)
    endpoint = next(r.endpoint for r in app.routes if r.path == "/portal/api/me")
    req = Request({"type": "http", "method": "GET", "scheme": "https", "path": "/portal/api/me",
                   "headers": [(b"cookie", f"{COOKIE}={secret}".encode())], "query_string": b""})
    lock = sq.connect(cfg.portal_sessions_db, check_same_thread=False)
    lock.execute("BEGIN EXCLUSIVE")

    async def check():
        async def heartbeat():
            t0 = time.monotonic()
            await asyncio.sleep(0.02)
            return time.monotonic() - t0
        hb = asyncio.create_task(heartbeat())
        await asyncio.sleep(0)
        try:
            await endpoint(req)
            status = 200
        except Exception as e:
            status = getattr(e, "status_code", None)
        return await hb, status
    try:
        lag, status = asyncio.run(check())
    finally:
        lock.rollback(); lock.close()
    assert lag < 0.2 and status == 503                          # the loop ran; the portal gave up
    assert SESSION_OP_SECONDS <= 3


def test_status_respects_a_token_allow_list(client, test_env):
    _snapshot(client)
    s = client.get("/v1/status", headers=hdr(test_env["tokens"]["member_locked"])).json()
    assert [e["id"] for e in s["models"]] == ["glm-5.2"]
    assert client.get("/v1/status").status_code == 401


# ------------------------------------------------------------------ sessions (store)
def test_session_store_lifecycle(tmp_path):
    st = SessionStore(tmp_path / "s.db")
    rec = SimpleNamespace(prefix="lgw_abc", user="u", group="g", role="member")
    secret, csrf = st.create(rec, now=NOW)
    assert st.get(secret, now=NOW)["csrf"] == csrf and st.get("nope", now=NOW) is None
    assert st.get(secret, now=NOW + 12 * 3600) is None                # idle expiry
    secret2, _ = st.create(rec, now=NOW)
    assert st.get(secret2, now=NOW + 11 * 3600, touch=True) is not None
    assert st.get(secret2, now=NOW + 7 * 86400 + 1) is None           # absolute expiry (even when active)
    secret3, _ = st.create(rec, now=NOW)
    assert st.live_count("g", "u", now=NOW) == 1
    assert st.end_all("g", "u", now=NOW) == 1 and st.get(secret3, now=NOW) is None
    secret4, _ = st.create(rec, now=NOW)
    assert st.end_token("lgw_abc", now=NOW) == 1 and st.get(secret4, now=NOW) is None
    assert oct((tmp_path / "s.db").stat().st_mode & 0o777) == "0o600"


# ------------------------------------------------------------------ portal (through the app)
def _login(client, token):
    r = client.post("/portal/api/login", json={"token": token})
    assert r.status_code == 200, r.text
    return r.json()["csrf"]


def test_portal_login_sets_a_scoped_httponly_cookie_and_read_only_session(client, test_env):
    r = client.post("/portal/api/login", json={"token": test_env["tokens"]["member"]})
    assert r.status_code == 200
    body = r.json()
    assert body["read_only"] is True and body["level"] == "L0" and body["user"] == "student1"
    sc = r.headers["set-cookie"]
    assert sc.startswith(COOKIE + "=") and "HttpOnly" in sc and "SameSite=strict" in sc.replace("Strict", "strict")
    assert "Path=/portal" in sc and "Secure" not in sc                  # plain http in tests; Secure over TLS
    assert test_env["tokens"]["member"] not in sc
    me = client.get("/portal/api/me").json()
    assert me["user"] == "student1" and me["group"] == "cs101" and me["read_only"] is True
    assert me["session"]["live_sessions_this_gateway"] == 1
    # the cookie is never sent to the API: a bearer-less /v1 call is still 401
    assert client.get("/v1/me/usage").status_code == 401


def test_portal_login_refuses_bad_or_url_tokens_alike(client, test_env):
    assert client.post("/portal/api/login", json={"token": "lgw_not_a_real_token_0123456789abcdef"}).status_code == 401
    assert client.post("/portal/api/login", json={"token": ""}).status_code == 400
    assert client.post("/portal/api/login?token=" + test_env["tokens"]["member"], json={"token": "x"}).status_code == 400
    assert client.get("/portal/api/me").status_code == 401
    assert client.post("/portal/api/login", content=b"not json").status_code == 400


def test_portal_views_equal_the_bearer_views_and_are_scoped(client, test_env):
    db = client.app.state.usage_db
    _seed(db, "student1", "cs101", n=2)
    _seed(db, "student1", "gateway-admin", n=7)                                # same name, other group
    _snapshot(client, _w("glm-5.2", group="cs101"))
    csrf = _login(client, test_env["tokens"]["member"])
    via_portal = client.get("/portal/api/usage?range=24h&bucket=hour").json()
    via_api = client.get("/v1/me/usage?range=24h&bucket=hour", headers=hdr(test_env["tokens"]["member"])).json()["window"]
    assert via_portal == via_api and via_portal["total"]["requests"] == 2
    assert client.get("/portal/api/status").json() == client.get("/v1/status", headers=hdr(test_env["tokens"]["member"])).json()
    assert client.get("/portal/api/usage?range=1y").status_code == 400
    # sign out: the session is gone, the cookie cleared
    r = client.post("/portal/api/logout", headers={"x-csrf": csrf})
    assert r.status_code == 200 and client.get("/portal/api/me").status_code == 401


def test_portal_posts_need_the_csrf_secret(client, test_env):
    _login(client, test_env["tokens"]["member"])
    assert client.post("/portal/api/logout").status_code == 403
    assert client.post("/portal/api/logout", headers={"x-csrf": "wrong"}).status_code == 403
    assert client.get("/portal/api/me").status_code == 200                 # still signed in


def test_a_revoked_token_ends_its_portal_session(client, test_env):
    _login(client, test_env["tokens"]["member"])
    assert client.get("/portal/api/me").status_code == 200
    r = client.post("/v1/admin/tokens/revoke", headers=hdr(test_env["tokens"]["project_owner"]),
                    json={"prefix": test_env["tokens"]["member"][:12]})
    assert r.status_code == 200, r.text
    assert client.get("/portal/api/me").status_code == 401
    assert client.post("/portal/api/login", json={"token": test_env["tokens"]["member"]}).status_code == 401


def test_sign_out_everywhere_ends_every_session_of_the_account(client, test_env):
    from fastapi.testclient import TestClient
    csrf = _login(client, test_env["tokens"]["member"])
    other = TestClient(client.app)                                          # a second browser
    _login(other, test_env["tokens"]["member"])
    assert client.get("/portal/api/me").json()["session"]["live_sessions_this_gateway"] == 2
    r = client.post("/portal/api/logout-all", headers={"x-csrf": csrf})
    assert r.status_code == 200 and r.json()["ended"] == 2 and r.json()["scope"] == "this gateway"
    assert other.get("/portal/api/me").status_code == 401 and client.get("/portal/api/me").status_code == 401


def test_the_portal_page_is_served_without_any_token_and_without_storage(client):
    r = client.get("/portal")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "localStorage" not in r.text and "sessionStorage" not in r.text
    assert "lgw_" not in r.text.replace("lgw_…", "")
    assert r.headers["cache-control"] == "no-store" and r.headers["x-frame-options"] == "DENY"
    assert "x-csrf" in r.text and "credentials: 'same-origin'" in r.text


def test_portal_never_submits_cancels_or_boots(client, test_env):
    reg = client.app.state.registry
    _snapshot(client)
    for name in ("ensure_ready", "ensure_ready_iter", "submit_group", "_submit_inner", "refresh", "stop_worker"):
        if hasattr(reg, name):
            setattr(reg, name, AsyncMock(side_effect=AssertionError(f"{name} called by a portal read")))
    _login(client, test_env["tokens"]["member"])
    for _ in range(3):
        assert client.get("/portal/api/status").status_code == 200
        assert client.get("/portal/api/usage?range=1h").status_code == 200
        assert client.get("/portal/api/me").status_code == 200
    assert client.app.state.ssh.exec_remote.call_count == 0 if hasattr(client.app.state.ssh.exec_remote, "call_count") else True
