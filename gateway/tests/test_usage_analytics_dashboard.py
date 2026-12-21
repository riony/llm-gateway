"""Tests for the User ("My usage") and Admin ("Group analytics" / Superadmin)
Token Usage Statistics Dashboards (docs/PLAN_usage_analytics_dashboard.md).

Covers all 8 acceptance gates:
1. Scope and privacy isolation (member vs group admin vs superadmin, cross-group user isolation, alias masking)
2. Reconciliation and partial-data honesty (mirror + local dedup by (src_gateway, src_id), peer coverage, fallback, truncation)
3. Correctness and SGT timezone bucketing (Asia/Singapore UTC+8 day boundaries, cached_tokens subset, heatmap, priority exclusion)
4. /v1/admin/metrics 7-day window and no-refresh regression
5. Custom SGT date range validation (since/until bounds, 90d cap, invalid inputs)
6. CSV export and formula-injection hardening (=, +, -, @, tab, cr prefixed with single quote)
7. Portal parity and zero side effects (no worker boot, refresh, or SSH calls)
8. Headless browser verification of Group analytics tab visibility, rendering, and sign-out clearing
"""
import calendar
import csv
import dataclasses
import io
import json
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway import portal_api
from llm_gateway.scheme import TokenEntry
from llm_gateway.usage import UsageDB
from llm_gateway.workers import WorkerInfo
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)
from test_v042_browser import VISIBLE, Browser, browser, served  # noqa: F401 (fixtures)


@pytest.fixture(autouse=True)
def _own_sessions_db(test_env):
    test_env["cfg"].portal_sessions_db = str(test_env["tmpdir"] / "portal-sessions.db")


def _portal_login(client, token: str) -> dict[str, str]:
    r = client.post("/portal/api/login", json={"token": token})
    assert r.status_code == 200, r.text
    csrf = r.json()["csrf"]
    return {"x-csrf": csrf}


# ------------------------------------------------------------------ Gate 1: Scope & privacy isolation
def test_scope_and_privacy_isolation_across_roles_and_groups(client, test_env):
    db: UsageDB = client.app.state.usage_db
    # Record rows for student1 in cs101 and student1 in gateway-admin (same username in two groups)
    db.record(
        user="student1",
        group="cs101",
        token_prefix="lgw_cs101a",
        model="glm-5.2",
        requested_model="course-llm",
        prompt_tokens=100,
        completion_tokens=50,
        cached_tokens=20,
        latency_ms=120,
        status=200,
        usage_quality="reported",
    )
    db.record(
        user="student1",
        group="gateway-admin",
        token_prefix="lgw_admina",
        model="glm-5.2",
        prompt_tokens=400,
        completion_tokens=200,
        cached_tokens=50,
        latency_ms=240,
        status=200,
        usage_quality="reported",
    )
    db.record(
        user="prof1",
        group="cs101",
        token_prefix="lgw_prof1a",
        model="glm-5.2-mini",
        prompt_tokens=30,
        completion_tokens=10,
        cached_tokens=0,
        latency_ms=80,
        status=200,
        usage_quality="reported",
    )

    member_tok = test_env["tokens"]["member"]
    owner_tok = test_env["tokens"]["project_owner"]
    admin_tok = test_env["tokens"]["superadmin"]

    # 1. Member is forbidden from group-usage endpoints (bearer and portal)
    assert client.get("/v1/admin/usage", headers=hdr(member_tok)).status_code == 403
    assert client.get("/v1/admin/usage.csv", headers=hdr(member_tok)).status_code == 403
    _portal_login(client, member_tok)
    me_member = client.get("/portal/api/me").json()
    assert me_member["can_view_group_usage"] is False
    assert me_member["is_superadmin"] is False
    assert me_member["available_groups"] == []
    assert client.get("/portal/api/group-usage").status_code == 403
    assert client.get("/portal/api/group-usage.csv").status_code == 403

    # 2. Group owner (cs101) can view cs101, but gets 403 for gateway-admin or wildcard '*'
    r_own = client.get("/v1/admin/usage", headers=hdr(owner_tok))
    assert r_own.status_code == 200, r_own.text
    d_own = r_own.json()
    assert d_own["scope"] == "group" and d_own["group"] == "cs101"
    assert d_own["active_users"] == 2
    assert d_own["total"]["prompt_tokens"] == 130
    assert d_own["total"]["completion_tokens"] == 60
    assert d_own["total"]["total_tokens"] == 190
    assert d_own["total"]["cached_tokens"] == 20
    users_in_cs101 = {(u["group"], u["user"]): u for u in d_own["by_user"]}
    assert set(users_in_cs101.keys()) == {("cs101", "student1"), ("cs101", "prof1")}
    assert users_in_cs101[("cs101", "student1")]["total_tokens"] == 150

    assert client.get("/v1/admin/usage?group=gateway-admin", headers=hdr(owner_tok)).status_code == 403
    assert client.get("/v1/admin/usage?group=*", headers=hdr(owner_tok)).status_code == 403

    _portal_login(client, owner_tok)
    me_owner = client.get("/portal/api/me").json()
    assert me_owner["can_view_group_usage"] is True
    assert me_owner["is_superadmin"] is False
    assert me_owner["available_groups"] == ["cs101"]
    assert client.get("/portal/api/group-usage?group=gateway-admin").status_code == 403
    assert client.get("/portal/api/group-usage?group=*").status_code == 403

    # 3. Superadmin (owner in gateway-admin) can query any group and wildcard '*'
    _portal_login(client, admin_tok)
    me_admin = client.get("/portal/api/me").json()
    assert me_admin["can_view_group_usage"] is True
    assert me_admin["is_superadmin"] is True
    assert "cs101" in me_admin["available_groups"] and "gateway-admin" in me_admin["available_groups"]

    r_all = client.get("/v1/admin/usage?group=*", headers=hdr(admin_tok))
    assert r_all.status_code == 200, r_all.text
    d_all = r_all.json()
    assert d_all["scope"] == "all" and d_all["group"] == "*"
    # Same username 'student1' in two groups is never merged in by_user or active_users
    by_u = {(u["group"], u["user"]): u for u in d_all["by_user"]}
    assert ("cs101", "student1") in by_u and ("gateway-admin", "student1") in by_u
    assert by_u[("cs101", "student1")]["total_tokens"] == 150
    assert by_u[("gateway-admin", "student1")]["total_tokens"] == 600
    by_g = {g["group"]: g for g in d_all["by_group"]}
    assert by_g["cs101"]["total_tokens"] == 190 and by_g["cs101"]["active_users"] == 2
    assert by_g["gateway-admin"]["total_tokens"] == 600 and by_g["gateway-admin"]["active_users"] == 1


def test_alias_only_token_never_leaks_canonical_model_in_usage_or_csv(client, test_env):
    cfg = client.app.state.cfg
    cfg.groups["cs101"] = dataclasses.replace(cfg.groups["cs101"], aliases={"course-llm": "glm-5.2"})
    tok, rec = cfg.token_store.issue(
        "student1",
        group="cs101",
        role="member",
        label="laptop-cli",
        allowed_models=["course-llm"],
    )
    db: UsageDB = client.app.state.usage_db
    db.record(
        user="student1",
        group="cs101",
        token_prefix=rec.prefix,
        model="glm-5.2",
        requested_model="course-llm",
        prompt_tokens=40,
        completion_tokens=20,
        cached_tokens=5,
        latency_ms=90,
        status=200,
        usage_quality="reported",
    )

    # Bearer /v1/me/usage?range=24h
    r = client.get("/v1/me/usage?range=24h", headers=hdr(tok))
    assert r.status_code == 200
    body_text = r.text
    assert "glm-5.2" not in body_text
    w = r.json()["window"]
    assert "course-llm" in w["by_model"]
    assert w["by_token"][rec.prefix]["label"] == "laptop-cli"
    assert w["by_token"][rec.prefix]["total_tokens"] == 60

    # Bearer /v1/me/usage.csv
    r_csv = client.get("/v1/me/usage.csv", headers=hdr(tok))
    assert r_csv.status_code == 200
    assert "glm-5.2" not in r_csv.text
    assert "course-llm" in r_csv.text
    assert "laptop-cli" in r_csv.text

    # Portal /portal/api/usage and /portal/api/usage.csv
    _portal_login(client, tok)
    rp = client.get("/portal/api/usage")
    assert rp.status_code == 200
    assert "glm-5.2" not in rp.text
    rp_csv = client.get("/portal/api/usage.csv")
    assert rp_csv.status_code == 200
    assert "glm-5.2" not in rp_csv.text


def test_scheme_display_name_populated_in_group_usage_and_legacy_isolated(client, test_env):
    db: UsageDB = client.app.state.usage_db
    # 1. Genuine scheme account row in scheme group cs101 (lgu_ prefix)
    db.record(
        user="student1",
        group="cs101",
        token_prefix="lgu_s1",
        model="glm-5.2",
        prompt_tokens=25,
        completion_tokens=15,
        cached_tokens=0,
        latency_ms=80,
        status=200,
        usage_quality="reported",
    )
    # 2. Colliding legacy user with the same username "student1" in cs101 (lgw_ prefix)
    db.record(
        user="student1",
        group="cs101",
        token_prefix="lgw_leg1",
        model="glm-5.2",
        prompt_tokens=100,
        completion_tokens=50,
        cached_tokens=0,
        latency_ms=90,
        status=200,
        usage_quality="reported",
    )
    # 3. Colliding user "student1" in non-scheme group gateway-admin (even with lgu_ prefix)
    db.record(
        user="student1",
        group="gateway-admin",
        token_prefix="lgu_other",
        model="glm-5.2",
        prompt_tokens=200,
        completion_tokens=100,
        cached_tokens=0,
        latency_ms=110,
        status=200,
        usage_quality="reported",
    )
    client.app.state.scheme_cache = SimpleNamespace(
        revision=1,
        settings=SimpleNamespace(group="cs101"),
        entries={
            "hash1": TokenEntry(
                prefix="lgu_s1",
                account_id="student1",
                username="Alice Tan",
                expires_at=time.time() + 3600,
            ),
        },
    )
    client.app.state.portal_cache.clear()
    try:
        r = client.get("/v1/admin/usage", headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 200
        d = r.json()
        # Legacy student1 and scheme student1 in cs101 must NOT merge into 1 user
        assert d["active_users"] == 2
        assert len(d["by_user"]) == 2
        rows_by_tokens = {u["total_tokens"]: u for u in d["by_user"]}
        assert rows_by_tokens[40]["user"] == "student1"
        assert rows_by_tokens[40]["display_name"] == "Alice Tan"
        assert rows_by_tokens[150]["user"] == "student1"
        assert rows_by_tokens[150]["display_name"] is None

        # In all-groups view, gateway-admin student1 must also have display_name=None
        r_all = client.get("/v1/admin/usage?group=*", headers=hdr(test_env["tokens"]["superadmin"]))
        assert r_all.status_code == 200
        d_all = r_all.json()
        assert d_all["active_users"] == 3
        hpcc_rows = [u for u in d_all["by_user"] if u["group"] == "gateway-admin"]
        assert len(hpcc_rows) == 1
        assert hpcc_rows[0]["user"] == "student1"
        assert hpcc_rows[0]["display_name"] is None
    finally:
        client.app.state.scheme_cache = None
        client.app.state.portal_cache.clear()


def test_personal_usage_separates_scheme_and_legacy_namespaces_both_directions(client, test_env):
    from llm_gateway import scheme as sch

    cfg = client.app.state.cfg
    orig_grp = cfg.groups["cs101"]
    orig_scheme = cfg.scheme
    # Make cs101 route-only so SchemeCache.check_group accepts it for scheme callers
    cfg.groups["cs101"] = dataclasses.replace(
        orig_grp,
        models=(),
        routed_models=("glm-5.2", "glm-5.2-mini"),
    )
    cfg.scheme = dataclasses.replace(orig_scheme, enabled=True, group="cs101")

    account_id = "c3dc2d52-3433-49c0-a3eb-5361f7aa22de"
    legacy_tok, legacy_rec = cfg.token_store.issue(
        account_id, group="cs101", role="member", label="legacy-cli"
    )
    scheme_tok = sch.new_token()
    scheme_prefix = sch.token_prefix(scheme_tok)
    cache = sch.SchemeCache(cfg.scheme, "postgresql://unused")
    cache.last_ok = cache.clock()
    cache.revision = 1
    cache.entries = {
        sch.token_hash(scheme_tok): TokenEntry(
            prefix=scheme_prefix,
            account_id=account_id,
            username="Alice Tan",
            expires_at=time.time() + 3600,
        )
    }
    client.app.state.scheme_cache = cache

    db: UsageDB = client.app.state.usage_db
    db.record(
        user=account_id,
        group="cs101",
        token_prefix=legacy_rec.prefix,
        model="glm-5.2",
        prompt_tokens=11,
        completion_tokens=4,
        cached_tokens=2,
        latency_ms=20,
        status=200,
        usage_quality="reported",
        request_id="req-legacy-1",
    )
    db.record(
        user=account_id,
        group="cs101",
        token_prefix=scheme_prefix,
        model="glm-5.2-mini",
        prompt_tokens=777,
        completion_tokens=23,
        cached_tokens=10,
        latency_ms=30,
        status=200,
        usage_quality="reported",
        request_id="req-scheme-1",
    )
    client.app.state.portal_cache.clear()
    try:
        # Direction 1: Scheme caller primes the cache first; legacy caller queries second
        r_sch = client.get("/v1/me/usage?range=24h", headers=hdr(scheme_tok))
        assert r_sch.status_code == 200, r_sch.text
        d_sch = r_sch.json()
        assert d_sch["current_month"]["prompt_tokens"] == 777
        assert d_sch["current_month"]["completion_tokens"] == 23
        assert d_sch["current_month"]["total_tokens"] == 800
        assert d_sch["current_month"]["requests"] == 1
        assert [x["request_id"] for x in d_sch["recent_requests"]] == ["req-scheme-1"]
        assert d_sch["window"]["total"]["prompt_tokens"] == 777
        assert d_sch["window"]["total"]["total_tokens"] == 800
        assert list(d_sch["window"]["by_token"].keys()) == [scheme_prefix]
        assert legacy_rec.prefix not in r_sch.text
        assert "legacy-cli" not in r_sch.text

        r_sch_csv = client.get("/v1/me/usage.csv?range=24h", headers=hdr(scheme_tok))
        assert r_sch_csv.status_code == 200
        assert scheme_prefix in r_sch_csv.text
        assert legacy_rec.prefix not in r_sch_csv.text
        assert "legacy-cli" not in r_sch_csv.text

        # Without clearing portal_cache, legacy caller must see only legacy usage
        r_leg = client.get("/v1/me/usage?range=24h", headers=hdr(legacy_tok))
        assert r_leg.status_code == 200, r_leg.text
        d_leg = r_leg.json()
        assert d_leg["current_month"]["prompt_tokens"] == 11
        assert d_leg["current_month"]["completion_tokens"] == 4
        assert d_leg["current_month"]["total_tokens"] == 15
        assert d_leg["current_month"]["requests"] == 1
        assert [x["request_id"] for x in d_leg["recent_requests"]] == ["req-legacy-1"]
        assert d_leg["window"]["total"]["prompt_tokens"] == 11
        assert d_leg["window"]["total"]["total_tokens"] == 15
        assert list(d_leg["window"]["by_token"].keys()) == [legacy_rec.prefix]
        assert d_leg["window"]["by_token"][legacy_rec.prefix]["label"] == "legacy-cli"
        assert scheme_prefix not in r_leg.text

        r_leg_csv = client.get("/v1/me/usage.csv?range=24h", headers=hdr(legacy_tok))
        assert r_leg_csv.status_code == 200
        assert legacy_rec.prefix in r_leg_csv.text
        assert "legacy-cli" in r_leg_csv.text
        assert scheme_prefix not in r_leg_csv.text

        # Direction 2: Legacy caller primes the cache first (via portal); scheme caller queries second
        client.app.state.portal_cache.clear()
        _portal_login(client, legacy_tok)
        rp_leg = client.get("/portal/api/usage?range=24h")
        assert rp_leg.status_code == 200
        assert rp_leg.json()["total"]["prompt_tokens"] == 11
        assert list(rp_leg.json()["by_token"].keys()) == [legacy_rec.prefix]
        assert scheme_prefix not in rp_leg.text
        rp_leg_csv = client.get("/portal/api/usage.csv?range=24h")
        assert rp_leg_csv.status_code == 200
        assert scheme_prefix not in rp_leg_csv.text

        # Without clearing portal_cache, scheme caller in portal and bearer sees only scheme usage
        _portal_login(client, scheme_tok)
        rp_sch = client.get("/portal/api/usage?range=24h")
        assert rp_sch.status_code == 200
        assert rp_sch.json()["total"]["prompt_tokens"] == 777
        assert list(rp_sch.json()["by_token"].keys()) == [scheme_prefix]
        assert legacy_rec.prefix not in rp_sch.text
        assert "legacy-cli" not in rp_sch.text
        rp_sch_csv = client.get("/portal/api/usage.csv?range=24h")
        assert rp_sch_csv.status_code == 200
        assert scheme_prefix in rp_sch_csv.text
        assert legacy_rec.prefix not in rp_sch_csv.text
        assert "legacy-cli" not in rp_sch_csv.text

        # Filter before pagination (LIMIT): 25 newer scheme rows must not evict legacy recent_requests or user_rows
        for i in range(25):
            db.record(
                user=account_id,
                group="cs101",
                token_prefix=scheme_prefix,
                model="glm-5.2-mini",
                prompt_tokens=1,
                completion_tokens=1,
                cached_tokens=0,
                latency_ms=10,
                status=200,
                usage_quality="reported",
                request_id=f"req-scheme-flood-{i}",
            )
        now = int(time.time())
        assert len(db.user_rows(account_id, "cs101", now - 3600, now + 60, limit=5, scheme=False)) == 1
        r_leg_after = client.get("/v1/me/usage?range=24h", headers=hdr(legacy_tok)).json()
        assert [x["request_id"] for x in r_leg_after["recent_requests"]] == ["req-legacy-1"]

        # And 25 newer legacy rows must not evict scheme recent_requests or user_rows
        for i in range(25):
            db.record(
                user=account_id,
                group="cs101",
                token_prefix=legacy_rec.prefix,
                model="glm-5.2",
                prompt_tokens=1,
                completion_tokens=1,
                cached_tokens=0,
                latency_ms=10,
                status=200,
                usage_quality="reported",
                request_id=f"req-legacy-flood-{i}",
            )
        now2 = int(time.time())
        sch_limited = db.user_rows(account_id, "cs101", now2 - 3600, now2 + 60, limit=5, scheme=True)
        assert len(sch_limited) == 5
        tok_idx = db.WINDOW_COLS.index("token_prefix")
        assert all(str(t[tok_idx]).startswith("lgu_") for t in sch_limited)
        r_sch_after = client.get("/v1/me/usage?range=24h", headers=hdr(scheme_tok)).json()
        assert len(r_sch_after["recent_requests"]) == 20
        assert all(x["request_id"].startswith("req-scheme-") for x in r_sch_after["recent_requests"])

        # A reader TypeError must NOT retry without scheme=is_scheme; it must use the partial-data fallback
        client.app.state.portal_cache.clear()
        cfg.postgres_dsn = client.app.state.pg.dsn = "postgresql://unused@127.0.0.1:1/none"
        try:
            with patch(
                "llm_gateway.db.usage_read.read_user_rows",
                AsyncMock(side_effect=TypeError("reader failure")),
            ) as mock_rd:
                w_err = client.get("/v1/me/usage?range=24h", headers=hdr(legacy_tok)).json()["window"]
            assert mock_rd.call_count == 1
            assert mock_rd.call_args.kwargs == {"scheme": False}
            assert w_err["source"] == "local" and w_err["partial"] is True
        finally:
            cfg.postgres_dsn = client.app.state.pg.dsn = ""
    finally:
        cfg.groups["cs101"] = orig_grp
        cfg.scheme = orig_scheme
        client.app.state.scheme_cache = None
        client.app.state.portal_cache.clear()


def test_group_admin_alias_only_never_leaks_canonical_model(client, test_env):
    cfg = client.app.state.cfg
    orig_grp = cfg.groups["cs101"]
    # Configure cs101 as an alias-only group (models=(), routed_models=())
    cfg.groups["cs101"] = dataclasses.replace(
        orig_grp,
        models=(),
        routed_models=(),
        aliases={"course-llm": "glm-5.2"},
    )
    db: UsageDB = client.app.state.usage_db
    db.record(
        user="student1",
        group="cs101",
        token_prefix="lgw_s1",
        model="glm-5.2",
        requested_model="course-llm",
        prompt_tokens=40,
        completion_tokens=20,
        cached_tokens=5,
        latency_ms=90,
        status=200,
        usage_quality="reported",
    )
    db.record(
        user="student1",
        group="cs101",
        token_prefix="lgw_s1",
        model="secret-canonical-70b",
        requested_model=None,
        prompt_tokens=10,
        completion_tokens=5,
        cached_tokens=0,
        latency_ms=100,
        status=200,
        usage_quality="reported",
    )
    owner_tok = test_env["tokens"]["project_owner"]
    admin_tok = test_env["tokens"]["superadmin"]
    client.app.state.portal_cache.clear()
    try:
        # Prime the cache as superadmin first; superadmin can see canonical names
        r_sa = client.get("/v1/admin/usage?group=cs101&range=7d&bucket=day", headers=hdr(admin_tok))
        assert r_sa.status_code == 200
        assert "glm-5.2" in r_sa.json()["by_model"]
        assert "secret-canonical-70b" in r_sa.json()["by_model"]

        # Group owner in alias-only cs101 must never see canonical names even after superadmin primed the cache
        r_own = client.get("/v1/admin/usage?range=7d&bucket=day", headers=hdr(owner_tok))
        assert r_own.status_code == 200
        assert "glm-5.2" not in r_own.text
        assert "secret-canonical-70b" not in r_own.text
        by_m = r_own.json()["by_model"]
        assert by_m["course-llm"]["total_tokens"] == 60
        assert by_m["other"]["total_tokens"] == 15

        r_csv = client.get("/v1/admin/usage.csv?range=7d&bucket=day", headers=hdr(owner_tok))
        assert r_csv.status_code == 200
        assert "glm-5.2" not in r_csv.text
        assert "secret-canonical-70b" not in r_csv.text
        assert "course-llm" in r_csv.text

        r_met = client.get("/v1/admin/metrics", headers=hdr(owner_tok))
        assert r_met.status_code == 200
        met_usage_dump = json.dumps(
            {"usage_by_model": r_met.json()["usage_by_model"], "window": r_met.json()["window"]}
        )
        assert "glm-5.2" not in met_usage_dump
        assert "secret-canonical-70b" not in met_usage_dump
        met_models = {m["model"]: m["total_tokens"] for m in r_met.json()["usage_by_model"]}
        assert met_models == {"course-llm": 60, "other": 15}

        _portal_login(client, owner_tok)
        rp = client.get("/portal/api/group-usage?range=7d&bucket=day")
        assert rp.status_code == 200
        assert "glm-5.2" not in rp.text
        assert "secret-canonical-70b" not in rp.text
        rp_csv = client.get("/portal/api/group-usage.csv?range=7d&bucket=day")
        assert rp_csv.status_code == 200
        assert "glm-5.2" not in rp_csv.text
        assert "secret-canonical-70b" not in rp_csv.text
    finally:
        cfg.groups["cs101"] = orig_grp
        client.app.state.portal_cache.clear()


# ------------------------------------------------------------------ Gate 2: Reconciliation & partial honesty
def test_group_reconciliation_deduplicates_mirror_and_reports_completeness(client, test_env):
    cfg = client.app.state.cfg
    cfg.postgres_dsn = client.app.state.pg.dsn = "postgresql://unused@127.0.0.1:1/none"
    db: UsageDB = client.app.state.usage_db
    now = int(time.time())
    db.record(
        user="student1",
        group="cs101",
        token_prefix="lgw_a",
        model="glm-5.2",
        prompt_tokens=10,
        completion_tokens=5,
        cached_tokens=0,
        latency_ms=100,
        status=200,
        usage_quality="reported",
    )
    mine = client.app.state.pg.src_gateway
    local_id = sqlite3.connect(db.path).execute("select max(id) from usage").fetchone()[0]
    local_tuple = (
        now - 10, "cs101", "student1", "glm-5.2", None, "lgw_a",
        10, 5, 0, 100, 200, "reported", "ok", None, None, 1,
    )
    peer_tuple = (
        now - 5, "cs101", "prof1", "glm-5.2", None, "lgw_p",
        30, 15, 0, 120, 200, "reported", "ok", None, None, 1,
    )
    mirror_rows = [
        peer_tuple + ("other-gateway", 99),
        local_tuple + (mine, local_id),
    ]
    client.app.state.portal_cache.clear()
    try:
        with patch("llm_gateway.db.usage_read.read_group_rows", AsyncMock(return_value=mirror_rows)):
            w_grp = client.get("/v1/admin/usage?range=1h", headers=hdr(test_env["tokens"]["project_owner"])).json()
        assert w_grp["source"] == "mirror"
        assert w_grp["partial"] is False
        assert w_grp["completeness"] == "complete"
        assert w_grp["total"]["requests"] == 2
        assert w_grp["total"]["total_tokens"] == 60
        assert w_grp["coverage"]["local_rows_missing_from_mirror"] == 0

        # When mirror is missing the local row, source is mirror+local and partial is True
        client.app.state.portal_cache.clear()
        with patch("llm_gateway.db.usage_read.read_group_rows", AsyncMock(return_value=[peer_tuple + ("other-gateway", 99)])):
            w_part = client.get("/v1/admin/usage?range=1h", headers=hdr(test_env["tokens"]["project_owner"])).json()
        assert w_part["source"] == "mirror+local"
        assert w_part["partial"] is True
        assert w_part["completeness"] == "partial"
        assert w_part["total"]["requests"] == 2
        assert w_part["total"]["total_tokens"] == 60
        assert w_part["coverage"]["local_rows_missing_from_mirror"] == 1

        # When mirror read raises OSError, falls back to local honestly
        client.app.state.portal_cache.clear()
        with patch("llm_gateway.db.usage_read.read_group_rows", AsyncMock(side_effect=OSError("pg down"))):
            w_down = client.get("/v1/admin/usage?range=1h", headers=hdr(test_env["tokens"]["project_owner"])).json()
        assert w_down["source"] == "local"
        assert w_down["partial"] is True
        assert w_down["total"]["requests"] == 1
        assert w_down["total"]["total_tokens"] == 15
    finally:
        cfg.postgres_dsn = client.app.state.pg.dsn = ""
        client.app.state.portal_cache.clear()


# ------------------------------------------------------------------ Gate 3: SGT timezone & token accounting
def test_sgt_day_bucketing_heatmap_and_token_accounting(client, test_env):
    # 2026-10-20 15:59:00 UTC is 2026-10-20 23:59:00 SGT (Tuesday, wday=1, hour=23)
    # 2026-10-20 16:00:00 UTC is 2026-10-21 00:00:00 SGT (Wednesday, wday=2, hour=0)
    ts_before_midnight_sgt = calendar.timegm((2026, 10, 20, 15, 59, 0, 0, 0, 0))
    ts_at_midnight_sgt = calendar.timegm((2026, 10, 20, 16, 0, 0, 0, 0, 0))
    now = ts_at_midnight_sgt + 60

    cols = UsageDB.GROUP_WINDOW_COLS
    r1 = (
        ts_before_midnight_sgt, "cs101", "student1", "glm-5.2", None, "lgw_a",
        100, 50, 25, 150, 200, "reported", "ok", 10, 40, 1,
    )
    r2 = (
        ts_at_midnight_sgt, "cs101", "student1", "glm-5.2", None, "lgw_a",
        200, 80, 40, 250, 200, "reported", "ok", 20, 90, 0,
    )
    w = portal_api.group_usage_window(
        [r1, r2],
        cols,
        group="cs101",
        range_key="7d",
        bucket="day",
        now=now,
        source="mirror",
        partial=False,
    )
    assert w["timezone"] == "Asia/Singapore"
    # cached_tokens (65) is a subset of prompt_tokens (300); total_tokens is 300 + 130 = 430
    assert w["total"]["prompt_tokens"] == 300
    assert w["total"]["cached_tokens"] == 65
    assert w["total"]["completion_tokens"] == 130
    assert w["total"]["total_tokens"] == 430
    # Two distinct SGT calendar days
    assert [d["date_sgt"] for d in w["by_day"]] == ["2026-10-20", "2026-10-21"]
    assert w["by_day"][0]["total_tokens"] == 150
    assert w["by_day"][1]["total_tokens"] == 280
    assert [b["date_sgt"] for b in w["buckets"]] == ["2026-10-20", "2026-10-21"]
    # Heatmap check: Tuesday 23:00 SGT and Wednesday 00:00 SGT
    hm = w["heatmap"]
    assert hm["timezone"] == "Asia/Singapore"
    assert hm["days"] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert hm["requests"][1][23] == 1 and hm["tokens"][1][23] == 150
    assert hm["requests"][2][0] == 1 and hm["tokens"][2][0] == 280
    assert sum(sum(row) for row in hm["requests"]) == 2
    assert sum(sum(row) for row in hm["tokens"]) == 430
    # TTFT only counts streamed row r1 (stream=1), not r2 (stream=0)
    assert w["total"]["ttft_ms"] == {"p50": 30, "p95": 30, "n": 1, "estimate": True}

    # Priority estimates are never included in actual token consumption
    db: UsageDB = client.app.state.usage_db
    db.record_estimate(group="cs101", user="student1", model="glm-5.2", tokens=99999)
    client.app.state.portal_cache.clear()
    r_grp = client.get("/v1/admin/usage?range=24h", headers=hdr(test_env["tokens"]["project_owner"])).json()
    assert r_grp["total"]["total_tokens"] == 0


# ------------------------------------------------------------------ Gate 4: /v1/admin/metrics regression
def test_webadmin_metrics_uses_7d_reconciled_window_and_cached_workers(client, test_env):
    db: UsageDB = client.app.state.usage_db
    now = int(time.time())
    # Insert a row 10 days ago (outside 7d) and a row 1 hour ago (inside 7d)
    with sqlite3.connect(db.path) as c:
        c.execute(
            'INSERT INTO usage (ts, "user", grp, token_prefix, model, prompt_tokens, completion_tokens,'
            ' cached_tokens, latency_ms, status, usage_quality, error_class)'
            ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
            (now - 10 * 86400, "student1", "cs101", "lgw_old", "glm-5.2", 9000, 1000, 0, 100, 200, "reported", "ok"),
        )
        c.execute(
            'INSERT INTO usage (ts, "user", grp, token_prefix, model, prompt_tokens, completion_tokens,'
            ' cached_tokens, latency_ms, status, usage_quality, error_class)'
            ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
            (now - 3600, "student1", "cs101", "lgw_new", "glm-5.2", 120, 80, 10, 100, 200, "reported", "ok"),
        )

    reg = client.app.state.registry
    reg._cache = {
        "1__glm-5.2": WorkerInfo(
            jobid="1.PBS_SERVER",
            model="glm-5.2",
            served_model_name="glm-5.2",
            host="10.0.0.1",
            port=30000,
            state="ready",
            started_at="2026-10-16T10:00:00+08:00",
            last_activity=None,
            idle_timeout_minutes=30,
            group="cs101",
        )
    }
    refresh_spy = AsyncMock(side_effect=AssertionError("metrics must not call registry.refresh"))
    old_refresh = reg.refresh
    reg.refresh = refresh_spy
    client.app.state.portal_cache.clear()
    try:
        r = client.get("/v1/admin/metrics", headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 200, r.text
        m = r.json()
        # 10-day-old 10,000 tokens must be excluded from the 7-day window
        assert len(m["usage_by_user"]) == 1
        assert m["usage_by_user"][0]["user"] == "student1"
        assert m["usage_by_user"][0]["prompt"] == 120
        assert m["usage_by_user"][0]["completion"] == 80
        assert m["usage_by_user"][0]["total_tokens"] == 200
        assert len(m["usage_by_model"]) == 1
        assert m["usage_by_model"][0]["total_tokens"] == 200
        assert m["window"]["range"] == "7d"
        assert m["window"]["total"]["total_tokens"] == 200
        assert m["workers"]["total"] == 1 and m["workers"]["warm"] == 1
        assert refresh_spy.call_count == 0
    finally:
        reg.refresh = old_refresh
        client.app.state.portal_cache.clear()


# ------------------------------------------------------------------ Gate 5: Custom date range validation
def test_custom_sgt_date_range_validation_and_bounds(client, test_env):
    owner_tok = test_env["tokens"]["project_owner"]
    # Valid custom SGT range
    r_ok = client.get(
        "/v1/admin/usage?since=2026-10-15&until=2026-10-20&bucket=day",
        headers=hdr(owner_tok),
    )
    assert r_ok.status_code == 200, r_ok.text
    d = r_ok.json()
    assert d["range"] == "custom"
    # 2026-10-15 00:00:00 SGT to 2026-10-21 00:00:00 SGT is exactly 6 days (518,400 seconds)
    assert d["until"] - d["since"] == 6 * 86400

    # Invalid: since > until
    assert client.get(
        "/v1/admin/usage?since=2026-10-21&until=2026-10-20",
        headers=hdr(owner_tok),
    ).status_code == 400

    # Invalid: only one of since or until provided
    assert client.get(
        "/v1/admin/usage?since=2026-10-15",
        headers=hdr(owner_tok),
    ).status_code == 400

    # Invalid: span > 90 days
    assert client.get(
        "/v1/admin/usage?since=2026-01-01&until=2026-06-01",
        headers=hdr(owner_tok),
    ).status_code == 400

    # Invalid date string
    assert client.get(
        "/v1/me/usage?since=not-a-date&until=2026-10-20",
        headers=hdr(test_env["tokens"]["member"]),
    ).status_code == 400


# ------------------------------------------------------------------ Gate 6: CSV export & formula-injection hardening
def test_csv_exports_and_formula_injection_hardening(client, test_env):
    db: UsageDB = client.app.state.usage_db
    # Record rows with formula-prefix strings in user, token_prefix, and model
    for bad in ("=SUM(1,1)", "+cmd|'/c calc'!A0", "-2+3", "@evil", "\ttab", "\rcarriage"):
        db.record(
            user=bad,
            group="cs101",
            token_prefix=bad,
            model=bad,
            prompt_tokens=10,
            completion_tokens=5,
            cached_tokens=1,
            latency_ms=50,
            status=200,
            usage_quality="reported",
        )
    # Also record a genuine scheme lgu_ row for user "=SUM(1,1)" so scheme display_name formula quoting is tested
    db.record(
        user="=SUM(1,1)",
        group="cs101",
        token_prefix="lgu_evil",
        model="glm-5.2",
        prompt_tokens=10,
        completion_tokens=5,
        cached_tokens=1,
        latency_ms=50,
        status=200,
        usage_quality="reported",
    )
    client.app.state.scheme_cache = SimpleNamespace(
        revision=2,
        settings=SimpleNamespace(group="cs101"),
        accounts={
            "=SUM(1,1)": SimpleNamespace(display_name='=HYPERLINK("http://evil")', closed_at=None),
        },
    )
    client.app.state.portal_cache.clear()
    try:
        r = client.get("/v1/admin/usage.csv?range=7d", headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-store"
        assert "text/csv" in r.headers["content-type"]
        assert "attachment; filename=" in r.headers["content-disposition"]

        rows = list(csv.reader(io.StringIO(r.text)))
        assert rows[0][0] == "section"
        for row in rows[1:]:
            for cell in row:
                if cell:
                    assert cell[0] not in ("=", "+", "-", "@", "\t", "\r"), f"unquoted formula cell: {cell!r}"
        assert any("'=SUM(1,1)" in row for row in rows)
        assert any('\'=HYPERLINK("http://evil")' in row for row in rows)
    finally:
        client.app.state.scheme_cache = None
        client.app.state.portal_cache.clear()


# ------------------------------------------------------------------ Gate 7: Portal parity & zero side effects
def test_portal_parity_and_zero_side_effects(client, test_env):
    db: UsageDB = client.app.state.usage_db
    db.record(
        user="prof1",
        group="cs101",
        token_prefix="lgw_prof",
        model="glm-5.2",
        prompt_tokens=50,
        completion_tokens=25,
        cached_tokens=10,
        latency_ms=110,
        status=200,
        usage_quality="reported",
    )
    owner_tok = test_env["tokens"]["project_owner"]
    reg = client.app.state.registry
    ssh = client.app.state.ssh

    # Spy on side-effect methods
    spies = []
    for obj, attr in [
        (reg, "ensure_ready"),
        (reg, "submit_group"),
        (reg, "refresh"),
        (reg, "stop_worker"),
        (ssh, "exec_remote"),
    ]:
        orig = getattr(obj, attr)
        mock = AsyncMock(side_effect=AssertionError(f"{attr} must never be called by usage endpoints"))
        setattr(obj, attr, mock)
        spies.append((obj, attr, orig, mock))

    try:
        _portal_login(client, owner_tok)
        b_me = client.get("/v1/me/usage?range=24h&bucket=hour", headers=hdr(owner_tok)).json()["window"]
        p_me = client.get("/portal/api/usage?range=24h&bucket=hour").json()
        for k in ("total", "by_model", "by_token", "heatmap", "usage_quality", "errors_by_class"):
            assert b_me[k] == p_me[k]

        b_grp = client.get("/v1/admin/usage?range=7d&bucket=day", headers=hdr(owner_tok)).json()
        p_grp = client.get("/portal/api/group-usage?range=7d&bucket=day").json()
        for k in ("scope", "group", "active_users", "total", "by_user", "by_model", "by_day", "heatmap"):
            assert b_grp[k] == p_grp[k]

        for _obj, _attr, _orig, mock in spies:
            assert mock.call_count == 0
    finally:
        for obj, attr, orig, _mock in spies:
            setattr(obj, attr, orig)


def test_singleflight_coalescing_cache_bounds_and_event_loop_responsiveness(client, test_env):
    import asyncio
    import httpx
    from llm_gateway import main as gw_main

    db: UsageDB = client.app.state.usage_db
    now = int(time.time())
    # Bulk-insert 50,000 rows in a single transaction to exercise heavy window aggregation
    with sqlite3.connect(db.path) as conn:
        conn.executemany(
            'INSERT INTO usage (ts, "user", grp, token_prefix, model, prompt_tokens, completion_tokens,'
            ' cached_tokens, latency_ms, status, usage_quality, error_class, t_first_output_ms, stream)'
            ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            [
                (
                    now - (i % 86400),
                    f"u{i % 25}",
                    "cs101",
                    "lgw_bulk",
                    "glm-5.2",
                    10,
                    5,
                    2,
                    80 + (i % 40),
                    200,
                    "reported",
                    "ok",
                    20,
                    1,
                )
                for i in range(50_000)
            ],
        )

    client.app.state.portal_cache.clear()

    orig_group_rows = db.group_rows
    db_calls = 0

    def counted_group_rows(*args, **kwargs):
        nonlocal db_calls
        db_calls += 1
        return orig_group_rows(*args, **kwargs)

    db.group_rows = counted_group_rows
    owner_hdr = hdr(test_env["tokens"]["project_owner"])

    async def _run():
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            usage_tasks = [
                asyncio.create_task(ac.get("/v1/admin/usage?range=30d&bucket=hour", headers=owner_hdr))
                for _ in range(8)
            ]
            # Let the usage requests start and enter _portal_singleflight, then probe /health concurrently
            await asyncio.sleep(0.005)
            t0 = time.monotonic()
            health_resps = await asyncio.gather(*[ac.get("/health") for _ in range(4)])
            health_elapsed = time.monotonic() - t0
            usage_resps = await asyncio.gather(*usage_tasks)
        return health_resps, health_elapsed, usage_resps

    try:
        health_resps, health_elapsed, usage_resps = asyncio.run(_run())
        for hr in health_resps:
            assert hr.status_code == 200
        # /health must remain responsive while 50k-row aggregation runs on worker threads
        assert health_elapsed < 1.0
        for ur in usage_resps:
            assert ur.status_code == 200
            assert ur.json()["total"]["requests"] == 50_000
        # All 8 concurrent identical misses coalesced into a single DB query
        assert db_calls == 1

        # Verify bounded cache eviction (PORTAL_CACHE_MAX = 512)
        cache = client.app.state.portal_cache
        cache.clear()
        cap = client.app.state.portal_cache_max
        t_put = time.time()
        for i in range(cap + 30):
            client.app.state.portal_cache_put(("k", i), t_put + i * 0.001, {"i": i})
        assert len(cache) <= cap
    finally:
        db.group_rows = orig_group_rows
        client.app.state.portal_cache.clear()


# ------------------------------------------------------------------ Gate 8: Headless Chrome browser gate
def test_group_analytics_in_real_browser(served, browser, client, test_env):
    db: UsageDB = client.app.state.usage_db
    db.record(
        user="student1",
        group="cs101",
        token_prefix="lgw_s1",
        model="glm-5.2",
        prompt_tokens=120,
        completion_tokens=80,
        cached_tokens=30,
        latency_ms=140,
        status=200,
        usage_quality="reported",
    )
    db.record(
        user="admin1",
        group="gateway-admin",
        token_prefix="lgw_adm",
        model="glm-5.2",
        prompt_tokens=300,
        completion_tokens=100,
        cached_tokens=0,
        latency_ms=200,
        status=200,
        usage_quality="reported",
    )
    client.app.state.portal_cache.clear()

    # 1. Member sign-in: Group analytics tab is hidden, My usage heatmap renders
    member_tok = test_env["tokens"]["member"]
    browser.goto(served + "/portal")
    browser.wait(VISIBLE % "login")
    browser.js(
        f"document.getElementById('tok').value = {json.dumps(member_tok)}; "
        "login(new Event('submit', {cancelable: true}))"
    )
    browser.wait(VISIBLE % "app")
    browser.wait("document.querySelector('#bymodel td') !== null")
    assert not browser.js(VISIBLE % "tab-group")
    assert browser.js("document.querySelectorAll('#usage-heatmap .hm-cell').length") == 7 * 24
    browser.js("logout(false)")
    browser.wait(VISIBLE % "login")

    # 2. Group owner (cs101) sign-in: Group analytics tab is visible, scoped to cs101
    owner_tok = test_env["tokens"]["project_owner"]
    browser.js(
        f"document.getElementById('tok').value = {json.dumps(owner_tok)}; "
        "login(new Event('submit', {cancelable: true}))"
    )
    browser.wait(VISIBLE % "app")
    assert browser.js(VISIBLE % "tab-group")
    browser.js("showTab('group-usage')")
    browser.wait(VISIBLE % "group-usage")
    browser.wait("document.querySelector('#grp-byuser td') !== null")
    assert "Group: cs101" in browser.js("document.getElementById('grp-fixed').textContent")
    assert not browser.js(VISIBLE % "grp-sel-wrap")
    byuser_text = browser.js("document.getElementById('grp-byuser').textContent")
    assert "student1" in byuser_text and "200" in byuser_text
    assert "admin1" not in byuser_text
    assert browser.js("document.querySelectorAll('#grp-heatmap .hm-cell').length") == 7 * 24

    # Sign out clears all group analytics DOM state
    browser.js("logout(false)")
    browser.wait(VISIBLE % "login")
    assert browser.js("document.getElementById('grp-byuser').textContent") == ""
    assert browser.js("document.getElementById('grp-cards').textContent") == ""
    assert browser.js("document.getElementById('grp-heatmap').textContent") == ""
    assert not browser.js(VISIBLE % "tab-group")

    # 3. Superadmin sign-in: group selector is visible and supports All groups (*)
    admin_tok = test_env["tokens"]["superadmin"]
    browser.js(
        f"document.getElementById('tok').value = {json.dumps(admin_tok)}; "
        "login(new Event('submit', {cancelable: true}))"
    )
    browser.wait(VISIBLE % "app")
    assert browser.js(VISIBLE % "tab-group")
    assert browser.js(VISIBLE % "grp-sel-wrap")
    browser.js("showTab('group-usage')")
    browser.js("document.getElementById('grp-select').value = '*'; loadGroupUsage()")
    browser.wait(VISIBLE % "grp-bygroup-sec")
    bygroup_text = browser.js("document.getElementById('grp-bygroup').textContent")
    assert "cs101" in bygroup_text and "gateway-admin" in bygroup_text

    # 4. Out-of-order response race: a slower earlier group=cs101 request resolving AFTER
    # a newer group=* request must never overwrite the group=* view.
    browser.js(
        """
        window.__realFetch = window.__realFetch || window.fetch.bind(window);
        window.__delayedCs101 = null;
        window.fetch = function(url, opts) {
          const s = String(url);
          if (s.includes('/portal/api/group-usage?') && s.includes('group=cs101') && !window.__delayedCs101) {
            const p = window.__realFetch(url, Object.assign({}, opts, {signal: undefined}));
            return new Promise(resolve => { window.__delayedCs101 = () => resolve(p); });
          }
          return window.__realFetch(url, opts);
        };
        document.getElementById('grp-select').value = 'cs101';
        window.__pStale = loadGroupUsage();
        document.getElementById('grp-select').value = '*';
        window.__pFresh = loadGroupUsage();
        """
    )
    browser.wait("typeof window.__delayedCs101 === 'function'")
    browser.wait("document.getElementById('grp-byuser').textContent.includes('student1') && document.getElementById('grp-byuser').textContent.includes('admin1')")
    # Now release the stale cs101 response and wait for its promise to settle
    browser.js("window.__delayedCs101(); window.__pStale.then(() => { window.__staleSettled = true; })")
    browser.wait("window.__staleSettled === true")
    # The fresh '*' view (containing both student1 and admin1 and visible by-group table) must remain intact
    assert browser.js(VISIBLE % "grp-bygroup-sec")
    byuser_after = browser.js("document.getElementById('grp-byuser').textContent")
    assert "student1" in byuser_after and "admin1" in byuser_after
    browser.js("window.fetch = window.__realFetch")


def test_externally_collected_test_cannot_write_production_state(tmp_path):
    """An externally collected test run outside the repo without -p conftest must
    still redirect role, portal-sessions, usage DB, and SSH paths into tmpdir."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    canary_home = tmp_path / "canary_home"
    canary_home.mkdir()
    ext_dir = tmp_path / "ext_suite"
    ext_dir.mkdir()
    ext_test = ext_dir / "test_external_isolation.py"
    ext_test.write_text(
        """from pathlib import Path
import sys
from test_rbac import client, hdr, test_env

def test_isolated_without_conftest(client, test_env):
    assert "conftest" not in sys.modules
    tmpdir = Path(test_env["tmpdir"]).resolve()
    cfg = client.app.state.cfg
    assert Path(cfg.failover_role_file).resolve().is_relative_to(tmpdir)
    assert Path(cfg.portal_sessions_db).resolve().is_relative_to(tmpdir)
    assert Path(cfg.ssh_master_path).resolve().is_relative_to(tmpdir)
    assert Path(client.app.state.usage_db.path).resolve().is_relative_to(tmpdir)
    assert Path(cfg.failover_role_file).read_text().strip() == "active"
    r = client.get("/health")
    assert r.status_code == 200
    r_login = client.post("/portal/api/login", json={"token": test_env["tokens"]["member"]})
    assert r_login.status_code == 200
    assert Path(cfg.portal_sessions_db).exists()
    assert not (Path.home() / ".config").exists()
"""
    )
    env = dict(os.environ)
    env["HOME"] = str(canary_home)
    env.pop("LLMGW_PORTAL_SESSIONS_DB", None)
    env["PYTHONPATH"] = f"{repo_root / 'gateway'}:{repo_root / 'gateway' / 'tests'}"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(ext_test)],
        cwd=str(ext_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert not (canary_home / ".config").exists()


