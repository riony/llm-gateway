"""AD integration (AD plan 2026-10-30 rev 3.4), without a database: the C2 rules and the C3
start-up guard. The store-level cases (C1, C3 trigger, migration, refusal audit, and the C2
cases through verify() against a real store) are in test_scheme_ad_pg.py.

  COMBINE    combine_identity for issuing: a complete identity (GUID and SID) is required;
             any GUID or SID disagreement is a conflict; a head that is down, unknown or has
             no SID does not block when another head establishes a complete identity
  STATUS     identity_status for the nightly run: complete / incomplete / sid_conflict,
             None when no head reported the GUID; never a fill
  VERIFY     every head is asked; a conflict retires the challenge (audited, no code in
             the detail) and answers 409; an incomplete identity answers 503
  GUARD      the scheme starts only when the store guard passes; otherwise scheme tokens
             and registration get 503 and /health names the reason
"""
import time
from types import SimpleNamespace

import pytest

from llm_gateway import enrolment as enr
from llm_gateway import scheme as sch
from llm_gateway.db import scheme as store
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)
from test_scheme_b1 import AUP, CODE, GUID, FakeProbe, FakeReader, _proof, _run, _settings

GUID_B = "11111111-2222-3333-4444-555555555555"
SID, SID_B = "S-1-5-21-1", "S-1-5-21-2"


def E(guid=GUID, sid=SID, cluster="cluster1", **kw):
    return {"outcome": "eligible", "guid": guid, "sid": sid, "cluster": cluster, **kw}


# ------------------------------------------------------------------ combine_identity
def test_combine_identity_issues_only_on_a_complete_identity():
    v = enr.combine_identity([E(guid=GUID.upper(), sid=SID.lower()), E(cluster="cluster2")])
    assert v["outcome"] == "eligible" and v["guid"] == GUID and v["sid"] == SID.upper() and v["notes"] == []
    for incomplete in (E(sid=None), E(guid=None), E(guid=None, sid=None)):
        v = enr.combine_identity([incomplete])
        assert v["outcome"] == "unknown" and not v.get("conflict")            # never ineligible


@pytest.mark.parametrize("other", [
    E(guid=GUID_B, cluster="cluster2"),                                        # different GUIDs
    E(sid=SID_B, cluster="cluster2"),                                          # same GUID, different SIDs
    E(guid=GUID_B, sid=SID, cluster="cluster2"),                               # different GUIDs, same SID
    {"outcome": "ineligible", "guid": GUID, "sid": SID_B, "cluster": "cluster2", "detail": "disabled"},
    {"outcome": "ineligible", "sid": SID_B, "cluster": "cluster2"},            # a SID without a GUID still counts
])
def test_combine_identity_conflicts(other):
    v = enr.combine_identity([E(), other])
    assert v["outcome"] == "unknown" and v["conflict"] is True


def test_combine_identity_gaps_on_other_heads_do_not_block_and_are_noted():
    v = enr.combine_identity([E(), {"outcome": "eligible", "guid": GUID, "cluster": "cluster2"}])
    assert v["outcome"] == "eligible" and v["notes"] == ["cluster2: no SID reported"]
    v = enr.combine_identity([E(), {"outcome": "unknown", "cluster": "cluster2", "detail": "ssh"}])
    assert v["outcome"] == "eligible" and v["notes"] == ["cluster2: unknown"]
    v = enr.combine_identity([E(), {"outcome": "ineligible", "cluster": "cluster2", "detail": "no such account"}])
    assert v["outcome"] == "eligible" and v["notes"] == ["cluster2: no identity"]


def test_combine_identity_keeps_the_eligibility_rules():
    I = {"outcome": "ineligible", "detail": "account disabled", "guid": GUID, "sid": SID}
    U = {"outcome": "unknown", "detail": "ssh"}
    assert enr.combine_identity([I, I])["outcome"] == "ineligible"
    assert enr.combine_identity([I, U])["outcome"] == "unknown"               # an outage never suspends
    assert enr.combine_identity([U, U])["outcome"] == "unknown"


# ------------------------------------------------------------------ identity_status (nightly)
ACC = {"subject": GUID, "sid": SID}


@pytest.mark.parametrize("account,answers,status", [
    (ACC, [E(), E(cluster="cluster2")], "complete"),
    (ACC, [E(), {"outcome": "unknown"}], "complete"),
    (ACC, [E(sid=SID_B), E(sid=SID_B, cluster="cluster2")], "sid_conflict"),    # agreed, but not the stored SID
    (ACC, [E(), E(sid=SID_B, cluster="cluster2")], "sid_conflict"),            # one head matches: still a conflict
    (ACC, [E(sid=None), E(sid=None, cluster="cluster2")], "incomplete"),       # nothing reported
    ({"subject": GUID, "sid": None}, [E()], "incomplete"),                    # stored NULL: never filled here
    ({"subject": GUID, "sid": None}, [E(), E(sid=SID_B, cluster="cluster2")], "sid_conflict"),
    (ACC, [{**E(), "outcome": "ineligible"}], "complete"),                    # identity, not eligibility
    (ACC, [E(guid=GUID_B)], None),                                            # the name moved: unchanged
    (ACC, [{"outcome": "unknown"}], None),
])
def test_identity_status(account, answers, status):
    assert enr.identity_status(account, answers)[0] == status


# ------------------------------------------------------------------ verify (fake store)
@pytest.fixture
def fake_store(monkeypatch):
    calls = {"complete": [], "retire": []}

    async def pending(dsn, *, code_hash, session_hash):
        return {"username": "alice", "purpose": "register", "expires_at": time.time() + 600} \
            if session_hash == "s1" else None

    async def complete(dsn, **kw):
        calls["complete"].append(kw)
        return {"account_id": "acc-1", "created": True, "expires_at": time.time() + 86400, "replaced": [],
                "revision": 2, "username": kw["username"]}

    async def retire(dsn, **kw):
        calls["retire"].append(kw)
        return True
    monkeypatch.setattr(store, "pending_challenge", pending)
    monkeypatch.setattr(store, "complete_enrolment", complete)
    monkeypatch.setattr(store, "retire_refused_challenge", retire)
    return calls


def _verify(probes):
    e = enr.Enrolment(SimpleNamespace(scheme=_settings()), "postgresql://unused", probes)
    return _run(e.verify(session_hash="s1", code=CODE, aup_version="v1", aup_sha256=AUP["sha256"]))


def test_verify_asks_every_head_even_when_the_proof_head_is_eligible(fake_store):
    other = FakeProbe(elig={"name": "alice", "outcome": "unknown", "detail": "ssh"})
    out = _verify({"cluster1": FakeProbe(proof=_proof()), "cluster2": other})
    assert out["token"].startswith("lgu_") and other.asked == ["alice"]
    kw = fake_store["complete"][0]
    assert kw["sid"] == SID and kw["identity_notes"] == ["cluster2: unknown"]


def test_verify_identity_conflict_retires_the_challenge_and_answers_409(fake_store):
    other = FakeProbe(elig={"name": "alice", "outcome": "eligible", "guid": GUID, "sid": SID_B})
    with pytest.raises(enr.EnrolmentRefused) as ex:
        _verify({"cluster1": FakeProbe(proof=_proof()), "cluster2": other})
    assert ex.value.reason == "identity_conflict" and ex.value.status == 409 and fake_store["complete"] == []
    r = fake_store["retire"][0]
    assert r["reason"] == "identity_conflict" and r["code_hash"] == sch.token_hash(CODE)
    assert r["detail"]["username"] == "alice" and r["detail"]["guid"] == GUID and r["detail"]["cluster"] == "cluster1"
    assert CODE not in repr(r["detail"]) and sch.token_hash(CODE) not in repr(r["detail"])


def test_verify_incomplete_identity_is_503_without_a_token(fake_store):
    with pytest.raises(enr.EnrolmentRefused) as ex:
        _verify({"cluster1": FakeProbe(proof=_proof(sid=None)),
                 "cluster2": FakeProbe(elig={"name": "alice", "outcome": "unknown"})})
    assert ex.value.reason == "eligibility_unknown" and ex.value.status == 503
    assert fake_store["complete"] == [] and fake_store["retire"] == []


@pytest.mark.parametrize("reason,status", [("changed_since_start", 409), ("sid_mismatch", 403)])
def test_verify_store_refusals_map_to_messages(fake_store, monkeypatch, reason, status):
    seen = {}

    async def refuse(dsn, **kw):
        seen.update(kw)
        raise store.SchemeRefused(reason)
    monkeypatch.setattr(store, "complete_enrolment", refuse)
    with pytest.raises(enr.EnrolmentRefused) as ex:
        _verify({"cluster1": FakeProbe(proof=_proof())})
    assert ex.value.reason == reason and ex.value.status == status
    assert ex.value.message != reason                                         # a worded message exists
    if reason == "changed_since_start":
        assert "new code" in ex.value.message
    # the enrolment retires the challenge itself, outside the store call's deadline
    assert seen["retire"] is False and fake_store["retire"][0]["reason"] == reason
    assert fake_store["retire"][0]["detail"] == {"username": "alice", "guid": GUID, "cluster": "cluster1"}


def test_a_retirement_timeout_still_returns_the_refusal_and_is_counted(fake_store, monkeypatch):
    """Review of 379468f, finding 6: the refusal stands whatever happens to its audit."""
    import asyncio

    async def refuse(dsn, **kw):
        raise store.SchemeRefused("changed_since_start")

    async def stuck(dsn, **kw):
        await asyncio.sleep(30)
    monkeypatch.setattr(store, "complete_enrolment", refuse)
    monkeypatch.setattr(store, "retire_refused_challenge", stuck)
    monkeypatch.setattr(enr, "DB_SECONDS", 0.2)
    n0 = store.REFUSAL_AUDIT_FAILURES
    with pytest.raises(enr.EnrolmentRefused) as ex:
        _verify({"cluster1": FakeProbe(proof=_proof())})
    assert ex.value.reason == "changed_since_start" and ex.value.status == 409
    assert store.REFUSAL_AUDIT_FAILURES == n0 + 1


def test_issuer_is_one_spelling_and_differing_issuers_are_warned(caplog):
    s = _settings(clusters={"cluster1": {"via": "admin", "drop_dir": "/d", "probe": "/p", "issuer": " STAFF.Main.EXAMPLE.edu "}})
    assert s.cluster("cluster1").issuer == "staff.main.example.edu"
    caplog.set_level("WARNING")
    _settings(clusters={"cluster1": {"via": "admin", "drop_dir": "/d", "probe": "/p"},
                        "cluster2": {"via": "admin", "drop_dir": "/e", "probe": "/q", "issuer": "staff.example.edu"}})
    assert any("different issuers" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------ C3 start-up guard
@pytest.fixture
def guarded_app(test_env, monkeypatch):
    """The real start-up path with [scheme] enabled and a DSN: the guard decides."""
    import os
    from llm_gateway.config import load as load_config
    from llm_gateway.main import build_app
    cfg = load_config(os.environ["LLM_GATEWAY_CONFIG"])
    cfg.scheme = _settings()
    cfg.postgres_dsn = "postgresql://unused@127.0.0.1:1/x"
    cfg.ssh_master_path = str(test_env["tmpdir"] / "ssh-test.sock")
    cfg.portal_sessions_db = str(test_env["tmpdir"] / "portal-sessions.db")
    cfg.usage_db_path = str(test_env["tmpdir"] / "usage.db")      # never the real ~/.config ledger
    reader = FakeReader()
    for name in ("read_revision", "load_active_tokens", "load_snapshot", "touch_tokens"):
        monkeypatch.setattr(store, name, getattr(reader, name))
    from llm_gateway import db as dbmod
    monkeypatch.setattr(dbmod.PgWriter, "start", _noop_async, raising=False)
    import llm_gateway.main as gwmain
    monkeypatch.setattr(gwmain, "pg_migrate", lambda dsn: 15, raising=False)
    return cfg


async def _noop_async(*_a, **_k):
    return None


def _start(cfg, monkeypatch, reason):
    from fastapi.testclient import TestClient
    from llm_gateway.main import build_app

    async def guard(dsn):
        return reason
    monkeypatch.setattr(store, "scheme_guard", guard)
    app = build_app(cfg)
    return app, TestClient(app)


def _wait(pred, seconds=5.0):
    t = time.time() + seconds
    while time.time() < t:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_scheme_refuses_to_start_without_the_trigger(guarded_app, monkeypatch):
    app, c = _start(guarded_app, monkeypatch, "trigger scheme_tokens_change_rev on scheme_tokens is disabled")
    with c:
        assert _wait(lambda: app.state.scheme_guard_error is not None)
        assert app.state.scheme_cache is None and app.state.scheme_enrolment is None
        h = c.get("/health").json()["scheme"]
        assert h["enabled"] and h["fresh"] is None and "disabled" in h["guard_error"]
        assert c.get("/portal/api/scheme").status_code == 503
        assert c.get("/v1/models", headers=hdr(sch.new_token())).status_code == 503


def test_scheme_starts_when_the_guard_passes(guarded_app, monkeypatch):
    app, c = _start(guarded_app, monkeypatch, None)
    with c:
        assert _wait(lambda: app.state.scheme_cache is not None)
        h = c.get("/health").json()["scheme"]
        assert h["enabled"] and h["guard_error"] is None and h["refusal_audit_failures"] == store.REFUSAL_AUDIT_FAILURES
