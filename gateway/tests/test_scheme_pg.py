"""Phase B slice B1: the scheme store (schema v9) against a throwaway loopback Postgres
(CI job test-postgres; refuses to run against anything else, like test_db.py).

  ENROL      one transaction: challenge consumed once (replay refused), bound to the
             session and the claimed name; invitation needed for a NEW account; the policy
             in force accepted (text hash checked); one active token per account, the old
             one revoked on replacement; closed / administratively suspended refused; a
             refusal changes nothing but retires the challenge, audited once (AD plan rev
             3.4; the C1-C3 cases are in test_scheme_ad_pg.py)
  REVISION   every verification-relevant change bumps scheme_revision; the cache sees it
  AUDIT      rows for every mutation, never a token, a hash or a code
  ELIGIBLE   outage runs never suspend; 14-day unknown suspends reversibly; eligible
             clears only the eligibility flag; ineligible suspends; nothing closes
  REVIEW     (7f2d5a1) policy activation serialised against enrolment; lock waits bounded;
             an operator revoke hits only the confirmed token; one consistent snapshot
"""
import asyncio
import json
import time

import pytest

from test_db import DSN, _psql

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")

TABLES = ("scheme_audit", "scheme_eligibility_checks", "scheme_challenges", "scheme_invitations",
          "scheme_aup_acceptances", "scheme_aup_versions", "scheme_tokens", "scheme_identities", "scheme_accounts",
          "scheme_identity_releases")
GUID = "6f1c2a3b-4d5e-4f60-8a71-92b3c4d5e6f7"
GUID2 = "11111111-2222-3333-4444-555555555555"


def sid_for(subject: str) -> str:
    """One SID per synthetic person: a SID belongs to one identity (AD follow-up item 5)."""
    if subject == GUID:
        return "S-1-5-21-1"
    import hashlib
    return f"S-1-5-21-{int(hashlib.sha256(subject.lower().encode()).hexdigest()[:8], 16)}"


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture(autouse=True)
def clean():
    from llm_gateway.db import migrate
    assert migrate(DSN) >= 9
    _psql("truncate " + ", ".join(TABLES) + " cascade")
    _psql("update scheme_revision set revision = 0 where id = 1")


@pytest.fixture
def aup():
    from llm_gateway.db import scheme as S
    h = _run(S.add_aup_version(DSN, "v1", "policy one", actor="t"))
    _run(S.activate_aup(DSN, "v1", actor="t"))
    return {"version": "v1", "sha256": h}


def _challenge(code="c" * 24, session="sess1", username="alice", purpose="register", ttl=600):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _run(S.create_challenge(DSN, code_hash=sch.token_hash(code), session_hash=session, username=username,
                            purpose=purpose, ttl_seconds=ttl, per_session_hour=50))
    return code


def _enrol(aup, code, *, session="sess1", username="alice", subject=GUID, invitations=True, expected=None,
           token=None, aup_sha=None):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    token = token or sch.new_token()
    out = _run(S.complete_enrolment(
        DSN, code_hash=sch.token_hash(code), session_hash=session, cluster="cluster1", attested_uid=5001,
        username=username, issuer="staff.main.example.edu", subject=subject, sid=sid_for(subject),
        aup_version=aup["version"], aup_sha256_=aup_sha or aup["sha256"], invitations_required=invitations,
        new_token_hash=sch.token_hash(token), new_token_prefix=sch.token_prefix(token), token_days=180,
        expected_account_id=expected))
    return out, token


def _refused(fn):
    from llm_gateway.db import scheme as S
    with pytest.raises(S.SchemeRefused) as e:
        fn()
    return e.value.reason


def test_schema_v9_tables_and_revision_seed():
    from llm_gateway.db import scheme as S
    names = {r[0] for r in _psql("select table_name from information_schema.tables where table_name like 'scheme_%%'")}
    assert set(TABLES) | {"scheme_revision"} <= names
    assert _run(S.read_revision(DSN)) == 0
    assert _psql("select version from schema_version where version = 9")


def test_enrolment_creates_account_and_token_once(aup):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    code = _challenge()
    out, tok = _enrol(aup, code)
    assert out["created"] and out["replaced"] == [] and out["expires_at"] > time.time() + 179 * 86400
    rows = _run(S.load_active_tokens(DSN))
    assert len(rows) == 1 and rows[0]["hash"] == sch.token_hash(tok) and rows[0]["username"] == "alice"
    assert _psql("select used_at is not null from scheme_invitations where username = 'alice'")[0][0]
    assert _psql("select count(*) from scheme_aup_acceptances")[0][0] == 1
    assert _psql("select subject, proof from scheme_identities")[0] == (GUID, "cluster-drop:cluster1")
    # replay of the same code
    assert _refused(lambda: _enrol(aup, code)) == "challenge_invalid"


def test_enrolment_refusals_change_nothing(aup):
    """A refusal rolls back every account, invitation and token change; the challenge is then
    retired with the reason (its proof file is used up anyway) and audited once, never with
    the code or its hash (AD plan rev 3.4, refusal auditing)."""
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    code = _challenge()
    assert _refused(lambda: _enrol(aup, code, session="other")) == "challenge_invalid"
    assert _psql("select consumed_at from scheme_challenges")[0][0] is None       # another session cannot retire it
    assert _refused(lambda: _enrol(aup, code)) == "not_invited"
    assert _refused(lambda: _enrol(aup, code)) == "challenge_invalid"             # retired: a new code is needed
    code2 = _challenge(code="j" * 24)
    assert _refused(lambda: _enrol(aup, code2, username="mallory")) == "challenge_name_mismatch"
    assert _psql("select count(*) from scheme_accounts")[0][0] == 0
    assert sorted(r[0] for r in _psql("select refusal_reason from scheme_challenges")) == [
        "challenge_name_mismatch", "not_invited"]
    _run(S.invite(DSN, "alice", actor="t"))
    assert _refused(lambda: _enrol(aup, _challenge(code="k" * 24), aup_sha="0" * 64)) == "aup_text_mismatch"
    assert _psql("select used_at from scheme_invitations where username = 'alice'")[0][0] is None
    rows = _psql("select detail::text from scheme_audit where action = 'enrolment.refuse' order by id")
    assert [json.loads(r[0])["reason"] for r in rows] == ["not_invited", "challenge_name_mismatch",
                                                          "aup_text_mismatch"]
    for c in (code, code2):
        assert all(c not in r[0] and sch.token_hash(c) not in r[0] for r in rows)
    out, _tok = _enrol(aup, _challenge(code="l" * 24))
    assert out["created"]


def test_expired_challenge_is_refused(aup):
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    code = _challenge()
    _psql("update scheme_challenges set expires_at = now() - interval '1 second'")
    assert _refused(lambda: _enrol(aup, code)) == "challenge_invalid"


def test_replacement_revokes_the_old_token_in_the_same_transaction(aup):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    first, tok1 = _enrol(aup, _challenge())
    # renamed in AD: same GUID, new name; no invitation needed for an existing account
    second, tok2 = _enrol(aup, _challenge(code="d" * 24, username="alice.tan"), username="alice.tan")
    assert not second["created"] and second["account_id"] == first["account_id"]
    assert second["replaced"] == [sch.token_prefix(tok1)]
    rows = _run(S.load_active_tokens(DSN))
    assert [r["hash"] for r in rows] == [sch.token_hash(tok2)] and rows[0]["username"] == "alice.tan"
    # the partial unique index holds even against a direct insert
    with pytest.raises(Exception):
        _psql("insert into scheme_tokens (hash, prefix, account_id, expires_at) values ('h', 'lgu_dupdupdu', %s, now())",
              (first["account_id"],))


def test_replace_purpose_needs_the_signed_in_account(aup):
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    _run(S.invite(DSN, "bob", actor="t"))
    a, _ = _enrol(aup, _challenge())
    b, _ = _enrol(aup, _challenge(code="e" * 24, username="bob"), username="bob", subject=GUID2)
    code = _challenge(code="f" * 24, purpose="replace")
    assert _refused(lambda: _enrol(aup, code, expected=b["account_id"])) == "account_mismatch"
    out, _ = _enrol(aup, _challenge(code="m" * 24, purpose="replace"), expected=a["account_id"])
    assert out["account_id"] == a["account_id"]
    code = _challenge(code="g" * 24, username="carol", purpose="replace")
    assert _refused(lambda: _enrol(aup, code, username="carol", subject="9" * 32)) == "no_account"


def test_closed_and_administratively_suspended_accounts_get_no_token(aup):
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    a, _ = _enrol(aup, _challenge())
    assert _run(S.set_suspension(DSN, a["account_id"], "administrative", "abuse", actor="t"))
    assert _refused(lambda: _enrol(aup, _challenge(code="h" * 24))) == "account_suspended"
    _run(S.set_suspension(DSN, a["account_id"], "administrative", None, actor="t"))
    assert _run(S.close_account(DSN, a["account_id"], actor="t", reason="left"))
    assert _run(S.load_active_tokens(DSN)) == []
    assert _refused(lambda: _enrol(aup, _challenge(code="i" * 24))) == "account_closed"


def test_revision_bumps_and_cache_follows(aup):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    from types import SimpleNamespace
    from fastapi import HTTPException
    settings = sch.parse_settings({"enabled": True, "clusters": {"cluster1": {"via": "admin", "drop_dir": "/d", "probe": "/p"}}})
    cache = sch.SchemeCache(settings, DSN)
    cfg = SimpleNamespace(groups={"scheme-users": SimpleNamespace(models=())}, default_group="gateway-admin")
    _run(S.invite(DSN, "alice", actor="t"))
    r0 = _run(S.read_revision(DSN))
    a, tok = _enrol(aup, _challenge())
    assert _run(S.read_revision(DSN)) > r0
    _run(cache.refresh())
    assert cache.verify(tok, cfg).account_id == a["account_id"]
    _run(S.set_suspension(DSN, a["account_id"], "eligibility", "gone", actor="t"))
    _run(cache.refresh())
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, cfg)
    assert e.value.status_code == 403
    _run(S.set_suspension(DSN, a["account_id"], "eligibility", None, actor="t"))
    _run(cache.refresh())
    assert cache.verify(tok, cfg).scheme
    assert _run(S.revoke_token(DSN, actor="t", reason="test", account_id=a["account_id"])) == sch.token_prefix(tok)
    _run(cache.refresh())
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, cfg)
    assert e.value.status_code == 401
    assert _run(S.revoke_token(DSN, actor="t", reason="again", account_id=a["account_id"])) is None
    # last-used bookkeeping does not bump the revision
    rev = _run(S.read_revision(DSN))
    _run(S.touch_tokens(DSN, [(sch.token_hash(tok), time.time())]))
    assert _run(S.read_revision(DSN)) == rev


def test_audit_never_holds_secrets(aup):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    code = _challenge()
    a, tok = _enrol(aup, code)
    _run(S.revoke_token(DSN, actor="t", reason="x", account_id=a["account_id"]))
    dump = json.dumps(_psql("select actor, action, account_id::text, token_prefix, detail::text from scheme_audit"))
    for secret in (tok, sch.token_hash(tok), code, sch.token_hash(code)):
        assert secret not in dump
    actions = [r[0] for r in _psql("select action from scheme_audit order by id")]
    assert actions == ["aup.add", "aup.activate", "invitation.create", "account.create", "token.revoke"]


def test_aup_versions_and_reaccept(aup):
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    a, _ = _enrol(aup, _challenge())
    assert _refused(lambda: _run(S.add_aup_version(DSN, "v1", "different text", actor="t"))) == \
        "aup_version_exists_with_other_text"
    h2 = _run(S.add_aup_version(DSN, "v2", "policy two", actor="t"))
    assert _run(S.activate_aup(DSN, "v2", actor="t")) == 1                    # re-acceptance is mandatory
    assert _run(S.active_aup(DSN))["version"] == "v2"
    assert _psql("select susp_aup from scheme_accounts")[0][0] == "policy v2 not yet accepted"
    assert _refused(lambda: _run(S.accept_aup(DSN, a["account_id"], "v1", aup["sha256"], actor="t"))) == "aup_not_in_force"
    _run(S.accept_aup(DSN, a["account_id"], "v2", h2, actor="t"))
    assert _psql("select susp_aup from scheme_accounts")[0][0] is None
    assert _refused(lambda: _run(S.activate_aup(DSN, "v1", actor="t"))) == "aup_version_retired"


def test_challenge_rate_limit_per_session():
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    for i in range(3):
        _run(S.create_challenge(DSN, code_hash=sch.token_hash(f"code{i}"), session_hash="s", username="a",
                                purpose="register", ttl_seconds=600, per_session_hour=3))
    assert _refused(lambda: _run(S.create_challenge(DSN, code_hash=sch.token_hash("code9"), session_hash="s",
                                                    username="a", purpose="register", ttl_seconds=600,
                                                    per_session_hour=3))) == "rate_limited"
    _run(S.create_challenge(DSN, code_hash=sch.token_hash("other"), session_hash="s2", username="a",
                            purpose="register", ttl_seconds=600, per_session_hour=3))


def test_invitations():
    from llm_gateway.db import scheme as S
    assert _run(S.invite(DSN, "alice", actor="t", note="pilot")) is True
    assert _run(S.invite(DSN, "alice", actor="t")) is False
    assert _run(S.revoke_invitation(DSN, "alice", actor="t")) is True
    assert _run(S.invite(DSN, "alice", actor="t")) is True                 # re-opened
    rows = _run(S.list_invitations(DSN))
    assert [(r["username"], r["revoked_at"]) for r in rows] == [("alice", None)]


def _accounts(aup, n):
    from llm_gateway.db import scheme as S
    ids = []
    for i in range(n):
        name = f"user{i}"
        _run(S.invite(DSN, name, actor="t"))
        out, _ = _enrol(aup, _challenge(code=chr(ord("a") + i) * 24, username=name), username=name,
                        subject=f"{i:032x}")
        ids.append(out["account_id"])
    return ids


def test_eligibility_outage_never_suspends_and_14_days_does(aup):
    from llm_gateway.db import scheme as S
    ids = _accounts(aup, 4)
    _psql("update scheme_accounts set unknown_since = now() - interval '20 days'")
    # outage: 3 of 4 unknown -> nobody suspended, however old the unknown
    res = _run(S.apply_eligibility_run(DSN, [{"account_id": a, "username": f"user{i}", "outcome": "unknown"}
                                             for i, a in enumerate(ids[:3])] +
                                       [{"account_id": ids[3], "username": "user3", "outcome": "eligible"}], actor="t"))
    assert res["outage"] and res["suspended"] == 0
    # not an outage: 1 of 4 unknown for 20 days -> suspended, reversibly
    res = _run(S.apply_eligibility_run(DSN, [{"account_id": ids[0], "username": "user0", "outcome": "unknown"}] +
                                       [{"account_id": a, "username": f"user{i+1}", "outcome": "eligible"}
                                        for i, a in enumerate(ids[1:])], actor="t"))
    assert not res["outage"] and res["suspended"] == 1
    assert _psql("select susp_eligibility from scheme_accounts where account_id = %s", (ids[0],))[0][0] == \
        "eligibility unverifiable"
    # ineligible suspends; eligible restores ONLY the eligibility flag
    _run(S.set_suspension(DSN, ids[0], "administrative", "separate reason", actor="t"))
    res = _run(S.apply_eligibility_run(DSN, [{"account_id": ids[0], "username": "user0", "outcome": "eligible"},
                                             {"account_id": ids[1], "username": "user1", "outcome": "ineligible",
                                              "detail": "account disabled"},
                                             {"account_id": ids[2], "username": "user2", "outcome": "eligible"},
                                             {"account_id": ids[3], "username": "user3", "outcome": "eligible"}],
                                       actor="t"))
    assert res["restored"] == 1 and res["suspended"] == 1
    row0 = _psql("select susp_eligibility, susp_administrative, unknown_since from scheme_accounts where account_id = %s",
                 (ids[0],))[0]
    assert row0 == (None, "separate reason", None)
    assert _psql("select susp_eligibility from scheme_accounts where account_id = %s", (ids[1],))[0][0] == "account disabled"
    assert _psql("select count(*) from scheme_accounts where closed_at is not null")[0][0] == 0   # never closes
    # a recent unknown (under 14 days) does not suspend
    _psql("update scheme_accounts set unknown_since = now() - interval '3 days', susp_eligibility = null "
          "where account_id = %s", (ids[2],))
    res = _run(S.apply_eligibility_run(DSN, [{"account_id": ids[2], "username": "user2", "outcome": "unknown"},
                                             {"account_id": ids[3], "username": "user3", "outcome": "eligible"},
                                             {"account_id": ids[0], "username": "user0", "outcome": "eligible"}],
                                       actor="t"))
    assert res["suspended"] == 0
    assert len(_run(S.accounts_for_recheck(DSN))) == 4


def test_account_view_shows_metadata_never_the_hash(aup):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    a, tok = _enrol(aup, _challenge())
    v = _run(S.account_view(DSN, a["account_id"]))
    assert v["username"] == "alice" and v["token"]["prefix"] == sch.token_prefix(tok)
    assert v["aup_acceptances"][0]["version"] == "v1" and v["eligibility"][0]["outcome"] == "eligible"
    assert sch.token_hash(tok) not in json.dumps(v) and tok not in json.dumps(v)
    assert _run(S.account_view(DSN, "00000000-0000-0000-0000-000000000000")) is None


# ------------------------------------------------------------------ review of 7f2d5a1
def _hold(sql, params=()):
    """A second connection holding a lock inside an open transaction until released."""
    import psycopg
    con = psycopg.connect(DSN)                      # not autocommit: the lock is held until commit
    con.execute(sql, params)
    return con


def test_policy_activation_waits_for_an_enrolment_in_flight(aup):
    """Finding 2: enrolment accepted v1 and is about to commit (held at the revision bump);
    v2 is activated meanwhile. The activation must see the new account and suspend it --
    no usable token with only v1 accepted."""
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    h2 = _run(S.add_aup_version(DSN, "v2", "policy two", actor="t"))
    code = _challenge()

    async def go():
        holder = _hold("select revision from scheme_revision where id = 1 for update")
        try:
            from llm_gateway import scheme as sch
            tok = sch.new_token()
            enrol = asyncio.ensure_future(S.complete_enrolment(
                DSN, code_hash=sch.token_hash(code), session_hash="sess1", cluster="cluster1", attested_uid=5001,
                username="alice", issuer="staff.main.example.edu", subject=GUID, sid=None,
                aup_version="v1", aup_sha256_=aup["sha256"], invitations_required=True,
                new_token_hash=sch.token_hash(tok), new_token_prefix=sch.token_prefix(tok), token_days=180))
            await asyncio.sleep(0.5)                 # enrolment: v1 accepted, blocked at the bump
            act = asyncio.ensure_future(S.activate_aup(DSN, "v2", actor="t"))
            await asyncio.sleep(0.5)
            assert not enrol.done() and not act.done()
        finally:
            holder.commit()
            holder.close()
        out = await enrol
        n = await act
        return out, n
    loop = asyncio.new_event_loop()
    out, n = loop.run_until_complete(go())
    loop.close()
    assert out["created"] and n == 1
    rows = _run(S.load_active_tokens(DSN))
    assert rows[0]["susp_aup"] == "policy v2 not yet accepted"          # the token is not usable
    _run(S.accept_aup(DSN, out["account_id"], "v2", h2, actor="t"))
    assert _run(S.load_active_tokens(DSN))[0]["susp_aup"] is None


def test_enrolment_after_activation_must_accept_the_new_version(aup):
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    _run(S.add_aup_version(DSN, "v2", "policy two", actor="t"))
    _run(S.activate_aup(DSN, "v2", actor="t"))
    assert _refused(lambda: _enrol(aup, _challenge())) == "aup_not_in_force"     # v1 accepted, v2 in force


def test_lock_waits_are_bounded(aup):
    """Finding 3: a challenge insert stuck behind a lock fails within the lock timeout,
    rolled back, instead of waiting for ever."""
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    holder = _hold("select pg_advisory_xact_lock(hashtextextended(%s, 9))", ("sess-locked",))
    try:
        t0 = time.monotonic()
        with pytest.raises(S.SchemeStoreError) as e:
            _run(S.create_challenge(DSN, code_hash=sch.token_hash("x" * 24), session_hash="sess-locked",
                                    username="alice", purpose="register", ttl_seconds=600, per_session_hour=5))
        assert time.monotonic() - t0 < S.LOCK_TIMEOUT_MS / 1000 + 3 and "lock" in str(e.value).lower()
    finally:
        holder.commit()
        holder.close()
    assert _psql("select count(*) from scheme_challenges")[0][0] == 0            # rolled back
    t0 = time.monotonic()
    holder = _hold("lock table scheme_aup_versions in access exclusive mode")
    try:
        with pytest.raises(S.SchemeStoreError):
            _run(S.active_aup(DSN))
        assert time.monotonic() - t0 < S.LOCK_TIMEOUT_MS / 1000 + 3
    finally:
        holder.rollback()
        holder.close()


def test_revoke_by_confirmed_prefix_spares_a_replacement(aup):
    """Finding 4 (store side): the confirmed prefix was replaced meanwhile -> nothing revoked."""
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    a, tok1 = _enrol(aup, _challenge())
    _b, tok2 = _enrol(aup, _challenge(code="d" * 24))                               # replaced
    assert _run(S.revoke_token(DSN, actor="t", reason="x", account_id=a["account_id"],
                               prefix=sch.token_prefix(tok1))) is None
    assert [r["prefix"] for r in _run(S.load_active_tokens(DSN))] == [sch.token_prefix(tok2)]


def test_cli_revoke_does_not_revoke_a_token_replaced_during_confirmation(aup, monkeypatch, capsys, tmp_path):
    """Finding 4 (CLI): the person replaces their token between the operator's two
    confirmations; the CLI must not revoke the replacement."""
    from llm_gateway import admin
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    _enrol(aup, _challenge())
    replacement = {}
    answers = iter(["yes", "CONFIRM"])

    def fake_input(prompt):
        ans = next(answers)
        if ans == "yes":                             # the person re-enrols right now
            _out, tok = _enrol(aup, _challenge(code="e" * 24))
            replacement["prefix"] = sch.token_prefix(tok)
        return ans
    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setenv("LLMGW_PG_DSN", DSN)
    rc = admin.main(["--tokens-file", str(tmp_path / "tokens.json"), "scheme", "revoke", "alice"])
    assert rc == 3 and "NOT revoked" in capsys.readouterr().out
    assert [r["prefix"] for r in _run(S.load_active_tokens(DSN))] == [replacement["prefix"]]


def test_snapshot_is_consistent(aup):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _run(S.invite(DSN, "alice", actor="t"))
    _a, tok = _enrol(aup, _challenge())
    rev, rows = _run(S.load_snapshot(DSN))
    assert rev == _run(S.read_revision(DSN)) and [r["hash"] for r in rows] == [sch.token_hash(tok)]
