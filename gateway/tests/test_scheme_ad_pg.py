"""AD integration C1-C3 (AD plan 2026-10-30 rev 3.4, schema v15) against the throwaway loopback
Postgres (CI job test-postgres; refuses anything else, like test_db.py). Store-level "two
gateways" are two independent connections; interleavings are forced with blocker connections
(an advisory lock, a row lock, an open token transaction), never with sleeps or clocks.

  C1         the concurrency matrix (a)-(g): new account (invitations on and off) and existing
             account; one outcome under the per-identity lock; refused 'changed_since_start'
             with the challenge retired and audited; no orphan account, no half-used
             invitation, exactly one active token
  C2         the seven identity cases through Enrolment.verify(); the nightly identity status
             (complete / incomplete / sid_conflict) kept apart from eligibility, also over
             more than 14 days of simulated time; a proof-backed enrolment fills a NULL SID
  C3         the scheme_tokens trigger for any writer (old gateway, old CLI, bulk, rolled
             back, metadata only); scheme_guard; a mixed old/new writer deadlock ends in one
             bounded abort with no partial mutation
  MIGRATION  v14 -> v15 with existing rows (backfill, NULL-revision challenge refused, old
             writer after migration caught); idempotent; two concurrent migrate() runs;
             lock_timeout honoured, all or nothing
  REFUSAL    retirement + audit in one explicit transaction; injected failure leaves the
             challenge pending and a retry is refused again; two concurrent verifications of
             one challenge give one outcome and no 500

AD follow-ups (envelope AD-20261102-02):
  ITEM 1     every lock wait of a schema run is bounded (start-up migrate and the mirror
             writer), all or nothing, the advisory lock released, the connection's own settings
             back for what runs next; start-up goes on and the scheme stays guarded
  ITEM 5     a SID belongs to one AD identity of the issuer (closed accounts included): a new
             account or a NULL-SID fill with a held SID is refused 'sid_in_use' (the person is
             told 'identity_conflict'), alerted and audited; normalised; per issuer; two
             registrations with one SID, and a registration racing a resolution, give one winner
  ITEM 9     the delete trigger (revision, stale challenges, cache, multi-row, rollback); a
             pre-release v15 store without it fails closed and re-running migrate() does not add it
  ITEM 10    operator resolution: compare-and-set, no flag-only form, never merges, releases only
             a closed account's SID, audited with its revision; earlier challenges are refused
             across a GUID change, including a proof obtained before the re-key
"""
import asyncio
import hashlib
import json
import logging
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

from test_db import DSN, _psql
from test_scheme_pg import GUID, GUID2, aup, clean, sid_for  # noqa: F401 (fixtures: truncate before each test)
from test_rbac import test_env  # noqa: F401 (fixture of guarded_app)
from test_scheme_ad import _wait, guarded_app, hdr  # noqa: F401 (fixture: the real start-up path)

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")

ISSUER = "staff.main.example.edu"
SID, SID_B = "S-1-5-21-1", "S-1-5-21-2"
GUID3 = "33333333-4444-5555-6666-777777777777"
WAITING = ("select count(*) from pg_stat_activity where application_name = 'llm-gateway:scheme' "
           "and wait_event_type = 'Lock' and datname = current_database()")
_seq = iter(range(10 ** 6))


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def _code() -> str:
    return f"c{next(_seq):023d}"                  # 24 alphanumerics, unique per run


async def _challenge_a(*, session="s1", username="alice", purpose="register", dsn=None) -> str:
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    code = _code()
    await S.create_challenge(dsn or DSN, code_hash=sch.token_hash(code), session_hash=session, username=username,
                             purpose=purpose, ttl_seconds=600, per_session_hour=500)
    return code


def _challenge(**kw) -> str:
    return _run(_challenge_a(**kw))


async def _enrol_a(aup, code, *, session="s1", username="alice", subject=GUID, sid=..., invitations=True,
                   expected=None, dsn=None, issuer=ISSUER):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    sid = sid_for(subject) if sid is ... else sid
    token = sch.new_token()
    out = await S.complete_enrolment(
        dsn or DSN, code_hash=sch.token_hash(code), session_hash=session, cluster="cluster1", attested_uid=5001,
        username=username, issuer=issuer, subject=subject, sid=sid, aup_version=aup["version"],
        aup_sha256_=aup["sha256"], invitations_required=invitations, new_token_hash=sch.token_hash(token),
        new_token_prefix=sch.token_prefix(token), token_days=180, expected_account_id=expected)
    return out, token


def _enrol(aup, code, **kw):
    return _run(_enrol_a(aup, code, **kw))


def _refused(fn):
    from llm_gateway.db import scheme as S
    with pytest.raises(S.SchemeRefused) as e:
        fn()
    return e.value.reason


def _invite(*names):
    from llm_gateway.db import scheme as S
    for n in names:
        _run(S.invite(DSN, n, actor="t"))


def _rev() -> int:
    return _psql("select revision from scheme_revision where id = 1")[0][0]


def _last(account_id):
    return _psql("select last_token_change_revision from scheme_accounts where account_id = %s", (account_id,))[0][0]


def _retired(code):
    from llm_gateway import scheme as sch
    return _psql("select consumed_at is not null, refusal_reason from scheme_challenges where code_hash = %s",
                 (sch.token_hash(code),))[0]


def _refusal_audits(reason=None):
    rows = [json.loads(r[0]) for r in _psql("select detail::text from scheme_audit where action = 'enrolment.refuse' "
                                             "order by id")]
    return [r for r in rows if reason is None or r["reason"] == reason]


def _invariants(*, accounts, active_tokens):
    """No orphan account, no half-used invitation, the expected number of active tokens."""
    assert _psql("select count(*) from scheme_accounts")[0][0] == accounts
    assert _psql("select count(*) from scheme_accounts a where not exists "
                 "(select 1 from scheme_identities i where i.account_id = a.account_id)")[0][0] == 0
    assert _psql("select count(*) from scheme_invitations v where v.used_at is not null and not exists "
                 "(select 1 from scheme_accounts a where a.username = v.username)")[0][0] == 0
    assert _psql("select count(*) from scheme_tokens where revoked_at is null")[0][0] == active_tokens
    assert _psql("select count(*) from (select account_id from scheme_tokens where revoked_at is null "
                 "group by 1 having count(*) > 1) x")[0][0] == 0


async def _until(sql, pred, seconds=5.0):
    import psycopg
    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as c:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            cur = await c.execute(sql)
            if pred((await cur.fetchone())[0]):
                return
            await asyncio.sleep(0.02)
    raise AssertionError(f"not reached within {seconds} s: {sql}")


async def _blocker():
    import psycopg
    return await psycopg.AsyncConnection.connect(DSN, autocommit=False)


def _identity_key(subject=GUID):
    return f"llmgw:scheme:identity:ad:{ISSUER}:{subject}"


async def _race(aup, codes, **kw):
    """Both enrolments start, then wait on the identity lock a blocker holds; released
    together, they run strictly one after the other under that lock."""
    b = await _blocker()
    await b.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", (_identity_key(),))
    tasks = [asyncio.create_task(_enrol_a(aup, c, session=f"s-{c}", **kw)) for c in codes]
    await _until(WAITING, lambda n: n == len(codes))
    await b.rollback()
    await b.close()
    return await asyncio.gather(*tasks, return_exceptions=True)


def _outcomes(results):
    from llm_gateway.db import scheme as S
    ok = [r for r in results if isinstance(r, tuple)]
    refused = [r.reason for r in results if isinstance(r, S.SchemeRefused)]
    other = [r for r in results if not isinstance(r, (tuple, S.SchemeRefused))]
    assert other == [], other                    # never a store error or anything else (no 500)
    return ok, refused


# ------------------------------------------------------------------ C1 concurrency matrix
@pytest.mark.parametrize("invitations", [True, False])
def test_c1_a_two_first_registrations_in_flight_one_wins(aup, invitations):
    _invite("alice")
    codes = []
    for _ in range(2):
        c = _code()
        codes.append(c)
        _run(_mk(c, f"s-{c}"))
    ok, refused = _outcomes(_run(_race(aup, codes, invitations=invitations)))
    assert len(ok) == 1 and ok[0][0]["created"] and refused == ["changed_since_start"]
    _invariants(accounts=1, active_tokens=1)
    loser = [c for c in codes if _retired(c)[1] is not None]
    assert len(loser) == 1 and _retired(loser[0]) == (True, "changed_since_start")
    assert len(_refusal_audits("changed_since_start")) == 1


async def _mk(code, session, username="alice", purpose="register"):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    await S.create_challenge(DSN, code_hash=sch.token_hash(code), session_hash=session, username=username,
                             purpose=purpose, ttl_seconds=600, per_session_hour=500)


@pytest.mark.parametrize("invitations", [True, False])
def test_c1_b_lookup_after_the_first_commit_is_refused_not_misreported(aup, invitations):
    _invite("alice")
    first, second = _challenge(), _challenge(session="s2")
    out, _ = _enrol(aup, first, invitations=invitations)
    assert out["created"]
    # not 'not_invited' (the invitation is used) and not a store error: the account changed
    assert _refused(lambda: _enrol(aup, second, session="s2", invitations=invitations)) == "changed_since_start"
    _invariants(accounts=1, active_tokens=1)
    assert _retired(second) == (True, "changed_since_start")


def test_c1_c_two_replacements_one_wins(aup):
    _invite("alice")
    first, _ = _enrol(aup, _challenge())
    codes = []
    for _ in range(2):
        c = _code()
        codes.append(c)
        _run(_mk(c, f"s-{c}", purpose="replace"))
    ok, refused = _outcomes(_run(_race(aup, codes, expected=first["account_id"])))
    assert len(ok) == 1 and not ok[0][0]["created"] and refused == ["changed_since_start"]
    _invariants(accounts=1, active_tokens=1)
    from llm_gateway import scheme as sch
    assert _psql("select prefix from scheme_tokens where revoked_at is null")[0][0] == sch.token_prefix(ok[0][1])


def test_c1_d_token_change_started_before_the_challenge_and_committed_after(aup):
    """Timestamps would call this change older than the challenge (now() is the transaction
    start); the revision says it committed after the challenge saw the store."""
    _invite("alice")
    first, _ = _enrol(aup, _challenge())

    async def scenario():
        t = await _blocker()
        await t.execute("update scheme_tokens set revoked_at = now(), revoked_reason = 'old writer' "
                        "where account_id = %s and revoked_at is null", (first["account_id"],))
        code = await _challenge_a()               # recorded while the change is open
        await t.commit()
        await t.close()
        return code
    code = _run(scenario())
    from llm_gateway import scheme as sch
    ts = _psql("select (select max(revoked_at) from scheme_tokens) < (select created_at from scheme_challenges "
               "where code_hash = %s)", (sch.token_hash(code),))[0][0]
    assert ts is True                             # the clock would have said "older"
    assert _refused(lambda: _enrol(aup, code)) == "changed_since_start"
    out, _ = _enrol(aup, _challenge())            # a fresh challenge after it
    assert out["account_id"] == first["account_id"]
    _invariants(accounts=1, active_tokens=1)


def test_c1_d_enrolment_waits_for_an_open_token_change_then_sees_it(aup):
    """Bump before check: an open change holding the revision row commits first."""
    _invite("alice")
    first, _ = _enrol(aup, _challenge())
    code = _challenge()

    async def scenario():
        t = await _blocker()
        await t.execute("update scheme_tokens set revoked_at = now(), revoked_reason = 'old writer' "
                        "where account_id = %s and revoked_at is null", (first["account_id"],))
        e = asyncio.create_task(_enrol_a(aup, code))
        await _until(WAITING, lambda n: n == 1)
        # blocked at its bump: it holds the tuple lock on the revision row while it waits
        await _until("select count(*) from pg_locks l join pg_stat_activity a using (pid) "
                     "where a.application_name = 'llm-gateway:scheme' and a.datname = current_database() "
                     "and l.locktype = 'tuple' "
                     "and l.relation = 'scheme_revision'::regclass", lambda n: n == 1)
        await t.commit()
        await t.close()
        return await asyncio.gather(e, return_exceptions=True)
    ok, refused = _outcomes(_run(scenario()))
    assert ok == [] and refused == ["changed_since_start"]
    _invariants(accounts=1, active_tokens=0)


def test_c1_e_equal_timestamps_do_not_decide(aup):
    _invite("alice")
    first, _ = _enrol(aup, _challenge())
    stale = _challenge()
    _enrol(aup, _challenge(session="s2"), session="s2")       # a newer token after `stale` started
    fresh = _challenge(session="s3")
    _psql("update scheme_challenges set created_at = '2026-11-02 12:00:00+08'")
    _psql("update scheme_tokens set created_at = '2026-11-02 12:00:00+08'")
    assert _refused(lambda: _enrol(aup, stale)) == "changed_since_start"
    out, _ = _enrol(aup, fresh, session="s3")
    assert out["account_id"] == first["account_id"]
    _invariants(accounts=1, active_tokens=1)


def test_c1_f_revoke_then_resume(aup):
    from llm_gateway.db import scheme as S
    _invite("alice")
    first, _ = _enrol(aup, _challenge())
    a = _challenge()                                          # A starts
    _enrol(aup, _challenge(session="s2"), session="s2")       # B issues a newer token
    assert _run(S.revoke_token(DSN, actor="t", reason="lost", account_id=first["account_id"]))
    assert _psql("select count(*) from scheme_tokens where revoked_at is null")[0][0] == 0
    assert _refused(lambda: _enrol(aup, a)) == "changed_since_start"   # the revocation hides nothing
    # a revocation alone also invalidates an older challenge (owner decision 2026-11-02)
    c = _challenge()
    _enrol(aup, _challenge(session="s4"), session="s4")
    old = _challenge(session="s5")
    assert _run(S.revoke_token(DSN, actor="t", reason="operator", account_id=first["account_id"]))
    assert _refused(lambda: _enrol(aup, old, session="s5")) == "changed_since_start"
    assert _refused(lambda: _enrol(aup, c)) == "changed_since_start"
    out, _ = _enrol(aup, _challenge(session="s6"), session="s6")     # fresh after the revocation
    assert out["account_id"] == first["account_id"]
    _invariants(accounts=1, active_tokens=1)


def test_c1_g_unrelated_accounts_never_make_a_challenge_stale(aup):
    from llm_gateway.db import scheme as S
    _invite("alice", "bob")
    first, _ = _enrol(aup, _challenge())
    a = _challenge()
    bob, _ = _enrol(aup, _challenge(session="sb", username="bob"), session="sb", username="bob", subject=GUID2)
    assert _run(S.revoke_token(DSN, actor="t", reason="test", account_id=bob["account_id"]))
    from llm_gateway import scheme as sch
    started = _psql("select revision_at_start from scheme_challenges where code_hash = %s", (sch.token_hash(a),))[0][0]
    assert _last(bob["account_id"]) > started                  # the global revision moved on during A
    out, _ = _enrol(aup, a)
    assert out["account_id"] == first["account_id"]
    _invariants(accounts=2, active_tokens=1)


def test_c1_null_revision_fails_closed(aup, caplog):
    _invite("alice")
    first, _ = _enrol(aup, _challenge())
    c = _challenge()
    _psql("update scheme_accounts set last_token_change_revision = null")
    caplog.set_level(logging.WARNING, logger="llm_gateway.db.scheme")
    assert _refused(lambda: _enrol(aup, c)) == "changed_since_start"
    assert any("ALERT" in r.getMessage() and "token-change revision" in r.getMessage() for r in caplog.records)
    c2 = _challenge()
    _psql("update scheme_challenges set revision_at_start = null where consumed_at is null")
    assert _refused(lambda: _enrol(aup, c2)) == "changed_since_start"


# ------------------------------------------------------------------ C2 at enrolment, through verify()
class Head:
    def __init__(self, answers=None, proof=None, down=False):
        self.answers, self.proof, self.down = answers or {}, proof, down

    async def check_proof(self, code):
        return self.proof or {"found": False}

    async def eligibility(self, name):
        if self.down:
            return {"name": name, "outcome": "unknown", "detail": "ssh: synthetic head down"}
        return dict(self.answers.get(name) or {"name": name, "outcome": "ineligible", "detail": "no such account"})


def _el(name="alice", guid=GUID, sid=..., outcome="eligible", **kw):
    if sid is ...:
        sid = sid_for(guid) if guid else SID
    d = {"name": name, "outcome": outcome, "uid": 5001, **kw}
    if guid:
        d["guid"] = guid
    if sid:
        d["sid"] = sid
    return d


def _proof(**kw):
    return {"found": True, "ok": True, "owner": "alice", "uid": 5001, "eligibility": _el(**kw)}


def _verify(aup, cluster1, cluster2, code=None, username="alice"):
    from llm_gateway import enrolment as enr
    from llm_gateway import scheme as sch
    settings = sch.parse_settings({"enabled": True, "clusters": {
        "cluster1": {"via": "admin", "drop_dir": "/scratch/x/llmgw-enrol", "probe": "/home/x/llmgw-scheme-probe"},
        "cluster2": {"via": "admin", "drop_dir": "/scratch/y/llmgw-enrol", "probe": "/home/y/llmgw-scheme-probe"}}})
    e = enr.Enrolment(SimpleNamespace(scheme=settings), DSN, {"cluster1": cluster1, "cluster2": cluster2})
    code = code or _challenge(username=username)
    return code, _run(e.verify(session_hash="s1", code=code, aup_version=aup["version"], aup_sha256=aup["sha256"]))


def _verify_refused(aup, cluster1, cluster2, **kw):
    from llm_gateway import enrolment as enr
    with pytest.raises(enr.EnrolmentRefused) as ex:
        _verify(aup, cluster1, cluster2, **kw)
    return ex.value


@pytest.mark.parametrize("other", [_el(guid=GUID2), _el(sid=SID_B)], ids=["guid-a-vs-b", "same-guid-other-sid"])
def test_c2_1_2_identity_conflict_is_refused_audited_and_retired(aup, other):
    _invite("alice")
    e = _verify_refused(aup, Head(proof=_proof()), Head({"alice": other}))
    assert e.reason == "identity_conflict" and e.status == 409
    _invariants(accounts=0, active_tokens=0)
    assert _psql("select used_at from scheme_invitations")[0][0] is None
    assert _psql("select count(*) from scheme_challenges where refusal_reason = 'identity_conflict' "
                 "and consumed_at is not null")[0][0] == 1
    (a,) = _refusal_audits("identity_conflict")
    assert a["username"] == "alice" and a["cluster"] == "cluster1"


def test_c2_3_eligible_head_without_its_sid_is_unknown(aup):
    _invite("alice")
    e = _verify_refused(aup, Head(proof=_proof(sid=None)), Head(down=True))
    assert e.reason == "eligibility_unknown" and e.status == 503
    _invariants(accounts=0, active_tokens=0)


def test_c2_4_non_establishing_head_without_a_sid_is_issued_and_recorded(aup):
    _invite("alice")
    _code_, out = _verify(aup, Head(proof=_proof()), Head({"alice": _el(sid=None)}))
    assert out["created"]
    detail = json.loads(_psql("select detail::text from scheme_audit where action = 'account.create'")[0][0])
    assert detail["identity_notes"] == ["cluster2: no SID reported"] and detail["identity_status"] == "complete"
    assert _psql("select sid, identity_status from scheme_identities")[0] == (SID, "complete")


def test_c2_5_other_head_unreachable_does_not_block_a_complete_identity(aup):
    _invite("alice")
    _code_, out = _verify(aup, Head(proof=_proof()), Head(down=True))
    assert out["created"]
    _invariants(accounts=1, active_tokens=1)


def test_c2_6_existing_account_reported_sid_differs_refused_alerted_unchanged(aup, caplog):
    _invite("alice")
    _verify(aup, Head(proof=_proof()), Head({"alice": _el()}))
    caplog.set_level(logging.WARNING, logger="llm_gateway.db.scheme")
    e = _verify_refused(aup, Head(proof=_proof(sid=SID_B)), Head({"alice": _el(sid=SID_B)}))
    assert e.reason == "sid_mismatch" and e.status == 403
    assert _psql("select sid from scheme_identities")[0][0] == SID                  # never overwritten
    assert any("ALERT" in r.getMessage() and "SID" in r.getMessage() for r in caplog.records)
    assert len(_refusal_audits("sid_mismatch")) == 1
    _invariants(accounts=1, active_tokens=1)


def test_c2_7_the_same_cases_in_the_nightly_run_never_make_anyone_ineligible(aup):
    from llm_gateway import enrolment as enr
    from llm_gateway.db import scheme as S
    _invite("alice", "bob", "carol", "dave")
    for name, guid in (("alice", GUID), ("bob", GUID2), ("carol", GUID3), ("dave", "44444444-0000-0000-0000-000000000004")):
        _enrol(aup, _challenge(session=f"s-{name}", username=name), session=f"s-{name}", username=name, subject=guid)
    cluster1 = Head({"alice": _el(), "bob": _el("bob", GUID2), "carol": _el("carol", GUID3, sid=None),
                 "dave": _el("dave", "44444444-0000-0000-0000-000000000004")})
    cluster2 = Head({"alice": _el(guid=GUID3),                                    # (1) GUID conflict
                    "bob": _el("bob", GUID2, sid=SID_B),                         # (2) SID conflict
                    "carol": _el("carol", GUID3),                                # (3)/(4) one head without a SID
                    "dave": {"name": "dave", "outcome": "unknown"}})             # (5) one head down
    res = _run(enr.recheck_all(None, DSN, {"cluster1": cluster1, "cluster2": cluster2}, actor="t"))
    assert res["suspended"] == 0
    assert _psql("select count(*) from scheme_accounts where susp_eligibility is not null")[0][0] == 0
    outcomes = dict(_psql("select username, outcome from scheme_eligibility_checks where detail <> 'enrolment'"))
    assert outcomes["alice"] == "unknown" and "ineligible" not in outcomes.values()
    st = dict(_psql("select a.username, i.identity_status from scheme_identities i join scheme_accounts a "
                    "using (account_id)"))
    assert st == {"alice": "complete", "bob": "sid_conflict", "carol": "complete", "dave": "complete"}
    assert _run(S.accounts_for_recheck(DSN))[0]["sid"] is not None


# ------------------------------------------------------------------ C2 nightly identity status
def _nightly(heads):
    from llm_gateway import enrolment as enr
    return _run(enr.recheck_all(None, DSN, heads, actor="t"))


def test_nightly_identity_status_is_apart_from_eligibility(aup, caplog):
    _invite("alice", "bob", "carol", "dave")
    for name, guid in (("alice", GUID), ("bob", GUID2), ("carol", GUID3), ("dave", "44444444-0000-0000-0000-000000000004")):
        _enrol(aup, _challenge(session=f"s-{name}", username=name), session=f"s-{name}", username=name, subject=guid)
    _psql("update scheme_identities set sid = null where subject = %s", (GUID2,))   # bob: enrolled before SIDs
    before = _rev()
    caplog.set_level(logging.WARNING)
    heads = {"cluster1": Head({"alice": _el(sid=SID_B), "bob": _el("bob", GUID2), "carol": _el("carol", GUID3),
                           "dave": _el("dave", "44444444-0000-0000-0000-000000000004")}),
             "cluster2": Head({"alice": _el(sid=SID_B), "bob": _el("bob", GUID2), "carol": _el("carol", GUID3, sid=SID_B),
                              "dave": _el("dave", "44444444-0000-0000-0000-000000000004")})}
    res = _nightly(heads)
    st = {r[0]: r[1:] for r in _psql("select a.username, i.identity_status, i.sid, a.susp_eligibility "
                                     "from scheme_identities i join scheme_accounts a using (account_id)")}
    assert st["alice"] == ("sid_conflict", SID, None)          # same GUID, a new SID on both heads
    assert st["bob"] == ("incomplete", None, None)             # never filled by the re-check
    assert st["carol"] == ("sid_conflict", sid_for(GUID3), None)   # heads disagree, one matching the stored SID
    assert st["dave"] == ("complete", sid_for("44444444-0000-0000-0000-000000000004"), None)
    assert res["identity"] == {"changed": 3, "sid_conflict": 2} and res["sid_conflict"] == 2
    assert _rev() == before                                    # verification unchanged: no bump
    assert sum("ALERT identity sid_conflict" in r.getMessage() for r in caplog.records) >= 2
    actions = [r[0] for r in _psql("select action from scheme_audit where action = 'identity.status'")]
    assert len(actions) == 3
    # a second run changes nothing and audits nothing new
    _nightly(heads)
    assert _psql("select count(*) from scheme_audit where action = 'identity.status'")[0][0] == 3


def test_nightly_over_14_days_identity_never_suspends_eligibility_still_does(aup):
    names = ["alice", "bob", "carol", "dave", "eve", "frank"]
    guids = {n: f"{i:08d}-0000-0000-0000-{i:012d}" for i, n in enumerate(names, 1)}
    _invite(*names)
    for n in names:
        _enrol(aup, _challenge(session=f"s-{n}", username=n), session=f"s-{n}", username=n, subject=guids[n])
    _psql("update scheme_identities set sid = null where subject = %s", (guids["bob"],))
    ans = {"alice": _el("alice", guids["alice"], sid=SID_B),            # sid_conflict
           "bob": _el("bob", guids["bob"]),                             # incomplete (stored NULL)
           "carol": _el("carol", guids["carol"], outcome="ineligible", detail="account disabled"),
           "dave": {"name": "dave", "outcome": "unknown", "detail": "lookup failed"},
           "eve": _el("eve", guids["eve"]), "frank": _el("frank", guids["frank"])}
    heads = {"cluster1": Head(ans), "cluster2": Head(ans)}
    for day in range(0, 16, 5):                                          # 0, 5, 10, 15 days
        _psql("update scheme_accounts set unknown_since = now() - make_interval(days => %s) "
              "where username = 'dave' and unknown_since is not null", (day,))
        _psql("update scheme_identities set identity_status_at = now() - make_interval(days => %s) "
              "where identity_status in ('incomplete', 'sid_conflict')", (day,))
        _nightly(heads)
    susp = dict(_psql("select username, susp_eligibility from scheme_accounts"))
    st = dict(_psql("select a.username, i.identity_status from scheme_identities i join scheme_accounts a "
                    "using (account_id)"))
    assert susp["alice"] is None and susp["bob"] is None                  # identity status never suspends
    assert st["alice"] == "sid_conflict" and st["bob"] == "incomplete"
    assert susp["carol"] == "account disabled"                           # genuinely ineligible: as today
    assert susp["dave"] == "eligibility unverifiable"                    # genuine 14-day unknown: as today
    assert susp["eve"] is None and susp["frank"] is None


def test_proof_backed_enrolment_fills_a_null_sid_once_and_never_clears_a_conflict(aup):
    _invite("alice", "bob")
    _enrol(aup, _challenge())
    bob, _ = _enrol(aup, _challenge(session="sb", username="bob"), session="sb", username="bob", subject=GUID2)
    _psql("update scheme_identities set sid = null, identity_status = 'incomplete' where subject = %s", (GUID2,))
    out, _ = _enrol(aup, _challenge(session="sb", username="bob"), session="sb", username="bob", subject=GUID2,
                    sid=SID_B)
    assert _psql("select sid, identity_status from scheme_identities where subject = %s", (GUID2,))[0] == \
        (SID_B, "complete")
    d = json.loads(_psql("select detail::text from scheme_audit where action = 'token.replace' "
                         "and account_id = %s", (bob["account_id"],))[0][0])
    assert d["sid"] == "filled"
    # an operator-only state: a proof with the stored SID does not clear it
    _psql("update scheme_identities set identity_status = 'sid_conflict' where subject = %s", (GUID,))
    _enrol(aup, _challenge())
    assert _psql("select sid, identity_status from scheme_identities where subject = %s", (GUID,))[0] == \
        (SID, "sid_conflict")


# ------------------------------------------------------------------ C3 trigger coverage
def test_trigger_old_gateway_and_old_cli_writes_are_recorded(aup):
    _invite("alice")
    first, _ = _enrol(aup, _challenge())
    c = _challenge()
    r0 = _rev()
    # what v0.7.2's complete_enrolment does on a replacement: no last_token_change_revision
    import psycopg
    with psycopg.connect(DSN) as con:
        con.execute("update scheme_tokens set revoked_at = now(), revoked_reason = 'replaced' "
                    "where account_id = %s and revoked_at is null", (first["account_id"],))
        con.execute("insert into scheme_tokens (hash, prefix, account_id, expires_at) "
                    "values ('old-gw-hash', 'lgu_oldgw000', %s, now() + interval '1 day')", (first["account_id"],))
        con.execute("update scheme_revision set revision = revision + 1 where id = 1")
    assert _rev() == r0 + 3 and _last(first["account_id"]) == r0 + 2
    assert _refused(lambda: _enrol(aup, c)) == "changed_since_start"
    c2 = _challenge()
    _psql("update scheme_tokens set revoked_at = now(), revoked_reason = 'cli' where prefix = 'lgu_oldgw000'")
    assert _last(first["account_id"]) == _rev()
    assert _refused(lambda: _enrol(aup, c2)) == "changed_since_start"


def test_trigger_bulk_revocation_updates_every_account(aup):
    names = ["alice", "bob", "carol"]
    _invite(*names)
    ids = [_enrol(aup, _challenge(session=f"s-{n}", username=n), session=f"s-{n}", username=n,
                  subject=g)[0]["account_id"] for n, g in zip(names, (GUID, GUID2, GUID3))]
    r0 = _rev()
    _psql("update scheme_tokens set revoked_at = now(), revoked_reason = 'kill switch' where revoked_at is null")
    assert _rev() == r0 + 3
    assert sorted(_last(a) for a in ids) == [r0 + 1, r0 + 2, r0 + 3]


def test_trigger_rollback_and_metadata_only_change_nothing(aup):
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as S
    _invite("alice")
    first, tok = _enrol(aup, _challenge())
    c = _challenge()
    r0, l0 = _rev(), _last(first["account_id"])
    import psycopg
    with psycopg.connect(DSN) as con:
        con.execute("update scheme_tokens set revoked_at = now() where account_id = %s", (first["account_id"],))
        con.rollback()
    _run(S.touch_tokens(DSN, [(sch.token_hash(tok), time.time())]))
    _psql("update scheme_tokens set expires_at = expires_at + interval '1 day'")
    assert (_rev(), _last(first["account_id"])) == (r0, l0)
    out, _ = _enrol(aup, c)                       # metadata-only updates never invalidate a challenge
    assert out["account_id"] == first["account_id"]


def test_scheme_guard_passes_on_the_migrated_store():
    from llm_gateway.db import scheme as S
    assert _run(S.scheme_guard(DSN)) is None


def test_activating_the_policy_in_force_changes_nothing(aup):
    from llm_gateway.db import scheme as S
    r0 = _rev()
    assert _run(S.activate_aup(DSN, aup["version"], actor="t")) == 0
    assert _rev() == r0


# ------------------------------------------------------------------ C3 mixed old/new writers
@pytest.mark.parametrize("held", ["identity_row", "token_row"])
def test_mixed_writer_deadlock_is_one_bounded_abort_without_partial_mutation(aup, held):
    """A simulated older writer (no identity lock) holds a row lock before its trigger while
    new code holds the revision row: Postgres aborts one of them (deadlock detection or
    lock_timeout) within a bounded time; the other completes."""
    import psycopg
    from llm_gateway.db import scheme as S
    _invite("alice")
    first, _ = _enrol(aup, _challenge())
    code = _challenge()
    aid = first["account_id"]

    async def scenario():
        old = await _blocker()
        if held == "identity_row":
            await old.execute("select 1 from scheme_identities where subject = %s for update", (GUID,))
        else:
            await old.execute("select 1 from scheme_tokens where account_id = %s and revoked_at is null for update",
                              (aid,))
        new = asyncio.create_task(_enrol_a(aup, code))
        await _until(WAITING, lambda n: n == 1)                       # new code waits on the old writer's row
        t0 = time.monotonic()

        async def old_writer():
            await old.execute("update scheme_tokens set revoked_at = now(), revoked_reason = 'old' "
                              "where account_id = %s and revoked_at is null", (aid,))   # its trigger
            await old.commit()
        res = await asyncio.gather(new, old_writer(), return_exceptions=True)
        await old.close()
        return res, time.monotonic() - t0
    r0 = _rev()
    (new_res, old_res), took = _run(scenario())
    assert took < 6.0
    new_failed = isinstance(new_res, BaseException)
    old_failed = isinstance(old_res, BaseException)
    assert new_failed != old_failed, (new_res, old_res)                 # exactly one aborted
    if new_failed:
        assert isinstance(new_res, S.SchemeStoreError)                  # -> store_unavailable, 503
        assert _retired(code) == (False, None)                          # rolled back: nothing consumed
        assert _rev() == r0 + 1 and _psql("select count(*) from scheme_tokens where revoked_at is null")[0][0] == 0
    else:
        assert isinstance(old_res, psycopg.errors.DeadlockDetected) or isinstance(old_res, psycopg.errors.LockNotAvailable)
        assert new_res[0]["account_id"] == aid
        _invariants(accounts=1, active_tokens=1)


# ------------------------------------------------------------------ refusal audit
def test_refusal_audit_failure_leaves_the_challenge_pending_and_a_retry_is_refused_again(aup, monkeypatch):
    from llm_gateway.db import scheme as S
    _invite("alice")
    _enrol(aup, _challenge())
    stale = _challenge()
    _enrol(aup, _challenge(session="s2"), session="s2")
    real = S._audit

    async def failing(con, actor, action, **kw):
        if action == "enrolment.refuse":
            raise RuntimeError("injected")
        return await real(con, actor, action, **kw)
    monkeypatch.setattr(S, "_audit", failing)
    n0 = S.REFUSAL_AUDIT_FAILURES
    assert _refused(lambda: _enrol(aup, stale)) == "changed_since_start"          # the refusal stands
    assert S.REFUSAL_AUDIT_FAILURES == n0 + 1
    assert _retired(stale) == (False, None) and _refusal_audits() == []           # still pending
    monkeypatch.setattr(S, "_audit", real)
    assert _refused(lambda: _enrol(aup, stale)) == "changed_since_start"          # refused again by C1
    assert _retired(stale) == (True, "changed_since_start") and len(_refusal_audits()) == 1
    assert _refused(lambda: _enrol(aup, stale)) == "challenge_invalid"            # a duplicate: no second row
    assert len(_refusal_audits()) == 1


def test_two_concurrent_verifications_of_one_challenge(aup):
    from llm_gateway import enrolment as enr
    from llm_gateway import scheme as sch
    _invite("alice")
    settings = sch.parse_settings({"enabled": True, "clusters": {
        "cluster1": {"via": "admin", "drop_dir": "/scratch/x/llmgw-enrol", "probe": "/home/x/llmgw-scheme-probe"}}})
    code = _challenge()

    async def both():
        # forced: both pass the pending check and wait in the store on the identity lock
        b = await _blocker()
        await b.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", (_identity_key(),))
        es = [enr.Enrolment(SimpleNamespace(scheme=settings), DSN, {"cluster1": Head(proof=_proof())}) for _ in range(2)]
        tasks = [asyncio.create_task(e.verify(session_hash="s1", code=code, aup_version=aup["version"],
                                              aup_sha256=aup["sha256"])) for e in es]
        await _until(WAITING, lambda n: n == 2)
        await b.rollback()
        await b.close()
        return await asyncio.gather(*tasks, return_exceptions=True)
    res = _run(both())
    ok = [r for r in res if isinstance(r, dict)]
    refused = [r for r in res if isinstance(r, enr.EnrolmentRefused)]
    assert len(ok) == 1 and len(refused) == 1 and refused[0].reason == "challenge_invalid"
    assert refused[0].status == 400 and len(_refusal_audits()) <= 1
    _invariants(accounts=1, active_tokens=1)


# ------------------------------------------------------------------ migration v14 -> v15
V15_MARK = "-- v15 (AD integration week"


@pytest.fixture
def scratch():
    """A fresh database at schema v14 (schema.sql up to the v15 block), dropped afterwards."""
    import psycopg
    from psycopg.conninfo import make_conninfo
    from llm_gateway.db import SCHEMA
    made = []

    def make(version=14):
        name = f"llmgw_adtest_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(DSN, autocommit=True) as c:
            c.execute(f'create database "{name}"')
        made.append(name)
        dsn = make_conninfo(DSN, dbname=name)
        sql = SCHEMA.read_text()
        assert sql.count(V15_MARK) == 1
        with psycopg.connect(dsn, autocommit=True) as c:
            c.execute(sql.split(V15_MARK)[0] if version == 14 else sql)
        return dsn
    yield make
    with psycopg.connect(DSN, autocommit=True) as c:
        for name in made:
            c.execute(f'drop database if exists "{name}" with (force)')


def _q(dsn, sql, params=()):
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as c:
        cur = c.execute(sql, params)
        return cur.fetchall() if cur.description else None


def _seed_v14(dsn):
    """What a v0.7.x store holds: an account with a token, a pending challenge, revision 7."""
    from llm_gateway import scheme as sch
    aid = str(uuid.uuid4())
    _q(dsn, "update scheme_revision set revision = 7 where id = 1")
    _q(dsn, "insert into scheme_aup_versions (version, sha256, body, active_from) values ('v1', %s, 'policy one', now())",
       (hashlib.sha256(b"policy one").hexdigest(),))
    _q(dsn, "insert into scheme_accounts (account_id, username, last_eligible_at) values (%s, 'alice', now())", (aid,))
    _q(dsn, "insert into scheme_identities (kind, issuer, subject, account_id, sid, proof) "
            "values ('ad', %s, %s, %s, %s, 'cluster-drop:cluster1')", (ISSUER, GUID, aid, SID))
    _q(dsn, "insert into scheme_tokens (hash, prefix, account_id, expires_at) values ('h1', 'lgu_v14v14v1', %s, "
            "now() + interval '1 day')", (aid,))
    code = _code()
    _q(dsn, "insert into scheme_challenges (code_hash, session_hash, username, purpose, expires_at) "
            "values (%s, 's1', 'alice', 'replace', now() + interval '10 minutes')", (sch.token_hash(code),))
    return aid, code


def test_migration_v14_to_v15_with_existing_rows(scratch):
    from llm_gateway import scheme as sch
    from llm_gateway.db import migrate
    from llm_gateway.db import scheme as S
    dsn = scratch()
    assert _q(dsn, "select max(version) from schema_version")[0][0] == 14
    aid, pre = _seed_v14(dsn)
    assert migrate(dsn) == 15 and migrate(dsn) == 15                       # idempotent
    assert _q(dsn, "select last_token_change_revision from scheme_accounts")[0][0] == 7     # backfilled
    assert _q(dsn, "select revision_at_start from scheme_challenges")[0][0] is None
    assert sorted(_q(dsn, "select tgname, tgenabled from pg_trigger where tgrelid = 'scheme_tokens'::regclass "
                          "and not tgisinternal")) == [("scheme_tokens_change_del", "O"), ("scheme_tokens_change_ins", "O"),
                                                       ("scheme_tokens_change_rev", "O")]
    assert _q(dsn, "select count(*) from pg_proc where proname = 'scheme_token_change_v15'")[0][0] == 1
    assert _q(dsn, "select count(*) from scheme_identity_releases")[0][0] == 0
    assert _run(S.scheme_guard(dsn)) is None
    aup_ = {"version": "v1", "sha256": hashlib.sha256(b"policy one").hexdigest()}
    # a challenge recorded before the migration is stale (fail closed)
    assert _refused(lambda: _enrol(aup_, pre, invitations=False, dsn=dsn)) == "changed_since_start"
    # an older writer revoking a token on an account initialised at migration is recorded
    later = _run(_challenge_a(dsn=dsn))
    _q(dsn, "update scheme_tokens set revoked_at = now(), revoked_reason = 'old cli' where prefix = 'lgu_v14v14v1'")
    assert _q(dsn, "select last_token_change_revision from scheme_accounts")[0][0] == 8
    assert _refused(lambda: _enrol(aup_, later, invitations=False, dsn=dsn)) == "changed_since_start"
    out, tok = _enrol(aup_, _run(_challenge_a(dsn=dsn)), invitations=False, dsn=dsn)
    assert out["account_id"] == aid and sch.token_prefix(tok)


def test_two_concurrent_migrations_are_idempotent(scratch):
    from llm_gateway.db import migrate
    dsn = scratch()
    _seed_v14(dsn)
    gate, out = threading.Barrier(2), []

    def run():
        gate.wait()
        try:
            out.append(migrate(dsn))
        except Exception as e:                    # noqa: BLE001 (recorded, asserted below)
            out.append(e)
    ts = [threading.Thread(target=run) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert out == [15, 15], out
    assert _q(dsn, "select count(*) from pg_trigger where tgrelid = 'scheme_tokens'::regclass "
                   "and not tgisinternal")[0][0] == 3
    assert _q(dsn, "select count(*) from schema_version where version = 15")[0][0] == 1
    assert _q(dsn, "select last_token_change_revision from scheme_accounts")[0][0] == 7


def test_migration_waits_for_another_run_at_most_a_bounded_time(scratch, monkeypatch):
    import psycopg
    from llm_gateway import db as dbmod
    dsn = scratch(version=15)
    monkeypatch.setattr(dbmod, "MIGRATE_WAIT_SECONDS", 1)
    with psycopg.connect(dsn, autocommit=True) as other:                 # another gateway mid-migration
        other.execute("select pg_advisory_lock(hashtextextended('llmgw:migrate', 0))")
        t0 = time.monotonic()
        with pytest.raises(psycopg.errors.LockNotAvailable):
            dbmod.migrate(dsn)
        assert time.monotonic() - t0 < 5.0
    assert dbmod.migrate(dsn) == 15


def test_the_mirror_writer_skips_its_schema_apply_while_a_migration_runs(scratch, caplog):
    """Review of 379468f, finding 2: PgWriter re-applies schema.sql on every connect; it must
    not run the file alongside a migrate() (the two deadlock)."""
    import psycopg
    from llm_gateway.db import PgWriter
    dsn = scratch(version=15)
    caplog.set_level(logging.INFO, logger="llm_gateway.db")

    async def connect_once():
        w = PgWriter(dsn=dsn, gateway_id="ad-test.1")
        await w.start()
        for _ in range(100):
            if w.connected:
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.2)
        await w.stop()
    with psycopg.connect(dsn, autocommit=True) as other:
        other.execute("select pg_advisory_lock(hashtextextended('llmgw:migrate', 0))")
        _run(connect_once())
    assert any("schema apply on connect skipped" in r.getMessage() for r in caplog.records)
    caplog.clear()
    _run(connect_once())
    assert not any("schema apply on connect" in r.getMessage() for r in caplog.records)   # applied cleanly
    assert _advisory_locks(dsn) == 0                                    # released


def test_migration_honours_lock_timeout_all_or_nothing(scratch):
    import psycopg
    from llm_gateway.db import migrate
    dsn = scratch()
    _seed_v14(dsn)
    with psycopg.connect(dsn) as live:                                    # live traffic holds a table lock
        live.execute("select count(*) from scheme_challenges")
        t0 = time.monotonic()
        with pytest.raises(psycopg.errors.LockNotAvailable):
            migrate(dsn)
        assert time.monotonic() - t0 < 10.0                               # 5 s lock_timeout, not a queue
        live.rollback()
    assert _q(dsn, "select max(version) from schema_version")[0][0] == 14
    assert _q(dsn, "select count(*) from information_schema.columns where table_name = 'scheme_accounts' "
                   "and column_name = 'last_token_change_revision'")[0][0] == 0          # nothing half-applied
    assert migrate(dsn) == 15                                              # retried at the next start


def test_scheme_guard_refuses_a_missing_or_disabled_trigger(scratch):
    from llm_gateway.db import scheme as S
    old = scratch()
    assert "v15" in _run(S.scheme_guard(old))
    dsn = scratch(version=15)
    assert _run(S.scheme_guard(dsn)) is None
    _q(dsn, "alter table scheme_tokens disable trigger scheme_tokens_change_rev")
    assert "disabled" in _run(S.scheme_guard(dsn))
    _q(dsn, "alter table scheme_tokens enable trigger scheme_tokens_change_rev")
    _q(dsn, "drop trigger scheme_tokens_change_ins on scheme_tokens")
    assert "missing" in _run(S.scheme_guard(dsn))


def _advisory_locks(dsn) -> int:
    return _q(dsn, "select count(*) from pg_locks where locktype = 'advisory' "
                   "and database = (select oid from pg_database where datname = current_database())")[0][0]


# ------------------------------------------------------------------ item 1: bounded schema runs
@pytest.mark.parametrize("version", [14, 15])
def test_every_lock_wait_of_a_schema_run_is_bounded_all_or_nothing(scratch, monkeypatch, version):
    """ALTER TABLE usage ADD COLUMN IF NOT EXISTS (v8) takes its table lock at every run, also
    on a migrated store: behind a long reader it gives up after the lock-wait limit."""
    import psycopg
    from llm_gateway import db as dbmod
    from llm_gateway.db import scheme as S
    dsn = scratch(version=version)
    monkeypatch.setattr(dbmod, "SCHEMA_LOCK_WAIT_SECONDS", 1)
    with psycopg.connect(dsn) as live:                                   # a long reader of usage
        live.execute("select count(*) from usage")
        t0 = time.monotonic()
        with pytest.raises(psycopg.errors.LockNotAvailable):
            dbmod.migrate(dsn)
        assert time.monotonic() - t0 < 5.0
        assert _advisory_locks(dsn) == 0                                 # the migrate lock is released
        live.rollback()
    assert _q(dsn, "select max(version) from schema_version")[0][0] == version   # nothing half-applied
    assert dbmod.migrate(dsn) == 15
    assert _run(S.scheme_guard(dsn)) is None and _q(dsn, "select count(*) from usage")[0][0] == 0


def test_the_lock_wait_limit_ends_with_the_schema_run(scratch, monkeypatch):
    """Success or failure, the connection's own lock_timeout is in force afterwards."""
    import psycopg
    from llm_gateway import db as dbmod
    dsn = scratch(version=15)
    monkeypatch.setattr(dbmod, "SCHEMA_LOCK_WAIT_SECONDS", 1)
    with psycopg.connect(dsn, autocommit=True, options="-c lock_timeout=7000") as con:
        con.execute(dbmod._schema_sql())
        assert con.execute("show lock_timeout").fetchone()[0] == "7s"
        with psycopg.connect(dsn) as live:
            live.execute("select count(*) from usage")
            with pytest.raises(psycopg.errors.LockNotAvailable):
                con.execute(dbmod._schema_sql())
            live.rollback()
        assert con.execute("show lock_timeout").fetchone()[0] == "7s"


@pytest.mark.parametrize("version", [14, 15])
def test_the_mirror_writer_bounds_its_schema_apply_then_writes_with_its_own_settings(scratch, monkeypatch, caplog,
                                                                                      version):
    import psycopg
    from llm_gateway import db as dbmod
    dsn = scratch(version=version)
    _q(dsn, "create table adtest_probe (lock_timeout text)")
    monkeypatch.setattr(dbmod, "SCHEMA_LOCK_WAIT_SECONDS", 1)
    caplog.set_level(logging.INFO, logger="llm_gateway.db")

    async def connect_and_write():
        w = dbmod.PgWriter(dsn=dsn, gateway_id="ad-test.1")
        await w.start()
        w._put("insert into adtest_probe values (current_setting('lock_timeout'))", ())
        for _ in range(200):
            if w.written:
                break
            await asyncio.sleep(0.05)
        await w.stop()
        return w
    with psycopg.connect(dsn) as live:
        live.execute("select count(*) from usage")
        w = _run(connect_and_write())
        assert _advisory_locks(dsn) == 0
        live.rollback()
    assert any("schema apply on connect failed: LockNotAvailable" in r.getMessage() for r in caplog.records)
    assert w.written == 1 and w.errors == 0
    assert _q(dsn, "select max(version) from schema_version")[0][0] == version   # nothing applied
    assert _q(dsn, "select to_regclass('scheme_identity_releases') is not null")[0][0] == (version == 15)
    caplog.clear()
    w = _run(connect_and_write())                                      # unblocked: applied cleanly
    assert not any("schema apply on connect" in r.getMessage() for r in caplog.records)
    assert _q(dsn, "select lock_timeout from adtest_probe") == [("0",), ("0",)]   # the server default
    assert _q(dsn, "select max(version) from schema_version")[0][0] == 15


def test_startup_goes_on_after_a_bounded_schema_wait_and_the_scheme_stays_guarded(scratch, guarded_app, monkeypatch,
                                                                                   caplog):
    import psycopg
    from fastapi.testclient import TestClient
    from llm_gateway import db as dbmod
    from llm_gateway import scheme as sch
    from llm_gateway.main import build_app
    import llm_gateway.main as gwmain
    dsn = scratch()                                                      # v14: the upgrade is pending
    guarded_app.postgres_dsn = dsn
    monkeypatch.setattr(gwmain, "pg_migrate", dbmod.migrate)            # the real migrate and guard
    monkeypatch.setattr(dbmod, "SCHEMA_LOCK_WAIT_SECONDS", 1)
    caplog.set_level(logging.WARNING)
    with psycopg.connect(dsn) as live:
        live.execute("select count(*) from usage")
        app = build_app(guarded_app)
        t0 = time.monotonic()
        with TestClient(app) as c:
            assert time.monotonic() - t0 < 10.0
            assert c.get("/health").status_code == 200                  # listening
            assert _wait(lambda: app.state.scheme_guard_error is not None)
            assert "v15" in c.get("/health").json()["scheme"]["guard_error"]
            assert c.get("/v1/models", headers=hdr(sch.new_token())).status_code == 503
        live.rollback()
    assert any("postgres migrate failed" in r.getMessage() for r in caplog.records)
    assert _q(dsn, "select max(version) from schema_version")[0][0] == 14


# ------------------------------------------------------------------ item 5: one SID, one identity
SID_X = "S-1-5-21-77"


def _sid_key(sid, issuer=ISSUER):
    return f"llmgw:scheme:sid:ad:{issuer.lower()}:{sid.upper()}"


async def _queued(starts, key):
    """Each start runs in order and waits on `key`, which a blocker holds; released, they get
    the lock in that order."""
    b = await _blocker()
    await b.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
    tasks = []
    for i, start in enumerate(starts, 1):
        tasks.append(asyncio.create_task(start()))
        await _until(WAITING, lambda n, i=i: n == i)
    await b.rollback()
    await b.close()
    return await asyncio.gather(*tasks, return_exceptions=True)


def test_a_held_sid_refuses_a_new_account_alerted_and_audited_for_operators(aup, caplog):
    _invite("alice", "bob")
    alice, _ = _enrol(aup, _challenge())
    caplog.set_level(logging.WARNING)
    code = _challenge(session="sb", username="bob")
    assert _refused(lambda: _enrol(aup, code, session="sb", username="bob", subject=GUID2, sid=SID)) == "sid_in_use"
    assert _retired(code) == (True, "sid_in_use")
    [a] = _refusal_audits("sid_in_use")
    assert (a["held_by_account"], a["held_by_guid"], a["guid"]) == (alice["account_id"], GUID, GUID2)
    assert any("ALERT" in r.getMessage() and alice["account_id"] in r.getMessage() for r in caplog.records)
    assert _psql("select used_at from scheme_invitations where username = 'bob'")[0][0] is None
    _invariants(accounts=1, active_tokens=1)


def test_the_person_is_told_identity_conflict_and_nothing_about_the_other_account(aup):
    _invite("alice", "bob")
    alice, _ = _enrol(aup, _challenge())
    bob = _el("bob", GUID2, sid=SID)
    head = Head({"bob": bob}, proof={"found": True, "ok": True, "owner": "bob", "uid": 5002, "eligibility": bob})
    e = _verify_refused(aup, head, Head({"bob": bob}), username="bob")
    assert (e.reason, e.status) == ("identity_conflict", 409) and "SITE support" in e.message
    for leak in (alice["account_id"], GUID, SID, "alice", "sid"):
        assert leak not in e.message and leak not in e.reason
    [a] = _refusal_audits("sid_in_use")
    assert a["held_by_account"] == alice["account_id"]
    _invariants(accounts=1, active_tokens=1)


def test_a_closed_account_keeps_its_sid(aup):
    from llm_gateway.db import scheme as S
    _invite("alice", "bob")
    alice, _ = _enrol(aup, _challenge())
    assert _run(S.close_account(DSN, alice["account_id"], actor="t", reason="left"))
    code = _challenge(session="sb", username="bob")
    assert _refused(lambda: _enrol(aup, code, session="sb", username="bob", subject=GUID2, sid=SID)) == "sid_in_use"
    _invariants(accounts=1, active_tokens=0)


def test_a_null_sid_is_not_filled_with_a_sid_another_identity_holds(aup):
    _invite("alice", "bob")
    _enrol(aup, _challenge())
    bob, _ = _enrol(aup, _challenge(session="sb", username="bob"), session="sb", username="bob", subject=GUID2)
    _psql("update scheme_identities set sid = null, identity_status = 'incomplete' where subject = %s", (GUID2,))
    code = _challenge(session="sb", username="bob")
    assert _refused(lambda: _enrol(aup, code, session="sb", username="bob", subject=GUID2, sid=SID)) == "sid_in_use"
    assert _psql("select sid, identity_status from scheme_identities where subject = %s", (GUID2,))[0] == \
        (None, "incomplete")
    _invariants(accounts=2, active_tokens=2)


def test_sid_ownership_is_normalised_and_stays_within_the_issuer(aup):
    _invite("alice", "bob", "carol")
    _enrol(aup, _challenge())
    _psql("update scheme_identities set sid = ' s-1-5-21-1 ', issuer = upper(issuer) where subject = %s", (GUID,))
    code = _challenge(session="sb", username="bob")
    assert _refused(lambda: _enrol(aup, code, session="sb", username="bob", subject=GUID2, sid=SID)) == "sid_in_use"
    out, _ = _enrol(aup, _challenge(session="sc", username="carol"), session="sc", username="carol", subject=GUID3,
                    sid=SID, issuer="other.example.org")                  # another authority: not compared
    assert out["created"]


def test_two_registrations_with_one_sid_one_wins(aup):
    c1, c2 = _challenge(), _challenge(session="sb", username="bob")
    res = _run(_queued([lambda: _enrol_a(aup, c1, sid=SID_X, invitations=False),
                        lambda: _enrol_a(aup, c2, session="sb", username="bob", subject=GUID2, sid=SID_X,
                                         invitations=False)], _sid_key(SID_X)))
    ok, refused = _outcomes(res)
    assert len(ok) == 1 and refused == ["sid_in_use"] and ok[0][0]["username"] == "alice"
    _invariants(accounts=1, active_tokens=1)


@pytest.mark.parametrize("kind", ["new-account", "null-sid-fill"])
@pytest.mark.parametrize("first", ["resolution", "registration"])
def test_a_registration_racing_a_resolution_for_one_sid(aup, first, kind):
    """Both wait on the SID lock and get it in the order they asked; the first claims the SID
    and the other is refused 'sid_in_use'. The resolution releases alice's old SID, not the
    one bob asks for, so bob's earlier challenge is not stale: the SID check decides."""
    from llm_gateway.db import scheme as S
    _invite("alice", "bob")
    alice, _ = _enrol(aup, _challenge())
    if kind == "null-sid-fill":
        _enrol(aup, _challenge(session="sb", username="bob"), session="sb", username="bob", subject=GUID2)
        _psql("update scheme_identities set sid = null, identity_status = 'incomplete' where subject = %s", (GUID2,))
    code = _challenge(session="sb", username="bob")

    def resolution():
        return _resolve_a(alice["account_id"], sid=SID_X)

    def registration():
        return _enrol_a(aup, code, session="sb", username="bob", subject=GUID2, sid=SID_X)
    order = [resolution, registration] if first == "resolution" else [registration, resolution]
    res = _run(_queued(order, _sid_key(SID_X)))
    assert not [r for r in res if not isinstance(r, (dict, tuple, S.SchemeRefused))], res
    refused = [r.reason for r in res if isinstance(r, S.SchemeRefused)]
    assert refused == ["sid_in_use"]                                      # the second one
    holders = _psql("select a.username from scheme_identities i join scheme_accounts a using (account_id) "
                    "where i.sid = %s", (SID_X,))
    assert holders == ([("alice",)] if first == "resolution" else [("bob",)])


# ------------------------------------------------------------------ item 9: the delete trigger
def test_trigger_delete_is_recorded_and_makes_older_challenges_stale(aup):
    _invite("alice")
    first, _ = _enrol(aup, _challenge())
    c = _challenge()
    r0 = _rev()
    _psql("delete from scheme_tokens where account_id = %s", (first["account_id"],))
    assert _rev() == r0 + 1 and _last(first["account_id"]) == r0 + 1
    assert _refused(lambda: _enrol(aup, c)) == "changed_since_start"
    out, _ = _enrol(aup, _challenge())
    assert out["account_id"] == first["account_id"]


def test_trigger_multi_row_delete_and_rollback(aup):
    import psycopg
    names = ["alice", "bob", "carol"]
    _invite(*names)
    ids = [_enrol(aup, _challenge(session=f"s-{n}", username=n), session=f"s-{n}", username=n,
                  subject=g)[0]["account_id"] for n, g in zip(names, (GUID, GUID2, GUID3))]
    r0, l0 = _rev(), [_last(a) for a in ids]
    with psycopg.connect(DSN) as con:
        con.execute("delete from scheme_tokens")
        con.rollback()
    assert (_rev(), [_last(a) for a in ids]) == (r0, l0)
    _psql("delete from scheme_tokens")
    assert _rev() == r0 + 3 and sorted(_last(a) for a in ids) == [r0 + 1, r0 + 2, r0 + 3]


def test_a_deleted_token_leaves_the_other_gateways_cache(aup):
    from fastapi import HTTPException
    from llm_gateway import scheme as sch
    settings = sch.parse_settings({"enabled": True, "clusters": {"cluster1": {"via": "admin", "drop_dir": "/d",
                                                                          "probe": "/p"}}})
    cache = sch.SchemeCache(settings, DSN)
    cfg = SimpleNamespace(groups={"scheme-users": SimpleNamespace(models=())}, default_group="gateway-admin")
    _invite("alice")
    a, tok = _enrol(aup, _challenge())
    _run(cache.refresh())
    assert cache.verify(tok, cfg).account_id == a["account_id"]
    _psql("delete from scheme_tokens where account_id = %s", (a["account_id"],))
    _run(cache.refresh())                     # the revision moved: a full reload, not the 60 s re-read
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, cfg)
    assert e.value.status_code == 401


# The trigger function as the pre-release v15 of 379468f created it: inserts and revocations
# only (NEW is NULL on DELETE, so a delete recorded nothing on the account).
PRE_RELEASE_FUNCTION = """
CREATE OR REPLACE FUNCTION scheme_token_change_v15() RETURNS trigger LANGUAGE plpgsql AS $f$
DECLARE r bigint;
BEGIN
    UPDATE scheme_revision SET revision = revision + 1 WHERE id = 1 RETURNING revision INTO r;
    UPDATE scheme_accounts SET last_token_change_revision = r WHERE account_id = NEW.account_id;
    RETURN NULL;
END $f$"""


def _pre_release(dsn, which):
    """A released v15 store turned into what a pre-release v15 left behind."""
    if which in ("379468f", "two-triggers", "old-function"):
        _q(dsn, PRE_RELEASE_FUNCTION)
    if which in ("379468f", "two-triggers"):
        _q(dsn, "drop trigger scheme_tokens_change_del on scheme_tokens")
    if which in ("379468f", "699d5a7"):
        _q(dsn, "drop table scheme_identity_releases")
    if which == "699d5a7":
        _q(dsn, "alter table scheme_revision add column identity_resolution_revision bigint")


@pytest.mark.parametrize("which,why", [("379468f", "scheme_identity_releases is missing"),
                                       ("699d5a7", "scheme_identity_releases is missing"),
                                       ("two-triggers", "trigger scheme_tokens_change_del on scheme_tokens is missing"),
                                       ("old-function", "runs a pre-release function")])
def test_a_pre_release_v15_store_fails_closed_and_migrate_does_not_repair_it(scratch, which, why):
    from llm_gateway.db import migrate
    from llm_gateway.db import scheme as S
    dsn = scratch(version=15)
    _pre_release(dsn, which)
    reason = _run(S.scheme_guard(dsn))
    assert reason and why in reason, reason
    assert migrate(dsn) == 15                                            # the v15 block is gated on its version:
    assert _run(S.scheme_guard(dsn)) == reason                           # re-running it does not repair the store


def test_a_v15_block_that_runs_installs_the_released_function(scratch):
    """Review of 699d5a7, F4: the function is created OR REPLACED, so a v15 block that does
    run over a pre-release store (here its version row was removed) leaves the released body:
    the guard passes and a delete is recorded on the account."""
    from llm_gateway.db import migrate
    from llm_gateway.db import scheme as S
    dsn = scratch(version=15)
    _pre_release(dsn, "379468f")
    _q(dsn, "delete from schema_version where version = 15")
    assert migrate(dsn) == 15 and _run(S.scheme_guard(dsn)) is None
    aid = str(uuid.uuid4())
    _q(dsn, "insert into scheme_accounts (account_id, username, last_token_change_revision) values (%s, 'alice', 0)",
       (aid,))
    _q(dsn, "insert into scheme_tokens (hash, prefix, account_id, expires_at) values ('h1', 'lgu_f4f4f4f4', %s, "
            "now() + interval '1 day')", (aid,))
    _q(dsn, "delete from scheme_tokens")
    assert _q(dsn, "select a.last_token_change_revision, r.revision from scheme_accounts a, scheme_revision r") == \
        [(2, 2)]


# ------------------------------------------------------------------ item 10: operator resolution
async def _resolve_a(account_id, *, expect_guid=GUID, expect_sid=SID, guid=GUID, sid=SID, reason="ticket 1"):
    from llm_gateway.db import scheme as S
    return await S.resolve_identity(DSN, account_id=account_id, issuer=ISSUER, expect_guid=expect_guid,
                                    expect_sid=expect_sid, guid=guid, sid=sid, reason=reason, actor="admin:t")


def _resolve(account_id, **kw):
    return _run(_resolve_a(account_id, **kw))


def _resolutions():
    return [json.loads(r[0]) for r in _psql("select detail::text from scheme_audit where action = 'identity.resolve' "
                                            "order by id")]


def test_resolution_is_compare_and_set_and_never_a_bare_flag_clear(aup):
    from llm_gateway.db import scheme as S
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    r0 = _rev()
    aid = alice["account_id"]
    assert _refused(lambda: _resolve(aid, expect_sid=SID_B, sid=SID_X)) == "identity_changed"
    assert _refused(lambda: _resolve(aid, expect_guid=GUID2, guid=GUID2)) == "identity_changed"
    assert _refused(lambda: _resolve(str(uuid.uuid4()), sid=SID_X)) == "identity_changed"
    assert _refused(lambda: _resolve(aid)) == "no_change"                 # complete already: nothing to resolve
    with pytest.raises(ValueError):
        _resolve(aid, sid=SID_X, reason=" ")
    assert _rev() == r0 and _resolutions() == []
    assert _psql("select sid, identity_status from scheme_identities")[0] == (SID, "complete")
    assert S.SchemeRefused("x").detail == {}


def test_resolution_changes_the_sid_audited_and_earlier_challenges_are_refused(aup):
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    aid = alice["account_id"]
    pending = _challenge()                                               # retired by the account's name
    renamed = _challenge(session="s9", username="alice2")                # another name: stale by revision
    out = _resolve(aid, sid=SID_X, reason="ticket 42: AD object restored")
    assert out["challenges_retired"] == 1 and _last(aid) == out["revision"]
    assert _psql("select sid, identity_status, identity_status_detail from scheme_identities")[0] == \
        (SID_X, "complete", "operator resolution: ticket 42: AD object restored")
    [d] = _resolutions()
    assert d["old"] == {"guid": GUID, "sid": SID} and d["new"] == {"guid": GUID, "sid": SID_X}
    assert d["reason"] == "ticket 42: AD object restored" and d["previous_status"] == "complete"
    assert _retired(pending) == (True, "identity_resolved")
    assert _refused(lambda: _enrol(aup, pending, sid=SID_X)) == "challenge_invalid"
    assert _refused(lambda: _enrol(aup, renamed, session="s9", username="alice2", sid=SID_X)) == "changed_since_start"
    fresh, _ = _enrol(aup, _challenge(), sid=SID_X)
    assert fresh["account_id"] == aid
    assert _refused(lambda: _enrol(aup, _challenge(), sid=SID)) == "sid_mismatch"   # the old SID is not accepted
    _invariants(accounts=1, active_tokens=1)


@pytest.mark.parametrize("new_sid", [SID, SID_X], ids=["guid-only", "guid-and-sid"])
def test_resolution_rekeys_the_guid_and_earlier_proofs_are_refused_under_either_guid(aup, new_sid):
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    aid = alice["account_id"]
    same = _challenge()
    old_guid = _challenge(session="s7", username="alice2")
    new_guid = _challenge(session="s8", username="alice3")
    _resolve(aid, guid=GUID3, sid=new_sid)
    assert _psql("select account_id::text, subject, sid from scheme_identities") == [(aid, GUID3, new_sid)]
    # proofs obtained before the re-key, completed after it (invitations off: only C1 stands in the way)
    assert _refused(lambda: _enrol(aup, old_guid, session="s7", username="alice2", subject=GUID, sid=SID,
                                   invitations=False)) == "changed_since_start"
    assert _refused(lambda: _enrol(aup, new_guid, session="s8", username="alice3", subject=GUID3, sid=new_sid,
                                   invitations=False)) == "changed_since_start"
    assert _refused(lambda: _enrol(aup, same, subject=GUID3, sid=new_sid)) == "challenge_invalid"
    fresh, _ = _enrol(aup, _challenge(), subject=GUID3, sid=new_sid)     # the person goes on, same account
    assert fresh["account_id"] == aid
    _invariants(accounts=1, active_tokens=1)
    if new_sid == SID:                                                   # the old GUID cannot take the held SID
        assert _refused(lambda: _enrol(aup, _challenge(), subject=GUID, sid=SID, invitations=False)) == "sid_in_use"


def test_a_proof_obtained_before_the_rekey_through_verify_is_refused(aup):
    from llm_gateway.db import scheme as S
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())

    class ResolvesAfterAnswering(Head):
        async def eligibility(self, name):
            ans = await super().eligibility(name)                         # the directory: the old GUID
            await _resolve_a(alice["account_id"], guid=GUID3, sid=SID_X)  # the operator re-keys meanwhile
            return ans
    e = _verify_refused(aup, Head(proof=_proof()), ResolvesAfterAnswering({"alice": _el()}))
    assert e.reason in ("challenge_invalid", "changed_since_start")
    assert _psql("select subject, sid from scheme_identities") == [(GUID3, SID_X)]
    _invariants(accounts=1, active_tokens=1)
    assert _run(S.scheme_guard(DSN)) is None


def test_resolution_confirms_a_sid_conflict_and_the_nightly_run_reports_it_again(aup):
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    heads = {"cluster1": Head({"alice": _el()}), "cluster2": Head({"alice": _el(sid=SID_B)})}
    _nightly(heads)
    assert _psql("select identity_status from scheme_identities")[0][0] == "sid_conflict"
    _resolve(alice["account_id"], reason="ITS confirmed the stored SID")   # expected = approved: explicit
    assert _psql("select identity_status from scheme_identities")[0][0] == "complete"
    assert _resolutions()[0]["previous_status"] == "sid_conflict"
    _nightly(heads)                                                        # the heads still disagree
    assert _psql("select identity_status from scheme_identities")[0][0] == "sid_conflict"


def test_resolution_never_merges_and_releases_only_a_closed_accounts_sid(aup):
    from llm_gateway.db import scheme as S
    _invite("alice", "bob", "carol")
    alice, _ = _enrol(aup, _challenge())
    bob, _ = _enrol(aup, _challenge(session="sb", username="bob"), session="sb", username="bob", subject=GUID2)
    aid = alice["account_id"]
    with pytest.raises(S.SchemeRefused) as e:
        _resolve(aid, guid=GUID2)
    assert e.value.reason == "guid_in_use" and e.value.detail["held_by_account"] == bob["account_id"]
    with pytest.raises(S.SchemeRefused) as e:
        _resolve(aid, sid=sid_for(GUID2))
    assert e.value.reason == "sid_in_use" and e.value.detail["held_by_guid"] == GUID2
    assert _refused(lambda: _resolve(aid, sid=None)) == "release_requires_closed"
    assert _resolutions() == []
    assert _run(S.close_account(DSN, aid, actor="t", reason="left"))
    _resolve(aid, sid=None, reason="released for the person's new account (ticket 7)")
    assert _psql("select sid, identity_status from scheme_identities where subject = %s", (GUID,))[0] == \
        (None, "incomplete")
    out, _ = _enrol(aup, _challenge(session="sc", username="carol"), session="sc", username="carol", subject=GUID3,
                    sid=SID)
    assert out["created"]


def _values_file(tmp_path, **v):
    f = tmp_path / "resolve.json"
    f.write_text(json.dumps({"expect_guid": GUID, "expect_sid": SID, "guid": GUID, "sid": SID, **v}))
    f.chmod(0o600)
    return str(f)


def test_the_operator_command_shows_and_resolves_with_two_confirmations(aup, monkeypatch, capsys, tmp_path):
    from llm_gateway import scheme_cli as CLI
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    monkeypatch.setattr(CLI, "_dsn", lambda args: DSN)
    monkeypatch.setattr(CLI, "_actor", lambda: "admin:test")
    assert CLI.cmd_identity(None, SimpleNamespace(account="alice")) == 0
    assert f"GUID {GUID} SID {SID} status complete" in capsys.readouterr().out
    args = SimpleNamespace(account="alice", issuer=None, values=_values_file(tmp_path, expect_sid="none", sid=SID_X),
                           reason="ticket 9", yes=True)
    assert CLI.cmd_identity_resolve(None, args) == 3                     # the stored SID is not 'none'
    assert "identity_changed" in capsys.readouterr().err
    answers = iter(["yes", "no"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    args.values, args.yes = _values_file(tmp_path, sid=SID_X), False
    assert CLI.cmd_identity_resolve(None, args) == 3 and _resolutions() == []   # the second confirmation failed
    answers = iter(["yes", "CONFIRM"])
    assert CLI.cmd_identity_resolve(None, args) == 0
    assert "resolved: status complete" in capsys.readouterr().out
    [d] = _resolutions()
    assert d["new"]["sid"] == SID_X and _psql("select actor from scheme_audit where action = 'identity.resolve'") == \
        [("admin:test",)]


# ------------------------------------------------------------------ review of 699d5a7 (F1-F5)
GUID4 = "44444444-0000-0000-0000-000000000004"


@pytest.mark.parametrize("change", ["confirm", "sid", "rekey", "release"])
def test_a_resolution_never_makes_another_persons_challenge_stale(aup, change):
    """F1: C1 (g) holds for resolutions too. Unrelated people's challenges, for a new
    account or for their existing one, are not refused by a resolution of alice."""
    from llm_gateway.db import scheme as S
    _invite("alice", "carol", "dave")
    alice, _ = _enrol(aup, _challenge())
    aid = alice["account_id"]
    dave, _ = _enrol(aup, _challenge(session="sd", username="dave"), session="sd", username="dave", subject=GUID2)
    carol_new = _challenge(session="sc", username="carol")
    dave_again = _challenge(session="sd", username="dave")
    if change == "confirm":
        _psql("update scheme_identities set identity_status = 'sid_conflict' where subject = %s", (GUID,))
        _resolve(aid, reason="ITS confirmed the stored SID")
    elif change == "sid":
        _resolve(aid, sid=SID_X)
    elif change == "rekey":
        _resolve(aid, guid=GUID4, sid=SID_X)
    else:
        assert _run(S.close_account(DSN, aid, actor="t", reason="left"))
        _resolve(aid, sid=None, reason="released (ticket 12)")
    out, _ = _enrol(aup, carol_new, session="sc", username="carol", subject=GUID3)
    assert out["created"]
    out, _ = _enrol(aup, dave_again, session="sd", username="dave", subject=GUID2)
    assert out["account_id"] == dave["account_id"]


def test_a_released_guid_or_sid_is_refused_only_to_challenges_started_before_the_release(aup):
    """F1: what a resolution took off an account is recorded with its revision; a new account
    claiming it from an earlier challenge is stale, from a later one it is not."""
    _invite("alice", "bob", "carol")
    alice, _ = _enrol(aup, _challenge())
    aid = alice["account_id"]
    early_guid = _challenge(session="s7", username="bob")
    early_sid = _challenge(session="s8", username="carol")
    out = _resolve(aid, guid=GUID3, sid=SID_X, reason="ticket 11: AD object re-created")
    assert _psql("select issuer, kind, value, revision, account_id::text from scheme_identity_releases "
                 "order by kind") == [(ISSUER, "guid", GUID, out["revision"], aid),
                                      (ISSUER, "sid", SID, out["revision"], aid)]
    [d] = _resolutions()
    assert d["revision"] == out["revision"] and d["released"] == ["guid", "sid"]
    assert _refused(lambda: _enrol(aup, early_guid, session="s7", username="bob", subject=GUID, sid=SID_B)) == \
        "changed_since_start"
    assert _refused(lambda: _enrol(aup, early_sid, session="s8", username="carol", subject=GUID2, sid=SID)) == \
        "changed_since_start"
    b, _ = _enrol(aup, _challenge(session="s7", username="bob"), session="s7", username="bob", subject=GUID, sid=SID_B)
    c, _ = _enrol(aup, _challenge(session="s8", username="carol"), session="s8", username="carol", subject=GUID2,
                  sid=SID)
    assert b["created"] and c["created"]
    _invariants(accounts=3, active_tokens=3)


def test_a_proof_under_a_new_name_obtained_before_the_rekey_through_verify_is_refused(aup):
    """F1/F6: the challenge is under the person's new AD name, which the resolution's
    retirement (by the account's name) does not reach, and the heads answered with the GUID
    and SID the resolution then released: only the release record stops a second account."""
    _invite("alice", "alice.new")
    alice, _ = _enrol(aup, _challenge())
    el = _el("alice.new")                                               # alice's old GUID and SID

    class ResolvesAfterAnswering(Head):
        resolved = False

        async def eligibility(self, name):
            ans = await super().eligibility(name)
            if not self.resolved:
                self.resolved = True
                await _resolve_a(alice["account_id"], guid=GUID3, sid=SID_X)
            return ans
    proof = {"found": True, "ok": True, "owner": "alice.new", "uid": 5001, "eligibility": el}
    e = _verify_refused(aup, Head(proof=proof), ResolvesAfterAnswering({"alice.new": el}), username="alice.new")
    assert e.reason == "changed_since_start"
    assert _psql("select refusal_reason from scheme_challenges where username = 'alice.new'") == \
        [("changed_since_start",)]
    _invariants(accounts=1, active_tokens=1)


class _ResolvesWhileAsked(Head):
    """The operator's resolution commits while the nightly run asks this head."""

    def __init__(self, answers, resolve):
        super().__init__(answers)
        self._resolve = resolve

    async def eligibility(self, name):
        if self._resolve:
            resolve, self._resolve = self._resolve, None
            await resolve()
        return await super().eligibility(name)


def test_the_nightly_status_does_not_overwrite_a_resolution_made_while_it_asks_the_heads(aup):
    """F2 (r2): the run computed sid_conflict from the SID it read before asking; the
    resolution approved the directory's SID meanwhile. Not overwritten; the next run agrees."""
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    el = _el(sid=SID_X)                                                 # the directory's SID now
    heads = {"cluster1": _ResolvesWhileAsked({"alice": el},
                                         lambda: _resolve_a(alice["account_id"], sid=SID_X, reason="ticket 5")),
             "cluster2": Head({"alice": el})}
    res = _nightly(heads)
    assert res["identity"] == {"changed": 0, "sid_conflict": 0}
    assert _psql("select sid, identity_status from scheme_identities") == [(SID_X, "complete")]
    res = _nightly({"cluster1": Head({"alice": el}), "cluster2": Head({"alice": el})})
    assert res["identity"] == {"changed": 0, "sid_conflict": 0} and res["sid_conflict"] == 0
    assert _psql("select identity_status from scheme_identities")[0][0] == "complete"


def test_the_nightly_verdict_is_not_applied_to_a_guid_a_resolution_replaced_meanwhile(aup):
    """F2 (r2b): the run compared the heads' GUID with the GUID it read before asking; the
    resolution re-keyed the account to that very GUID meanwhile. No suspension; the next run
    judges the new GUID."""
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    el = _el(guid=GUID3, sid=SID)                                        # AD object re-created, SID kept
    heads = {"cluster1": _ResolvesWhileAsked({"alice": el},
                                         lambda: _resolve_a(alice["account_id"], guid=GUID3, reason="ticket 6")),
             "cluster2": Head({"alice": el})}
    res = _nightly(heads)
    assert (res["suspended"], res["identity_changed"]) == (0, 1)
    assert _psql("select i.subject, a.susp_eligibility from scheme_identities i join scheme_accounts a "
                 "using (account_id)") == [(GUID3, None)]
    assert json.loads(_psql("select detail::text from scheme_audit where action = 'eligibility.run'")[0][0])[
        "identity_changed"] == 1
    res = _nightly({"cluster1": Head({"alice": el}), "cluster2": Head({"alice": el})})
    assert (res["suspended"], res["identity_changed"]) == (0, 0)
    assert _psql("select count(*) from scheme_eligibility_checks where outcome = 'eligible' "
                 "and detail <> 'enrolment'")[0][0] == 1


def test_a_stored_issuer_or_guid_in_another_case_is_the_same_identity(aup):
    """F3 (r1): an identity stored under an issuer (or GUID) spelled in another case, by an
    older configuration, is found: the person replaces their token, no second account."""
    _invite("alice")
    first, _ = _enrol(aup, _challenge(), issuer="Staff.Main.EXAMPLE.edu")
    _psql("update scheme_identities set subject = upper(subject), sid = null, proof = 'cluster-drop:old', "
          "identity_status = 'incomplete'")
    out, _ = _enrol(aup, _challenge())
    assert out["account_id"] == first["account_id"] and not out["created"]
    # the stored row itself was updated (6a): the SID filled, the proof and the status renewed
    assert _psql("select issuer, subject, sid, proof, identity_status from scheme_identities") == \
        [("Staff.Main.EXAMPLE.edu", GUID.upper(), SID, "cluster-drop:cluster1", "complete")]
    _invariants(accounts=1, active_tokens=1)


@pytest.mark.parametrize("bad", [{"guid": "S-1-5-21-555"}, {"sid": "not a sid"}, {"sid": "S-1-5-21-1 or 1=1"},
                                 {"reason": "   "}, {"guid": GUID.replace("-", "")}, {"guid": "{" + GUID + "}"},
                                 {"guid": GUID[:-1] + "-"}, {"sid": "S-1-5-21--77"}, {"sid": "S-1-5-021-77"},
                                 {"sid": "S-1-5"}, {"sid": "S-1-5-21-4294967296"}],
                         ids=["guid", "sid", "sid-suffix", "reason", "guid-no-hyphens", "guid-braces",
                              "guid-hyphen-placement", "sid-empty-part", "sid-leading-zero", "sid-no-subauthority",
                              "sid-subauthority-over-32-bit"])
def test_a_resolution_needs_a_well_formed_identity_and_a_reason(aup, monkeypatch, capsys, tmp_path, bad):
    """F5 (r5), follow-up 4: the approved GUID and SID are in the directory's canonical form
    (also forms the probe accepts but never reports: no hyphens, braces, empty or zero-padded
    SID parts); the CLI refuses before it asks for confirmation, and nothing changes."""
    from llm_gateway import scheme_cli as CLI
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    with pytest.raises(ValueError):
        _resolve(alice["account_id"], **{"sid": SID_X, **bad})
    monkeypatch.setattr(CLI, "_dsn", lambda args: DSN)
    monkeypatch.setattr(CLI, "_actor", lambda: "admin:test")
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked to confirm a malformed resolution"))
    args = SimpleNamespace(account="alice", issuer=None,
                           values=_values_file(tmp_path, guid=bad.get("guid", GUID), sid=bad.get("sid", SID_X)),
                           reason=bad.get("reason", "ticket 3"), yes=False)
    assert CLI.cmd_identity_resolve(None, args) == 2
    assert "REFUSED" in capsys.readouterr().err
    assert _resolutions() == [] and _psql("select subject, sid from scheme_identities") == [(GUID, SID)]


def test_the_canonical_forms_the_directory_reports_are_accepted():
    from llm_gateway.db import scheme as S
    for guid, sid in ((GUID, SID), (GUID.upper(), "s-1-5-21-0-0-0-9000"), (GUID3, "S-1-5-21-4294967295-1-500"),
                      (GUID4, "S-1-0-0"), (GUID2, None)):
        S.check_resolution(guid, sid, "ticket 1")


# ------------------------------------------------------------------ review of c96179a (follow-ups 1, 2, 6)
def test_the_nightly_status_does_not_overwrite_a_confirmation_made_while_it_asks_the_heads(aup):
    """Follow-up 1 (x1): night 1 stored sid_conflict; the operator confirms the stored identity
    (same GUID and SID) while night 2, one head still stale, asks the heads. That run computed
    sid_conflict from the status it read: the confirmation stands, and the run counts nothing.
    The next run judges the identity as resolved."""
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    good, stale = {"alice": _el()}, {"alice": _el(sid=SID_B)}
    _nightly({"cluster1": Head(good), "cluster2": Head(stale)})
    assert _psql("select identity_status from scheme_identities")[0][0] == "sid_conflict"
    confirm = lambda: _resolve_a(alice["account_id"], reason="ticket 8: cluster2 cache fixed")  # noqa: E731
    res = _nightly({"cluster1": _ResolvesWhileAsked(good, confirm), "cluster2": Head(stale)})
    assert res["identity"] == {"changed": 0, "sid_conflict": 0} and res["identity_changed"] == 0
    assert _psql("select sid, identity_status, identity_status_detail from scheme_identities") == \
        [(SID, "complete", "operator resolution: ticket 8: cluster2 cache fixed")]
    assert _psql("select count(*) from scheme_audit where action = 'identity.status'")[0][0] == 1  # night 1 only
    res = _nightly({"cluster1": Head(good), "cluster2": Head(good)})
    assert res["identity"] == {"changed": 0, "sid_conflict": 0}
    assert _psql("select identity_status from scheme_identities")[0][0] == "complete"


_SPELLINGS = (ISSUER, "Staff.Main.EXAMPLE.edu")


def _case_variant_accounts(*accounts):
    """Accounts whose AD identities differ only in the issuer's case, as code before the
    issuer-case fix could leave them (r1; the runbook's pre-deploy check finds them).
    accounts = [(username, sid, status)], in the order a lookup must find them: the first gets
    the spelling the store's collation sorts first and is stored first, so an index scan and a
    sequential scan both find it first. Returns the account ids in that order."""
    spellings = [r[0] for r in _psql("select x from unnest(%s::text[]) x order by x", (list(_SPELLINGS),))]
    ids = []
    for (username, sid, status), issuer in zip(accounts, spellings):
        aid = str(uuid.uuid4())
        _psql("insert into scheme_accounts (account_id, username, last_token_change_revision) values (%s, %s, 0)",
              (aid, username))
        _psql("insert into scheme_identities (kind, issuer, subject, account_id, sid, proof, identity_status) "
              "values ('ad', %s, %s, %s, %s, 'cluster-drop:old', %s)", (issuer, GUID, aid, sid, status))
        ids.append(aid)
    return ids


_IDENTITY_ROWS = ("select account_id::text, issuer, subject, sid, proof, identity_status, identity_status_detail, "
                  "verified_at from scheme_identities order by account_id")


def _rows_of(aid):
    return [r for r in _psql(_IDENTITY_ROWS) if r[0] == aid]


@pytest.mark.parametrize("found_first", ["with-sid", "without-sid"])
def test_an_enrolment_never_writes_another_accounts_case_variant_identity(aup, found_first):
    """Follow-ups 2 (x2) and new 2/5: enrolment's lookup ignores case; the row it finds first
    is forced. Its identity update is bound to that account; filling a NULL SID that the other
    account's case variant holds is refused (sid_in_use), as for any other holder."""
    rows = {"with-sid": ("alice", SID, "complete"), "without-sid": ("alice.old", None, "incomplete")}
    first, other = _case_variant_accounts(rows[found_first], rows[{"with-sid": "without-sid",
                                                                   "without-sid": "with-sid"}[found_first]])
    before = {a: _rows_of(a) for a in (first, other)}
    if found_first == "with-sid":
        out, _ = _enrol(aup, _challenge(), invitations=False)
        assert out["account_id"] == first and not out["created"]
        assert _rows_of(first) != before[first]
    else:
        assert _refused(lambda: _enrol(aup, _challenge(), invitations=False)) == "sid_in_use"
        assert _rows_of(first) == before[first]
    assert _rows_of(other) == before[other]


@pytest.mark.parametrize("found_first", ["own", "other"])
@pytest.mark.parametrize("change", ["confirm", "rekey"])
def test_a_resolution_never_writes_another_accounts_case_variant_identity(aup, change, found_first):
    """Follow-ups 2 (x2b) and new 5: the resolution reads and writes only the identity of the
    account it names, whichever row a lookup finds first; the other account's row stays."""
    own, other = ("alice", SID, "sid_conflict"), ("alice.old", SID_B, "complete")
    ids = _case_variant_accounts(*((own, other) if found_first == "own" else (other, own)))
    aid, bid = ids if found_first == "own" else ids[::-1]
    before = _rows_of(bid)
    out = _resolve(aid, guid=GUID3 if change == "rekey" else GUID, sid=SID_X if change == "rekey" else SID)
    assert out["identity_status"] == "complete"
    assert _rows_of(bid) == before
    assert _psql("select subject, sid from scheme_identities where account_id = %s", (aid,)) == \
        [(GUID3, SID_X) if change == "rekey" else (GUID, SID)]


def test_a_sid_held_by_another_accounts_case_variant_is_never_given_by_a_resolution(aup):
    """New 2 (n2): the SID-holder check excludes the account's own identity by account, not by
    GUID, so another account's case-variant row holding the SID refuses the resolution."""
    from llm_gateway.db import scheme as S
    aid, bid = _case_variant_accounts(("alice", SID, "complete"), ("alice.old", SID_X, "complete"))
    with pytest.raises(S.SchemeRefused) as e:
        _resolve(aid, sid=SID_X)
    assert e.value.reason == "sid_in_use" and e.value.detail["held_by_account"] == bid
    assert _psql("select count(*) from scheme_identities where sid = %s", (SID_X,))[0][0] == 1


def test_a_released_sid_is_refused_to_a_code_started_before_the_release(aup):
    """6b: `--sid none` on a closed account records the release; a new account claiming that
    SID from a code started before it is stale, from a later code it is created."""
    from llm_gateway.db import scheme as S
    _invite("alice", "carol")
    alice, _ = _enrol(aup, _challenge())
    aid = alice["account_id"]
    early = _challenge(session="sc", username="carol")
    assert _run(S.close_account(DSN, aid, actor="t", reason="left"))
    out = _resolve(aid, sid=None, reason="released for the person's new account (ticket 13)")
    assert _psql("select kind, value, revision from scheme_identity_releases") == [("sid", SID, out["revision"])]
    assert _refused(lambda: _enrol(aup, early, session="sc", username="carol", subject=GUID3, sid=SID)) == \
        "changed_since_start"
    c, _ = _enrol(aup, _challenge(session="sc", username="carol"), session="sc", username="carol", subject=GUID3,
                  sid=SID)
    assert c["created"]


def test_the_nightly_status_does_not_overwrite_two_resolutions_that_end_where_the_run_read(aup):
    """New 1 (n1, ABA): the operator changes the SID and changes it back (a typo corrected)
    while the run asks the heads; GUID, SID and status equal what the run read, but the status
    time does not: the operator's final decision stands."""
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    aid = alice["account_id"]

    async def typo_then_fix():
        await _resolve_a(aid, sid=SID_X, reason="ticket 9 (typo)")
        await _resolve_a(aid, expect_sid=SID_X, sid=SID, reason="ticket 9: the stored SID confirmed by ITS")
    res = _nightly({"cluster1": _ResolvesWhileAsked({"alice": _el()}, typo_then_fix),
                    "cluster2": Head({"alice": _el(sid=SID_B)})})
    assert res["identity"] == {"changed": 0, "sid_conflict": 0}
    assert _psql("select sid, identity_status, identity_status_detail from scheme_identities") == \
        [(SID, "complete", "operator resolution: ticket 9: the stored SID confirmed by ITS")]


def test_a_reenrolment_under_a_new_name_during_the_run_is_not_suspended_by_the_old_names_verdict(aup):
    """Old 3 (x4): the directory renamed alice; the run asks the heads about "alice" (no such
    account: ineligible) while she re-enrols as "alice.new". The verdict for the old name is
    not applied to the account now named alice.new; the next run judges the new name."""
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    el = _el("alice.new")

    async def reenrol():
        code = await _challenge_a(session="s2", username="alice.new")
        out, _ = await _enrol_a(aup, code, session="s2", username="alice.new")
        assert out["account_id"] == alice["account_id"]
    res = _nightly({"cluster1": _ResolvesWhileAsked({"alice.new": el}, reenrol), "cluster2": Head({"alice.new": el})})
    assert (res["suspended"], res["identity_changed"]) == (0, 1)
    assert _psql("select username, susp_eligibility from scheme_accounts") == [("alice.new", None)]
    assert _psql("select count(*) from scheme_tokens where revoked_at is null")[0][0] == 1
    res = _nightly({"cluster1": Head({"alice.new": el}), "cluster2": Head({"alice.new": el})})
    assert (res["suspended"], res["identity_changed"]) == (0, 0)
    assert _psql("select username, susp_eligibility from scheme_accounts") == [("alice.new", None)]


@pytest.mark.parametrize("ddl,ok", [
    ("create trigger scheme_tokens_change_ins after insert on scheme_tokens for each statement "
     "execute function scheme_token_change_v15()", False),
    ("create trigger scheme_tokens_change_ins after update on scheme_tokens for each row "
     "execute function scheme_token_change_v15()", False),
    ("create trigger scheme_tokens_change_rev after update of last_used_at on scheme_tokens for each row "
     "when (old.revoked_at is distinct from new.revoked_at) execute function scheme_token_change_v15()", False),
    ("create trigger scheme_tokens_change_del before delete on scheme_tokens for each row "
     "execute function scheme_token_change_v15()", False),
    ("create trigger scheme_tokens_change_rev after update on scheme_tokens for each row "
     "when (old.revoked_at is distinct from new.revoked_at) execute function scheme_token_change_v15()", True),
], ids=["ins-statement-level", "ins-on-update", "rev-on-another-column", "del-before", "rev-on-every-column"])
def test_the_guard_checks_each_triggers_type(scratch, ddl, ok):
    """Old 6c: a trigger recreated by hand under the released name and function but of
    another type (statement-level, another event, BEFORE, another column) is refused."""
    from llm_gateway.db import scheme as S
    dsn = scratch(version=15)
    name = ddl.split()[2]
    _q(dsn, f"drop trigger {name} on scheme_tokens")
    _q(dsn, ddl)
    why = _run(S.scheme_guard(dsn))
    assert why is None if ok else "not of the released type" in why


# ------------------------------------------------------------------ release fix (FU1): the status time
async def _session_settings():
    from llm_gateway.db import scheme as S
    async with await S._conn(DSN) as con:
        cur = await con.execute("select current_setting('DateStyle'), current_setting('TimeZone')")
        return await cur.fetchone()


@pytest.mark.parametrize("datestyle,tz", [("SQL,DMY", "America/St_Johns"), ("Postgres,MDY", "Asia/Kathmandu"),
                                          ("German", "Etc/UTC"), ("ISO,YMD", "Pacific/Chatham")])
def test_the_nightly_run_does_not_depend_on_the_sessions_datestyle_or_time_zone(aup, monkeypatch, datestyle, tz):
    """FU1: the status time goes to the run and back as an exact number, so a store whose
    DateStyle is not ISO (psycopg reads a timestamptz only in ISO) still runs every night."""
    from llm_gateway.db import scheme as S
    _invite("alice")
    _enrol(aup, _challenge())
    monkeypatch.setattr(S, "_OPTIONS", f"{S._OPTIONS} -c datestyle={datestyle} -c timezone={tz}")
    shown, zone = _run(_session_settings())
    assert (shown.split(",")[0], zone) == (datestyle.split(",")[0], tz)          # the session really uses them
    res = _nightly({"cluster1": Head({"alice": _el()}), "cluster2": Head({"alice": _el(sid=SID_B)})})
    assert res["identity"] == {"changed": 1, "sid_conflict": 1}
    assert _psql("select identity_status from scheme_identities") == [("sid_conflict",)]


@pytest.mark.parametrize("move,changed", [("+ interval '1 microsecond'", 0), ("- interval '1 microsecond'", 0),
                                          ("", 1)], ids=["later", "earlier", "unchanged"])
def test_the_status_time_is_compared_to_the_microsecond(aup, move, changed):
    """FU1: a status time moved by one microsecond after the run read it is a change (the
    write is skipped); the same time is not."""
    _invite("alice")
    _enrol(aup, _challenge())

    async def touch():
        _psql(f"update scheme_identities set identity_status_at = identity_status_at {move}")
    res = _nightly({"cluster1": _ResolvesWhileAsked({"alice": _el()}, touch), "cluster2": Head({"alice": _el(sid=SID_B)})})
    assert res["identity"] == {"changed": changed, "sid_conflict": changed}
    assert _psql("select identity_status from scheme_identities") == [("sid_conflict" if changed else "complete",)]


def test_a_legacy_identity_without_a_status_time_is_still_judged(aup):
    """FU1: a NULL status time (a row from before the status) is read and compared as NULL."""
    _invite("alice")
    _enrol(aup, _challenge())
    _psql("update scheme_identities set identity_status_at = null")
    res = _nightly({"cluster1": Head({"alice": _el()}), "cluster2": Head({"alice": _el(sid=SID_B)})})
    assert res["identity"] == {"changed": 1, "sid_conflict": 1}


# ------------------------------------------------------------------ readiness package: DateStyle (R1), FU2
@pytest.mark.parametrize("style", ["SQL, DMY", "German", "Postgres, MDY"])
def test_the_store_answers_the_same_whatever_the_databases_datestyle(scratch, style):
    """R1: the store pins DateStyle to ISO on its own connections. On a database whose default
    is not ISO, every path that reads a raw timestamptz still gives the store's answer: an
    enrolment onto a closed account is refused (account_closed, the challenge retired, one
    refusal audit), a closed account's SID is released, re-activating the policy in force or a
    retired one gives 0 / aup_version_retired, and the token snapshot loads with a closed
    account's unrevoked token. The nightly run still writes the status."""
    import psycopg
    from psycopg.conninfo import conninfo_to_dict
    from llm_gateway import scheme as sch
    from llm_gateway import enrolment as enr
    from llm_gateway.db import scheme as S
    dsn = scratch(version=15)
    db = conninfo_to_dict(dsn)["dbname"]
    _q(dsn, f"alter database \"{db}\" set datestyle = '{style}'")
    _q(dsn, f"alter database \"{db}\" set timezone = 'Asia/Kathmandu'")
    with psycopg.connect(dsn) as c:                                  # the database's own default
        assert not c.execute("show datestyle").fetchone()[0].startswith("ISO")
    _run(S.add_aup_version(dsn, "v1", "policy", actor="t"))
    assert _run(S.activate_aup(dsn, "v1", actor="t")) == 0
    aup_ = {"version": "v1", "sha256": S.aup_sha256("policy")}
    alice, _ = _run(_enrol_a(aup_, _run(_challenge_a(dsn=dsn)), invitations=False, dsn=dsn))
    bob, _ = _run(_enrol_a(aup_, _run(_challenge_a(session="s2", username="bob", dsn=dsn)), session="s2",
                           username="bob", subject=GUID2, invitations=False, dsn=dsn))
    res = _run(enr.recheck_all(None, dsn, {"cluster1": Head({"alice": _el(), "bob": _el("bob", GUID2)}),
                                           "cluster2": Head({"alice": _el(sid=SID_B), "bob": _el("bob", GUID2)})},
                               actor="t"))
    assert res["identity"] == {"changed": 1, "sid_conflict": 1}
    assert _run(S.close_account(dsn, bob["account_id"], actor="t", reason="left"))
    code = _run(_challenge_a(session="s3", username="bob", dsn=dsn))
    with pytest.raises(S.SchemeRefused) as e:
        _run(_enrol_a(aup_, code, session="s3", username="bob", subject=GUID2, invitations=False, dsn=dsn))
    assert e.value.reason == "account_closed"
    assert _q(dsn, "select consumed_at is not null, refusal_reason from scheme_challenges where code_hash = %s",
              (sch.token_hash(code),)) == [(True, "account_closed")]
    assert [json.loads(r[0])["reason"] for r in _q(dsn, "select detail::text from scheme_audit "
                                                        "where action = 'enrolment.refuse'")] == ["account_closed"]
    out = _run(S.resolve_identity(dsn, account_id=bob["account_id"], issuer=ISSUER, expect_guid=GUID2,
                                  expect_sid=sid_for(GUID2), guid=GUID2, sid=None, reason="left", actor="admin:t"))
    assert out["identity_status"] == "incomplete"
    assert _q(dsn, "select sid from scheme_identities where subject = %s", (GUID2,)) == [(None,)]
    assert _run(S.activate_aup(dsn, "v1", actor="t")) == 0                # the version in force
    _run(S.add_aup_version(dsn, "v2", "policy 2", actor="t"))
    _run(S.activate_aup(dsn, "v2", actor="t"))
    with pytest.raises(S.SchemeRefused) as e:
        _run(S.activate_aup(dsn, "v1", actor="t"))                        # retired
    assert e.value.reason == "aup_version_retired"
    _q(dsn, "update scheme_accounts set closed_at = now() where account_id = %s", (alice["account_id"],))  # out of band
    _, rows = _run(S.load_snapshot(dsn))
    assert [(r["username"], r["closed_at"] is not None) for r in rows] == [("alice", True)]


_OFF = {"outcome": "ineligible", "detail": "account disabled"}


def test_a_same_name_reenrolment_during_the_run_is_not_suspended_by_the_runs_older_verdict(aup):
    """FU2: the heads said alice was disabled; while the run asked, she re-enrolled (the
    enrolment's own check found her eligible). The run's older verdict is not applied to the
    token issued on that fresher evidence; a fresh run's verdict still suspends."""
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    off = _el(**_OFF)

    async def reenrol():
        out, _ = await _enrol_a(aup, await _challenge_a(session="s2"), session="s2")
        assert out["account_id"] == alice["account_id"]
    res = _nightly({"cluster1": _ResolvesWhileAsked({"alice": off}, reenrol), "cluster2": Head({"alice": off})})
    assert (res["suspended"], res["token_changed"], res["identity_changed"]) == (0, 1, 0)
    assert _psql("select susp_eligibility from scheme_accounts") == [(None,)]
    assert _psql("select count(*) from scheme_tokens where revoked_at is null")[0][0] == 1
    res = _nightly({"cluster1": Head({"alice": off}), "cluster2": Head({"alice": off})})
    assert (res["suspended"], res["token_changed"]) == (1, 0)
    assert _psql("select susp_eligibility from scheme_accounts") == [("account disabled",)]


def test_a_rename_and_return_during_the_run_is_not_suspended_by_the_runs_older_verdict(aup):
    """FU2: renamed to alice.new and back to alice while the run asked about "alice": the
    name and GUID end where the run read them, but her token changed twice, so the verdict
    is skipped (the name check alone missed this)."""
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    off = _el(**_OFF)

    async def away_and_back():
        await _enrol_a(aup, await _challenge_a(session="s2", username="alice.new"), session="s2", username="alice.new")
        out, _ = await _enrol_a(aup, await _challenge_a(session="s3"), session="s3")
        assert out["account_id"] == alice["account_id"]
    res = _nightly({"cluster1": _ResolvesWhileAsked({"alice": off}, away_and_back), "cluster2": Head({"alice": off})})
    assert (res["suspended"], res["token_changed"], res["identity_changed"]) == (0, 1, 0)
    assert _psql("select username, susp_eligibility from scheme_accounts") == [("alice", None)]


@pytest.mark.parametrize("first", ["enrolment", "run"])
def test_the_runs_verdict_and_a_reenrolment_queue_in_either_order(aup, first):
    """FU2, forced: the run's ineligible verdict (computed before) and a same-name
    re-enrolment wait on the revision row in either order. Enrolment first: the verdict is
    skipped (token_changed). Run first: the verdict applies, then the enrolment's fresher
    evidence clears it. Either way alice ends unsuspended with exactly the new token."""
    from llm_gateway.db import scheme as S
    _invite("alice")
    alice, _ = _enrol(aup, _challenge())
    a = _run(S.accounts_for_recheck(DSN))[0]
    verdict = [{"account_id": a["account_id"], "username": a["username"], "cluster": "all", **_OFF,
                "subject": a["subject"], "token_revision": a["token_revision"]}]
    code = _challenge(session="s2")

    async def scenario():
        t = await _blocker()
        await t.execute("update scheme_revision set revision = revision where id = 1")
        order = ["enrolment", "run"] if first == "enrolment" else ["run", "enrolment"]
        tasks = {}
        for i, which in enumerate(order, 1):
            tasks[which] = asyncio.create_task(_enrol_a(aup, code, session="s2") if which == "enrolment"
                                               else S.apply_eligibility_run(DSN, verdict, actor="t"))
            await _until(WAITING, lambda n, i=i: n == i)
        await t.commit()
        await t.close()
        await asyncio.gather(*tasks.values())
        return tasks["run"].result(), tasks["enrolment"].result()[1]
    res, token = _run(scenario())
    assert (res["suspended"], res["token_changed"]) == ((0, 1) if first == "enrolment" else (1, 0))
    assert _psql("select susp_eligibility from scheme_accounts") == [(None,)]
    from llm_gateway import scheme as sch
    assert _psql("select prefix from scheme_tokens where revoked_at is null") == [(sch.token_prefix(token),)]


def test_another_accounts_token_change_during_the_run_holds_back_only_its_own_verdict(aup):
    """FU2: bob's token is revoked while the run asks; alice's verdict, computed for an account
    that did not change, is applied (suspended) and only bob's is skipped."""
    from llm_gateway.db import scheme as S
    _invite("alice", "bob")
    _enrol(aup, _challenge())
    bob, _ = _enrol(aup, _challenge(session="s2", username="bob"), session="s2", username="bob", subject=GUID2)

    async def revoke_bob():
        assert await S.revoke_token(DSN, actor="t", reason="lost", account_id=bob["account_id"])
    heads = {"alice": _el(**_OFF), "bob": _el("bob", GUID2)}
    res = _nightly({"cluster1": _ResolvesWhileAsked(heads, revoke_bob), "cluster2": Head(heads)})
    assert (res["suspended"], res["token_changed"], res["identity_changed"]) == (1, 1, 0)
    assert dict(_psql("select username, susp_eligibility from scheme_accounts")) == \
        {"alice": "account disabled", "bob": None}


# ------------------------------------------------------------------ v0.8.0: identity values out of logs and argv
# (review of 3ac4274, item 2): the log names an account by number and a reason; the values stay in the audit
def test_no_alert_or_resolution_log_carries_a_guid_sid_or_another_persons_name(aup, caplog):
    caplog.set_level(logging.DEBUG)
    _invite("alice", "bob")
    _verify_refused(aup, Head(proof=_proof()), Head({"alice": _el(guid=GUID2)}))              # identity_conflict
    _verify(aup, Head(proof=_proof()), Head({"alice": _el()}))                                 # alice enrols
    _verify_refused(aup, Head(proof=_proof(sid=SID_B)), Head({"alice": _el(sid=SID_B)}))       # sid_mismatch
    (aid, alice_sid), = _psql("select account_id::text, sid from scheme_identities")
    code = _challenge(session="sb", username="bob")
    assert _refused(lambda: _enrol(aup, code, session="sb", username="bob", subject=GUID2, sid=alice_sid)) == "sid_in_use"
    _nightly({"cluster1": Head({"alice": _el(sid=SID_X)}), "cluster2": Head({"alice": _el(sid=SID_X)})})   # sid_conflict
    assert _psql("select identity_status from scheme_identities")[0][0] == "sid_conflict"
    _resolve(aid, expect_sid=alice_sid, sid=alice_sid, reason="ticket 12: stored SID confirmed")
    msgs = [r.getMessage() for r in caplog.records if r.name.startswith("llm_gateway")]
    alerts = [m for m in msgs if "ALERT" in m]
    assert len(alerts) >= 5 and any("resolved by" in m for m in msgs)          # every path above logged
    values = (GUID, GUID2, alice_sid, SID_B, SID_X, sid_for(GUID2))
    leaked = [(m, v) for m in msgs for v in values if v.lower() in m.lower()]
    assert leaked == []
    assert not [m for m in alerts if "alice" in m or "bob" in m]
    assert any(aid in m for m in alerts if "sid_in_use" in m or "already held" in m)   # the operator still gets the account


def test_identity_resolve_takes_no_identity_value_on_its_command_line(aup, monkeypatch, capsys, tmp_path):
    import argparse
    from llm_gateway import scheme_cli as CLI
    p = argparse.ArgumentParser()
    CLI.add_parsers(p.add_subparsers(dest="cmd"))
    for flag in ("--guid", "--sid", "--expect-guid", "--expect-sid"):
        with pytest.raises(SystemExit):
            p.parse_args(["scheme", "identity-resolve", "alice", "--reason", "r", flag, GUID])
    assert p.parse_args(["scheme", "identity-resolve", "alice", "--reason", "r", "--values", "f"]).values == "f"
    _invite("alice")
    _enrol(aup, _challenge())
    monkeypatch.setattr(CLI, "_dsn", lambda args: DSN)
    monkeypatch.setattr(CLI, "_actor", lambda: "admin:test")
    f = _values_file(tmp_path, sid=SID_X)
    import os
    os.chmod(f, 0o644)
    args = SimpleNamespace(account="alice", issuer=None, values=f, reason="ticket 13", yes=True)
    with pytest.raises(SystemExit, match="chmod 600"):
        CLI.cmd_identity_resolve(None, args)
    os.chmod(f, 0o600)
    with open(f, "w") as fh:
        json.dump({"guid": GUID, "sid": SID_X}, fh)
    with pytest.raises(SystemExit, match="exactly the string keys"):
        CLI.cmd_identity_resolve(None, args)
    assert _resolutions() == []
    # without --values the four values are asked for, then the two confirmations
    answers = iter([GUID, SID, GUID, SID_X, "yes", "CONFIRM"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    args = SimpleNamespace(account="alice", issuer=None, values=None, reason="ticket 13", yes=False)
    capsys.readouterr()
    assert CLI.cmd_identity_resolve(None, args) == 0
    out = capsys.readouterr()
    assert "GUID unchanged, SID CHANGES" in out.out
    assert not [v for v in (GUID, SID, SID_X) if v in out.out + out.err]
    [d] = _resolutions()
    assert d["new"]["sid"] == SID_X                                       # the values reached the audit
