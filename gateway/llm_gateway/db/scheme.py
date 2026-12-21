"""Phase B (B1) -- the scheme account store (schema v9). Postgres is its only home.

Same conventions as db/leases.py: a short-lived connection per call with a hard connect
timeout, and every failure surfaces as SchemeStoreError -- "the store cannot be read" is
never confused with "no such token". Callers on the request path never await this
module: auth reads the in-memory SchemeCache (llm_gateway/scheme.py), which a background
task refreshes from read_revision / load_snapshot.

Every mutation that changes what a token verifies to (issue, revoke, suspend, close)
runs in ONE transaction that also bumps scheme_revision and writes scheme_audit, so a
cache that has seen revision N has seen every change up to N. Audit rows never hold a
token, a challenge code or a session secret: hashes stay in their own tables, the audit
carries the 12-character token prefix at most.

Lock order (v15, AD plan rev 3.4 C1), the same on every write path: the policy lock, then
the identity lock (pg_advisory_xact_lock on ('ad', issuer, GUID): every path that issues,
replaces or revokes a token holds it, also for an identity that does not exist yet; a path
that needs two takes them in sorted order), then the SID lock (('ad', issuer, SID), taken
by enrolment and operator identity resolution only, sorted when there are two), then the
scheme_revision row, and only then account, identity, challenge and token rows. Paths that
always bump take the row by bumping first; paths that bump only on a change lock it first (_revision_lock).
Since v15 a trigger on scheme_tokens bumps the revision and records the account's
last_token_change_revision for any writer, so token changes also follow commit order when
older code writes. Older code locks in a different order: a mixed old/new deadlock is
aborted by Postgres (fails closed, 503); mixed-version scheme writes are prohibited anyway
(C3, the internal scheme-pilot runbook).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from typing import Optional

log = logging.getLogger("llm_gateway.db.scheme")
CONNECT_TIMEOUT = 3
# Server-side bounds on every scheme connection (review of 7f2d5a1, finding 3: a challenge
# insert waited on a lock with no deadline; connect_timeout covers only the connect). A
# lock wait past LOCK_TIMEOUT or a statement past STATEMENT_TIMEOUT fails the statement,
# the transaction rolls back and the caller gets SchemeStoreError (-> 503). Request paths
# add their own asyncio deadline on top (enrolment.DB_SECONDS).
LOCK_TIMEOUT_MS = 3000
STATEMENT_TIMEOUT_MS = 10000
IDLE_IN_TRANSACTION_MS = 20000
# DateStyle is pinned to ISO for this connection only: psycopg reads a raw timestamptz (a
# closed_at, an AUP's active_from) only in ISO, and the store's own default may differ.
_OPTIONS = (f"-c lock_timeout={LOCK_TIMEOUT_MS} -c statement_timeout={STATEMENT_TIMEOUT_MS} "
            f"-c idle_in_transaction_session_timeout={IDLE_IN_TRANSACTION_MS} -c datestyle=ISO")
# Policy activation and everything that reads "the version in force" inside a write
# transaction serialise on this advisory lock: activation takes it exclusively, enrolment
# and acceptance share it (finding 2: an activation committing mid-enrolment let a token
# be issued with only the retired version accepted).
_AUP_LOCK_KEY = "llmgw:scheme:aup"
SUSPENSION_KINDS = ("eligibility", "administrative", "aup")


class SchemeStoreError(Exception):
    """Store unreachable or a statement failed. Never 'not found' / 'refused'."""


class SchemeRefused(Exception):
    """A request the store answered and refused. `reason` is a stable code for the
    caller (and its tests); user-facing wording is the caller's job and must stay
    enumeration-safe (the same reply whether or not an account exists)."""

    def __init__(self, reason: str, detail: Optional[dict] = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail or {}               # operator records only (audit, alert), never the person


async def _conn(dsn: str, *, autocommit: bool = True):
    import psycopg
    return await psycopg.AsyncConnection.connect(dsn, autocommit=autocommit, connect_timeout=CONNECT_TIMEOUT,
                                                 application_name="llm-gateway:scheme", options=_OPTIONS)


def _err(e: Exception) -> SchemeStoreError:
    return SchemeStoreError((str(e).splitlines() or [type(e).__name__])[0][:300])


async def _bump(con) -> int:
    cur = await con.execute("update scheme_revision set revision = revision + 1 where id = 1 returning revision")
    return (await cur.fetchone())[0]


async def _aup_lock(con, *, exclusive: bool) -> None:
    fn = "pg_advisory_xact_lock" if exclusive else "pg_advisory_xact_lock_shared"
    await con.execute(f"select {fn}(hashtextextended(%s, 0))", (_AUP_LOCK_KEY,))


async def _identity_lock(con, kind: str, issuer: str, subject: str) -> None:
    """C1: one person's token changes are serialised, whether or not the account exists yet."""
    key = f"llmgw:scheme:identity:{kind}:{issuer.lower()}:{subject.lower()}"
    await con.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))


def _norm_sid(sid) -> Optional[str]:
    return (sid or "").strip().upper() or None


async def _sid_lock(con, issuer: str, sid: str) -> None:
    """Item 5: one SID is checked and claimed by one transaction at a time."""
    key = f"llmgw:scheme:sid:ad:{issuer.lower()}:{sid.upper()}"
    await con.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))


async def _sid_holder(con, issuer: str, sid: str, *, account_id: Optional[str]) -> Optional[tuple]:
    """(account_id, GUID) of an AD identity of this issuer on another account that holds `sid`
    (any spelling of the issuer; closed accounts included), or None. account_id None (a new
    account) excludes nothing. Call under _sid_lock."""
    cur = await con.execute("select account_id, subject from scheme_identities "
                            "where kind = 'ad' and lower(issuer) = lower(%s) and upper(btrim(sid)) = %s "
                            "and account_id is distinct from %s::uuid order by subject limit 1",
                            (issuer, sid, account_id))
    r = await cur.fetchone()
    return None if r is None else (str(r[0]), r[1])


async def _lock_account_identity(con, account_id: str) -> None:
    cur = await con.execute("select kind, issuer, subject from scheme_identities "
                            "where account_id = %s and kind = 'ad'", (account_id,))
    for kind, issuer, subject in await cur.fetchall():
        await _identity_lock(con, kind, issuer, subject)


async def _revision_lock(con) -> None:
    """The revision row, locked without a bump, by paths that bump only when they change something."""
    await con.execute("select revision from scheme_revision where id = 1 for update")


async def _read_revision(con) -> int:
    cur = await con.execute("select revision from scheme_revision where id = 1")
    return int((await cur.fetchone())[0])


async def _audit(con, actor: str, action: str, *, account_id=None, token_prefix=None, detail=None) -> None:
    await con.execute("insert into scheme_audit (actor, action, account_id, token_prefix, detail) "
                      "values (%s, %s, %s, %s, %s::jsonb)",
                      (actor, action, account_id, token_prefix, json.dumps(detail or {}, sort_keys=True)))


# ----------------------------------------------------------------- verification reads
async def read_revision(dsn: str) -> int:
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("select revision from scheme_revision where id = 1")
            r = await cur.fetchone()
            if r is None:
                raise SchemeStoreError("scheme_revision is empty (schema v9 not applied?)")
            return int(r[0])
    except SchemeStoreError:
        raise
    except Exception as e:
        raise _err(e) from e


_TOKENS_SQL = """
    select t.hash, t.prefix, t.account_id, a.username, extract(epoch from t.expires_at)::float8,
           a.susp_eligibility, a.susp_administrative, a.susp_aup, a.closed_at
      from scheme_tokens t join scheme_accounts a using (account_id)
     where t.revoked_at is null"""


def _token_rows(rows) -> list:
    return [{"hash": r[0], "prefix": r[1], "account_id": str(r[2]), "username": r[3], "expires_at": float(r[4]),
             "susp_eligibility": r[5], "susp_administrative": r[6], "susp_aup": r[7], "closed_at": r[8]}
            for r in rows]


async def load_active_tokens(dsn: str) -> list:
    """Every unrevoked token with its account's state (one per account at most).
    Expired tokens are included so the cache can say 'expired' rather than 'invalid'."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute(_TOKENS_SQL)
            return _token_rows(await cur.fetchall())
    except Exception as e:
        raise _err(e) from e


async def load_snapshot(dsn: str) -> tuple:
    """(revision, token rows) from ONE repeatable-read, read-only snapshot: the rows are
    exactly the state at that revision (the verification cache's input)."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            await con.execute("set transaction isolation level repeatable read, read only")
            cur = await con.execute("select revision from scheme_revision where id = 1")
            r = await cur.fetchone()
            if r is None:
                raise SchemeStoreError("scheme_revision is empty (schema v9 not applied?)")
            cur = await con.execute(_TOKENS_SQL)
            rows = _token_rows(await cur.fetchall())
            await con.rollback()
            return int(r[0]), rows
    except SchemeStoreError:
        raise
    except Exception as e:
        raise _err(e) from e


async def touch_tokens(dsn: str, used: list) -> None:
    """last_used_at for [(hash, epoch)]. Not a verification change: no revision bump."""
    if not used:
        return
    try:
        async with await _conn(dsn) as con:
            async with con.cursor() as cur:
                await cur.executemany(
                    "update scheme_tokens set last_used_at = greatest(coalesce(last_used_at, 'epoch'), to_timestamp(%s)) "
                    "where hash = %s", [(float(ts), h) for h, ts in used])
    except Exception as e:
        raise _err(e) from e


# ----------------------------------------------------------------- invitations (pilot)
async def invite(dsn: str, username: str, *, actor: str, note: str = "") -> bool:
    """True if a new or re-opened invitation now exists for `username`."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            cur = await con.execute("""
                insert into scheme_invitations (username, invited_by, note) values (%s, %s, %s)
                on conflict (username) do update set invited_by = excluded.invited_by, invited_at = now(),
                    note = excluded.note, revoked_at = null
                  where scheme_invitations.revoked_at is not null
                returning username""", (username, actor, note or None))
            made = (await cur.fetchone()) is not None
            if made:
                await _audit(con, actor, "invitation.create", detail={"username": username})
            await con.commit()
            return made
    except Exception as e:
        raise _err(e) from e


async def revoke_invitation(dsn: str, username: str, *, actor: str) -> bool:
    """Withdraws an unused invitation. An account already created is not affected
    (suspend it administratively instead)."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            cur = await con.execute("update scheme_invitations set revoked_at = now() "
                                    "where username = %s and revoked_at is null and used_at is null "
                                    "returning username", (username,))
            done = (await cur.fetchone()) is not None
            if done:
                await _audit(con, actor, "invitation.revoke", detail={"username": username})
            await con.commit()
            return done
    except Exception as e:
        raise _err(e) from e


async def list_invitations(dsn: str) -> list:
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("select username, invited_by, extract(epoch from invited_at)::float8, note, "
                                    "extract(epoch from used_at)::float8, extract(epoch from revoked_at)::float8 "
                                    "from scheme_invitations order by invited_at")
            return [{"username": r[0], "invited_by": r[1], "invited_at": r[2], "note": r[3],
                     "used_at": r[4], "revoked_at": r[5]} for r in await cur.fetchall()]
    except Exception as e:
        raise _err(e) from e


# ----------------------------------------------------------------- AUP versions
def aup_sha256(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


async def add_aup_version(dsn: str, version: str, body: str, *, actor: str) -> str:
    """Stores a version (not in force). Returns its sha256. A version's text never changes."""
    h = aup_sha256(body)
    try:
        async with await _conn(dsn, autocommit=False) as con:
            cur = await con.execute("select sha256 from scheme_aup_versions where version = %s", (version,))
            r = await cur.fetchone()
            if r is not None:
                if r[0] != h:
                    raise SchemeRefused("aup_version_exists_with_other_text")
                return h
            await con.execute("insert into scheme_aup_versions (version, sha256, body) values (%s, %s, %s)",
                              (version, h, body))
            await _audit(con, actor, "aup.add", detail={"version": version, "sha256": h})
            await con.commit()
            return h
    except SchemeRefused:
        raise
    except Exception as e:
        raise _err(e) from e


async def activate_aup(dsn: str, version: str, *, actor: str) -> int:
    """Puts `version` in force and retires the previous one. Every open account that has
    not accepted it is suspended for 'aup' until it does -- a new version is accepted
    before further use (PLAN 11a; review of 7f2d5a1, finding 2: this was optional and
    off by default). Returns how many accounts were suspended. Serialised against
    enrolment and acceptance by the policy lock, so no token is issued against the
    version being retired without the suspension seeing it."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            await _aup_lock(con, exclusive=True)
            await _bump(con)                     # lock order: the revision row before account rows
            cur = await con.execute("select active_from, retired_at from scheme_aup_versions where version = %s",
                                    (version,))
            r = await cur.fetchone()
            if r is None:
                raise SchemeRefused("aup_version_unknown")
            if r[1] is not None:
                raise SchemeRefused("aup_version_retired")
            if r[0] is not None:
                await con.rollback()             # already in force: nothing changes, not even the bump
                return 0
            await con.execute("update scheme_aup_versions set retired_at = now() "
                              "where active_from is not null and retired_at is null")
            await con.execute("update scheme_aup_versions set active_from = now() where version = %s", (version,))
            cur = await con.execute("""
                update scheme_accounts a set susp_aup = %s
                 where a.closed_at is null and a.susp_aup is null
                   and not exists (select 1 from scheme_aup_acceptances x
                                    where x.account_id = a.account_id and x.version = %s)""",
                                    (f"policy {version} not yet accepted", version))
            n = cur.rowcount
            await _audit(con, actor, "aup.activate", detail={"version": version, "suspended": n})
            await con.commit()
            return n
    except SchemeRefused:
        raise
    except Exception as e:
        raise _err(e) from e


async def active_aup(dsn: str) -> Optional[dict]:
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("select version, sha256, body from scheme_aup_versions "
                                    "where active_from is not null and retired_at is null")
            r = await cur.fetchone()
            return None if r is None else {"version": r[0], "sha256": r[1], "body": r[2]}
    except Exception as e:
        raise _err(e) from e


async def accept_aup(dsn: str, account_id: str, version: str, sha256: str, *, actor: str) -> None:
    """Records acceptance of the version IN FORCE (the text the person saw must hash to it)
    and lifts an 'aup' suspension."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            await _aup_lock(con, exclusive=False)
            await _revision_lock(con)
            await _accept_aup_tx(con, account_id, version, sha256)
            cur = await con.execute("update scheme_accounts set susp_aup = null "
                                    "where account_id = %s and susp_aup is not null returning 1", (account_id,))
            if await cur.fetchone():
                await _bump(con)
            await _audit(con, actor, "aup.accept", account_id=account_id, detail={"version": version})
            await con.commit()
    except SchemeRefused:
        raise
    except Exception as e:
        raise _err(e) from e


async def _accept_aup_tx(con, account_id, version, sha256) -> None:
    cur = await con.execute("select sha256 from scheme_aup_versions "
                            "where version = %s and active_from is not null and retired_at is null", (version,))
    r = await cur.fetchone()
    if r is None:
        raise SchemeRefused("aup_not_in_force")
    if r[0] != sha256:
        raise SchemeRefused("aup_text_mismatch")
    await con.execute("insert into scheme_aup_acceptances (account_id, version) values (%s, %s) "
                      "on conflict do nothing", (account_id, version))


# ----------------------------------------------------------------- enrolment challenges
async def create_challenge(dsn: str, *, code_hash: str, session_hash: str, username: str, purpose: str,
                           ttl_seconds: int, per_session_hour: int) -> None:
    """A single-use proof challenge bound to one browser session. Refused when the session
    has asked for too many in the last hour (SchemeRefused('rate_limited'))."""
    if purpose not in ("register", "replace"):
        raise ValueError(purpose)
    try:
        async with await _conn(dsn, autocommit=False) as con:
            # serialise one session's requests so the rate check cannot be raced
            await con.execute("select pg_advisory_xact_lock(hashtextextended(%s, 9))", (session_hash,))
            cur = await con.execute("select count(*) from scheme_challenges "
                                    "where session_hash = %s and created_at > now() - interval '1 hour'",
                                    (session_hash,))
            if (await cur.fetchone())[0] >= per_session_hour:
                raise SchemeRefused("rate_limited")
            # C1: the committed revision this challenge saw (read committed; any token change not
            # yet committed when it is read gets a larger value, see complete_enrolment)
            await con.execute("insert into scheme_challenges (code_hash, session_hash, username, purpose, expires_at, "
                              "revision_at_start) values (%s, %s, %s, %s, now() + make_interval(secs => %s), "
                              "(select revision from scheme_revision where id = 1))",
                              (code_hash, session_hash, username, purpose, int(ttl_seconds)))
            await con.commit()
    except SchemeRefused:
        raise
    except Exception as e:
        raise _err(e) from e


async def pending_challenge(dsn: str, *, code_hash: str, session_hash: str) -> Optional[dict]:
    """The unconsumed, unexpired challenge for (code, session), or None."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("select username, purpose, extract(epoch from expires_at)::float8 from scheme_challenges "
                                    "where code_hash = %s and session_hash = %s and consumed_at is null "
                                    "and expires_at > now()", (code_hash, session_hash))
            r = await cur.fetchone()
            return None if r is None else {"username": r[0], "purpose": r[1], "expires_at": float(r[2])}
    except Exception as e:
        raise _err(e) from e


# ----------------------------------------------------------------- enrolment (one transaction)
async def complete_enrolment(dsn: str, *, code_hash: str, session_hash: str, cluster: str, attested_uid: int,
                             username: str, issuer: str, subject: str, sid: Optional[str],
                             aup_version: str, aup_sha256_: str, invitations_required: bool,
                             new_token_hash: str, new_token_prefix: str, token_days: int,
                             expected_account_id: Optional[str] = None, actor: str = "self",
                             identity_notes: Optional[list] = None, retire: bool = True) -> dict:
    """The proven person gets their account (created on first enrolment) and a new token,
    and any previous token is revoked -- all or nothing.

    Preconditions the CALLER has established before calling: the proof file for this code
    was found on `cluster`, owned by `attested_uid`, whose name is `username`, and that name
    is eligible there now; (issuer, subject, sid) are the directory's answer for that name.

    Here, atomically: the challenge is consumed (single use, bound to the session and to the
    claimed name); a new account needs an open invitation (when required); a closed or
    administratively suspended account gets nothing; the policy in force is accepted;
    the eligibility flag is cleared (the caller just verified it); the token is issued.

    C1 (AD plan rev 3.4), stale attempts are refused: under the identity lock this
    transaction bumps scheme_revision BEFORE it checks anything, so a token change that has
    reached its trigger has committed and is seen. An existing account whose
    last_token_change_revision is above the challenge's revision_at_start changed after the
    challenge started (a second registration, a concurrent replacement, a revocation):
    refused 'changed_since_start', and the person starts again. A NULL on either side counts
    as changed (fail closed). Lost-token re-registration and a rename keep working: their
    account's last change predates the challenge. An operator identity resolution sets the
    account's revision too, and records the GUID or SID it took off the account
    (scheme_identity_releases): a NEW account with a released GUID or SID is not created from
    a challenge that started before the release, so a proof obtained before a re-key is
    refused under either GUID. The release record refuses only challenges that claim what was
    released; the resolution's retirement of pending challenges goes by the account's current
    name, so it can reach a code someone else started under that name (resolve_identity).

    C2, for an existing account: a reported SID that differs from the stored one is refused
    'sid_mismatch' and alerted, and the stored SID stays (only an operator resolution,
    resolve_identity, changes it); a missing reported SID keeps the stored one; a stored NULL
    is filled from a complete reported identity, audited. A new account is created only from a complete
    identity (the caller's combine_identity requires the GUID and the SID).

    Item 5 (AD follow-ups, 11-02): a SID is held by one AD identity of the issuer. A new
    account, or a NULL-SID fill, whose SID another identity (any GUID, closed accounts
    included) already holds is refused 'sid_in_use' and alerted; accounts are never merged,
    and only an operator resolution (resolve_identity) moves a SID. The refusal's detail
    names the other account for the audit and the alert only; the caller tells the person
    'identity_conflict'. Checked under the SID lock, so two registrations with one SID (or
    a registration and a resolution) cannot both claim it.

    Any refusal rolls everything back; the challenge is then retired and the refusal audited
    in a separate transaction (retire_refused_challenge, best effort). retire=False leaves
    that to the caller, which runs it under its own deadline (enrolment.Enrolment.verify).
    """
    try:
        return await _complete_enrolment(dsn, code_hash=code_hash, session_hash=session_hash, cluster=cluster,
                                         attested_uid=attested_uid, username=username, issuer=issuer,
                                         subject=subject, sid=sid, aup_version=aup_version,
                                         aup_sha256_=aup_sha256_, invitations_required=invitations_required,
                                         new_token_hash=new_token_hash, new_token_prefix=new_token_prefix,
                                         token_days=token_days, expected_account_id=expected_account_id,
                                         actor=actor, identity_notes=identity_notes)
    except SchemeRefused as e:
        if retire:
            await retire_refused_challenge(dsn, code_hash=code_hash, session_hash=session_hash, reason=e.reason,
                                           actor=actor, detail={"username": username, "guid": subject,
                                                                "cluster": cluster, **e.detail})
        # identity values stay in the audit (enrolment.refuse), never in the log (review of 3ac4274, item 2)
        if e.reason == "sid_mismatch":
            log.warning("scheme: ALERT enrolment refused: the directory reports a different SID for a stored "
                        "GUID (stored SID unchanged; operator review needed, see the enrolment.refuse audit)")
        if e.reason == "sid_in_use":
            log.warning("scheme: ALERT enrolment refused: the directory reports a SID already held by account %s "
                        "(nothing merged; operator review needed, see the enrolment.refuse audit)",
                        e.detail.get("held_by_account"))
        raise


async def _complete_enrolment(dsn: str, *, code_hash: str, session_hash: str, cluster: str, attested_uid: int,
                              username: str, issuer: str, subject: str, sid: Optional[str],
                              aup_version: str, aup_sha256_: str, invitations_required: bool,
                              new_token_hash: str, new_token_prefix: str, token_days: int,
                              expected_account_id: Optional[str], actor: str,
                              identity_notes: Optional[list]) -> dict:
    sid = (sid or "").strip().upper() or None
    try:
        async with await _conn(dsn, autocommit=False) as con:
            # the version in force cannot change until this transaction ends; then the lock order
            await _aup_lock(con, exclusive=False)
            await _identity_lock(con, "ad", issuer, subject)
            if sid:
                await _sid_lock(con, issuer, sid)
            await _bump(con)
            cur = await con.execute("""
                update scheme_challenges set consumed_at = now(), cluster = %s, attested_uid = %s
                 where code_hash = %s and session_hash = %s and consumed_at is null and expires_at > now()
                returning username, purpose, revision_at_start""", (cluster, int(attested_uid), code_hash, session_hash))
            ch = await cur.fetchone()
            if ch is None:
                raise SchemeRefused("challenge_invalid")
            if ch[0] != username:
                raise SchemeRefused("challenge_name_mismatch")
            purpose, started = ch[1], ch[2]
            if started is None:                  # recorded before v15, or by older code
                raise SchemeRefused("changed_since_start")
            # issuer and GUID compared as the locks and the SID check compare them (lower case)
            cur = await con.execute("select account_id, sid, identity_status from scheme_identities "
                                    "where kind = 'ad' and lower(issuer) = lower(%s) and lower(subject) = lower(%s) "
                                    "for update", (issuer, subject))
            r = await cur.fetchone()
            created = False
            sid_note = None
            if r is None:
                if purpose == "replace" or expected_account_id:
                    raise SchemeRefused("no_account")
                # an identity resolution since the challenge started took this GUID or SID off
                # an account (item 10): the proof may predate a re-key; start again
                if await _released_since(con, issuer, subject, sid, int(started)):
                    raise SchemeRefused("changed_since_start")
                await _refuse_held_sid(con, issuer, sid, None)
                if invitations_required:
                    cur = await con.execute("update scheme_invitations set used_at = now() "
                                            "where username = %s and revoked_at is null and used_at is null "
                                            "returning 1", (username,))
                    if await cur.fetchone() is None:
                        raise SchemeRefused("not_invited")
                account_id = str(uuid.uuid4())
                status = "complete" if sid else "incomplete"
                await con.execute("insert into scheme_accounts (account_id, username, last_eligible_at) "
                                  "values (%s, %s, now())", (account_id, username))
                await con.execute("insert into scheme_identities (kind, issuer, subject, account_id, sid, proof, "
                                  "identity_status, identity_status_at) values ('ad', %s, %s, %s, %s, %s, %s, now())",
                                  (issuer, subject, account_id, sid, f"cluster-drop:{cluster}", status))
                created = True
            else:
                account_id, stored_sid, status = str(r[0]), r[1], r[2]
                if expected_account_id and expected_account_id != account_id:
                    raise SchemeRefused("account_mismatch")
                cur = await con.execute("select closed_at, susp_administrative, last_token_change_revision "
                                        "from scheme_accounts where account_id = %s for update", (account_id,))
                a = await cur.fetchone()
                if a[2] is None:                 # v15 backfills every account: written outside the store
                    log.warning("scheme: ALERT account %s has no token-change revision; enrolment refused "
                                "until an operator reviews it", account_id)
                    raise SchemeRefused("changed_since_start")
                if int(a[2]) > int(started):
                    raise SchemeRefused("changed_since_start")
                if a[0] is not None:
                    raise SchemeRefused("account_closed")
                if a[1] is not None:
                    raise SchemeRefused("account_suspended")
                if sid and stored_sid and sid != stored_sid.strip().upper():
                    raise SchemeRefused("sid_mismatch")
                if sid and not stored_sid:
                    await _refuse_held_sid(con, issuer, sid, account_id)
                    sid_note = "filled"
                elif not sid:
                    sid_note = "not_reported"
                # a proven identity is complete; a sid_conflict is cleared only by an operator
                new_status = "complete" if (sid and status != "sid_conflict") else status
                await con.execute("update scheme_identities set verified_at = now(), sid = %s, proof = %s, "
                                  "identity_status_at = case when identity_status is distinct from %s "
                                  "then now() else identity_status_at end, "
                                  "identity_status_detail = case when identity_status is distinct from %s "
                                  "then 'proof-backed enrolment' else identity_status_detail end, "
                                  "identity_status = %s where kind = 'ad' and account_id = %s "
                                  "and lower(issuer) = lower(%s) and lower(subject) = lower(%s)",
                                  (stored_sid or sid, f"cluster-drop:{cluster}", new_status, new_status,
                                   new_status, account_id, issuer, subject))
                status = new_status
                # the AD name is an attribute: follow a rename; eligibility was just proven
                await con.execute("update scheme_accounts set username = %s, last_eligible_at = now(), "
                                  "unknown_since = null, susp_eligibility = null where account_id = %s",
                                  (username, account_id))
            await _accept_aup_tx(con, account_id, aup_version, aup_sha256_)
            await con.execute("update scheme_accounts set susp_aup = null where account_id = %s", (account_id,))
            cur = await con.execute("update scheme_tokens set revoked_at = now(), revoked_reason = 'replaced' "
                                    "where account_id = %s and revoked_at is null returning prefix", (account_id,))
            replaced = [x[0] for x in await cur.fetchall()]
            cur = await con.execute("insert into scheme_tokens (hash, prefix, account_id, expires_at) "
                                    "values (%s, %s, %s, now() + make_interval(days => %s)) "
                                    "returning extract(epoch from expires_at)::float8",
                                    (new_token_hash, new_token_prefix, account_id, int(token_days)))
            expires_at = float((await cur.fetchone())[0])
            await con.execute("insert into scheme_eligibility_checks (account_id, username, cluster, outcome, detail) "
                              "values (%s, %s, %s, 'eligible', 'enrolment')", (account_id, username, cluster))
            rev = await _read_revision(con)      # the token trigger bumped it past the early bump
            detail = {"cluster": cluster, "purpose": purpose, "replaced": replaced, "aup_version": aup_version,
                      "identity_status": status}
            if sid_note:
                detail["sid"] = sid_note
            if identity_notes:                   # C2: heads that did not report a full identity
                detail["identity_notes"] = list(identity_notes)[:10]
            await _audit(con, actor, "account.create" if created else "token.replace", account_id=account_id,
                         token_prefix=new_token_prefix, detail=detail)
            await con.commit()
            return {"account_id": account_id, "created": created, "expires_at": expires_at,
                    "replaced": replaced, "revision": rev, "username": username}
    except SchemeRefused:
        raise
    except Exception as e:
        raise _err(e) from e


async def _released_since(con, issuer: str, guid: str, sid: Optional[str], started: int) -> bool:
    """Item 10: an operator resolution released this GUID or SID after revision `started`.
    Call under the identity and SID locks: resolve_identity records a release under them."""
    cur = await con.execute("select 1 from scheme_identity_releases where issuer = lower(%s) and revision > %s "
                            "and ((kind = 'guid' and value = lower(%s)) or (kind = 'sid' and value = %s)) limit 1",
                            (issuer, started, guid, sid))
    return await cur.fetchone() is not None


async def _refuse_held_sid(con, issuer: str, sid: Optional[str], account_id: Optional[str]) -> None:
    if not sid:
        return
    held = await _sid_holder(con, issuer, sid, account_id=account_id)
    if held:
        raise SchemeRefused("sid_in_use", {"held_by_account": held[0], "held_by_guid": held[1]})


# Refused enrolments whose challenge could not be retired (and audited); /health shows it.
REFUSAL_AUDIT_FAILURES = 0


async def retire_refused_challenge(dsn: str, *, code_hash: str, session_hash: str, reason: str, actor: str,
                                   detail: dict) -> bool:
    """After a refused enrolment rolled back: ONE explicit transaction marks the challenge
    consumed with the reason, and writes the refusal audit only if it did (a duplicate
    refusal -- a retry, a concurrent verification -- matches nothing and writes nothing).
    The audit holds actor, reason, username, GUID and cluster; never a code, hash or token.
    Best effort: on failure the challenge may stay usable (a retry needs a new proof file and
    is refused again while stale); the failure is logged and counted, the refusal stands."""
    global REFUSAL_AUDIT_FAILURES
    try:
        async with await _conn(dsn, autocommit=False) as con:
            cur = await con.execute("update scheme_challenges set consumed_at = now(), refusal_reason = %s "
                                    "where code_hash = %s and session_hash = %s and consumed_at is null "
                                    "returning username", (reason, code_hash, session_hash))
            if await cur.fetchone() is None:
                return False
            await _audit(con, actor, "enrolment.refuse", detail={**detail, "reason": reason})
            await con.commit()
            return True
    except Exception as e:
        REFUSAL_AUDIT_FAILURES += 1
        log.warning("scheme: a refused enrolment's challenge was not retired (reason %s): %s", reason, _err(e))
        return False


# ----------------------------------------------------------------- account administration
async def revoke_token(dsn: str, *, actor: str, reason: str, account_id: Optional[str] = None,
                       prefix: Optional[str] = None) -> Optional[str]:
    """Revokes the account's active token (or the one with `prefix`). Returns the revoked
    prefix, or None if there was nothing to revoke."""
    if not (account_id or prefix):
        raise ValueError("account_id or prefix")
    try:
        async with await _conn(dsn, autocommit=False) as con:
            # lock order: the owner's identity, then the revision row, then the token
            cur = await con.execute("select account_id from scheme_tokens where revoked_at is null "
                                    "and (%s::text is null or prefix = %s) and (%s::uuid is null or account_id = %s::uuid)",
                                    (prefix, prefix, account_id, account_id))
            owners = sorted({str(x[0]) for x in await cur.fetchall()})
            if not owners:
                return None
            for owner in owners:
                await _lock_account_identity(con, owner)
            await _revision_lock(con)
            if prefix:
                cur = await con.execute("update scheme_tokens set revoked_at = now(), revoked_reason = %s "
                                        "where prefix = %s and revoked_at is null "
                                        "and (%s::uuid is null or account_id = %s::uuid) "
                                        "returning prefix, account_id", (reason, prefix, account_id, account_id))
            else:
                cur = await con.execute("update scheme_tokens set revoked_at = now(), revoked_reason = %s "
                                        "where account_id = %s and revoked_at is null returning prefix, account_id",
                                        (reason, account_id))
            r = await cur.fetchone()
            if r is None:
                return None
            await _bump(con)
            await _audit(con, actor, "token.revoke", account_id=str(r[1]), token_prefix=r[0],
                         detail={"reason": reason})
            await con.commit()
            return r[0]
    except Exception as e:
        raise _err(e) from e


async def set_suspension(dsn: str, account_id: str, kind: str, reason: Optional[str], *, actor: str) -> bool:
    """Sets (reason) or clears (None) ONE suspension flag; the others are untouched."""
    if kind not in SUSPENSION_KINDS:
        raise ValueError(kind)
    col = f"susp_{kind}"
    try:
        async with await _conn(dsn, autocommit=False) as con:
            await _revision_lock(con)
            cur = await con.execute(f"update scheme_accounts set {col} = %s where account_id = %s "
                                    f"and {col} is distinct from %s returning 1", (reason, account_id, reason))
            changed = (await cur.fetchone()) is not None
            if changed:
                await _bump(con)
                await _audit(con, actor, "account.suspend" if reason else "account.unsuspend",
                             account_id=account_id, detail={"kind": kind, "reason": reason})
            await con.commit()
            return changed
    except Exception as e:
        raise _err(e) from e


async def close_account(dsn: str, account_id: str, *, actor: str, reason: str) -> bool:
    """Owner action only (never automatic): closes the account and revokes its token."""
    try:
        async with await _conn(dsn, autocommit=False) as con:
            await _lock_account_identity(con, account_id)
            await _revision_lock(con)
            cur = await con.execute("update scheme_accounts set closed_at = now() "
                                    "where account_id = %s and closed_at is null returning 1", (account_id,))
            if (await cur.fetchone()) is None:
                return False
            await con.execute("update scheme_tokens set revoked_at = now(), revoked_reason = 'account closed' "
                              "where account_id = %s and revoked_at is null", (account_id,))
            await _bump(con)
            await _audit(con, actor, "account.close", account_id=account_id, detail={"reason": reason})
            await con.commit()
            return True
    except Exception as e:
        raise _err(e) from e


async def account_view(dsn: str, account_id: str) -> Optional[dict]:
    """What the account's own portal page shows: state, token metadata (never the hash),
    policy acceptances, last eligibility checks."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("""
                select username, extract(epoch from created_at)::float8, extract(epoch from closed_at)::float8,
                       susp_eligibility, susp_administrative, susp_aup, extract(epoch from last_eligible_at)::float8
                  from scheme_accounts where account_id = %s""", (account_id,))
            a = await cur.fetchone()
            if a is None:
                return None
            cur = await con.execute("""
                select prefix, extract(epoch from created_at)::float8, extract(epoch from expires_at)::float8,
                       extract(epoch from last_used_at)::float8
                  from scheme_tokens where account_id = %s and revoked_at is null""", (account_id,))
            t = await cur.fetchone()
            cur = await con.execute("select version, extract(epoch from accepted_at)::float8 from scheme_aup_acceptances "
                                    "where account_id = %s order by accepted_at", (account_id,))
            acc = [{"version": r[0], "accepted_at": r[1]} for r in await cur.fetchall()]
            cur = await con.execute("select cluster, outcome, extract(epoch from checked_at)::float8 from scheme_eligibility_checks "
                                    "where account_id = %s order by checked_at desc limit 5", (account_id,))
            el = [{"cluster": r[0], "outcome": r[1], "checked_at": r[2]} for r in await cur.fetchall()]
            return {"account_id": account_id, "username": a[0], "created_at": a[1], "closed_at": a[2],
                    "suspended": {k: v for k, v in zip(SUSPENSION_KINDS, a[3:6]) if v},
                    "last_eligible_at": a[6],
                    "token": None if t is None else {"prefix": t[0], "created_at": t[1], "expires_at": t[2],
                                                     "last_used_at": t[3]},
                    "aup_acceptances": acc, "eligibility": el}
    except Exception as e:
        raise _err(e) from e


async def list_accounts(dsn: str) -> list:
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("""
                select a.account_id, a.username, extract(epoch from a.created_at)::float8, extract(epoch from a.closed_at)::float8,
                       a.susp_eligibility, a.susp_administrative, a.susp_aup,
                       extract(epoch from a.last_eligible_at)::float8, extract(epoch from a.unknown_since)::float8,
                       t.prefix, extract(epoch from t.expires_at)::float8, extract(epoch from t.last_used_at)::float8
                  from scheme_accounts a
                  left join scheme_tokens t on t.account_id = a.account_id and t.revoked_at is null
                 order by a.created_at""")
            return [{"account_id": str(r[0]), "username": r[1], "created_at": r[2], "closed_at": r[3],
                     "suspended": {k: v for k, v in zip(SUSPENSION_KINDS, r[4:7]) if v},
                     "last_eligible_at": r[7], "unknown_since": r[8],
                     "token_prefix": r[9], "token_expires_at": r[10], "token_last_used_at": r[11]}
                    for r in await cur.fetchall()]
    except Exception as e:
        raise _err(e) from e


# ----------------------------------------------------------------- periodic eligibility
async def accounts_for_recheck(dsn: str) -> list:
    """Open accounts with the AD identity (GUID, SID, identity status) they were proven as,
    and the revision of the account's last token change (apply_eligibility_run skips a verdict
    if it moved). The status time is read as whole microseconds since the epoch, an exact
    number: no DateStyle or time zone is involved in handing it back to set_identity_statuses."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("""
                select a.account_id, a.username, i.subject, extract(epoch from a.unknown_since)::float8,
                       i.issuer, i.sid, i.identity_status,
                       (extract(epoch from i.identity_status_at) * 1000000)::bigint,
                       a.last_token_change_revision
                  from scheme_accounts a
                  left join scheme_identities i on i.account_id = a.account_id and i.kind = 'ad'
                 where a.closed_at is null order by a.created_at""")
            return [{"account_id": str(r[0]), "username": r[1], "subject": r[2], "unknown_since": r[3],
                     "issuer": r[4], "sid": r[5], "identity_status": r[6], "identity_status_at_us": r[7],
                     "token_revision": r[8]}
                    for r in await cur.fetchall()]
    except Exception as e:
        raise _err(e) from e


IDENTITY_STATUSES = ("complete", "incomplete", "sid_conflict")


async def set_identity_statuses(dsn: str, rows: list, *, actor: str) -> dict:
    """C2, nightly: stores each account's identity status, apart from eligibility (no
    suspension flag, no revision bump: identity status never changes what a token verifies
    to). rows = [{account_id, subject, sid, stored_status, stored_status_at_us, identity_status,
    detail}]: subject, sid, stored_status and stored_status_at_us are the stored GUID, SID,
    status and status time (whole microseconds since the epoch, compared exactly) the run read
    (accounts_for_recheck), and the status is written only while all four are still stored,
    so an operator resolution that commits while the run probes the heads (a re-key, a new
    SID, a confirmation of the stored identity, or several resolutions that end on the
    identity the run read: each sets the status time) is not overwritten; the next run judges
    the identity as resolved. Such a skipped write is not counted. A row
    with identity_status None leaves the account as it is (no head reported its GUID). A
    stored sid_conflict changes only by an operator resolution (resolve_identity), never here.
    Changes are audited; a new sid_conflict is logged as an ALERT. Never writes a SID."""
    changed = conflicts = 0
    try:
        async with await _conn(dsn, autocommit=False) as con:
            for r in rows:
                st = r.get("identity_status")
                if st is None:
                    continue
                if st not in IDENTITY_STATUSES:
                    raise ValueError(st)
                detail = (r.get("detail") or "")[:500] or None
                cur = await con.execute("""
                    update scheme_identities set identity_status = %s, identity_status_at = now(),
                           identity_status_detail = %s
                     where account_id = %s and kind = 'ad'
                       and lower(subject) = lower(%s) and upper(btrim(sid)) is not distinct from %s
                       and identity_status is not distinct from %s
                       and (extract(epoch from identity_status_at) * 1000000)::bigint is not distinct from %s::bigint
                       and identity_status is distinct from 'sid_conflict'
                       and identity_status is distinct from %s
                    returning (select username from scheme_accounts where account_id = %s)""",
                                        (st, detail, r["account_id"], r["subject"], _norm_sid(r["sid"]),
                                         r["stored_status"], r["stored_status_at_us"], st, r["account_id"]))
                x = await cur.fetchone()
                if x is None:
                    continue
                changed += 1
                await _audit(con, actor, "identity.status", account_id=r["account_id"],
                             detail={"identity_status": st, "detail": detail})
                if st == "sid_conflict":
                    conflicts += 1
                    log.warning("scheme: ALERT identity sid_conflict for account %s: %s; SSO linking "
                                "blocked until an operator resolution", r["account_id"], detail)
            await con.commit()
    except ValueError:
        raise
    except Exception as e:
        raise _err(e) from e
    return {"changed": changed, "sid_conflict": conflicts}


async def account_identities(dsn: str, account_id: str) -> list:
    """The account's AD identities as stored (operator view: GUID, SID, identity status)."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("""
                select issuer, subject, sid, identity_status, extract(epoch from identity_status_at)::float8,
                       identity_status_detail, extract(epoch from verified_at)::float8, proof
                  from scheme_identities where account_id = %s and kind = 'ad' order by subject""", (account_id,))
            return [{"issuer": r[0], "guid": r[1], "sid": r[2], "identity_status": r[3], "status_at": r[4],
                     "status_detail": r[5], "verified_at": r[6], "proof": r[7]} for r in await cur.fetchall()]
    except Exception as e:
        raise _err(e) from e


# Operator input is held to the canonical forms the directory reports (adquery through the
# cluster probe, after normalising): a GUID as 8-4-4-4-12 hex digits, a SID as S-1-<authority>
# -<sub-authorities>, decimal without leading zeros. The probe itself accepts looser forms; an
# approved GUID or SID typed another way would never match what the heads report later.
GUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
SID_RE = re.compile(r"^S-1-(0|[1-9][0-9]{0,14})(-(0|[1-9][0-9]{0,9})){1,15}$")


def _canonical_sid(sid: str) -> bool:
    if not SID_RE.fullmatch(sid):
        return False
    authority, *subs = (int(x) for x in sid.split("-")[2:])
    return authority < 2 ** 48 and all(x < 2 ** 32 for x in subs)


def check_resolution(guid: str, sid: Optional[str], reason: str) -> None:
    """ValueError unless the approved identity is in the canonical form and the reason is given."""
    if not (reason or "").strip():
        raise ValueError("a reason is required")
    if not GUID_RE.fullmatch((guid or "").strip().lower()):
        raise ValueError(f"not a canonical directory GUID (8-4-4-4-12 hex digits): {guid!r}")
    if sid is not None and not _canonical_sid(_norm_sid(sid) or ""):
        raise ValueError(f"not a canonical SID (S-1-<authority>-<sub-authorities>): {sid!r}")


async def resolve_identity(dsn: str, *, account_id: str, issuer: str, expect_guid: str, expect_sid: Optional[str],
                           guid: str, sid: Optional[str], reason: str, actor: str) -> dict:
    """Item 10 (AD follow-ups, 11-02): the operator's resolution of one account's AD identity,
    compare-and-set, in ONE transaction with its collision checks, revision and audit.

    The stored (GUID, SID) must equal (expect_guid, expect_sid) or nothing changes
    ('identity_changed'). The approved (guid, sid) replaces it: a new GUID re-keys the
    identity ('guid_in_use' if another identity has it), a new SID must not be held by
    another identity ('sid_in_use'); accounts are never merged. sid=None releases the SID,
    for a closed account only ('release_requires_closed'). There is no flag-only form:
    confirming the stored identity of a sid_conflict passes the same values as expected and
    approved, with the reason. The approved GUID and SID must be in the directory's canonical
    form (check_resolution, ValueError). The identity is then complete (incomplete after a
    release); a later disagreement between the heads is reported afresh by the nightly run.

    Earlier enrolment challenges are invalidated: the account's last_token_change_revision
    takes this revision (a proof that lands on the account is then stale), the GUID or SID
    this resolution takes off the account is recorded in scheme_identity_releases (a proof
    under it cannot create a new account from a challenge that started earlier; written
    under that GUID's identity lock and that SID's lock, which enrolment holds while it
    checks), and the pending challenges for the account's current name are retired
    ('identity_resolved'). The release record refuses only challenges that claim what was
    released; the retirement goes by name, so a code someone else started under that name (the
    directory gave it to them) is retired too, and they start again.
    """
    check_resolution(guid, sid, reason)
    expect_guid, guid = (expect_guid or "").strip().lower(), guid.strip().lower()
    expect_sid, sid = _norm_sid(expect_sid), _norm_sid(sid)
    reason = reason.strip()
    if not expect_guid:
        raise ValueError("the expected GUID is required")
    try:
        async with await _conn(dsn, autocommit=False) as con:
            for g in sorted({expect_guid, guid}):
                await _identity_lock(con, "ad", issuer, g)
            for x in sorted({x for x in (expect_sid, sid) if x}):
                await _sid_lock(con, issuer, x)
            rev = await _bump(con)
            cur = await con.execute("select account_id, sid, identity_status from scheme_identities "
                                    "where kind = 'ad' and account_id = %s and lower(issuer) = lower(%s) "
                                    "and lower(subject) = %s for update", (account_id, issuer, expect_guid))
            r = await cur.fetchone()
            if r is None or _norm_sid(r[1]) != expect_sid:
                raise SchemeRefused("identity_changed")
            cur = await con.execute("select username, closed_at from scheme_accounts where account_id = %s "
                                    "for update", (account_id,))
            username, closed_at = await cur.fetchone()
            status = "complete" if sid else "incomplete"
            if sid is None and closed_at is None:
                raise SchemeRefused("release_requires_closed")
            if guid == expect_guid and sid == expect_sid and r[2] == status:
                raise SchemeRefused("no_change")
            if guid != expect_guid:
                cur = await con.execute("select account_id from scheme_identities where kind = 'ad' "
                                        "and lower(issuer) = lower(%s) and lower(subject) = %s", (issuer, guid))
                other = await cur.fetchone()
                if other is not None:
                    raise SchemeRefused("guid_in_use", {"held_by_account": str(other[0]), "held_by_guid": guid})
            if sid:
                held = await _sid_holder(con, issuer, sid, account_id=account_id)
                if held:
                    raise SchemeRefused("sid_in_use", {"held_by_account": held[0], "held_by_guid": held[1]})
            await con.execute("update scheme_identities set subject = %s, sid = %s, identity_status = %s, "
                              "identity_status_at = now(), identity_status_detail = %s "
                              "where kind = 'ad' and account_id = %s and lower(issuer) = lower(%s) "
                              "and lower(subject) = %s",
                              (guid, sid, status, f"operator resolution: {reason}"[:500], account_id, issuer,
                               expect_guid))
            await con.execute("update scheme_accounts set last_token_change_revision = %s where account_id = %s",
                              (rev, account_id))
            released = ([("guid", expect_guid)] if guid != expect_guid else []) + \
                ([("sid", expect_sid)] if expect_sid and sid != expect_sid else [])
            for kind, value in released:
                await con.execute("insert into scheme_identity_releases (issuer, kind, value, revision, account_id) "
                                  "values (lower(%s), %s, %s, %s, %s)", (issuer, kind, value, rev, account_id))
            cur = await con.execute("update scheme_challenges set consumed_at = now(), "
                                    "refusal_reason = 'identity_resolved' "
                                    "where lower(username) = lower(%s) and consumed_at is null returning 1",
                                    (username,))
            retired = len(await cur.fetchall())
            await _audit(con, actor, "identity.resolve", account_id=account_id,
                         detail={"reason": reason[:500], "previous_status": r[2], "identity_status": status,
                                 "old": {"guid": expect_guid, "sid": expect_sid},
                                 "new": {"guid": guid, "sid": sid}, "released": [k for k, _ in released],
                                 "revision": rev, "challenges_retired": retired})
            await con.commit()
            log.info("scheme: identity of account %s resolved by %s (values in the identity.resolve audit)",
                     account_id, actor)
            return {"account_id": account_id, "identity_status": status, "revision": rev,
                    "challenges_retired": retired}
    except SchemeRefused:
        raise
    except Exception as e:
        raise _err(e) from e


_TRIGGERS = ("scheme_tokens_change_ins", "scheme_tokens_change_rev", "scheme_tokens_change_del")


_TRIGGER_FUNCTION = "scheme_token_change_v15"
# pg_trigger.tgtype as released: ROW (1) | INSERT (4), UPDATE (16), DELETE (8); no BEFORE (2)
# or INSTEAD (64) bit, so AFTER. The revocation trigger fires on revoked_at (UPDATE OF
# revoked_at, or on every column).
_TRIGGER_TYPES = {"scheme_tokens_change_ins": 5, "scheme_tokens_change_rev": 17, "scheme_tokens_change_del": 9}
# what the released function body has and a pre-release one lacks (it recorded inserts and
# revocations only: NEW is NULL on DELETE)
_TRIGGER_FUNCTION_MARKS = ("TG_OP", "OLD.account_id")


async def scheme_guard(dsn: str) -> Optional[str]:
    """C3: None when the database keeps last_token_change_revision truthful for every writer
    and has what this code reads (schema v15 with scheme_identity_releases; all three
    scheme_tokens triggers present, enabled, of the released type and running the released
    function), else why not.
    The gateway refuses to enable the scheme on a reason. A database migrated by a pre-release
    v15 is refused: re-running the version-gated v15 block does not repair it."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("select 1 from schema_version where version = 15")
            if await cur.fetchone() is None:
                return "schema v15 (AD C1-C3) is not applied"
            cur = await con.execute("select to_regclass('scheme_identity_releases') is not null")
            if not (await cur.fetchone())[0]:
                return "schema v15 is a pre-release: scheme_identity_releases is missing"
            cur = await con.execute("select t.tgname, t.tgenabled, p.proname, p.prosrc, t.tgtype, "
                                    "(select coalesce(array_agg(a.attname::text), '{}') from pg_attribute a "
                                    " where a.attrelid = t.tgrelid and a.attnum = any(t.tgattr::int2[])), "
                                    "cardinality(t.tgattr::int2[]) "
                                    "from pg_trigger t join pg_proc p on p.oid = t.tgfoid "
                                    "where t.tgrelid = 'scheme_tokens'::regclass and t.tgname = any(%s)",
                                    (list(_TRIGGERS),))
            found = {r[0]: r[1:] for r in await cur.fetchall()}
    except Exception as e:
        return f"scheme guard: the store cannot be read: {_err(e)}"
    for t in _TRIGGERS:
        if t not in found:
            return f"trigger {t} on scheme_tokens is missing"
    for t in _TRIGGERS:
        enabled, fn, src, tgtype, columns, n_columns = found[t]
        if enabled not in ("O", "A"):           # D = disabled, R = replica only
            return f"trigger {t} on scheme_tokens is disabled (tgenabled {enabled!r})"
        if tgtype != _TRIGGER_TYPES[t] or (n_columns and "revoked_at" not in columns):
            return f"trigger {t} on scheme_tokens is not of the released type (tgtype {tgtype}, columns {columns})"
        if fn != _TRIGGER_FUNCTION or not all(m in (src or "") for m in _TRIGGER_FUNCTION_MARKS):
            return f"trigger {t} on scheme_tokens runs a pre-release function ({fn}: deletes are not recorded)"
    return None


async def apply_eligibility_run(dsn: str, results: list, *, actor: str, unknown_suspend_days: float = 14.0,
                                outage_fraction: float = 0.5) -> dict:
    """Applies one re-check run. `results` = [{account_id, username, cluster, outcome, detail}],
    one row per account (the caller has already combined the clusters: eligible on any ->
    eligible; ineligible only with positive evidence on every cluster asked; else unknown).

    Rules (PLAN section 11a, "eligibility failures"): eligible clears ONLY the eligibility
    flag; ineligible sets it; unknown never suspends by itself -- but an account unknown for
    `unknown_suspend_days` while the run is NOT an outage (fewer than `outage_fraction` of
    the accounts unknown) is suspended, reversibly, as 'eligibility unverifiable'.
    Nothing is ever closed here.

    A row with a `subject` (recheck_all passes the GUID it compared the heads' answers with, and
    the username it asked them about) is applied only while that GUID and that name are still
    the account's: checked under the revision row lock, which an operator resolution and an
    enrolment take before they change either, so a verdict computed from a GUID a resolution
    replaced meanwhile, or for a name the person re-enrolled away from meanwhile, is skipped
    (counted as identity_changed; the next run judges the account as it is then).

    A row with a `token_revision` (recheck_all passes the account's last_token_change_revision
    as it read it, before asking the heads) is applied only while that is still the account's,
    checked under the same lock: an enrolment, replacement or revocation during the run (each
    moves it, through the scheme_tokens triggers) or an operator identity resolution (which
    sets it) means the verdict predates the account's current state, so it is skipped (counted
    as token_changed), never applied to a token issued on fresher evidence; the next run judges
    the account. Another account's change does not move it."""
    if not results:
        return {"accounts": 0, "outage": False, "suspended": 0, "restored": 0, "unknown": 0, "identity_changed": 0,
                "token_changed": 0}
    n_unknown = sum(1 for r in results if r["outcome"] == "unknown")
    # "most accounts unknown" = an outage; a lone account cannot be told apart from one
    outage = n_unknown > outage_fraction * len(results)
    suspended = restored = identity_changed = token_changed = 0
    try:
        async with await _conn(dsn, autocommit=False) as con:
            await _revision_lock(con)            # lock order: the revision row before account rows
            for r in results:
                aid, outcome = r["account_id"], r["outcome"]
                if outcome not in ("eligible", "ineligible", "unknown"):
                    raise ValueError(outcome)
                if "subject" in r or "token_revision" in r:
                    cur = await con.execute("select a.username, i.subject, a.last_token_change_revision "
                                            "from scheme_accounts a left join scheme_identities i "
                                            "on i.account_id = a.account_id and i.kind = 'ad' "
                                            "where a.account_id = %s", (aid,))
                    x = await cur.fetchone()
                    if "subject" in r and (x is None or (x[0] or "").lower() != (r["username"] or "").lower()
                                           or (x[1] or "").lower() != (r["subject"] or "").lower()):
                        identity_changed += 1
                        continue
                    if "token_revision" in r and (x is None or x[2] != r["token_revision"]):
                        token_changed += 1
                        continue
                await con.execute("insert into scheme_eligibility_checks (account_id, username, cluster, outcome, detail) "
                                  "values (%s, %s, %s, %s, %s)",
                                  (aid, r["username"], r.get("cluster") or "all", outcome, (r.get("detail") or "")[:500]))
                if outcome == "eligible":
                    cur = await con.execute("select susp_eligibility is not null from scheme_accounts "
                                            "where account_id = %s for update", (aid,))
                    x = await cur.fetchone()
                    await con.execute("update scheme_accounts set last_eligible_at = now(), unknown_since = null, "
                                      "susp_eligibility = null where account_id = %s", (aid,))
                    if x and x[0]:
                        restored += 1
                        await _audit(con, actor, "account.unsuspend", account_id=aid,
                                     detail={"kind": "eligibility", "reason": None})
                elif outcome == "ineligible":
                    cur = await con.execute("update scheme_accounts set susp_eligibility = %s, unknown_since = null "
                                            "where account_id = %s and susp_eligibility is null and closed_at is null "
                                            "returning 1", ((r.get("detail") or "not eligible")[:200], aid))
                    if await cur.fetchone():
                        suspended += 1
                        await _audit(con, actor, "account.suspend", account_id=aid,
                                     detail={"kind": "eligibility", "reason": r.get("detail")})
                else:
                    await con.execute("update scheme_accounts set unknown_since = coalesce(unknown_since, now()) "
                                      "where account_id = %s", (aid,))
                    if not outage:
                        cur = await con.execute("""
                            update scheme_accounts set susp_eligibility = 'eligibility unverifiable'
                             where account_id = %s and susp_eligibility is null and closed_at is null
                               and unknown_since < now() - make_interval(secs => %s) returning 1""",
                                                (aid, float(unknown_suspend_days) * 86400))
                        if await cur.fetchone():
                            suspended += 1
                            await _audit(con, actor, "account.suspend", account_id=aid,
                                         detail={"kind": "eligibility", "reason": "eligibility unverifiable"})
            if suspended or restored:
                await _bump(con)
            await _audit(con, actor, "eligibility.run",
                         detail={"accounts": len(results), "unknown": n_unknown, "outage": outage,
                                 "suspended": suspended, "restored": restored, "identity_changed": identity_changed,
                                 "token_changed": token_changed})
            await con.commit()
    except ValueError:
        raise
    except Exception as e:
        raise _err(e) from e
    return {"accounts": len(results), "outage": outage, "suspended": suspended, "restored": restored,
            "unknown": n_unknown, "identity_changed": identity_changed, "token_changed": token_changed}


# ----------------------------------------------------------------- audit search (B4 runbook)
async def audit_search(dsn: str, *, account_id: Optional[str] = None, prefix: Optional[str] = None,
                       request_id: Optional[str] = None, since_days: float = 30.0, limit: int = 500) -> list:
    """One timeline for an account, a token prefix or a request id, from the store's own
    records: scheme_audit (every account / token change), scheme_slot_events (the slot
    transitions that are not acquire -> dispatch -> release), usage (the ledger) and
    priority_estimates. Metadata only -- nothing stored holds prompt or response content.
    Read-only transaction. The NEWEST `limit` records across all sources, shown oldest first
    (review of 1a4c668, finding 3: each source is read newest first, so a limit never hides
    the latest events). Rows: (epoch, source, what, detail dict)."""
    if not (account_id or prefix or request_id):
        raise ValueError("account_id, prefix or request_id")
    acct, pre, req = account_id, prefix, request_id
    since = f"now() - make_interval(secs => {float(since_days) * 86400.0})"
    out: list = []
    try:
        async with await _conn(dsn, autocommit=False) as con:
            await con.execute("set transaction read only")
            cur = await con.execute(
                "select extract(epoch from ts)::float8, action, actor, account_id::text, token_prefix, detail "
                f"from scheme_audit where ts >= {since} and ((%s::uuid is not null and account_id = %s::uuid) "
                "or (%s::text is not null and token_prefix = %s)) order by ts desc limit %s",
                (acct, acct, pre, pre, limit))
            for ts, action, actor, a, p, d in await cur.fetchall():
                out.append((ts, "account", action, {"actor": actor, "account_id": a, "token_prefix": p, **(d or {})}))
            cur = await con.execute(
                "select extract(epoch from ts)::float8, event, actor, account_id::text, model, request_id, generation, "
                f"detail from scheme_slot_events where ts >= {since} and ((%s::uuid is not null and account_id = %s::uuid) "
                "or (%s::text is not null and (request_id = %s or detail->>'request_ref' = %s))) order by ts desc limit %s",
                (acct, acct, req, req, req, limit))
            for ts, ev, actor, a, m, rid, gen, d in await cur.fetchall():
                out.append((ts, "slot", ev, {"actor": actor, "account_id": a, "model": m, "slot_request_id": rid,
                                             "generation": gen, **(d or {})}))
            cur = await con.execute(
                "select ts::float8, username, grp, token_prefix, model, status, prompt_tokens, completion_tokens, "
                "request_id, usage_quality, src_gateway from usage "
                f"where ts >= extract(epoch from {since})::bigint and ((%s::text is not null and username = %s) "
                "or (%s::text is not null and token_prefix = %s) or (%s::text is not null and request_id = %s)) "
                "order by ts desc limit %s", (acct, acct, pre, pre, req, req, limit))
            for ts, u, g, p, m, st, pt, ct, rid, q, gw in await cur.fetchall():
                out.append((ts, "usage", f"HTTP {st}", {"user": u, "group": g, "token_prefix": p, "model": m,
                                                        "prompt_tokens": pt, "completion_tokens": ct,
                                                        "request_id": rid, "usage_quality": q, "gateway": gw}))
            cur = await con.execute(
                "select ts::float8, username, grp, model, tokens, request_id, quality, src_gateway, src_id "
                f"from priority_estimates where ts >= extract(epoch from {since})::bigint and "
                "((%s::text is not null and username = %s) or (%s::text is not null and request_id = %s)) "
                "order by ts desc limit %s", (acct, acct, req, req, limit))
            for ts, u, g, m, tok, rid, q, gw, sid in await cur.fetchall():
                out.append((ts, "priority", f"estimate {q or 'served'}", {"user": u, "group": g, "model": m,
                                                                        "weighted_tokens": tok, "request_id": rid,
                                                                        "source": f"{gw}:{sid}"}))
            await con.rollback()
    except Exception as e:
        raise _err(e) from e
    newest = sorted(out, key=lambda r: (r[0], r[1], r[2]), reverse=True)[:limit]
    return sorted(newest, key=lambda r: (r[0], r[1], r[2]))
