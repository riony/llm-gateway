"""Phase B (B1): enrolment and eligibility for the free scheme (PLAN sections 2, 3, 14.3).

  ClusterProbe     runs scripts/cluster/llmgw-scheme-probe on one cluster head: over the
                   gateway's admin SSH master (cluster1, via = "admin") or through a dedicated
                   key whose forced command is the probe (cluster2, via = "ssh"). JSON in,
                   JSON out; an SSH failure or a reply that does not parse is ProbeError,
                   which every caller treats as 'unknown', never as 'ineligible'.
  Enrolment        the cluster-login proof (L2): a challenge bound to one browser session
                   and one claimed account name; the person creates <drop_dir>/<code> on a
                   login node; the gateway checks it through the probe (regular file, one
                   link, mode 0600, owner = the claimed name, eligible now), then the store
                   consumes the challenge and issues the token in ONE transaction.
  recheck_all      the periodic eligibility run (store.apply_eligibility_run applies the
                   outage and 14-day rules), and each account's identity status (C2), kept
                   apart from eligibility.
  combine_identity C2 (AD plan rev 3.4): issuing needs a complete (GUID, SID) from an eligible
                   head and no disagreement between heads; verify() asks every head.

Replies before the proof never depend on whether an account, an invitation or a directory
entry exists (enumeration-safe): `start` answers every well-formed name the same way.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import secrets
import time
from pathlib import Path

from . import scheme as sch
from .db import scheme as store

log = logging.getLogger("llm_gateway.enrolment")

PROBE_TIMEOUT = 45.0
REFRESH_TIMEOUT = 15.0
# Request-path deadline on every store call (review of 7f2d5a1, finding 3). The server-side
# lock / statement timeouts (db/scheme.py) normally fire first; this bounds the rest
# (a stalled connection). On expiry psycopg cancels the query and the transaction rolls back.
DB_SECONDS = 15.0
POST_COMMIT_REFRESH_SECONDS = 5.0


async def _db(coro):
    try:
        return await asyncio.wait_for(coro, DB_SECONDS)
    except asyncio.TimeoutError:
        raise store.SchemeStoreError(f"store call exceeded {DB_SECONDS:.0f} s") from None
PROBE_NAME = "llmgw-scheme-probe"


class ProbeError(Exception):
    """The cluster could not be asked (SSH, timeout, refused verb, unparseable reply)."""


class EnrolmentRefused(Exception):
    """A stable reason code; `message` is what the person is told."""

    def __init__(self, reason: str, message: str, status: int = 400):
        super().__init__(reason)
        self.reason, self.message, self.status = reason, message, status


# What the PROVEN person is told (after the proof file was checked); before that point the
# only refusals are 'challenge_invalid' / 'proof_not_found', identical for everyone.
MESSAGES = {
    "challenge_invalid": "This code has expired or was already used. Start again.",
    "proof_not_found": "No proof file was found yet. Create it on a login node, then check again.",
    "cluster_unavailable": "The cluster could not be checked just now. Try again in a few minutes.",
    "proof_invalid": "The proof file was not accepted ({detail}). It has been removed; create it again "
                     "with the command shown.",
    "proof_wrong_owner": "The proof file was created by a different account than the one you entered.",
    "not_eligible": "This account is not currently eligible for the service ({detail}).",
    "eligibility_unknown": "Eligibility could not be confirmed just now. Try again later.",
    "not_invited": "Registration is by invitation during the pilot, and this account is not on the list.",
    "account_closed": "This account has been closed. Contact SITE support.",
    "account_suspended": "This account is suspended. Contact SITE support.",
    "account_mismatch": "The proof belongs to a different account than the one signed in.",
    "no_account": "There is no account for this person yet. Register first.",
    "aup_not_in_force": "The usage policy you accepted is no longer the current one. Reload and accept "
                        "the current policy.",
    "aup_text_mismatch": "The usage policy you accepted is no longer the current one. Reload and accept "
                         "the current policy.",
    "challenge_name_mismatch": "The proof file was created by a different account than the one you entered.",
    "rate_limited": "Too many attempts. Wait an hour and try again.",
    "store_unavailable": "The account service is unavailable just now. Try again later.",
    "registration_closed": "Registration is not open.",
    "bad_name": "Enter your cluster account name (letters, digits, '.', '_' or '-').",
    # C1/C2 (AD plan rev 3.4): the proof file is used up by then; the database cannot restore it
    "changed_since_start": "This account changed after you started (another registration or a token change). "
                           "This code and its proof file are used up: start again with a new code.",
    "identity_conflict": "The directory identity for this account needs a check by SITE support. This code "
                         "is used up. Contact SITE support.",
    "sid_mismatch": "Your directory identity does not match this account's records. Contact SITE support.",
}
# Store refusals that are not a permission question
STATUS = {"changed_since_start": 409, "identity_conflict": 409, "challenge_invalid": 400}
# Store refusals the person is told about under another name: what they would reveal (that
# another account holds this directory identity) is for the audit and the operators only
PUBLIC_REASON = {"sid_in_use": "identity_conflict"}
UNKNOWN_ALERT_SECONDS = 72 * 3600


def refused(reason: str, *, detail: str = "", status: int = 400) -> EnrolmentRefused:
    return EnrolmentRefused(reason, MESSAGES.get(reason, reason).format(detail=detail or "-"), status)


def new_code() -> str:
    """24 characters of base32 (120 bits), lower case: within the probe's CODE_RE."""
    return base64.b32encode(secrets.token_bytes(15)).decode().lower().rstrip("=")


# ----------------------------------------------------------------- cluster access
class ClusterProbe:
    def __init__(self, spec: sch.ClusterSpec, *, admin_ssh=None, control_dir: str = "", ssh_config_file: str = ""):
        self.spec = spec
        self._admin = admin_ssh
        self._master = None
        self._control_dir = control_dir
        self._ssh_config_file = ssh_config_file

    def _ssh(self):
        if self.spec.via == "admin":
            if self._admin is None:
                raise ProbeError("no admin SSH master")
            return self._admin
        if self._master is None:
            from .ssh import SSHMaster
            base = Path(self._control_dir or (Path.home() / ".config" / "llm-gateway"))
            self._master = SSHMaster(user=self.spec.user, host=self.spec.host, port=self.spec.port,
                                     control_path=str(base / f"llmgw-scheme-{self.spec.name}.sock"),
                                     persist="10m", config_file=self._ssh_config_file,
                                     identity_file=str(Path(self.spec.key).expanduser()))
        return self._master

    async def run(self, *args: str, timeout: float = PROBE_TIMEOUT) -> dict:
        argv = [self.spec.probe if self.spec.via == "admin" else PROBE_NAME, *args]
        try:
            rc, out, err = await asyncio.wait_for(self._ssh().exec_remote(argv, timeout=timeout), timeout + 5)
        except ProbeError:
            raise
        except Exception as e:
            raise ProbeError(f"{self.spec.name}: {type(e).__name__}") from e
        try:
            doc = json.loads((out or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise ProbeError(f"{self.spec.name}: rc={rc}, no JSON reply ({(err or '').strip()[:120]})")
        if not isinstance(doc, dict):
            raise ProbeError(f"{self.spec.name}: reply is not an object")
        if rc != 0 or "error" in doc:
            raise ProbeError(f"{self.spec.name}: refused ({str(doc.get('error'))[:120]})")
        return doc

    async def eligibility(self, name: str) -> dict:
        try:
            doc = await self.run("eligibility", name)
        except ProbeError as e:
            return {"name": name, "outcome": "unknown", "detail": str(e)}
        if doc.get("outcome") not in ("eligible", "ineligible", "unknown"):
            return {"name": name, "outcome": "unknown", "detail": "unexpected probe reply"}
        return doc

    async def check_proof(self, code: str) -> dict:
        return await self.run("enrol-check", self.spec.drop_dir, code)

    async def ensure_drop_dir(self) -> dict:
        return await self.run("enrol-dir", self.spec.drop_dir)


def make_probes(cfg, admin_ssh) -> dict:
    return {c.name: ClusterProbe(c, admin_ssh=admin_ssh,
                                 control_dir=str(Path(cfg.ssh_master_path).parent),
                                 ssh_config_file=getattr(cfg, "ssh_config_file", ""))
            for c in cfg.scheme.clusters}


def combine(answers: list) -> dict:
    """One verdict from several clusters' answers for the same name: eligible on any ->
    eligible; ineligible only when EVERY cluster answered ineligible; otherwise unknown.
    The directory identity (guid) must agree wherever it was reported."""
    guids = {str(a["guid"]).lower() for a in answers if a.get("guid")}
    if len(guids) > 1:
        return {"outcome": "unknown", "detail": "clusters disagree on the directory identity"}
    elig = [a for a in answers if a.get("outcome") == "eligible"]
    if elig:
        return {**elig[0], "outcome": "eligible", "guid": next(iter(guids), None)}
    if answers and all(a.get("outcome") == "ineligible" for a in answers):
        return {**answers[0], "outcome": "ineligible",
                "detail": "; ".join(sorted({a.get("detail") or "ineligible" for a in answers}))}
    return {"outcome": "unknown", "guid": next(iter(guids), None),
            "detail": "; ".join(a.get("detail") or "" for a in answers if a.get("outcome") == "unknown")[:300]}


def _sid(a: dict):
    return str(a["sid"]).strip().upper() if a.get("sid") else None


def combine_identity(answers: list) -> dict:
    """C2 (AD plan rev 3.4), for ISSUING a token: one verdict from every head's answer for
    the name, comparing the (GUID, SID) pair.

    - Conflict: more than one GUID, or more than one SID, among everything the heads
      reported (different GUIDs; the same GUID with different SIDs; different GUIDs with the
      same SID) -> unknown with conflict = True, no token.
    - Eligible needs a complete identity: some head answers eligible WITH a GUID and a SID.
      Eligible without either -> unknown (no token, never ineligible).
    - A head that is unreachable, answers unknown, or reports no SID does not block when
      another head establishes a complete identity; its gap is listed in `notes`.
    - Otherwise as combine(): ineligible only when every head answered ineligible."""
    guids = {str(a["guid"]).lower() for a in answers if a.get("guid")}
    sids = {_sid(a) for a in answers if a.get("sid")}
    if len(guids) > 1 or len(sids) > 1:
        what = "GUID" if len(guids) > 1 else "SID"
        return {"outcome": "unknown", "conflict": True, "guid": min(guids) if guids else None,
                "detail": f"clusters disagree on the directory identity ({what})"}
    complete = [a for a in answers if a.get("outcome") == "eligible" and a.get("guid") and a.get("sid")]
    if complete:
        notes = sorted(f"{a.get('cluster') or '?'}: {'no SID reported' if a.get('guid') else 'no identity'}"
                       for a in answers if a.get("outcome") in ("eligible", "ineligible") and not a.get("sid"))
        notes += sorted(f"{a.get('cluster') or '?'}: unknown" for a in answers if a.get("outcome") == "unknown")
        return {**complete[0], "outcome": "eligible", "guid": next(iter(guids)), "sid": next(iter(sids)),
                "notes": notes}
    if any(a.get("outcome") == "eligible" for a in answers):
        return {"outcome": "unknown", "guid": next(iter(guids), None),
                "detail": "eligible without a complete directory identity (GUID and SID)"}
    return combine(answers)


def identity_status(account: dict, answers: list):
    """C2, nightly: (status, detail) for an account's stored (GUID, SID) against what the
    heads report now, or (None, reason) when no head reported its GUID (left unchanged).
    Never feeds eligibility, and never fills a SID."""
    guid = str(account.get("subject") or "").lower()
    stored = _sid(account)
    mine = [a for a in answers if guid and str(a.get("guid") or "").lower() == guid]
    if not mine:
        return None, "no head reported the account's GUID"
    sids = {_sid(a) for a in mine if a.get("sid")}
    if len(sids) > 1:
        return "sid_conflict", "heads report different SIDs for the account's GUID"
    if stored and sids and sids != {stored}:
        return "sid_conflict", "the directory reports a different SID than the stored one"
    if not stored:
        return "incomplete", "no SID stored (enrolled before SID enforcement)"
    if not sids:
        return "incomplete", "no head reported a SID"
    return "complete", ""


# ----------------------------------------------------------------- enrolment
class Enrolment:
    """The registration / replacement flow behind the portal endpoints."""

    VERIFY_CONCURRENCY = 4

    def __init__(self, cfg, dsn: str, probes: dict, cache: "sch.SchemeCache | None" = None):
        self.cfg, self.dsn, self.probes, self.cache = cfg, dsn, probes, cache
        self._sem = asyncio.Semaphore(self.VERIFY_CONCURRENCY)

    @property
    def settings(self) -> sch.SchemeSettings:
        return self.cfg.scheme

    def commands(self, code: str) -> dict:
        return {c.name: f"install -m 600 /dev/null {c.drop_dir}/{code}" for c in self.settings.clusters}

    async def start(self, *, session_hash: str, username: str, purpose: str) -> dict:
        """A new challenge. Every well-formed name gets the same answer."""
        try:
            name = sch.norm_username(username)
        except ValueError:
            raise refused("bad_name", status=400) from None
        code = new_code()
        try:
            await _db(store.create_challenge(self.dsn, code_hash=sch.token_hash(code), session_hash=session_hash,
                                             username=name, purpose=purpose,
                                             ttl_seconds=self.settings.challenge_seconds,
                                             per_session_hour=self.settings.challenges_per_session_hour))
        except store.SchemeRefused as e:
            raise refused(e.reason, status=429) from None
        except store.SchemeStoreError:
            raise refused("store_unavailable", status=503) from None
        return {"code": code, "username": name, "expires_in": self.settings.challenge_seconds,
                "commands": self.commands(code)}

    async def refresh_cache(self) -> None:
        """Refresh the verification cache after a change; bounded, never raises."""
        if self.cache is None:
            return
        try:
            await asyncio.wait_for(self.cache.refresh(), POST_COMMIT_REFRESH_SECONDS)
        except Exception as e:                   # the 5 s poll catches up
            log.warning("scheme: post-change cache refresh did not finish (%s)", type(e).__name__)

    async def _find_proof(self, code: str):
        """(cluster name, probe reply) of the first cluster holding the file, else raises."""
        errors = 0
        for name, probe in self.probes.items():
            try:
                res = await probe.check_proof(code)
            except ProbeError as e:
                log.warning("scheme: proof check on %s failed: %s", name, e)
                errors += 1
                continue
            if res.get("found"):
                return name, res
        raise refused("cluster_unavailable" if errors else "proof_not_found", status=409 if not errors else 503)

    async def verify(self, *, session_hash: str, code: str, aup_version: str, aup_sha256: str,
                     expected_account_id: str | None = None, actor: str = "self") -> dict:
        """Check the proof and, if it holds, issue the token. Returns the token ONCE."""
        if not (isinstance(code, str) and 20 <= len(code) <= 40 and code.isalnum()):
            raise refused("challenge_invalid", status=400)
        try:
            pending = await _db(store.pending_challenge(self.dsn, code_hash=sch.token_hash(code),
                                                        session_hash=session_hash))
        except store.SchemeStoreError:
            raise refused("store_unavailable", status=503) from None
        if pending is None:
            raise refused("challenge_invalid", status=400)
        async with self._sem:
            cluster, res = await self._find_proof(code)
            if not res.get("ok"):
                raise refused("proof_invalid", detail=str(res.get("problem") or "invalid"), status=400)
            if str(res.get("owner") or "").lower() != pending["username"]:
                raise refused("proof_wrong_owner", status=403)
            # eligible on at least one cluster at this moment (PLAN section 2); C2: EVERY head is
            # asked, so a conflicting identity elsewhere is seen before a token exists
            answers = [{**(res.get("eligibility") or {}), "cluster": cluster}]
            for n, p in self.probes.items():
                if n != cluster:
                    answers.append({**await p.eligibility(pending["username"]), "cluster": n})
            el = combine_identity(answers)
            if el.get("conflict"):
                await self._refuse_identity_conflict(code, session_hash, pending["username"], cluster, el, actor)
            if el.get("outcome") == "unknown":
                raise refused("eligibility_unknown", status=503)
            if el.get("outcome") != "eligible":
                raise refused("not_eligible", detail=str(el.get("detail") or "-"), status=403)
            guid = str(el.get("guid") or "")
            if not guid or not el.get("sid"):
                raise refused("eligibility_unknown", status=503)
        spec = self.settings.cluster(cluster)
        token = sch.new_token()
        try:
            out = await _db(store.complete_enrolment(
                self.dsn, code_hash=sch.token_hash(code), session_hash=session_hash, cluster=cluster,
                attested_uid=int(res.get("uid") or -1), username=pending["username"],
                issuer=spec.issuer if spec else "staff.main.example.edu", subject=guid.lower(), sid=el.get("sid"),
                identity_notes=el.get("notes") or None,
                aup_version=aup_version, aup_sha256_=aup_sha256,
                invitations_required=self.settings.invitations_required,
                new_token_hash=sch.token_hash(token), new_token_prefix=sch.token_prefix(token),
                token_days=self.settings.token_days, expected_account_id=expected_account_id, actor=actor,
                retire=False))
        except store.SchemeRefused as e:
            await self._retire(code, session_hash, e.reason, actor,
                               {"username": pending["username"], "guid": guid.lower(), "cluster": cluster,
                                **e.detail})
            reason = PUBLIC_REASON.get(e.reason, e.reason)
            raise refused(reason, status=STATUS.get(reason, 403)) from None
        except store.SchemeStoreError:
            raise refused("store_unavailable", status=503) from None
        # COMMITTED: the token exists from here on. Nothing below may raise, or the person
        # would lose a token that is already valid (review of 7f2d5a1, finding 5).
        await self.refresh_cache()               # usable on this gateway at once (bounded)
        log.info("scheme: %s account %s via %s (token %s; replaced %s)",
                 "created" if out["created"] else "token replaced for", out["account_id"], cluster,
                 sch.token_prefix(token), out["replaced"])
        return {**out, "token": token, "token_prefix": sch.token_prefix(token), "cluster": cluster}

    async def _retire(self, code, session_hash, reason, actor, detail) -> None:
        """Retires a refused challenge and audits the refusal, under its OWN deadline (not the
        enrolment's), so the refusal is returned whatever happens here; a failure or a
        timeout is logged and counted (AD plan rev 3.4, refusal auditing)."""
        try:
            await _db(store.retire_refused_challenge(self.dsn, code_hash=sch.token_hash(code),
                                                     session_hash=session_hash, reason=reason, actor=actor,
                                                     detail=detail))
        except store.SchemeStoreError as e:      # the deadline expired (the store counts its own errors)
            store.REFUSAL_AUDIT_FAILURES += 1
            log.warning("scheme: a refused enrolment's challenge was not retired (reason %s): %s", reason, e)

    async def _refuse_identity_conflict(self, code, session_hash, username, cluster, el, actor):
        """No token; the challenge is retired and the conflict audited (best effort), and an
        operator alert is logged. Always raises."""
        log.warning("scheme: ALERT identity conflict (proof on %s): %s; enrolment refused, see the "
                    "enrolment.refuse audit", cluster, el.get("detail"))
        await self._retire(code, session_hash, "identity_conflict", actor,
                           {"username": username, "guid": el.get("guid"), "cluster": cluster,
                            "detail": el.get("detail")})
        raise refused("identity_conflict", status=STATUS["identity_conflict"])


# ----------------------------------------------------------------- periodic re-check
async def recheck_all(cfg, dsn: str, probes: dict, *, actor: str = "eligibility-loop") -> dict:
    """Ask every cluster about every open account, combine per account, apply the rules."""
    accounts = await store.accounts_for_recheck(dsn)
    results, statuses = [], []
    for a in accounts:
        answers = [await p.eligibility(a["username"]) for p in probes.values()]
        st, why = identity_status(a, answers)          # C2: kept apart from eligibility
        # the status is written only while the (GUID, SID, status, status time) it was computed
        # from is still stored, the verdict only while the GUID, the name asked about and the
        # account's last token change are: an operator resolution, a re-enrolment, a replacement
        # or a revocation may commit while the heads are asked
        statuses.append({"account_id": a["account_id"], "subject": a["subject"], "sid": a["sid"],
                         "stored_status": a["identity_status"], "stored_status_at_us": a["identity_status_at_us"],
                         "identity_status": st, "detail": why})
        v = combine(answers)
        if v.get("guid") and a.get("subject") and v["guid"].lower() != a["subject"].lower():
            # the name now belongs to a different directory account (rename or reuse):
            # not this person any more; re-enrolment under the new name restores access
            v = {"outcome": "ineligible", "detail": "account name now belongs to a different directory account"}
        results.append({"account_id": a["account_id"], "username": a["username"], "cluster": "all",
                        "outcome": v["outcome"], "detail": v.get("detail") or "", "subject": a["subject"],
                        "token_revision": a["token_revision"]})
    res = await store.apply_eligibility_run(dsn, results, actor=actor)
    log.info("scheme: eligibility run %s", res)
    try:
        res["identity"] = await store.set_identity_statuses(dsn, statuses, actor=actor)
    except store.SchemeStoreError as e:
        log.warning("scheme: identity status not stored this run: %s", e)
        res["identity"] = {"error": str(e)}
    # the 72-hour rule is an operator ALERT, not a suspension (PLAN sections 2 and 11a)
    now = time.time()
    after = await store.accounts_for_recheck(dsn)
    overdue = [a["username"] for a in after
               if a.get("unknown_since") and now - a["unknown_since"] > UNKNOWN_ALERT_SECONDS]
    if overdue:
        log.warning("scheme: ALERT eligibility unknown for more than 72 h: %s", ", ".join(overdue[:50]))
    res["unknown_over_72h"] = len(overdue)
    conflicts = [str(a["account_id"]) for a in after if a.get("identity_status") == "sid_conflict"]
    if conflicts:
        log.warning("scheme: ALERT identity sid_conflict (SSO linking blocked, operator review) for accounts: %s",
                    ", ".join(conflicts[:50]))
    res["sid_conflict"] = len(conflicts)
    return res


async def refresh_loop(cache: "sch.SchemeCache", stop: asyncio.Event) -> None:
    """Keeps the verification cache current (every poll_seconds)."""
    while not stop.is_set():
        try:
            # a half-dead server can hang a query past the connect timeout: bound it, so
            # the cache ages (and fails closed) instead of the loop stalling silently
            await asyncio.wait_for(cache.refresh(), timeout=REFRESH_TIMEOUT)
        except asyncio.TimeoutError:
            cache.last_error = "refresh timed out"
            log.warning("scheme: token store refresh timed out; cache age %s s", cache.age())
        try:
            await asyncio.wait_for(stop.wait(), timeout=cache.settings.poll_seconds)
        except asyncio.TimeoutError:
            pass


async def eligibility_loop(cfg, dsn: str, probes: dict, stop: asyncio.Event, *, is_active,
                           interval_seconds: float = 86400.0, first_delay: float = 600.0) -> None:
    """The nightly re-check, on the ACTIVE gateway only (a passive standby never runs it)."""
    delay = first_delay
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=delay)
            return
        except asyncio.TimeoutError:
            pass
        delay = interval_seconds
        if not is_active():
            continue
        t0 = time.monotonic()
        try:
            await recheck_all(cfg, dsn, probes)
        except store.SchemeStoreError as e:
            log.warning("scheme: eligibility run skipped, store unavailable: %s", e)
        except Exception:
            log.exception("scheme: eligibility run failed")
        log.info("scheme: eligibility run took %.1f s", time.monotonic() - t0)
