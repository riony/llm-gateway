"""Phase B (B1): the portal's free-scheme endpoints (PLAN sections 3, 4, 14.3).

  GET  /portal/api/scheme             open? the policy in force, the clusters and their drop
                                      directories (nothing about any account)
  POST /portal/api/scheme/challenge   {username}: a proof code bound to this browser (an
                                      HttpOnly enrolment cookie); signed in with a scheme
                                      session, the code is for replacing that account's token
  POST /portal/api/scheme/verify      {code, aup_version, aup_sha256}: check the proof file,
                                      then issue the token -- shown ONCE in this reply -- and
                                      open a fresh L2 session for it
  GET  /portal/api/scheme/account     the signed-in account: token metadata, policy
                                      acceptances, recent eligibility checks
  POST /portal/api/scheme/revoke      revoke the signed-in account's token (needs a
                                      cluster-login proof within the last 15 minutes)
  POST /portal/api/scheme/accept-policy  {aup_version, aup_sha256}: accept the policy in
                                      force; lifts a suspension for 'aup' only. A token whose
                                      ONLY suspension is 'aup' still opens a (read-only) portal
                                      session, flagged policy_required, so the person can accept;
                                      the API keeps refusing it (403) until they do

Every route answers 404 while [scheme] is disabled. Requests that change state carry a
custom header (x-portal before sign-in, x-csrf after), so a cross-site form cannot send
them; cookies are HttpOnly, SameSite=Strict, Path=/portal. The pre-proof replies are the
same for every well-formed name. In-memory rate limits per client address and in total
sit in front of the store's per-browser challenge limit.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections import deque

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from . import enrolment as enr
from . import portal as P
from . import scheme as sch
from .db import scheme as store

log = logging.getLogger("llm_gateway.portal_scheme")

STORE_READ_SECONDS = 5.0
CHALLENGES_PER_IP_HOUR = 10
CHALLENGES_PER_HOUR = 300
VERIFIES_PER_IP_HOUR = 60


class _Window:
    """Sliding one-hour counters (per key and in total). Per gateway, in memory: a bound
    on abuse, not an accounting record."""

    def __init__(self, per_key: int, total: int | None = None, seconds: float = 3600.0):
        self.per_key, self.total, self.seconds = per_key, total, seconds
        self._keys: dict[str, deque] = {}
        self._all: deque = deque()

    def hit(self, key: str, now: float | None = None) -> bool:
        now = now or time.monotonic()
        q = self._keys.setdefault(key, deque())
        for d in (q, self._all):
            while d and now - d[0] > self.seconds:
                d.popleft()
        if len(q) >= self.per_key or (self.total is not None and len(self._all) >= self.total):
            return False
        q.append(now)
        self._all.append(now)
        if len(self._keys) > 10000:                              # bounded memory
            for k in [k for k, v in self._keys.items() if not v][:5000]:
                self._keys.pop(k, None)
        return True


def register_scheme_routes(app, cfg) -> None:
    challenges = _Window(CHALLENGES_PER_IP_HOUR, CHALLENGES_PER_HOUR)
    verifies = _Window(VERIFIES_PER_IP_HOUR)
    path = P.PATH + "/api/scheme"

    def _enabled():
        svc = getattr(app.state, "scheme_enrolment", None)
        if not cfg.scheme.enabled:
            raise HTTPException(404, "not found")
        if svc is None:
            raise HTTPException(503, "registration unavailable")
        if svc.cache is not None:
            svc.cache.check_group(cfg)      # no (route-only) scheme group: nothing here works (503)
        return svc

    def _ip(request: Request) -> str:
        return request.client.host if request.client else "?"

    def _pre_auth_guard(request: Request) -> None:
        if request.headers.get("x-portal") != "1":
            raise HTTPException(403, "missing x-portal header")
        if request.url.query:
            raise HTTPException(400, "no query parameters")

    async def _json(request: Request) -> dict:
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "JSON body required")
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON object required")
        return body

    async def _scheme_session(request: Request):
        """(session, ctx) of a signed-in SCHEME session, else None (no or other session)."""
        if not request.cookies.get(P.COOKIE):
            return None
        try:
            sess, ctx = await app.state.portal_session_of(request)
        except HTTPException as e:
            if e.status_code == 401:
                return None
            raise
        return (sess, ctx) if ctx.scheme else None

    async def _active_aup(svc):
        try:
            return await asyncio.wait_for(store.active_aup(svc.dsn), STORE_READ_SECONDS)
        except (store.SchemeStoreError, asyncio.TimeoutError):
            raise HTTPException(503, enr.MESSAGES["store_unavailable"])

    def _err(e: enr.EnrolmentRefused) -> JSONResponse:
        return JSONResponse({"error": e.reason, "message": e.message}, status_code=e.status)

    @app.get(path)
    async def scheme_info():
        svc = _enabled()
        aup = await _active_aup(svc)
        return {"enabled": True, "open": aup is not None, "invitation_only": cfg.scheme.invitations_required,
                "token_days": cfg.scheme.token_days, "challenge_seconds": cfg.scheme.challenge_seconds,
                "clusters": [{"name": c.name, "drop_dir": c.drop_dir} for c in cfg.scheme.clusters],
                "aup": aup}

    @app.post(path + "/challenge")
    async def scheme_challenge(request: Request):
        svc = _enabled()
        _pre_auth_guard(request)
        body = await _json(request)
        if not challenges.hit(_ip(request)):
            return _err(enr.refused("rate_limited", status=429))
        if await _active_aup(svc) is None:
            return _err(enr.refused("registration_closed", status=403))
        signed_in = await _scheme_session(request)
        secret = request.cookies.get(P.ENROL_COOKIE) or secrets.token_urlsafe(32)
        try:
            out = await svc.start(session_hash=sch.token_hash("enrol:" + secret),
                                  username=str(body.get("username") or ""),
                                  purpose="replace" if signed_in else "register")
        except enr.EnrolmentRefused as e:
            return _err(e)
        resp = JSONResponse({**out, "purpose": "replace" if signed_in else "register"})
        resp.set_cookie(P.ENROL_COOKIE, secret, max_age=cfg.scheme.challenge_seconds + 300, path=P.PATH,
                        httponly=True, samesite="strict", secure=P._secure(request))
        return resp

    @app.post(path + "/verify")
    async def scheme_verify(request: Request):
        svc = _enabled()
        _pre_auth_guard(request)
        body = await _json(request)
        if not verifies.hit(_ip(request)):
            return _err(enr.refused("rate_limited", status=429))
        secret = request.cookies.get(P.ENROL_COOKIE, "")
        if not secret:
            return _err(enr.refused("challenge_invalid"))
        signed_in = await _scheme_session(request)
        try:
            out = await svc.verify(session_hash=sch.token_hash("enrol:" + secret), code=str(body.get("code") or ""),
                                   aup_version=str(body.get("aup_version") or ""),
                                   aup_sha256=str(body.get("aup_sha256") or ""),
                                   expected_account_id=signed_in[1].account_id if signed_in else None)
        except enr.EnrolmentRefused as e:
            return _err(e)
        # COMMITTED: the token exists. The reply carries it whatever happens to the portal
        # session below (review of 7f2d5a1, finding 5: a session-store error answered 503 and
        # the token was lost, while a retried proof said challenge_invalid).
        body_out = {"token": out["token"], "token_prefix": out["token_prefix"], "expires_at": out["expires_at"],
                    "created": out["created"], "replaced": bool(out["replaced"]), "username": out["username"],
                    "shown_once": True, "session": {"ok": True}}
        new_secret = None
        sessions = app.state.portal_sessions
        try:
            if sessions is None:
                raise HTTPException(503, "portal sessions unavailable")
            rec = P._SessionRec(prefix=out["token_prefix"], user=out["account_id"], group=cfg.scheme.group,
                                role="member")
            new_secret, csrf = await P._off_loop(lambda: sessions.create(rec, level="L2"))
            body_out["csrf"] = csrf
        except Exception as e:
            log.warning("scheme: token %s issued but the portal session failed (%s)", out["token_prefix"],
                        getattr(e, "detail", None) or type(e).__name__)
            body_out["session"] = {"ok": False, "warning": "Your token was issued, but the portal could not "
                                   "sign you in. Copy the token now; you can sign in with it later."}
        if signed_in and new_secret is not None:                  # the old token's session
            try:
                await P._off_loop(sessions.end, request.cookies.get(P.COOKIE, ""))
            except Exception:
                pass                                              # it dies at its next request anyway
        resp = JSONResponse(body_out, headers={"Cache-Control": "no-store"})
        if new_secret is not None:
            P._set_cookie(resp, request, new_secret)
        resp.delete_cookie(P.ENROL_COOKIE, path=P.PATH)
        return resp

    @app.get(path + "/account")
    async def scheme_account(request: Request):
        svc = _enabled()
        got = await _scheme_session(request)
        if got is None:
            raise HTTPException(401, "no scheme session")
        _sess, ctx = got
        try:
            view = await asyncio.wait_for(store.account_view(svc.dsn, ctx.account_id), STORE_READ_SECONDS)
        except (store.SchemeStoreError, asyncio.TimeoutError):
            raise HTTPException(503, enr.MESSAGES["store_unavailable"])
        if view is None:
            raise HTTPException(401, "no scheme session")
        return view

    @app.post(path + "/revoke")
    async def scheme_revoke(request: Request):
        svc = _enabled()
        got = await _scheme_session(request)
        if got is None:
            raise HTTPException(401, "no scheme session")
        sess, ctx = got
        got_csrf = request.headers.get("x-csrf", "")
        if not got_csrf or not secrets.compare_digest(got_csrf, sess["csrf"]):
            raise HTTPException(403, "missing or wrong CSRF token")
        l2 = sess.get("l2_at")
        if not l2 or time.time() - l2 > P.STEP_UP_SECONDS:
            return JSONResponse({"error": "step_up_required",
                                 "message": "Confirm with a cluster-login proof first (replace the token, "
                                            "or sign in again through registration)."}, status_code=403)
        try:
            prefix = await enr._db(store.revoke_token(svc.dsn, actor=f"self:{ctx.account_id}",
                                                      reason="revoked by owner", account_id=ctx.account_id,
                                                      prefix=ctx.token_prefix))
        except store.SchemeStoreError:
            raise HTTPException(503, enr.MESSAGES["store_unavailable"])
        await svc.refresh_cache()
        try:
            await P._off_loop(app.state.portal_sessions.end, request.cookies.get(P.COOKIE, ""))
        except Exception:
            pass                                                  # the token is gone: the session dies anyway
        resp = JSONResponse({"ok": True, "revoked": prefix})
        P._clear_cookie(resp)
        return resp

    @app.post(path + "/accept-policy")
    async def scheme_accept_policy(request: Request):
        """Accept the policy in force for the signed-in account (PLAN 11a: a new version is
        accepted before further use). Works for a session whose token is suspended for
        'aup' only; lifts that suspension and nothing else."""
        svc = _enabled()
        got = await _scheme_session(request)
        if got is None:
            raise HTTPException(401, "no scheme session")
        sess, ctx = got
        got_csrf = request.headers.get("x-csrf", "")
        if not got_csrf or not secrets.compare_digest(got_csrf, sess["csrf"]):
            raise HTTPException(403, "missing or wrong CSRF token")
        body = await _json(request)
        try:
            await enr._db(store.accept_aup(svc.dsn, ctx.account_id, str(body.get("aup_version") or ""),
                                           str(body.get("aup_sha256") or ""), actor=f"self:{ctx.account_id}"))
        except store.SchemeRefused as e:
            return _err(enr.refused(e.reason, status=409))
        except store.SchemeStoreError:
            raise HTTPException(503, enr.MESSAGES["store_unavailable"])
        await svc.refresh_cache()
        return {"ok": True}
