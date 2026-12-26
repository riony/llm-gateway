"""v0.4.2 portal foundation: the read-only browser portal and its sessions
(the internal user-platform plan; FUTURE_WORK item 14).

Boundaries (owner-approved 2026-10-16):
  * A session is created by presenting an existing API token ONCE, in a POST body (never
    a URL, never stored by the page). It is an L0, READ-ONLY session: it can show the
    caller's own usage and the models they may use, and end itself. Nothing here issues,
    revokes or changes anything; that needs a cluster-login proof (Phase B).
  * Server-side sessions (SQLite beside the ledger, 0600): the cookie holds a random
    secret; the table holds its sha256, the token prefix, user, group, role, level,
    created / last-seen / absolute-expiry times, a CSRF secret and a revoked flag.
    12 h idle, 7 d absolute. The cookie is HttpOnly, SameSite=Strict, Path=/portal (so
    it is never sent to /v1/*), and Secure whenever the request arrived over TLS.
  * Every portal request re-checks the token the session came from: revoked or gone
    (prefix no longer active in the store) ends the session. "Sign out all sessions"
    ends every session of this (group, user).
  * The page is one HTML file (portal.html); its scripts call /portal/api/* with the
    cookie (same-origin) and send the CSRF secret on every POST. No localStorage.
  * Scope: the API functions behind the pages are exactly the bearer endpoints'
    (app.state.portal_usage_window / portal_status), so the two never disagree.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from fastapi import HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

from . import scheme as scheme_mod
from .auth import AuthCtx
from .config import GatewayConfig

log = logging.getLogger("llm_gateway.portal")

COOKIE = "llmgw_portal"
IDLE_SECONDS = 12 * 3600
ABSOLUTE_SECONDS = 7 * 86400
PATH = "/portal"
# Session SQLite work never runs on the event loop (review of a5881e8, finding 1: a held
# lock delayed every other request): it runs on the default executor with a 1 s busy
# timeout and a bounded wait; past it the portal answers 503, the API is untouched.
SESSION_BUSY_TIMEOUT = 1.0
SESSION_OP_SECONDS = 2.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id           TEXT PRIMARY KEY,          -- sha256 of the cookie secret
    token_prefix TEXT NOT NULL,
    user         TEXT NOT NULL,
    grp          TEXT NOT NULL,
    role         TEXT NOT NULL,
    level        TEXT NOT NULL DEFAULT 'L0',
    csrf         TEXT NOT NULL,
    created_at   INTEGER NOT NULL,
    last_seen_at INTEGER NOT NULL,
    expires_at   INTEGER NOT NULL,          -- absolute
    revoked_at   INTEGER
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(grp, user);
"""
# Phase B (B1): when the session last completed a cluster-login proof (L2). Sensitive
# actions need one within STEP_UP_SECONDS (PLAN section 3, "Sessions").
_MIGRATIONS = ("ALTER TABLE sessions ADD COLUMN l2_at INTEGER",)
STEP_UP_SECONDS = 15 * 60
ENROL_COOKIE = "llmgw_enrol"


def _h(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


class SessionStore:
    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        con = self._connect()
        try:
            con.executescript(_SCHEMA)
            cols = {r[1] for r in con.execute("PRAGMA table_info(sessions)")}
            for stmt in _MIGRATIONS:
                if stmt.split()[-2] not in cols:
                    try:
                        con.execute(stmt)
                    except sqlite3.OperationalError as e:     # the other blue-green instance won
                        if "duplicate column" not in str(e):
                            raise
            con.commit()
        finally:
            con.close()
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=SESSION_BUSY_TIMEOUT)
        con.row_factory = sqlite3.Row
        return con

    def create(self, rec, *, now: int | None = None, level: str = "L0") -> tuple[str, str]:
        """(cookie secret, csrf) for a token record. level "L2" = opened by a fresh
        cluster-login proof (the step-up clock starts now)."""
        now = int(now or time.time())
        secret, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
        with self._lock:
            con = self._connect()
            try:
                con.execute("INSERT INTO sessions (id, token_prefix, user, grp, role, level, csrf, created_at, "
                            "last_seen_at, expires_at, l2_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (_h(secret), rec.prefix, rec.user, rec.group, rec.role, level, csrf, now, now,
                             now + ABSOLUTE_SECONDS, now if level == "L2" else None))
                con.commit()
            finally:
                con.close()
        return secret, csrf

    def get(self, secret: str, *, now: int | None = None, touch: bool = True) -> dict | None:
        """The live session for a cookie secret, or None (expired, revoked, unknown)."""
        if not secret:
            return None
        now = int(now or time.time())
        with self._lock:
            con = self._connect()
            try:
                row = con.execute("SELECT * FROM sessions WHERE id = ?", (_h(secret),)).fetchone()
                if row is None or row["revoked_at"] is not None:
                    return None
                if now >= row["expires_at"] or now - row["last_seen_at"] >= IDLE_SECONDS:
                    con.execute("UPDATE sessions SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL", (now, row["id"]))
                    con.commit()
                    return None
                if touch and now - row["last_seen_at"] >= 60:
                    con.execute("UPDATE sessions SET last_seen_at = ? WHERE id = ?", (now, row["id"]))
                    con.commit()
                return dict(row)
            finally:
                con.close()

    def end(self, secret: str, *, now: int | None = None) -> None:
        now = int(now or time.time())
        with self._lock:
            con = self._connect()
            try:
                con.execute("UPDATE sessions SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL", (now, _h(secret)))
                con.commit()
            finally:
                con.close()

    def end_all(self, group: str, user: str, *, now: int | None = None) -> int:
        now = int(now or time.time())
        with self._lock:
            con = self._connect()
            try:
                cur = con.execute("UPDATE sessions SET revoked_at = ? WHERE grp = ? AND user = ? AND revoked_at IS NULL",
                                  (now, group, user))
                con.commit()
                return cur.rowcount
            finally:
                con.close()

    def end_token(self, prefix: str, *, now: int | None = None) -> int:
        now = int(now or time.time())
        with self._lock:
            con = self._connect()
            try:
                cur = con.execute("UPDATE sessions SET revoked_at = ? WHERE token_prefix = ? AND revoked_at IS NULL",
                                  (now, prefix))
                con.commit()
                return cur.rowcount
            finally:
                con.close()

    def live_count(self, group: str, user: str, *, now: int | None = None) -> int:
        now = int(now or time.time())
        con = self._connect()
        try:
            return con.execute("SELECT count(*) FROM sessions WHERE grp = ? AND user = ? AND revoked_at IS NULL "
                               "AND expires_at > ? AND last_seen_at > ?", (group, user, now, now - IDLE_SECONDS)).fetchone()[0]
        finally:
            con.close()


async def _off_loop(fn, *a):
    """Run a session-store call on the default executor, bounded; 503 when it cannot."""
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(loop.run_in_executor(None, lambda: fn(*a)), SESSION_OP_SECONDS)
    except asyncio.TimeoutError:
        raise HTTPException(503, "portal session store busy; try again")
    except sqlite3.Error as e:
        log.warning("portal session store error: %s", e)
        raise HTTPException(503, "portal session store unavailable")


def _token_record_active(cfg: GatewayConfig, prefix: str):
    """The ACTIVE store record behind a session's token prefix, or None. The store is
    the authority: a revoke ends the session at its next request."""
    store = cfg.token_store
    if store is None or not store.available():
        return None
    for r in store.list_all():
        if r.prefix == prefix and r.is_active():
            return r
    return None


class _SessionRec:
    """The four fields SessionStore.create reads, for a token that is not a TokenRecord."""

    def __init__(self, *, prefix: str, user: str, group: str, role: str):
        self.prefix, self.user, self.group, self.role = prefix, user, group, role


def _secure(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"


def _set_cookie(resp: Response, request: Request, secret: str) -> None:
    resp.set_cookie(COOKIE, secret, max_age=ABSOLUTE_SECONDS, path=PATH, httponly=True,
                    samesite="strict", secure=_secure(request))


def _clear_cookie(resp: Response) -> None:
    resp.delete_cookie(COOKIE, path=PATH)


_PAGE = None


def _page() -> str:
    global _PAGE
    if _PAGE is None:
        _PAGE = (Path(__file__).parent / "portal.html").read_text()
    return _PAGE


def register_portal_routes(app, cfg: GatewayConfig) -> None:
    # [gateway] portal_sessions_db, else the LLMGW_PORTAL_SESSIONS_DB environment (the test
    # suite points it at a temp dir so no test ever writes beside the real ledger), else
    # beside the ledger.
    path = (getattr(cfg, "portal_sessions_db", "") or os.environ.get("LLMGW_PORTAL_SESSIONS_DB", "")
            or str(Path.home() / ".config" / "llm-gateway" / "portal-sessions.db"))
    try:
        store = SessionStore(path)
    except Exception as e:                              # the API never depends on the portal
        log.error("portal sessions store unavailable at %s (%s): portal disabled", path, e)
        store = None
    app.state.portal_sessions = store

    async def _session(request: Request) -> tuple[dict, AuthCtx]:
        """The live session of this request, and the AuthCtx it stands for. 401 otherwise.
        The token behind it must still be active in the store, with the same user,
        group and role (a re-issued prefix is a different token)."""
        if store is None:
            raise HTTPException(503, "portal unavailable")
        secret = request.cookies.get(COOKIE, "")
        sess = await _off_loop(store.get, secret)
        if sess is None:
            raise HTTPException(401, "no portal session")
        if scheme_mod.is_scheme_token(sess["token_prefix"]):
            return sess, await _scheme_ctx(sess, secret)
        rec = _token_record_active(cfg, sess["token_prefix"])
        if rec is None or (rec.user, rec.group, rec.role) != (sess["user"], sess["grp"], sess["role"]):
            await _off_loop(store.end, secret)
            raise HTTPException(401, "the token behind this session is no longer active")
        ctx = AuthCtx(user=rec.user, group=rec.group, role=rec.role, token_prefix=rec.prefix,
                      label=rec.label or "", allowed_models=tuple(rec.allowed_models or []),
                      default_group=cfg.default_group)
        return sess, ctx

    async def _scheme_ctx(sess: dict, secret: str) -> AuthCtx:
        """Phase B (B1): a session opened with a scheme token, re-checked against the
        scheme cache on every request. A stale cache answers 503 (the session survives);
        a revoked, expired, suspended or closed token ends the session."""
        cache = getattr(app.state, "scheme_cache", None) if cfg.scheme.enabled else None
        if cache is None:
            raise HTTPException(503, "scheme accounts unavailable")
        if not cache.fresh():
            raise HTTPException(503, "scheme accounts unavailable; try again later")
        cache.check_group(cfg)            # 503 without a (route-only) scheme group; the session stays
        e = cache.entry_by_prefix(sess["token_prefix"])
        if e is None or not cache.portal_usable(e) or e.account_id != sess["user"] \
                or sess["grp"] != cfg.scheme.group:
            await _off_loop(store.end, secret)
            raise HTTPException(401, "the token behind this session is no longer active")
        # suspended for 'aup' only: the session stays, flagged, so the person can accept
        sess["policy_pending"] = bool(e.suspended)
        return AuthCtx(user=e.account_id, group=cfg.scheme.group, role="member", token_prefix=e.prefix,
                       label="scheme", default_group=cfg.default_group, scheme=True,
                       account_id=e.account_id, display_name=e.username)

    app.state.portal_session_of = _session            # portal_scheme.py builds on it

    def _csrf(request: Request, sess: dict) -> None:
        got = request.headers.get("x-csrf", "")
        if not got or not secrets.compare_digest(got, sess["csrf"]):
            raise HTTPException(403, "missing or wrong CSRF token")

    @app.get(PATH)
    async def portal_page() -> HTMLResponse:
        return HTMLResponse(_page(), headers={"Cache-Control": "no-store",
                                              "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                                                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:",
                                              "Referrer-Policy": "no-referrer",
                                              "X-Frame-Options": "DENY"})

    @app.post(PATH + "/api/login")
    async def portal_login(request: Request):
        """Start a READ-ONLY session from an existing API token (POST body only)."""
        if store is None:
            raise HTTPException(503, "portal unavailable")
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "JSON body with a token is required")
        token = str((body or {}).get("token") or "")
        if not token or len(token) > 128:
            raise HTTPException(400, "token required")
        if request.url.query:                                   # never from a URL
            raise HTTPException(400, "no query parameters on login")
        if scheme_mod.is_scheme_token(token):
            return await _scheme_login(request, token)
        s = cfg.token_store
        rec = s.verify(token) if s is not None and s.available() else None
        if rec is None:
            # the same answer for an unknown, revoked or malformed token
            raise HTTPException(401, "invalid token")
        secret, csrf = await _off_loop(store.create, rec)
        resp = JSONResponse({"user": rec.user, "group": rec.group, "role": rec.role, "level": "L0",
                             "csrf": csrf, "read_only": True})
        _set_cookie(resp, request, secret)
        log.info("portal: session opened for %s/%s (%s)", rec.group, rec.user, rec.prefix)
        return resp

    async def _scheme_login(request: Request, token: str):
        """A scheme token opens an L0 session like a legacy one; it is verified only by
        the scheme cache (never the legacy store) and the same 401 covers unknown,
        revoked and malformed tokens. 503 / 403 (store stale, account suspended) are
        told as such: the caller has just proven possession of the token."""
        cache = getattr(app.state, "scheme_cache", None) if cfg.scheme.enabled else None
        if not cfg.scheme.enabled:
            raise HTTPException(401, "invalid token")
        if cache is None:
            raise HTTPException(503, "scheme accounts unavailable")
        e = cache.portal_entry(token, cfg)                # 503 / 401 / 403 (not for 'aup' alone)
        rec = _SessionRec(prefix=e.prefix, user=e.account_id, group=cfg.scheme.group, role="member")
        secret, csrf = await _off_loop(store.create, rec)
        resp = JSONResponse({"user": e.username, "group": cfg.scheme.group, "role": "member", "level": "L0",
                             "csrf": csrf, "read_only": True, "scheme": True,
                             "policy_required": bool(e.suspended)})
        _set_cookie(resp, request, secret)
        log.info("portal: scheme session opened for account %s (%s)", e.account_id, e.prefix)
        return resp

    @app.get(PATH + "/api/me")
    async def portal_me(request: Request):
        sess, ctx = await _session(request)
        live = await _off_loop(store.live_count, ctx.group, ctx.user)
        avail_groups = sorted(cfg.groups.keys()) if ctx.is_superadmin else (
            [ctx.group] if ctx.is_owner_level else []
        )
        out = {"user": ctx.display_name if ctx.scheme else ctx.user, "group": ctx.group, "role": ctx.role,
               "level": sess["level"], "token_label": ctx.label, "token_prefix": ctx.token_prefix,
               "read_only": not ctx.scheme, "scheme": ctx.scheme,
               "can_view_group_usage": bool(ctx.is_owner_level),
               "is_superadmin": bool(ctx.is_superadmin),
               "available_groups": avail_groups,
               "session": {"created_at": sess["created_at"], "expires_at": sess["expires_at"],
                           "live_sessions_this_gateway": live},
               "csrf": sess["csrf"]}
        if ctx.scheme:
            l2 = sess.get("l2_at")
            out["step_up_until"] = (l2 + STEP_UP_SECONDS) if l2 else None
            out["policy_required"] = bool(sess.get("policy_pending"))
        return out

    @app.get(PATH + "/api/status")
    async def portal_status(request: Request):
        _sess, ctx = await _session(request)
        res = app.state.portal_status(ctx)
        return await res if inspect.isawaitable(res) else res

    @app.get(PATH + "/api/usage")
    async def portal_usage(request: Request, range: str = "24h", bucket: str = "hour",
                           since: str | None = None, until: str | None = None):
        _sess, ctx = await _session(request)
        return await app.state.portal_usage_window(ctx, range, bucket, since=since, until=until)

    @app.get(PATH + "/api/usage.csv")
    async def portal_usage_csv(request: Request, range: str = "24h", bucket: str = "hour",
                               since: str | None = None, until: str | None = None):
        import re
        from . import portal_api
        _sess, ctx = await _session(request)
        win = await app.state.portal_usage_window(ctx, range, bucket, since=since, until=until)
        body = await _off_loop(portal_api.usage_csv, win)
        safe_user = re.sub(r"[^A-Za-z0-9._-]", "_", str(ctx.user))
        safe_grp = re.sub(r"[^A-Za-z0-9._-]", "_", str(ctx.group))
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={"Cache-Control": "no-store",
                     "Content-Disposition": f'attachment; filename="usage-{safe_grp}-{safe_user}-{win["range"]}.csv"'},
        )

    @app.get(PATH + "/api/group-usage")
    async def portal_group_usage(request: Request, group: str | None = None, range: str = "24h",
                                 bucket: str = "hour", since: str | None = None, until: str | None = None):
        _sess, ctx = await _session(request)
        return await app.state.portal_group_usage_window(
            ctx, group=group, range_key=range, bucket=bucket, since=since, until=until
        )

    @app.get(PATH + "/api/group-usage.csv")
    async def portal_group_usage_csv(request: Request, group: str | None = None, range: str = "24h",
                                     bucket: str = "hour", since: str | None = None, until: str | None = None):
        import re
        from . import portal_api
        _sess, ctx = await _session(request)
        win = await app.state.portal_group_usage_window(
            ctx, group=group, range_key=range, bucket=bucket, since=since, until=until
        )
        body = await _off_loop(portal_api.group_usage_csv, win)
        glabel = "all-groups" if win.get("group") == "*" else re.sub(
            r"[^A-Za-z0-9._-]", "_", str(win.get("group") or ctx.group))
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={"Cache-Control": "no-store",
                     "Content-Disposition": f'attachment; filename="group-usage-{glabel}-{win["range"]}.csv"'},
        )

    @app.post(PATH + "/api/logout")
    async def portal_logout(request: Request):
        sess, _ctx = await _session(request)
        _csrf(request, sess)
        await _off_loop(store.end, request.cookies.get(COOKIE, ""))
        resp = JSONResponse({"ok": True})
        _clear_cookie(resp)
        return resp

    @app.post(PATH + "/api/logout-all")
    async def portal_logout_all(request: Request):
        """End every session of this account ON THIS GATEWAY (sessions are per gateway
        until Phase B moves them into the shared store)."""
        sess, ctx = await _session(request)
        _csrf(request, sess)
        n = await _off_loop(store.end_all, ctx.group, ctx.user)
        resp = JSONResponse({"ok": True, "ended": n, "scope": "this gateway"})
        _clear_cookie(resp)
        return resp

    # Phase B (B1): registration, token replacement and the account view (404 while
    # [scheme] is disabled)
    from .portal_scheme import register_scheme_routes
    register_scheme_routes(app, cfg)
