"""The free scheme (Phase B, the internal user-platform plan).

Self-registered accounts of eligible cluster1 / cluster2 users, in their OWN Postgres store
(schema v9), with their own token family:

  * scheme tokens start with `lgu_` and live only in Postgres; legacy tokens (tokens.json,
    `lgw_`) never do. An `lgu_` token is verified only here and FAILS CLOSED when the store
    cannot be read -- it never falls back to the legacy store, and a legacy token is never
    looked up here (auth.verify_request_ctx routes by prefix).
  * verification is synchronous (request handlers) against an in-memory cache that a
    background task refreshes from Postgres every `poll_seconds`. Revocations and
    suspensions apply at the next refresh. When refreshes fail, the cache keeps serving for
    at most `max_disconnected_seconds` after the last successful one, then every scheme
    request is refused -- that bound is the worst-case stale-revocation window.
  * a scheme token belongs to the scheme group (`[scheme] group`); if that group is not
    configured the token is refused, never treated as an ungated group-less token.

Shipped dark: `[scheme] enabled = false` (the default) means no cache, no refresh loop and
every `lgu_` token refused.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import secrets
import time
from dataclasses import dataclass, field

from fastapi import HTTPException, status

log = logging.getLogger("llm_gateway.scheme")

TOKEN_PREFIX = "lgu_"
TOKEN_BODY = 32
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
CLUSTER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
ABS_PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]{1,255}$")


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(TOKEN_BODY)[:TOKEN_BODY]


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def token_prefix(token: str) -> str:
    return token[:12]


def is_scheme_token(token: str) -> bool:
    return bool(token) and token.startswith(TOKEN_PREFIX)


def norm_username(name: str) -> str:
    """The AD account name as the scheme stores it (lower case), or ValueError."""
    n = (name or "").strip().lower()
    if not USERNAME_RE.match(n):
        raise ValueError("not a valid cluster account name")
    return n


# ----------------------------------------------------------------- settings
@dataclass(frozen=True)
class ClusterSpec:
    name: str
    via: str                  # "admin": the gateway's own SSH master (cluster1 head)
                              # "ssh":   a dedicated key whose forced command is the probe
    drop_dir: str             # where enrolment proof files are created (owned by the gateway account)
    probe: str = ""           # path of scripts/cluster/llmgw-scheme-probe on that head (via=admin)
    host: str = ""
    user: str = ""
    key: str = ""
    port: int = 22
    issuer: str = "staff.main.example.edu"   # the AD domain both heads are joined to


@dataclass(frozen=True)
class SchemeSettings:
    enabled: bool = False
    group: str = "scheme-users"
    token_days: int = 180
    max_disconnected_seconds: float = 900.0
    poll_seconds: float = 5.0
    invitations_required: bool = True
    challenge_seconds: int = 600
    challenges_per_session_hour: int = 6
    clusters: tuple = field(default_factory=tuple)

    def cluster(self, name: str) -> "ClusterSpec | None":
        return next((c for c in self.clusters if c.name == name), None)


def parse_settings(raw) -> SchemeSettings:
    """The [scheme] section. Absent or invalid = disabled (never half-enabled)."""
    d = SchemeSettings()
    if not isinstance(raw, dict):
        return d
    clusters = []
    raw_clusters = raw.get("clusters") or {}
    for name, c in (raw_clusters.items() if isinstance(raw_clusters, dict) else ()):
        if not isinstance(c, dict) or not CLUSTER_RE.match(str(name)):
            log.warning("[config] scheme.clusters.%s ignored (bad name or not a table)", name)
            continue
        via = str(c.get("via", "")).strip()
        drop = str(c.get("drop_dir", "")).strip()
        probe = str(c.get("probe", "")).strip()
        if via not in ("admin", "ssh") or not ABS_PATH_RE.match(drop):
            log.warning("[config] scheme.clusters.%s ignored: via must be admin|ssh and drop_dir absolute", name)
            continue
        if via == "admin" and not ABS_PATH_RE.match(probe):
            log.warning("[config] scheme.clusters.%s ignored: via=admin needs an absolute probe path", name)
            continue
        if via == "ssh" and not (c.get("host") and c.get("user") and c.get("key")):
            log.warning("[config] scheme.clusters.%s ignored: via=ssh needs host, user and key", name)
            continue
        try:
            port = int(c.get("port", 22) or 22)
        except (TypeError, ValueError):
            log.warning("[config] scheme.clusters.%s ignored: bad port", name)
            continue
        clusters.append(ClusterSpec(name=str(name), via=via, drop_dir=drop, probe=probe,
                                    host=str(c.get("host", "")), user=str(c.get("user", "")),
                                    key=str(c.get("key", "")), port=port,
                                    # a DNS name: one spelling, or one person gets two accounts
                                    issuer=str(c.get("issuer") or "staff.main.example.edu").strip().lower()))
    if len({c.issuer for c in clusters}) > 1:
        log.warning("[config] scheme.clusters name different issuers %s: the same directory account "
                    "enrolled via each would be two scheme accounts", sorted({c.issuer for c in clusters}))
    try:
        s = SchemeSettings(
            enabled=raw.get("enabled", False) is True,
            group=str(raw.get("group", d.group)).strip() or d.group,
            token_days=max(1, min(366, int(raw.get("token_days", d.token_days)))),
            max_disconnected_seconds=max(30.0, float(raw.get("max_disconnected_seconds", d.max_disconnected_seconds))),
            poll_seconds=max(1.0, float(raw.get("poll_seconds", d.poll_seconds))),
            invitations_required=raw.get("invitations_required", True) is not False,
            challenge_seconds=max(60, min(3600, int(raw.get("challenge_seconds", d.challenge_seconds)))),
            challenges_per_session_hour=max(1, int(raw.get("challenges_per_session_hour", d.challenges_per_session_hour))),
            clusters=tuple(clusters),
        )
    except (TypeError, ValueError) as e:
        log.warning("[config] [scheme] invalid (%s); scheme disabled", e)
        return d
    if s.enabled and not s.clusters:
        log.warning("[config] [scheme] enabled without any valid cluster; scheme disabled")
        return SchemeSettings(**{**s.__dict__, "enabled": False})
    return s


# ----------------------------------------------------------------- verification cache
@dataclass(frozen=True)
class TokenEntry:
    prefix: str
    account_id: str
    username: str
    expires_at: float            # epoch seconds
    suspended: tuple = ()        # reasons in force (eligibility, administrative, aup)
    closed: bool = False


class SchemeCache:
    """In-memory view of the unrevoked scheme tokens, refreshed from Postgres."""

    def __init__(self, settings: SchemeSettings, dsn: str, *, clock=time.monotonic, wall=time.time):
        self.settings, self.dsn = settings, dsn
        self.clock, self.wall = clock, wall
        self.entries: dict[str, TokenEntry] = {}
        self.revision: "int | None" = None
        self.last_ok: "float | None" = None
        self.last_error: "str | None" = None
        self.refreshes = 0
        self._full_at = 0.0
        self._used: dict[str, float] = {}
        # one refresh at a time (the loop, an enrolment and a portal revoke all refresh):
        # two overlapping refreshes could finish out of order (review of 7f2d5a1, finding 1)
        self._refresh_lock = asyncio.Lock()

    # -- refresh (background task) -----------------------------------------
    async def refresh(self, *, reader=None) -> None:
        """Re-read the store when its revision moved (or once a minute regardless).
        A failure leaves the last good view in place and is reported; it never raises.

        Serialised, and monotonic: the revision and the token rows come from ONE
        repeatable-read snapshot, and a snapshot older than the view in place is never
        applied (review of 7f2d5a1, finding 1: an older refresh finishing last restored a
        revoked token). A store whose revision went backwards (a restore) is reported and
        not applied, so the cache ages out and scheme tokens fail closed until an operator
        looks."""
        from .db import scheme as store
        reader = reader or store
        async with self._refresh_lock:
            try:
                now = self.clock()                    # the view is at least this fresh
                rev = await reader.read_revision(self.dsn)
                self._check_monotonic(rev)
                if rev != self.revision or now - self._full_at >= 60 or self.last_ok is None:
                    snap_rev, rows = await reader.load_snapshot(self.dsn)
                    self._check_monotonic(snap_rev)
                    self.entries = {r["hash"]: TokenEntry(
                        prefix=r["prefix"], account_id=str(r["account_id"]), username=r["username"],
                        expires_at=float(r["expires_at"]),
                        suspended=tuple(k for k in ("eligibility", "administrative", "aup") if r.get(f"susp_{k}")),
                        closed=r.get("closed_at") is not None) for r in rows}
                    self.revision, self._full_at = snap_rev, now
                self.last_ok = now
                self.last_error = None
                self.refreshes += 1
                if self._used:
                    used, self._used = self._used, {}
                    try:
                        await reader.touch_tokens(self.dsn, list(used.items()))
                    except Exception as e:               # last-used is a convenience
                        log.warning("scheme: last-used update failed: %s", str(e)[:200])
            except Exception as e:
                self.last_error = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
                log.warning("scheme: token store refresh failed (%s); cache age %s s", self.last_error, self.age())

    def _check_monotonic(self, rev: int) -> None:
        if self.revision is not None and rev < self.revision:
            raise RuntimeError(f"store revision went backwards ({rev} < {self.revision}); not applied")

    def age(self) -> "float | None":
        return None if self.last_ok is None else round(self.clock() - self.last_ok, 1)

    # -- verification (request path, synchronous) ----------------------------
    def verify(self, token: str, cfg):
        """AuthCtx for a valid scheme token; HTTPException otherwise. Fails closed."""
        from .auth import AuthCtx
        if not self.fresh():
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail="scheme accounts unavailable; try again later")
        group = self.check_group(cfg)
        e = self.entries.get(token_hash(token))
        if e is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid bearer token")
        if self.wall() >= e.expires_at:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED,
                                detail="this token has expired; renew it in the portal")
        if e.closed:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="this account is closed")
        if e.suspended:
            raise HTTPException(status.HTTP_403_FORBIDDEN,
                                detail=f"this account is suspended ({', '.join(e.suspended)})")
        self._used[token_hash(token)] = self.wall()
        return AuthCtx(user=e.account_id, group=group, role="member",
                       token_prefix=e.prefix, label="scheme",
                       default_group=getattr(cfg, "default_group", "gateway-admin"),
                       account_id=e.account_id, display_name=e.username, scheme=True)

    def check_group(self, cfg) -> str:
        """The scheme group as configured NOW (groups/*.toml hot-reload), or 503. A missing
        spec would make the caller an ungated group-less one -- in _resolve_model and in the
        portal's status view alike (review of 22cebfa, finding 2) -- so every scheme path,
        API and portal, refuses instead. A group with boot rights is refused too."""
        group = self.settings.group
        spec = (getattr(cfg, "groups", {}) or {}).get(group)
        if spec is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="the scheme is not configured")
        if getattr(spec, "models", None):
            # route-only by design (PLAN section 4): a scheme caller must never boot a worker
            log.error("scheme: group %s has boot rights (models = %s); scheme tokens refused", group, spec.models)
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="the scheme is not configured")
        return group

    def portal_entry(self, token: str, cfg) -> TokenEntry:
        """The entry a PORTAL sign-in may use: as verify (freshness, scheme group), except
        that a token suspended only for 'aup' is accepted (the person signs in to accept
        the new policy; the API keeps refusing that token)."""
        if not self.fresh():
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail="scheme accounts unavailable; try again later")
        self.check_group(cfg)
        e = self.entries.get(token_hash(token))
        if e is None or self.wall() >= e.expires_at:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid token")
        if not self.portal_usable(e):
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail=(
                "this account is closed" if e.closed else f"this account is suspended ({', '.join(e.suspended)})"))
        return e

    def portal_usable(self, e: "TokenEntry | None") -> bool:
        """usable(), except that a suspension for 'aup' alone does not count."""
        return bool(self.fresh() and e is not None and self.wall() < e.expires_at and not e.closed
                    and set(e.suspended) <= {"aup"})

    def entry_by_prefix(self, prefix: str) -> "TokenEntry | None":
        """The cached entry of an unrevoked token (portal sessions re-check through this)."""
        return next((e for e in self.entries.values() if e.prefix == prefix), None)

    def fresh(self) -> bool:
        """Within the maximum disconnected lifetime of the last successful refresh."""
        return self.last_ok is not None and self.clock() - self.last_ok <= self.settings.max_disconnected_seconds

    def usable(self, e: "TokenEntry | None") -> bool:
        """True while a cached entry would verify: fresh cache, unexpired, open, not suspended."""
        return bool(self.fresh() and e is not None and self.wall() < e.expires_at and not e.closed
                    and not e.suspended)

    def status(self) -> dict:
        return {"enabled": True, "revision": self.revision, "cache_age_s": self.age(),
                "max_disconnected_s": self.settings.max_disconnected_seconds,
                "tokens": len(self.entries), "refreshes": self.refreshes, "last_error": self.last_error}
