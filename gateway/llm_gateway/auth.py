"""Bearer-token auth (v2 — per-user hashed tokens with group/role context).

`verify_request_ctx(req, cfg)` returns an AuthCtx (user, group, role,
token_prefix, label) — the tenant context every downstream feature keys on
(usage accounting, group-scoped worker routing, admin role checks).
`verify_request(req, cfg)` is the v1 wrapper returning the log string.
401 on missing or invalid bearer.

Two token sources are checked, in order:
  1. cfg.token_store     — hashed JSON file (production)
  2. cfg.bearer_tokens   — inline plaintext list (dev / migration)
A third family, free-scheme tokens (prefix lgu_, Phase B), is routed by prefix BEFORE
either: verified only by app.state.scheme_cache (scheme.py), never by the two above.

Role hierarchy (v3 — three-tier delegation):
  Super Admin    = role "owner" of the default group (gateway-admin), or role "dev"
  Project Owner  = role "owner" of any other group (lecturer)
  Project Admin  = role "admin" of any group (TA — can manage but not issue owner tokens)
  Member         = role "member" (student / end user)
"""
from __future__ import annotations

import hmac
import logging
from dataclasses import dataclass
from typing import Optional

from fastapi import HTTPException, Request, status

from . import scheme as scheme_mod
from .config import GatewayConfig

log = logging.getLogger("llm_gateway.auth")


@dataclass(frozen=True)
class AuthCtx:
    """Resolved caller identity: who, which group, what role."""
    user: str
    group: str = "gateway-admin"
    role: str = "member"          # member | admin | owner | anonymous | dev
    token_prefix: str = ""
    label: str = ""
    # Per-token model allow-list (ACL). Empty tuple = unrestricted.
    allowed_models: tuple = ()
    # The default group name — owner of this group = super admin.
    # Set by verify_request_ctx from cfg.default_group so the is_superadmin
    # property works without callers needing to pass the config separately.
    default_group: str = "gateway-admin"
    # Phase B (B1): a free-scheme account (lgu_ token). `user` is then the immutable
    # account_id (UUID) the ledger keys on; display_name is the AD account name.
    scheme: bool = False
    account_id: str = ""
    display_name: str = ""

    def __str__(self) -> str:     # keeps the old log-string behavior
        lbl = f" ({self.label})" if self.label else ""
        pfx = f" {self.token_prefix}…" if self.token_prefix else ""
        return f"{self.user}{lbl}{pfx}"

    # ---- role-checking helpers -------------------------------------------

    @property
    def is_superadmin(self) -> bool:
        """True for dev tokens and owners of the default (admin) group."""
        return self.role == "dev" or (
            self.role == "owner" and self.group == self.default_group
        )

    @property
    def is_owner_level(self) -> bool:
        """True if this context can manage a group (owner, admin, or super)."""
        return self.is_superadmin or self.role in ("owner", "admin")

    def can_manage_group(self, group: str) -> bool:
        """True if this context is allowed to manage the given group."""
        if self.is_superadmin:
            return True
        if self.role in ("owner", "admin") and self.group == group:
            return True
        return False

    def can_issue_role(self, target_role: str) -> bool:
        """Whether this context can issue a token with the given role.

        Delegation matrix:
          super admin   → any role (owner, admin, member)
          project owner → owner, admin, member (can delegate to co-owners)
          project admin → admin, member (cannot issue owner tokens)
          member        → nothing
        """
        if self.is_superadmin:
            return target_role in ("owner", "admin", "member")
        if self.role == "owner":
            return target_role in ("owner", "admin", "member")
        if self.role == "admin":
            return target_role in ("admin", "member")
        return False


def _extract_bearer(req: Request) -> Optional[str]:
    h = req.headers.get("Authorization")
    if h and h.lower().startswith("bearer "):
        return h[7:].strip()
    # Anthropic clients send x-api-key
    h = req.headers.get("x-api-key")
    if h:
        return h.strip()
    return None


def verify_request_ctx(req: Request, cfg: GatewayConfig) -> AuthCtx:
    # v0.3.45 FAIL CLOSED (review 2026-09-17). Before this, a store with no ACTIVE
    # token (the last one revoked) or a store whose file failed to parse at startup
    # turned every request anonymous, inference included. Anonymous access now
    # needs [auth] allow_anonymous = true AND no store AND no dev tokens.
    store = cfg.token_store
    has_dev_tokens = bool(cfg.bearer_tokens)
    if store is None and not has_dev_tokens:
        if getattr(cfg, "allow_anonymous", False):
            return AuthCtx(user="anonymous", role="anonymous",
                           default_group=cfg.default_group)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED,
                            detail="no credentials are configured on this gateway")

    token = _extract_bearer(req)
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="missing bearer token")

    # Phase B (B1): a scheme token is verified ONLY against the scheme store's cache and
    # fails closed (503 while the cache is stale, 401/403 otherwise). It never reaches
    # the legacy store below, and a legacy token never reaches the scheme store.
    if scheme_mod.is_scheme_token(token):
        app = (getattr(req, "scope", None) or {}).get("app")
        if not getattr(cfg.scheme, "enabled", False):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid bearer token")
        cache = getattr(getattr(app, "state", None), "scheme_cache", None)
        if cache is None:                       # enabled but not running (no DSN, start-up)
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail="scheme accounts unavailable; try again later")
        return cache.verify(token, cfg)

    # Hashed store first (production path)
    if cfg.token_store:
        rec = cfg.token_store.verify(token)
        if rec:
            return AuthCtx(
                user=rec.user,
                group=rec.group,
                role=rec.role,
                token_prefix=rec.prefix,
                label=rec.label or "",
                allowed_models=tuple(rec.allowed_models or []),
                default_group=cfg.default_group,
            )

    # Inline plaintext fallback (dev)
    for known in cfg.bearer_tokens:
        if hmac.compare_digest(token, known):
            return AuthCtx(user="dev", role="dev", token_prefix=token[:8],
                           default_group=cfg.default_group)

    if store is not None and not store.available():
        # The token may well be valid; the server cannot read its token list.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="token store unavailable; try again later")
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid bearer token")


def verify_request(req: Request, cfg: GatewayConfig) -> str:
    """v1 compatibility wrapper — returns the log string."""
    return str(verify_request_ctx(req, cfg))


# ---- authorization helpers (used by webadmin / main endpoints) -------------

def require_superadmin(ctx: AuthCtx) -> None:
    """Raise 403 if ctx is not a super admin."""
    if not ctx.is_superadmin:
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            detail="Super admin access required")


def require_owner(ctx: AuthCtx, group: str | None = None) -> str:
    """Ensure ctx is owner-level (owner/admin/super). Returns the effective group.

    If *group* is given, verifies the caller is authorized for that group.
    Super admins can access any group; owners/admins only their own.
    """
    if not ctx.is_owner_level:
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            detail="Owner or admin access required")
    if ctx.is_superadmin:
        return group or ctx.group
    if group is not None and group != ctx.group:
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            detail="Not authorized for this group")
    return ctx.group
