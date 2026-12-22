"""Hashed per-user bearer token store.

Tokens are stored as `lgw_<32 url-safe base64 chars>` and persisted only as
their SHA-256 hash; the plaintext value is shown to the operator exactly
once at issuance. Verification rehashes the incoming token and looks it up.

Audit trail: every mutation (issue / revoke / revoke_scoped / purge) appends
a JSONL line to `<tokens_file>.audit`, independent of the gateway process.
This exists because CLI-run `gateway-admin` mutations never reach the gateway
logger — the only durable record of who did what is this file. Each line:

    {"ts": "...", "actor": "...", "action": "revoke", "prefix": "...", "count": 2, ...}

`actor` is `cli:<os-user>` for CLI runs, or the caller's token user for
webadmin runs (passed explicitly).

File format (`tokens.json`):

    {
      "tokens": [
        {
          "user":       "alice",
          "label":      "claude-code",        # optional
          "hash":       "<hex sha256>",
          "prefix":     "lgw_abcdef",         # first 12 chars for `list`
          "created_at": "2026-06-27T15:00:00+00:00",
          "revoked_at": null                  # ISO ts when revoked
        }
      ]
    }

The store is mtime-cached: `verify()` re-reads the file iff the mtime has
moved since last load. That way `gateway-admin issue/revoke` takes effect
within one request without restarting the gateway.

v0.3.45 (review 2026-09-17):
  * Every mutation holds an exclusive flock on `<tokens_file>.lock` across the
    whole re-read -> modify -> write. The gateway and a `gateway-admin` CLI are
    separate processes; the thread lock alone let an overlapping CLI `issue`
    write back a stale list and silently un-revoke a token the gateway had just
    revoked.
  * Writes go to a unique temp file (mkstemp) + fsync + atomic replace.
  * An unreadable or missing file is never "an empty store": the last good
    records keep serving, `available()` is False until a good read, and
    mutations refuse to write over it. (auth.py fails closed on it.)
"""
from __future__ import annotations

import contextlib
import fcntl
import getpass
import hashlib
import hmac
import json
import logging
import os
import secrets
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("llm_gateway.tokens")

TOKEN_PREFIX = "lgw_"
TOKEN_RAW_BYTES = 24                # 24 random bytes → 32 chars url-safe b64
TOKEN_LEN = len(TOKEN_PREFIX) + 32  # 36


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_token() -> str:
    """Mint a fresh `lgw_…` token; caller is responsible for persisting hash."""
    return TOKEN_PREFIX + secrets.token_urlsafe(TOKEN_RAW_BYTES)[:32]


@dataclass
class TokenRecord:
    user: str
    hash: str
    prefix: str
    created_at: str = field(default_factory=_iso_now)
    revoked_at: Optional[str] = None
    label: Optional[str] = None
    # Multi-tenancy (v2). Absent in v1 files → defaults apply on load, so
    # existing tokens keep working with no migration step.
    group: str = "gateway-admin"
    role: str = "member"          # member | admin | owner
    # Per-token model allow-list (ACL). Non-empty = the token may only request
    # these EXACT names (aliases and/or raw served names); empty = unrestricted.
    # Enforced on EVERY role while set (no owner/admin/superadmin bypass). The
    # boundary caveat is that a privileged user can clear it (or issue a fresh
    # unrestricted token) — not that the list is ignored for them.
    allowed_models: list[str] = field(default_factory=list)

    def is_active(self) -> bool:
        return self.revoked_at is None


class TokenStore:
    """JSON-file backed token store with mtime-based reload.

    Operations:
        store.verify(token)              -> TokenRecord | None
        store.issue(user, label=None)    -> (plaintext_token, TokenRecord)
        store.revoke(user, prefix=None)  -> int   # count revoked
        store.list_all()                 -> list[TokenRecord]
    """

    def __init__(self, path: Path):
        self.path = Path(path).expanduser()
        self._records: list[TokenRecord] = []
        # (mtime_ns, ino, size) tuple — any change forces reload.
        # mtime alone has filesystem-granularity races when CLI writes happen
        # close together (within ~1 ms on ext4); inode also changes on every
        # atomic replace; size changes on any token add or revoke timestamp.
        # v0.3.47: ctime too, so a chmod/chown that makes the file readable again is a change.
        self._fingerprint: tuple = (-1, -1, -1, -1)
        # v0.3.45: True once the file has parsed at least once. `_bad_fingerprint`
        # is the fingerprint of the CURRENT file when its last parse failed (or
        # ("missing",) when it is gone), None when the last read succeeded.
        self._loaded_ok = False
        self._bad_fingerprint: tuple | None = None
        self._bad_at = 0.0            # when the current bad state was last seen
        self._bad_logged: tuple | None = None
        self._lock = threading.Lock()
        self.pg = None          # Phase 1 mirror (PgWriter); set by the gateway, absent in the CLI
        self.last_purge_kept_not_durable: list[str] = []
        # Ensure parent dir exists; create an empty 0600 store only if the file is absent.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self._file_lock(), self._lock:
                if not self.path.exists():
                    self._write_locked()
        self._load()

    @property
    def lock_path(self) -> Path:
        return Path(str(self.path) + ".lock")

    @contextlib.contextmanager
    def _file_lock(self, timeout: Optional[float] = None):
        """Exclusive advisory lock shared by every process using this store.

        timeout=None blocks (every existing caller). A number retries a non-blocking
        acquisition every 50 ms and raises TimeoutError at the deadline, so a caller
        running in a worker thread never waits unboundedly (token-sync repair, N1)."""
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if timeout is None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                deadline = time.monotonic() + timeout
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"tokens lock {self.lock_path} busy for {timeout:.0f} s")
                        time.sleep(0.05)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    @contextlib.contextmanager
    def _mutation(self, timeout: Optional[float] = None):
        """Cross-process file lock, THEN the thread lock, then a forced re-read.
        v0.3.47: the file lock is taken first, so waiting for another process never holds
        the thread lock that every token verification needs.
        Refuses when the current file cannot be read: writing the last good copy
        over it could resurrect revoked tokens or drop issued ones."""
        with self._file_lock(timeout), self._lock:
            self._load_locked(force=True)
            if self._bad_fingerprint is not None or not self._loaded_ok:
                raise RuntimeError(f"tokens file {self.path} is missing or unreadable; refusing to "
                                   f"write over it (restore it from a backup first)")
            yield

    # -------- load / save --------------------------------------------------

    def _load(self) -> None:
        with self._lock:
            self._load_locked()

    _RETRY_UNREADABLE_SECONDS = 30.0

    def _note_unreadable(self, key: tuple, what: str) -> None:
        if key != self._bad_logged:
            log.error("tokens file %s %s; %s", self.path, what,
                      "keeping the last good token list" if self._loaded_ok
                      else "no tokens are accepted until it is fixed")
            self._bad_logged = key
        self._bad_fingerprint = key
        self._bad_at = time.monotonic()

    def _load_locked(self, force: bool = False) -> None:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            self._note_unreadable(("missing",), "is missing")
            return
        except OSError as e:
            # v0.3.47: permission or I/O errors on the metadata mean "unreadable", never
            # an exception out of token verification.
            self._note_unreadable(("stat", getattr(e, "errno", None)),
                                  f"cannot be examined ({type(e).__name__}: {e})")
            return
        fp = (st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_size)
        if not force and fp == self._fingerprint and self._loaded_ok and self._bad_fingerprint is None:
            return
        if (not force and fp == self._bad_fingerprint
                and time.monotonic() - self._bad_at < self._RETRY_UNREADABLE_SECONDS):
            return                                   # same bad file, retried every 30 s (transient I/O)
        try:
            raw = json.loads(self.path.read_text() or "{}")
            if not isinstance(raw, dict) or not isinstance(raw.get("tokens", []), list):
                raise ValueError("expected an object with a 'tokens' list")
            recs: list[TokenRecord] = []
            for r in raw.get("tokens", []):
                recs.append(TokenRecord(
                    user=r["user"],
                    hash=r["hash"],
                    prefix=r.get("prefix", ""),
                    created_at=r.get("created_at", ""),
                    revoked_at=r.get("revoked_at"),
                    label=r.get("label"),
                    group=r.get("group", "gateway-admin"),
                    role=r.get("role", "member"),
                    allowed_models=list(r.get("allowed_models") or []),
                ))
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
            self._note_unreadable(fp, f"is unreadable ({type(e).__name__}: {e})")
            return
        self._records = recs
        self._fingerprint = fp
        self._loaded_ok = True
        self._bad_fingerprint = None
        self._bad_logged = None

    def _write_locked(self, mirror: bool = True) -> None:
        body = {"tokens": [asdict(r) for r in self._records]}
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=f".{self.path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                fh.write(json.dumps(body, indent=2) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        # Refresh our fingerprint so we don't redo work on the next verify().
        st = self.path.stat()
        self._fingerprint = (st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_size)
        self._loaded_ok = True
        self._bad_fingerprint = None
        self._bad_logged = None
        # Phase 1 mirror: writes are rare (issue/revoke/set_*), so re-upsert all.
        # mirror=False: the token reconciler writes Postgres itself, in its own transaction.
        if mirror and self.pg is not None:
            for r in self._records:
                self.pg.upsert_token(r)

    # -------- query (gateway side) ----------------------------------------

    def verify(self, token: str) -> Optional[TokenRecord]:
        if not token or not token.startswith(TOKEN_PREFIX):
            return None
        h = _hash(token)
        with self._lock:
            self._load_locked()
            for r in self._records:
                if not r.is_active():
                    continue
                # constant-time compare to avoid timing leaks
                if hmac.compare_digest(r.hash, h):
                    return r
        return None

    def empty(self) -> bool:
        """No ACTIVE token. Informational only (boot log): an empty store denies every
        request, it never opens the gateway (v0.3.45)."""
        with self._lock:
            self._load_locked()
            return not any(r.is_active() for r in self._records)

    def available(self) -> bool:
        """The file has been read successfully at least once (the last good list serves
        while a later write is unreadable). False = no token can be verified."""
        with self._lock:
            self._load_locked()
            return self._loaded_ok

    # -------- mutate (admin CLI side) -------------------------------------

    @property
    def audit_path(self) -> Path:
        """JSONL audit trail adjacent to the store (`tokens.json.audit`).

        Unlike log.info (which vanishes when gateway-admin runs as a
        standalone process), this file is durable and captures every
        mutation with an actor. Mode 0600.
        """
        return Path(str(self.path) + ".audit")

    def _audit(self, action: str, actor: str, *, mirror: bool = True, **fields) -> Optional[dict]:
        """Append one JSONL line to the audit trail (flushed and fsynced). Never raises.

        Token-sync repair (B5): every mutation calls this INSIDE its _mutation() block, so
        holding the file lock freezes the audit trail too. mirror=False leaves Postgres to
        the caller (the token reconciler). Returns the entry, or None if the append failed."""
        try:
            entry = {"ts": _iso_now(), "actor": actor, "action": action, **fields}
            self._append_audit_line(entry)
        except Exception as e:
            log.warning("audit append failed (non-fatal): %s", e)
            return None
        if mirror and self.pg is not None:          # Phase 1: append-only token_audit
            try:
                self.pg.audit(entry)
            except Exception as e:
                log.warning("audit mirror enqueue failed (non-fatal): %s", type(e).__name__)
        return entry

    def _append_audit_line(self, entry: dict) -> None:
        """Write one audit line, flush and fsync. RAISES on failure (the R5 reconcile tool
        needs to know its provenance line is durable before it writes Postgres)."""
        line = json.dumps(entry, sort_keys=True) + "\n"
        fd = os.open(self.audit_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(self.audit_path, 0o600)
        except OSError:
            pass

    def append_audit_strict(self, entry: dict) -> None:
        """Public raising append for callers that already hold the file lock (R5)."""
        self._append_audit_line(entry)

    def _actor(self, actor: Optional[str]) -> str:
        if actor:
            return actor
        try:
            return f"cli:{getpass.getuser()}"
        except Exception:
            return "cli:unknown"

    def issue(self, user: str, label: Optional[str] = None,
              group: str = "gateway-admin", role: str = "member",
              allowed_models: Optional[list[str]] = None,
              actor: Optional[str] = None) -> tuple[str, TokenRecord]:
        token = generate_token()
        rec = TokenRecord(
            user=user,
            hash=_hash(token),
            prefix=token[:12],
            label=label,
            group=group,
            role=role,
            allowed_models=list(allowed_models or []),
        )
        with self._mutation():
            self._records.append(rec)
            self._write_locked()
            self._audit("issue", self._actor(actor), user=user, label=label,
                        group=group, role=role, prefix=rec.prefix,
                        allowed_models=rec.allowed_models)
        log.info("issued token user=%s label=%s prefix=%s", user, label, rec.prefix)
        return token, rec

    def revoke(self, *, user: Optional[str] = None, prefix: Optional[str] = None,
               group: Optional[str] = None, actor: Optional[str] = None) -> int:
        """Revoke matching active tokens. user=None+prefix=None is rejected.

        v0.3.48: `group` restricts the revoke to one group INSIDE the locked
        transaction. A caller that checked ownership first and then called this could
        otherwise catch a token issued into another group for the same username in
        between (review 2026-09-18)."""
        if not user and not prefix:
            raise ValueError("revoke requires user or prefix")
        now = _iso_now()
        count = 0
        revoked: list[str] = []
        with self._mutation():
            for r in self._records:
                if not r.is_active():
                    continue
                if user and r.user != user:
                    continue
                if prefix and not r.prefix.startswith(prefix):
                    continue
                if group is not None and r.group != group:
                    continue
                r.revoked_at = now
                count += 1
                revoked.append(r.prefix)
            if count:
                self._write_locked()
                self._audit("revoke", self._actor(actor), user=user or "",
                            prefix=prefix or "", group=group or "", count=count, tokens=revoked)
        if count:
            log.info("revoked %d token(s) user=%r prefix=%r", count, user, prefix)
        return count

    def purge_revoked(self, *, older_than_days: Optional[int] = None,
                      actor: Optional[str] = None,
                      durable: Optional[set] = None) -> int:
        """Drop revoked entries from disk. With older_than_days set, only
        purges entries revoked > N days ago (keeps recent revocations for
        audit). Returns the number of records removed.

        Token-sync repair (B4): `durable` is the set of (prefix, hash) pairs that Postgres
        holds as revoked. When given, a record is purged only if it is a member, so the
        file never drops the only durable copy of a revocation. Records kept for that
        reason are named in the audit line. The CLI always passes it; None keeps the old
        behaviour for library callers and tests.
        """
        from datetime import datetime, timezone, timedelta
        cutoff = None
        if older_than_days is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        removed = 0
        not_durable: list[str] = []
        with self._mutation():
            keep: list[TokenRecord] = []
            for r in self._records:
                if r.revoked_at is None:
                    keep.append(r)
                    continue
                if cutoff is not None:
                    try:
                        rt = datetime.fromisoformat(r.revoked_at)
                    except ValueError:
                        keep.append(r)
                        continue
                    if rt >= cutoff:
                        keep.append(r)
                        continue
                if durable is not None and (r.prefix, r.hash) not in durable:
                    keep.append(r)                   # due, but Postgres has no durable copy
                    not_durable.append(r.prefix)
                    continue
                removed += 1
            if removed:
                self._records = keep
                self._write_locked()
                fields = {"older_than_days": older_than_days, "removed": removed}
                if durable is not None:
                    fields["kept_not_durable"] = not_durable
                self._audit("purge_revoked", self._actor(actor), **fields)
        self.last_purge_kept_not_durable = not_durable
        return removed

    def list_all(self) -> list[TokenRecord]:
        with self._lock:
            self._load_locked()
            return list(self._records)

    # -------- token-sync repair (2026-11) ----------------------------------

    def snapshot(self) -> tuple[list[TokenRecord], tuple]:
        """A validated CURRENT read for the token reconciler (B7): forced reload; raises
        RuntimeError if the file is missing or unreadable now, even when an earlier good
        list is still cached (list_all() would return that cached list)."""
        with self._lock:
            self._load_locked(force=True)
            if self._bad_fingerprint is not None or not self._loaded_ok:
                raise RuntimeError("tokens file is missing or unreadable")
            return [TokenRecord(**asdict(r)) for r in self._records], self._fingerprint

    def reapply_revocation(self, prefix: str, expected_hash: str, revoked_at: str, *,
                           actor: str = "reconciler", stop=None,
                           lock_timeout: float = 5.0) -> tuple[bool, Optional[dict]]:
        """Re-apply a revocation that Postgres holds but the file lost (a file restored
        from an older copy). Only active -> revoked, only for the exact identity
        (prefix AND hash, rechecked under the lock after a forced re-read), with
        Postgres's own revoked_at so both stores agree. No mirror side effects: the
        caller writes Postgres. `stop` (threading.Event) is checked after the lock is
        taken, so a pass cancelled at shutdown never writes late (N1). Returns
        (applied, audit_entry): (False, None) when nothing changed; the entry is None if
        the audit append failed after the file was written. Raises TimeoutError when the
        lock stays busy for lock_timeout seconds."""
        if not prefix or not expected_hash or not revoked_at:
            raise ValueError("reapply_revocation needs prefix, expected_hash and revoked_at")
        with self._mutation(timeout=lock_timeout):
            if stop is not None and stop.is_set():
                return False, None
            hits = [r for r in self._records if r.prefix == prefix]
            if len(hits) != 1 or hits[0].hash != expected_hash or not hits[0].is_active():
                return False, None
            r = hits[0]
            r.revoked_at = revoked_at
            self._write_locked(mirror=False)
            entry = self._audit("revoke_reapplied", actor, mirror=False, prefix=prefix,
                                user=r.user, group=r.group, role=r.role, pg_revoked_at=revoked_at)
        log.warning("token reconciler: re-applied the Postgres revocation of %s (file was active)", prefix)
        return True, entry

    # -------- scoped queries (v3 — per-group / per-prefix) ----------------

    def list_by_group(self, group: str) -> list[TokenRecord]:
        """Return all tokens (active + revoked) for a specific group."""
        with self._lock:
            self._load_locked()
            return [r for r in self._records if r.group == group]

    def get_by_prefix(self, prefix: str) -> Optional[TokenRecord]:
        """Return the token record matching *prefix*, or None.

        Used by owner-scoped revocation to verify the token belongs to the
        caller's group before deleting.
        """
        if not prefix:
            return None
        with self._lock:
            self._load_locked()
            for r in self._records:
                if r.prefix.startswith(prefix):
                    return r
        return None

    def revoke_scoped(self, prefix: str, group: str,
                      actor: Optional[str] = None) -> bool:
        """Revoke a token by prefix only if it belongs to *group*.

        Returns True if a token was revoked, False if no matching active token
        was found in the given group.  Raises 403-equivalent ValueError if a
        matching token exists but belongs to a different group.
        """
        if not prefix:
            raise ValueError("revoke_scoped requires a prefix")
        with self._mutation():
            target: TokenRecord | None = None
            for r in self._records:
                if not r.is_active():
                    continue
                if r.prefix.startswith(prefix):
                    target = r
                    break
            if target is None:
                return False
            if target.group != group:
                raise PermissionError(
                    f"token {prefix}… belongs to group {target.group!r}, not {group!r}")
            target.revoked_at = _iso_now()
            self._write_locked()
            self._audit("revoke_scoped", self._actor(actor),
                        prefix=prefix, group=group, user=target.user,
                        role=target.role)
        log.info("revoked token prefix=%s group=%s", prefix, group)
        return True

    def set_group(self, prefix: str, new_group: str,
                  actor: Optional[str] = None,
                  target_groups: Optional[set[str]] = None) -> tuple[str, str]:
        """Reassign a token's group IN PLACE — token string unchanged, no reissue.

        `prefix` must match EXACTLY one active record's 12-char prefix (or a full
        token). Refuses ambiguity (>1 match), revoked/expired records. `role` and
        every other field are carried byte-for-byte; only `group` changes.

        `target_groups` is an optional preload of valid group names (caller passes
        cfg.groups keys); when provided, an unknown `new_group` is rejected here
        rather than silently writing a dangling group.

        Returns (old_group, new_group). Raises ValueError on prefix/precondition
        problems, PermissionError on ambiguity (defensive).
        """
        if not prefix or not new_group:
            raise ValueError("set_group requires a prefix and a target group")
        with self._mutation():
            # Unambiguous selection: prefer an exact 12-char stored-prefix match;
            # otherwise any startswith match that selects exactly ONE active record.
            active = [r for r in self._records if r.is_active()]
            exact = [r for r in active if r.prefix == prefix]
            candidates = exact or [r for r in active if r.prefix.startswith(prefix)]
            if not candidates:
                raise ValueError(f"no active token matches prefix {prefix!r}")
            if len(candidates) != 1:
                raise PermissionError(
                    f"prefix {prefix!r} matches {len(candidates)} active tokens; "
                    f"refuse to move ambiguously — use the full 12-char prefix")
            r = candidates[0]
            if r.group == new_group:
                return (r.group, new_group)  # no-op
            if target_groups is not None and new_group not in target_groups:
                raise ValueError(f"unknown group {new_group!r}")
            old = r.group
            r.group = new_group
            self._write_locked()
            self._audit("set_group", self._actor(actor),
                        prefix=prefix, from_group=old, to_group=new_group,
                        user=r.user, role=r.role)
        log.info("moved token prefix=%s %s -> %s", prefix, old, new_group)
        return (old, new_group)

    def set_allowed_models(self, prefix: str,
                           allowed_models: Optional[list[str]],
                           actor: Optional[str] = None) -> list[str]:
        """Set (or clear) a token's per-token model allow-list IN PLACE.

        `prefix` must match EXACTLY one active record's 12-char prefix (or a full
        token), mirroring set_group's unambiguous-selection rule. `allowed_models`
        None/[] clears the restriction (back to unrestricted); otherwise replaces
        the list. This is a pure restriction layer: names are NOT validated against
        group membership — group scoping runs independently after the ACL check, so
        an entry naming a model the group doesn't serve simply grants nothing.

        Returns the new (possibly empty) allow-list. Raises ValueError on
        prefix/precondition problems, PermissionError on ambiguity (defensive).
        """
        new_list = list(allowed_models or [])
        with self._mutation():
            active = [r for r in self._records if r.is_active()]
            exact = [r for r in active if r.prefix == prefix]
            candidates = exact or [r for r in active if r.prefix.startswith(prefix)]
            if not candidates:
                raise ValueError(f"no active token matches prefix {prefix!r}")
            if len(candidates) != 1:
                raise PermissionError(
                    f"prefix {prefix!r} matches {len(candidates)} active tokens; "
                    f"refuse to change ambiguously — use the full 12-char prefix")
            r = candidates[0]
            old = list(r.allowed_models)
            r.allowed_models = new_list
            self._write_locked()
            self._audit("set_allowed_models", self._actor(actor),
                        prefix=prefix, from_models=old, to_models=new_list,
                        user=r.user, role=r.role)
        log.info("set allowed_models prefix=%s %s -> %s", prefix, old, new_list)
        return new_list
