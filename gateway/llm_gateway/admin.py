"""gateway-admin CLI — issue / revoke / list / show bearer tokens.

Config: ONE file, chosen once (after v0.8.10, from its review): --config, else $LLM_GATEWAY_CONFIG,
else ~/.config/llm-gateway/config.toml. An explicit choice that is missing or not valid TOML, or
an unparseable canonical file, is refused (exit 2). ./config.toml is never read implicitly (a
stale dev copy in gateway/ once defeated the standby guard); pass --config to use it.

Token store path: --tokens-file, else $LLM_GATEWAY_TOKENS_FILE, else [auth].tokens_file of that
config, else ~/.config/llm-gateway/tokens.json.

The plaintext token is printed exactly once at `issue`. The store keeps only
the SHA-256 hash + a 12-char prefix for human-readable revocation.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tomllib
from pathlib import Path
from typing import Optional

from .tokens import TokenRecord, TokenStore


DEFAULT_TOKENS_FILE = Path.home() / ".config" / "llm-gateway" / "tokens.json"


class ConfigRefused(Exception):
    """The config gateway-admin was told to use (or the canonical one) cannot be used."""


def _canonical_config() -> Path:
    return Path.home() / ".config" / "llm-gateway" / "config.toml"


def _present(path) -> bool:
    """True if `path` (symlinks followed) can be looked up; False only if it is genuinely absent
    (ENOENT or ENOTDIR, a dangling symlink included). Any other lookup error, such as EACCES on a
    parent directory or ELOOP, is raised as OSError. pathlib.Path.exists() raises only some of
    these on Python 3.11/3.12 and hides them all on 3.14, and os.path.exists() hides them all, so
    neither can tell "absent" from "cannot look" (v0.8.12)."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _resolve_config(config_arg: Optional[str]) -> tuple[Optional[Path], dict]:
    """The ONE gateway config this CLI reads, and its parsed content (review of v0.8.10).

    --config, else $LLM_GATEWAY_CONFIG: must exist and parse (an empty --config is refused; an
    empty $LLM_GATEWAY_CONFIG counts as unset). Else the canonical service config, which must
    parse if anything is there. Only a canonical entry that is genuinely absent means "no
    config" ({} and the defaults): a broken symlink, an unreadable directory or any other lookup
    error is refused, because "no config" would also mean "not a standby" (review r1 #1). Never
    ./config.toml implicitly: which file wins must not depend on the working directory."""
    if config_arg is not None:
        if not config_arg.strip():
            raise ConfigRefused("--config is empty")
        explicit, src = config_arg, "--config"
    else:
        explicit, src = os.environ.get("LLM_GATEWAY_CONFIG") or "", "$LLM_GATEWAY_CONFIG"
    path = Path(explicit).expanduser() if explicit else _canonical_config()
    label = f"{src} {path}" if explicit else str(path)
    try:
        os.lstat(path)                              # the entry itself, a symlink included
    except (FileNotFoundError, NotADirectoryError):
        if explicit:
            raise ConfigRefused(f"{label}: no such file")
        return None, {}
    except OSError as exc:
        raise ConfigRefused(f"{label}: cannot be looked up ({type(exc).__name__})")
    if path.is_symlink():
        try:
            present = _present(path)
        except OSError as exc:
            raise ConfigRefused(f"{label}: a symlink whose target cannot be looked up ({type(exc).__name__})")
        if not present:
            raise ConfigRefused(f"{label}: a symlink whose target is missing")
    try:
        return path, tomllib.loads(path.read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigRefused(f"{label}: not readable as TOML ({type(exc).__name__})")


def _note_ignored_cwd_config(chosen: Optional[Path]) -> None:
    cwd = Path("config.toml")
    try:
        if cwd.is_file() and (chosen is None or cwd.resolve() != chosen.resolve()):
            print(f"NOTE: ignoring ./config.toml (gateway-admin reads only --config, $LLM_GATEWAY_CONFIG or "
                  f"{_canonical_config()}; using {chosen or 'no config file'})", file=sys.stderr)
    except OSError:
        pass


def _config_raw(args) -> dict:
    """The parsed config main() resolved; resolves it if called without main() (scheme_cli, tests)."""
    raw = getattr(args, "_config_raw", None)
    if raw is None:
        _, raw = _resolve_config(getattr(args, "config", None))
    return raw


def _resolve_tokens_file(arg: Optional[str], raw: dict) -> Path:
    if arg:
        return Path(arg).expanduser()
    env = os.environ.get("LLM_GATEWAY_TOKENS_FILE")
    if env:
        return Path(env).expanduser()
    tf = raw.get("auth", {}).get("tokens_file")
    if tf:
        return Path(tf).expanduser()
    return DEFAULT_TOKENS_FILE


# Token-sync repair (2026-11): commands that change the token store, and commands that write the
# token mirror. Both are refused on a standby (its tokens.json is overwritten from the primary every
# minute, so a change there is silently lost: seen 2026-09-18).
TOKEN_MUTATIONS = {"issue", "revoke", "move", "set-models", "purge-revoked"}
MIRROR_WRITERS = {"pg-backfill", "pg-audit-reconcile"}
ROLE_FILE = Path.home() / ".config" / "llm-gateway" / "role"


def _host_guard(cmd: str, raw: dict) -> Optional[int]:
    """None = allowed; otherwise the exit code after printing why (stderr). Only the resolved
    config decides: a role file alone, or another passive file, never refuses a primary."""
    if cmd not in TOKEN_MUTATIONS and cmd not in MIRROR_WRITERS:
        return None
    if not bool(raw.get("gateway", {}).get("passive", False)):
        return None
    try:
        role = ROLE_FILE.read_text().strip()
    except OSError:
        role = ""
    if cmd in TOKEN_MUTATIONS and role == "active-promoted":
        print("WARNING: this is a PROMOTED standby. The change applies here, but the returning primary will "
              "not see it, and this host's next sync pull after demotion overwrites it.", file=sys.stderr)
        return None
    print(f"REFUSED: this host's gateway config says passive = true (a standby{', role ' + role if role else ''}). "
          f"{'Its tokens.json is overwritten from the primary every minute, so this change would be lost. ' if cmd in TOKEN_MUTATIONS else ''}"
          f"Run `gateway-admin {cmd}` on the primary.", file=sys.stderr)
    return 2


def _print_record(r: TokenRecord, *, verbose: bool = False) -> None:
    status = "ACTIVE" if r.revoked_at is None else f"REVOKED {r.revoked_at}"
    label = f" ({r.label})" if r.label else ""
    line = (f"{r.prefix}…  user={r.user}{label}  group={r.group}/{r.role}  "
            f"{status}  created={r.created_at}")
    print(line)
    if verbose:
        print(f"   sha256: {r.hash}")


def cmd_usage(store: TokenStore, args: argparse.Namespace) -> int:
    """Aggregate token usage from the local usage.db (and any --merge DBs)."""
    from .usage import UsageDB
    import time as _time

    since_epoch = 0
    if args.since:
        s = args.since.strip().lower()
        try:
            if s.endswith("d"):
                since_epoch = int(_time.time()) - int(s[:-1]) * 86400
            elif s.endswith("h"):
                since_epoch = int(_time.time()) - int(s[:-1]) * 3600
            else:
                since_epoch = int(_time.time()) - int(s) * 86400
        except ValueError:
            print(f"ERROR: bad --since {args.since!r} (use e.g. 7d, 24h)", file=sys.stderr)
            return 2

    paths = [Path.home() / ".config/llm-gateway/usage.db"]
    for extra in (args.merge or []):
        paths.append(Path(extra).expanduser())

    merged: dict[str, dict] = {}
    for p in paths:
        try:
            if not _present(p):                     # absent: skipped, as before
                continue
        except OSError as exc:                      # there but unreadable: never silently skipped
            print(f"ERROR: cannot look up {p} ({type(exc).__name__}); no report printed.", file=sys.stderr)
            return 2
        try:
            rows = list(UsageDB(p).report(group=args.group, user=args.user,
                                          since_epoch=since_epoch, by=args.by))
        except (sqlite3.Error, OSError) as exc:     # there but not a readable usage database
            print(f"ERROR: cannot read {p} ({type(exc).__name__}); no report printed.", file=sys.stderr)
            return 2
        for row in rows:
            key = str(row["k"])
            if key in merged:
                for f in ("requests", "prompt", "completion", "cached"):
                    merged[key][f] = (merged[key][f] or 0) + (row[f] or 0)
            else:
                merged[key] = dict(row)

    if not merged:
        print("(no usage rows match)")
        return 0
    hdr = {"user": "user", "model": "model", "day": "day",
           "user_model": "user, model"}[args.by]
    print(f"{hdr:30s} {'requests':>9s} {'prompt':>12s} {'completion':>12s} {'cached':>10s}")
    total_req = total_p = total_c = 0
    for key, row in sorted(merged.items(), key=lambda kv: -(kv[1]['completion'] or 0)):
        print(f"{key:30s} {row['requests']:>9d} {row['prompt'] or 0:>12d} "
              f"{row['completion'] or 0:>12d} {row['cached'] or 0:>10d}")
        total_req += row["requests"]; total_p += row["prompt"] or 0; total_c += row["completion"] or 0
    print("-" * 78)
    print(f"{'TOTAL':30s} {total_req:>9d} {total_p:>12d} {total_c:>12d}")
    return 0


def cmd_issue(store: TokenStore, args: argparse.Namespace) -> int:
    if not args.user:
        print("ERROR: --user required", file=sys.stderr)
        return 2
    if args.role not in ("member", "admin", "owner"):
        print("ERROR: --role must be member, admin, or owner", file=sys.stderr)
        return 2
    token, rec = store.issue(args.user, label=args.label,
                             group=args.group, role=args.role,
                             allowed_models=[m.strip() for m in (args.allowed_models or "").split(",") if m.strip()])
    print("New token issued — copy NOW (will not be shown again):")
    print()
    print(f"  {token}")
    print()
    print(f"  user   : {rec.user}")
    print(f"  group  : {rec.group}  (role: {rec.role})")
    print(f"  label  : {rec.label or '-'}")
    if rec.allowed_models:
        print(f"  allowed: {', '.join(rec.allowed_models)}")
    print(f"  prefix : {rec.prefix}…")
    print(f"  created: {rec.created_at}")
    print()
    print("Hand to user as:")
    print(f"  curl -H 'Authorization: Bearer {token}' …")
    return 0


def cmd_revoke(store: TokenStore, args: argparse.Namespace) -> int:
    if not args.user and not args.prefix:
        print("ERROR: revoke requires --user or --prefix", file=sys.stderr)
        return 2
    target = []
    if args.user: target.append(f"user={args.user}")
    if args.prefix: target.append(f"prefix={args.prefix}")

    # Find what WOULD be revoked and show it before asking for confirmation.
    matches = [r for r in store.list_all() if r.is_active()]
    if args.user:
        matches = [r for r in matches if r.user == args.user]
    if args.prefix:
        matches = [r for r in matches if r.prefix.startswith(args.prefix)]
    if not matches:
        print(f"no active token(s) matching {', '.join(target)}")
        return 1
    print("Active token(s) that WILL be revoked:")
    for r in matches:
        _print_record(r)
    if not args.yes:
        ans = input(f"Revoke {len(matches)} token(s)? Type 'yes' to confirm: ").strip()
        if ans.lower() not in ("y", "yes"):
            print("aborted — nothing revoked")
            return 3
        # Second confirmation — revocation is irreversible and untraceable
        # in the gateway log (only the .audit file captures it).
        ans2 = input("REALLY revoke? This is irreversible. Type 'CONFIRM': ").strip()
        if ans2 != "CONFIRM":
            print("aborted — nothing revoked")
            return 3
    n = store.revoke(user=args.user, prefix=args.prefix)
    print(f"revoked {n} token(s) matching {', '.join(target)}")
    print(f"audit trail: {store.audit_path}")
    return 0 if n > 0 else 1


def cmd_audit(store: TokenStore, args: argparse.Namespace) -> int:
    """Print the JSONL audit trail (token mutations with actor + ts)."""
    path = store.audit_path
    try:
        lines = path.read_text().splitlines() if _present(path) else None
    except (OSError, UnicodeDecodeError) as exc:    # never "no audit trail" for one we cannot read
        print(f"ERROR: cannot read the audit trail {path} ({type(exc).__name__})", file=sys.stderr)
        return 2
    if lines is None:
        print(f"(no audit trail yet at {path})")
        return 0
    if args.last:
        lines = lines[-args.last:]
    for line in lines:
        try:
            e = json.loads(line)
        except Exception:
            print(line)
            continue
        print(f"{e.get('ts','?'):26s} {e.get('actor','?'):20s} "
              f"{e.get('action','?'):14s} "
              + " ".join(f"{k}={v}" for k, v in sorted(e.items())
                         if k not in ("ts", "actor", "action")))
    print(f"\n{len(lines)} line(s) from {path}")
    return 0


def cmd_list(store: TokenStore, args: argparse.Namespace) -> int:
    recs = store.list_all()
    if args.user:
        recs = [r for r in recs if r.user == args.user]
    if not args.all:
        recs = [r for r in recs if r.revoked_at is None]
    if not recs:
        print("(no tokens)")
        return 0
    for r in recs:
        _print_record(r, verbose=args.verbose)
    return 0


def cmd_show(store: TokenStore, args: argparse.Namespace) -> int:
    print(f"tokens file: {store.path}")
    print(f"  total      : {len(store.list_all())}")
    print(f"  active     : {sum(1 for r in store.list_all() if r.revoked_at is None)}")
    print(f"  revoked    : {sum(1 for r in store.list_all() if r.revoked_at is not None)}")
    return 0


def cmd_purge_revoked(store: TokenStore, args: argparse.Namespace) -> int:
    """Permanently remove revoked tokens from the JSON file. With
    `--older-than 30d`, only purge tokens revoked more than 30 days ago."""
    days = None
    if args.older_than:
        s = args.older_than.strip().lower()
        if s.endswith("d"):
            days = int(s[:-1])
        else:
            days = int(s)
        if days < 0:
            print("ERROR: --older-than must be non-negative", file=sys.stderr)
            return 2
    # Token-sync repair (B4): purge only revocations Postgres holds durably (same prefix AND hash,
    # revoked there), so the file never drops the only copy of a revocation. No Postgres: refused.
    try:
        import psycopg
        with psycopg.connect(_resolve_dsn(args), connect_timeout=10) as con:
            con.read_only = True
            durable = {(p, h) for p, h in con.execute(
                "select prefix, hash from tokens where revoked_at is not null").fetchall()}
    except SystemExit:
        raise
    except Exception as e:
        print(f"REFUSED: cannot read the Postgres token mirror ({type(e).__name__}); nothing purged. "
              "A revocation is only purged from the file once Postgres holds it.", file=sys.stderr)
        return 2
    n = store.purge_revoked(older_than_days=days, durable=durable)
    cutoff_desc = f"older than {days} day(s)" if days is not None else "any age"
    print(f"purged {n} revoked token(s) ({cutoff_desc})")
    kept = store.last_purge_kept_not_durable
    if kept:
        print(f"kept {len(kept)} revoked token(s) that Postgres does not hold yet: {', '.join(kept)} "
              "(the gateway's token reconciler delivers them; run purge-revoked again later)")
    return 0


def cmd_move(store: TokenStore, args: argparse.Namespace) -> int:
    """Reassign a token's group in place — no reissue, token string unchanged."""
    if not args.prefix or not args.group:
        print("ERROR: move requires --prefix and --group", file=sys.stderr)
        return 2
    if not args.yes:
        matches = [r for r in store.list_all()
                   if r.is_active() and r.prefix == args.prefix]
        if not matches:
            print(f"no active token with exact prefix {args.prefix!r}")
            return 1
        print("Token(s) that WILL be moved (role carried over unchanged):")
        for r in matches:
            _print_record(r)
        print(f"  -> new group: {args.group}")
        ans = input("Move this token? Type 'yes' to confirm: ").strip()
        if ans.lower() not in ("y", "yes"):
            print("aborted — nothing moved")
            return 3
    try:
        old, new = store.set_group(args.prefix, args.group)
    except (ValueError, PermissionError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"moved {args.prefix}  {old} -> {new}  (token unchanged, no reissue)")
    print(f"audit trail: {store.audit_path}")
    return 0


def cmd_set_models(store: TokenStore, args: argparse.Namespace) -> int:
    """Set or clear a token's model allow-list in place — no reissue."""
    if not args.prefix:
        print("ERROR: set-models requires --prefix", file=sys.stderr)
        return 2
    if args.unrestricted:
        new_list = []
    elif args.allowed_models:
        new_list = [m.strip() for m in args.allowed_models.split(",") if m.strip()]
    else:
        print("ERROR: provide --allowed-models a,b,c or --unrestricted", file=sys.stderr)
        return 2
    try:
        result = store.set_allowed_models(args.prefix, new_list)
    except (ValueError, PermissionError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    desc = ", ".join(result) if result else "(unrestricted — empty)"
    print(f"allowed-models {args.prefix}: {desc}")
    print(f"audit trail: {store.audit_path}")
    return 0


def _resolve_dsn(args) -> str:
    """[postgres].dsn from --dsn, $LLMGW_PG_DSN, or the resolved config TOML."""
    if getattr(args, "dsn", None):
        return args.dsn
    if os.environ.get("LLMGW_PG_DSN"):
        return os.environ["LLMGW_PG_DSN"]
    try:
        dsn = _config_raw(args).get("postgres", {}).get("dsn", "")
    except ConfigRefused as exc:
        print(f"REFUSED: {exc}. Nothing was changed.", file=sys.stderr)
        sys.exit(2)
    if dsn:
        return dsn
    print("ERROR: no Postgres DSN (--dsn, $LLMGW_PG_DSN, or [postgres].dsn in config)", file=sys.stderr)
    sys.exit(2)


def cmd_pg_backfill(store: TokenStore, args: argparse.Namespace) -> int:
    """Backfill tokens, audit, usage and job_history into the Postgres mirror. Idempotent."""
    from .db.backfill import backfill
    usage_db = Path(args.usage_db).expanduser() if args.usage_db else Path.home() / ".config/llm-gateway/usage.db"
    res = backfill(_resolve_dsn(args), usage_db, store.path)
    print(res)
    return 0


def cmd_pg_parity(store: TokenStore, args: argparse.Namespace) -> int:
    """Compare files/SQLite against the Postgres mirror; exit 1 on mismatch."""
    from .db.backfill import parity
    usage_db = Path(args.usage_db).expanduser() if args.usage_db else Path.home() / ".config/llm-gateway/usage.db"
    since = str(_config_raw(args).get("postgres", {}).get("token_audit_since", "") or "") or None
    return 0 if parity(_resolve_dsn(args), usage_db, store.path, audit_since=since) else 1


def cmd_pg_audit_reconcile(store: TokenStore, args: argparse.Namespace) -> int:
    """R5: deliver audit lines missing from token_audit, with a provenance record (dry run default)."""
    from . import audit_reconcile as ar
    from .tokens import _iso_now
    dsn = _resolve_dsn(args)
    if not args.apply:
        st = ar.dry_run(dsn, store)
        print(f"audit file {store.audit_path.name}: {st['lines']} non-empty lines, sha256 {st['sha256']}")
        print(f"missing in postgres: {len(st['missing'])}")
        for n, e, _h in st["missing"]:
            print(f"  line {n} {e.get('ts')} {e.get('action')} actor={e.get('actor')} prefix={e.get('prefix', '')}"
                  + (f" tokens={','.join(e['tokens'])}" if isinstance(e.get("tokens"), list) else ""))
        print(f"postgres rows not in the file: {len(st['pg_only'])}")
        for i, t, a in st["pg_only"]:
            print(f"  pg id {i} {t} {a}")
        print(f"postgres rows without src_hash (legacy): {st['legacy']}")
        if st["unparseable"]:
            print(f"file lines not parseable (never delivered): {', '.join(map(str, st['unparseable']))}")
        if st["missing"]:
            print(f"to deliver: gateway-admin pg-audit-reconcile --apply --expect {len(st['missing'])} "
                  f"--file-sha256 {st['sha256']} --reason '...'   (owner approval required)")
        return 1 if (st["missing"] or st["pg_only"] or st["legacy"]) else 0
    if args.expect is None or not args.file_sha256 or not args.reason:
        print("ERROR: --apply needs --expect, --file-sha256 and --reason (from a dry run)", file=sys.stderr)
        return 2
    try:
        res = ar.apply(dsn, store, expect=args.expect, file_sha256=args.file_sha256, reason=args.reason,
                       actor=store._actor(None), now_iso=_iso_now)
    except ar.ApplyFailed as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 3
    except RuntimeError as e:                   # refusals: nothing written
        print(str(e), file=sys.stderr)
        return 2
    except TimeoutError as e:
        print(f"REFUSED: {e}; nothing written", file=sys.stderr)
        return 2
    except Exception as e:                      # class only: a database message can carry row values
        from .token_reconcile import error_label
        print(f"FAILED ({error_label(e)}). Run the dry run again before anything else.", file=sys.stderr)
        return 3
    print(f"delivered: {res['inserted']} row(s) inserted ({res['already_present']} already present), "
          f"including the audit_reconcile summary")
    return 0


def cmd_pg_mirror_gaps(store: TokenStore, args: argparse.Namespace) -> int:
    """List this host's rows in the priority window that the Postgres mirror lacks (read-only);
    exit 1 when there are any. For an operator to review before any repair."""
    import datetime
    import time as _time
    from .db.backfill import HOST, mirror_gaps
    usage_db = Path(args.usage_db).expanduser() if args.usage_db else Path.home() / ".config/llm-gateway/usage.db"
    now = int(_time.time())
    res = mirror_gaps(_resolve_dsn(args), usage_db, args.src or HOST, now - int(args.hours * 3600),
                      now - int(args.grace))
    fmt = lambda ts: datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    print(f"source {res['src_gateway']}: rows with ts {fmt(res['since'])} .. {fmt(res['until'])}")
    n = 0
    for table in ("usage", "priority_estimates"):
        r = res[table]
        n += len(r["missing"])
        print(f"{table:<20} local {r['local']:>8}  mirrored {r['mirrored']:>8}  missing {len(r['missing']):>6}")
        for m in r["missing"][:args.limit]:
            print("  " + "  ".join(f"{k}={fmt(v) if k == 'ts' else v}" for k, v in m.items()))
        if len(r["missing"]) > args.limit:
            print(f"  ... {len(r['missing']) - args.limit} more (--limit)")
    print("MIRROR GAPS: none" if not n else f"MIRROR GAPS: {n} row(s); review them before any repair "
          "(docs/PRIORITY_HISTORY_READINESS.md section 6)")
    return 1 if n else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gateway-admin", description=__doc__.splitlines()[0])
    p.add_argument("--config",       help="gateway config TOML (default $LLM_GATEWAY_CONFIG, else "
                                          "~/.config/llm-gateway/config.toml; never ./config.toml implicitly)")
    p.add_argument("--tokens-file",  help="path to tokens.json (overrides config + env)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("issue", help="mint a new token for a user")
    pi.add_argument("--user",  required=True)
    pi.add_argument("--label", help="optional label (e.g. 'claude-code', 'opencode')")
    pi.add_argument("--group", default="gateway-admin",
                    help="project group this token belongs to (default: gateway-admin)")
    pi.add_argument("--role", default="member", choices=("member", "admin", "owner"),
                    help="member (use the API), admin (TA — manage group, no owner issuance), "
                         "or owner (full group management)")
    pi.add_argument("--allowed-models", default="",
                    help="comma-separated model names/aliases this token may request "
                         "(empty = unrestricted; e.g. 'lab-b-small')")
    pi.set_defaults(func=cmd_issue)

    pr = sub.add_parser("revoke", help="revoke an active token (asks for confirmation)")
    pr.add_argument("--user")
    pr.add_argument("--prefix", help="match the token by its 'lgw_…' prefix")
    pr.add_argument("--yes", action="store_true",
                    help="skip the two-step confirmation (use only for scripted/known-safe revokes)")
    pr.set_defaults(func=cmd_revoke)

    pm = sub.add_parser("move", help="reassign a token's group in place (no reissue)")
    pm.add_argument("--prefix", required=True,
                    help="the token's exact 12-char 'lgw_…' prefix to move")
    pm.add_argument("--group", required=True, help="target project group")
    pm.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    pm.set_defaults(func=cmd_move)

    psm = sub.add_parser("set-models",
                         help="set/clear a token's model allow-list in place (no reissue)")
    psm.add_argument("--prefix", required=True,
                     help="the token's exact 12-char 'lgw_…' prefix")
    psm.add_argument("--allowed-models",
                     help="comma-separated model names/aliases this token may request")
    psm.add_argument("--unrestricted", action="store_true",
                     help="clear the allow-list (token may request any model)")
    psm.set_defaults(func=cmd_set_models)

    pa = sub.add_parser("audit", help="show the token mutation audit trail")
    pa.add_argument("--last", type=int, default=0,
                    help="only show the last N lines (default: all)")
    pa.set_defaults(func=cmd_audit)

    pl = sub.add_parser("list", help="list tokens")
    pl.add_argument("--user")
    pl.add_argument("--all", action="store_true", help="include revoked")
    pl.add_argument("--verbose", "-v", action="store_true")
    pl.set_defaults(func=cmd_list)

    ps = sub.add_parser("show", help="summary of the token store")
    ps.set_defaults(func=cmd_show)

    pp = sub.add_parser("purge-revoked",
                        help="permanently remove revoked tokens from the file")
    pp.add_argument("--dsn", help="override [postgres].dsn (prefer PGPASSWORD in env over a password in the DSN); "
                                  "purge needs the mirror to confirm each revocation is durable")
    pp.add_argument("--older-than",
                    help="only purge tokens revoked more than this many days ago "
                         "(e.g. '30' or '30d'). Default: purge all revoked.")
    pp.set_defaults(func=cmd_purge_revoked)

    pu = sub.add_parser("usage", help="per-user/model/day token usage rollup")
    pu.add_argument("--group", help="filter to one project group")
    pu.add_argument("--user",  help="filter to one user")
    pu.add_argument("--since", help="window, e.g. 7d, 24h (default: all time)")
    pu.add_argument("--by", default="user",
                    choices=("user", "model", "day", "user_model"),
                    help="rollup dimension (default: user)")
    pu.add_argument("--merge", action="append",
                    help="additional usage.db paths to merge (e.g. the other gateway's)")
    pu.set_defaults(func=cmd_usage)

    for name, fn, help_ in (("pg-backfill", cmd_pg_backfill, "backfill files/SQLite into the Postgres mirror (idempotent)"),
                            ("pg-parity", cmd_pg_parity, "compare files/SQLite with the Postgres mirror; exit 1 on mismatch")):
        pg = sub.add_parser(name, help=help_)
        pg.add_argument("--dsn", help="override [postgres].dsn (prefer PGPASSWORD in env over a password in the DSN)")
        pg.add_argument("--usage-db", help="path to usage.db (default ~/.config/llm-gateway/usage.db)")
        pg.set_defaults(func=fn)
    par = sub.add_parser("pg-audit-reconcile",
                         help="deliver audit lines missing from token_audit with a provenance record "
                              "(dry run unless --apply; configured primary only)")
    par.add_argument("--dsn", help="override [postgres].dsn (prefer PGPASSWORD in env over a password in the DSN)")
    par.add_argument("--apply", action="store_true", help="write (needs --expect, --file-sha256, --reason)")
    par.add_argument("--expect", type=int, help="number of missing lines, from the dry run")
    par.add_argument("--file-sha256", help="the audit file's sha256, from the dry run")
    par.add_argument("--reason", help="why (recorded in the provenance line)")
    par.set_defaults(func=cmd_pg_audit_reconcile)
    pgg = sub.add_parser("pg-mirror-gaps", help="list this host's priority-window rows missing from the Postgres "
                                                  "mirror (read-only; exit 1 when any)")
    pgg.add_argument("--dsn", help="override [postgres].dsn (prefer PGPASSWORD in env over a password in the DSN)")
    pgg.add_argument("--usage-db", help="path to usage.db (default ~/.config/llm-gateway/usage.db)")
    pgg.add_argument("--src", help="src_gateway of this host's rows (default: the hostname)")
    pgg.add_argument("--hours", type=float, default=6.0, help="window back from now (default 6: the scoring window)")
    pgg.add_argument("--limit", type=int, default=50, help="rows listed per table (default 50)")
    pgg.add_argument("--grace", type=float, default=15, help="skip rows younger than this, still in the mirror "
                                                            "queue (default 15 s, as the mirror audit)")
    pgg.set_defaults(func=cmd_pg_mirror_gaps)

    from .keys_cli import add_parsers as _add_key_parsers     # v0.4.0
    _add_key_parsers(sub)
    from .scheme_cli import add_parsers as _add_scheme_parsers  # Phase B (B1)
    _add_scheme_parsers(sub)
    from .workerauth_cli import add_parsers as _add_worker_auth_parsers  # Phase B (B2a)
    _add_worker_auth_parsers(sub)

    args = p.parse_args(argv)
    try:
        cfg_path, raw = _resolve_config(args.config)
    except ConfigRefused as exc:
        print(f"REFUSED: {exc}. Nothing was changed.", file=sys.stderr)
        return 2
    _note_ignored_cwd_config(cfg_path)
    args._config_raw = raw
    # keys / worker-auth call config.load(args.config), which has its own ./config.toml fallback
    # for a None path: give them the resolved file, or an explicitly empty one (defaults only).
    args.config = str(cfg_path) if cfg_path is not None else os.devnull
    refused = _host_guard(args.cmd, raw)
    if refused is not None:
        return refused
    tokens_path = _resolve_tokens_file(args.tokens_file, raw)
    try:
        store = TokenStore(tokens_path)
    except OSError as exc:      # e.g. a tokens directory without search permission (v0.8.12)
        print(f"REFUSED: cannot open the token store {tokens_path} ({type(exc).__name__}). "
              "No token was changed.", file=sys.stderr)
        return 2
    return args.func(store, args)


if __name__ == "__main__":
    raise SystemExit(main())
