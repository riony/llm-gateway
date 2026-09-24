"""gateway-admin CLI — issue / revoke / list / show bearer tokens.

Token store path resolution (same order as the gateway):
    --tokens-file FLAG
    $LLM_GATEWAY_TOKENS_FILE
    [auth].tokens_file in $LLM_GATEWAY_CONFIG / ./config.toml / ~/.config/...
    ~/.config/llm-gateway/tokens.json   (default)

The plaintext token is printed exactly once at `issue`. The store keeps only
the SHA-256 hash + a 12-char prefix for human-readable revocation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Optional

from .tokens import TokenRecord, TokenStore


DEFAULT_TOKENS_FILE = Path.home() / ".config" / "llm-gateway" / "tokens.json"


def _resolve_tokens_file(arg: Optional[str], config_arg: Optional[str]) -> Path:
    if arg:
        return Path(arg).expanduser()
    env = os.environ.get("LLM_GATEWAY_TOKENS_FILE")
    if env:
        return Path(env).expanduser()
    cfg_path = config_arg or os.environ.get("LLM_GATEWAY_CONFIG")
    candidates = [
        cfg_path,
        "./config.toml",
        str(Path.home() / ".config" / "llm-gateway" / "config.toml"),
    ]
    for c in candidates:
        if not c or not Path(c).exists():
            continue
        try:
            raw = tomllib.loads(Path(c).read_text())
        except Exception:
            continue
        tf = raw.get("auth", {}).get("tokens_file")
        if tf:
            return Path(tf).expanduser()
    return DEFAULT_TOKENS_FILE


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
        if not p.exists():
            continue
        db = UsageDB(p)
        for row in db.report(group=args.group, user=args.user,
                             since_epoch=since_epoch, by=args.by):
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
    if not path.exists():
        print(f"(no audit trail yet at {path})")
        return 0
    lines = path.read_text().splitlines()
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
    n = store.purge_revoked(older_than_days=days)
    cutoff_desc = f"older than {days} day(s)" if days is not None else "any age"
    print(f"purged {n} revoked token(s) ({cutoff_desc})")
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
    cfg_path = args.config or os.environ.get("LLM_GATEWAY_CONFIG")
    for c in [cfg_path, "config.toml", Path.home() / ".config/llm-gateway/config.toml"]:
        if c and Path(c).exists():
            try:
                dsn = tomllib.loads(Path(c).read_text()).get("postgres", {}).get("dsn", "")
                if dsn:
                    return dsn
            except Exception:
                pass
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
    return 0 if parity(_resolve_dsn(args), usage_db, store.path) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gateway-admin", description=__doc__.splitlines()[0])
    p.add_argument("--config",       help="gateway config TOML (for tokens_file resolution)")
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

    args = p.parse_args(argv)
    tokens_path = _resolve_tokens_file(args.tokens_file, args.config)
    store = TokenStore(tokens_path)
    return args.func(store, args)


if __name__ == "__main__":
    raise SystemExit(main())
