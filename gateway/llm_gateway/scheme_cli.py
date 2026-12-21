"""gateway-admin scheme … -- Phase B (B1) operator commands for the free scheme's store.

  scheme status                         store revision, counts, the policy in force, the store guard
  scheme invite NAME [--note TEXT]      add NAME to the closed pilot's allowlist
  scheme uninvite NAME                  withdraw an UNUSED invitation
  scheme invitations                    list the allowlist
  scheme accounts                       list accounts (state, token prefix and expiry)
  scheme aup-add VERSION FILE           store a policy version (not in force)
  scheme aup-activate VERSION          put a version in force; every account that has not
                                        accepted it is suspended ('aup') until it does
  scheme suspend ACCOUNT --reason TEXT  administrative suspension (other flags untouched)
  scheme unsuspend ACCOUNT --kind K     clear one flag: administrative | eligibility | aup
  scheme revoke ACCOUNT                 revoke the account's token (two confirmations); only
                                        the token shown at confirmation is revoked
  scheme close ACCOUNT --reason TEXT    close the account and revoke its token (two
                                        confirmations); never automatic
  scheme slots [ACCOUNT]                B2.1 concurrency slots (all, or one account's)
  scheme identity ACCOUNT               the account's stored AD identity (GUID, SID, status)
  scheme identity-resolve ACCOUNT [--values FILE] --reason TEXT
                                        operator resolution of a sid_conflict, a sid_mismatch or a
                                        SID held by another account: compare-and-set against
                                        the expected identity, never merges accounts; earlier
                                        enrolment codes of the account are invalidated; an approved
                                        SID of none releases a CLOSED account's SID (asks twice).
                                        The GUID/SID values are prompted for or read from a 0600
                                        JSON file, never taken from argv
  scheme audit [--account A] [--prefix P] [--request R] [--days N]
                                        read-only timeline: account and token changes, slot
                                        events, ledger rows and priority estimates
  scheme slot-release ACCOUNT MODEL --reason TEXT [--evidence TEXT]
                                        release one slot, fenced to the generation shown;
                                        without evidence a dispatched/uncertain slot is
                                        recorded as overriding the one-request guarantee
                                        (then asked twice)

ACCOUNT is the account_id (UUID) or the current account name. The store is
[postgres] dsn (or --dsn / $LLMGW_PG_DSN; keep the password in PGPASSWORD). Nothing
here prints a token, a hash or a code. Every change is in scheme_audit with the actor
`admin:<local user>`.
"""
from __future__ import annotations

import asyncio
import getpass
import json
import os
import sys
from pathlib import Path

from .db import scheme as store


def _dsn(args) -> str:
    from .admin import _resolve_dsn
    return _resolve_dsn(args)


def _actor() -> str:
    return f"admin:{getpass.getuser()}"


def _run(coro):
    try:
        return asyncio.run(coro)
    except store.SchemeStoreError as e:
        print(f"ERROR: scheme store unavailable: {e}", file=sys.stderr)
        raise SystemExit(4)
    except store.SchemeRefused as e:
        print(f"REFUSED: {e.reason}", file=sys.stderr)
        raise SystemExit(3)


def _ts(x) -> str:
    if not x:
        return "-"
    import time
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(x)))


def _resolve_account(dsn: str, ref: str) -> dict:
    rows = _run(store.list_accounts(dsn))
    hit = [r for r in rows if r["account_id"] == ref] or [r for r in rows if r["username"] == ref.lower()]
    if len(hit) != 1:
        raise SystemExit(f"no single account matches {ref!r} ({len(hit)} found)")
    return hit[0]


def _confirm_twice(what: str, args) -> bool:
    """Operator rule: revocations are confirmed twice (they lock a person out)."""
    if getattr(args, "yes", False):
        return True
    if input(f"{what}? Type 'yes' to confirm: ").strip().lower() != "yes":
        return False
    return input("REALLY? Type 'CONFIRM': ").strip() == "CONFIRM"


def cmd_status(_store, args) -> int:
    dsn = _dsn(args)
    rev = _run(store.read_revision(dsn))
    accts = _run(store.list_accounts(dsn))
    inv = _run(store.list_invitations(dsn))
    aup = _run(store.active_aup(dsn))
    print(f"revision {rev}; accounts {len(accts)} ({sum(1 for a in accts if a['closed_at'])} closed, "
          f"{sum(1 for a in accts if a['suspended'])} suspended); "
          f"invitations {sum(1 for i in inv if not i['revoked_at'] and not i['used_at'])} open")
    print(f"policy in force: {aup['version'] + ' ' + aup['sha256'][:12] if aup else 'NONE (registration closed)'}")
    guard = _run(store.scheme_guard(dsn))
    print(f"store guard (schema v15, token triggers): {guard or 'ok'}")
    return 0


def cmd_invite(_store, args) -> int:
    from .scheme import norm_username
    name = norm_username(args.name)
    made = _run(store.invite(_dsn(args), name, actor=_actor(), note=args.note or ""))
    print(f"invited {name}" if made else f"{name} already has an open (or used) invitation")
    return 0


def cmd_uninvite(_store, args) -> int:
    from .scheme import norm_username
    name = norm_username(args.name)
    done = _run(store.revoke_invitation(_dsn(args), name, actor=_actor()))
    print(f"invitation for {name} withdrawn" if done else f"no unused invitation for {name}")
    return 0 if done else 1


def cmd_invitations(_store, args) -> int:
    for i in _run(store.list_invitations(_dsn(args))):
        state = "revoked" if i["revoked_at"] else ("used " + _ts(i["used_at"]) if i["used_at"] else "open")
        print(f"{i['username']:<28} {state:<22} by {i['invited_by']} {_ts(i['invited_at'])}  {i['note'] or ''}")
    return 0


def cmd_accounts(_store, args) -> int:
    for a in _run(store.list_accounts(_dsn(args))):
        state = "closed" if a["closed_at"] else (
            "suspended(" + ",".join(sorted(a["suspended"])) + ")" if a["suspended"] else "open")
        tok = f"{a['token_prefix']}… expires {_ts(a['token_expires_at'])} used {_ts(a['token_last_used_at'])}" \
            if a["token_prefix"] else "no active token"
        unk = f" unknown since {_ts(a['unknown_since'])}" if a["unknown_since"] else ""
        print(f"{a['account_id']}  {a['username']:<24} {state:<24} {tok}{unk}")
    return 0


def cmd_aup_add(_store, args) -> int:
    body = Path(args.file).read_text()
    h = _run(store.add_aup_version(_dsn(args), args.version, body, actor=_actor()))
    print(f"policy {args.version} stored (sha256 {h[:16]}…); not in force until aup-activate")
    return 0


def cmd_aup_activate(_store, args) -> int:
    n = _run(store.activate_aup(_dsn(args), args.version, actor=_actor()))
    print(f"policy {args.version} in force; {n} account(s) suspended until they accept it")
    return 0


def cmd_suspend(_store, args) -> int:
    dsn = _dsn(args)
    a = _resolve_account(dsn, args.account)
    changed = _run(store.set_suspension(dsn, a["account_id"], "administrative", args.reason, actor=_actor()))
    print(f"{a['username']}: administrative suspension {'set' if changed else 'unchanged'}")
    return 0


def cmd_unsuspend(_store, args) -> int:
    dsn = _dsn(args)
    a = _resolve_account(dsn, args.account)
    changed = _run(store.set_suspension(dsn, a["account_id"], args.kind, None, actor=_actor()))
    print(f"{a['username']}: {args.kind} suspension {'cleared' if changed else 'was not set'}")
    return 0


def cmd_revoke(_store, args) -> int:
    dsn = _dsn(args)
    a = _resolve_account(dsn, args.account)
    if not a["token_prefix"]:
        print(f"{a['username']} has no active token")
        return 1
    print(f"WILL revoke {a['token_prefix']}… of {a['username']} ({a['account_id']}); the person must "
          f"re-enrol (cluster proof) for a new one")
    if not _confirm_twice("Revoke this token", args):
        print("aborted - nothing revoked")
        return 3
    # exactly the token that was shown and confirmed (review of 7f2d5a1, finding 4): if the
    # person replaced it meanwhile, the replacement is NOT revoked; the operator re-runs
    p = _run(store.revoke_token(dsn, actor=_actor(), reason=args.reason or "operator revoke",
                                account_id=a["account_id"], prefix=a["token_prefix"]))
    if p is None:
        print(f"NOT revoked: {a['token_prefix']}… is no longer the active token of {a['username']} "
              f"(replaced or revoked since it was shown). Run the command again to see the current one.")
        return 3
    print(f"revoked {p}…")
    return 0


def cmd_close(_store, args) -> int:
    dsn = _dsn(args)
    a = _resolve_account(dsn, args.account)
    print(f"WILL close {a['username']} ({a['account_id']}) and revoke its token; this is not undone by "
          f"re-enrolment")
    if not _confirm_twice("Close this account", args):
        print("aborted - nothing changed")
        return 3
    done = _run(store.close_account(dsn, a["account_id"], actor=_actor(), reason=args.reason))
    print("closed" if done else "already closed")
    return 0


def cmd_identity(_store, args) -> int:
    dsn = _dsn(args)
    a = _resolve_account(dsn, args.account)
    rows = _run(store.account_identities(dsn, a["account_id"]))
    for i in rows:
        print(f"{a['username']} ({a['account_id']}): {i['issuer']} GUID {i['guid']} SID {i['sid'] or '-'} "
              f"status {i['identity_status'] or '-'} since {_ts(i['status_at'])}"
              + (f" ({i['status_detail']})" if i["status_detail"] else ""))
    if not rows:
        print(f"{a['username']} ({a['account_id']}) has no AD identity")
    return 0


def _sid_arg(v: str):
    return None if v.strip().lower() == "none" else v


_VALUE_KEYS = ("expect_guid", "expect_sid", "guid", "sid")
_VALUE_PROMPTS = {"expect_guid": "stored GUID (as `scheme identity` shows it): ",
                  "expect_sid": "stored SID, or none: ",
                  "guid": "approved GUID (the stored one when it does not change): ",
                  "sid": "approved SID, or none to release a closed account's SID: "}


def _identity_values(args) -> dict:
    """The stored and approved GUID and SID, never from argv (ps, shell history and sudo logs
    would keep them): a JSON file only its owner can read (--values FILE), else four prompts."""
    path = getattr(args, "values", None)
    if not path:
        return {k: input(_VALUE_PROMPTS[k]).strip() for k in _VALUE_KEYS}
    if os.stat(path).st_mode & 0o077:
        raise SystemExit(f"{path}: other users can read it; chmod 600 it first")
    with open(path) as fh:
        v = json.load(fh)
    if not isinstance(v, dict) or set(v) != set(_VALUE_KEYS) or not all(isinstance(v[k], str) for k in v):
        raise SystemExit(f"{path}: needs exactly the string keys {', '.join(_VALUE_KEYS)}")
    return {k: v[k].strip() for k in _VALUE_KEYS}


def cmd_identity_resolve(_store, args) -> int:
    dsn = _dsn(args)
    a = _resolve_account(dsn, args.account)
    rows = _run(store.account_identities(dsn, a["account_id"]))
    issuer = args.issuer or (rows[0]["issuer"] if len(rows) == 1 else None)
    if not issuer:
        raise SystemExit(f"{a['username']} has {len(rows)} AD identities: give --issuer")
    v = _identity_values(args)
    exp_sid, new_sid = _sid_arg(v["expect_sid"]), _sid_arg(v["sid"])
    try:
        store.check_resolution(v["guid"], new_sid, args.reason)
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    guid_change = "unchanged" if v["guid"].lower() == v["expect_guid"].lower() else "CHANGES"
    sid_change = ("RELEASED" if new_sid is None and exp_sid else
                  "unchanged" if (new_sid or "").upper() == (exp_sid or "").upper() else "CHANGES")
    print(f"WILL resolve the identity of {a['username']} ({a['account_id']}, {issuer}):\n"
          f"  GUID {guid_change}, SID {sid_change} (the values you gave; not shown)\n"
          f"  reason: {args.reason}\nEarlier enrolment codes of this account stop working; a GUID or SID this "
          f"takes off the account cannot be claimed with a code started before now.")
    if not _confirm_twice("Resolve this identity", args):
        print("aborted - nothing changed")
        return 3
    try:
        out = asyncio.run(store.resolve_identity(dsn, account_id=a["account_id"], issuer=issuer,
                                                 expect_guid=v["expect_guid"], expect_sid=exp_sid, guid=v["guid"],
                                                 sid=new_sid, reason=args.reason, actor=_actor()))
    except store.SchemeStoreError as e:
        print(f"ERROR: scheme store unavailable: {e}", file=sys.stderr)
        return 4
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except store.SchemeRefused as e:
        why = {"identity_changed": "the stored identity is not the expected one (run `scheme identity` again)",
               "no_change": "the approved identity is the stored one and already complete",
               "release_requires_closed": "an approved SID of none releases a SID of a CLOSED account only",
               "guid_in_use": "another identity has that GUID",
               "sid_in_use": "another identity holds that SID"}.get(e.reason, e.reason)
        held = e.detail.get("held_by_account")
        print(f"REFUSED: {e.reason}: {why}" + (f" (account {held})" if held else ""), file=sys.stderr)
        return 3
    print(f"resolved: status {out['identity_status']}, revision {out['revision']}, "
          f"{out['challenges_retired']} pending enrolment code(s) retired")
    return 0


def _run_slots(coro):
    from .db import slots as slots_store
    try:
        return asyncio.run(coro)
    except slots_store.SlotStoreError as e:
        print(f"ERROR: slot store unavailable: {e}", file=sys.stderr)
        raise SystemExit(4)


def cmd_slots(_store, args) -> int:
    from .db import slots as slots_store
    dsn = _dsn(args)
    aid = _resolve_account(dsn, args.account)["account_id"] if args.account else None
    rows = _run_slots(slots_store.list_slots(dsn, aid))
    for r in rows:
        print(f"{r['account_id']}  {r['model']:<32} {r['state']:<10} gen {r['generation']:<8} "
              f"age {r['age_seconds']:>8.0f}s  worker {r['worker'] or '-':<12} {r['uncertain_reason'] or ''}")
    print(f"{len(rows)} slot(s)")
    return 0


def cmd_slot_release(_store, args) -> int:
    from .db import slots as slots_store
    dsn = _dsn(args)
    a = _resolve_account(dsn, args.account)
    rows = [r for r in _run_slots(slots_store.list_slots(dsn, a["account_id"])) if r["model"] == args.model]
    if not rows:
        print(f"{a['username']} holds no slot on {args.model}")
        return 1
    s = rows[0]
    overrides = args.evidence is None and s["state"] != "reserved"
    print(f"WILL release {a['username']} ({a['account_id']}) on {s['model']}: {s['state']}, generation "
          f"{s['generation']}, age {s['age_seconds']:.0f}s, worker {s['worker'] or '-'}")
    if overrides:
        print("No --evidence: the engine may still be running this request; releasing it lets a second "
              "request start (recorded as overriding the one-request guarantee).")
        ok = _confirm_twice("Release without evidence", args)
    else:
        ok = args.yes or input("Release this slot? Type 'yes' to confirm: ").strip().lower() == "yes"
    if not ok:
        print("aborted - nothing released")
        return 3
    # fenced on the generation AND the state shown and confirmed (review of ef032d4, finding 3)
    out = _run_slots(slots_store.operator_release(dsn, a["account_id"], s["model"], s["generation"],
                                                 actor=_actor(), reason=args.reason, evidence=args.evidence,
                                                 state=s["state"]))
    if out is None:
        now = [r for r in _run_slots(slots_store.list_slots(dsn, a["account_id"])) if r["model"] == args.model]
        if now and now[0]["generation"] == s["generation"]:
            print(f"NOT released: the slot changed from {s['state']} to {now[0]['state']} while you confirmed. "
                  f"Run the command again to see it and confirm afresh.")
        else:
            print("NOT released: the slot changed since it was shown (released, or a new request holds it). "
                  "Run the command again to see the current one.")
        return 3
    charged = out.get("charged_tokens") or 0
    print(f"released (was {out['state_was']}); recorded in scheme_slot_events"
          + (f"; priority charge {charged} weighted tokens (estimate)" if charged else ""))
    return 0


def cmd_audit(_store, args) -> int:
    """B4 runbook: everything the store recorded about an account, a token prefix or a request
    id (the x-request-id a user reports), oldest first. Read-only; metadata only."""
    if not (args.account or args.prefix or args.request):
        raise SystemExit("give --account, --prefix and/or --request")
    dsn = _dsn(args)
    aid = _resolve_account(dsn, args.account)["account_id"] if args.account else None
    rows = _run(store.audit_search(dsn, account_id=aid, prefix=args.prefix, request_id=args.request,
                                   since_days=args.days, limit=args.limit))
    for ts, source, what, d in rows:
        detail = " ".join(f"{k}={v}" for k, v in d.items() if v not in (None, "", {}, []))
        import time
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))}  {source:<8} {what:<26} {detail}")
    print(f"{len(rows)} record(s) in the last {args.days:g} day(s)")
    return 0


def add_parsers(sub) -> None:
    ps = sub.add_parser("scheme", help="free-scheme accounts, invitations and policy (Phase B)")
    ps.add_argument("--dsn", help="override [postgres].dsn (prefer PGPASSWORD in env over a password in the DSN)")
    ss = ps.add_subparsers(dest="scheme_cmd", required=True)

    def add(name, fn, help_):
        p = ss.add_parser(name, help=help_)
        p.set_defaults(func=fn)
        return p

    add("status", cmd_status, "store revision, counts and the policy in force")
    p = add("invite", cmd_invite, "add a cluster account name to the pilot allowlist")
    p.add_argument("name")
    p.add_argument("--note")
    add("uninvite", cmd_uninvite, "withdraw an unused invitation").add_argument("name")
    add("invitations", cmd_invitations, "list the allowlist")
    add("accounts", cmd_accounts, "list scheme accounts")
    p = add("aup-add", cmd_aup_add, "store a policy version (not in force)")
    p.add_argument("version")
    p.add_argument("file")
    p = add("aup-activate", cmd_aup_activate,
            "put a stored policy version in force (accounts that have not accepted it are suspended)")
    p.add_argument("version")
    p = add("suspend", cmd_suspend, "administrative suspension")
    p.add_argument("account")
    p.add_argument("--reason", required=True)
    p = add("unsuspend", cmd_unsuspend, "clear one suspension flag")
    p.add_argument("account")
    p.add_argument("--kind", required=True, choices=store.SUSPENSION_KINDS)
    p = add("revoke", cmd_revoke, "revoke an account's token (asks twice)")
    p.add_argument("account")
    p.add_argument("--reason")
    p.add_argument("--yes", action="store_true", help="skip both confirmations (scripted use only)")
    p = add("close", cmd_close, "close an account (asks twice)")
    p.add_argument("account")
    p.add_argument("--reason", required=True)
    p.add_argument("--yes", action="store_true", help="skip both confirmations (scripted use only)")
    p = add("slots", cmd_slots, "B2.1 concurrency slots (all, or one account's)")
    p.add_argument("account", nargs="?")
    p = add("slot-release", cmd_slot_release, "release one concurrency slot (fenced, audited)")
    p.add_argument("account")
    p.add_argument("model")
    p.add_argument("--reason", required=True)
    p.add_argument("--evidence", help="why the engine is known to have finished (e.g. job 123 ended)")
    p.add_argument("--yes", action="store_true", help="skip the confirmations (scripted use only)")
    add("identity", cmd_identity, "the account's stored AD identity (GUID, SID, status)").add_argument("account")
    p = add("identity-resolve", cmd_identity_resolve,
            "operator resolution of an account's AD identity (compare-and-set, audited; asks twice)")
    p.add_argument("account")
    p.add_argument("--issuer", help="the identity's issuer (default: the account's only AD identity)")
    p.add_argument("--values", metavar="FILE",
                   help="JSON with expect_guid, expect_sid, guid, sid (SIDs may be none), mode 0600; "
                        "without it the four values are asked for. Never on the command line.")
    p.add_argument("--reason", required=True, help="justification (ticket, evidence); kept in the audit")
    p.add_argument("--yes", action="store_true", help="skip both confirmations (scripted use only)")
    p = add("audit", cmd_audit, "read-only timeline for an account, a token prefix or a request id")
    p.add_argument("--account", help="account_id or current account name")
    p.add_argument("--prefix", help="token prefix as shown in lists (e.g. lgu_AbCd1234)")
    p.add_argument("--request", help="request id (the x-request-id a user reports, or a slot request id)")
    p.add_argument("--days", type=float, default=30.0)
    p.add_argument("--limit", type=int, default=500)
