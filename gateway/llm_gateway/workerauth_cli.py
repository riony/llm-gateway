"""gateway-admin worker-auth … -- Phase B (B2a) per-job worker keys (workerauth.py).

  worker-auth init      create this gateway's worker-key secret ([worker_auth] secret_file,
                        0600) if it does not exist; prints its fingerprint, never the secret
  worker-auth push      copy that secret to [worker_auth] cluster_secret_file on the cluster
                        head (over SSH stdin, never argv; written 0600 by the gateway account),
                        then compare fingerprints. Writes only on a CONFIRMED state (review of
                        f453bf1, finding 3): an ABSENT destination is created with an atomic
                        no-clobber link; a DIFFERENT secret is replaced only with --replace and
                        only if it still has the fingerprint you were shown; an unreadable
                        destination or an SSH failure refuses and writes nothing. The re-check
                        and the write run under a lock in one remote script
  worker-auth check     this gateway's fingerprint vs the cluster copy's

The standby needs the SAME secret: copy the 0600 file to the standby's secret_file path
(scp, then chmod 600) and run `worker-auth check` there. Nothing here prints a secret.
"""
from __future__ import annotations

import os
import secrets
import shlex
import subprocess
from pathlib import Path

from . import workerauth as wa


def _cfg(args):
    from .config import load as load_config
    return load_config(args.config)


def _settings(cfg) -> wa.WorkerAuthSettings:
    s = cfg.worker_auth
    if not s.secret_file or not s.cluster_secret_file:
        raise SystemExit("[worker_auth] needs secret_file and cluster_secret_file in the gateway config")
    return s


def _ssh(cfg, command: str, *, stdin: str | None = None, timeout: int = 30) -> subprocess.CompletedProcess:
    from .keys_cli import _ssh_base
    return subprocess.run(_ssh_base(cfg) + [f"{cfg.cluster_user}@{cfg.cluster_host}", command],
                          input=stdin, capture_output=True, text=True, timeout=timeout)


def _helper(cfg) -> str:
    return f"{cfg.cluster_llm_gateway_home}/pbs/_backends/llmgw_worker_key.py"


def _cluster_state(cfg, s) -> tuple[str, str]:
    """("ABSENT", "") | ("FP", fingerprint) | ("UNREADABLE", reason) | ("UNKNOWN", reason).
    Only the node helper's own ABSENT -- lstat said it does not exist -- counts as absent;
    an SSH failure or an unexpected reply is UNKNOWN, never absent."""
    try:
        p = _ssh(cfg, f"python3 {shlex.quote(_helper(cfg))} state {shlex.quote(s.cluster_secret_file)}")
    except Exception as e:                                       # timeout, ssh missing
        return "UNKNOWN", type(e).__name__
    lines = (p.stdout or "").strip().splitlines()
    if p.returncode != 0 or not lines:
        return "UNKNOWN", ((p.stderr or "").strip()[:300] or f"rc={p.returncode}")
    last = lines[-1]
    if last == "ABSENT":
        return "ABSENT", ""
    if last.startswith("FP ") and wa.FP_RE.match(last[3:]):
        return "FP", last[3:]
    if last.startswith("UNREADABLE"):
        return "UNREADABLE", last[len("UNREADABLE"):].strip()[:300]
    return "UNKNOWN", f"unexpected reply {last[:80]!r}"


# The remote half of `push`: under a lock, re-check that the destination is still in the state
# the operator saw, then write the new secret (from stdin) with a no-clobber link (absent) or a
# rename (an expected, confirmed secret). Nothing is written on any other state.
_PUSH_SCRIPT = r"""set -u; umask 077
P=__P__; H=__H__; EXPECT=__E__
d="$(dirname "$P")"
mkdir -p "$d" || { echo "cannot create $d"; exit 10; }
exec 9>>"$P.lock" || { echo "cannot open the lock file"; exit 10; }
flock -w 15 9 || { echo "another push holds the lock"; exit 11; }
tmp="$(mktemp "$P.new.XXXXXX")" || { echo "cannot create a temporary file"; exit 10; }
trap 'rm -f "$tmp"' EXIT
cat > "$tmp" || { echo "write failed"; exit 10; }
chmod 600 "$tmp" || exit 10
now="$(python3 "$H" state "$P")" || { echo "cannot check the destination"; exit 12; }
if [ "$EXPECT" = "ABSENT" ]; then
    [ "$now" = "ABSENT" ] || { echo "destination changed: $now"; exit 12; }
    ln "$tmp" "$P" || { echo "destination appeared meanwhile"; exit 12; }
else
    [ "$now" = "FP $EXPECT" ] || { echo "destination changed: $now"; exit 12; }
    mv -f "$tmp" "$P" || exit 10
fi
echo written
"""


def _local_fingerprint(s) -> str:
    rt = wa.WorkerAuth(s)
    fp = rt.local_fingerprint()
    if fp is None:
        raise SystemExit(f"cannot read the local secret: {rt.last_error}")
    return fp


def cmd_init(_store, args) -> int:
    s = _settings(_cfg(args))
    path = Path(s.secret_file).expanduser()
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        if os.path.islink(path):                    # a dangling symlink: O_EXCL would fail on it
            raise SystemExit(f"{path} is a symlink whose target is missing; no secret was created")
    except OSError as exc:
        raise SystemExit(f"cannot look up {path} ({type(exc).__name__}); no secret was created")
    else:
        print(f"{path} exists (fingerprint {_local_fingerprint(s)}); not replaced")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(secrets.token_hex(48) + "\n")
    print(f"created {path} (0600), fingerprint {_local_fingerprint(s)}")
    print("next: gateway-admin worker-auth push; copy the same file to the standby (0600)")
    return 0


def cmd_check(_store, args) -> int:
    cfg = _cfg(args)
    s = _settings(cfg)
    local = _local_fingerprint(s)
    st, val = _cluster_state(cfg, s)
    print(f"this gateway: {local}\ncluster:      {val if st == 'FP' else st + (' (' + val + ')' if val else '')}")
    if st == "FP" and val == local:
        print("OK: the same secret")
        return 0
    print("MISMATCH: keyed launches are refused until both hold the same secret" if st == "FP"
          else "NOT CONFIRMED: keyed launches are refused until the cluster copy reads as this secret")
    return 1


def cmd_push(_store, args) -> int:
    cfg = _cfg(args)
    s = _settings(cfg)
    local = _local_fingerprint(s)
    st, val = _cluster_state(cfg, s)
    if st == "FP" and val == local:
        print(f"cluster already holds this secret ({local})")
        return 0
    if st in ("UNREADABLE", "UNKNOWN"):
        print(f"NOT WRITTEN: the destination's state is {st} ({val}). A secret that exists but cannot be "
              f"read is never overwritten; fix or remove it on the head, then push again.")
        return 4
    if st == "FP" and not args.replace:
        print(f"the cluster holds a DIFFERENT secret ({val}); workers launched with it would stop accepting "
              f"the gateway's key. Re-run with --replace only when no keyed worker is running.")
        return 3
    expect = "ABSENT" if st == "ABSENT" else val
    script = (_PUSH_SCRIPT.replace("__P__", shlex.quote(s.cluster_secret_file))
              .replace("__H__", shlex.quote(_helper(cfg))).replace("__E__", shlex.quote(expect)))
    secret = Path(s.secret_file).expanduser().read_text()
    try:
        p = _ssh(cfg, script, stdin=secret)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}; check the destination before trying again")
        return 1
    if p.returncode != 0 or "written" not in (p.stdout or ""):
        print(f"NOT WRITTEN (rc={p.returncode}): {((p.stdout or '') + (p.stderr or '')).strip()[:300]}")
        return 1
    st2, val2 = _cluster_state(cfg, s)
    print(f"pushed to {cfg.cluster_host}:{s.cluster_secret_file}; cluster now {val2 if st2 == 'FP' else st2}")
    return 0 if (st2, val2) == ("FP", local) else 1


def add_parsers(sub) -> None:
    pw = sub.add_parser("worker-auth", help="B2a per-job worker keys: the shared secret (init/push/check)")
    ws = pw.add_subparsers(dest="worker_auth_cmd", required=True)
    for name, fn, help_ in (("init", cmd_init, "create this gateway's worker-key secret (0600) if absent"),
                            ("push", cmd_push, "copy the secret to the cluster path (stdin over SSH)"),
                            ("check", cmd_check, "compare this gateway's fingerprint with the cluster copy's")):
        sp = ws.add_parser(name, help=help_)
        if name == "push":
            sp.add_argument("--replace", action="store_true",
                            help="replace a DIFFERENT secret on the cluster (only with no keyed worker running)")
        sp.set_defaults(func=fn)
