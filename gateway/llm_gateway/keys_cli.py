"""gateway-admin keys … -- v0.4.0 per-group submit identity (plan 3a/3b).

  keys generate --group G --account A   new ed25519 key pair in ~/.config/llm-gateway/keys/G
                                         (0600); prints its key id, the ONE authorized_keys
                                         line for account A, and the group TOML lines
  keys line     --group G               the authorized_keys line for an existing key
  keys binding  --group G               the binding JSON the forced command will read
  keys publish  --group G               write that binding to <tree>/etc/groups/G.json on
                                         the head as the gateway's own account (0644, in a
                                         tree the group's account cannot write)
  keys check    --group G               run `whoami` through the key: proves the key line is
                                         installed and bound to the right account/group/key
  keys enroll   --group G               fetch the group's worker registration secret
                                         through the key and store it 0600 on this host
                                         (never printed)

Secrets never reach argv or stdout: the private key stays in its 0600 file; the
registration secret travels over the SSH channel and is written straight to a file.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from . import identity as ident

KEYS_DIR = Path.home() / ".config" / "llm-gateway" / "keys"


def _cfg(args):
    from .config import load as load_config
    return load_config(args.config)


def _group(cfg, name: str, *, identity: bool = True):
    g = (cfg.groups or {}).get(name)
    if g is None:
        raise SystemExit(f"group {name!r} not loaded (missing, or invalid: see the gateway log)")
    if identity and not g.uses_identity:
        raise SystemExit(f"group {name!r} is not submit_mode = \"identity\"")
    return g


def _ssh_base(cfg) -> list[str]:
    base = ["ssh"]
    if getattr(cfg, "ssh_config_file", ""):
        base += ["-F", cfg.ssh_config_file]
    return base + ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ControlPath=none",
                   "-p", str(cfg.cluster_ssh_port)]


def _via_key(cfg, g, command: str, timeout: int = 30) -> subprocess.CompletedProcess:
    """One session through the group's key (its forced command sees `command`)."""
    return subprocess.run(_ssh_base(cfg) + ["-i", g.ssh_key, "-o", "IdentitiesOnly=yes",
                                            f"{g.ssh_user}@{cfg.cluster_host}", command],
                          capture_output=True, text=True, timeout=timeout)


def cmd_generate(store, args) -> int:
    keys_dir = Path(args.keys_dir).expanduser() if args.keys_dir else KEYS_DIR
    keys_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(keys_dir, 0o700)
    key = keys_dir / args.group
    for cand in (key, Path(str(key) + ".pub")):
        # lstat, not exists(): a dangling symlink or an entry that cannot be looked up is still
        # something ssh-keygen must not write over, and exists() reports both as absent
        # (pathlib from 3.14 hides every lookup error).
        try:
            os.lstat(cand)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as exc:
            raise SystemExit(f"cannot look up {cand} ({type(exc).__name__}); no key was generated")
        raise SystemExit(f"{cand} already exists; refusing to overwrite a key that may be installed")
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"llm-gateway/{args.group}", "-f", str(key)],
                   check=True)
    os.chmod(key, 0o600)
    pub = Path(str(key) + ".pub").read_text()
    print(f"key:    {key}  (id {ident.key_id_of(pub)}; copy the pair to the standby's {keys_dir}, 0600)")
    print(f"\nInstall as {args.account} on the cluster1 head (one line in ~/.ssh/authorized_keys):\n")
    print(ident.authorized_keys_line(args.group, pub))
    print(f"\n...and create the state dir:  mkdir -m 700 ~/.llm-gateway\n")
    print(f"Group TOML ({args.group}.toml) [cluster]:\n  ssh_user    = \"{args.account}\"\n"
          f"  ssh_key     = \"{key}\"\n  submit_mode = \"identity\"")
    return 0


def cmd_line(store, args) -> int:
    keys_dir = Path(args.keys_dir).expanduser() if args.keys_dir else KEYS_DIR
    pub = Path(str(keys_dir / args.group) + ".pub").read_text()
    print(ident.authorized_keys_line(args.group, pub))
    return 0


def cmd_binding(store, args) -> int:
    cfg = _cfg(args)
    print(json.dumps(ident.binding_doc(cfg, _group(cfg, args.group)), indent=2, sort_keys=True))
    return 0


def cmd_publish(store, args) -> int:
    cfg = _cfg(args)
    g = _group(cfg, args.group)
    doc = json.dumps(ident.binding_doc(cfg, g), indent=2, sort_keys=True) + "\n"
    tree = args.tree or ident.TREE
    d = f"{tree}/{ident.BINDING_REL}"
    remote = (f"set -e; t='{tree}'; d='{d}'; "
              "[ \"$(stat -c %U \"$t\")\" = \"$(whoami)\" ] || { echo \"$t is not ours\" >&2; exit 3; }; "
              "[ $(( 0$(stat -c %a \"$t\") & 022 )) -eq 0 ] || { echo \"$t is group/other-writable\" >&2; exit 3; }; "
              "mkdir -p \"$d\"; chmod 755 \"$t/etc\" \"$d\"; "
              f"umask 022; cat > \"$d/.{g.name}.json.new\"; chmod 644 \"$d/.{g.name}.json.new\"; "
              f"mv -f \"$d/.{g.name}.json.new\" \"$d/{g.name}.json\"; echo published \"$d/{g.name}.json\"")
    p = subprocess.run(_ssh_base(cfg) + [f"{cfg.cluster_user}@{cfg.cluster_host}", remote],
                       input=doc, capture_output=True, text=True, timeout=30)
    print((p.stdout or p.stderr).strip())
    return p.returncode


def cmd_check(store, args) -> int:
    cfg = _cfg(args)
    g = _group(cfg, args.group)
    want = f"{g.ssh_user} {g.name} {ident.key_id_for(g.ssh_key)}"
    p = _via_key(cfg, g, "whoami")
    got = (p.stdout or "").strip()
    if p.returncode == 0 and got == want:
        print(f"OK: the key reaches {g.ssh_user}@{cfg.cluster_host} and is bound to {g.name} ({got.split()[-1]})")
        return 0
    print(f"FAILED (rc={p.returncode}): expected {want!r}, got {got!r}; {(p.stderr or '').strip()[:300]}")
    return 1


def cmd_enroll(store, args) -> int:
    cfg = _cfg(args)
    g = _group(cfg, args.group)
    p = _via_key(cfg, g, "registration-secret" + (" --rotate" if args.rotate else ""))
    secret = (p.stdout or "").strip()
    if p.returncode != 0 or len(secret) < 32 or "\n" in secret:
        print(f"FAILED (rc={p.returncode}): {(p.stderr or '').strip()[:300]}")
        return 1
    path = Path(g.registration_secret_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".new")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(secret + "\n")
    os.replace(tmp, path)
    print(f"stored {g.name}'s registration secret in {path} (0600); copy it to the standby the same way")
    return 0


def add_parsers(sub) -> None:
    pk = sub.add_parser("keys", help="v0.4.0 per-group submit identity keys (generate/line/binding/publish/check/enroll)")
    ks = pk.add_subparsers(dest="keys_cmd", required=True)
    for name, fn, help_ in (("generate", cmd_generate, "new key pair + the authorized_keys line to install"),
                            ("line", cmd_line, "print the authorized_keys line of an existing key"),
                            ("binding", cmd_binding, "print the binding JSON for the forced command"),
                            ("publish", cmd_publish, "write the binding into the read-only tree on the head"),
                            ("check", cmd_check, "whoami through the key"),
                            ("enroll", cmd_enroll, "fetch and store the group's registration secret")):
        sp = ks.add_parser(name, help=help_)
        sp.add_argument("--group", required=True)
        if name in ("generate", "line"):
            sp.add_argument("--keys-dir", help=f"default {KEYS_DIR}")
        if name == "generate":
            sp.add_argument("--account", required=True, help="the group's cluster account (e.g. cluster-support)")
        if name == "publish":
            sp.add_argument("--tree", help=f"default {ident.TREE}")
        if name == "enroll":
            sp.add_argument("--rotate", action="store_true", help="create a new secret for NEW jobs (refused while the group has unfinished jobs: "
                                     "their worker keys derive from the current one; a gateway's "
                                     "submits are refused until it holds the new copy)")
        sp.set_defaults(func=fn)
