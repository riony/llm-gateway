"""v0.4.0 per-group submit identity: helpers shared by the gateway and the admin CLI.

A group with `[cluster] submit_mode = "identity"` has its PBS jobs submitted and
cancelled as its own cluster account (`ssh_user`) with a gateway-generated key
(`ssh_key`). The cluster pins that key to one forced command
(`scripts/cluster/llmgw-submit-shell --group <group>`), which reads a BINDING file
from the read-only tree and accepts only `submit`, `qdel`, `qstat`, `whoami` and
`registration-secret` for that group, account, project and model list.

Nothing here talks to the cluster; workers.py owns the SSH masters.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

# The read-only tree on the cluster1 head (plan 3a.2). The forced command lives in it.
TREE = "/usr/local/llm-gateway"
SHELL_REL = "scripts/cluster/llmgw-submit-shell"
BINDING_REL = "etc/groups"
CLAIM_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# Registry rows written by a GROUP-BOUND registration live in their own key space
# ("id-<group>-<jid>__<served>.json"), derived by the server -- never the worker's own
# reg_file -- so a group secret can only ever write rows of its own group and jobs.
REG_PREFIX = "id-"
JOBID_RE = re.compile(r"^([0-9]{1,10})(\.[A-Za-z0-9._-]{1,64})?$")


def registration_key(group: str, jid_short: str, served: str) -> str:
    return f"{REG_PREFIX}{group}-{jid_short}__{served}.json"


def worker_key(group_secret: str, claim: str) -> str:
    """The per-job API key an identity worker's SGLang enforces (review of 725fbdc, finding
    2). Derived on both sides -- the gateway from its copy of the group's registration
    secret, the forced command from the account's -- so it is never transported. Another
    tenant on the same node cannot compute it (no group secret) and never sees it (not
    in any command line: the launcher passes it through the environment)."""
    if not group_secret or not CLAIM_RE.match(claim or ""):
        raise ValueError("worker key needs the group secret and a valid claim id")
    return hmac.new(group_secret.encode(), b"llmgw-worker:" + claim.encode(), hashlib.sha256).hexdigest()


def secret_fingerprint(group_secret: str) -> str:
    """Names WHICH registration secret a copy holds without revealing it. The forced command
    submits only when the caller's fingerprint matches the account's current secret, so a
    gateway holding a stale copy (a rotation it has not fetched) is refused before qsub
    instead of deriving a worker key the job does not use (review of 97a2974, finding 3)."""
    if not group_secret:
        raise ValueError("no registration secret")
    return hmac.new(group_secret.encode(), b"llmgw-secret-fingerprint", hashlib.sha256).hexdigest()[:16]


@dataclass(frozen=True)
class IdentityRecord:
    """The identity one PBS job was submitted as. Persisted at submit time (memory,
    SQLite, Postgres v7) and never rewritten."""
    jobid_short: str
    group: str
    account: str
    key_id: str
    claim_id: str
    gateway_id: str = ""

    @classmethod
    def from_row(cls, d: dict) -> "IdentityRecord":
        return cls(jobid_short=str(d["jobid_short"]), group=str(d["grp"]), account=str(d["account"]),
                   key_id=str(d["key_id"]), claim_id=str(d["claim_id"]), gateway_id=str(d.get("gateway_id") or ""))


def key_id_of(pub_text: str) -> str:
    """Short stable id of an OpenSSH public key: "k" + 16 hex of sha256(key blob).
    Safe in a PBS Variable_List (no commas, no '=')."""
    parts = pub_text.split()
    if len(parts) < 2:
        raise ValueError("not an OpenSSH public key line")
    blob = base64.b64decode(parts[1].encode())
    return "k" + hashlib.sha256(blob).hexdigest()[:16]


def key_id_for(ssh_key: str) -> str:
    return key_id_of(Path(ssh_key + ".pub").read_text())


def new_claim_id(gateway_id: str) -> str:
    gid = re.sub(r"[^A-Za-z0-9._-]", "-", gateway_id or "gw")[:40] or "gw"
    claim = f"{gid}-{secrets.token_hex(6)}"
    assert CLAIM_RE.match(claim), claim
    return claim


def model_id(spec) -> str:
    """What the forced command accepts: the model TOML's file stem (models/<id>.toml)."""
    return Path(spec.toml_path).stem


def authorized_keys_line(group: str, pub_text: str, tree: str = TREE) -> str:
    """The ONE line the group's account installs. `restrict` = no pty, no port, agent or
    X11 forwarding; `command=` = every session runs the forced command, whatever the
    client asks for (that request arrives as SSH_ORIGINAL_COMMAND and is parsed, never
    executed)."""
    parts = pub_text.split()
    if len(parts) < 2 or not re.match(r"^[A-Za-z0-9_-]+$", group):
        raise ValueError("bad public key or group name")
    return f'restrict,command="{tree}/{SHELL_REL} --group {group}" {parts[0]} {parts[1]} llm-gateway/{group}'


def binding_doc(cfg, group) -> dict:
    """The group's binding as the forced command reads it ({tree}/etc/groups/<group>.json).
    Published by the gateway's own (admin) account into the read-only tree, so the
    group's account can read it but never change it."""
    walltime = group.walltime or ""
    if not walltime:
        q = (getattr(cfg, "allowed_queues", {}) or {}).get(group.queue) or {}
        walltime = str(q.get("max_walltime") or "")
    return {
        "version": 1,
        "group": group.name,
        "account": group.ssh_user,
        "project": group.pbs_project,
        "queue": group.queue,
        "models": sorted(Path(cfg.models[m].toml_path).stem for m in group.models if m in cfg.models),
        "walltime_max": walltime,
        "idle_minutes": int(group.idle_timeout_minutes),
        "perpetual": sorted(Path(cfg.models[m].toml_path).stem for m in group.perpetual if m in cfg.models),
        "key_id": key_id_for(group.ssh_key),
        "registration_url": str(getattr(cfg, "registration_url", "") or ""),
    }
