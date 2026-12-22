"""v0.4.0: the keys CLI, the read-only tree sync and the identity tables.

  KEYS     generate writes a 0600 ed25519 pair and prints the ONE restricted line
           (restrict + forced command bound to the group); it never overwrites a key;
           binding/line are local; publish/check/enroll build their ssh calls through
           the group key (-i, IdentitiesOnly, no mux) and enroll writes the secret 0600
           without printing it. No real ssh runs (subprocess.run is replaced).
  SYNC     HEAD_SYNC_RSYNC_EXTRA unset = v0.3.66 head sync; with --chmod=Dgo-w,Fgo-w no
           synced path is group/other-writable.
  TABLES   SQLite job_identities is first-write-wins (Postgres: test_v040_pg.py).
"""
import asyncio
import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llm_gateway import identity as ident
from llm_gateway import keys_cli
from llm_gateway.usage import UsageDB
from test_v040_identity import _env

REPO = Path(__file__).resolve().parents[2]


def _ns(**kw):
    base = {"config": None, "keys_dir": None, "tree": None, "rotate": False}
    base.update(kw)
    return SimpleNamespace(**base)


# ======================================================================= KEYS
def test_generate_writes_a_private_pair_and_prints_the_restricted_line(tmp_path, capsys):
    kd = tmp_path / "keys"
    assert keys_cli.cmd_generate(None, _ns(group="pilot-v040", account="cluster-support", keys_dir=str(kd))) == 0
    key = kd / "pilot-v040"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600 and stat.S_IMODE(kd.stat().st_mode) == 0o700
    out = capsys.readouterr().out
    line = [ln for ln in out.splitlines() if ln.startswith("restrict,")][0]
    assert line.startswith('restrict,command="/usr/local/llm-gateway/scripts/cluster/llmgw-submit-shell '
                           '--group pilot-v040" ssh-ed25519 ')
    assert line.endswith(" llm-gateway/pilot-v040")
    assert ident.key_id_for(str(key)) in out and "BEGIN OPENSSH PRIVATE KEY" not in out
    with pytest.raises(SystemExit, match="already exists"):
        keys_cli.cmd_generate(None, _ns(group="pilot-v040", account="cluster-support", keys_dir=str(kd)))
    assert keys_cli.cmd_line(None, _ns(group="pilot-v040", keys_dir=str(kd))) == 0
    assert capsys.readouterr().out.strip() == line


def test_binding_document(tmp_path):
    cfg, key = _env(tmp_path)
    cfg.registration_url = "https://gw.example/v1/workers/register"
    b = ident.binding_doc(cfg, cfg.groups["pilot-v040"])
    assert b == {"version": 1, "group": "pilot-v040", "account": "cluster-support", "project": "PBS_PROJECT",
                 "queue": "SCHEDULER_QUEUE", "models": ["qwen3-4b"], "walltime_max": "04:00:00", "idle_minutes": 30,
                 "perpetual": [], "key_id": ident.key_id_for(key),
                 "registration_url": "https://gw.example/v1/workers/register"}
    assert "pbs_bin" not in b and "state_dir" not in b and "log" not in b     # production defaults


class _Proc:
    def __init__(self, rc=0, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


def test_publish_check_enroll_go_through_the_right_identity(tmp_path, capsys):
    cfg, key = _env(tmp_path)
    calls = []

    def fake_run(argv, **kw):
        calls.append((argv, kw))
        cmd = argv[-1]
        if cmd == "whoami":
            return _Proc(0, f"cluster-support pilot-v040 {ident.key_id_for(key)}\n")
        if cmd.startswith("registration-secret"):
            return _Proc(0, "S" * 43 + "\n")
        return _Proc(0, "published /usr/local/llm-gateway/etc/groups/pilot-v040.json\n")

    with patch.object(keys_cli, "_cfg", lambda args: cfg), patch.object(keys_cli.subprocess, "run", fake_run):
        assert keys_cli.cmd_publish(None, _ns(group="pilot-v040")) == 0
        assert keys_cli.cmd_check(None, _ns(group="pilot-v040")) == 0
        assert keys_cli.cmd_enroll(None, _ns(group="pilot-v040")) == 0
    pub_argv, pub_kw = calls[0]
    assert pub_argv[-2] == "svc-llmgw@localhost" and "-i" not in pub_argv          # published as the gateway
    assert json.loads(pub_kw["input"])["account"] == "cluster-support" and "ControlPath=none" in pub_argv
    for argv, _ in calls[1:]:
        assert argv[argv.index("-i") + 1] == key and "IdentitiesOnly=yes" in argv and "ControlPath=none" in argv
        assert argv[-2] == "cluster-support@localhost"
    sec = Path(cfg.groups["pilot-v040"].registration_secret_file)
    assert sec.read_text().strip() == "S" * 43 and stat.S_IMODE(sec.stat().st_mode) == 0o600
    assert "S" * 43 not in capsys.readouterr().out                                    # never printed


def test_check_fails_when_the_key_is_bound_elsewhere(tmp_path):
    cfg, key = _env(tmp_path)
    with patch.object(keys_cli, "_cfg", lambda args: cfg), \
         patch.object(keys_cli.subprocess, "run", lambda argv, **kw: _Proc(0, "cluster-support other-group k1\n")):
        assert keys_cli.cmd_check(None, _ns(group="pilot-v040")) == 1


def test_keys_commands_refuse_a_non_identity_group(tmp_path):
    cfg, _ = _env(tmp_path)
    with patch.object(keys_cli, "_cfg", lambda args: cfg):
        with pytest.raises(SystemExit, match="not submit_mode"):
            keys_cli.cmd_binding(None, _ns(group="cs101"))


# ======================================================================= SYNC
def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()


def test_tree_sync_strips_group_and_other_write(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts" / "cluster").mkdir(parents=True)
    (repo / "models").mkdir()
    (repo / "pbs").mkdir()
    for rel, mode in (("scripts/cluster/llmgw-submit-shell", 0o775), ("models/qwen3-4b.toml", 0o664),
                      ("pbs/worker.pbs", 0o664)):
        f = repo / rel
        f.write_text("x\n")
        f.chmod(mode)
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")
    head = _git(repo, "rev-parse", "HEAD")
    lib = REPO / "scripts" / "ops" / "llm-gateway-head-sync.sh"
    plain, tree = tmp_path / "plain", tmp_path / "tree"
    plain.mkdir(); tree.mkdir()
    old_umask = os.umask(0o002)
    try:
        subprocess.run(["bash", "-c", f". {lib}\nhead_sync '{repo}' '{head}' '{head}' '{plain}'"], check=True)
        subprocess.run(["bash", "-c", f". {lib}\nHEAD_SYNC_RSYNC_EXTRA='--chmod=Dgo-w,Fgo-w' "
                                      f"head_sync '{repo}' '{head}' '{head}' '{tree}'"], check=True)
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE((plain / "models" / "qwen3-4b.toml").stat().st_mode) & 0o020       # unchanged behaviour
    for p in tree.rglob("*"):
        assert stat.S_IMODE(p.stat().st_mode) & 0o022 == 0, p
    assert os.access(tree / "scripts" / "cluster" / "llmgw-submit-shell", os.X_OK)


def test_pull_syncs_the_tree_only_when_it_is_ours_and_read_only():
    pull = (REPO / "scripts" / "ops" / "llm-gateway-pull").read_text()
    assert 'HEAD_SYNC_RSYNC_EXTRA="--chmod=Dgo-w,Fgo-w" head_sync' in pull
    assert "stat -c %U" in pull and "& 022" in pull and "find '$_td' -perm /022" in pull
    assert subprocess.run(["bash", "-n", str(REPO / "scripts" / "ops" / "llm-gateway-pull")]).returncode == 0


# ===================================================================== TABLES
def test_sqlite_job_identity_is_first_write_wins(tmp_path):
    db = UsageDB(tmp_path / "u.db")
    db.record_job_identity(jobid_short="91001", group="pilot-v040", account="cluster-support", key_id="k1",
                           claim_id="c1", gateway_id="gateway-a")
    db.record_job_identity(jobid_short="91001", group="gateway-admin", account="svc-llmgw", key_id="k2",
                           claim_id="c2", gateway_id="other")
    assert db.get_job_identity("91001") == {"jobid_short": "91001", "grp": "pilot-v040", "account": "cluster-support",
                                            "key_id": "k1", "claim_id": "c1", "gateway_id": "gateway-a"}
    assert db.get_job_identity("91002") is None
