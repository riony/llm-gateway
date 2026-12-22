"""v0.4.0 per-group submit identity (plan 3a/3b), gateway side.

  CONFIG     submit_mode = "identity" is validated at parse; a group that only names
             an ssh_user (cs101-style, demo-lab-style) stays submit_mode "admin".
  UNCHANGED  with no identity group every changed command is byte-identical to
             v0.3.66 (literal strings below) and no extra cluster call is made.
  SUBMIT     an identity group's boot goes through ITS master as argv (forced command),
             never the admin master; the identity is persisted before the jobid is
             returned, else the job is cancelled and the submit fails.
  CANCEL     every cancel path (qdel, qdel -W force, queued-boot deadline, stop) runs
             through the identity the job was SUBMITTED as -- found in memory, SQLite,
             Postgres or the job's own PBS record -- never the admin master, never a
             key the config names now but the job was not submitted with.
  QUERIES    liveness, duplicate guard, deadline sweep and reaper include the identity
             accounts.
  ROUTING    a registered identity-group worker is routable only after PBS confirms
             owner + group + claim + key; no "live worker beats a cold boot" fallback.
  REAPER     a stale identity-group worker's Postgres row is deleted (no shared storage JSON).
  REGISTER   a group's secret binds the registration to that group; the global secret
             cannot claim an identity group.
  REVIEW c20c35f (seven findings, each pinned below): server-derived "id-" registry keys;
             confirmation needs a RUNNING job of that model on the registered host and is
             bound to the endpoint; stored identities and the routing gate survive turning
             the group off; one control socket per (host, port, account, group, key) and a
             whoami check before use; identity workers routed in shadow mode; bounded
             identity reads; the forced command in the runtime fingerprint.
No cluster: every SSH call is a recording fake (conftest isolates the real class too).
"""
import asyncio
import dataclasses
import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_gateway import identity as ident
from llm_gateway.config import load as load_config, _parse_group_toml
from llm_gateway.ssh import SSHMaster
from llm_gateway.usage import UsageDB
from llm_gateway.workers import WorkerInfo, WorkerRegistry


def _run(c):
    return asyncio.run(c)


def _keypair(d: Path, name: str) -> str:
    d.mkdir(parents=True, exist_ok=True)
    k = d / name
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"llm-gateway/{name}", "-f", str(k)],
                   check=True)
    return str(k)


def _env(tmp_path, *, identity=True, extra_cluster="", registry_mode="enforce"):
    models, groups = tmp_path / "models", tmp_path / "groups"
    models.mkdir(); groups.mkdir()
    (models / "qwen3-4b.toml").write_text(
        '[model]\nname = "qwen3-4b"\n[backend]\nname = "sglang"\n'
        '[pbs]\nproject = "PBS_PROJECT"\nqueue = "SCHEDULER_QUEUE"\nnodes = 1\ngpus_per_node = 1\nncpus = 12\n'
        'mem = "100gb"\nwalltime = "12:00:00"\n[gateway]\nserved_model_name = "qwen3-4b"\nidle_timeout_minutes = 30\n')
    (groups / "gateway-admin.toml").write_text(
        '[group]\nname = "gateway-admin"\npbs_project = "PBS_PROJECT"\nqueue = "SCHEDULER_QUEUE"\n'
        '[cluster]\nssh_user = ""\nssh_key = ""\n[serving]\nmodels = ["qwen3-4b"]\n')
    # cs101-style: an ssh_user alone never switches identity on
    (groups / "cs101.toml").write_text(
        '[group]\nname = "cs101"\npbs_project = "as_cs101"\nqueue = "SCHEDULER_QUEUE"\n'
        '[cluster]\nssh_user = "cs101_svc"\nssh_key = ""\n[serving]\nmodels = ["qwen3-4b"]\n')
    key = _keypair(tmp_path / "keys", "pilot-v040")
    if identity:
        (groups / "pilot-v040.toml").write_text(
            '[group]\nname = "pilot-v040"\npbs_project = "PBS_PROJECT"\nqueue = "SCHEDULER_QUEUE"\n'
            f'[cluster]\nssh_user = "cluster-support"\nssh_key = "{key}"\nsubmit_mode = "identity"\n{extra_cluster}'
            '[serving]\nmodels = ["qwen3-4b"]\nidle_timeout_minutes = 30\nwalltime = "04:00:00"\n')
    conf = tmp_path / "config.toml"
    sf = tmp_path / "global.secret"
    sf.write_text("global-secret-0123456789abcdef012345")
    sf.chmod(0o600)
    conf.write_text(f'[gateway]\nbind_host = "127.0.0.1"\nbind_port = 8080\ngateway_id = "gateway-a"\n'
                    f'worker_registration_secret_file = "{sf}"\n'
                    f'registration_url = "https://gw.example/v1/workers/register"\n'
                    f'[cluster]\nuser = "svc-llmgw"\nhost = "localhost"\n'
                    f'[models]\ndir = "{models}"\n[groups]\ndir = "{groups}"\n'
                    f'[postgres]\ndsn = "postgresql://llmgw@127.0.0.1:1/none"\nregistry_mode = "{registry_mode}"\n'
                    f'[auth]\ntokens_file = "{tmp_path / "tokens.json"}"\n')
    cfg = load_config(str(conf))
    if identity:                                # enrolled: submits send its fingerprint
        sec = Path(cfg.groups["pilot-v040"].registration_secret_file)
        sec.write_text("pilot-secret-0123456789abcdef0123456789")
        sec.chmod(0o600)
    return cfg, key


class Rec:
    """Recording fake SSH master: answers by matching the command text."""
    def __init__(self, answers=None, host="localhost", control_path="/tmp/x/llm-gateway-master.sock"):
        self.calls, self.answers = [], answers or []
        self.host, self.port, self.persist, self.config_file = host, 22, "30m", ""
        self.control_path = control_path

    async def exec_remote(self, argv, **kw):
        argv = list(argv)
        self.calls.append(argv)
        text = " ".join(argv)
        for pat, ans in self.answers:
            if re.search(pat, text):
                return ans(text) if callable(ans) else ans
        return 0, "", ""


def _reg(cfg, ssh=None, db_path=None):
    reg = WorkerRegistry(cfg=cfg, ssh=ssh or Rec())
    reg.usage_db = UsageDB(db_path) if db_path else None
    reg.pg = None
    return reg


class FakeMasters:
    """Stands in for _identity_master_for: one recording master per (account, group, key id),
    whose forced command answers `whoami` with exactly that identity (unless `bound` says
    the cluster binds the key to something else). `.calls` = every non-whoami command."""
    def __init__(self, answers=None, bound=None):
        self.answers, self.bound, self.masters, self.used = answers or [], bound, {}, []

    def __call__(self, account, key_path, group, key_id):
        ident_ = (account, group, key_id)
        if ident_ not in self.masters:
            who = self.bound or f"{account} {group} {key_id}"
            self.masters[ident_] = Rec([(r"^whoami$", (0, who + "\n", ""))] + self.answers)
        self.used.append(ident_)
        return self.masters[ident_]

    @property
    def calls(self):
        return [c for m in self.masters.values() for c in m.calls if c != ["whoami"]]


def _fake_identity_master(reg, answers=None, bound=None):
    fm = FakeMasters(answers, bound)
    reg._identity_master_for = fm
    return fm


# ===================================================================== CONFIG
def test_identity_group_parses_and_ssh_user_alone_stays_admin(tmp_path):
    cfg, key = _env(tmp_path)
    p = cfg.groups["pilot-v040"]
    assert p.uses_identity and p.ssh_user == "cluster-support" and p.ssh_key == key
    assert p.registration_secret_file == key + ".regsecret"
    assert cfg.identity_accounts() == ["cluster-support"] and list(cfg.identity_groups()) == ["pilot-v040"]
    assert cfg.groups["cs101"].uses_identity is False and cfg.groups["gateway-admin"].submit_mode == "admin"


@pytest.mark.parametrize("cluster,serving,why", [
    ('ssh_user = "svc-llmgw"\nssh_key = "{key}"\nsubmit_mode = "identity"\n', '', "gateway's own account"),
    ('ssh_user = "cluster-support"\nssh_key = "/nonexistent/key"\nsubmit_mode = "identity"\n', '', "must exist"),
    ('ssh_user = "cluster-support"\nssh_key = ""\nsubmit_mode = "identity"\n', '', "ssh_key is required"),
    ('ssh_user = "Bad User"\nssh_key = "{key}"\nsubmit_mode = "identity"\n', '', "not a valid account"),
    ('ssh_user = "cluster-support"\nssh_key = "{key}"\nsubmit_mode = "identity"\n', 'placement = "cohost"\n', "separate"),
    ('ssh_user = "cluster-support"\nssh_key = "{key}"\nsubmit_mode = "identity"\nhf_token_file = "/x"\n', '', "hf_token_file"),
    ('ssh_user = "cluster-support"\nssh_key = "{key}"\nsubmit_mode = "identiy"\n', '', "submit_mode must be"),
])
def test_identity_group_refusals(tmp_path, cluster, serving, why):
    cfg, key = _env(tmp_path, identity=False)
    f = tmp_path / "groups" / "bad.toml"
    f.write_text('[group]\nname = "bad"\npbs_project = "PBS_PROJECT"\nqueue = "SCHEDULER_QUEUE"\n'
                 f'[cluster]\n{cluster.format(key=key)}[serving]\nmodels = ["qwen3-4b"]\n{serving}')
    with pytest.raises(ValueError, match=why):
        _parse_group_toml(f, cfg)


@pytest.mark.parametrize("change,why", [
    (lambda c: setattr(c, "postgres_dsn", ""), "dsn is required"),
    (lambda c: setattr(c, "registry_mode", "off"), "registry_mode must be"),
    (lambda c: setattr(c, "registration_url", ""), "registration_url are required"),
    (lambda c: setattr(c, "worker_registration_secret_file", ""), "worker_registration_secret_file"),
])
def test_identity_groups_need_the_registry_setup_their_workers_depend_on(tmp_path, change, why):
    cfg, key = _env(tmp_path)
    change(cfg)
    with pytest.raises(ValueError, match=why):
        _parse_group_toml(tmp_path / "groups" / "pilot-v040.toml", cfg)


def test_model_overrides_are_refused_for_identity_groups(tmp_path):
    cfg, key = _env(tmp_path, identity=False)
    f = tmp_path / "groups" / "bad.toml"
    f.write_text('[group]\nname = "bad"\npbs_project = "PBS_PROJECT"\nqueue = "SCHEDULER_QUEUE"\n'
                 f'[cluster]\nssh_user = "cluster-support"\nssh_key = "{key}"\nsubmit_mode = "identity"\n'
                 '[serving]\nmodels = ["qwen3-4b"]\n[serving.model_overrides."qwen3-4b"]\nmax_model_len = 4096\n')
    with pytest.raises(ValueError, match="model_overrides"):
        _parse_group_toml(f, cfg)


def test_ssh_master_args_add_the_key_only_for_an_identity():
    admin = SSHMaster(user="svc-llmgw", host="h", control_path="/c.sock", persist="30m")
    assert admin._master_args() == ["ssh", "-MNf", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                                    "-o", "ControlMaster=auto", "-o", "ControlPath=/c.sock",
                                    "-o", "ControlPersist=30m", "-p", "22", "svc-llmgw@h"]   # v0.3.66 exactly
    idm = SSHMaster(user="cluster-support", host="h", control_path="/i.sock", persist="30m", identity_file="/k")
    a = idm._master_args()
    assert a[a.index("-i") + 1] == "/k" and "IdentitiesOnly=yes" in a and a[-1] == "cluster-support@h"


# ================================================================== UNCHANGED
V0366 = {
    "live": ["bash", "-lc", "source /etc/profile.d/pbs.sh 2>/dev/null; /opt/pbs/bin/qstat -u \"$(whoami)\" 2>/dev/null | "
                            "awk 'NR>3 && $10 ~ /^[RQHWBTSU]$/ {sub(/\\..*/, \"\", $1); print $1}'"],
    "inflight": ["bash", "-lc", "source /etc/profile.d/pbs.sh 2>/dev/null; ids=$(/opt/pbs/bin/qselect -u \"$(whoami)\" "
                                "2>/dev/null); if [ -z \"$ids\" ]; then echo '{}'; else /opt/pbs/bin/qstat -f -F json "
                                "$ids 2>/dev/null; fi"],
    "qdel": ["bash", "-lc", "source /etc/profile.d/pbs.sh 2>/dev/null; o=$(/opt/pbs/bin/qdel 91001 2>&1); r=$?; "
                            "printf '%s\\n__RC__=%s\\n' \"$o\" \"$r\""],
    "qdel_force": ["bash", "-lc", "source /etc/profile.d/pbs.sh 2>/dev/null; o=$(/opt/pbs/bin/qdel -W force 91001 2>&1); "
                                  "r=$?; printf '%s\\n__RC__=%s\\n' \"$o\" \"$r\""],
    "deadline_qdel": ["bash", "-lc", "source /etc/profile.d/pbs.sh 2>/dev/null; /opt/pbs/bin/qdel 91001 2>&1"],
}


def test_without_an_identity_group_every_changed_command_is_v0366(tmp_path):
    cfg, _ = _env(tmp_path, identity=False)
    cfg.postgres_dsn = ""
    assert cfg.identity_groups() == {}
    ssh = Rec([(r"qstat -u", (0, "", "")), (r"qselect -u", (0, "{}", "")), (r"qdel", (0, "\n__RC__=0\n", ""))])
    reg = _reg(cfg, ssh)
    assert reg._pbs_users_expr() == '"$(whoami)"'
    _run(reg._live_pbs_jobids())
    spec = SimpleNamespace(name="qwen3-4b", served_name="qwen3-4b", toml_path=tmp_path / "models" / "qwen3-4b.toml")
    _run(reg.find_inflight_job(spec, "gateway-admin"))
    _run(reg._qdel("91001")); _run(reg._qdel("91001", force=True))
    reg.pbs_job_status = AsyncMock(return_value={"state": "F"})
    _run(reg._cancel_queued_boot("91001", "qwen3-4b", 999.0))
    assert ssh.calls == [V0366["live"], V0366["inflight"], V0366["qdel"], V0366["qdel_force"], V0366["deadline_qdel"]]
    assert _run(reg._identity_for_job("91001")) is None and len(ssh.calls) == 5      # no extra cluster call
    reg.cfg.boot_start_deadline_seconds = 300
    ssh.calls.clear()
    _run(reg._sweep_queued_boots())
    assert "qselect -u svc-llmgw -s Q" in ssh.calls[0][2] and ",cluster-support" not in ssh.calls[0][2]


# ===================================================================== SUBMIT
def _pilot_spec(cfg):
    return cfg.models["qwen3-4b"]


def test_identity_submit_uses_the_forced_command_and_persists_before_returning(tmp_path):
    cfg, key = _env(tmp_path)
    reg = _reg(cfg, db_path=tmp_path / "usage.db")
    fm = _fake_identity_master(reg, [(r"^submit", (0, "[worker_submit] x\n91001.PBS_SERVER\n", ""))])
    jid = _run(reg._submit_identity(_pilot_spec(cfg), cfg.groups["pilot-v040"], pin="node12",
                                    split_flag=""))
    assert jid == "91001.PBS_SERVER" and reg.ssh.calls == []                 # never the admin master
    assert fm.used[0] == ("cluster-support", "pilot-v040", ident.key_id_for(key))
    argv = fm.calls[0]
    assert argv[:2] == ["submit", "qwen3-4b"] and argv[argv.index("--walltime") + 1] == "04:00:00"
    assert argv[argv.index("--hosts") + 1] == "node12" and argv[argv.index("--submitted-by") + 1] == "gateway-a"
    claim = argv[argv.index("--claim") + 1]
    assert ident.CLAIM_RE.match(claim) and claim.startswith("gateway-a-")
    # review of 97a2974, finding 3: the copy's fingerprint, never the secret; the key the
    # gateway will send is derived from exactly the copy the forced command accepted
    secret = Path(cfg.groups["pilot-v040"].registration_secret_file).read_text().strip()
    assert argv[argv.index("--secret-fp") + 1] == ident.secret_fingerprint(secret)
    assert secret not in " ".join(argv)
    assert reg._worker_keys["91001"] == ident.worker_key(secret, claim)
    row = reg.usage_db.get_job_identity("91001")
    assert row == {"jobid_short": "91001", "grp": "pilot-v040", "account": "cluster-support",
                   "key_id": ident.key_id_for(key), "claim_id": claim, "gateway_id": "gateway-a"}
    assert reg._identities["91001"].claim_id == claim and reg.identity_stats["submits"] == 1


def test_a_forced_command_bound_elsewhere_is_never_used(tmp_path):
    cfg, key = _env(tmp_path)
    reg = _reg(cfg, db_path=tmp_path / "usage.db")
    fm = _fake_identity_master(reg, [(r"^submit", (0, "91001.PBS_SERVER\n", ""))], bound="cluster-support other-group k1")
    with pytest.raises(RuntimeError, match="identity check failed"):
        _run(reg._submit_identity(_pilot_spec(cfg), cfg.groups["pilot-v040"], pin=None, split_flag=""))
    assert fm.calls == [] and reg.identity_stats["submit_failures"] == 1


def test_an_unrecorded_identity_job_is_cancelled_and_the_submit_fails(tmp_path):
    cfg, _ = _env(tmp_path)
    reg = _reg(cfg, db_path=tmp_path / "usage.db")
    reg.usage_db.record_job_identity = MagicMock(side_effect=OSError("disk full"))
    fm = _fake_identity_master(reg, [(r"^submit", (0, "91002.PBS_SERVER\n", "")), (r"^qdel", (0, "\n__RC__=0\n", ""))])
    with pytest.raises(RuntimeError, match="could not record its identity"):
        _run(reg._submit_identity(_pilot_spec(cfg), cfg.groups["pilot-v040"], pin=None, split_flag=""))
    assert fm.calls[-1] == ["qdel", "91002"]


def test_an_identity_submit_without_the_secret_never_reaches_the_cluster(tmp_path):
    cfg, _ = _env(tmp_path)
    Path(cfg.groups["pilot-v040"].registration_secret_file).unlink()
    reg = _reg(cfg, db_path=tmp_path / "usage.db")
    fm = _fake_identity_master(reg, [(r"^submit", (0, "91001.PBS_SERVER\n", ""))])
    with pytest.raises(RuntimeError, match="registration secret unreadable.*keys enroll --group pilot-v040"):
        _run(reg._submit_identity(_pilot_spec(cfg), cfg.groups["pilot-v040"], pin=None, split_flag=""))
    assert fm.masters == {} and reg.identity_stats["submit_failures"] == 1


def test_the_gateway_and_the_forced_command_fingerprint_alike():
    import importlib.machinery, importlib.util
    path = Path(__file__).resolve().parents[2] / "scripts" / "cluster" / "llmgw-submit-shell"
    loader = importlib.machinery.SourceFileLoader("llmgw_submit_shell", str(path))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(mod)
    for secret in ("a" * 43, "pilot-secret-0123456789abcdef0123456789"):
        assert mod._fingerprint(secret) == ident.secret_fingerprint(secret)
        assert ident.secret_fingerprint(secret) != ident.worker_key(secret, "fingerprint")[:16]


@pytest.mark.parametrize("answer,why", [((1, "", "refused: model"), "failed"), ((0, "no id here\n", ""), "no jobid")])
def test_identity_submit_failures_record_nothing(tmp_path, answer, why):
    cfg, _ = _env(tmp_path)
    reg = _reg(cfg, db_path=tmp_path / "usage.db")
    _fake_identity_master(reg, [(r"^submit", answer)])
    with pytest.raises(RuntimeError, match=why):
        _run(reg._submit_identity(_pilot_spec(cfg), cfg.groups["pilot-v040"], pin=None, split_flag=""))
    assert reg._identities == {} and reg.identity_stats["submit_failures"] == 1


def test_submit_inner_routes_an_identity_group_to_its_own_master(tmp_path):
    cfg, _ = _env(tmp_path)
    reg = _reg(cfg, db_path=tmp_path / "usage.db")
    reg._admission_check = AsyncMock(return_value={"decision": "allowed", "facts": {}})
    reg._pick_pinned_host = AsyncMock(return_value=None)
    fm = _fake_identity_master(reg, [(r"^submit", (0, "91003.PBS_SERVER\n", ""))])
    assert _run(reg._submit_inner(_pilot_spec(cfg), cfg.groups["pilot-v040"])) == "91003.PBS_SERVER"
    assert [c[0] for c in fm.calls] == ["submit"]
    assert not any("worker_submit.sh" in " ".join(c) for c in reg.ssh.calls)


# ===================================================================== CANCEL
def _submitted(tmp_path, jid="91001", registry_mode="enforce"):
    cfg, key = _env(tmp_path, registry_mode=registry_mode)
    cfg.postgres_dsn = ""                      # these tests read SQLite / PBS, never a database
    sec = Path(cfg.groups["pilot-v040"].registration_secret_file)   # enrolled (the worker key derives from it)
    sec.write_text("pilot-secret-0123456789abcdef0123456789")
    sec.chmod(0o600)
    reg = _reg(cfg, db_path=tmp_path / "usage.db")
    rec = ident.IdentityRecord(jobid_short=jid, group="pilot-v040", account="cluster-support",
                               key_id=ident.key_id_for(key), claim_id="gateway-a-abc", gateway_id="gateway-a")
    reg.usage_db.record_job_identity(jobid_short=jid, group=rec.group, account=rec.account, key_id=rec.key_id,
                                     claim_id=rec.claim_id, gateway_id="gateway-a")
    return cfg, key, reg, rec


def test_qdel_and_force_run_through_the_submit_identity(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    fm = _fake_identity_master(reg, [(r"^qdel", (0, "\n__RC__=0\n", ""))])
    assert _run(reg._qdel("91001")) == (0, "")
    assert _run(reg._qdel("91001", force=True)) == (0, "")
    assert fm.calls == [["qdel", "91001"], ["qdel", "--force", "91001"]] and reg.ssh.calls == []


def test_queued_deadline_and_stop_use_the_identity(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    fm = _fake_identity_master(reg, [(r"^qdel", (0, "\n__RC__=0\n", ""))])
    reg.pbs_job_status = AsyncMock(return_value={"state": "F"})
    ok, _ = _run(reg._cancel_queued_boot("91001", "qwen3-4b", 999.0))
    assert ok and fm.calls == [["qdel", "91001"]]
    reg.refresh = AsyncMock(return_value={})
    reg._pbs_job_state = AsyncMock(side_effect=["R", "F"])
    reg.ssh.answers = [(r"rm -f", (0, "", ""))]
    with patch("asyncio.sleep", AsyncMock()):
        res = _run(reg.stop_worker("91001"))
    assert res["stopped"] is True and fm.calls[-1] == ["qdel", "91001"]
    assert not any("qdel" in " ".join(c) for c in reg.ssh.calls)        # the admin master never qdels it


def test_a_job_whose_key_is_no_longer_configured_is_never_cancelled_as_anyone_else(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    other = _keypair(tmp_path / "keys2", "pilot-v040")                  # config now names ANOTHER key only
    cfg.groups["pilot-v040"] = dataclasses.replace(cfg.groups["pilot-v040"], ssh_key=other)
    fm = _fake_identity_master(reg)
    rc, msg = _run(reg._qdel("91001"))
    assert rc is None and "no key with id" in msg and "refusing to act as any other identity" in msg
    assert fm.calls == [] and reg.ssh.calls == [] and reg.identity_stats["cancel_failures"] == 1


def test_a_job_is_cancelled_as_the_account_it_was_submitted_as_after_a_config_change(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    # the group is re-pointed at another account (same key): the job still belongs to cluster-support
    cfg.groups["pilot-v040"] = dataclasses.replace(cfg.groups["pilot-v040"], ssh_user="otheracct")
    fm = _fake_identity_master(reg, [(r"^qdel", (0, "\n__RC__=0\n", ""))])
    assert _run(reg._qdel("91001")) == (0, "")
    assert fm.used == [("cluster-support", "pilot-v040", rec.key_id)] and fm.calls == [["qdel", "91001"]]
    # ...and only if the cluster still binds that key to that account and group
    reg2 = _reg(cfg, db_path=tmp_path / "usage.db")
    fm2 = _fake_identity_master(reg2, [(r"^qdel", (0, "\n__RC__=0\n", ""))], bound="otheracct pilot-v040 k1")
    rc, msg = _run(reg2._qdel("91001"))
    assert rc is None and "identity check failed" in msg and fm2.calls == []


def test_turning_the_group_off_keeps_its_jobs_identities_and_gate(tmp_path):
    """Review finding 3: the stored identity, not the current submit_mode, decides."""
    cfg, key, reg, rec = _submitted(tmp_path)
    cfg.groups["pilot-v040"] = dataclasses.replace(cfg.groups["pilot-v040"], submit_mode="admin")
    assert cfg.identity_groups() == {}
    assert _run(reg._identity_for_job("91001")) == rec
    fm = _fake_identity_master(reg, [(r"^qdel", (0, "\n__RC__=0\n", ""))])
    assert _run(reg._qdel("91001")) == (0, "")
    assert fm.calls == [["qdel", "91001"]] and not any("qdel" in " ".join(c) for c in reg.ssh.calls)
    # its registered worker (an "id-" row) is still gated
    w = dataclasses.replace(_ready(), reg_file=ident.registration_key("pilot-v040", "91001", "qwen3-4b"))
    reg.refresh = AsyncMock(return_value={"91001__qwen3-4b": w})
    reg._pbs_job_raw = AsyncMock(return_value=None)
    assert _run(reg.find_candidates("qwen3-4b", "pilot-v040")) == []
    # and the account stays in the job queries while the group still names it
    assert "cluster-support" in reg._pbs_users_expr()


def test_identity_lookup_order_memory_sqlite_postgres_pbs(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    assert _run(reg._identity_for_job("91001")) == rec                  # SQLite (then cached)
    assert reg._identities["91001"] == rec
    # a promoted standby: nothing local, the row is in Postgres
    reg2 = _reg(cfg, db_path=tmp_path / "standby.db")
    reg2.cfg.postgres_dsn = "postgresql://x@127.0.0.1:1/x"
    row = {"jobid_short": "91001", "grp": "pilot-v040", "account": "cluster-support", "key_id": rec.key_id,
           "claim_id": "gateway-a-abc", "gateway_id": "gateway-a"}
    with patch("llm_gateway.db.identity.read_job_identity", AsyncMock(return_value=row)):
        assert _run(reg2._identity_for_job("91001")) == rec
    # Postgres down: the job's own PBS record carries owner + markers
    reg3 = _reg(cfg, db_path=tmp_path / "s3.db")
    reg3.cfg.postgres_dsn = ""
    vl = {"LLMGW_GROUP": "pilot-v040", "LLMGW_KEY_ID": rec.key_id, "LLMGW_CLAIM": "gateway-a-abc"}
    reg3._pbs_job_raw = AsyncMock(return_value={"Job_Owner": "cluster-support@HEAD_NODE", "Variable_List": vl})
    got = _run(reg3._identity_for_job("91001"))
    assert (got.account, got.group, got.key_id, got.claim_id) == ("cluster-support", "pilot-v040", rec.key_id, "gateway-a-abc")
    # an admin job: None (today's path)
    reg3._identities.clear()
    reg3._pbs_job_raw = AsyncMock(return_value={"Job_Owner": "svc-llmgw@HEAD_NODE", "Variable_List": {}})
    assert _run(reg3._identity_for_job("91001")) is None
    # unanswerable: an error, never a guess -> qdel did not run
    reg3._pbs_job_raw = AsyncMock(return_value=None)
    with pytest.raises(RuntimeError, match="cannot determine"):
        _run(reg3._identity_for_job("91001"))
    rc, msg = _run(reg3._qdel("91001"))
    assert rc is None and "cannot determine" in msg


def test_a_stalled_identity_read_is_bounded_and_falls_back_to_pbs(tmp_path, monkeypatch):
    """Review finding 6."""
    import llm_gateway.db.identity as dbi

    class Stall:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def execute(self, *a, **kw):
            await asyncio.Event().wait()

    connect = AsyncMock(return_value=Stall())
    monkeypatch.setattr(dbi, "READ_TIMEOUT", 0.2)
    with patch("psycopg.AsyncConnection.connect", connect):
        with pytest.raises(dbi.IdentityReadError, match="timed out"):     # bounded here, so a regression
            _run(asyncio.wait_for(dbi.read_job_identity("postgresql://x@127.0.0.1:1/x", "91001"), 5))
        assert "statement_timeout=" in connect.call_args.kwargs["options"]
        cfg, key, reg, rec = _submitted(tmp_path)
        reg2 = _reg(cfg, db_path=tmp_path / "s.db")
        reg2.cfg.postgres_dsn = "postgresql://x@127.0.0.1:1/x"
        vl = {"LLMGW_GROUP": "pilot-v040", "LLMGW_KEY_ID": rec.key_id, "LLMGW_CLAIM": "gateway-a-abc"}
        reg2._pbs_job_raw = AsyncMock(return_value={"Job_Owner": "cluster-support@HEAD_NODE", "Variable_List": vl})
        assert _run(reg2._identity_for_job("91001")).account == "cluster-support"


def test_one_control_socket_per_identity(tmp_path):
    """Review finding 4: host, port, account, group and key id all select the socket."""
    cfg, key = _env(tmp_path)
    reg = _reg(cfg)
    g = cfg.groups["pilot-v040"]
    kid = ident.key_id_for(key)
    a = reg._identity_master_for("cluster-support", key, "pilot-v040", kid)
    assert reg._identity_master_for("cluster-support", key, "pilot-v040", kid) is a
    others = [reg._identity_master_for("newaccount", key, "pilot-v040", kid),
              reg._identity_master_for("cluster-support", "/new/key", "pilot-v040", "k" + "1" * 16),
              reg._identity_master_for("cluster-support", key, "other-group", kid)]
    paths = {a.control_path, *(m.control_path for m in others)}
    assert len(paths) == 4 and all(Path(p).parent == Path(reg.ssh.control_path).parent for p in paths)
    assert (a.user, a.identity_file) == ("cluster-support", key) and reg._identity_master(g).control_path == a.control_path


# ==================================================================== QUERIES
def test_job_queries_include_the_identity_accounts(tmp_path):
    cfg, _ = _env(tmp_path)
    ssh = Rec([(r"qstat -u", (0, "", "")), (r"qselect -u", (0, "{}", ""))])
    reg = _reg(cfg, ssh)
    _run(reg._live_pbs_jobids())
    spec = _pilot_spec(cfg)
    _run(reg.find_inflight_job(spec, "pilot-v040"))
    reg.cfg.boot_start_deadline_seconds = 300
    _run(reg._sweep_queued_boots())
    texts = [c[2] for c in ssh.calls]
    assert '-u "$(whoami)",cluster-support 2>' in texts[0] and '-u "$(whoami)",cluster-support 2>' in texts[1]
    assert "qselect -u svc-llmgw,cluster-support -s Q" in texts[2]


# ==================================================================== ROUTING
def _ready(group="pilot-v040", jid="91001.PBS_SERVER", host="10.0.0.9", port=30001):
    return WorkerInfo(jobid=jid, model="qwen3-4b", served_model_name="qwen3-4b", host=host, port=port,
                      state="ready", started_at="2026-10-17T10:00:00+08:00", last_activity=None,
                      idle_timeout_minutes=30, group=group,
                      reg_file=ident.registration_key(group, jid.split(".")[0], "qwen3-4b"))


CK = ident.registration_key("pilot-v040", "91001", "qwen3-4b")     # confirmation key of _ready()


def _pbs_job(rec, **over):
    j = {"Job_Owner": "cluster-support@HEAD_NODE", "job_state": "R", "exec_host": "node12/0*12",
         "Variable_List": {"LLMGW_GROUP": "pilot-v040", "LLMGW_KEY_ID": rec.key_id, "LLMGW_CLAIM": rec.claim_id,
                           "MODEL_TOML": "/usr/local/llm-gateway/models/qwen3-4b.toml"}}
    vl = over.pop("vl", {})
    j.update(over)
    j["Variable_List"] = {**j["Variable_List"], **vl}
    return j


def _with_getent(reg, answer="10.0.0.9      STREAM node12\n10.0.0.9      DGRAM\n", probe=None):
    reg.ssh.answers = [(r"getent ahostsv4", (0, answer, ""))]
    # the no-credential listener check runs for real in test_v040_worker_key.py; here it
    # answers as configured
    reg._probe_worker_enforces_key = AsyncMock(return_value=probe)


async def _candidates_after_confirm(reg, group="pilot-v040"):
    first = await reg.find_candidates("qwen3-4b", group)
    await asyncio.gather(*[t for t in reg._identity_tasks.values()])
    second = await reg.find_candidates("qwen3-4b", group)
    return first, second


def test_an_identity_worker_routes_only_after_pbs_confirms_it(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    reg.refresh = AsyncMock(return_value={"91001__qwen3-4b": _ready()})
    reg._pbs_job_raw = AsyncMock(return_value=_pbs_job(rec))
    _with_getent(reg)
    first, second = _run(_candidates_after_confirm(reg))
    assert first == [] and [w.jobid for w in second] == ["91001.PBS_SERVER"]   # strict: no cold-boot fallback
    assert reg.identity_stats["confirmed"] == 1


@pytest.mark.parametrize("over,why", [
    ({"Job_Owner": "svc-llmgw@HEAD_NODE"}, "owner"),
    ({"vl": {"LLMGW_GROUP": "gateway-admin"}}, "LLMGW_GROUP"),
    ({"vl": {"LLMGW_CLAIM": "someone-elses"}}, "claim id"),
    ({"vl": {"LLMGW_KEY_ID": "k0000000000000000"}}, "key id"),
    ({"job_state": "F"}, "not running"),                                   # review finding 2
    ({"job_state": "Q"}, "not running"),
    ({"vl": {"MODEL_TOML": "/usr/local/llm-gateway/models/glm-5.2.toml"}}, "not submitted for"),
    ({"exec_host": "node01/0*12"}, "is not where the job runs"),
    ({"exec_host": ""}, "no execution host"),
])
def test_a_mismatched_identity_worker_is_never_routed(tmp_path, over, why):
    cfg, key, reg, rec = _submitted(tmp_path)
    reg.refresh = AsyncMock(return_value={"91001__qwen3-4b": _ready()})
    reg._pbs_job_raw = AsyncMock(return_value=_pbs_job(rec, **over))
    _with_getent(reg, "10.0.0.1      STREAM node01\n" if "node01/" in str(over) else
                 "10.0.0.9      STREAM node12\n")
    first, second = _run(_candidates_after_confirm(reg))
    assert first == [] and second == [] and why in reg._identity_confirm[CK]["why"]
    assert reg.identity_stats["rejected"] == 1


def test_a_listener_that_does_not_enforce_the_worker_key_is_never_routed(tmp_path):
    """Review of 725fbdc, finding 2: PBS facts all match, but the server on the registered
    port is not this job's (it answers without the key) -- e.g. another tenant on the node."""
    cfg, key, reg, rec = _submitted(tmp_path)
    reg.refresh = AsyncMock(return_value={"91001__qwen3-4b": _ready(port=39999)})
    reg._pbs_job_raw = AsyncMock(return_value=_pbs_job(rec))
    _with_getent(reg, probe="10.0.0.9:39999 answered 200 without a key (expected 401)")
    first, second = _run(_candidates_after_confirm(reg))
    assert first == [] and second == []
    assert "without a key" in reg._identity_confirm[CK]["why"]
    reg._probe_worker_enforces_key.assert_awaited_once()
    (w,) = reg._probe_worker_enforces_key.await_args.args              # no key is ever passed to it
    assert w.port == 39999


def test_a_changed_registration_needs_a_fresh_confirmation(tmp_path):
    """Review finding 2: confirmation is bound to the endpoint it checked."""
    cfg, key, reg, rec = _submitted(tmp_path)
    reg.refresh = AsyncMock(return_value={"91001__qwen3-4b": _ready()})
    reg._pbs_job_raw = AsyncMock(return_value=_pbs_job(rec))
    _with_getent(reg)
    first, second = _run(_candidates_after_confirm(reg))
    assert [w.jobid for w in second] == ["91001.PBS_SERVER"]
    asked = reg._pbs_job_raw.await_count
    moved = _ready(host="192.0.2.99", port=12345)                    # re-registered elsewhere
    reg.refresh = AsyncMock(return_value={"91001__qwen3-4b": moved})
    first, second = _run(_candidates_after_confirm(reg))
    assert first == [] and second == [] and reg._pbs_job_raw.await_count > asked
    assert "is not where the job runs" in reg._identity_confirm[CK]["why"]


def test_a_replacement_successor_counts_as_ready_only_once_confirmed(tmp_path):
    cfg, key, reg, rec = _submitted(tmp_path)
    reg.refresh = AsyncMock(return_value={"91001__qwen3-4b": _ready()})
    reg._pbs_job_raw = AsyncMock(return_value=_pbs_job(rec))
    _with_getent(reg)

    async def go():
        first = await reg._successor_ready(["qwen3-4b"], "91001")
        await asyncio.gather(*reg._identity_tasks.values())
        return first, await reg._successor_ready(["qwen3-4b"], "91001")
    first, second = _run(go())
    assert first == {} and list(second) == ["qwen3-4b"]


def test_a_registered_worker_without_a_submit_record_is_never_routed(tmp_path):
    cfg, _ = _env(tmp_path)
    cfg.postgres_dsn = ""
    reg = _reg(cfg, db_path=tmp_path / "usage.db")
    reg.refresh = AsyncMock(return_value={"91009__qwen3-4b": _ready(jid="91009.PBS_SERVER")})
    reg._pbs_job_raw = AsyncMock(return_value={"Job_Owner": "cluster-support@HEAD_NODE", "job_state": "R",
                                               "Variable_List": {"LLMGW_GROUP": "pilot-v040"}})
    first, second = _run(_candidates_after_confirm(reg))       # e.g. the owner's hand-run L1 job
    assert first == second == []


def test_admin_group_workers_are_not_gated(tmp_path):
    cfg, _ = _env(tmp_path)
    reg = _reg(cfg)
    w = dataclasses.replace(_ready(group="gateway-admin", jid="5.PBS_SERVER"), reg_file="5.json")
    reg.refresh = AsyncMock(return_value={"5__qwen3-4b": w})
    assert [x.jobid for x in _run(reg.find_candidates("qwen3-4b", "gateway-admin"))] == ["5.PBS_SERVER"]
    assert reg._identity_tasks == {}


def test_identity_workers_are_routed_from_postgres_in_shadow_mode(tmp_path):
    """Review finding 5: they exist only in Postgres; shadow mode used to drop them."""
    cfg, key = _env(tmp_path, registry_mode="shadow")
    reg = _reg(cfg, Rec([(r"find ", (0, "", ""))]))
    reg.pg = MagicMock()                                       # Postgres configured (registry_mode needs it)
    admin_db_only = dataclasses.replace(_ready(group="gateway-admin", jid="7.PBS_SERVER"), reg_file="7.json")
    reg._registry_from_db = AsyncMock(return_value={"91001__qwen3-4b": _ready(), "7__qwen3-4b": admin_db_only})
    reg._gc_forwards_locked = AsyncMock()
    reg._compare_registries = MagicMock()
    reg._is_confirmed = lambda w: True                          # (confirmed; the gate is tested below)
    cache = _run(reg.refresh(force=True))
    assert list(cache) == ["91001__qwen3-4b"]                   # identity row in; admin DB-only row still shadow
    compared = reg._compare_registries.call_args.args[1]
    assert list(compared) == ["7__qwen3-4b"]                    # the compare never counts identity rows


# ===================================================================== REAPER
@pytest.mark.parametrize("group_mode", ["identity", "admin"])
def test_reaper_deletes_a_stale_identity_workers_db_row_not_a_weka_file(tmp_path, group_mode):
    cfg, _ = _env(tmp_path)
    if group_mode == "admin":                                   # turned off: the "id-" row still decides
        cfg.groups["pilot-v040"] = dataclasses.replace(cfg.groups["pilot-v040"], submit_mode="admin")
    ssh = Rec([(r"qstat -u", (0, "12345\n", ""))])
    reg = _reg(cfg, ssh)
    old = dataclasses.replace(_ready(), started_at="2026-01-01T00:00:00+08:00")
    reg.refresh = AsyncMock(return_value={"91001__qwen3-4b": old})
    reg.pg = MagicMock()
    reg._finalize_worker_exit = AsyncMock()
    assert _run(reg._reap_stale_registry()) == 1
    reg.pg.delete_worker.assert_called_once_with(old.reg_file)
    assert not any("rm -f" in " ".join(c) for c in ssh.calls)


# =================================================================== REGISTER
@pytest.fixture
def reg_client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from llm_gateway.main import build_app
    import llm_gateway.usage as usage_mod
    orig = usage_mod.UsageDB.__init__
    # NEVER the real ~/.config/llm-gateway/usage.db (the standby's live ledger)
    monkeypatch.setattr(usage_mod.UsageDB, "__init__", lambda self, path: orig(self, tmp_path / "app-usage.db"))
    cfg, key = _env(tmp_path)
    cfg.ssh_master_path = str(tmp_path / "ssh-test.sock")
    gsec = Path(key + ".regsecret"); gsec.write_text("pilot-secret-0123456789abcdef0123456789"); gsec.chmod(0o600)
    app = build_app(cfg)
    with TestClient(app) as c:
        c.app.state.pg = SimpleNamespace(enabled=True, upsert_worker=MagicMock(), status=lambda: {})
        yield c


PILOT = "pilot-secret-0123456789abcdef0123456789"
GLOBAL = "global-secret-0123456789abcdef012345"


def _rec(group, **over):
    d = {"jobid": "91001.PBS_SERVER", "model": "qwen3-4b", "served_model_name": "qwen3-4b", "host": "10.0.0.9",
         "port": 30001, "state": "ready", "group": group, "reg_file": "91001.json"}
    d.update(over)
    return d


def _post(c, secret, group, **over):
    return c.post("/v1/workers/register", json=_rec(group, **over), headers={"Authorization": f"Bearer {secret}"})


def test_registration_is_bound_to_the_group_of_the_secret(reg_client):
    c = reg_client
    assert _post(c, PILOT, "pilot-v040").status_code == 200
    assert _post(c, PILOT, "gateway-admin").status_code == 403
    assert _post(c, GLOBAL, "pilot-v040").status_code == 403
    assert _post(c, GLOBAL, "gateway-admin").status_code == 200
    assert _post(c, "nope", "gateway-admin").status_code == 401
    rows = [call.args[0] for call in c.app.state.pg.upsert_worker.call_args_list]
    assert [(w.group, w.reg_file) for w in rows] == [("pilot-v040", "id-pilot-v040-91001__qwen3-4b.json"),
                                                     ("gateway-admin", "91001.json")]


def test_a_group_secret_cannot_choose_its_registry_key(reg_client):
    """Review finding 1: the worker's reg_file is ignored for a group-bound registration."""
    c = reg_client
    assert _post(c, PILOT, "pilot-v040", reg_file="84112.json").status_code == 200       # another tenant's key
    w = c.app.state.pg.upsert_worker.call_args.args[0]
    assert w.reg_file == "id-pilot-v040-91001__qwen3-4b.json" and w.group == "pilot-v040"
    assert _post(c, PILOT, "pilot-v040", jobid="../84112").status_code == 400
    assert _post(c, PILOT, "pilot-v040", served_model_name="glm-5.2").status_code == 403
    assert _post(c, GLOBAL, "gateway-admin", reg_file="id-pilot-v040-91001__qwen3-4b.json").status_code == 403
    assert c.app.state.pg.upsert_worker.call_count == 1


# ================================================================ FINGERPRINT
def test_the_forced_command_is_part_of_the_runtime_fingerprint():
    """Review finding 7."""
    from llm_gateway.fingerprint import runtime_paths, _under
    repo = Path(__file__).resolve().parents[2]
    assert _under("scripts/cluster/llmgw-submit-shell", runtime_paths(repo))


# ============================================================ REVIEW 725fbdc
def test_an_unconfirmed_registration_never_enters_the_registry(tmp_path):
    """Finding 1: a registration naming another tenant's job decides nothing. Same job and
    model as an admin worker: dropped at the merge (the admin worker stays). Any other
    model: it waits OUTSIDE the operational registry, PBS rejects it, it never enters."""
    for mode in ("enforce", "shadow"):
        (tmp_path / mode).mkdir()
        cfg, key, reg, rec = _submitted(tmp_path / mode, registry_mode=mode)
        reg.cfg.postgres_dsn = "postgresql://llmgw@127.0.0.1:1/none"   # the DB registry is on (refused port)
        reg.pg = MagicMock()
        assert reg.registry_mode == mode
        admin = dataclasses.replace(_ready(group="gateway-admin", jid="84112.PBS_SERVER"), reg_file="84112.json")
        forged_same = _ready(jid="84112.PBS_SERVER")                          # id- row, same job + model
        forged_other = dataclasses.replace(_ready(jid="84112.PBS_SERVER"), served_model_name="glm-5.2",
                                           reg_file=ident.registration_key("pilot-v040", "84112", "glm-5.2"))
        reg.ssh = Rec([(r"find ", (0, "chunk", ""))])
        reg._parse_registry_chunks = MagicMock(return_value=({"84112__qwen3-4b": admin}, []))
        reg._registry_from_db = AsyncMock(return_value={f"id:{forged_same.reg_file}": forged_same,
                                                        f"id:{forged_other.reg_file}": forged_other})
        reg._gc_forwards_locked = AsyncMock()
        reg._pbs_job_raw = AsyncMock(return_value={"Job_Owner": "svc-llmgw@HEAD_NODE", "job_state": "R",
                                                   "Variable_List": {"WORKER_GROUP": "gateway-admin"}})

        async def go():
            c = await reg.refresh(force=True)
            await asyncio.gather(*reg._identity_tasks.values())
            return c, await reg.refresh(force=True)
        first, second = _run(go())
        for c in (first, second):
            assert set(c) == {"84112__qwen3-4b"}, (mode, c)
            assert (c["84112__qwen3-4b"].group, c["84112__qwen3-4b"].reg_file) == ("gateway-admin", "84112.json")
        assert f"id:{forged_same.reg_file}" in reg._identity_pending, mode      # never admitted
        assert f"id:{forged_other.reg_file}" in reg._identity_pending, mode
        assert reg._identity_confirm[forged_other.reg_file]["ok"] is False, mode


def test_the_row_reader_never_lets_a_group_bound_row_win_a_key_collision():
    from llm_gateway.workers import WorkerRegistry
    base = {"jobid": "84112.PBS_SERVER", "model": "qwen3-4b", "served_model_name": "qwen3-4b", "host": "h",
            "port": 1, "state": "ready", "grp": "gateway-admin", "reg_file": "84112.json"}
    forged = dict(base, grp="pilot-v040", reg_file="id-pilot-v040-84112__qwen3-4b.json")
    for rows in ([base, forged], [forged, base]):
        c = WorkerRegistry._cache_from_rows(rows)
        assert (c["84112__qwen3-4b"].group, c["84112__qwen3-4b"].reg_file) == ("gateway-admin", "84112.json")
        assert c["id:id-pilot-v040-84112__qwen3-4b.json"].group == "pilot-v040"     # its own key, never the admin's


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
def test_an_unreadable_database_keeps_identity_workers_and_deletes_nothing(tmp_path, mode):
    """Finding 3: a failed read is not evidence the workers are gone."""
    cfg, key = _env(tmp_path, registry_mode=mode)
    reg = _reg(cfg, Rec([(r"find ", (0, "", ""))]))
    reg.pg = MagicMock()
    w = _ready()
    reg._cache = {"91001__qwen3-4b": w}
    reg._is_confirmed = lambda x: True
    reg._registry_from_db = AsyncMock(return_value=None)
    reg._gc_forwards_locked = AsyncMock()
    assert list(_run(reg.refresh(force=True))) == ["91001__qwen3-4b"]
    reg.pg.delete_worker.assert_not_called()
    assert any(i["kind"] == "identity_last_known" for i in reg._refresh_outcome.get("issues", []))
    # and a later successful read that lacks the row lets it go without a mirror delete
    reg._registry_from_db = AsyncMock(return_value={})
    _run(reg.refresh(force=True))
    reg.pg.delete_worker.assert_not_called()


def test_stop_by_a_group_owner_needs_pbs_to_confirm_ownership(reg_client):
    """Finding 1 (authorization): with identities involved PBS decides, not the registry."""
    c = reg_client
    cfg = c.app.state.cfg
    token, _ = cfg.token_store.issue("synthetic-owner", group="pilot-v040", role="owner")
    hdr = {"Authorization": "Bearer " + token}
    reg = c.app.state.registry
    admin = dataclasses.replace(_ready(group="gateway-admin", jid="84112.PBS_SERVER"), reg_file="84112.json")
    mine = _ready(jid="91001.PBS_SERVER")
    reg.refresh = AsyncMock(return_value={"84112__qwen3-4b": admin, "91001__qwen3-4b": mine})
    reg.stop_worker = AsyncMock(return_value={"stopped": True})
    reg._pbs_job_raw = AsyncMock(return_value={"Job_Owner": "svc-llmgw@HEAD_NODE", "job_state": "R",
                                               "Variable_List": {"WORKER_GROUP": "gateway-admin"}})
    assert c.delete("/v1/workers/84112", headers=hdr).status_code == 403          # another group's job
    # its own registered worker, but PBS says the job is an admin job: refused
    assert c.delete("/v1/workers/91001", headers=hdr).status_code == 403
    rec = ident.IdentityRecord(jobid_short="91001", group="pilot-v040", account="cluster-support", key_id="k1",
                               claim_id="c1")
    reg._identities["91001"] = rec
    reg._pbs_job_raw = AsyncMock(return_value={"Job_Owner": "cluster-support@HEAD_NODE", "job_state": "R",
                                               "Variable_List": {"LLMGW_GROUP": "pilot-v040"}})
    assert c.delete("/v1/workers/91001", headers=hdr).status_code == 200          # PBS agrees
    reg.stop_worker.assert_awaited_once_with("91001")


def test_a_switched_off_group_keeps_registering_its_running_workers(reg_client):
    """Finding 4."""
    c = reg_client
    assert _post(c, PILOT, "pilot-v040").status_code == 200
    cfg = c.app.state.cfg
    cfg.groups["pilot-v040"] = dataclasses.replace(cfg.groups["pilot-v040"], submit_mode="admin")
    assert _post(c, PILOT, "pilot-v040").status_code == 200
    w = c.app.state.pg.upsert_worker.call_args.args[0]
    assert w.reg_file == "id-pilot-v040-91001__qwen3-4b.json" and w.group == "pilot-v040"
    assert _post(c, PILOT, "gateway-admin").status_code == 403                       # still bound to its group


@pytest.mark.parametrize("model_toml,why", [
    ('[model]\nname = "img"\n[backend]\nname = "comfyui"\n[pbs]\nnodes = 1\n[gateway]\nserved_model_name = "img"\n',
     "single-node SGLang text models only"),
    ('[model]\nname = "big"\n[backend]\nname = "sglang"\n[pbs]\nnodes = 2\n[gateway]\nserved_model_name = "big"\n',
     "single-node models only"),
])
def test_identity_groups_serve_single_node_sglang_models_only(tmp_path, model_toml, why):
    cfg, key = _env(tmp_path)
    name = re.search(r'served_model_name = "(\w+)"', model_toml).group(1)
    (tmp_path / "models" / f"{name}.toml").write_text(model_toml)
    cfg.load_models()
    f = tmp_path / "groups" / "pilot-v040.toml"
    f.write_text(f.read_text().replace('models = ["qwen3-4b"]', f'models = ["qwen3-4b", "{name}"]'))
    with pytest.raises(ValueError, match=why):
        _parse_group_toml(f, cfg)


# ============================================================ REVIEW f2cc64f
def test_another_tenants_registration_cannot_hide_a_confirmed_worker(tmp_path):
    """Finding 4: rows are keyed by their own registration until verified, and confirmation
    state belongs to a registration -- a rejected forgery changes nothing for the victim."""
    cfg, key, reg, rec = _submitted(tmp_path)
    cfg.groups["second-tenant"] = dataclasses.replace(cfg.groups["pilot-v040"], name="second-tenant",
                                                      ssh_user="secondaccount")
    reg.cfg.postgres_dsn = "postgresql://llmgw@127.0.0.1:1/none"
    reg.pg = MagicMock()
    good = _ready()
    bad = dataclasses.replace(good, group="second-tenant",
                              reg_file=ident.registration_key("second-tenant", "91001", "qwen3-4b"))
    reg._identity_confirm[good.reg_file] = {"ok": True, "endpoint": reg._endpoint(good), "at": 0}
    reg.ssh = Rec([(r"find ", (0, "", ""))])
    reg._gc_forwards_locked = AsyncMock()
    reg._pbs_job_raw = AsyncMock(return_value=_pbs_job(rec))
    reg._registry_from_db = AsyncMock(return_value={f"id:{good.reg_file}": good, f"id:{bad.reg_file}": bad})

    async def go():
        first = await reg.refresh(force=True)
        await asyncio.gather(*reg._identity_tasks.values())
        return first, await reg.refresh(force=True)
    for c in _run(go()):
        assert list(c) == ["91001__qwen3-4b"] and c["91001__qwen3-4b"].group == "pilot-v040"
    assert reg._identity_confirm[good.reg_file]["ok"] is True                     # untouched
    assert reg._identity_confirm[bad.reg_file]["ok"] is False                     # its own state
    assert f"id:{bad.reg_file}" in reg._identity_pending


def test_preflight_and_admission_see_an_unconfirmed_registration_alike(tmp_path):
    """Finding 5: one side-effect-free view; an unverified row makes its model UNKNOWN in
    both, and the read-only preflight schedules nothing and counts nothing."""
    cfg, key, reg, rec = _submitted(tmp_path)
    reg.cfg.postgres_dsn = "postgresql://llmgw@127.0.0.1:1/none"
    reg.pg = MagicMock()
    pend = _ready(jid="99999.PBS_SERVER")
    row = dataclasses.asdict(pend)
    row["grp"] = row.pop("group")
    reg.ssh = Rec([(r"find ", (0, "", ""))])
    reg._gc_forwards_locked = AsyncMock()
    reg._pbs_job_raw = AsyncMock(return_value=None)
    stats_before = dict(reg.identity_stats)

    async def go():
        with patch("llm_gateway.db.registry.read_self_registered", AsyncMock(return_value=[row])):
            ro_workers, ro_src = await reg.registry_view(read_only=True)
            tasks_after_ro = dict(reg._identity_tasks)
            n_workers, n_src = await reg.registry_view()
        return ro_workers, ro_src, tasks_after_ro, n_workers, n_src
    stats_ro = None

    async def ro_only():
        nonlocal stats_ro
        with patch("llm_gateway.db.registry.read_self_registered", AsyncMock(return_value=[row])):
            await reg.registry_view(read_only=True)
        stats_ro = dict(reg.identity_stats)
    _run(ro_only())
    assert stats_ro == stats_before and reg._identity_tasks == {}            # no counters, no tasks
    ro_workers, ro_src, tasks_after_ro, n_workers, n_src = _run(go())
    assert tasks_after_ro == {}                                  # the preflight scheduled nothing
    assert "99999__qwen3-4b" not in (ro_workers or {}) and "99999__qwen3-4b" not in (n_workers or {})
    assert "qwen3-4b" in ro_src["affected"] and "qwen3-4b" in n_src["affected"]       # unknown in both
    assert not any(t for k, t in tasks_after_ro.items())


# ========================================================== REVIEW fb36069 (findings 2-4)
def _composed(tmp_path, mode="enforce", groups=()):
    """A registry with one shared DB reader: refresh() and the read-only preflight both
    read whatever `db` holds (a list of WorkerInfo, or an Exception = Postgres down)."""
    cfg, key, reg, rec = _submitted(tmp_path, registry_mode=mode)
    reg.cfg.postgres_dsn = "postgresql://llmgw@127.0.0.1:1/none"
    reg.cfg.registry_mode = mode
    reg.pg = MagicMock()
    reg._gc_forwards_locked = AsyncMock()
    reg._pbs_job_raw = AsyncMock(return_value=None)        # nothing new gets confirmed
    reg.ssh = Rec([(r"find ", (0, "", ""))])
    reg.pbs_capacity = AsyncMock(return_value={"decision": "allowed", "facts": {}, "sources": {}})
    for g in groups:
        cfg.groups[g] = dataclasses.replace(cfg.groups["pilot-v040"], name=g, ssh_user=f"{g}acct")
    state = {"db": []}

    async def reader(*a, **kw):
        if isinstance(state["db"], Exception):
            raise state["db"]
        out = []
        for w in state["db"]:
            d = dataclasses.asdict(w)
            d["grp"] = d.pop("group")
            out.append(d)
        return out
    return cfg, reg, state, reader


def _confirmed(reg, w):
    reg._identity_confirm[w.reg_file] = {"ok": True, "endpoint": reg._endpoint(w), "at": 0}
    return w


async def _both(reg, cfg, reader, group="pilot-v040"):
    """(read-only preflight verdict, normal admission verdict), the preflight first so it
    sees the state the normal path is about to refresh from."""
    from llm_gateway.db.registry import RegistryError  # noqa: F401  (reader may raise it)
    with patch("llm_gateway.db.registry.read_self_registered", reader):
        reg._cache_at = 0
        ro = await reg.admission_verdict(cfg.models["qwen3-4b"], cfg.groups[group], read_only=True)
        normal = await reg.admission_verdict(cfg.models["qwen3-4b"], cfg.groups[group])
        await asyncio.gather(*reg._identity_tasks.values())
    return ro, normal


@pytest.mark.parametrize("mode,db,weka_rc,cached,want", [
    ("shadow", "row", 0, False, "refused"),       # the preflight now reads identity rows in shadow
    ("enforce", "row", 0, False, "refused"),
    ("enforce", "down", 0, True, "unknown"),      # carried as last known in BOTH (was allowed in the preflight)
    ("shadow", "down", 0, True, "unknown"),
    ("enforce", "row", 255, False, "unknown"),    # shared storage down: DB + last-known shared storage entries (as v0.3.59)
    ("shadow", "row", 255, True, "unknown"),      # shared storage down, shadow: not read
])
def test_preflight_and_admission_compose_the_registry_alike(tmp_path, mode, db, weka_rc, cached, want):
    """Finding 3: ONE composition (_compose_registry) for refresh() and the read-only
    preflight -- source selection, failure handling, identity dedup and admission."""
    from llm_gateway.db.registry import RegistryError
    cfg, reg, state, reader = _composed(tmp_path, mode)
    w = _confirmed(reg, _ready())
    state["db"] = [w] if db == "row" else RegistryError("synthetic outage")
    if cached:
        reg._cache = {"91001__qwen3-4b": w}
    if weka_rc:
        reg.ssh = Rec([(r"find ", (weka_rc, "", "synthetic SSH outage"))])
    ro, normal = _run(_both(reg, cfg, reader))
    assert ro["decision"] == normal["decision"] == want, (ro["checks"], normal["checks"])
    assert "affected_issues" not in (ro["sources"].get("registry") or {})       # decision input only


def test_a_fresh_database_row_beats_a_cached_copy_of_the_same_registration(tmp_path):
    """Finding 2: during an SSH outage the hybrid keeps file-only entries as last known, but
    an identity worker is not a shared storage entry -- this read's DB row (or its absence) decides,
    never a cached "ready" copy."""
    cfg, reg, state, reader = _composed(tmp_path)
    w = _confirmed(reg, _ready())
    legacy = WorkerInfo(jobid="59192.PBS_SERVER", model="m", served_model_name="m", host="10.0.0.5", port=30005,
                        state="ready", started_at="", last_activity=None, idle_timeout_minutes=30,
                        group="gateway-admin", reg_file="59192__m.json")
    reg._cache = {"91001__qwen3-4b": w, "59192__m": legacy}
    reg.ssh = Rec([(r"find ", (255, "", "synthetic SSH outage"))])

    async def go():
        with patch("llm_gateway.db.registry.read_self_registered", reader):
            state["db"] = [dataclasses.replace(w, state="stopped")]
            ro, _ = await reg.registry_view(read_only=True)
            cache = dict(await reg.refresh(force=True))
            ready = await reg.find_ready("qwen3-4b", "pilot-v040")
            state["db"] = []                                   # the row is gone: so is the worker
            gone = dict(await reg.refresh(force=True))
            return ro, cache, ready, gone
    ro, cache, ready, gone = _run(go())
    for view in (ro, cache):
        assert view["91001__qwen3-4b"].state == "stopped"
        assert view["59192__m"] is legacy                     # file-only entries: last known, as before
    assert ready is None
    assert "91001__qwen3-4b" not in gone and gone["59192__m"] is legacy


def test_the_composer_keeps_one_entry_per_registration(tmp_path):
    """Finding 2, defence in depth: whatever other copy of a registration a read carries,
    this read's DB row is the one that survives (_dedup_identity)."""
    cfg, reg, state, reader = _composed(tmp_path)
    w = _confirmed(reg, _ready())
    stopped = dataclasses.replace(w, state="stopped")
    for mode in ("shadow", "enforce"):
        op, pending, issues, _src = reg._compose_registry(
            mode=mode, rc=0, fs={"91001__qwen3-4b": w}, fs_issues=[], db={"x": stopped}, db_read=True,
            last_cache={}, last_pending={}, count=False)
        assert [v.state for v in op.values()] == ["stopped"] and not pending, mode

@pytest.mark.parametrize("own_live,pending_group,want", [
    (True, "other", "refused"),         # another tenant's pending row: not this group's count
    (False, "other", "allowed"),
    (True, "pilot-v040", "refused"),    # own pending row can only ADD: the ceiling is already met
    (False, "pilot-v040", "unknown"),   # ...but below the ceiling it might fill it
])
def test_unconfirmed_registrations_matter_only_where_they_count(tmp_path, own_live, pending_group, want):
    """Finding 4: an unconfirmed row is scoped to the groups its worker would count for,
    and it is additive -- uncertainty never turns a verified 'full' into 'unknown'."""
    cfg, reg, state, reader = _composed(tmp_path, groups=("other",))
    rows = [_ready(group=pending_group, jid="99999.PBS_SERVER")]
    if own_live:
        rows.append(_confirmed(reg, _ready()))
    state["db"] = rows
    ro, normal = _run(_both(reg, cfg, reader))
    assert ro["decision"] == normal["decision"] == want, (ro["checks"], normal["checks"])
    if pending_group == "other":                              # nothing of the other tenant leaks
        assert "id-other" not in json.dumps([ro["checks"], normal["checks"]])


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
def test_a_database_outage_before_the_first_snapshot_is_not_complete(tmp_path, mode):
    """Review of 97a2974, finding 1: with nothing cached, an unreadable database still
    hides any identity worker -- the identity group's ceiling is unknown, not allowed; a
    group whose workers never live only in Postgres is unaffected."""
    from llm_gateway.db.registry import RegistryError
    cfg, reg, state, reader = _composed(tmp_path, mode)
    state["db"] = RegistryError("synthetic outage")
    assert reg._cache == {} and reg._identity_pending == {}
    ro, normal = _run(_both(reg, cfg, reader))
    assert ro["decision"] == normal["decision"] == "unknown", (ro["checks"], normal["checks"])
    assert ro["sources"]["registry"]["complete"] is False and normal["sources"]["registry"]["complete"] is False
    ro, normal = _run(_both(reg, cfg, reader, group="gateway-admin"))
    assert ro["decision"] == normal["decision"] == "allowed", (ro["checks"], normal["checks"])


def test_a_database_outage_keeps_a_met_ceiling_refused(tmp_path):
    """Unseen identity rows could only ADD workers: a ceiling already met by workers the read
    did see stays refused (the issue is additive when no identity row is carried)."""
    from llm_gateway.db.registry import RegistryError
    cfg, reg, state, reader = _composed(tmp_path)
    # an unlabelled shared storage worker counts toward every group's ceiling (_live_count)
    admin = WorkerInfo(jobid="59000.PBS_SERVER", model="qwen3-4b", served_model_name="qwen3-4b", host="10.0.0.5",
                       port=30005, state="ready", started_at="", last_activity=None, idle_timeout_minutes=30,
                       group="", reg_file="59000__qwen3-4b.json")
    reg.ssh = Rec([(r"find ", (0, json.dumps(dataclasses.asdict(admin)) + "\n", ""))])
    state["db"] = RegistryError("synthetic outage")
    ro, normal = _run(_both(reg, cfg, reader))
    assert ro["decision"] == normal["decision"] == "refused", (ro["checks"], normal["checks"])

def test_a_non_additive_issue_still_makes_a_full_ceiling_unknown(tmp_path):
    """The refusal is preserved only for issues that can only ADD workers: last-known rows
    (Postgres down) may be gone, so the ceiling stays unknown, as before."""
    from llm_gateway.db.registry import RegistryError
    cfg, reg, state, reader = _composed(tmp_path)
    w = _confirmed(reg, _ready())
    reg._cache = {"91001__qwen3-4b": w}
    state["db"] = RegistryError("synthetic outage")
    ro, normal = _run(_both(reg, cfg, reader))
    assert ro["decision"] == normal["decision"] == "unknown"


@pytest.fixture(autouse=True)
def _writable_job_control_for_mocked_cluster(monkeypatch):
    # These tests model leases/identities separately and use deliberately bogus
    # DSNs. Containment failures are exercised in test_failover_containment.
    monkeypatch.setattr("llm_gateway.job_control.probe_writable", AsyncMock())
