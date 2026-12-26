"""v0.4.0 forced command scripts/cluster/llmgw-submit-shell (plan 3a.3) -- the security
boundary of a group's gateway key. Run for real, as a subprocess, inside a READ-ONLY
temp tree (the real worker_submit.sh too) with fake qsub/qstat/qdel that record what
they were asked. The binding names the test user as the account, its state dir and
the fake PBS bin dir (the binding is trusted: it lives in the read-only tree).

  accepted   whoami; submit (bound project/queue/group/idle, walltime capped, identity
             markers reach qsub's -v, logs in the private state dir); qdel / qdel --force
             / qstat of this group's gateway job; registration-secret (0600, rotate)
  refused    no command; unknown command; env assignment; a model not in the binding;
             a model file that escapes the tree; unknown, duplicate or malformed flags;
             walltime over the cap; bad --hosts; another account's job; this account's
             non-gateway job; a binding for another account; a tree, binding or launcher
             the account can write; a state dir that is not private
"""
import hashlib
import hmac
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SHELL = REPO / "scripts" / "cluster" / "llmgw-submit-shell"
PY = os.environ.get("LLMGW_SHELL_PYTHON") or sys.executable
ME = __import__("pwd").getpwuid(os.getuid()).pw_name
pytestmark = pytest.mark.skipif(os.getuid() == 0, reason="root ignores the permission bits these tests rely on")

QSUB = """#!/bin/bash
printf '%s\\n' "$@" > "{rec}/qsub.args"
echo "93001.PBS_SERVER"
"""
QSTAT = """#!/bin/bash
# qstat -x -f -F json <id>: answer from {rec}/jobs/<id>.json
id="${{@: -1}}"
cat "{rec}/jobs/$id.json" 2>/dev/null || echo '{{"Jobs": {{}}}}'
"""
# every SCHEDULER_QUEUE node half free: an 8-GPU job WOULD be split 2 x 4 by the launcher's probe
PBSNODES = """#!/bin/bash
printf 'state = free\nresources_available.ngpus = 8\nresources_assigned.ngpus = 4\n'
printf 'resources_available.ncpus = 96\nresources_assigned.ncpus = 48\n'
printf 'resources_available.mem = 2000000000kb\nresources_assigned.mem = 1000000000kb\n'
"""
QSELECT = """#!/bin/bash
# qselect -u <account>: every recorded job, unless {rec}/qselect.fail exists
[ -e "{rec}/qselect.fail" ] && {{ echo "qselect: cannot connect to server" >&2; exit 2; }}
for f in "{rec}"/jobs/*.json; do [ -e "$f" ] && basename "$f" .json; done; exit 0
"""
QDEL = """#!/bin/bash
printf '%s\\n' "$@" > "{rec}/qdel.args"
echo "qdel ok"
"""


def _ro(path: Path):
    for p in sorted(path.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if p.is_symlink():
            continue
        p.chmod(0o555 if p.is_dir() else (0o555 if os.access(p, os.X_OK) else 0o444))
    path.chmod(0o555)


@pytest.fixture
def tree(tmp_path):
    rec = tmp_path / "rec"; (rec / "jobs").mkdir(parents=True)
    fakebin = tmp_path / "pbsbin"; fakebin.mkdir()
    for name, body in (("qsub", QSUB), ("qstat", QSTAT), ("qdel", QDEL), ("pbsnodes", PBSNODES),
                       ("qselect", QSELECT)):
        f = fakebin / name; f.write_text(body.format(rec=rec)); f.chmod(0o755)
    state = tmp_path / "state"; state.mkdir(mode=0o700)
    outside = tmp_path / "outside.toml"; outside.write_text('[model]\nname = "evil"\n')
    root = tmp_path / "ro"; t = root / "llm-gateway"
    (t / "scripts" / "cluster").mkdir(parents=True)
    shutil.copy(SHELL, t / "scripts" / "cluster" / "llmgw-submit-shell")
    shutil.copy(REPO / "scripts" / "worker_submit.sh", t / "scripts" / "worker_submit.sh")
    (t / "pbs" / "_backends").mkdir(parents=True)
    shutil.copy(REPO / "pbs" / "worker.pbs", t / "pbs" / "worker.pbs")
    (t / "pbs" / "_backends" / "sglang.sh").write_text("# test backend\n")
    (t / "models").mkdir()
    (t / "models" / "qwen3-4b.toml").write_text(
        '[model]\nname = "qwen3-4b"\n[pbs]\nproject = "ignored_toml_project"\nqueue = "SCHEDULER_QUEUE_DEDICATED"\nnodes = 1\n'
        'gpus_per_node = 1\nncpus = 12\nmem = "100gb"\nwalltime = "12:00:00"\n[gateway]\nidle_timeout_minutes = 20\n')
    (t / "models" / "evil.toml").symlink_to(outside)
    (t / "etc" / "groups").mkdir(parents=True)
    binding = {"version": 1, "group": "pilot-v040", "account": ME, "project": "PBS_PROJECT", "queue": "SCHEDULER_QUEUE",
               "models": ["evil", "qwen3-4b"], "walltime_max": "04:00:00", "idle_minutes": 30, "perpetual": [],
               "key_id": "k0123456789abcdef", "registration_url": "https://gw.example/v1/workers/register",
               "pbs_bin": str(fakebin), "state_dir": str(state), "log": "stderr"}
    (t / "etc" / "groups" / "pilot-v040.json").write_text(json.dumps(binding))
    _ro(root)
    yield {"tree": t, "root": root, "rec": rec, "state": state, "binding": binding}
    for p in [root, *root.rglob("*")]:
        if not p.is_symlink():
            p.chmod(0o755 if p.is_dir() else 0o644)


def _sh(tree, command, group="pilot-v040"):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tree["state"])}
    if command is not None:
        env["SSH_ORIGINAL_COMMAND"] = command
    return subprocess.run([PY, str(tree["tree"] / "scripts" / "cluster" / "llmgw-submit-shell"), "--group", group],
                          capture_output=True, text=True, env=env, timeout=60)


def _fp(tree) -> str:
    """The fingerprint of the account's current secret (what an up-to-date gateway sends)."""
    secret = (tree["state"] / "registration.secret").read_text().strip()
    return hmac.new(secret.encode(), b"llmgw-secret-fingerprint", hashlib.sha256).hexdigest()[:16]


def _submit(tree, rest, fp=None):
    return _sh(tree, f"submit qwen3-4b {rest} --secret-fp {fp or _fp(tree)}")


def _job(tree, jid, owner, vl):
    (tree["rec"] / "jobs" / f"{jid}.json").write_text(json.dumps(
        {"Jobs": {f"{jid}.PBS_SERVER": {"Job_Owner": f"{owner}@HEAD_NODE", "job_state": "R", "Variable_List": vl}}}))


def _qsub_args(tree):
    return (tree["rec"] / "qsub.args").read_text().splitlines()


# ================================================================== accepted
def test_whoami(tree):
    p = _sh(tree, "whoami")
    assert p.returncode == 0 and p.stdout.strip() == f"{ME} pilot-v040 k0123456789abcdef"


def test_submit_needs_an_enrolled_registration_secret(tree):
    p = _sh(tree, "submit qwen3-4b --claim gateway-a-abc123 --submitted-by gateway-a --secret-fp 0123456789abcdef")
    assert p.returncode != 0 and "gateway-admin keys enroll" in p.stderr
    assert not (tree["rec"] / "qsub.args").exists()


def test_submit_binds_project_queue_group_and_carries_the_identity_markers(tree):
    assert _sh(tree, "registration-secret").returncode == 0
    p = _submit(tree, "--claim gateway-a-abc123 --submitted-by gateway-a --walltime 02:00:00")
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip().splitlines()[-1] == "93001.PBS_SERVER"
    a = _qsub_args(tree)
    assert a[a.index("-P") + 1] == "PBS_PROJECT" and a[a.index("-q") + 1] == "SCHEDULER_QUEUE"      # binding, not the TOML
    assert "walltime=02:00:00" in a
    v = dict(kv.split("=", 1) for kv in a[a.index("-v") + 1].split(","))
    assert v["LLMGW_GROUP"] == "pilot-v040" and v["LLMGW_CLAIM"] == "gateway-a-abc123"
    assert v["LLMGW_KEY_ID"] == "k0123456789abcdef" and v["LLMGW_SUBMITTED_BY"] == "gateway-a"
    assert v["WORKER_GROUP"] == "pilot-v040" and v["IDLE_TIMEOUT_MINUTES"] == "30"
    assert v["REGISTRY_DIR"] == str(tree["state"] / "state" / "workers")
    assert v["LLMGW_LOG_DIR"] == str(tree["state"] / "logs")
    assert v["LLM_GATEWAY_HOME"] == str(tree["tree"])
    assert a[a.index("-o") + 1].startswith(str(tree["state"] / "logs" / "pbs"))
    assert v["LLMGW_REG_SECRET_FILE"] == str(tree["state"] / "registration.secret")
    # the per-job worker key: HMAC(registration secret, claim), 0600 files; only PATHS in -v
    secret = (tree["state"] / "registration.secret").read_text().strip()
    want = hmac.new(secret.encode(), b"llmgw-worker:gateway-a-abc123", hashlib.sha256).hexdigest()
    kf, hf = Path(v["LLMGW_WORKER_KEY_FILE"]), Path(v["LLMGW_WORKER_HDR_FILE"])
    assert kf.read_text().strip() == want and hf.read_text().strip() == f"Authorization: Bearer {want}"
    assert stat.S_IMODE(kf.stat().st_mode) == 0o600 and stat.S_IMODE(hf.stat().st_mode) == 0o600
    assert want not in " ".join(a)                         # never in qsub's argv / Variable_List


def test_submit_without_walltime_uses_the_cap_and_registration_follows_enrolment(tree):
    assert _sh(tree, "registration-secret").returncode == 0
    p = _submit(tree, "--claim c1 --submitted-by gateway-a")
    assert p.returncode == 0, p.stderr
    a = _qsub_args(tree)
    assert "walltime=04:00:00" in a
    v = dict(kv.split("=", 1) for kv in a[a.index("-v") + 1].split(","))
    assert v["LLMGW_REG_URL"] == "https://gw.example/v1/workers/register"
    assert v["LLMGW_REG_SECRET_FILE"] == str(tree["state"] / "registration.secret")


def test_qdel_qdel_force_and_qstat_of_this_groups_gateway_job(tree):
    _job(tree, "93001", ME, {"LLMGW_GROUP": "pilot-v040", "LLMGW_SUBMITTED_BY": "gateway-a"})
    p = _sh(tree, "qdel 93001")
    assert p.returncode == 0 and "__RC__=0" in p.stdout
    assert (tree["rec"] / "qdel.args").read_text().split() == ["93001"]
    assert _sh(tree, "qdel --force 93001").returncode == 0
    assert (tree["rec"] / "qdel.args").read_text().split() == ["-W", "force", "93001"]
    q = _sh(tree, "qstat 93001")
    assert q.returncode == 0 and "93001" in json.loads(q.stdout)["Jobs"]


def test_registration_secret_is_private_and_rotates(tree):
    p1 = _sh(tree, "registration-secret")
    f = tree["state"] / "registration.secret"
    assert p1.returncode == 0 and stat.S_IMODE(f.stat().st_mode) == 0o600 and len(p1.stdout.strip()) >= 40
    assert _sh(tree, "registration-secret").stdout == p1.stdout
    p3 = _sh(tree, "registration-secret --rotate")
    assert p3.returncode == 0 and p3.stdout != p1.stdout


@pytest.mark.parametrize("jobs,fail,refused", [
    ([("pilot-v040", "R")], False, True),            # its worker key derives from the current secret
    ([("pilot-v040", "Q")], False, True),
    ([("pilot-v040", "F"), ("other", "R")], False, False),
    ([], True, True),                                 # PBS unreadable: fail closed
])
def test_rotation_waits_for_the_groups_jobs(tree, jobs, fail, refused):
    """A rotation under a running job would lock it out (the gateway derives the job's
    worker key from its copy of the secret), so it waits until the group has none."""
    first = _sh(tree, "registration-secret").stdout
    for i, (grp, state) in enumerate(jobs):
        _job(tree, 94000 + i, ME, {"LLMGW_GROUP": grp, "LLMGW_SUBMITTED_BY": "gateway-a"})
        f = tree["rec"] / "jobs" / f"{94000 + i}.json"
        d = json.loads(f.read_text()); d["Jobs"][f"{94000 + i}.PBS_SERVER"]["job_state"] = state
        f.write_text(json.dumps(d))
    if fail:
        (tree["rec"] / "qselect.fail").touch()
    p = _sh(tree, "registration-secret --rotate")
    assert (p.returncode != 0) is refused, p.stderr
    after = (tree["state"] / "registration.secret").read_text()
    assert (after.strip() == first.strip()) is refused
    if refused and not fail:
        assert "unfinished job" in p.stderr and "94000" in p.stderr



def test_a_stale_copy_of_the_secret_submits_nothing(tree):
    """Review of 97a2974, finding 3: the caller proves its copy is the CURRENT secret; a
    gateway that has not fetched a rotation is refused before qsub, never left with a job
    whose worker key it cannot derive."""
    assert _sh(tree, "registration-secret").returncode == 0
    old_fp = _fp(tree)
    assert _sh(tree, "registration-secret --rotate").returncode == 0
    p = _submit(tree, "--claim c1 --submitted-by gateway-a", fp=old_fp)
    assert p.returncode != 0 and "not the current one" in p.stderr and "keys enroll --group pilot-v040" in p.stderr
    assert not (tree["rec"] / "qsub.args").exists()
    assert not list((tree["state"] / "state" / "workers").glob("c1.*"))
    assert _submit(tree, "--claim c2 --submitted-by gateway-a").returncode == 0


def _fake(tree, name, body):
    f = tree["root"].parent / "pbsbin" / name
    f.write_text("#!/bin/bash\n" + body)
    f.chmod(0o755)


@pytest.mark.parametrize("qstat,why", [
    ('echo \'{"Jobs":{}}\'; exit 2', "qstat rc=2"),                       # failed, empty reply
    ('echo \'{"Jobs":{}}\'', "no PBS record"),                            # rc 0 but not that job
    ('echo \'{"Jobs":{"95000.PBS_SERVER":{"job_state":"F"}}}\'', "no PBS record"),  # another job's record
    ("echo not-json", "unreadable PBS record"),
])
def test_rotation_needs_every_listed_job_verified(tree, qstat, why):
    """Review of 97a2974, finding 2: a job qselect lists is unfinished until its own PBS
    record says otherwise; an unreadable or missing record refuses the rotation."""
    assert _sh(tree, "registration-secret").returncode == 0
    before = (tree["state"] / "registration.secret").read_text()
    _fake(tree, "qselect", "echo 94000.PBS_SERVER\n")
    _fake(tree, "qstat", qstat + "\n")
    p = _sh(tree, "registration-secret --rotate")
    assert p.returncode != 0 and why in p.stderr, p.stderr
    assert (tree["state"] / "registration.secret").read_text() == before


def test_rotation_and_submit_are_serialized(tree):
    """Review of 97a2974, finding 3: a submit that arrives while a rotation is between its
    job check and the swap waits for it, then -- holding the OLD fingerprint -- submits
    nothing; with the new one, the job's key derives from the new secret."""
    import threading
    assert _sh(tree, "registration-secret").returncode == 0
    old_fp, old = _fp(tree), (tree["state"] / "registration.secret").read_text().strip()
    listed, release = tree["rec"] / "listed", tree["rec"] / "release"
    _fake(tree, "qselect", f'touch "{listed}"\nfor i in $(seq 1 300); do [ -e "{release}" ] && exit 0; '
                           'sleep 0.05; done\nexit 2\n')
    out = {}
    rot = threading.Thread(target=lambda: out.__setitem__("rot", _sh(tree, "registration-secret --rotate")))
    rot.start()
    for _ in range(300):
        if listed.exists():
            break
        time.sleep(0.02)
    assert listed.exists()
    sub = threading.Thread(target=lambda: out.__setitem__("sub", _submit(tree, "--claim racing --submitted-by gateway-a",
                                                                         fp=old_fp)))
    sub.start()
    time.sleep(1.0)
    assert "sub" not in out and not (tree["rec"] / "qsub.args").exists()   # waiting on the lock
    release.touch()
    rot.join(20)
    sub.join(20)
    assert out["rot"].returncode == 0, out["rot"].stderr
    new = (tree["state"] / "registration.secret").read_text().strip()
    assert new != old
    assert out["sub"].returncode != 0 and "not the current one" in out["sub"].stderr
    assert not (tree["rec"] / "qsub.args").exists()
    assert _submit(tree, "--claim racing2 --submitted-by gateway-a").returncode == 0
    key = (tree["state"] / "state" / "workers" / "racing2.key").read_text().strip()
    assert key == hmac.new(new.encode(), b"llmgw-worker:racing2", hashlib.sha256).hexdigest()


# =================================================================== refused
@pytest.mark.parametrize("command,why", [
    (None, "no command"),
    ("", "no command"),
    ("bash -i", "not allowed"),
    ("FOO=1 submit qwen3-4b --claim c --submitted-by g", "not allowed"),
    ("submit glm-5.2 --claim c --submitted-by g", "not in this group's binding"),
    ("submit ../../etc/passwd --claim c --submitted-by g", "not in this group's binding"),
    ("submit evil --claim c --submitted-by g --secret-fp 0123456789abcdef", "escapes the tree"),
    ("submit qwen3-4b --claim c --submitted-by g --project hpc_other", "unknown argument"),
    ("submit qwen3-4b --claim c --claim d --submitted-by g", "given twice"),
    ("submit qwen3-4b --claim 'a b' --submitted-by g", "malformed"),
    ("submit qwen3-4b --submitted-by g", "--claim missing"),
    ("submit qwen3-4b --claim c --submitted-by g", "--secret-fp missing"),
    ("submit qwen3-4b --claim c --submitted-by g --secret-fp 'x;y'", "--secret-fp missing or malformed"),
    ("submit qwen3-4b --claim c --submitted-by g --secret-fp 0123456789abcdef --walltime 05:00:00", "exceeds this group's cap"),
    ("submit qwen3-4b --claim c --submitted-by g --secret-fp 0123456789abcdef --hosts 'node12;id'", "bad --hosts"),
    ("submit qwen3-4b --claim c --submitted-by g --force-split", "unknown argument"),
    ("qdel 93001; rm -rf ~", "qdel takes"),
    ("qdel abc", "bad job id"),
    ("whoami extra", "takes no arguments"),
    ("registration-secret --show", "unknown argument"),
])
def test_refusals(tree, command, why):
    p = _sh(tree, command)
    assert p.returncode != 0 and why in p.stderr, (p.returncode, p.stderr)
    assert not (tree["rec"] / "qsub.args").exists() and not (tree["rec"] / "qdel.args").exists()


@pytest.mark.parametrize("owner,vl,why", [
    ("someone-else", {"LLMGW_GROUP": "pilot-v040", "LLMGW_SUBMITTED_BY": "gateway-a"}, "owned by"),
    (ME, {"LLMGW_SUBMITTED_BY": "gateway-a"}, "not a gateway job"),
    (ME, {"LLMGW_GROUP": "gateway-admin", "LLMGW_SUBMITTED_BY": "gateway-a"}, "not a gateway job"),
    (ME, {"LLMGW_GROUP": "pilot-v040"}, "not a gateway job"),
])
def test_qdel_and_qstat_refuse_any_other_job(tree, owner, vl, why):
    _job(tree, "93005", owner, vl)
    for cmd in ("qdel 93005", "qdel --force 93005", "qstat 93005"):
        p = _sh(tree, cmd)
        assert p.returncode != 0 and why in p.stderr, (cmd, p.stderr)
    assert not (tree["rec"] / "qdel.args").exists()
    assert "unknown to PBS" in _sh(tree, "qdel 93999").stderr


def _writable(tree, rel):
    p = tree["tree"] / rel if rel else tree["tree"]
    p.chmod(p.stat().st_mode | stat.S_IWUSR)


@pytest.mark.parametrize("rel,why", [
    ("etc/groups/pilot-v040.json", "file is writable"),
    ("scripts/cluster/llmgw-submit-shell", "file is writable"),
    ("scripts/worker_submit.sh", "file is writable"),
    ("pbs/_backends/sglang.sh", "backend launcher is writable"),
    ("models", "directory is writable"),
    ("", "directory is writable"),
])
def test_a_tree_the_account_can_write_is_refused(tree, rel, why):
    _writable(tree, rel)
    p = _sh(tree, "whoami")
    assert p.returncode != 0 and why in p.stderr, p.stderr


def test_a_writable_model_toml_is_refused(tree):
    _writable(tree, "models/qwen3-4b.toml")
    p = _sh(tree, "submit qwen3-4b --claim c --submitted-by g --secret-fp 0123456789abcdef")
    assert p.returncode != 0 and "model TOML is writable" in p.stderr


def test_a_binding_for_another_account_or_group_is_refused(tree):
    b = tree["tree"] / "etc" / "groups" / "pilot-v040.json"
    d = b.parent
    d.chmod(0o755); b.chmod(0o644)
    b.write_text(json.dumps(dict(tree["binding"], account="cluster-support")))
    b.chmod(0o444); d.chmod(0o555)
    p = _sh(tree, "whoami")
    assert p.returncode != 0 and f"running as {ME}, binding names cluster-support" in p.stderr
    assert "bad --group" in _sh(tree, "whoami", group="../x").stderr
    assert "missing" in _sh(tree, "whoami", group="other").stderr


def test_a_state_dir_that_is_not_private_is_refused(tree):
    tree["state"].chmod(0o755)
    p = _sh(tree, "submit qwen3-4b --claim c --submitted-by g --secret-fp 0123456789abcdef")
    assert p.returncode != 0 and "mode 0700" in p.stderr
    tree["state"].chmod(0o700)


def test_an_eight_gpu_model_is_always_one_node(tree):
    """Review of f2cc64f, finding 6: never the launcher's 2 x 4 split for an identity job."""
    tm = tree["tree"] / "models" / "qwen3-4b.toml"
    d = tm.parent
    d.chmod(0o755); tm.chmod(0o644)
    tm.write_text(tm.read_text().replace("gpus_per_node = 1", "gpus_per_node = 8").replace("ncpus = 12", "ncpus = 96"))
    tm.chmod(0o444); d.chmod(0o555)
    assert _sh(tree, "registration-secret").returncode == 0
    p = _submit(tree, "--claim c8 --submitted-by gateway-a")
    assert p.returncode == 0, p.stderr
    sel = [a for a in _qsub_args(tree) if a.startswith("select=")]
    assert sel and sel[0].startswith("select=1:") and "ngpus=8" in sel[0], sel
    assert "unknown argument" in _submit(tree, "--claim c9 --submitted-by gateway-a --force-split").stderr
