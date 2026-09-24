"""v0.3.30: head sync copies the tag's tracked runtime files to the cluster copy
and propagates git deletions, without touching untracked files there."""
import subprocess
from pathlib import Path

LIB = Path(__file__).resolve().parents[2] / "scripts" / "ops" / "llm-gateway-head-sync.sh"


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _repo(tmp_path):
    r = tmp_path / "repo"; r.mkdir()
    _git(r, "init", "-q"); _git(r, "config", "user.email", "t@t"); _git(r, "config", "user.name", "t")
    for p, body in {"pbs/worker.pbs": "v1\n", "pbs/_backends/sglang.sh": "s1\n", "models/a.toml": "a\n",
                    "models/old.toml": "old\n", "scripts/worker_submit.sh": "w\n", "docs/x.md": "doc\n"}.items():
        (r / p).parent.mkdir(parents=True, exist_ok=True); (r / p).write_text(body)
    _git(r, "add", "."); _git(r, "commit", "-qm", "before"); before = _git(r, "rev-parse", "HEAD")
    (r / "pbs/worker.pbs").write_text("v2\n"); (r / "models/new.toml").write_text("new\n")
    _git(r, "rm", "-q", "models/old.toml"); _git(r, "add", "."); _git(r, "commit", "-qm", "after")
    return r, before, _git(r, "rev-parse", "HEAD")


def _sync(repo, before, after, target, dry=""):
    return subprocess.run(["bash", "-c", f". {LIB}\nhead_sync '{repo}' '{before}' '{after}' '{target}' {dry}"],
                          capture_output=True, text=True)


def test_sync_copies_tracked_files_and_propagates_deletions(tmp_path):
    repo, before, after = _repo(tmp_path)
    target = tmp_path / "head"; (target / "models").mkdir(parents=True); (target / "pbs").mkdir()
    (target / "models/old.toml").write_text("old\n")                 # will be deleted (git removed it)
    (target / "models/experiment.toml").write_text("mine\n")         # owner's, untracked: must survive
    (target / "pbs/bench_x.pbs").write_text("scratch\n")             # owner's scratch: must survive
    r = _sync(repo, before, after, target)
    assert r.returncode == 0, r.stderr
    assert (target / "pbs/worker.pbs").read_text() == "v2\n"
    assert (target / "models/new.toml").exists() and (target / "scripts/worker_submit.sh").exists()
    assert not (target / "models/old.toml").exists()
    assert (target / "models/experiment.toml").exists() and (target / "pbs/bench_x.pbs").exists()
    assert not (target / "docs").exists()                            # docs are not a sync path


def test_fresh_deploy_deletes_nothing(tmp_path):
    repo, before, after = _repo(tmp_path)
    target = tmp_path / "head"; (target / "models").mkdir(parents=True)
    (target / "models/old.toml").write_text("old\n")
    r = _sync(repo, after, after, target)                              # before == after
    assert r.returncode == 0 and (target / "models/old.toml").exists()


def test_dry_run_changes_nothing(tmp_path):
    repo, before, after = _repo(tmp_path)
    target = tmp_path / "head"; target.mkdir()
    r = _sync(repo, before, after, target, "--dry-run")
    assert r.returncode == 0 and "would delete" in r.stdout and "models/old.toml" in r.stdout
    assert not (target / "pbs").exists()


def test_rename_into_retired_deletes_the_old_path(tmp_path):
    """v0.3.31: git reports an identical-content move as a rename, not a delete;
    the deploy on 2026-09-12 left kimi-k3.toml in place on GATEWAY_HOST because of it."""
    repo, before, after = _repo(tmp_path)
    (repo / "models/_retired").mkdir()
    _git(repo, "mv", "models/a.toml", "models/_retired/a.toml"); _git(repo, "commit", "-qm", "retire")
    retired = _git(repo, "rev-parse", "HEAD")
    target = tmp_path / "head"; (target / "models").mkdir(parents=True)
    (target / "models/a.toml").write_text("a\n")
    r = _sync(repo, after, retired, target)
    assert r.returncode == 0, r.stderr
    assert not (target / "models/a.toml").exists()
    assert (target / "models/_retired/a.toml").exists()
