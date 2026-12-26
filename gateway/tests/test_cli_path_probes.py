"""v0.8.13: the remaining CLI path probes. A path that is there but cannot be used is an error
with a one-line message, never a traceback and never treated as absent (pathlib's exists()
reports a dangling symlink as absent, and from Python 3.14 hides every lookup error)."""
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_gateway import admin, keys_cli, workerauth_cli

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("which", ["key", "pub"])
def test_keys_generate_refuses_a_dangling_symlink_at_the_key_path(tmp_path, which):
    kd = tmp_path / "keys"
    kd.mkdir()
    link = kd / ("g1" if which == "key" else "g1.pub")
    link.symlink_to(tmp_path / "nowhere")
    with pytest.raises(SystemExit) as e:
        keys_cli.cmd_generate(None, SimpleNamespace(config=None, keys_dir=str(kd), tree=None, rotate=False,
                                                    group="g1", account="acct"))
    assert "already exists" in str(e.value)
    assert not (tmp_path / "nowhere").exists()                 # ssh-keygen never ran through the link
    assert sorted(p.name for p in kd.iterdir()) == [link.name]


def _init(monkeypatch, path):
    monkeypatch.setattr(workerauth_cli, "_cfg", lambda args: None)
    monkeypatch.setattr(workerauth_cli, "_settings", lambda cfg: SimpleNamespace(secret_file=str(path)))
    return workerauth_cli.cmd_init(None, SimpleNamespace(config=None))


def test_worker_auth_init_creates_a_missing_secret(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(workerauth_cli, "_local_fingerprint", lambda s: "fp")
    path = tmp_path / "d" / "secret"
    assert _init(monkeypatch, path) == 0
    assert oct(path.stat().st_mode & 0o777) == "0o600" and len(path.read_text().strip()) == 96


def test_worker_auth_init_refuses_a_dangling_symlink(tmp_path, monkeypatch):
    path = tmp_path / "secret"
    path.symlink_to(tmp_path / "nowhere")
    with pytest.raises(SystemExit) as e:
        _init(monkeypatch, path)
    assert "symlink whose target is missing" in str(e.value)
    assert not (tmp_path / "nowhere").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_worker_auth_init_refuses_a_secret_it_cannot_look_up(tmp_path, monkeypatch):
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "secret").write_text("x\n")
    locked.chmod(0o000)
    try:
        with pytest.raises(SystemExit) as e:
            _init(monkeypatch, locked / "secret")
    finally:
        locked.chmod(0o700)
    assert "cannot look up" in str(e.value) and "PermissionError" in str(e.value)
    assert (locked / "secret").read_text() == "x\n"


def test_usage_merge_refuses_a_file_that_is_not_a_usage_database(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    bad = tmp_path / "not-a-db.db"
    bad.write_bytes(b"this is not sqlite" * 100)
    args = SimpleNamespace(merge=[str(bad)], group=None, user=None, since=None, by="user")
    assert admin.cmd_usage(None, args) == 2
    out = capsys.readouterr()
    assert "ERROR: cannot read" in out.err and "DatabaseError" in out.err
    assert "requests" not in out.out and "(no usage rows match)" not in out.out
    assert bad.read_bytes() == b"this is not sqlite" * 100


def test_pull_fetch_is_bounded_and_a_failed_fetch_deploys_nothing():
    pull = (REPO / "scripts" / "ops" / "llm-gateway-pull").read_text()
    assert "timeout 120 git fetch --tags --force origin master" in pull
    assert "\ngit fetch" not in pull                          # no unbounded fetch left
    fetch, tag = pull.index("timeout 120 git fetch"), pull.index("TAG=$(git tag -l")
    assert 'exit "$rc"' in pull[fetch:tag]                    # leaves before any tag is read
    assert subprocess.run(["bash", "-n", str(REPO / "scripts" / "ops" / "llm-gateway-pull")]).returncode == 0
