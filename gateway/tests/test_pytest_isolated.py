"""scripts/dev/pytest-isolated never runs the tests unprotected (v0.8.1 review round 3): a failed
passwd lookup, a home that is not an absolute directory or a probe that fails stops it, and it
masks the incoming HOME as well as the passwd home. getent and bwrap are stand-ins here; the
real boundary was proved against a fake home (the internal v0.8.1 release notes)."""
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dev" / "pytest-isolated"


def _run(tmp_path, *, passwd_home, home, getent_rc=0, probe_rc=0, probe_out=""):
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "bwrap.log"
    (bin_ / "getent").write_text(
        f'#!/bin/sh\n[ {getent_rc} -eq 0 ] || exit {getent_rc}\necho "u:x:1:1::{passwd_home}:/bin/sh"\n')
    (bin_ / "bwrap").write_text(
        f'#!/bin/sh\necho "$*" >> "{log}"\n'
        f'case "$*" in *" ls -A "*) printf "%s" "{probe_out}"; exit {probe_rc};; esac\nexit 0\n')
    for f in ("getent", "bwrap"):
        (bin_ / f).chmod(0o755)
    p = subprocess.run([str(SCRIPT), "-q"], env={"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(home)},
                       capture_output=True, text=True, timeout=30)
    calls = log.read_text().splitlines() if log.exists() else []
    return p, calls, [c for c in calls if " -m pytest " in c]


def _home(tmp_path, name):
    h = tmp_path / name
    (h / ".config" / "llm-gateway").mkdir(parents=True)
    (h / ".ssh").mkdir()
    return h


def test_both_the_passwd_home_and_a_distinct_incoming_home_are_masked(tmp_path):
    pw, inc = _home(tmp_path, "pw"), _home(tmp_path, "operator")
    p, calls, pytest_calls = _run(tmp_path, passwd_home=pw, home=inc)
    assert p.returncode == 0, p.stderr
    assert len(pytest_calls) == 1
    for d in (pw / ".config/llm-gateway", pw / ".ssh", inc / ".config/llm-gateway", inc / ".ssh"):
        assert f"--tmpfs {d.resolve()}" in pytest_calls[0]
    assert len(calls) == 5                         # four emptiness probes, then the tests


def test_a_failed_or_empty_passwd_lookup_refuses_to_run(tmp_path):
    inc = _home(tmp_path, "operator")
    for kw in ({"getent_rc": 2}, {}):
        p, calls, pytest_calls = _run(tmp_path, passwd_home="" if not kw else "/x", home=inc, **kw)
        assert p.returncode == 2 and "passwd home" in p.stderr and not calls


def test_a_home_that_is_not_an_absolute_directory_refuses_to_run(tmp_path):
    pw = _home(tmp_path, "pw")
    for home in ("relative/home", str(tmp_path / "missing")):
        p, calls, _ = _run(tmp_path, passwd_home=pw, home=home)
        assert p.returncode == 2 and not calls, p.stderr


def test_a_failed_or_non_empty_probe_refuses_to_run(tmp_path):
    pw = _home(tmp_path, "pw")
    for kw in ({"probe_rc": 1}, {"probe_out": "usage.db"}):
        (tmp_path / "bwrap.log").unlink(missing_ok=True)
        p, calls, pytest_calls = _run(tmp_path, passwd_home=pw, home=pw, **kw)
        assert p.returncode == 2 and calls and not pytest_calls, p.stderr


def test_a_dangling_config_symlink_refuses_to_run(tmp_path):
    pw = tmp_path / "pw"
    (pw / ".config").mkdir(parents=True)
    (pw / ".config" / "llm-gateway").symlink_to(tmp_path / "gone")
    p, calls, _ = _run(tmp_path, passwd_home=pw, home=pw)
    assert p.returncode == 2 and "dangling" in p.stderr and not calls
