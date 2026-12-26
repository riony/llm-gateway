"""The conftest ledger guard (2026-11-03 incident): no test reaches the real
~/.config/llm-gateway, by a default path, an inherited environment variable or an
absolute path, through file, SQLite or subprocess calls."""
import os
import pwd
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from llm_gateway.usage import UsageDB

REFUSED = "real gateway config directory"


def test_home_is_a_session_temp_dir():
    real = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    assert Path.home().resolve() != real
    assert Path.home().name.startswith("llmgw-test-home-")


def test_the_gateway_environment_is_dropped():
    left = {k for k in os.environ if k.startswith(("LLM_GATEWAY_", "LLMGW_")) and not k.startswith("LLMGW_TEST_")}
    assert left <= {"LLMGW_PORTAL_SESSIONS_DB", "LLMGW_SHELL_PYTHON"}      # the first set by conftest itself
    assert "SSH_AUTH_SOCK" not in os.environ


def test_the_real_config_dir_is_protected(ledger_guard):
    real = os.path.join(os.path.realpath(pwd.getpwuid(os.getuid()).pw_dir), ".config", "llm-gateway")
    assert real in ledger_guard


def _protect(ledger_guard, d):
    """As conftest registers the real directory: as written and resolved."""
    forms = {os.path.abspath(d), os.path.realpath(d)}
    ledger_guard.update(forms)
    return forms


@pytest.fixture
def protected(ledger_guard, tmp_path):
    d = tmp_path / "cfg"
    d.mkdir()
    forms = _protect(ledger_guard, d)
    yield d
    ledger_guard.difference_update(forms)
    assert not any(d.iterdir())                    # refused before anything was created


def test_file_calls_inside_a_protected_dir_are_refused(protected):
    f = protected / "config.toml"
    for call in (lambda: open(f, "w"), lambda: f.read_text(), lambda: f.touch(),
                 lambda: os.open(f, os.O_WRONLY | os.O_CREAT), lambda: os.listdir(protected),
                 lambda: os.remove(f), lambda: os.rename(protected.parent / "x", f)):
        with pytest.raises(RuntimeError, match=REFUSED):
            call()


def test_sqlite_inside_a_protected_dir_is_refused_in_every_spelling(protected):
    db = protected / "usage.db"
    encoded = str(db).replace("/cfg/", "/%63fg/")
    for args, kw in (((db,), {}), ((str(db),), {}), ((f"file:{db}?mode=rwc",), {"uri": True}),
                     ((f"file://localhost{db}",), {"uri": True}), ((f"file:{encoded}?mode=rwc",), {"uri": True})):
        with pytest.raises(RuntimeError, match=REFUSED):
            sqlite3.connect(*args, **kw)
    with pytest.raises(RuntimeError, match=REFUSED):
        UsageDB(db)


def test_subprocesses_naming_a_protected_dir_or_a_real_home_are_refused(protected):
    with pytest.raises(RuntimeError, match=REFUSED):
        subprocess.run([sys.executable, "-c", "pass", str(protected / "usage.db")], check=False)
    real_home = pwd.getpwuid(os.getuid()).pw_dir
    with pytest.raises(RuntimeError, match=REFUSED):
        subprocess.run([sys.executable, "-c", "pass"], env={"HOME": real_home}, check=False)


def test_a_symlinked_config_dir_is_protected_by_either_name(ledger_guard, tmp_path):
    target = tmp_path / "dotfiles" / "llm-gateway"
    target.mkdir(parents=True)
    link = tmp_path / "llm-gateway"
    link.symlink_to(target)
    forms = _protect(ledger_guard, link)
    try:
        for f in (link / "usage.db", target / "usage.db"):
            with pytest.raises(RuntimeError, match=REFUSED):
                sqlite3.connect(f)
            with pytest.raises(RuntimeError, match=REFUSED):
                open(f, "w")
    finally:
        ledger_guard.difference_update(forms)
    assert not any(target.iterdir())


def test_an_outward_symlink_inside_a_protected_dir_cannot_be_removed(ledger_guard, tmp_path):
    d = tmp_path / "cfg"
    d.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("x")
    (d / "out").symlink_to(outside)
    forms = _protect(ledger_guard, d)
    try:
        with pytest.raises(RuntimeError, match=REFUSED):
            os.remove(d / "out")
        with pytest.raises(RuntimeError, match=REFUSED):
            os.rename(d / "out", tmp_path / "moved")
    finally:
        ledger_guard.difference_update(forms)
    assert (d / "out").is_symlink() and outside.read_text() == "x"


def test_everything_else_is_untouched(tmp_path):
    sqlite3.connect(tmp_path / "elsewhere.db").close()
    sqlite3.connect(":memory:").close()
    (tmp_path / "f").write_text("x")
    assert subprocess.run([sys.executable, "-c", "pass"], check=False).returncode == 0
