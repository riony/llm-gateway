"""gateway-admin reads ONE config file (review of v0.8.10, 2026-11-10).

A stale dev `gateway/config.toml` (no `passive`) on both gateway hosts was read first when
gateway-admin ran from `gateway/`, so the standby guard never fired there. The resolver is now:
--config, else $LLM_GATEWAY_CONFIG, else ~/.config/llm-gateway/config.toml; never an implicit
./config.toml. Plan: an internal plan (A1-A9).
"""
from pathlib import Path

import pytest

from llm_gateway import admin
from llm_gateway.tokens import TokenStore

DSN = "postgresql://u@127.0.0.1:1/x"           # never reached: the guard refuses first


@pytest.fixture
def hosts(tmp_path, monkeypatch):
    """A fake HOME with a canonical config, a cwd holding a stale ./config.toml, a role file."""
    home = tmp_path / "home"
    (home / ".config" / "llm-gateway").mkdir(parents=True)
    cwd = tmp_path / "gateway"
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LLM_GATEWAY_CONFIG", raising=False)
    monkeypatch.delenv("LLM_GATEWAY_TOKENS_FILE", raising=False)
    monkeypatch.delenv("LLMGW_PG_DSN", raising=False)
    monkeypatch.chdir(cwd)
    role = home / ".config" / "llm-gateway" / "role"
    monkeypatch.setattr(admin, "ROLE_FILE", role)

    class H:
        canonical = home / ".config" / "llm-gateway" / "config.toml"
        real_tokens = home / ".config" / "llm-gateway" / "tokens.json"
        stale = cwd / "config.toml"
        stale_tokens = cwd / "stale-tokens.json"

        def write(self, passive: bool, *, role_text: str = "", stale_passive=None, extra=""):
            self.canonical.write_text(
                f"[gateway]\npassive = {'true' if passive else 'false'}\n"
                f"[auth]\ntokens_file = \"{self.real_tokens}\"\n"
                f"[postgres]\ndsn = \"postgresql://canonical@127.0.0.1:1/real\"\n{extra}")
            if stale_passive is None:          # the June dev file: no passive, no [postgres]
                self.stale.write_text("[gateway]\nbind_port = 8080\n[auth]\ntokens = []\n")
            else:
                self.stale.write_text(f"[gateway]\npassive = {'true' if stale_passive else 'false'}\n"
                                      f"[auth]\ntokens_file = \"{self.stale_tokens}\"\n"
                                      f"[postgres]\ndsn = \"postgresql://stale@127.0.0.1:1/stale\"\n")
            if role_text:
                role.write_text(role_text + "\n")
    return H()


def _users(path: Path) -> list:
    return sorted(r.user for r in TokenStore(path).list_all()) if path.exists() else []


# A1: the v0.8.10 bypass. Fails on v0.8.10 (issue returns 0 and writes the token).
def test_a_stale_cwd_config_does_not_defeat_the_standby_guard(hosts, capsys):
    hosts.write(passive=True, role_text="passive")
    assert admin.main(["issue", "--user", "x"]) == 2
    assert admin.main(["revoke", "--user", "x", "--yes"]) == 2
    assert admin.main(["pg-backfill", "--dsn", DSN]) == 2
    assert admin.main(["pg-audit-reconcile", "--dsn", DSN]) == 2
    err = capsys.readouterr().err
    assert err.count("REFUSED") == 4
    assert _users(hosts.real_tokens) == [] and _users(hosts.stale_tokens) == []


# A2: a passive file that is not the resolved config never vetoes a configured primary.
def test_a_passive_cwd_config_does_not_veto_the_primary(hosts):
    hosts.write(passive=False, stale_passive=True)
    assert admin.main(["issue", "--user", "alice"]) == 0
    assert _users(hosts.real_tokens) == ["alice"] and _users(hosts.stale_tokens) == []


# A3: the role file alone never refuses.
def test_a_stale_role_file_does_not_veto_the_primary(hosts):
    hosts.write(passive=False, role_text="passive")
    assert admin.main(["issue", "--user", "bob"]) == 0
    assert _users(hosts.real_tokens) == ["bob"]


# A4: an explicit choice that cannot be used is refused, not skipped.
@pytest.mark.parametrize("how", ["missing-flag", "bad-flag", "missing-env", "bad-env"])
def test_an_unusable_explicit_config_is_refused(hosts, monkeypatch, tmp_path, capsys, how):
    hosts.write(passive=False)
    target = tmp_path / ("missing.toml" if how.startswith("missing") else "bad.toml")
    if how.startswith("bad"):
        target.write_text("[gateway\npassive = ")
    argv = ["issue", "--user", "eve"]
    if how.endswith("flag"):
        argv = ["--config", str(target), *argv]
    else:
        monkeypatch.setenv("LLM_GATEWAY_CONFIG", str(target))
    assert admin.main(argv) == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err and str(target) in err
    assert _users(hosts.real_tokens) == []


# A5: an unparseable canonical config is refused (it used to be skipped silently).
def test_an_unparseable_canonical_config_is_refused(hosts, capsys):
    hosts.write(passive=True)
    hosts.canonical.write_text("[gateway]\npassive = tru\n")
    assert admin.main(["issue", "--user", "x"]) == 2
    assert "REFUSED" in capsys.readouterr().err
    assert _users(hosts.real_tokens) == [] and _users(hosts.stale_tokens) == []


# A6: tokens file, DSN and the parity cutoff come from the resolved config, not cwd.
def test_every_read_uses_the_resolved_config(hosts, monkeypatch):
    hosts.write(passive=False, stale_passive=False, extra='token_audit_since = "2026-11-10T11:16:00+08:00"\n')
    seen = {}

    def fake_parity(dsn, usage_db, tokens_path, audit_since=None):
        seen.update(dsn=dsn, tokens=Path(tokens_path), since=audit_since)
        return True
    import llm_gateway.db.backfill as bf
    monkeypatch.setattr(bf, "parity", fake_parity)
    assert admin.main(["pg-parity"]) == 0
    assert seen == {"dsn": "postgresql://canonical@127.0.0.1:1/real", "tokens": hosts.real_tokens,
                    "since": "2026-11-10T11:16:00+08:00"}
    # explicit overrides still win
    monkeypatch.setenv("LLMGW_PG_DSN", "postgresql://env@127.0.0.1:1/env")
    assert admin.main(["--tokens-file", str(hosts.stale_tokens), "pg-parity"]) == 0
    assert seen["dsn"] == "postgresql://env@127.0.0.1:1/env" and seen["tokens"] == hosts.stale_tokens


# A7: one NOTE when ./config.toml exists and is ignored; none when it is the explicit choice.
def test_an_ignored_cwd_config_is_named_once(hosts, capsys):
    hosts.write(passive=False)
    assert admin.main(["list"]) == 0
    assert capsys.readouterr().err.count("ignoring ./config.toml") == 1
    assert admin.main(["--config", "config.toml", "list"]) == 0
    assert "ignoring ./config.toml" not in capsys.readouterr().err


# A8: a promoted standby may change tokens (warning); mirror writers stay refused.
def test_a_promoted_standby(hosts, capsys):
    hosts.write(passive=True, role_text="active-promoted")
    assert admin.main(["issue", "--user", "carol"]) == 0
    assert "PROMOTED standby" in capsys.readouterr().err
    assert _users(hosts.real_tokens) == ["carol"]
    assert admin.main(["pg-backfill", "--dsn", DSN]) == 2
    assert admin.main(["pg-audit-reconcile", "--dsn", DSN]) == 2


# A9: subcommands that load the gateway config themselves get the resolved path.
def test_subcommands_receive_the_resolved_path(hosts, monkeypatch):
    hosts.write(passive=False)
    got = {}

    def capture(store, args):
        got["config"] = args.config
        return 0
    monkeypatch.setattr(admin, "cmd_list", capture)
    assert admin.main(["list"]) == 0
    assert got["config"] == str(hosts.canonical)


# No config anywhere (a developer machine): defaults, nothing refused.
def test_no_config_anywhere_uses_the_defaults(hosts, monkeypatch, tmp_path):
    monkeypatch.setattr(admin, "DEFAULT_TOKENS_FILE", tmp_path / "default-tokens.json")
    assert admin.main(["issue", "--user", "dev"]) == 0
    assert _users(tmp_path / "default-tokens.json") == ["dev"]


# Review r1 #1: a canonical entry that is there but unusable is refused, never "no config".
@pytest.mark.parametrize("how", ["dangling-symlink", "unreadable-dir"])
def test_a_broken_canonical_entry_is_refused(hosts, monkeypatch, tmp_path, capsys, how):
    monkeypatch.setattr(admin, "DEFAULT_TOKENS_FILE", tmp_path / "default-tokens.json")
    cfg_dir = hosts.canonical.parent
    if how == "dangling-symlink":
        hosts.canonical.symlink_to(tmp_path / "gone" / "config.toml")
    else:
        hosts.write(passive=True)
        cfg_dir.chmod(0o000)
    try:
        for argv in (["issue", "--user", "x"], ["pg-backfill", "--dsn", DSN], ["list"]):
            assert admin.main(argv) == 2
    finally:
        cfg_dir.chmod(0o700)
    err = capsys.readouterr().err
    assert err.count("REFUSED") == 3
    assert ("symlink whose target is missing" if how == "dangling-symlink" else "cannot be looked up") in err
    assert _users(tmp_path / "default-tokens.json") == [] and _users(hosts.stale_tokens) == []


# Review r1 notes 1 and 3: empty --config refused; empty $LLM_GATEWAY_CONFIG counts as unset.
def test_empty_config_values(hosts, monkeypatch, capsys):
    hosts.write(passive=True)
    assert admin.main(["--config", "", "issue", "--user", "x"]) == 2
    assert "--config is empty" in capsys.readouterr().err
    monkeypatch.setenv("LLM_GATEWAY_CONFIG", "")
    assert admin.main(["issue", "--user", "x"]) == 2          # the canonical (passive) config decides
    assert "passive = true" in capsys.readouterr().err
    assert _users(hosts.real_tokens) == []


# Review r1 note 1: the keys / worker-auth loaders get the resolved file, or an empty one,
# never the ignored ./config.toml.
@pytest.mark.parametrize("canonical", [True, False])
def test_config_loading_subcommands_never_fall_back_to_cwd(hosts, monkeypatch, canonical):
    import os
    import llm_gateway.config as config_mod
    if canonical:
        hosts.write(passive=False, stale_passive=True)
    else:
        hosts.stale.write_text("[gateway]\npassive = true\n")
    seen = []

    class Stop(Exception):
        pass

    def fake_load(path=None):
        seen.append(path)
        raise Stop
    monkeypatch.setattr(config_mod, "load", fake_load)
    for argv in (["worker-auth", "check"], ["keys", "check", "--group", "g"]):
        with pytest.raises(Stop):
            admin.main(argv)
    assert seen == [str(hosts.canonical) if canonical else os.devnull] * 2


# v0.8.12: a lookup error on the symlink TARGET (a parent directory without search permission,
# or a loop) is refused with exit 2, never a traceback. Path.exists() raised PermissionError
# here on Python 3.11/3.12 (admin.py: `path.is_symlink() and not path.exists()`).
@pytest.mark.parametrize("how", ["canonical", "flag", "env", "loop"])
def test_a_symlink_whose_target_cannot_be_looked_up_is_refused(hosts, monkeypatch, tmp_path, capsys, how):
    monkeypatch.setattr(admin, "DEFAULT_TOKENS_FILE", tmp_path / "default-tokens.json")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "config.toml").write_text("[gateway]\npassive = false\n")
    link = hosts.canonical if how in ("canonical", "loop") else tmp_path / "link.toml"
    if how == "loop":
        link.symlink_to(link)
    else:
        link.symlink_to(locked / "config.toml")
    if how == "flag":
        argvs = [["--config", str(link), *a] for a in (["issue", "--user", "x"], ["list"])]
    else:
        if how == "env":
            monkeypatch.setenv("LLM_GATEWAY_CONFIG", str(link))
        argvs = [["issue", "--user", "x"], ["pg-backfill", "--dsn", DSN], ["list"]]
    locked.chmod(0o000)
    try:
        for argv in argvs:
            assert admin.main(argv) == 2              # returned, so no exception escaped
    finally:
        locked.chmod(0o700)
    err = capsys.readouterr().err
    assert err.count("REFUSED") == len(argvs)
    assert "symlink whose target cannot be looked up" in err
    assert ("(OSError)" if how == "loop" else "(PermissionError)") in err
    assert _users(tmp_path / "default-tokens.json") == [] and _users(hosts.real_tokens) == []


# v0.8.12: `usage --merge` skips an absent file as before, but refuses one it cannot look up
# instead of a traceback (or, with os.path.exists, a silently incomplete report).
def test_usage_merge_absent_is_skipped_unreadable_is_refused(hosts, tmp_path, capsys):
    hosts.write(passive=False)
    assert admin.main(["usage", "--merge", str(tmp_path / "absent.db")]) == 0
    assert "(no usage rows match)" in capsys.readouterr().out
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "usage.db").write_bytes(b"")
    locked.chmod(0o000)
    try:
        assert admin.main(["usage", "--merge", str(locked / "usage.db")]) == 2
    finally:
        locked.chmod(0o700)
    out = capsys.readouterr()
    assert "ERROR: cannot look up" in out.err and "(PermissionError)" in out.err
    assert "(no usage rows match)" not in out.out


# v0.8.12: `audit` says "no audit trail yet" only when the trail is absent; an audit trail it
# cannot look up or read is an error (exit 2), not an empty trail and not a traceback. A tokens
# directory without search permission is refused before any subcommand (TokenStore construction).
@pytest.mark.parametrize("how", ["absent", "unreadable-file", "audit-link-into-locked-dir", "unsearchable-tokens-dir"])
def test_audit_distinguishes_absent_from_unreadable(hosts, tmp_path, capsys, how):
    hosts.write(passive=False)
    d = tmp_path / "tok"
    d.mkdir()
    tokens, audit = d / "tokens.json", d / "tokens.json.audit"
    line = '{"ts": "t", "actor": "a", "action": "issue"}\n'
    locked = None
    if how == "unreadable-file":
        audit.write_text(line)
        locked, mode = audit, 0o600
    elif how == "audit-link-into-locked-dir":
        (tmp_path / "locked").mkdir()
        (tmp_path / "locked" / "a.audit").write_text(line)
        audit.symlink_to(tmp_path / "locked" / "a.audit")
        locked, mode = tmp_path / "locked", 0o700
    elif how == "unsearchable-tokens-dir":
        audit.write_text(line)
        locked, mode = d, 0o700
    if locked is not None:
        locked.chmod(0o000)
    try:
        rc = admin.main(["--tokens-file", str(tokens), "audit"])
    finally:
        if locked is not None:
            locked.chmod(mode)
    out = capsys.readouterr()
    if how == "absent":
        assert rc == 0 and "(no audit trail yet" in out.out
        return
    assert rc == 2 and "(PermissionError)" in out.err and "(no audit trail yet" not in out.out
    if how == "unsearchable-tokens-dir":
        assert "REFUSED: cannot open the token store" in out.err
    else:
        assert "ERROR: cannot read the audit trail" in out.err
