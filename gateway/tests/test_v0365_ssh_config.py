"""v0.3.65: [cluster] ssh_config_file, and ssh's own error when the master won't start.

2026-10-08 (external review of the v0.3.64 deploy): the STANDBY_HOST standby's SSH master
had failed every start since the 10-02 reboot -- 800 x "ssh master failed (rc=255)" and
nothing else, because the master's stderr went to /dev/null. Its sandboxed user unit
runs in a user namespace that maps only uid 1000, so root-owned files look owned by
nobody, and OpenSSH 10.2 refuses /etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf
("Bad owner or permissions") before connecting. `-F <user config>` skips the system
config; the failure text now reaches the log and /health.

The real SSHMaster.start() runs against a FAKE ssh on PATH (conftest stubs the class
for the session so no test can reach a cluster; a fresh module copy is used here).
"""
import asyncio
import importlib.util
import os
import sys
from unittest.mock import AsyncMock, patch

import pytest

import llm_gateway.ssh as ssh_mod
from llm_gateway.config import GatewayConfig, _apply
from test_rbac import client, test_env  # noqa: F401 (fixtures)

FAKE_SSH = """#!/bin/bash
echo "$@" >> "{log}"
case " $* " in
  *" -O check "*) [ -e "{up}" ] && exit 0 || exit 255 ;;
  *" -O exit "*)  rm -f "{up}"; exit 0 ;;
  *" -MNf "*)
    if [ -e "{broken}" ]; then
      echo "** WARNING: connection is not using a post-quantum key exchange algorithm." >&2
      echo "Bad owner or permissions on /etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf" >&2
      exit 255
    fi
    touch "{up}"; exit 0 ;;
esac
exit 0
"""


def _fresh_ssh_module():
    """An unpatched copy of llm_gateway.ssh (dataclasses need it in sys.modules)."""
    spec = importlib.util.spec_from_file_location("llm_gateway_ssh_fresh", ssh_mod.__file__)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fake_ssh(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"; bindir.mkdir()
    paths = {"log": tmp_path / "argv.log", "up": tmp_path / "master.up", "broken": tmp_path / "broken"}
    (bindir / "ssh").write_text(FAKE_SSH.format(**{k: str(v) for k, v in paths.items()}))
    (bindir / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:/usr/bin:/bin")         # the fake ssh, never a real one
    return paths


def test_the_option_is_parsed_and_defaults_off():
    cfg = GatewayConfig()
    assert cfg.ssh_config_file == ""
    _apply(cfg, {"cluster": {"ssh_config_file": "~/.ssh/config"}})
    assert cfg.ssh_config_file == os.path.expanduser("~/.ssh/config")


def test_every_ssh_call_carries_dash_f_only_when_set():
    on = ssh_mod.SSHMaster(user="u", host="h", control_path="/tmp/x.sock", config_file="/c/ssh_config")
    off = ssh_mod.SSHMaster(user="u", host="h", control_path="/tmp/x.sock")
    assert on._base_args()[:3] == ["ssh", "-F", "/c/ssh_config"]
    assert off._base_args()[:2] == ["ssh", "-o"] and "-F" not in off._base_args()


def test_a_failed_start_says_why_and_a_good_one_clears_it(fake_ssh, tmp_path):
    mod = _fresh_ssh_module()
    m = mod.SSHMaster(user="u", host="h", control_path=str(tmp_path / "m.sock"), config_file="/c/ssh_config")
    fake_ssh["broken"].touch()
    with pytest.raises(RuntimeError) as e:
        asyncio.run(m.start())
    assert "Bad owner or permissions on /etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf" in str(e.value)
    assert m.last_start_error.startswith("rc=255: Bad owner")         # the PQ banner is not the reason
    starts = [ln for ln in fake_ssh["log"].read_text().splitlines() if "-MNf" in ln]
    assert starts and all(ln.startswith("-F /c/ssh_config ") for ln in starts)
    fake_ssh["broken"].unlink()
    asyncio.run(m.start())
    assert m.last_start_error is None and fake_ssh["up"].exists()


def test_health_reports_the_last_start_error(client):
    ssh = client.app.state.ssh
    ssh.last_start_error = "rc=255: Bad owner or permissions on /etc/ssh/ssh_config.d/x.conf"
    try:
        with patch.object(ssh, "check", AsyncMock(return_value=False)):
            client.portal.call(client.app.state.probe_ssh)
        err = client.get("/health").json()["cluster"]["ssh_error"]
        assert err == ("control master check failed; last start: "
                       "rc=255: Bad owner or permissions on /etc/ssh/ssh_config.d/x.conf")
    finally:
        ssh.last_start_error = None
