"""scripts/ops/llmgw-renew-tls (v0.3.66): daily expiry check and `tailscale cert` renewal.

2026-10-12: the STANDBY_HOST standby's tailscale cert would have expired on 10-16 and nothing
renewed it (file-based `tailscale cert` installs must be renewed by their owner); gateway-a's
commercial wildcard expires 10-17 and can only be alarmed on. Fakes: `tailscale` issues
openssl self-signed pairs; the release checkout is a temp git repo whose `llm-gateway-ctl
handover` starts `openssl s_server` with the installed pair (the "gateway").
"""
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/ops/llmgw-renew-tls"
HOST = "standby.example.ts.net"
pytestmark = pytest.mark.skipif(not shutil.which("openssl"), reason="needs openssl")


def _pair(d: Path, name: str, days: int, cn: str = HOST) -> None:
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes",
                    "-keyout", str(d / f"{name}.key"), "-out", str(d / f"{name}.crt"), "-days", str(days),
                    "-subj", f"/CN={cn}"], check=True, capture_output=True)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(tmp_path, port, cfgdir):
    """(Re)start the fake gateway: openssl s_server with the pair currently on disk."""
    pid = tmp_path / "srv.pid"
    if pid.exists():
        subprocess.run(["kill", pid.read_text().strip()], capture_output=True)
        time.sleep(0.3)
    p = subprocess.Popen(["openssl", "s_server", "-quiet", "-accept", str(port), "-cert", str(cfgdir / "tls.crt"),
                          "-key", str(cfgdir / "tls.key")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pid.write_text(str(p.pid))
    time.sleep(0.8)


@pytest.fixture
def env(tmp_path):
    cfgdir = tmp_path / "cfg"; cfgdir.mkdir()
    _pair(cfgdir, "tls", days=10)                                       # 10 days left: renewal due
    port = _free_port()
    (cfgdir / "config.toml").write_text(
        f'[gateway]\nbind_port = {port}\n[tls]\ncert_file = "{cfgdir}/tls.crt"\nkey_file = "{cfgdir}/tls.key"\n')
    bindir = tmp_path / "bin"; bindir.mkdir()
    (bindir / "tailscale").write_text(f"""#!/bin/bash
# fake: tailscale cert --cert-file C --key-file K HOST
echo x >> "{tmp_path}/ts-calls"
C=$3; K=$5; H=$6
DAYS=$(cat "{tmp_path}/ts-days" 2>/dev/null || echo 80)
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout "$K" -out "$C" -days "$DAYS" -subj "/CN=$H" 2>/dev/null
[ -e "{tmp_path}/ts-mismatch" ] && openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$K" 2>/dev/null
exit 0
""")
    (bindir / "tailscale").chmod(0o755)
    # the approved release checkout: the gateway's own fingerprint module + one runtime file
    repo = tmp_path / "checkout"; (repo / "scripts/ops").mkdir(parents=True)
    (repo / "gateway/llm_gateway").mkdir(parents=True)
    for f in ("__init__.py", "fingerprint.py"):
        shutil.copy(REPO / "gateway/llm_gateway" / f, repo / "gateway/llm_gateway" / f)
    (repo / "gateway/runtime-fingerprint.paths").write_text("runtime.py\n")
    (repo / "runtime.py").write_text("RELEASED = True\n")
    (repo / "README.md").write_text("docs\n")
    (repo / "scripts/ops/llm-gateway-ctl").write_text(f"""#!/bin/bash
echo "$@" >> "{tmp_path}/ctl-calls"
[ -e "{tmp_path}/ctl-broken" ] && exit 0          # 'succeeds' but restarts nothing
[ -e "{tmp_path}/srv.pid" ] && kill $(cat "{tmp_path}/srv.pid") 2>/dev/null && sleep 0.3
openssl s_server -quiet -accept {port} -cert "{cfgdir}/tls.crt" -key "{cfgdir}/tls.key" >/dev/null 2>&1 &
echo $! > "{tmp_path}/srv.pid"; sleep 0.8
""")
    (repo / "scripts/ops/llm-gateway-ctl").chmod(0o755)
    g = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *a],
                                  check=True, capture_output=True)
    g("init", "-q"); g("add", "."); g("commit", "-q", "-m", "release"); g("tag", "v0.0.1")
    _serve(tmp_path, port, cfgdir)                                       # the gateway serves the installed pair
    e = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "LLM_GATEWAY_CONFIG": str(cfgdir / "config.toml"),
         "LLMGW_REPO": str(repo), "TAILSCALE": str(bindir / "tailscale")}
    yield {"tmp": tmp_path, "cfg": cfgdir, "repo": repo, "env": e, "g": g, "port": port}
    pid = tmp_path / "srv.pid"
    if pid.exists():
        subprocess.run(["kill", pid.read_text().strip()], capture_output=True)


def run(env, *args):
    return subprocess.run([str(SCRIPT), *args], env=env["env"], capture_output=True, text=True, timeout=90)


def fp(p):
    return subprocess.run(["openssl", "x509", "-noout", "-fingerprint", "-sha256", "-in", str(p)],
                          capture_output=True, text=True).stdout


def served(env):
    out = subprocess.run(f"echo | openssl s_client -connect 127.0.0.1:{env['port']} -servername {HOST} 2>/dev/null"
                         " | openssl x509 -noout -fingerprint -sha256", shell=True, capture_output=True, text=True)
    return out.stdout


def test_far_from_expiry_does_nothing(env):
    _pair(env["cfg"], "tls", days=60)
    _serve(env["tmp"], env["port"], env["cfg"])
    r = run(env)
    assert r.returncode == 0 and "valid for" in r.stdout, r.stderr
    assert not (env["tmp"] / "ts-calls").exists() and not (env["tmp"] / "ctl-calls").exists()


def test_renews_validates_archives_installs_hands_over_and_verifies(env):
    before = fp(env["cfg"] / "tls.crt")
    r = run(env)
    assert r.returncode == 0, r.stderr
    assert "served on" in r.stdout and fp(env["cfg"] / "tls.crt") != before
    assert served(env) == fp(env["cfg"] / "tls.crt")
    archived = list((env["cfg"] / "archive").glob("tls.crt.*"))
    assert len(archived) == 1 and fp(archived[0]) == before
    assert oct((env["cfg"] / "tls.key").stat().st_mode & 0o777) == "0o600"
    assert (env["tmp"] / "ctl-calls").read_text().strip() == "handover"


def test_check_only_alarms_and_changes_nothing(env):
    before = fp(env["cfg"] / "tls.crt")
    r = run(env, "--check-only")
    assert r.returncode == 1 and "renew it now" in r.stderr
    assert fp(env["cfg"] / "tls.crt") == before and not (env["tmp"] / "ts-calls").exists()


def test_a_mismatched_renewal_is_refused_untouched(env):
    (env["tmp"] / "ts-mismatch").touch()
    before = fp(env["cfg"] / "tls.crt")
    r = run(env)
    assert r.returncode == 1 and "does not match" in r.stderr
    assert fp(env["cfg"] / "tls.crt") == before and not (env["cfg"] / "archive").exists()


def test_a_renewal_that_does_not_extend_is_refused(env):
    (env["tmp"] / "ts-days").write_text("5")
    r = run(env)
    assert r.returncode == 1 and "does not expire later" in r.stderr


# review of 5f9f87f (2026-10-12) -----------------------------------------------
def test_a_failed_handover_never_turns_green(env):
    """The reviewer's case: the hand-over 'succeeds' but the gateway keeps the old pair.
    That run fails; every later run keeps failing until the installed cert is served."""
    (env["tmp"] / "ctl-broken").touch()
    old_served = served(env)
    r1 = run(env)
    assert r1.returncode == 1 and "still does not serve" in r1.stderr
    r2 = run(env)                                                     # file is fresh now, but not served
    assert r2.returncode == 1 and "not served" in r2.stderr
    assert served(env) == old_served
    (env["tmp"] / "ctl-broken").unlink()                              # hand-over works again
    r3 = run(env)
    assert r3.returncode == 0, r3.stderr
    assert served(env) == fp(env["cfg"] / "tls.crt") != old_served


def test_dirty_runtime_at_the_release_installs_nothing(env):
    (env["repo"] / "runtime.py").write_text("RELEASED = False\n")       # uncommitted runtime edit
    before = fp(env["cfg"] / "tls.crt")
    r = run(env)
    assert r.returncode == 1 and "nothing was installed" in r.stderr and "do not match release v0.0.1" in r.stderr
    assert fp(env["cfg"] / "tls.crt") == before and not (env["tmp"] / "ts-calls").exists()
    assert not (env["tmp"] / "ctl-calls").exists()


def test_an_installed_but_unserved_cert_is_handed_over_only_from_a_release(env):
    _pair(env["cfg"], "tls", days=60)                                # installed by hand, not served
    (env["repo"] / "runtime.py").write_text("RELEASED = False\n")
    r = run(env)
    assert r.returncode == 1 and "not served" in r.stderr and not (env["tmp"] / "ctl-calls").exists()
    (env["repo"] / "runtime.py").write_text("RELEASED = True\n")
    r = run(env)
    assert r.returncode == 0, r.stderr
    assert served(env) == fp(env["cfg"] / "tls.crt")


def test_docs_only_commits_after_the_release_are_fine(env):
    """The real workstation checkout: HEAD = release + docs commits (no exact tag)."""
    (env["repo"] / "README.md").write_text("more docs\n")
    env["g"]("commit", "-qam", "docs")
    env["g"]("tag", "vnext-docs")                                     # not a vX.Y.Z release: ignored
    r = run(env)
    assert r.returncode == 0, r.stderr
    assert "release v0.0.1" in r.stdout


def test_unreleased_runtime_commits_are_refused(env):
    (env["repo"] / "runtime.py").write_text("RELEASED = 'later'\n")
    env["g"]("commit", "-qam", "runtime change after the release")
    r = run(env)
    assert r.returncode == 1 and "do not match release v0.0.1" in r.stderr
    assert not (env["tmp"] / "ts-calls").exists()


def test_a_gateway_that_cannot_be_read_is_reported_not_touched(env):
    subprocess.run(["kill", (env["tmp"] / "srv.pid").read_text().strip()], capture_output=True)
    time.sleep(0.3)
    r = run(env)
    assert r.returncode == 1 and "cannot read the certificate served" in r.stderr
    assert not (env["tmp"] / "ctl-calls").exists() and not (env["tmp"] / "ts-calls").exists()
