"""v0.3.29: rollback hold marker for the deploy cron (scripts/ops/llm-gateway-deploy-hold.sh).
A wrong release condition would silently stop every future deploy, so both
branches are exercised here through bash."""
import subprocess
from pathlib import Path

LIB = Path(__file__).resolve().parents[2] / "scripts" / "ops" / "llm-gateway-deploy-hold.sh"


def _sh(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", f". {LIB}\n{script}"], capture_output=True, text=True)


def test_hold_blocks_same_sha_and_releases_on_new_tag(tmp_path):
    f = tmp_path / "deploy-hold"
    assert _sh(f'deploy_hold_active {f} aaa').returncode == 1          # no marker: no hold
    assert _sh(f'deploy_hold_write {f} aaa v9.9.9').returncode == 0
    assert f.read_text().split()[0:2] == ["aaa", "v9.9.9"]
    assert _sh(f'deploy_hold_active {f} aaa').returncode == 0          # same failed sha: held
    assert f.exists()
    assert _sh(f'deploy_hold_active {f} bbb').returncode == 1          # newest tag moved: released
    assert not f.exists()                                               # and the marker is gone
    assert _sh(f'deploy_hold_active {f} aaa').returncode == 1          # no resurrection


def test_pull_script_sources_the_hold_library():
    pull = (LIB.parent / "llm-gateway-pull").read_text()
    assert "llm-gateway-deploy-hold.sh" in pull and "deploy_hold_active" in pull and "deploy_hold_write" in pull
    assert subprocess.run(["bash", "-n", str(LIB.parent / "llm-gateway-pull")]).returncode == 0
