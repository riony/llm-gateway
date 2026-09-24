"""Global test isolation (2026-09-07 incident: the test suite booted REAL PBS jobs).

OpenSSH's mux client connects to whatever master listens at ControlPath regardless
of the user@host given. Any test app built with the default control path therefore
executed on the production head through the standby gateway's live master. On
2026-09-07 two 1-GPU lab-a workers (59771 at 16:54, 59879 at 20:08) were
qsub'd by test runs of tests/test_routed_models.py, billed to PBS_PROJECT_COURSE_B,
and never served a request. The per-fixture fix in test_rbac.py did not cover
files that build their own app.

This autouse fixture makes it structurally impossible for ANY test to reach a
cluster: every SSHMaster method that leaves the process is replaced for the
whole session, and the default control path is pointed at a per-session temp
path. Tests that need a specific remote answer patch the *instance* on top.
"""
import tempfile
from pathlib import Path
import pytest
from unittest.mock import patch

_SOCK = Path(tempfile.mkdtemp(prefix="llmgw-tests-")) / "never-a-real-master.sock"


async def _start(self): pass
async def _check(self): return True
async def _stop(self): pass
async def _ensure_alive(self): return None
async def _exec(self, argv, **kw): return 255, "", "tests: no cluster (conftest isolation)"
async def _noop(self, *a, **kw): return None


@pytest.fixture(autouse=True, scope="session")
def _no_cluster_ever():
    import llm_gateway.ssh as ssh_mod
    import llm_gateway.config as cfg_mod
    with patch.object(ssh_mod.SSHMaster, "start", _start), \
         patch.object(ssh_mod.SSHMaster, "check", _check), \
         patch.object(ssh_mod.SSHMaster, "stop", _stop), \
         patch.object(ssh_mod.SSHMaster, "ensure_alive", _ensure_alive), \
         patch.object(ssh_mod.SSHMaster, "exec_remote", _exec), \
         patch.object(ssh_mod.SSHMaster, "open_forward", _noop), \
         patch.object(ssh_mod.SSHMaster, "cancel_forward", _noop), \
         patch.object(ssh_mod.SSHMaster, "control_path", str(_SOCK), create=True), \
         patch.object(cfg_mod.GatewayConfig, "ssh_master_path", str(_SOCK)):
        yield
