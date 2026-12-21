"""scripts/ops/llmgw-install-public-cert (2026-10-12): the bash harness next to this file
builds a throwaway CA, a fake gateway (openssl s_server) and a fake tagged checkout, and
runs every refusal, the dry runs, a failed hand-over with its rollback, and a full apply.
Nothing outside its temp dir is touched."""
import shutil
import subprocess
from pathlib import Path

import pytest

HARNESS = Path(__file__).with_name("install_public_cert_harness.sh")
pytestmark = pytest.mark.skipif(not (shutil.which("openssl") and shutil.which("git")),
                                reason="needs openssl and git")


def test_install_public_cert_harness():
    p = subprocess.run(["bash", str(HARNESS)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert "16 passed, 0 failed" in p.stdout, p.stdout[-3000:]
