"""v0.9.2: [gateway] split_launch = false keeps a model's 1 x 8-GPU launches on one node.

Package A (2026-12-14): with no whole SCHEDULER_QUEUE_DEDICATED node free, the pre-walltime renewal of glm-5.3
would have been admitted as the launcher's 2 x 4 split, a shape glm-5.3 has never run in. A model
that sets split_launch = false is never admitted as a split, and its submit always tells the
launcher --no-split, so the launcher's own probe cannot choose the split either.
No cluster: PBS output is replayed; the launcher is not run.
"""
import asyncio
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_gateway import config as C
from llm_gateway.workers import WorkerRegistry
from test_rbac import test_env  # noqa: F401
from test_v0359_admission_preflight import _check, _group, _reg
from test_v0360_enforce_readiness import _node

REPO = Path(__file__).resolve().parents[2]
HALF = json.dumps({"nodes": {"node06": _node(4, 48, 1024), "node07": _node(4, 48, 1024)}})
FULL = json.dumps({"nodes": {"node06": _node(8, 100, 2048)}})


def _run(c):
    return asyncio.run(c)


def _spec8(tmp_path, split_launch=True):
    t = tmp_path / "glm8.toml"
    t.write_text('[model]\nname="glm8"\n[pbs]\nnodes=1\ngpus_per_node=8\nncpus=96\nmem="2000gb"\n')
    return SimpleNamespace(name="glm8", served_name="glm8", toml_path=t, split_launch=split_launch)


def test_a_model_that_forbids_the_split_is_not_admitted_as_one(tmp_path):
    allowed = _run(_reg(nodes=HALF).pbs_capacity(_spec8(tmp_path), _group(project="PBS_PROJECT")))
    assert allowed["facts"]["launch_shape"] == "split"                      # unchanged default
    cap = _run(_reg(nodes=HALF).pbs_capacity(_spec8(tmp_path, False), _group(project="PBS_PROJECT")))
    assert cap["decision"] == "refused" and cap["facts"]["split_eligible"] is False
    assert cap["facts"]["launch_shape"] is None
    assert "split" not in _check(cap, "no_node")["detail"]
    whole = _run(_reg(nodes=FULL).pbs_capacity(_spec8(tmp_path, False), _group(project="PBS_PROJECT")))
    assert whole["decision"] == "allowed" and whole["facts"]["launch_shape"] == "single"


def _submit_cmd(test_env, verdict, split_launch):
    cfg = test_env["cfg"]
    spec = dataclasses.replace(cfg.models["glm-5.2"], split_launch=split_launch)
    grp = dataclasses.replace(cfg.groups["cs101"], models=("glm-5.2",), routed_models=(), placement="separate")
    reg = WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "90001.PBS_SERVER\n", ""))))
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.claim_submit_marker = AsyncMock(side_effect=lambda s: {"gateway_id": "g", "served": s})
    reg._admission_check = AsyncMock(return_value=verdict)
    reg._pick_pinned_host = AsyncMock(return_value=None)
    _run(reg._submit_inner(spec, grp))
    return next(c.args[0][-1] for c in reg.ssh.exec_remote.call_args_list if "worker_submit.sh" in c.args[0][-1])


@pytest.mark.parametrize("verdict", [
    None,                                                                    # admission off
    {"decision": "unknown", "facts": None},                                  # capacity unknown
    {"decision": "allowed", "facts": {"launch_shape": None, "split_eligible": False}},
    {"decision": "allowed", "facts": {"launch_shape": "single", "split_eligible": False}},
])
def test_the_submit_always_tells_the_launcher_no_split(test_env, verdict):
    cmd = _submit_cmd(test_env, verdict, split_launch=False)
    assert " --no-split" in cmd and "--force-split" not in cmd


def test_default_models_keep_the_v0360_behaviour(test_env):
    assert "split" not in _submit_cmd(test_env, None, split_launch=True).replace("worker_submit", "")


def test_the_toml_key_is_parsed_and_validated(tmp_path):
    base = ('[model]\nname="m8"\n[backend]\nname="sglang"\n[pbs]\nnodes=1\ngpus_per_node=8\n'
            'ncpus=96\nmem="2000gb"\nwalltime="12:00:00"\n[gateway]\nidle_timeout_minutes=20\n')
    p = tmp_path / "m8.toml"
    p.write_text(base)
    assert C._parse_model_toml(p).split_launch is True
    p.write_text(base + "split_launch = false\n")
    assert C._parse_model_toml(p).split_launch is False
    p.write_text(base + 'split_launch = "no"\n')
    with pytest.raises(ValueError, match="split_launch"):
        C._parse_model_toml(p)


def test_glm_5_3_is_never_launched_split():
    assert C._parse_model_toml(REPO / "models" / "glm-5.3.toml").split_launch is False


def test_a_refused_unverified_renewal_is_a_deferral_and_alerts(tmp_path):
    """Integrated review of v0.9.2, B1: glm-5.3 renews on the plain (unverified) path. With the split
    forbidden and no whole node, every pass is refused; that must reach /health.replacements and
    alert after _PREWALLTIME_DEFERRAL_ALERT_AFTER passes, as the verified path always did."""
    from unittest.mock import MagicMock
    from llm_gateway import verification as V
    from llm_gateway import workers as W
    from test_replacement_verification import _near_walltime, configured
    reg, old, _ = configured(tmp_path)
    reg.cfg.replacement_verification = V.Settings(enabled=False)          # the plain path
    _near_walltime(reg, old)
    reg.claim_submit_marker = AsyncMock(return_value={"gateway_id": "g", "served": "glm-5.3"})
    reg.release_submit_marker = AsyncMock(return_value=True)
    reg._track_claim = MagicMock()
    reg._submit = AsyncMock(side_effect=RuntimeError(
        "not submitting a worker for glm-5.3: no free node in queue SCHEDULER_QUEUE_DEDICATED with 8 GPUs"))
    after = W.WorkerRegistry._PREWALLTIME_DEFERRAL_ALERT_AFTER

    async def go():
        for n in range(1, after + 1):
            assert await reg._maybe_submit_replacements() == 0
            d = reg.replacements_status(public=True)["90000"]
            assert d["phase"] == "prewalltime_deferred" and d["count"] == n and "no free node" in d["error"]
            assert ("alert" in d) == (n >= after)
        assert "with no successor" in d["alert"]
        reg._submit = AsyncMock(return_value="90002.PBS_SERVER")
        assert await reg._maybe_submit_replacements() == 1
        assert "90000" not in reg._prewalltime_deferrals
    _run(go())
