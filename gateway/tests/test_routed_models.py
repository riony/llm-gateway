"""v0.3.15 route-only shared models (routed_models).

A group may ROUTE to a consented provider's live workers for models listed in
`serving.routed_models`, but may NEVER boot them — the provider's replacement
gap is the consumer's 503, not the consumer's GPU hours. This is what lets a
self-hosting group (own pbs_project) also consume shared endpoints without a
second group + second token per member (the lab-a merge, 2026-09-07).

Pins:
  - parser: routed_models accepts known non-bootable models, drops unknown /
    also-in-models / also-in-perpetual entries with warnings
  - aliases may point at routed_models targets (the lab-a default-group-medium
    alias would be rejected pre-v0.3.15: "not in group models")
  - request path: fast path routes to a provider worker; cold path raises 503
    naming the policy (never boots on the consumer's project)
  - _submit_inner refuses route-only models outright (belt-and-braces)
  - legacy semantics unchanged: consent-only sharing for same-project links
"""
import tempfile, shutil, os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, MagicMock
import pytest
from fastapi.testclient import TestClient
from starlette.responses import Response


# ---------------------------------------------------------------- fixtures

@pytest.fixture
def test_env():
    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"; models_dir.mkdir()
    groups_dir = tmpdir / "groups"; groups_dir.mkdir()
    tokens_file = tmpdir / "tokens.json"

    def model(name, project="PBS_PROJECT"):
        (models_dir / f"{name}.toml").write_text(f"""
[model]
name = "{name}"
[backend]
name = "sglang"
[pbs]
project = "{project}"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 1
ncpus = 32
mem = "250gb"
walltime = "12:00:00"
[gateway]
served_model_name = "{name}"
idle_timeout_minutes = 60
""")

    model("qwen3.6-35b-a3b-fp8", project="PBS_PROJECT_COURSE_B")   # self-hosted
    model("deepseek-v4-flash-0731")                            # provider's
    model("qwen3.8-27b-fp8")                                   # provider's

    # Consumer group: self-hosts its own model on its OWN project, and routes
    # to the provider's models via consented sharing (cross-project since
    # v0.3.15) — ONE group, ONE token per member.
    (groups_dir / "lab-a.toml").write_text("""
[group]
name = "lab-a"
pbs_project = "PBS_PROJECT_COURSE_B"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["qwen3.6-35b-a3b-fp8"]
routed_models = ["deepseek-v4-flash-0731", "qwen3.8-27b-fp8"]
shares_workers_with = ["gateway-admin"]
aliases = { default-group-medium = "deepseek-v4-flash-0731", default-group-small = "qwen3.8-27b-fp8" }
idle_timeout_minutes = 120
""")

    (groups_dir / "gateway-admin.toml").write_text("""
[group]
name = "gateway-admin"
pbs_project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["deepseek-v4-flash-0731", "qwen3.8-27b-fp8"]
shared_with = ["lab-a"]
idle_timeout_minutes = 120
""")

    config_toml = tmpdir / "config.toml"
    config_toml.write_text(f"""
[gateway]
bind_host = "127.0.0.1"
bind_port = 8080
[cluster]
user = "test"
host = "localhost"
[models]
dir = "{models_dir}"
[groups]
dir = "{groups_dir}"
[auth]
tokens_file = "{tokens_file}"
""")

    old_env = os.environ.get("LLM_GATEWAY_CONFIG")
    os.environ["LLM_GATEWAY_CONFIG"] = str(config_toml)

    from llm_gateway.config import load as load_config
    cfg = load_config(str(config_toml))
    store = cfg.token_store
    sl_token, _ = store.issue("prof_chng", group="lab-a", role="owner")
    admin_token, _ = store.issue("operator", group="gateway-admin", role="owner")

    yield {"cfg": cfg, "tokens": {"lab-a": sl_token, "provider": admin_token},
           "tmpdir": tmpdir}

    if old_env:
        os.environ["LLM_GATEWAY_CONFIG"] = old_env
    elif "LLM_GATEWAY_CONFIG" in os.environ:
        del os.environ["LLM_GATEWAY_CONFIG"]
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def client(test_env):
    from llm_gateway.main import build_app
    cfg = test_env["cfg"]

    import llm_gateway.usage as usage_mod
    _orig_init = usage_mod.UsageDB.__init__
    def _mock_init(self, path):
        import tempfile as _tf
        _orig_init(self, Path(_tf.mktemp(suffix=".db")))
    usage_mod.UsageDB.__init__ = _mock_init

    app = build_app(cfg)

    async def mock_start(self): pass
    async def mock_check(self): return True
    async def mock_stop(self): pass

    with patch("llm_gateway.ssh.SSHMaster.start", mock_start), \
         patch("llm_gateway.ssh.SSHMaster.check", mock_check), \
         patch("llm_gateway.ssh.SSHMaster.stop", mock_stop):
        with TestClient(app) as c:
            yield c
    usage_mod.UsageDB.__init__ = _orig_init


def hdr(token):
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------- parser

class TestRoutedModelsParsing:
    def test_valid_routed_models(self, test_env):
        g = test_env["cfg"].groups["lab-a"]
        assert g.routed_models == ("deepseek-v4-flash-0731", "qwen3.8-27b-fp8")
        assert g.models == ("qwen3.6-35b-a3b-fp8",)
        # the whole point: one group, both functions
        assert g.pbs_project == "PBS_PROJECT_COURSE_B"

    def test_alias_to_routed_target_resolves(self, test_env):
        g = test_env["cfg"].groups["lab-a"]
        assert g.aliases["default-group-medium"] == "deepseek-v4-flash-0731"
        assert g.aliases["default-group-small"] == "qwen3.8-27b-fp8"

    def test_cross_project_link_live(self, test_env):
        # consent-only since v0.3.15 — the dropped pbs_project match is why
        # this needed two groups before
        cfg = test_env["cfg"]
        assert cfg.shared_worker_groups("lab-a") == {"lab-a", "gateway-admin"}
        assert cfg.shared_worker_groups("gateway-admin") == {"gateway-admin"}

    def test_drop_unknown_and_collisions(self, test_env, caplog):
        gdir = test_env["cfg"].groups_dir
        (gdir / "lab-a.toml").write_text("""
[group]
name = "lab-a"
pbs_project = "PBS_PROJECT_COURSE_B"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["qwen3.6-35b-a3b-fp8"]
routed_models = ["no-such-model", "qwen3.6-35b-a3b-fp8", "qwen3.8-27b-fp8"]
idle_timeout_minutes = 120
""")
        test_env["cfg"].load_groups()
        g = test_env["cfg"].groups["lab-a"]
        assert g.routed_models == ("qwen3.8-27b-fp8",)
        assert g.models == ("qwen3.6-35b-a3b-fp8",)


# ---------------------------------------------------------------- request path

class TestRouteOnlyRequests:
    def test_models_list_shows_aliases(self, client, test_env):
        r = client.get("/v1/models", headers=hdr(test_env["tokens"]["lab-a"]))
        assert r.status_code == 200
        ids = {m["id"] for m in r.json()["data"]}
        assert "default-group-medium" in ids and "default-group-small" in ids

    def test_cold_path_503s_with_policy_message(self, client, test_env):
        """No ready provider worker and no pending boot → 503 route-only,
        NOT a cold boot on PBS_PROJECT_COURSE_B."""
        with patch("llm_gateway.workers.WorkerRegistry.find_ready",
                   new=AsyncMock(return_value=None)), \
             patch("llm_gateway.workers.WorkerRegistry.find_pending_submit",
                   new=AsyncMock(return_value=None)):
            r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["lab-a"]),
                            json={"model": "default-group-medium", "messages": [{"role": "user", "content": "hi"}],
                                  "max_tokens": 4})
        assert r.status_code == 503
        assert "route-only" in r.json()["detail"]
        assert "lab-a" in r.json()["detail"]

    def test_raw_served_name_gate(self, client, test_env):
        """v7.1 group-scope gate: raw glm-5.3 (provider model NOT in lab-a's
        models/routed_models) must 404 even though a consented provider runs it.
        This is the live-verified gap: pre-gate, lab-a could reach any
        gateway-admin worker by raw served name (glm-5.3 routed 200, 2026-09-07)."""
        r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["lab-a"]),
                        json={"model": "glm-5.3", "messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 4})
        assert r.status_code == 404

    def test_default_group_large_alias_404s(self, client, test_env):
        """default-group-large alias is not defined for lab-a — unknown model 404."""
        r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["lab-a"]),
                        json={"model": "default-group-large", "messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 4})
        assert r.status_code == 404

    def test_own_model_still_bootable(self, client, test_env):
        """Gate must not lock the group out of its OWN bootable models."""
        r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["lab-a"]),
                        json={"model": "qwen3.6-35b-a3b-fp8", "messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 4})
        assert r.status_code != 404  # proceeds to boot/route path

    def test_provider_member_can_use_own_models(self, client, test_env):
        """gateway-admin member (group lists the provider models) stays ungated."""
        r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["provider"]),
                        json={"model": "deepseek-v4-flash-0731", "messages": [{"role": "user", "content": "hi"}],
                                  "max_tokens": 4})
        assert r.status_code != 404

    def test_fast_path_routes_to_provider_worker(self, client, test_env):
        """Provider's worker is ready → request passes through, no boot."""
        from llm_gateway.workers import WorkerInfo, LocalForward
        w = WorkerInfo(jobid="51755.PBS_SERVER", model="deepseek-v4-flash-0731",
                       served_model_name="deepseek-v4-flash-0731", host="10.0.0.9",
                       port=30000, state="ready",
                       started_at="2026-09-05T09:00:00+08:00", last_activity=1,
                       idle_timeout_minutes=0, walltime_seconds=0,
                       group="gateway-admin", reg_file="51755.json")
        fwd = LocalForward(local_port=39999, served_name="deepseek-v4-flash-0731", worker=w)
        with patch("llm_gateway.main.proxy_passthrough",
                   new=AsyncMock(return_value=Response("PASSED-THROUGH"))), \
             patch("llm_gateway.workers.WorkerRegistry.find_ready",
                   new=AsyncMock(return_value=w)), \
             patch("llm_gateway.workers.WorkerRegistry._open_forward",
                   new=AsyncMock(return_value=fwd)):
            r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["lab-a"]),
                            json={"model": "default-group-medium", "messages": [{"role": "user", "content": "hi"}],
                                  "max_tokens": 1})
        assert r.status_code == 200
        assert r.text == "PASSED-THROUGH"  # routed through, never booted

    def test_submit_refuses_route_only(self, test_env):
        """_submit_inner must refuse to boot a routed model on the consumer's
        project even if some future caller bypasses the request path."""
        from llm_gateway.workers import WorkerRegistry
        cfg = test_env["cfg"]
        ssh = SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", "")))
        reg = WorkerRegistry(cfg=cfg, ssh=ssh)
        spec = cfg.models["deepseek-v4-flash-0731"]
        group = cfg.groups["lab-a"]
        with pytest.raises(RuntimeError, match="route-only"):
            import asyncio
            asyncio.run(reg._submit_inner(spec, group))


# ---------------------------------------------------------------- legacy unchanged

class TestLegacySemantics:
    def test_same_project_sharing_still_works(self, test_env):
        """default-group/lab-b-style same-project links must be unaffected."""
        gdir = test_env["cfg"].groups_dir
        # provider must consent to the new consumer too
        admin = (gdir / "gateway-admin.toml").read_text()
        (gdir / "gateway-admin.toml").write_text(
            admin.replace('shared_with = ["lab-a"]',
                          'shared_with = ["lab-a", "lab-b"]'))
        (gdir / "lab-b.toml").write_text("""
[group]
name = "lab-b"
pbs_project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = []
shares_workers_with = ["gateway-admin"]
idle_timeout_minutes = 120
""")
        test_env["cfg"].load_groups()
        assert test_env["cfg"].shared_worker_groups("lab-b") == {"lab-b", "gateway-admin"}


# ---------------------------------------------------------------- helpers

def test_boot_group_for_sentinels(test_env):
    from llm_gateway.main import _boot_group_for, _ROUTE_ONLY
    cfg = test_env["cfg"]
    spec_routed = cfg.models["deepseek-v4-flash-0731"]
    spec_own = cfg.models["qwen3.6-35b-a3b-fp8"]
    ctx = SimpleNamespace(group="lab-a")

    assert _boot_group_for(cfg, ctx, spec_own) is cfg.groups["lab-a"]
    assert _boot_group_for(cfg, ctx, spec_routed) is _ROUTE_ONLY
    ctx_none = SimpleNamespace(group=None)
    assert _boot_group_for(cfg, ctx_none, spec_routed) is None
