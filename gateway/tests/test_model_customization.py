"""Tests for model deployment customization and performance metrics dashboard."""
import tempfile, shutil, os, json
from pathlib import Path
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def test_env():
    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"
    groups_dir = tmpdir / "groups"
    models_dir.mkdir()
    groups_dir.mkdir()
    tokens_file = tmpdir / "tokens.json"

    (models_dir / "qwen3.5-9b.toml").write_text("""
[model]
name = "qwen3.5-9b"
weights_dir = "/data/qwen"
[backend]
name = "sglang"
container = "/opt/sglang.sif"
[pbs]
project = "test"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 1
ncpus = 12
mem = "100gb"
walltime = "12:00:00"
[backend_args]
tensor_parallel_size = 1
max_model_len = 32768
gpu_memory_utilization = 0.90
[gateway]
served_model_name = "qwen3.5-9b"
idle_timeout_minutes = 60
""")

    (models_dir / "qwen3.5-9b-vllm.toml").write_text("""
[model]
name = "qwen3.5-9b-vllm"
weights_dir = "/data/qwen"
[backend]
name = "vllm"
container = "/opt/vllm.sif"
[pbs]
project = "test"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 1
ncpus = 12
mem = "100gb"
walltime = "12:00:00"
[backend_args]
tensor_parallel_size = 1
max_model_len = 32768
gpu_memory_utilization = 0.90
[gateway]
served_model_name = "qwen3.5-9b-vllm"
idle_timeout_minutes = 60
""")

    (groups_dir / "gateway-admin.toml").write_text("""
[group]
name = "gateway-admin"
pbs_project = "test"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["qwen3.5-9b"]
idle_timeout_minutes = 60
""")

    (groups_dir / "demo-lab.toml").write_text("""
[group]
name = "demo-lab"
pbs_project = "demo"
queue = "SCHEDULER_QUEUE"
max_monthly_tokens = 1000000
[cluster]
ssh_user = "demo"
ssh_key = ""
[serving]
models = ["qwen3.5-9b", "qwen3.5-9b-vllm"]
idle_timeout_minutes = 30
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
tokens = ["dev-token"]
tokens_file = "{tokens_file}"
""")

    old_env = os.environ.get("LLM_GATEWAY_CONFIG")
    os.environ["LLM_GATEWAY_CONFIG"] = str(config_toml)

    from llm_gateway.config import load as load_config
    cfg = load_config(str(config_toml))

    store = cfg.token_store
    sa_token, _ = store.issue("operator", group="gateway-admin", role="owner")
    po_token, _ = store.issue("prof", group="demo-lab", role="owner")
    m_token, _ = store.issue("student", group="demo-lab", role="member")

    yield {
        "cfg": cfg,
        "tokens": {"superadmin": sa_token, "owner": po_token, "member": m_token},
        "tmpdir": tmpdir,
    }

    if old_env:
        os.environ["LLM_GATEWAY_CONFIG"] = old_env
    elif "LLM_GATEWAY_CONFIG" in os.environ:
        del os.environ["LLM_GATEWAY_CONFIG"]
    shutil.rmtree(tmpdir, ignore_errors=True)


def hdr(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client(test_env):
    from llm_gateway.main import build_app
    cfg = test_env["cfg"]
    # Patch UsageDB to use a temp path so tests work on read-only filesystems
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


class TestModelListing:
    """Test the /v1/admin/models endpoint with backend info."""

    def test_sa_list_models(self, client, test_env):
        r = client.get("/v1/admin/models", headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        models = r.json()["models"]
        assert len(models) >= 2
        # Check backend info is present
        qwen = [m for m in models if m["name"] == "qwen3.5-9b"][0]
        assert qwen["backend"] == "sglang"
        assert "available_backends" in qwen
        assert "vllm" in qwen["available_backends"]

    def test_owner_list_models(self, client, test_env):
        r = client.get("/v1/admin/models", headers=hdr(test_env["tokens"]["owner"]))
        assert r.status_code == 200

    def test_member_list_models_403(self, client, test_env):
        r = client.get("/v1/admin/models", headers=hdr(test_env["tokens"]["member"]))
        assert r.status_code == 403


class TestModelOverrides:
    """Test setting/clearing per-group model overrides."""

    def test_set_override(self, client, test_env):
        """Owner sets custom_args override for a model in their group."""
        r = client.put("/v1/admin/models/qwen3.5-9b/overrides",
                       headers=hdr(test_env["tokens"]["owner"]),
                       json={"overrides": {"max_model_len": 16384, "custom_args": "--enable-prefix-caching"}})
        assert r.status_code == 200
        assert r.json()["model"] == "qwen3.5-9b"
        # Verify it was written to the group TOML
        gspec = test_env["cfg"].groups.get("demo-lab")
        assert "qwen3.5-9b" in gspec.model_overrides
        assert gspec.model_overrides["qwen3.5-9b"]["max_model_len"] == 16384

    def test_set_override_shows_in_models_list(self, client, test_env):
        # Set override first
        client.put("/v1/admin/models/qwen3.5-9b/overrides",
                   headers=hdr(test_env["tokens"]["owner"]),
                   json={"overrides": {"max_model_len": 16384}})
        # List models — should show the override
        r = client.get("/v1/admin/models", headers=hdr(test_env["tokens"]["owner"]))
        assert r.status_code == 200
        qwen = [m for m in r.json()["models"] if m["name"] == "qwen3.5-9b"][0]
        assert "group_overrides" in qwen
        assert qwen["group_overrides"]["max_model_len"] == 16384

    def test_clear_override(self, client, test_env):
        # Set first
        client.put("/v1/admin/models/qwen3.5-9b/overrides",
                   headers=hdr(test_env["tokens"]["owner"]),
                   json={"overrides": {"max_model_len": 16384}})
        # Clear
        r = client.delete("/v1/admin/models/qwen3.5-9b/overrides",
                          headers=hdr(test_env["tokens"]["owner"]))
        assert r.status_code == 200
        gspec = test_env["cfg"].groups.get("demo-lab")
        assert "qwen3.5-9b" not in gspec.model_overrides

    def test_custom_args_sanitization(self, client, test_env):
        """Shell metacharacters in custom_args should be rejected."""
        r = client.put("/v1/admin/models/qwen3.5-9b/overrides",
                       headers=hdr(test_env["tokens"]["owner"]),
                       json={"overrides": {"custom_args": "rm -rf /; cat /etc/passwd"}})
        assert r.status_code == 400

    def test_custom_args_valid(self, client, test_env):
        """Valid custom args should be accepted."""
        r = client.put("/v1/admin/models/qwen3.5-9b/overrides",
                       headers=hdr(test_env["tokens"]["owner"]),
                       json={"overrides": {"custom_args": "--enable-prefix-caching --max-num-seqs 64"}})
        assert r.status_code == 200

    def test_owner_cannot_set_for_other_group(self, client, test_env):
        r = client.put("/v1/admin/models/qwen3.5-9b/overrides",
                       headers=hdr(test_env["tokens"]["owner"]),
                       json={"group": "gateway-admin", "overrides": {"max_model_len": 9999}})
        assert r.status_code == 403

    def test_sa_can_set_for_any_group(self, client, test_env):
        r = client.put("/v1/admin/models/qwen3.5-9b/overrides",
                       headers=hdr(test_env["tokens"]["superadmin"]),
                       json={"group": "demo-lab", "overrides": {"max_model_len": 99999}})
        assert r.status_code == 200
        gspec = test_env["cfg"].groups.get("demo-lab")
        # D16: 99999 exceeds the model TOML's 32768 -> clamped, reported
        assert gspec.model_overrides["qwen3.5-9b"]["max_model_len"] == 32768
        assert r.json()["clamped"]["max_model_len"] == {"requested": 99999, "applied": 32768}

    def test_model_not_in_group_serving_list(self, client, test_env):
        """Cannot set override for a model not in the group's serving list."""
        # qwen3.5-9b is NOT in gateway-admin's serving list (only in demo-lab)
        r = client.put("/v1/admin/models/qwen3.5-9b-vllm/overrides",
                       headers=hdr(test_env["tokens"]["superadmin"]),
                       json={"group": "gateway-admin", "overrides": {"max_model_len": 9999}})
        assert r.status_code == 400


class TestMetricsDashboard:
    """Test the /v1/admin/metrics endpoint."""

    def test_sa_metrics(self, client, test_env):
        r = client.get("/v1/admin/metrics", headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        data = r.json()
        assert "viewer" in data
        assert data["viewer"]["superadmin"] is True
        assert "models" in data
        assert "groups" in data
        assert "workers" in data
        assert "usage_by_model" in data
        assert "usage_by_user" in data
        assert "time_range" in data

    def test_owner_metrics_scoped(self, client, test_env):
        r = client.get("/v1/admin/metrics", headers=hdr(test_env["tokens"]["owner"]))
        assert r.status_code == 200
        data = r.json()
        assert data["viewer"]["superadmin"] is False
        assert data["viewer"]["group"] == "demo-lab"
        # Should only see demo-lab in groups
        assert all(g["name"] == "demo-lab" for g in data["groups"])

    def test_member_metrics_403(self, client, test_env):
        r = client.get("/v1/admin/metrics", headers=hdr(test_env["tokens"]["member"]))
        assert r.status_code == 403

    def test_metrics_has_backend_info(self, client, test_env):
        r = client.get("/v1/admin/metrics", headers=hdr(test_env["tokens"]["superadmin"]))
        models = r.json()["models"]
        qwen = [m for m in models if m["name"] == "qwen3.5-9b"][0]
        assert qwen["backend"] == "sglang"
        assert "max_model_len" in qwen
        assert "tensor_parallel_size" in qwen

    def test_metrics_has_budget_info(self, client, test_env):
        r = client.get("/v1/admin/metrics", headers=hdr(test_env["tokens"]["superadmin"]))
        groups = r.json()["groups"]
        demo = [g for g in groups if g["name"] == "demo-lab"][0]
        assert demo["max_monthly_tokens"] == 1000000
        assert "monthly_tokens_used" in demo
        assert "budget_used_pct" in demo

    def test_metrics_with_seeded_usage(self, client, test_env):
        """Seed usage rows and verify metrics returns them (catches row_factory bugs)."""
        db = client.app.state.usage_db
        import time as _time
        now = int(_time.time())
        # Seed 3 usage rows
        db.record(user="prof", group="demo-lab", token_prefix="lgw_test",
                  model="qwen3.5-9b", prompt_tokens=100, completion_tokens=50,
                  cached_tokens=0, latency_ms=250, status=200)
        db.record(user="prof", group="demo-lab", token_prefix="lgw_test",
                  model="qwen3.5-9b", prompt_tokens=200, completion_tokens=100,
                  cached_tokens=10, latency_ms=300, status=200)
        db.record(user="student", group="demo-lab", token_prefix="lgw_test",
                  model="qwen3.5-9b-vllm", prompt_tokens=50, completion_tokens=30,
                  cached_tokens=0, latency_ms=150, status=200)

        # SA metrics — should see usage_by_model with data
        r = client.get("/v1/admin/metrics", headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        data = r.json()
        by_model = data["usage_by_model"]
        assert len(by_model) > 0, "usage_by_model should have rows after seeding"
        # Verify the data is correct (not ValueError garbage)
        qwen_row = [r for r in by_model if r.get("model") == "qwen3.5-9b"]
        assert len(qwen_row) > 0
        assert qwen_row[0]["requests"] == 2
        assert qwen_row[0]["prompt"] == 300

        by_user = data["usage_by_user"]
        assert len(by_user) > 0
        prof_row = [r for r in by_user if r.get("user") == "prof"]
        assert len(prof_row) > 0
        assert prof_row[0]["requests"] == 2


class TestBackendSelection:
    """Test that backend info is exposed and models can use different backends."""

    def test_multiple_backends_available(self, client, test_env):
        """The gateway should expose models with different backends."""
        r = client.get("/v1/admin/models", headers=hdr(test_env["tokens"]["superadmin"]))
        models = r.json()["models"]
        sglang_models = [m for m in models if m["backend"] == "sglang"]
        vllm_models = [m for m in models if m["backend"] == "vllm"]
        assert len(sglang_models) >= 1
        assert len(vllm_models) >= 1

    def test_backend_alternatives(self, client, test_env):
        """Each model should show available alternative backends."""
        r = client.get("/v1/admin/models", headers=hdr(test_env["tokens"]["superadmin"]))
        qwen = [m for m in r.json()["models"] if m["name"] == "qwen3.5-9b"][0]
        assert "sglang" in qwen["available_backends"]
        assert "vllm" in qwen["available_backends"]

    def test_merge_backend_args(self, test_env):
        """Test the merge_backend_args function directly."""
        from llm_gateway.config import merge_backend_args
        cfg = test_env["cfg"]
        model_path = cfg.models_dir / "qwen3.5-9b.toml"
        group = cfg.groups["demo-lab"]

        # Without overrides
        args = merge_backend_args(cfg, model_path, group, "qwen3.5-9b")
        assert args["max_model_len"] == 32768  # from model TOML

        # With overrides
        group.model_overrides["qwen3.5-9b"] = {"max_model_len": 65536, "custom_args": "--foo"}
        args = merge_backend_args(cfg, model_path, group, "qwen3.5-9b")
        assert args["max_model_len"] == 65536  # overridden
        assert args["_custom_args"] == "--foo"


# ---------------------------------------------------------------------------
# Regression tests for the regex-splice TOML writers: comment preservation
# on override set/clear and HF-token set/clear. These paths previously used a
# full-file tomllib->tomli_w rewrite that stripped every comment.
# ---------------------------------------------------------------------------

def _commented_cfg():
    """Build a real GatewayConfig whose demo-lab group TOML carries comments."""
    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"; models_dir.mkdir()
    groups_dir = tmpdir / "groups"; groups_dir.mkdir()
    (groups_dir / "demo-lab.toml").write_text(
        "# HEADER LINE 1\n"
        "# HEADER LINE 2\n"
        "# HEADER LINE 3\n"
        "\n"
        "[group]\n"
        'name = "demo-lab"\n'
        'pbs_project = "demo"\n'
        "\n"
        "[cluster]\n"
        'ssh_user = "demo"  # inline cluster comment\n'
        "\n"
        "[serving]\n"
        'models = ["qwen3.5-9b", "gemma-4-31b"]\n'
        'placement = "cohost"  # inline serving comment\n'
        'walltime = "336:00:00"\n'
    )
    config_toml = tmpdir / "config.toml"
    config_toml.write_text(
        "[gateway]\nbind_host='127.0.0.1'\nbind_port=8080\n"
        "[cluster]\nuser='test'\nhost='localhost'\n"
        f"[models]\ndir='{models_dir}'\n"
        f"[groups]\ndir='{groups_dir}'\n"
        "[auth]\ntokens=['dev-token']\n"
    )
    from llm_gateway.config import load as load_config
    cfg = load_config(str(config_toml))
    return cfg, groups_dir / "demo-lab.toml"


def _comment_lines(text):
    return [l for l in text.splitlines() if l.strip().startswith("#") or "#" in l]


def test_override_set_preserves_comments():
    from llm_gateway.config import update_model_overrides
    cfg, path = _commented_cfg()
    update_model_overrides(cfg, "demo-lab", "qwen3.5-9b",
                           {"max_model_len": 8192, "gpu_memory_utilization": 0.85})
    t = path.read_text()
    assert "# HEADER LINE 1" in t and "# HEADER LINE 3" in t
    assert "# inline cluster comment" in t and "# inline serving comment" in t
    assert 'max_model_len = 8192' in t
    assert '[serving.model_overrides."qwen3.5-9b"]' in t
    # serving body untouched
    assert 'models = ["qwen3.5-9b", "gemma-4-31b"]' in t


def test_override_clear_preserves_comments_and_removes_section():
    from llm_gateway.config import update_model_overrides
    cfg, path = _commented_cfg()
    update_model_overrides(cfg, "demo-lab", "qwen3.5-9b", {"max_model_len": 8192})
    update_model_overrides(cfg, "demo-lab", "qwen3.5-9b", {})  # clear
    t = path.read_text()
    assert '[serving.model_overrides."qwen3.5-9b"]' not in t
    assert 'max_model_len' not in t
    assert "# HEADER LINE 2" in t
    assert 'placement = "cohost"' in t


def test_hf_token_set_clear_preserves_comments_and_no_dup():
    from llm_gateway.config import update_group_hf_token
    cfg, path = _commented_cfg()
    update_group_hf_token(cfg, "demo-lab", "/secrets/hf_token_demo-lab")
    t = path.read_text()
    assert 'hf_token_file = "/secrets/hf_token_demo-lab"' in t
    assert "# inline cluster comment" in t
    assert "# HEADER LINE 1" in t
    # blank line between [cluster] block and [serving] survives
    assert "\n\n[serving]" in t
    # re-set must not duplicate the key
    update_group_hf_token(cfg, "demo-lab", "/secrets/other")
    assert path.read_text().count("hf_token_file") == 1
    # clear to empty
    update_group_hf_token(cfg, "demo-lab", "")
    t = path.read_text()
    assert 'hf_token_file = ""' in t
    assert "# inline cluster comment" in t


def test_group_serving_edit_preserves_model_overrides():
    """Regression: update_group_serving must NOT delete
    [serving.model_overrides.<model>] when editing an unrelated [serving] key
    (perpetual / idle_timeout / aliases / shared_*).

    Root cause history: the splice was broadened to span [serving.*] sub-tables
    so re-editing could not duplicate [serving.aliases]. That made the writer
    consume [serving.model_overrides.*] without re-emitting it — an unrelated
    edit silently deleted a group's per-model VRAM pins (e.g. course-101's cohost
    budgets). The writer must now re-emit them verbatim from the GroupSpec.
    """
    from llm_gateway.config import GatewayConfig, update_group_serving

    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"; models_dir.mkdir()
    groups_dir = tmpdir / "groups"; groups_dir.mkdir()

    for n in ("qwen3.5-9b", "gemma-4-31b"):
        (models_dir / f"{n}.toml").write_text(
            f'[model]\nname="{n}"\nweights_dir="/w"\nhf_repo="x/y"\n'
            f'backend_name="sglang"\nmodel_type="llama"\nidle_timeout_minutes=20\n\n'
            f'[backend_args]\ntensor_parallel_size=8\nmax_model_len=4096\n')

    (groups_dir / "demo-lab.toml").write_text(
        '[group]\nname="demo-lab"\npbs_project="demo"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["qwen3.5-9b","gemma-4-31b"]\nplacement="cohost"\n'
        'idle_timeout_minutes=60\n\n'
        '[serving.model_overrides."qwen3.5-9b"]\n'
        'gpu_memory_utilization=0.40\nkv_cache_dtype="auto"\n\n'
        '[serving.model_overrides."gemma-4-31b"]\n'
        'gpu_memory_utilization=0.70\nmax_model_len=32768\n')

    cfg = GatewayConfig(models_dir=models_dir, groups_dir=groups_dir,
                        default_group="demo-lab")
    cfg.load_models(); cfg.load_groups()
    orig = dict(cfg.groups["demo-lab"].model_overrides)
    assert orig, "fixture must start with model_overrides loaded from TOML"

    # unrelated [serving] edit — the exact operation that previously wiped them
    update_group_serving(cfg, "demo-lab",
                         {"aliases": {"demo-large": "qwen3.5-9b"}})

    assert cfg.groups["demo-lab"].model_overrides == orig, \
        "model_overrides lost on an unrelated [serving] edit"
    txt = (groups_dir / "demo-lab.toml").read_text()
    assert txt.count("[serving.aliases]") == 1, "[serving.aliases] must not duplicate"
    assert txt.count("[serving.model_overrides.") == 2, \
        "both model_overrides sub-tables must survive"


def test_group_serving_edit_preserves_overrides_across_operations():
    """The same preservation must hold across a perpetual edit, alias add, AND a
    second alias edit (the re-edit path that caused the aliases duplication)."""
    from llm_gateway.config import GatewayConfig, update_group_serving

    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"; models_dir.mkdir()
    groups_dir = tmpdir / "groups"; groups_dir.mkdir()
    for n in ("qwen3.5-9b", "gemma-4-31b"):
        (models_dir / f"{n}.toml").write_text(
            f'[model]\nname="{n}"\nweights_dir="/w"\nhf_repo="x/y"\n'
            f'backend_name="sglang"\nmodel_type="llama"\nidle_timeout_minutes=20\n\n'
            f'[backend_args]\ntensor_parallel_size=8\nmax_model_len=4096\n')
    (groups_dir / "demo-lab.toml").write_text(
        '[group]\nname="demo-lab"\npbs_project="demo"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["qwen3.5-9b","gemma-4-31b"]\nplacement="cohost"\n'
        'idle_timeout_minutes=60\n\n'
        '[serving.model_overrides."gemma-4-31b"]\ngpu_memory_utilization=0.70\n')

    cfg = GatewayConfig(models_dir=models_dir, groups_dir=groups_dir,
                        default_group="demo-lab")
    cfg.load_models(); cfg.load_groups()
    orig = dict(cfg.groups["demo-lab"].model_overrides)

    update_group_serving(cfg, "demo-lab", {"perpetual": ["qwen3.5-9b"]})
    update_group_serving(cfg, "demo-lab", {"aliases": {"d-large": "qwen3.5-9b"}})
    update_group_serving(cfg, "demo-lab",
                         {"aliases": {"d-large": "qwen3.5-9b", "d-medium": "gemma-4-31b"}})

    assert cfg.groups["demo-lab"].model_overrides == orig
    txt = (groups_dir / "demo-lab.toml").read_text()
    assert txt.count("[serving.aliases]") == 1
    assert txt.count("[serving.model_overrides.") == 1


def test_perpetual_coupling_warnings():
    """Regression (plan §2.4.6): repointing an alias across the group's
    perpetual boundary must warn — AWAY from a still-pinned target strands its
    warm worker; TO a target not in `perpetual` cold-boots on first use. A
    no-change edit, a reserved (empty) target, and an edit that moves both
    fields together stay silent."""
    from llm_gateway.config import GroupSpec, perpetual_coupling_warnings

    g = GroupSpec(
        name="demo-lab", pbs_project="demo", queue="SCHEDULER_QUEUE", ssh_user="demo",
        ssh_key="", models=("pro", "flash", "glm"), perpetual=("pro",),
        aliases={"lab-large": "pro"},
    )

    # repoint AWAY from the pinned target -> stranded warning …
    w = perpetual_coupling_warnings(g, {"aliases": {"lab-large": "glm"}})
    assert any("stranded" in x and "'pro'" in x for x in w)
    # … and the new non-perpetual target will cold-boot on first use
    assert any("cold-boot" in x and "'glm'" in x for x in w)

    # unchanged target -> silent
    assert perpetual_coupling_warnings(g, {"aliases": {"lab-large": "pro"}}) == []

    # reserved (empty) target AWAY from a still-pinned model -> stranded warning
    # (unmapping the alias does not un-pin the warm worker)
    w = perpetual_coupling_warnings(g, {"aliases": {"lab-large": ""}})
    assert any("stranded" in x and "'pro'" in x for x in w)
    assert not any("cold-boot" in x for x in w)  # "" is not a model

    # repoint + add the new target to perpetual in the SAME call -> silent
    # (both fields moved together, nothing stranded, nothing cold)
    w = perpetual_coupling_warnings(
        g, {"aliases": {"lab-large": "glm"}, "perpetual": ["glm"]})
    assert w == []

    # repoint away AND drop the old target from perpetual in the SAME call ->
    # no stranded warning (nothing left pinned orphaned), still cold-boots glm
    w = perpetual_coupling_warnings(
        g, {"aliases": {"lab-large": "glm"}, "perpetual": []})
    assert not any("stranded" in x for x in w)
    assert any("cold-boot" in x for x in w)


def test_per_model_queue_override():
    """Per-model queue override (v5): [serving.queue_overrides] persists through
    update_group_serving (the admin-API path), round-trips an unrelated edit
    without being wiped, and rejects unknown models/queues/cohost. A cohost
    group's TOML drops the override at load (one PBS job = one queue)."""
    from llm_gateway.config import GatewayConfig, update_group_serving

    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"; models_dir.mkdir()
    groups_dir = tmpdir / "groups"; groups_dir.mkdir()

    for n in ("pro", "flash", "glm"):
        (models_dir / f"{n}.toml").write_text(
            f'[model]\nname="{n}"\nweights_dir="/w"\nhf_repo="x/y"\n'
            f'backend_name="sglang"\nmodel_type="llama"\nidle_timeout_minutes=20\n\n'
            f'[backend_args]\ntensor_parallel_size=8\nmax_model_len=4096\n')

    (groups_dir / "demo-lab.toml").write_text(
        '[group]\nname="demo-lab"\npbs_project="demo"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["pro","flash","glm"]\nplacement="separate"\n')

    cfg = GatewayConfig(models_dir=models_dir, groups_dir=groups_dir,
                        default_group="demo-lab")
    cfg.load_models(); cfg.load_groups()

    # set two overrides via the edit path (what the admin API reaches)
    g = update_group_serving(cfg, "demo-lab",
                             {"queue_overrides": {"pro": "SCHEDULER_QUEUE_DEDICATED",
                                                  "flash": "SCHEDULER_QUEUE_DEDICATED"}})
    assert g.queue_overrides == {"pro": "SCHEDULER_QUEUE_DEDICATED", "flash": "SCHEDULER_QUEUE_DEDICATED"}

    # round-trips: an unrelated alias edit must NOT wipe the overrides
    update_group_serving(cfg, "demo-lab", {"aliases": {"d-large": "pro"}})
    assert cfg.groups["demo-lab"].queue_overrides == {"pro": "SCHEDULER_QUEUE_DEDICATED",
                                                      "flash": "SCHEDULER_QUEUE_DEDICATED"}
    txt = (groups_dir / "demo-lab.toml").read_text()
    assert txt.count("[serving.queue_overrides]") == 1

    # unknown model / unknown queue -> reject on the edit path
    with pytest.raises(ValueError):
        update_group_serving(cfg, "demo-lab", {"queue_overrides": {"nope": "SCHEDULER_QUEUE_DEDICATED"}})
    with pytest.raises(ValueError):
        update_group_serving(cfg, "demo-lab", {"queue_overrides": {"pro": "nope"}})

    # cohost: reject on the edit path (one PBS job = one queue)
    g2dir = tmpdir / "groups2"; g2dir.mkdir()
    (g2dir / "cohost-lab.toml").write_text(
        '[group]\nname="cohost-lab"\npbs_project="demo"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["pro","flash"]\nplacement="cohost"\n')
    cfg2 = GatewayConfig(models_dir=models_dir, groups_dir=g2dir,
                         default_group="cohost-lab")
    cfg2.load_models(); cfg2.load_groups()
    with pytest.raises(ValueError):
        update_group_serving(cfg2, "cohost-lab", {"queue_overrides": {"pro": "SCHEDULER_QUEUE_DEDICATED"}})

    # ...but a cohost group's TOML with an override is leniently DROPPED at load
    (g2dir / "cohost-lab.toml").write_text(
        '[group]\nname="cohost-lab"\npbs_project="demo"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["pro","flash"]\nplacement="cohost"\n'
        '[serving.queue_overrides]\n"pro" = "SCHEDULER_QUEUE_DEDICATED"\n')
    cfg2.load_groups()
    assert cfg2.groups["cohost-lab"].queue_overrides == {}


def test_per_model_walltime_override():
    """Per-model walltime override (v5.1): [serving.walltime_overrides] persists
    through update_group_serving, round-trips an unrelated edit, and clamps
    against the EFFECTIVE queue's ceiling — a SCHEDULER_QUEUE_DEDICATED model is granted 60d, a
    SCHEDULER_QUEUE sibling (or an over-ceiling value) is rejected. Cohost is rejected and
    a cohost TOML's override is dropped at load."""
    from llm_gateway.config import GatewayConfig, update_group_serving

    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"; models_dir.mkdir()
    groups_dir = tmpdir / "groups"; groups_dir.mkdir()

    for n in ("pro", "flash", "glm"):
        (models_dir / f"{n}.toml").write_text(
            f'[model]\nname="{n}"\nweights_dir="/w"\nhf_repo="x/y"\n'
            f'backend_name="sglang"\nmodel_type="llama"\nidle_timeout_minutes=20\n\n'
            f'[backend_args]\ntensor_parallel_size=8\nmax_model_len=4096\n')

    (groups_dir / "demo-lab.toml").write_text(
        '[group]\nname="demo-lab"\npbs_project="demo"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["pro","flash","glm"]\nplacement="separate"\n')

    cfg = GatewayConfig(models_dir=models_dir, groups_dir=groups_dir,
                        default_group="demo-lab")
    cfg.load_models(); cfg.load_groups()

    # route pro to SCHEDULER_QUEUE_DEDICATED, then grant it a 60d walltime (SCHEDULER_QUEUE_DEDICATED ceiling)
    update_group_serving(cfg, "demo-lab", {"queue_overrides": {"pro": "SCHEDULER_QUEUE_DEDICATED"}})
    g = update_group_serving(cfg, "demo-lab",
                             {"walltime_overrides": {"pro": "1440:00:00"}})
    assert g.walltime_overrides == {"pro": "1440:00:00"}
    # effective_queue is the single authority used by both walltime + submit
    assert g.effective_queue("pro") == "SCHEDULER_QUEUE_DEDICATED"
    assert g.effective_queue("glm") == "SCHEDULER_QUEUE"

    # round-trips: an unrelated idle_timeout edit must NOT wipe walltime_overrides
    update_group_serving(cfg, "demo-lab", {"idle_timeout_minutes": 30})
    assert cfg.groups["demo-lab"].walltime_overrides == {"pro": "1440:00:00"}
    txt = (groups_dir / "demo-lab.toml").read_text()
    assert txt.count("[serving.walltime_overrides]") == 1

    # effective-queue ceiling: flash has NO queue_override -> SCHEDULER_QUEUE (336h), so a
    # 1440h walltime must be rejected (not silently clamped against the base queue)
    with pytest.raises(ValueError):
        update_group_serving(cfg, "demo-lab",
                             {"walltime_overrides": {"flash": "1440:00:00"}})
    # over-ceiling on SCHEDULER_QUEUE_DEDICATED (2000h > 1440h) rejected
    with pytest.raises(ValueError):
        update_group_serving(cfg, "demo-lab",
                             {"walltime_overrides": {"pro": "2000:00:00"}})
    # unknown model rejected
    with pytest.raises(ValueError):
        update_group_serving(cfg, "demo-lab",
                             {"walltime_overrides": {"nope": "1440:00:00"}})

    # cohost: reject on the edit path (one PBS job = one walltime)
    g2dir = tmpdir / "groups2"; g2dir.mkdir()
    (g2dir / "cohost-lab.toml").write_text(
        '[group]\nname="cohost-lab"\npbs_project="demo"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["pro","flash"]\nplacement="cohost"\n')
    cfg2 = GatewayConfig(models_dir=models_dir, groups_dir=g2dir,
                         default_group="cohost-lab")
    cfg2.load_models(); cfg2.load_groups()
    with pytest.raises(ValueError):
        update_group_serving(cfg2, "cohost-lab",
                             {"walltime_overrides": {"pro": "1440:00:00"}})

    # ...but a cohost TOML with an override is leniently DROPPED at load
    (g2dir / "cohost-lab.toml").write_text(
        '[group]\nname="cohost-lab"\npbs_project="demo"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["pro","flash"]\nplacement="cohost"\n'
        '[serving.walltime_overrides]\n"pro" = "1440:00:00"\n')
    cfg2.load_groups()
    assert cfg2.groups["cohost-lab"].walltime_overrides == {}


def test_shared_worker_groups_cross_project_consent():
    """Cross-project sharing links must be live on bilateral consent alone.

    The pbs_project-match guard was dropped in v0.3.15 (lab-a merge):
    billing follows the worker's OWNER, so a self-hosting consumer group
    (own pbs_project) riding a provider's workers charges the provider's
    project — the match added no billing protection, only forced a second
    group + second token per member. This pins the relaxed semantics.
    """
    from llm_gateway.config import GatewayConfig

    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"; models_dir.mkdir()
    groups_dir = tmpdir / "groups"; groups_dir.mkdir()

    (models_dir / "m.toml").write_text(
        '[model]\nname="m"\nweights_dir="/w"\nhf_repo="x/y"\n'
        'backend_name="sglang"\nmodel_type="llama"\nidle_timeout_minutes=20\n')

    # consumer bills a DIFFERENT project than the provider
    (groups_dir / "consumer.toml").write_text(
        '[group]\nname="consumer"\npbs_project="consumer-project"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["m"]\nshares_workers_with=["provider"]\n')
    (groups_dir / "provider.toml").write_text(
        '[group]\nname="provider"\npbs_project="other-project"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["m"]\nshared_with=["consumer"]\n')

    cfg = GatewayConfig(models_dir=models_dir, groups_dir=groups_dir,
                        default_group="consumer")
    cfg.load_models(); cfg.load_groups()

    assert cfg.shared_worker_groups("consumer") == {"consumer", "provider"}, \
        "cross-project link must be live on bilateral consent (v0.3.15)"
    assert cfg.shared_worker_groups("provider") == {"provider"}, \
        "sharing is directional: provider cannot use consumer's workers"
    # unilateral declaration still drops the link
    (groups_dir / "provider.toml").write_text(
        '[group]\nname="provider"\npbs_project="other-project"\nqueue="SCHEDULER_QUEUE"\n\n'
        '[cluster]\nssh_user="demo"\nssh_key=""\n\n'
        '[serving]\nmodels=["m"]\n')
    cfg.load_groups()
    assert cfg.shared_worker_groups("consumer") == {"consumer"}, \
        "unilateral shares_workers_with must still be dropped"


class TestOverrideHardening:
    """D16 (v0.3.25): allowlisted keys, ceilings from the model TOML, custom_args gate."""
    URL = "/v1/admin/models/qwen3.5-9b/overrides"

    def _put(self, client, test_env, overrides, group="gateway-admin"):
        return client.put(self.URL, headers=hdr(test_env["tokens"]["superadmin"]),
                          json={"group": group, "overrides": overrides})

    def test_unknown_key_rejected(self, client, test_env):
        r = self._put(client, test_env, {"weights_dir": "/tmp/x"})
        assert r.status_code == 400 and "unknown override key" in r.json()["detail"]

    def test_sglang_env_never_by_api(self, client, test_env):
        r = self._put(client, test_env, {"sglang_env": ["LD_PRELOAD=/x"]})
        assert r.status_code == 400 and "cannot be set through the API" in r.json()["detail"]

    def test_numeric_clamped_to_model_ceilings(self, client, test_env):
        # model TOML: 1 node x 1 GPU, max_model_len 32768
        r = self._put(client, test_env, {"tensor_parallel_size": 8, "max_model_len": 1_000_000,
                                         "gpu_memory_utilization": 0.99})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["overrides"] == {"tensor_parallel_size": 1, "max_model_len": 32768,
                                     "gpu_memory_utilization": 0.95}
        assert set(body["clamped"]) == {"tensor_parallel_size", "max_model_len", "gpu_memory_utilization"}
        gspec = test_env["cfg"].groups["gateway-admin"]
        assert gspec.model_overrides["qwen3.5-9b"]["max_model_len"] == 32768

    def test_wrong_types_rejected(self, client, test_env):
        assert self._put(client, test_env, {"enable_metrics": "yes"}).status_code == 400
        assert self._put(client, test_env, {"max_model_len": "big"}).status_code == 400
        assert self._put(client, test_env, {"kv_cache_dtype": "fp8; rm -rf /"}).status_code == 400

    @pytest.mark.parametrize("bad", [
        "--chat-template /home/x/t.jinja",
        "--model-path=/weights/other",
        "--ep-size 8 --download-dir /scratch",
        "--foo ../../etc/passwd",
        "--served-model-name glm-5.3",
        "--trust-remote-code",
        "--port 9999",
        "--my-config-file cfg.yaml",
        "ep-size 8",
        "--Ep-Size 8",
    ])
    def test_custom_args_paths_and_identity_flags_rejected(self, client, test_env, bad):
        r = self._put(client, test_env, {"custom_args": bad})
        assert r.status_code == 400, (bad, r.text)

    def test_custom_args_plain_flags_accepted(self, client, test_env):
        r = self._put(client, test_env, {"custom_args": "--ep-size 8 --moe-runner-backend=flashinfer_trtllm --schedule-policy lpm"})
        assert r.status_code == 200, r.text
        assert r.json()["overrides"]["custom_args"] == "--ep-size 8 --moe-runner-backend=flashinfer_trtllm --schedule-policy lpm"

    def test_pinned_launch_toml_refused(self, client, test_env):
        import dataclasses
        cfg = test_env["cfg"]
        orig = cfg.groups["gateway-admin"]
        cfg.groups["gateway-admin"] = dataclasses.replace(orig, toml_overrides={"qwen3.5-9b": "/pinned/qwen.toml"})
        try:
            r = self._put(client, test_env, {"max_model_len": 4096})
            assert r.status_code == 409
        finally:
            cfg.groups["gateway-admin"] = orig
