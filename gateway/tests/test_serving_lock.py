"""[group] serving_locked: a consumer group's owners and admins cannot change its serving
policy, model overrides or HF token (so they cannot add a bootable model); the superadmin can.
Also pins what an (unlocked) serving edit does to `routed_models`, the line that gives a
consumer group its access.
"""
import tomllib

import pytest

from test_v0359_admission_preflight import client, env  # noqa: F401


def _lock(cfg, group="lab-a", value="true"):
    p = cfg.groups[group].toml_path
    p.write_text(p.read_text().replace('queue = "SCHEDULER_QUEUE"\n', f'queue = "SCHEDULER_QUEUE"\nserving_locked = {value}\n', 1))
    cfg.load_groups()
    return p


def _h(c, who):
    return {"Authorization": f"Bearer {c.toks[who]}"}


def test_default_is_unlocked_and_the_flag_parses(env):
    cfg, _ = env
    assert cfg.groups["lab-a"].serving_locked is False
    _lock(cfg)
    assert cfg.groups["lab-a"].serving_locked is True
    assert cfg.groups["gateway-admin"].serving_locked is False


def test_a_non_boolean_value_locks(env):
    cfg, _ = env
    _lock(cfg, value='"false"')
    assert cfg.groups["lab-a"].serving_locked is True


def test_locked_group_owner_and_admin_cannot_edit_serving(client, env):
    cfg, _ = env
    p = _lock(cfg)
    client.toks["sp_admin"] = cfg.token_store.issue("sa", group="lab-a", role="admin")[0]
    before = p.read_text()
    for who in ("sp_owner", "sp_admin"):
        for body in ({"models": ["qwen3-4b", "glm-5.3"]}, {"perpetual": ["qwen3-4b"]},
                     {"idle_timeout_minutes": 5}, {"aliases": {"x": "qwen3-4b"}}, {}):
            r = client.post("/v1/admin/serving", json=body, headers=_h(client, who))
            assert r.status_code == 403 and "serving_locked" in r.json()["detail"], (who, body, r.text)
    assert p.read_text() == before
    assert cfg.groups["lab-a"].models == ("qwen3-4b",) and cfg.groups["lab-a"].perpetual == ()


def test_locked_group_overrides_and_hf_token_are_refused(client, env):
    cfg, _ = env
    p = _lock(cfg)
    before = p.read_text()
    h = _h(client, "sp_owner")
    assert client.put("/v1/admin/models/qwen3-4b/overrides", json={"overrides": {"max_model_len": 4096}},
                      headers=h).status_code == 403
    assert client.request("DELETE", "/v1/admin/models/qwen3-4b/overrides", headers=h).status_code == 403
    assert client.put("/v1/admin/groups/lab-a/hf-token", json={"token": "hf_" + "x" * 30},
                      headers=h).status_code == 403
    assert client.request("DELETE", "/v1/admin/groups/lab-a/hf-token", headers=h).status_code == 403
    assert p.read_text() == before
    assert cfg.groups["lab-a"].hf_token_file == ""


def test_superadmin_can_still_edit_a_locked_group_and_the_lock_survives(client, env):
    cfg, _ = env
    p = _lock(cfg)
    r = client.post("/v1/admin/serving", json={"group": "lab-a", "idle_timeout_minutes": 45},
                    headers=_h(client, "super"))
    assert r.status_code == 200, r.text
    assert cfg.groups["lab-a"].idle_timeout_minutes == 45
    assert cfg.groups["lab-a"].serving_locked is True
    assert tomllib.loads(p.read_text())["group"]["serving_locked"] is True


def test_unlocked_group_owner_can_still_edit(client, env):
    cfg, _ = env
    r = client.post("/v1/admin/serving", json={"idle_timeout_minutes": 30}, headers=_h(client, "sp_owner"))
    assert r.status_code == 200, r.text
    assert cfg.groups["lab-a"].idle_timeout_minutes == 30


def test_locked_groups_are_listed_for_the_superadmin(client, env):
    cfg, _ = env
    _lock(cfg)
    rows = {g["name"]: g for g in client.get("/v1/admin/groups", headers=_h(client, "super")).json()["groups"]}
    assert rows["lab-a"]["serving_locked"] is True and rows["gateway-admin"]["serving_locked"] is False



# ------------------------------------------------- unmanaged [serving] keys survive an edit
PROVIDER = """
[group]
name = "gateway-admin"
pbs_project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["glm-5.3", "qwen3-4b"]
perpetual = ["glm-5.3"]
crash_reboot = true
max_workers_per_model = 2
placement = "separate"
idle_timeout_minutes = 60
shared_with = ["lab-a"]
[serving.tiers]
large = ["glm-5.3"]
medium = "qwen3-4b"
[serving.aliases]
"big" = "tier:large"
"plain" = "qwen3-4b"
[serving.model_overrides."glm-5.3"]
max_model_len = 4096
enable_thing = true
"""
CONSUMER = """
[group]
name = "lab-a"
pbs_project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
serving_locked = false
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = []
routed_models = ["qwen3-4b"]
routed_tiers = { large = "default-group-large" }
perpetual = []
placement = "separate"
idle_timeout_minutes = 60
shares_workers_with = ["gateway-admin"]
"""
CARRIED = ("routed_models", "routed_tiers", "tiers", "crash_reboot", "max_workers_per_model", "model_overrides")


def _two(cfg):
    cfg.groups["gateway-admin"].toml_path.write_text(PROVIDER)
    cfg.groups["lab-a"].toml_path.write_text(CONSUMER)
    cfg.load_groups()
    assert cfg.groups["lab-a"].aliases == {"default-group-large": "glm-5.3"}
    assert cfg.groups["gateway-admin"].aliases == {"big": "glm-5.3", "plain": "qwen3-4b"}


def _raw(cfg, group):
    return tomllib.loads(cfg.groups[group].toml_path.read_text())["serving"]


@pytest.mark.parametrize("edit", [{"idle_timeout_minutes": 30}, {"perpetual": []}, {"walltime": "01:00:00"},
                                  {"aliases": {"default-group-large": "glm-5.3"}},                 # the UI echoing a derived alias
                                  {"aliases": {"default-group-large": "glm-5.3", "q": "qwen3-4b"}}])
def test_a_consumer_edit_keeps_its_routes(env, edit):
    from llm_gateway.config import update_group_serving
    cfg, _ = env
    _two(cfg)
    before, spec = _raw(cfg, "lab-a"), cfg.groups["lab-a"]
    update_group_serving(cfg, "lab-a", edit)
    update_group_serving(cfg, "lab-a", edit)                          # and a re-edit
    after, now = _raw(cfg, "lab-a"), cfg.groups["lab-a"]
    for k in ("routed_models", "routed_tiers", "shares_workers_with"):
        assert after[k] == before[k], k
    assert now.routed_models == spec.routed_models == ("qwen3-4b", "glm-5.3")
    assert now.routed_tiers == {"large": "default-group-large"} and now.aliases["default-group-large"] == "glm-5.3"
    assert "default-group-large" not in after.get("aliases", {})                   # stays derived, not frozen
    assert after.get("aliases", {}) == ({"q": "qwen3-4b"} if "q" in edit.get("aliases", {}) else {})


@pytest.mark.parametrize("edit", [{"idle_timeout_minutes": 30}, {"perpetual": ["glm-5.3"]},
                                  {"aliases": {"big": "glm-5.3", "plain": "qwen3-4b", "new": "glm-5.3"}}])
def test_a_provider_edit_keeps_tiers_flags_and_overrides(env, edit):
    from llm_gateway.config import update_group_serving
    cfg, _ = env
    _two(cfg)
    before = _raw(cfg, "gateway-admin")
    update_group_serving(cfg, "gateway-admin", edit)
    update_group_serving(cfg, "gateway-admin", edit)
    after, now = _raw(cfg, "gateway-admin"), cfg.groups["gateway-admin"]
    for k in ("tiers", "crash_reboot", "max_workers_per_model", "model_overrides", "shared_with"):
        assert after[k] == before[k], k
    assert after["aliases"]["big"] == "tier:large" and after["aliases"]["plain"] == "qwen3-4b"
    assert now.crash_reboot is True and now.max_workers_per_model == 2 and now.tiers["large"] == ("glm-5.3",)
    assert cfg.groups["lab-a"].aliases == {"default-group-large": "glm-5.3"}   # the consumer still resolves


def test_toml_overrides_survive_an_edit(env, tmp_path):
    from llm_gateway.config import update_group_serving
    cfg, _ = env
    p = cfg.groups["lab-a"].toml_path
    pin = cfg.models_dir / "qwen3-4b.toml"
    p.write_text(p.read_text() + f'[serving.toml_overrides]\n"qwen3-4b" = "{pin}"\n')
    cfg.load_groups()
    before = cfg.groups["lab-a"].toml_overrides
    assert before, "fixture: the pin must load"
    update_group_serving(cfg, "lab-a", {"idle_timeout_minutes": 15})
    assert cfg.groups["lab-a"].toml_overrides == before
    assert _raw(cfg, "lab-a")["toml_overrides"] == {"qwen3-4b": str(pin)}
