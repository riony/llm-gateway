"""v8 provider-owned tiers (v0.3.20): one line in the provider file moves every
consumer's alias and routed_models; explicit aliases win; consent is required;
lists are ordered candidates (alias -> first, all routable)."""
import logging
from test_rbac import test_env  # noqa: F401


def _write(cfg, name, body):
    (cfg.groups_dir / f"{name}.toml").write_text(body)


PROVIDER = '''
[group]
name = "gateway-admin"
pbs_project = "hpc_test"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["glm-5.2", "glm-5.2-mini"]
shared_with = ["cs101"]
idle_timeout_minutes = 60
[serving.tiers]
large = "{large}"
small = ["glm-5.2-mini", "glm-5.2"]
[serving.aliases]
"gateway-admin-large" = "tier:large"
"default-group-large" = "tier:large"
'''

CONSUMER_LIST = '''
[group]
name = "cs101"
pbs_project = "as_eee_cs101"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = []
shares_workers_with = ["gateway-admin"]
routed_tiers = ["large", "small"]
idle_timeout_minutes = 30
'''


def test_consumer_follows_provider_tier_and_a_swap_is_one_line(test_env, caplog):
    cfg = test_env["cfg"]
    _write(cfg, "gateway-admin", PROVIDER.format(large="glm-5.2")); _write(cfg, "cs101", CONSUMER_LIST)
    with caplog.at_level(logging.WARNING):
        cfg.load_groups()
    assert not [r for r in caplog.records if "[config] group" in r.getMessage()], caplog.text
    cs, adm = cfg.groups["cs101"], cfg.groups["gateway-admin"]
    assert cs.aliases == {"cs101-large": "glm-5.2", "cs101-small": "glm-5.2-mini"}
    assert set(cs.routed_models) == {"glm-5.2", "glm-5.2-mini"}          # every candidate is route-only
    assert adm.aliases == {"gateway-admin-large": "glm-5.2", "default-group-large": "glm-5.2"} and adm.routed_models == ()
    # THE SWAP: one line in the provider file
    _write(cfg, "gateway-admin", PROVIDER.format(large="glm-5.2-mini"))
    s = cfg.reload_if_changed()
    assert cfg.groups["cs101"].aliases["cs101-large"] == "glm-5.2-mini"
    assert cfg.groups["gateway-admin"].aliases["default-group-large"] == "glm-5.2-mini"
    assert "cs101:cs101-large 'glm-5.2' -> 'glm-5.2-mini'" in s["aliases"] and "gateway-admin:default-group-large 'glm-5.2' -> 'glm-5.2-mini'" in s["aliases"]


def test_table_form_custom_alias_names_and_explicit_alias_wins(test_env):
    cfg = test_env["cfg"]
    _write(cfg, "gateway-admin", PROVIDER.format(large="glm-5.2"))
    _write(cfg, "cs101", CONSUMER_LIST.replace('routed_tiers = ["large", "small"]',
           'routed_tiers = { large = "default-group-large", small = "default-group-small" }\nrouted_models = ["glm-5.2-mini"]\n[serving.aliases]\n"default-group-small" = "glm-5.2-mini"'))
    cfg.load_groups(); cs = cfg.groups["cs101"]
    assert cs.aliases == {"default-group-small": "glm-5.2-mini", "default-group-large": "glm-5.2"}
    assert set(cs.routed_models) == {"glm-5.2-mini", "glm-5.2"}


def test_no_consent_no_tiers(test_env, caplog):
    cfg = test_env["cfg"]
    _write(cfg, "gateway-admin", PROVIDER.format(large="glm-5.2").replace('shared_with = ["cs101"]', 'shared_with = []'))
    _write(cfg, "cs101", CONSUMER_LIST)
    with caplog.at_level(logging.WARNING):
        cfg.load_groups()
    assert cfg.groups["cs101"].aliases == {} and cfg.groups["cs101"].routed_models == ()
    assert "no tier provider resolvable" in caplog.text


def test_provider_tier_must_be_bootable_by_provider_and_unknown_tier_dropped(test_env, caplog):
    cfg = test_env["cfg"]
    _write(cfg, "gateway-admin", PROVIDER.format(large="glm-5.2").replace('models = ["glm-5.2", "glm-5.2-mini"]', 'models = ["glm-5.2-mini"]'))
    _write(cfg, "cs101", CONSUMER_LIST.replace('["large", "small"]', '["large", "nope"]'))
    with caplog.at_level(logging.WARNING):
        cfg.load_groups()
    assert "default-group-large" not in cfg.groups["gateway-admin"].aliases and "could not boot it" in caplog.text
    assert cfg.groups["cs101"].aliases == {"cs101-large": "glm-5.2"} and "tier 'nope' not declared" in caplog.text


def test_files_without_tiers_are_unchanged(test_env):
    cfg = test_env["cfg"]; before = {k: (v.aliases, v.routed_models) for k, v in cfg.groups.items()}
    cfg.load_groups()
    assert {k: (v.aliases, v.routed_models) for k, v in cfg.groups.items()} == before
