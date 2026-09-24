"""Model-swap support (v0.3.18): reload hold marker, alias diff in the reload
summary, /health.aliases view, and the superadmin warm endpoint."""
import dataclasses, json
from unittest.mock import AsyncMock, patch
from test_rbac import test_env, client, hdr  # noqa: F401
from llm_gateway.workers import WorkerInfo


def _ready(jid, served, group):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="h", port=1,
                      state="ready", started_at=f"2026-09-08T00:00:{jid % 60:02d}+08:00", last_activity=1,
                      idle_timeout_minutes=0, group=group)


def _alias(cfg, group, **aliases):
    cfg.groups[group] = dataclasses.replace(cfg.groups[group], aliases=dict(aliases))


def test_hold_marker_pauses_reload_then_applies_in_one_go(test_env):
    cfg = test_env["cfg"]; gdir = cfg.groups_dir
    assert cfg.reload_if_changed() == {}
    hold = gdir / ".hold"; hold.touch()
    (gdir / "cs101.toml").write_text((gdir / "cs101.toml").read_text() + '\n[serving.aliases]\n"cs101-large" = "glm-5.2"\n')
    assert cfg.reload_if_changed() == {}, "held: nothing reloads while .hold exists"
    assert cfg.groups["cs101"].aliases == {}
    (gdir / "gateway-admin.toml").write_text((gdir / "gateway-admin.toml").read_text() + '\n[serving.aliases]\n"default-group-large" = "glm-5.2"\n')
    hold.unlink()
    s = cfg.reload_if_changed()
    assert cfg.groups["cs101"].aliases == {"cs101-large": "glm-5.2"} and cfg.groups["gateway-admin"].aliases == {"default-group-large": "glm-5.2"}
    assert sorted(s["aliases"]) == ["cs101:cs101-large added -> 'glm-5.2'", "gateway-admin:default-group-large added -> 'glm-5.2'"]


def test_alias_retarget_shows_in_reload_summary(test_env):
    cfg = test_env["cfg"]; gdir = cfg.groups_dir
    f = gdir / "cs101.toml"
    f.write_text(f.read_text() + '\n[serving.aliases]\n"cs101-large" = "glm-5.2"\n'); cfg.reload_if_changed()
    # the new target must be bootable/routable for the group or the loader drops
    # the alias (invariant 2 of the swap runbook) — so add it to models in the same edit
    f.write_text(f.read_text().replace('models = ["glm-5.2"]', 'models = ["glm-5.2", "glm-5.2-mini"]')
                             .replace('"cs101-large" = "glm-5.2"', '"cs101-large" = "glm-5.2-mini"'))
    s = cfg.reload_if_changed()
    assert s["aliases"] == ["cs101:cs101-large 'glm-5.2' -> 'glm-5.2-mini'"]


def test_health_alias_view_resolves_to_newest_ready_shared_worker(client, test_env):
    cfg = test_env["cfg"]
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"], shared_with=("cs101",))
    cfg.groups["cs101"] = dataclasses.replace(cfg.groups["cs101"], shares_workers_with=("gateway-admin",),
                                              aliases={"cs101-large": "glm-5.2", "cs101-small": ""})
    reg = client.app.state.registry
    reg._cache = {"10__glm-5.2": _ready(10, "glm-5.2", "gateway-admin"), "11__glm-5.2": _ready(11, "glm-5.2", "gateway-admin"),
                  "12__glm-5.2": _ready(12, "glm-5.2", "course-101")}          # not shared with cs101
    h = client.get("/health").json()
    v = h["aliases"]["cs101"]
    assert v["cs101-large"] == {"served": "glm-5.2", "jobid": "11", "owner": "gateway-admin", "boot": "launch-if-none"}
    assert v["cs101-small"] == {"served": None, "reserved": True}
    assert h["config_hold"] is False
    reg._cache = {}
    assert client.get("/health").json()["aliases"]["cs101"]["cs101-large"]["jobid"] is None


def test_boot_endpoint_superadmin_only_and_honours_route_only(client, test_env):
    cfg = test_env["cfg"]; reg = client.app.state.registry
    reg._cache = {}
    assert client.post("/v1/workers/boot", headers=hdr(test_env["tokens"]["project_owner"]),
                       json={"model": "glm-5.2"}).status_code == 403
    sa = hdr(test_env["tokens"]["superadmin"])
    assert client.post("/v1/workers/boot", headers=sa, json={"model": "nope"}).status_code == 404
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"], models=(), routed_models=("glm-5.2",))
    r = client.post("/v1/workers/boot", headers=sa, json={"model": "glm-5.2"})
    assert r.status_code == 503 and "route-only" in r.text            # retire switch is not bypassable
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"], models=("glm-5.2",), routed_models=())
    reg._cache = {"10__glm-5.2": _ready(10, "glm-5.2", "gateway-admin")}
    r = client.post("/v1/workers/boot", headers=sa, json={"model": "glm-5.2"})
    assert r.status_code == 200 and r.json() == {"status": "ready", "jobid": "10", "owner": "gateway-admin"}
    reg._cache = {}
    with patch.object(reg, "ensure_ready", AsyncMock(return_value=None)) as er:
        r = client.post("/v1/workers/boot", headers=sa, json={"model": "glm-5.2", "group": "gateway-admin"})
        assert r.status_code == 202 and r.json()["status"] == "booting"
        import time; time.sleep(0.1)
        assert er.await_count == 1 and er.await_args.args[0].served_name == "glm-5.2" and er.await_args.args[1].name == "gateway-admin"


def test_health_reports_open_fd_census(client, test_env):
    p = client.get("/health").json()["process"]["open_fds"]
    assert p["total"] > 0 and p["limit_soft"] > 0
    m = client.get("/metrics", headers=hdr(test_env["tokens"]["member"])).text
    assert 'llm_gateway_open_fds{kind="total"}' in m and "llm_gateway_open_fds_limit" in m
