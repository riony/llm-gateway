"""End-to-end (real routing code, fake worker over HTTP): a consumer group's alias
resolves to a provider's SHARED worker — the request is served, metered to the
consumer, and NOTHING is submitted; and when the scrape goes stale while a live
forward exists, the guard refuses to boot a duplicate. This path had no coverage
before duplicates 59010/59510 (2026-09-06/07)."""
import dataclasses, time
from unittest.mock import AsyncMock, patch
from test_rbac import test_env, client, hdr  # noqa: F401
from fake_worker import FakeWorker
from test_contract import _usage_rows


def _share(cfg):
    cfg.groups["gateway-admin"] = dataclasses.replace(cfg.groups["gateway-admin"], shared_with=("cs101",))
    # R5 sharing is live only when BOTH sides consent AND pbs_project matches.
    cfg.groups["cs101"] = dataclasses.replace(cfg.groups["cs101"], shares_workers_with=("gateway-admin",),
                                              pbs_project=cfg.groups["gateway-admin"].pbs_project,
                                              aliases={"cs101-large": "glm-5.2"})


def _fresh(reg):
    """The client fixture's background loops read a real (unmocked) registry into the
    cache; drop it so the next lookup goes through our mocked scrape."""
    reg._cache, reg._cache_at = {}, 0.0


def _scrape(port):
    return ('{"jobid": "99999.PBS_SERVER", "model": "glm-5.2", "served_model_name": "glm-5.2", "host": "127.0.0.1", '
            f'"port": {port}, "state": "ready", "started_at": "2026-09-06T00:00:00+08:00", "last_activity": 1, '
            '"idle_timeout_minutes": 0, "group": "gateway-admin", "reg_file": "99999.json"}\n---END---\n')


def test_consumer_alias_is_served_by_providers_shared_worker_without_a_submit(client, test_env):
    cfg = test_env["cfg"]; _share(cfg)
    fw = FakeWorker().start(); reg = client.app.state.registry
    try:
        with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(0, _scrape(fw.port), ""))), \
             patch.object(reg.ssh, "open_forward", AsyncMock(return_value=None)), \
             patch.object(reg, "_pick_local_port", lambda: fw.port), \
             patch.object(reg, "_submit", AsyncMock(side_effect=AssertionError("must not submit"))):
            _fresh(reg)
            r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                            json={"model": "cs101-large", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200, r.text
        assert fw.requests and fw.requests[0]["path"] == "/v1/chat/completions"
        assert ("glm-5.2", "gateway-admin") in reg._forwards               # keyed by the OWNER group
        rows = _usage_rows(client.app); assert rows and rows[0][0] == "glm-5.2"
    finally:
        fw.stop()


def test_stale_scrape_with_live_provider_forward_refuses_duplicate(client, test_env):
    """Sep-6 shape: the forward to 99999 is open, the scrape misses it, qstat says alive."""
    cfg = test_env["cfg"]; _share(cfg)
    fw = FakeWorker().start(); reg = client.app.state.registry
    try:
        with patch.object(reg.ssh, "open_forward", AsyncMock(return_value=None)), \
             patch.object(reg, "_pick_local_port", lambda: fw.port), \
             patch.object(reg, "_submit", AsyncMock(side_effect=AssertionError("must not submit"))):
            with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(0, _scrape(fw.port), ""))):
                _fresh(reg)
                assert client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                                   json={"model": "cs101-large", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
            def stale(argv, **kw):                                    # scrape empty, qstat alive
                return (0, "99999\n", "") if "qstat" in " ".join(argv) else (0, "", "")
            with patch.object(reg.ssh, "exec_remote", AsyncMock(side_effect=stale)):
                _fresh(reg)
                r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                                json={"model": "cs101-large", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 503, r.text                            # refused, not duplicated
        assert "refusing to submit a duplicate" in r.text
    finally:
        fw.stop()


def test_route_only_gap_gauge_and_refusal_counter(client, test_env):
    """Step-0 observability (v0.3.17): a consumer whose model is route-only gets a
    503 (never a boot), the refusal is counted, and /health + /metrics show the
    (group, model) gap until a provider worker is ready."""
    from llm_gateway.workers import WorkerInfo
    cfg = test_env["cfg"]; _share(cfg)
    cfg.groups["cs101"] = dataclasses.replace(cfg.groups["cs101"], models=(), routed_models=("glm-5.2",))
    reg = client.app.state.registry; _fresh(reg)
    with patch.object(reg, "_submit", AsyncMock(side_effect=AssertionError("must not submit"))):
        r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                        json={"model": "cs101-large", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503 and "route-only" in r.text, r.text
    h = client.get("/health").json()["route_only"]
    assert h["refusals"] == 1 and {"group": "cs101", "model": "glm-5.2", "providers": ["gateway-admin"]} in h["gaps"]
    m = client.get("/metrics", headers=hdr(test_env["tokens"]["member"])).text
    assert 'llm_gateway_route_only_gap{group="cs101",model="glm-5.2"} 1' in m
    assert 'llm_gateway_route_only_refusals_total{group="cs101",model="glm-5.2"} 1' in m
    # provider worker ready -> gap closes
    reg._cache["1__glm-5.2"] = WorkerInfo(jobid="1.PBS_SERVER", model="glm-5.2", served_model_name="glm-5.2", host="h",
                                          port=1, state="ready", started_at="x", last_activity=1,
                                          idle_timeout_minutes=0, group="gateway-admin")
    assert client.get("/health").json()["route_only"]["gaps"] == []
