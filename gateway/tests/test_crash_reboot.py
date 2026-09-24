"""Phase 3a (v0.3.26): crash-reboot of perpetual providers. Opt-in per group,
grace period, presence via own+consented workers / pending marker / running
task, hourly cap, passive and route-only never boot. No cluster, no Postgres."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_gateway.workers import WorkerRegistry, WorkerInfo


def _wi(jid, served, group="gateway-admin", state="ready"):
    return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model=served, served_model_name=served, host="10.0.0.9",
                      port=30000, state=state, started_at="2026-09-05T09:00:00+08:00", last_activity=1,
                      idle_timeout_minutes=0, walltime_seconds=0, group=group, reg_file=f"{jid}.json")


def _group(name, perpetual=(), crash_reboot=False, routed=()):
    return SimpleNamespace(name=name, perpetual=tuple(perpetual), crash_reboot=crash_reboot,
                           routed_models=tuple(routed), models=tuple(perpetual))


def _cfg(groups, grace=0, cap=2, passive=False):
    return SimpleNamespace(
        registry_cache_seconds=0, cluster_registry_dir="/reg", registry_mode="off", postgres_dsn="",
        submit_lease_mode="off", passive=passive, cold_start_max_seconds=1,
        crash_reboot_grace_seconds=grace, crash_reboot_max_per_hour=cap,
        groups={g.name: g for g in groups},
        models={"glm-5.3": SimpleNamespace(served_name="glm-5.3"), "pro": SimpleNamespace(served_name="pro")},
        shared_worker_groups=lambda g: {g, "gateway-admin"},
    )


def _reg(cfg, cache=None, pending=None):
    reg = WorkerRegistry(cfg=cfg, ssh=AsyncMock())
    reg.refresh = AsyncMock(return_value=cache or {})
    reg.find_pending_submit = AsyncMock(return_value=pending)
    reg.ensure_ready = AsyncMock(return_value=None)
    return reg


def _tick(reg):
    async def run():
        n = await reg._maybe_reboot_crashed_perpetuals()
        await asyncio.sleep(0)          # let the boot task run to completion
        return n
    return asyncio.run(run())


def test_opted_out_group_never_boots():
    reg = _reg(_cfg([_group("gateway-admin", ["glm-5.3"], crash_reboot=False)]))
    assert _tick(reg) == 0
    reg.ensure_ready.assert_not_called()


def test_missing_perpetual_is_booted_as_owner_group():
    g = _group("gateway-admin", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g]))
    assert _tick(reg) == 1
    reg.ensure_ready.assert_called_once()
    spec, group = reg.ensure_ready.call_args.args
    assert spec.served_name == "glm-5.3" and group is g
    assert reg.crash_reboot_stats["reboots"] == {"glm-5.3": 1}


def test_grace_period_delays_the_boot():
    g = _group("gateway-admin", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g], grace=3600))
    assert _tick(reg) == 0
    assert "glm-5.3" in reg._missing_since
    reg.ensure_ready.assert_not_called()


def test_live_worker_from_consented_provider_counts_as_present():
    g = _group("lab-b", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g]), cache={"1": _wi(1, "glm-5.3", group="gateway-admin")})
    assert _tick(reg) == 0
    reg.ensure_ready.assert_not_called()


def test_worker_of_unrelated_group_does_not_count():
    g = _group("gateway-admin", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g]), cache={"1": _wi(1, "glm-5.3", group="course-101")})
    assert _tick(reg) == 1


def test_booting_worker_and_pending_marker_count_as_present():
    g = _group("gateway-admin", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g]), cache={"1": _wi(1, "glm-5.3", state="pending")})
    assert _tick(reg) == 0
    reg = _reg(_cfg([g]), pending={"gateway_id": "peer"})
    assert _tick(reg) == 0


def test_failed_worker_entry_does_not_count():
    g = _group("gateway-admin", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g]), cache={"1": _wi(1, "glm-5.3", state="failed")})
    assert _tick(reg) == 1


def test_hourly_cap_suppresses_a_crash_loop():
    g = _group("gateway-admin", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g], cap=2))
    assert _tick(reg) == 1
    assert _tick(reg) == 1
    assert _tick(reg) == 0
    assert reg.crash_reboot_stats["suppressed"] == 1
    assert reg.ensure_ready.call_count == 2


def test_passive_and_draining_never_boot():
    g = _group("gateway-admin", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g], passive=True))
    assert _tick(reg) == 0
    reg = _reg(_cfg([g]))
    reg.draining = True
    assert _tick(reg) == 0


def test_route_only_name_is_skipped_and_status_view():
    g = _group("gateway-admin", ["glm-5.3", "pro"], crash_reboot=True, routed=["pro"])
    reg = _reg(_cfg([g]))
    assert _tick(reg) == 1
    st = reg.crash_reboot_status()
    assert st["groups"] == ["gateway-admin"] and st["reboots"] == {"glm-5.3": 1}
    assert st["last"]["model"] == "glm-5.3"


def test_failed_boot_is_counted():
    g = _group("gateway-admin", ["glm-5.3"], crash_reboot=True)
    reg = _reg(_cfg([g]))
    reg.ensure_ready = AsyncMock(side_effect=RuntimeError("qsub refused"))
    assert _tick(reg) == 1
    assert reg.crash_reboot_stats["failed"] == 1


def test_loader_parses_crash_reboot(tmp_path):
    from llm_gateway.config import GatewayConfig, _apply
    cfg = GatewayConfig()
    _apply(cfg, {"gateway": {"crash_reboot_grace_seconds": 30, "crash_reboot_max_per_hour": 0}})
    assert cfg.crash_reboot_grace_seconds == 30 and cfg.crash_reboot_max_per_hour == 0


# ---- loader: [serving] crash_reboot in a group TOML ----------------------
import logging
from test_rbac import test_env  # noqa: F401
from test_tiers import _write, PROVIDER


def test_group_toml_crash_reboot_requires_perpetual(test_env, caplog):
    cfg = test_env["cfg"]
    _write(cfg, "gateway-admin", PROVIDER.format(large="glm-5.2").replace("[serving]\n", "[serving]\ncrash_reboot = true\n", 1))
    with caplog.at_level(logging.WARNING):
        cfg.load_groups()
    # PROVIDER has no `perpetual` list -> flag ignored with a warning
    assert cfg.groups["gateway-admin"].crash_reboot is False
    assert any("crash_reboot=true but no `perpetual`" in r.getMessage() for r in caplog.records)
    body = PROVIDER.format(large="glm-5.2").replace('models = ["glm-5.2", "glm-5.2-mini"]',
                                                    'models = ["glm-5.2", "glm-5.2-mini"]\nperpetual = ["glm-5.2"]\ncrash_reboot = true')
    _write(cfg, "gateway-admin", body)
    cfg.load_groups()
    assert cfg.groups["gateway-admin"].crash_reboot is True and cfg.groups["gateway-admin"].perpetual == ("glm-5.2",)
