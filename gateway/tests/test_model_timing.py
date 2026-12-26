"""v0.5.14 per-model replacement timing and model-scoped verification. Mocked cluster and
database only: no PBS, no SSH, no Postgres, no inference."""
import asyncio
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway import verification as V
from llm_gateway import workers as W
from llm_gateway.config import _parse_model_toml
from test_replace_worker import _cfg, _reg, _run, _wi
from test_replacement_verification import configured, wait_phase

_real_sleep = asyncio.sleep
MEDIUM = {"cold_start_max_seconds": 10800, "replacement_lead_seconds": 14400,
          "verification_timeout_seconds": 300, "verification_approval_seconds": 900}


def _toml(tmp_path, gateway_extra=""):
    p = tmp_path / "m.toml"
    p.write_text(f'[model]\nname = "m"\n[gateway]\nserved_model_name = "m-served"\n{gateway_extra}')
    return p


def _set(spec, **values):
    for k, v in values.items():
        setattr(spec, k, v)


class _Clock:
    """Fake monotonic clock for workers.py only (asyncio keeps the real one): every
    patched sleep advances it by the requested seconds."""

    def __init__(self):
        self.t = 1000.0
        self.module = types.SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("_")})
        self.module.monotonic = lambda: self.t

    async def sleep(self, s):
        self.t += s
        await _real_sleep(0)

    def patches(self):
        return patch.object(W, "time", self.module), patch.object(W.asyncio, "sleep", self.sleep)


# ---- configuration -------------------------------------------------------------------
def test_model_toml_overrides_parse_and_default_to_none(tmp_path):
    plain = _parse_model_toml(_toml(tmp_path))
    assert (plain.cold_start_max_seconds, plain.replacement_lead_seconds,
            plain.verification_timeout_seconds, plain.verification_approval_seconds) == (None,) * 4
    lines = "".join(f"{k} = {v}\n" for k, v in MEDIUM.items())
    spec = _parse_model_toml(_toml(tmp_path, lines))
    assert {k: getattr(spec, k) for k in MEDIUM} == MEDIUM


@pytest.mark.parametrize("line", ["cold_start_max_seconds = 59", "cold_start_max_seconds = 86401",
                                  "replacement_lead_seconds = true", 'replacement_lead_seconds = "4h"',
                                  "verification_timeout_seconds = 601", "verification_approval_seconds = 9",
                                  "replacement_lead_seconds = 3600.0"])
def test_model_toml_overrides_are_validated(tmp_path, line):
    with pytest.raises(ValueError, match=line.split(" ")[0]):
        _parse_model_toml(_toml(tmp_path, line + "\n"))


def test_verification_model_allowlist_parses_and_scopes():
    s = V.parse_settings({"enabled": True, "groups": ["gateway-admin"], "models": ["medium"]})
    assert s.models == ("medium",)
    assert V.applies(s, "gateway-admin", "medium") and not V.applies(s, "gateway-admin", "small")
    assert not V.applies(s, "lab-b", "medium")
    group_wide = V.parse_settings({"enabled": True, "groups": ["gateway-admin"]})
    assert group_wide.models == () and V.applies(group_wide, "gateway-admin", "small")   # v0.5.13 behaviour
    assert not V.applies(V.parse_settings({"groups": ["gateway-admin"]}), "gateway-admin", "medium")
    for bad in ("medium", [""], [3]):
        with pytest.raises(ValueError, match="models"):
            V.parse_settings({"groups": ["gateway-admin"], "models": bad})


# ---- resolution ----------------------------------------------------------------------
def _registry_with_models():
    cfg = _cfg(cold=3600)
    cfg.replacement_lead_seconds = 900
    cfg.models = {"medium": SimpleNamespace(name="medium", served_name="medium", **MEDIUM),
                  "small": SimpleNamespace(name="small", served_name="small"),
                  "shared": SimpleNamespace(name="shared", served_name="shared", cold_start_max_seconds=7200)}
    cfg.groups = {"gateway-admin": SimpleNamespace(name="gateway-admin", models=("medium", "small")),
                  "course-101": SimpleNamespace(name="course-101", models=("shared",))}
    return W.WorkerRegistry(cfg=cfg, ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))


def test_defaults_are_unchanged_and_overrides_stay_with_their_model():
    reg = _registry_with_models()
    s = V.Settings(timeout_seconds=180, approval_seconds=600)
    assert (reg.cold_start_seconds("small", "gateway-admin"), reg.replacement_lead_for("small", "gateway-admin"),
            reg.verification_timing("small", "gateway-admin", s)) == (3600, 900, (180, 600))
    assert (reg.cold_start_seconds("medium", "gateway-admin"), reg.replacement_lead_for("medium", "gateway-admin"),
            reg.verification_timing("medium", "gateway-admin", s)) == (10800, 14400, (300, 900))
    assert reg.cold_start_seconds("unknown") == 3600


def test_course_always_gets_the_gateway_wide_values():
    reg = _registry_with_models()
    s = V.Settings()
    # by group, even for a model with overrides
    assert (reg.cold_start_seconds("medium", "course-101"), reg.replacement_lead_for("medium", "course-101"),
            reg.verification_timing("medium", "course-101", s)) == (3600, 900, (180, 600))
    # and for any model the course-101 group offers, whichever group asks
    assert reg.cold_start_seconds("shared") == reg.cold_start_seconds("shared", "gateway-admin") == 3600
    assert reg.model_timing() == {"models": {"medium": MEDIUM}, "ignored_for_course": ["shared"]}


def test_a_gateway_wide_lead_of_zero_still_disables_renewal():
    reg = _registry_with_models()
    reg.cfg.replacement_lead_seconds = 0
    assert reg.replacement_lead_for("medium", "gateway-admin") == 0


def test_orphan_horizon_covers_the_slowest_model():
    reg = _registry_with_models()
    reg.cfg.replacement_verification = V.Settings(timeout_seconds=180, approval_seconds=600)
    assert reg._verifying_horizon() == 10800 + 300 + 900 + 120 + 600


# ---- one resolved set of times per replacement ----------------------------------------
def test_replacement_uses_the_model_times_for_every_wait_lease_and_deadline(tmp_path):
    reg, old, new = configured(tmp_path)
    _set(reg.cfg.models["glm-5.3"], **MEDIUM)

    async def go():
        with patch.object(W.asyncio, "sleep", lambda s: _real_sleep(0)):
            await reg.replace_worker("90000")                    # an operator replacement
            st = await wait_phase(reg, "awaiting_approval")      # manual approval, always
            assert (st["cold_start_max_seconds"], st["verification_timeout_seconds"], st["approval_seconds"]) \
                == (10800, 300, 900)
            assert reg._submit.await_args.kwargs["verification"]["deadline_seconds"] == 300 + 900 + 120
            claim_ttl = reg._replace_marker_claim.await_args.args[2]
            assert claim_ttl == 10800 + 300 + 600 + 300 + 900      # boot + drain + 600 + verify + approval
            assert reg._run_worker_verification.await_args.args[2] == 300
            report = st["verification"]
            assert st["approval_deadline_epoch"] == report["finished_epoch"] + 900
            reg._replacement_tasks["90000"].cancel()
    _run(go())


def test_scoped_verification_leaves_the_groups_other_models_on_the_existing_path(tmp_path):
    reg, _, _ = configured(tmp_path)
    reg.cfg.replacement_verification = V.Settings(enabled=True, groups=("gateway-admin",), models=("medium",),
                                                  approval_seconds=10)

    async def go():
        with patch.object(W.asyncio, "sleep", lambda s: _real_sleep(0)):
            with pytest.raises(ValueError, match="verify_only requires"):
                await reg.replace_worker("90000", verify_only=True)
            st = await reg.replace_worker("90000")
            assert "verification_nonce" not in st and "verification_profile" not in st
            assert reg._submit.await_args.kwargs.get("verification") is None
            reg._replacement_tasks["90000"].cancel()
    _run(go())


def test_the_successor_boot_wait_uses_the_model_deadline(tmp_path):
    for cold, expected in ((None, 60), (10800, 10800)):
        reg, _, new = configured(tmp_path / str(expected))
        if cold:
            _set(reg.cfg.models["glm-5.3"], cold_start_max_seconds=cold)
        new.state = "booting"                                    # never becomes ready
        clock = _Clock()

        async def go():
            p1, p2 = clock.patches()
            with p1, p2:
                await reg.replace_worker("90000")
                start = clock.t
                await reg._replacement_tasks["90000"]
                st = reg._replacements["90000"]
                assert st["failed_at"] == "booting" and f"not ready within {expected}s" in st["error"]
                assert expected <= clock.t - start < expected + 60
        _run(go())


# ---- renewal trigger and routing --------------------------------------------------------
def _remaining(w, seconds):
    from datetime import datetime, timedelta, timezone
    w.walltime_seconds = 336 * 3600
    w.started_at = (datetime.now(timezone.utc) - timedelta(seconds=336 * 3600 - seconds)).isoformat(timespec="seconds")


def test_pre_walltime_renewal_starts_at_the_model_lead(tmp_path):
    for lead, submitted in ((None, 0), (14400, 1)):
        reg, old, _ = configured(tmp_path / str(submitted))
        reg.cfg.replacement_lead_seconds = 900
        reg.find_pending_submit = AsyncMock(return_value=None)
        reg.find_inflight_job = AsyncMock(return_value=None)
        _remaining(old, 2 * 3600)                                 # two hours of walltime left
        if lead:
            _set(reg.cfg.models["glm-5.3"], replacement_lead_seconds=lead)

        async def go():
            with patch.object(W.asyncio, "sleep", lambda s: _real_sleep(0)):
                assert await reg._maybe_submit_replacements() == submitted
                if submitted:
                    reg._replacement_tasks["90000"].cancel()
        _run(go())


def test_routing_skips_a_worker_inside_its_model_lead():
    for lead, chosen in ((None, "90000"), (14400, "90001")):
        reg = _reg()
        reg.cfg.replacement_lead_seconds = 900
        if lead:
            reg.cfg.models["glm-5.3"].replacement_lead_seconds = lead
        old, new = _wi(90000), _wi(90001, started="2026-09-17T02:00:00+08:00")
        _remaining(old, 2 * 3600)
        _remaining(new, 300 * 3600)
        reg._inflight = {"90001": 5}                              # without the lead, the idle old one wins
        reg.find_candidates = AsyncMock(return_value=[new, old])
        assert _run(reg.find_ready("glm-5.3", "gateway-admin")).jobid.split(".")[0] == chosen


# ---- claims and the request-path boot ------------------------------------------------------
def test_submit_claim_lease_lasts_the_model_boot():
    from llm_gateway.db import leases as L
    reg = _registry_with_models()
    reg.cfg.submit_lease_mode = "enforce"
    reg.cfg.postgres_dsn = "synthetic-only"
    reg.cfg.gateway_id = "gw.1"
    acquire = AsyncMock(return_value=(True, None))
    with patch.object(L, "acquire", acquire):
        _run(reg.claim_submit_marker("medium"))
        _run(reg.claim_submit_marker("small"))
    assert [c.args[3] for c in acquire.await_args_list] == [10800 + 60, 3600 + 60]


def test_job_claims_are_kept_for_the_model_boot():
    reg = _registry_with_models()
    reg.refresh = AsyncMock(return_value={})
    reg.pbs_job_status = AsyncMock(return_value={"state": "Q", "comment": ""})
    age = time.monotonic() - 5000                                # past 3600 + 120, inside 10800 + 120
    reg._job_claims = {"95001": {"at": age, "claims": {"medium": {}}},
                       "95002": {"at": age, "claims": {"small": {}}}}
    _run(reg._sweep_job_claims())
    assert set(reg._job_claims) == {"95001"}


def test_a_cold_boot_waits_for_the_model_deadline():
    for cold, expected in ((None, 60), (10800, 10800)):
        reg = _reg()
        reg.cfg.keepalive_interval_seconds = 1
        spec = reg.cfg.models["glm-5.3"]
        if cold:
            spec.cold_start_max_seconds = cold
        reg.find_ready = AsyncMock(return_value=None)
        reg._submit_blocked_by_live_forward = AsyncMock(return_value=False)
        reg.find_inflight_job = AsyncMock(return_value=None)
        reg._check_boot_alive = AsyncMock()
        clock = _Clock()

        async def go():
            p1, p2 = clock.patches()
            with p1, p2:
                start = clock.t
                with pytest.raises(TimeoutError, match=f"within {expected}s"):
                    await reg.ensure_ready(spec, SimpleNamespace(name="gateway-admin"))
                assert expected <= clock.t - start < expected + 30
        _run(go())


@pytest.fixture(autouse=True)
def _writable_job_control_for_mocked_store(monkeypatch):
    # Store semantics are faked in this module; outage guards have their own suite.
    monkeypatch.setattr("llm_gateway.job_control.probe_writable", AsyncMock())
