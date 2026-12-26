"""v0.5.3: a replacement that fails AT RETIRING (after the cutover) is finished, not repeated.

2026-10-19, default-group-small 67357 -> 88963: the successor was ready and serving, then an SSH call in
the retire step timed out with a bare TimeoutError. The failure handler made the predecessor
routable again and removed the shared marker, and the only retry was another replacement,
which boots ANOTHER successor. Now:

  STEPS     every retire step is recorded (st["step"], st["failed_step"]), with whether and
            when a qdel was attempted, and the failure is logged with its traceback
  PARKED    after a failure at retiring the predecessor stays out of routing here and at the
            peers (a 24-h retire_failed marker), the successor is kept, the lease is released
  REFUSED   a new replacement of that job is refused and points to POST .../retire
  RETIRE    finishes with the SAME successor (never a submit): it must be ready now, then
            retiring is published, the predecessor drains and is cancelled with a confirmed
            qdel; works from the shared marker after a restart; a failure stays parked
  ROUTE     POST /v1/admin/workers/{jid}/retire: auth, scoping, error mapping
"""
import asyncio
import logging
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway import workers as W
from llm_gateway.workers import WorkerRegistry
from test_replace_worker import _cfg, _no_sleep, _reg, _replace_and_finish, _run, _wi
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)


async def _stop_times_out(jid, progress=None):
    """What the 2026-10-19 retire did, as far as the record shows: the qdel went out, then an
    SSH call timed out (exec_remote re-raises a bare asyncio.TimeoutError)."""
    WorkerRegistry._step(progress, "stop:refresh")
    WorkerRegistry._step(progress, "stop:qdel", qdel_attempted_at="2026-10-19T14:36:20+00:00")
    WorkerRegistry._step(progress, "stop:confirm", qdel_result="qdel rc=0: ok")
    raise asyncio.TimeoutError()


def _failed_at_retiring(caplog=None):
    reg = _reg()
    reg.stop_worker = AsyncMock(side_effect=_stop_times_out)
    if caplog is not None:
        caplog.set_level(logging.ERROR, logger="llm_gateway.workers")
    _, st = _run(_replace_and_finish(reg))
    return reg, st


def test_a_timeout_after_the_cutover_parks_the_predecessor(caplog):
    reg, st = _failed_at_retiring(caplog)
    assert st["phase"] == "failed" and st["failed_at"] == "retiring"
    assert st["failed_step"] == "stop:confirm" and st["error"] == "TimeoutError"
    assert st["qdel_attempted_at"] and st["retire_pending"] is True
    assert st["predecessor"].startswith("excluded from routing") and "a qdel WAS attempted" in st["predecessor"]
    assert "/v1/admin/workers/90000/retire" in st["predecessor"]
    # excluded here AND published for the peers (24 h); the marker is NOT removed
    assert "90000" in reg._retiring_jids()
    last = reg._replace_marker_write.await_args
    assert last.args[0] == "90000" and last.args[1]["phase"] == "retire_failed" and last.args[2] == 24 * 3600.0
    assert reg._replace_marker_remove.await_count == 0
    # the successor is kept: nothing rolled back, nothing else submitted
    assert reg._submit.await_count == 1 and st.get("successor") is None
    rec = next(r for r in caplog.records if "FAILED during retiring at stop:confirm" in r.getMessage())
    assert rec.exc_info is not None                                     # the traceback is logged


def test_a_new_replacement_is_refused_and_points_to_retire():
    reg, _ = _failed_at_retiring()
    with pytest.raises(RuntimeError, match=r"POST /v1/admin/workers/90000/retire"):
        _run(reg.replace_worker("90000"))
    assert reg._submit.await_count == 1


def _retire(reg, jid="90000", **kw):
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            st = await reg.retire_predecessor(jid, **kw)
            task = reg._replacement_tasks.get(jid)
            if task:
                await task
        return st, reg._replacements[jid]
    return _run(go())


def test_retire_finishes_with_the_same_successor():
    reg, _ = _failed_at_retiring()
    reg.stop_worker = AsyncMock(return_value={"qdel": "qdel rc=0: ok", "stopped": True})
    published = []                       # the real write serialises at call time; so does this
    reg._replace_marker_write = AsyncMock(side_effect=lambda jid, st, ttl: published.append(st["phase"]) or True)
    first, st = _retire(reg)
    assert first["kind"] == "retire" and first["new"] == "90001" and first["phase"] == "retiring"
    assert st["phase"] == "done" and st["error"] is None and st["inflight_at_retire"] == 0
    assert reg._submit.await_count == 1                                  # never a new successor
    assert reg.stop_worker.await_args.args == ("90000",)
    assert "90000" not in reg._retiring and "90000" not in reg._retire_parked
    assert published == ["retiring", "retiring"]      # before the drain, and again right before the qdel
    assert reg._replace_marker_remove.await_args.args[0] == "90000"      # cleaned up at the end


def test_retire_is_idempotent_when_pbs_already_ended_the_job():
    """67357's case: PBS ended the job after the failed retire. stop_worker confirms an
    unknown/finished job as stopped, so the retire completes."""
    reg, _ = _failed_at_retiring()
    reg.stop_worker = AsyncMock(return_value={"qdel": "qdel rc=153: Unknown Job Id", "stopped": True})
    _, st = _retire(reg)
    assert st["phase"] == "done" and reg._submit.await_count == 1


def test_retire_refuses_without_a_ready_successor():
    reg, _ = _failed_at_retiring()

    async def no_successor(force=False):
        reg._cache = {"90000": _wi(90000)}
        return reg._cache
    reg.refresh = no_successor
    with pytest.raises(RuntimeError, match="not ready"):
        _retire(reg)
    assert "90000" in reg._retiring_jids()                               # still parked


def test_retire_with_nothing_to_finish_is_a_lookup_error():
    with pytest.raises(LookupError):
        _retire(_reg())


def test_retire_works_from_the_marker_after_a_restart():
    reg = _reg(cache={"90000": _wi(90000), "90001": _wi(90001, started="2026-09-17T02:00:00+08:00")})
    reg._shared_replace["90000"] = {"old": "90000", "new": "90001", "served": "glm-5.3", "models": ["glm-5.3"],
                                    "group": "gateway-admin", "phase": "retire_failed", "gateway_id": "gw-old",
                                    "op": "gw-old#abc", "expires_epoch": 9999999999}
    assert "90000" in reg._retiring_jids()                               # excluded before anything runs
    with pytest.raises(RuntimeError, match="retire"):
        _run(reg.replace_worker("90000"))
    _, st = _retire(reg)
    assert st["phase"] == "done" and st["previous_op"] == "gw-old#abc" and reg._submit.await_count == 0


def test_a_failed_retire_stays_parked_and_can_be_retried():
    reg, _ = _failed_at_retiring()
    reg.stop_worker = AsyncMock(side_effect=_stop_times_out)
    _, st = _retire(reg)
    assert st["phase"] == "failed" and st["retire_pending"] is True and st["failed_step"] == "stop:confirm"
    assert reg._replace_marker_write.await_args.args[1]["phase"] == "retire_failed"
    assert "90000" in reg._retiring_jids()
    reg.stop_worker = AsyncMock(return_value={"qdel": "ok", "stopped": True})
    _, st = _retire(reg)
    assert st["phase"] == "done" and reg._submit.await_count == 1


def test_the_real_qdel_path_records_the_attempt_before_a_timeout():
    reg = WorkerRegistry(cfg=_cfg(), ssh=None)
    calls = []

    async def exec_remote(argv, **kw):
        calls.append(argv[-1])
        if "qdel" in argv[-1]:
            return 0, "\n__RC__=0\n", ""
        if len(calls) == 1:
            return 0, '{"Jobs":{"7.PBS_SERVER":{"job_state":"R"}}}\n__RC__=0\n', ""
        raise asyncio.TimeoutError()                                  # confirmation qstat hangs
    reg.ssh = type("S", (), {"exec_remote": staticmethod(exec_remote)})()
    reg._identity_for_job = AsyncMock(return_value=None)
    progress = {}
    note, gone = _run(reg._qdel_confirmed("7", progress))
    assert gone is None and "TimeoutError" in note
    assert progress["step"] == "stop:confirm" and progress["qdel_attempted_at"]
    assert progress["qdel_result"].startswith("qdel rc=0: ok") and len(calls) == 3


# ---- route --------------------------------------------------------------------
def _patch(client, *, retire=None, cache=None):
    reg = client.app.state.registry
    reg.refresh = AsyncMock(return_value=cache or {})
    reg.retire_predecessor = AsyncMock(side_effect=retire) if isinstance(retire, Exception) \
        else AsyncMock(return_value=retire)
    return reg


def test_retire_route(client, test_env):
    h = hdr(test_env["tokens"]["superadmin"])
    reg = _patch(client, retire={"old": "90000", "new": "90001", "phase": "retiring", "kind": "retire"})
    r = client.post("/v1/admin/workers/90000/retire?drain_timeout_seconds=30", headers=h)
    assert r.status_code == 202 and r.json()["new"] == "90001"
    reg.retire_predecessor.assert_awaited_once_with("90000", 30)
    for exc, code in ((LookupError("nothing"), 404), (RuntimeError("not ready"), 409), (ValueError("bad"), 400)):
        _patch(client, retire=exc)
        assert client.post("/v1/admin/workers/90000/retire", headers=h).status_code == code
    assert client.post("/v1/admin/workers/abc/retire", headers=h).status_code == 400
    assert client.post("/v1/admin/workers/90000/retire", headers=hdr(test_env["tokens"]["member"])).status_code == 403
    owner = hdr(test_env["tokens"]["project_owner"])
    _patch(client, retire={"phase": "retiring"}, cache={"90000": _wi(90000, group="gateway-admin")})
    assert client.post("/v1/admin/workers/90000/retire", headers=owner).status_code == 403
    _patch(client, retire={"phase": "retiring"}, cache={"90000": _wi(90000, group="cs101")})
    assert client.post("/v1/admin/workers/90000/retire", headers=owner).status_code == 202


def test_the_parking_ends_with_its_marker_lifetime():
    """After 24 h the predecessor (if still running) is routable again on THIS gateway too,
    and retire has nothing to finish -- the same moment the peers' marker expires."""
    reg, _ = _failed_at_retiring()
    assert "90000" in reg._retiring_jids() and reg.retire_pending("90000")
    reg._retire_parked["90000"] = 0.0                       # the 24 h have passed
    assert "90000" not in reg._retiring_jids() and reg.retire_pending("90000") is None


def test_error_text_is_kept_whole():
    """Review of a2e399b (cosmetic): only an EMPTY message falls back to the type name; a
    message's own trailing colon or space is not stripped."""
    reg = _reg()
    reg.stop_worker = AsyncMock(side_effect=RuntimeError("qdel said: "))
    _, st = _run(_replace_and_finish(reg))
    assert st["error"] == "RuntimeError: qdel said: "
    reg2, st2 = _failed_at_retiring()
    assert st2["error"] == "TimeoutError"
