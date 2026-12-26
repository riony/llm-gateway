"""Pre-cutover verification: mocked workers and temporary permits only, never PBS."""
import asyncio
import dataclasses
import importlib.util
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from llm_gateway import verification as V
from llm_gateway import workers as W
from test_replace_worker import _reg, _wi, _no_sleep, _run, _replace_and_finish
from test_rbac import client, hdr, test_env  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "pbs" / "_backends" / "llmgw_verification.py"
spec = importlib.util.spec_from_file_location("worker_verification_helper", HELPER)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
KEY = "synthetic-worker-secret-" * 3


def expected():
    return dict(model="glm-5.3", backend="sglang", weights="/synthetic/weights", context=8192, tp=1,
                config_digest="c" * 64, model_sha256="d" * 64, tools=True, anthropic=True, max_tokens=64)


SERVER_ARGS = {"model_path": "/synthetic/weights", "context_length": 8192, "tp_size": 1,
               "log_requests": False, "enable_priority_scheduling": False}


def server_info(nested=False, **changes):
    """/get_server_info as real SGLang 0.5.18 returns it: the server arguments at the
    top level, beside scheduler state and the version (seen on the GLM successor
    rehearsal, job 124211). The api_key field models the worst case, a reply that
    carries the worker key. nested=True wraps the arguments in "server_args"."""
    args = {**SERVER_ARGS, "tokenizer_path": "/synthetic/weights", "served_model_name": "glm-5.3",
            "api_key": KEY, **changes}
    args = {k: v for k, v in args.items() if v is not ...}
    if nested:
        return {"server_args": args, "version": "0.5.18"}
    return {**args, "version": "0.5.18", "max_total_num_tokens": 1000000, "internal_states": [{}]}


def backend(request):
    """Tiny stand-in for BOTH API formats, with distinct single-/multi-turn tool replies."""
    if request.headers.get("Authorization") != "Bearer " + KEY:
        return httpx.Response(401)
    path = request.url.path
    if path == "/v1/models":
        return httpx.Response(200, json={"data": [{"id": "glm-5.3"}]})
    if path == "/get_server_info":
        return httpx.Response(200, json=server_info())
    body = json.loads(request.content)
    if path == "/v1/messages":
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Hello"}]})
    if body.get("stream"):
        data = {"choices": [{"delta": {"content": "Hello"}}]}
        return httpx.Response(200, text='data: ' + json.dumps(data) + '\r\n\r\ndata: [DONE]\r\n\r\n')
    message = {"role": "assistant", "content": "Hello"}
    if isinstance(body.get("tool_choice"), dict):
        message["tool_calls"] = [{"id": "call_1", "type": "function", "function": {
            "name": "verification_echo", "arguments": '{"text":"hello"}'}}]
    return httpx.Response(200, json={"choices": [{"message": message}]})


async def run_suite(handler=backend, worker=None, config=None, timeout=2):
    async with httpx.AsyncClient(base_url="http://verification.invalid", transport=httpx.MockTransport(handler)) as c:
        return await V.run_suite(c, config or expected(), KEY,
                                worker or dataclasses.replace(_wi(90001), worker_key=True), timeout=timeout)


def test_suite_all_protocols_and_no_credentials_or_response_bodies_in_report():
    r = _run(run_suite())
    assert r["ok"] and len(r["checks"]) == 6
    assert "tools_multi_turn" in [c["name"] for c in r["checks"]]
    assert KEY not in json.dumps(r) and "Hello" not in json.dumps(r)
    assert r["performance"]["advisory_only"]


@pytest.mark.parametrize("failure", ["anonymous", "wrong_key", "identity", "chat", "stream", "anthropic", "tools"])
def test_each_failure_blocks(failure):
    def wrong(req):
        auth = req.headers.get("Authorization", "")
        if failure == "anonymous" and not auth or failure == "wrong_key" and "wrong-key" in auth:
            return httpx.Response(200, json={})
        if auth != "Bearer " + KEY:
            return backend(req)
        if failure == "identity" and req.url.path == "/get_server_info":
            return httpx.Response(200, json={"server_args": {}})
        body = json.loads(req.content or b"{}")
        if failure == "chat" and req.url.path == "/v1/chat/completions" and not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "<think>private</think>"}}]})
        if failure == "stream" and body.get("stream"):
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n')
        if failure == "anthropic" and req.url.path == "/v1/messages":
            return httpx.Response(404)
        if failure == "tools" and body.get("tool_choice") == "none":
            return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})
        return backend(req)
    r = _run(run_suite(wrong))
    assert not r["ok"] and not r["checks"][-1]["ok"]


def identity_with(info):
    """Run the suite against a backend whose /get_server_info returns `info`."""
    def handler(req):
        if req.url.path == "/get_server_info" and req.headers.get("Authorization") == "Bearer " + KEY:
            return httpx.Response(200, json=info)
        return backend(req)
    r = _run(run_suite(handler))
    return r, {c["name"]: c for c in r["checks"]}.get("identity")


@pytest.mark.parametrize("nested", [False, True], ids=["flat-sglang-0.5.18", "nested-server_args"])
def test_identity_accepts_both_server_info_shapes(nested):
    r, identity = identity_with(server_info(nested=nested))
    assert identity["ok"] and r["ok"]
    assert KEY not in json.dumps(r)


def server_info_v100(**changes):
    """/get_server_info as SGLang 1.0.0 builds it (entrypoints/server_utils.py build_server_info,
    read from the v1.0.0 image's source, not yet observed on a live engine): still flat, the
    resolved server arguments beside scheduler state, with the credentials replaced by
    "<redacted>" (server_args.py SERVER_ARGS_SECRET_FIELD_NAMES), an unset admin key left None,
    plus launch_command (the redacted argv), kv_events, frontend and version."""
    args = {**SERVER_ARGS, "tokenizer_path": "/synthetic/weights", "served_model_name": "glm-5.3",
            "api_key": "<redacted>", "admin_api_key": None, "enable_dp_attention": False, **changes}
    args = {k: v for k, v in args.items() if v is not ...}
    return {**args, "launch_command": "--model-path /synthetic/weights --api-key <redacted>",
            "max_total_num_tokens": 1000000, "kv_events": None, "startup_time": 1.0,
            "internal_states": [{}], "version": "1.0.0", "frontend": "python",
            "supports_inline_system": True}


def test_identity_accepts_the_sglang_1_0_0_server_info_shape():
    r, identity = identity_with(server_info_v100())
    assert identity["ok"] and r["ok"]


@pytest.mark.parametrize("change, message", [
    (dict(model_path="/other/weights"), "weights path differs"),
    (dict(context_length=4096), "context length differs"),
    (dict(tp_size=8), "tensor parallel size differs"),
    (dict(log_requests=True), "request logging not confirmed disabled"),
    (dict(enable_priority_scheduling=True), "priority scheduling differs"),
])
def test_identity_checks_every_field_in_the_sglang_1_0_0_shape(change, message):
    r, identity = identity_with(server_info_v100(**change))
    assert not r["ok"] and identity == {**identity, "ok": False, "error": message}


@pytest.mark.parametrize("change, message", [
    (dict(model_path="/other/weights"), "weights path differs"),
    (dict(model_path=...), "weights path differs"),
    (dict(context_length=4096), "context length differs"),
    (dict(tp_size=8), "tensor parallel size differs"),
    (dict(log_requests=True), "request logging not confirmed disabled"),
    (dict(log_requests=...), "request logging not confirmed disabled"),
    (dict(enable_priority_scheduling=True), "priority scheduling differs"),
])
@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
def test_identity_checks_every_field_in_both_shapes(change, message, nested):
    r, identity = identity_with(server_info(nested=nested, **change))
    assert not r["ok"] and identity == {**identity, "ok": False, "error": message}


@pytest.mark.parametrize("info, message", [
    ({"server_args": "model_path=/synthetic/weights"}, "server info has an unexpected server_args shape"),
    ({"server_args": None, **SERVER_ARGS}, "server info has an unexpected server_args shape"),
    ([SERVER_ARGS], "server info is not an object"),
])
def test_identity_rejects_other_server_info_shapes(info, message):
    r, identity = identity_with(info)
    assert not r["ok"] and identity["error"] == message


def test_timeout_and_error_body_are_not_echoed():
    async def hang(req):
        await asyncio.sleep(1)
        return httpx.Response(200)
    r = _run(run_suite(hang, timeout=.01))
    assert not r["ok"] and r["error"] == "TimeoutError"
    r = _run(run_suite(lambda _: httpx.Response(500, text=KEY)))
    assert not r["ok"] and KEY not in json.dumps(r)


def test_redirect_is_not_followed_with_key():
    seen = []
    def redirect(req):
        seen.append(str(req.url))
        return httpx.Response(307, headers={"location": "http://elsewhere.invalid"})
    assert not _run(run_suite(redirect))["ok"]
    assert len(seen) == 1


def test_worker_permit_requires_exact_incarnation_and_private_file(tmp_path):
    w = dataclasses.replace(_wi(90001), worker_key=True)
    record = V.binding(w) | {"state": "ready"}
    env = {"LLMGW_VERIFY_OP": "a" * 32, "LLMGW_VERIFY_MODEL_SHA256": "b" * 64, "REGISTRY_DIR": str(tmp_path)}
    path = tmp_path / "90001.verify-approved"
    assert helper.registry_state(record, env) == "verifying"
    permit = {"operation": env["LLMGW_VERIFY_OP"], "model_sha256": env["LLMGW_VERIFY_MODEL_SHA256"],
              "binding": V.binding(w), "report_id": "r"}
    path.write_text(json.dumps(permit)); path.chmod(0o600)
    assert helper.registry_state(record, env) == "ready"
    for k, v in (("host", "other"), ("port", 40000), ("started_at", "another-boot"), ("jobid", "90002.PBS_SERVER")):
        assert helper.registry_state(record | {k: v}, env) == "verifying"
    path.chmod(0o644)
    assert helper.registry_state(record, env) == "verifying"
    path.chmod(0o600)
    saved = tmp_path / "saved"
    path.rename(saved); path.symlink_to(saved)
    assert helper.registry_state(record, env) == "verifying"
    assert helper.registry_state(record, {}) == "ready"   # untouched legacy path


def configured(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    reg = _reg()
    cfg = reg.cfg
    reg_dir = (tmp_path.parent if tmp_path.name in ("before", "after") else tmp_path) / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    cfg.cluster_registry_dir = str(reg_dir)
    cfg.replacement_verification = V.Settings(enabled=True, groups=("gateway-admin",), approval_seconds=10)
    toml = tmp_path / "model.toml"
    toml.write_text('''[model]
weights_dir="/synthetic/weights"
[backend_args]
max_model_len=8192
tensor_parallel_size=1
''')
    cfg.models["glm-5.3"] = SimpleNamespace(name="glm-5.3", served_name="glm-5.3", toml_path=toml,
                                           backend_name="sglang", model_type="text")
    reg._worker_auth_rt = None  # worker_auth is a property over cfg.worker_auth
    from llm_gateway.workerauth import WorkerAuthSettings
    secret = tmp_path / "secret"
    secret.write_text(KEY); secret.chmod(0o600)
    cfg.worker_auth = WorkerAuthSettings(groups=("gateway-admin",), secret_file=str(secret), cluster_secret_file="/synthetic/key")
    old, new = _wi(90000), dataclasses.replace(_wi(90001), state="verifying", worker_key=True)

    async def _refresh(**kw):
        files = sorted(reg_dir.glob("*.replace"))
        if files:
            raw = "".join(f"{p.read_text()}\n---END---\n" for p in files)
            markers, markers_ok = W.WorkerRegistry._parse_replace_markers_checked(raw)
            reg._shared_replace = markers
            reg._markers_fresh_ok = markers_ok
        else:
            reg._shared_replace = {}                # a scrape with no markers, as in production
            reg._markers_fresh_ok = True
        reg._cache = {"90000": old, "90001": new}
        return dict(reg._cache)

    async def _marker_write(old_jid, st, ttl):
        p = reg_dir / f"{old_jid}.replace"
        cur = reg._shared_replace.get(old_jid)
        if cur is None and p.exists():
            try:
                cur = json.loads(p.read_text())
            except Exception:
                cur = None
        if not reg._can_write_replace_marker(cur, st):
            return False
        doc = reg._marker_fields(st, ttl)
        p.write_text(json.dumps(doc))
        reg._shared_replace[old_jid] = dict(doc)
        if doc.get("phase") not in ("done", "failed", "retire_failed", "prewalltime_failed"):
            reg._retained_replace_ops[old_jid] = dict(doc)
        else:
            reg._retained_replace_ops.pop(old_jid, None)
        return True

    async def _marker_claim(old_jid, st, ttl):
        p = reg_dir / f"{old_jid}.replace"
        if p.exists():
            cur = json.loads(p.read_text())
            if not reg._can_write_replace_marker(cur, st):
                return cur
        await _marker_write(old_jid, st, ttl)
        return None

    async def _marker_extend(old_jid, st, ttl):
        p = reg_dir / f"{old_jid}.replace"
        if p.exists():
            cur = json.loads(p.read_text())
            if cur.get("op") not in (None, st.get("op")):
                return False
        return await _marker_write(old_jid, st, ttl)

    async def _marker_remove(old_jid, op):
        p = reg_dir / f"{old_jid}.replace"
        if p.exists():
            try:
                cur = json.loads(p.read_text())
            except ValueError:
                cur = {}
            if cur.get("op") in (None, op):
                p.unlink(missing_ok=True)
                reg._shared_replace.pop(old_jid, None)

    reg.refresh = AsyncMock(side_effect=_refresh)
    reg._replace_marker_write = AsyncMock(side_effect=_marker_write)
    reg._replace_marker_claim = AsyncMock(side_effect=_marker_claim)
    reg._replace_marker_extend = AsyncMock(side_effect=_marker_extend)
    reg._replace_marker_remove = AsyncMock(side_effect=_marker_remove)
    reg._run_worker_verification = AsyncMock(side_effect=lambda w, e, t: {
        "ok": True, "binding": V.binding(w), "config_digest": e["config_digest"],
        "report_id": "report", "finished_epoch": time.time(), "checks": []})

    async def release(st, w):
        assert reg._open_forward.await_count == 0
        permit_path = reg_dir / f"{st['new']}.verify-approved"
        permit_path.write_text(json.dumps(reg._verified_permit_payload(st, w)))
        permit_path.chmod(0o600)
        new.state = "ready"

    reg._release_verified_worker = AsyncMock(side_effect=release)

    async def read_permit(jid):
        permit_path = reg_dir / f"{jid}.verify-approved"
        if not permit_path.exists():
            return None
        return json.loads(permit_path.read_text())

    reg._read_verified_permit = AsyncMock(side_effect=read_permit)
    return reg, old, new


async def wait_phase(reg, phase):
    for _ in range(100):
        st = reg._replacements.get("90000", {})
        if st.get("phase") == phase:
            return st
        await asyncio.sleep(0)
    raise AssertionError(str(reg._replacements))


def test_gated_replacement_cannot_cut_over_before_exact_approval(tmp_path):
    reg, old, new = configured(tmp_path)
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            await reg.replace_worker("90000")
            task = reg._replacement_tasks["90000"]
            st = await wait_phase(reg, "awaiting_approval")
            assert not reg._open_forward.called and not reg.stop_worker.called
            assert new.state == "verifying" and old.state == "ready"
            with pytest.raises(RuntimeError, match="changed"):
                await reg.approve_verification("90000", st["op"], "wrong-report", "admin")
            await reg.approve_verification("90000", st["op"], "report", "admin")
            await task
            assert st["phase"] == "done" and reg._open_forward.await_count == 1
            assert reg.stop_worker.await_args.args[0] == "90000"
            assert reg._submit.await_args.kwargs["verification"]["operation"] == st["verification_nonce"]
    _run(go())


@pytest.mark.parametrize("action", ["reject", "changed_config", "changed_worker", "expired"])
def test_approval_guards_leave_old_serving(tmp_path, action):
    reg, old, new = configured(tmp_path)
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            await reg.replace_worker("90000")
            task = reg._replacement_tasks["90000"]
            st = await wait_phase(reg, "awaiting_approval")
            if action == "reject":
                await reg.approve_verification("90000", st["op"], "report", "admin", reject=True)
                await task
                assert st["phase"] == "failed" and not st["cleanup_pending"]
                assert reg.stop_worker.await_args.args[0] == "90001"
            else:
                if action == "changed_config":
                    reg.cfg.models["glm-5.3"].toml_path.write_text('bad config')
                elif action == "changed_worker":
                    new.port += 1
                else:
                    st["approval_deadline_epoch"] = 0
                with pytest.raises((RuntimeError, ValueError)):
                    await reg.approve_verification("90000", st["op"], "report", "admin")
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert not reg._open_forward.called and old.state == "ready" and new.state == "verifying"
    _run(go())


@pytest.mark.parametrize("change", ["expired", "ended", "config"])
def test_approval_rechecks_after_async_refresh(tmp_path, change):
    reg, old, new = configured(tmp_path)
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            await reg.replace_worker("90000")
            task = reg._replacement_tasks["90000"]
            st = await wait_phase(reg, "awaiting_approval")
            event = reg._verification_events["90000"]
            async def change_during_extend(*args):
                if change == "expired":
                    st["approval_deadline_epoch"] = 0
                elif change == "ended":
                    st["phase"] = "failed"
                    reg._verification_events.pop("90000")
                else:
                    reg.cfg.models["glm-5.3"].toml_path.write_text('bad config')
                return True
            reg._replace_extend = AsyncMock(side_effect=change_during_extend)
            try:
                with pytest.raises((RuntimeError, ValueError)):
                    await reg.approve_verification("90000", st["op"], "report", "admin")
                assert not st.get("approval") and not event.is_set()
                assert not reg._release_verified_worker.called and not reg._open_forward.called
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
    _run(go())


def test_failed_suite_cancels_only_quarantined_successor(tmp_path):
    reg, old, new = configured(tmp_path)
    reg._run_worker_verification = AsyncMock(return_value={"ok": False, "checks": [{"name": "chat", "ok": False}]})
    _, st = _run(_replace_and_finish(reg))
    assert st["failed_at"] == "verifying" and not reg._open_forward.called
    reg.stop_worker.assert_awaited_once_with("90001")
    assert not st["cleanup_pending"] and old.state == "ready"


def test_failed_cleanup_never_marks_candidate_ready(tmp_path):
    reg, _, new = configured(tmp_path)
    reg._run_worker_verification = AsyncMock(return_value={"ok": False})
    reg.stop_worker = AsyncMock(side_effect=TimeoutError())
    _, st = _run(_replace_and_finish(reg))
    assert st["cleanup_pending"] and new.state == "verifying" and not reg._release_verified_worker.called
    # With no markers and a new gateway instance, state alone still prevents routing.
    reg._shared_replace.clear(); reg._reserved.clear()
    reg._cache = {"90001": new}
    assert reg.select_candidates(reg._cache, "glm-5.3", {"gateway-admin"}) == []


def test_rehearsal_never_releases_or_drains_old(tmp_path):
    reg, _, _ = configured(tmp_path)
    _, st = _run(_replace_and_finish(reg, verify_only=True))
    assert st["phase"] == "done" and st["rehearsal"] and not reg._release_verified_worker.called
    reg.stop_worker.assert_awaited_once_with("90001")
    assert not reg._open_forward.called


def test_config_validation_and_course_exclusion():
    assert not V.parse_settings(None).enabled
    for raw in ({"enabled": "yes"}, {"groups": ["course-101"]}, {"timeout_seconds": 0}, {"typo": True}):
        with pytest.raises(ValueError):
            V.parse_settings(raw)


def test_http_approval_auth_and_group_scope(client, test_env):
    reg = client.app.state.registry
    reg._replacements["90000"] = {"group": "gateway-admin", "phase": "awaiting_approval"}
    reg.approve_verification = AsyncMock(return_value={"accepted": True})
    path = "/v1/admin/workers/90000/verification/approve"
    assert client.post(path, json={"operation": "o", "report_id": "r"}).status_code == 401
    assert client.post(path, headers=hdr(test_env["tokens"]["member"]), json={"operation": "o", "report_id": "r"}).status_code in (401, 403)

    assert client.post(path, headers=hdr(test_env["tokens"]["project_owner"]), json={"operation": "o", "report_id": "r"}).status_code == 403
    assert client.post(path, headers=hdr(test_env["tokens"]["superadmin"]), json={"operation": "o", "report_id": "r"}).status_code == 200
    reg.approve_verification.assert_awaited_once()


def test_worker_verification_helper_python36_and_fifo(tmp_path):
    import ast, os
    ast.parse(HELPER.read_text(), feature_version=(3, 6))
    p = tmp_path / "fifo"
    os.mkfifo(p, 0o600)
    assert not helper.permitted({}, "op", "sha", str(p))


def test_verifying_registration_is_accepted_and_not_routed(client, test_env, tmp_path):
    cfg = test_env["cfg"]
    secret = tmp_path / "reg.secret"
    secret.write_text("synthetic-registration-secret"); secret.chmod(0o600)
    cfg.worker_registration_secret_file = str(secret)
    client.app.state.pg.dsn = "postgresql://never-connected"
    seen = []
    client.app.state.pg.upsert_worker = lambda wi, source="mirror": seen.append(wi)
    w = dataclasses.replace(_wi(90001), state="verifying", worker_key=True)
    response = client.post("/v1/workers/register", json=dataclasses.asdict(w),
                           headers={"Authorization": "Bearer synthetic-registration-secret"})
    assert response.status_code == 200 and seen[0].state == "verifying"
    reg = client.app.state.registry
    assert reg.select_candidates({"90001": seen[0]}, "glm-5.3", {"gateway-admin"}) == []


def test_model_profile_changes_invalidate_digest(tmp_path):
    reg, _, _ = configured(tmp_path)
    cfg = reg.cfg
    p = cfg.models["glm-5.3"].toml_path
    before = V.profile(cfg.models["glm-5.3"], cfg.groups["gateway-admin"], cfg.replacement_verification)
    p.write_text(p.read_text().replace("8192", "16384"))
    after = V.profile(cfg.models["glm-5.3"], cfg.groups["gateway-admin"], cfg.replacement_verification)
    assert before["config_digest"] != after["config_digest"]


def test_private_tunnel_never_changes_user_forward(tmp_path, monkeypatch):
    reg, _, new = configured(tmp_path)
    reg._run_worker_verification = W.WorkerRegistry._run_worker_verification.__get__(reg)
    reg._pick_local_port = lambda: 39123
    reg.ssh.open_forward = AsyncMock()
    reg.ssh.cancel_forward = AsyncMock()
    monkeypatch.setattr(V, "run_suite", AsyncMock(return_value={"ok": True}))
    r = _run(reg._run_worker_verification(new, expected(), 10))
    assert r["ok"] and not reg._forwards
    reg.ssh.open_forward.assert_awaited_once()
    reg.ssh.cancel_forward.assert_awaited_once()


def test_submit_script_passes_quarantine_and_rejects_cohost(tmp_path):
    from test_b2a_worker_auth import _submit
    env = {"LLMGW_VERIFY_OP": "a" * 32, "LLMGW_VERIFY_MODEL_SHA256": "b" * 64}
    result = _submit(tmp_path, env)
    assert result.returncode == 0, result.stderr
    assert "LLMGW_VERIFY_OP=" in result.stderr and "LLMGW_VERIFY_MODEL_SHA256=" in result.stderr
    result = _submit(tmp_path, env, tomls=2)
    assert result.returncode != 0 and "cohost" in result.stderr


def test_head_launch_files_must_match_before_submit(tmp_path):
    reg, _, _ = configured(tmp_path)
    reg.cfg.cluster_llm_gateway_home = "/synthetic/repo"
    proof = {"runtime_files": {"pbs/worker.pbs": "abc", "gateway/llm_gateway/verification.py": "def"}}
    reg.ssh.exec_remote = AsyncMock(return_value=(0, '{"pbs/worker.pbs":"old"}', ''))
    with pytest.raises(RuntimeError, match="head verification"):
        _run(reg._check_verification_launch_files(proof))
    reg.ssh.exec_remote = AsyncMock(return_value=(0, '{"pbs/worker.pbs":"abc"}', ''))
    _run(reg._check_verification_launch_files(proof))


def test_secret_change_invalidates_approval_profile(tmp_path):
    reg, _, _ = configured(tmp_path)
    spec = reg.cfg.models["glm-5.3"]
    grp = reg.cfg.groups["gateway-admin"]
    a = reg._make_verification_profile(spec, grp, reg.cfg.replacement_verification)
    Path(reg.cfg.worker_auth.secret_file).write_text("different-synthetic-secret" * 3)
    b = reg._make_verification_profile(spec, grp, reg.cfg.replacement_verification)
    assert a["config_digest"] != b["config_digest"]


VLLM_NAMES = ["glm-5.3", "default-group-medium", "lab-b-medium"]


def vllm_backend(req):
    # Real production shape: dev-mode server_info is unavailable.
    if req.headers.get("Authorization") != "Bearer " + KEY:
        return httpx.Response(401)
    if req.url.path == "/server_info":
        return httpx.Response(404)
    if req.url.path == "/version":
        return httpx.Response(200, json={"version": "0.31.0"})
    if req.url.path == "/v1/models":
        return httpx.Response(200, json={"data": [
            {"id": name, "root": "/synthetic/weights", "max_model_len": 8192}
            for name in VLLM_NAMES]})
    return backend(req)


def test_vllm_production_adapter_checks_alias_inference_without_dev_mode():
    seen = []
    def record(req):
        seen.append((req.url.path, json.loads(req.content or b"{}").get("model")))
        return vllm_backend(req)
    report = _run(run_suite(record, config=expected() | {"backend": "vllm", "served_names": VLLM_NAMES}))
    assert report["ok"] and report["limitations"]
    assert "tensor parallel" in report["limitations"][0]
    assert not any(path == "/server_info" for path, _ in seen)
    assert all(("/v1/chat/completions", name) in seen for name in VLLM_NAMES)


@pytest.mark.parametrize("failure", [
    "missing_alias", "wrong_root", "missing_root", "wrong_context", "duplicate_alias",
    "alias_inference", "version_auth", "version_missing",
])
def test_vllm_production_adapter_fails_closed(failure):
    def broken(req):
        if failure == "version_auth" and req.url.path == "/version":
            return httpx.Response(200, json={"version": "0.31.0"})
        result = vllm_backend(req)
        if result.status_code != 200:
            return result
        if req.url.path == "/version" and failure == "version_missing":
            return httpx.Response(200, json={})
        if req.url.path == "/v1/models":
            data = result.json()["data"]
            if failure == "missing_alias":
                data.pop()
            elif failure == "wrong_root":
                data[-1]["root"] = "/wrong/weights"
            elif failure == "missing_root":
                data[-1].pop("root")
            elif failure == "wrong_context":
                data[-1]["max_model_len"] = 4096
            elif failure == "duplicate_alias":
                data.append(dict(data[-1]))
            return httpx.Response(200, json={"data": data})
        if (failure == "alias_inference" and req.url.path == "/v1/chat/completions"
                and json.loads(req.content)["model"] == "default-group-medium"):
            return httpx.Response(404)
        return result
    report = _run(run_suite(broken, config=expected() | {"backend": "vllm", "served_names": VLLM_NAMES}))
    assert not report["ok"]


def test_vllm_profile_tracks_served_aliases_and_invalidates_on_change(tmp_path):
    reg, _, _ = configured(tmp_path)
    spec = reg.cfg.models["glm-5.3"]
    spec.backend_name = "vllm"
    with spec.toml_path.open("a") as f:
        f.write('sglang_env=["VLLM_SERVED_ALIASES=unused", '
                '"VLLM_SERVED_ALIASES=default-group-medium:lab-b-medium:default-group-medium"]\n')
    group = SimpleNamespace(name="gateway-admin")
    a = V.profile(spec, group, V.Settings())
    assert a["served_names"] == VLLM_NAMES
    spec.toml_path.write_text(spec.toml_path.read_text().replace("lab-b-medium", "default-group-dsv41"))
    b = V.profile(spec, group, V.Settings())
    assert b["served_names"] == ["glm-5.3", "default-group-medium", "default-group-dsv41"]
    assert a["config_digest"] != b["config_digest"]


def test_mid_release_timeout_uses_coordinated_rollback(tmp_path):
    reg, _, _ = configured(tmp_path)
    reg._release_verified_worker = AsyncMock(side_effect=TimeoutError())
    reg._roll_back_successor = AsyncMock()
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            await reg.replace_worker("90000")
            task = reg._replacement_tasks["90000"]
            st = await wait_phase(reg, "awaiting_approval")
            await reg.approve_verification("90000", st["op"], "report", "admin")
            await task
            assert st["failed_at"] == "releasing"
            reg._roll_back_successor.assert_awaited_once()
            reg.stop_worker.assert_not_awaited()
    _run(go())


def test_approval_timeout_confirms_candidate_cleanup(tmp_path):
    reg, _, new = configured(tmp_path)
    original = reg._run_worker_verification.side_effect
    def stale(w, e, t):
        return original(w, e, t) | {"finished_epoch": time.time() - 60}
    reg._run_worker_verification = AsyncMock(side_effect=stale)
    _, st = _run(_replace_and_finish(reg))
    assert st["failed_at"] == "awaiting_approval" and st["error"] == "TimeoutError"
    reg.stop_worker.assert_awaited_once_with("90001")
    assert not reg._open_forward.called and new.state == "verifying"


def test_public_status_does_not_expose_approver_or_private_profile(tmp_path):
    reg, _, _ = configured(tmp_path)
    reg._replacements["90000"] = {"verification_profile": {"weights": "/internal"}, "verification_nonce": "nonce",
                                   "approval": {"actor": "private-user", "approved": True}}
    public = reg.replacements_status(public=True)["90000"]
    assert "verification_nonce" not in public and "verification_profile" not in public
    assert "actor" not in public["approval"]
    assert reg.replacements_status()["90000"]["approval"]["actor"] == "private-user"


def test_gateway_restart_mid_approval_sweeps_orphaned_verifying_candidate(tmp_path):
    reg1, _, _ = configured(tmp_path)
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            await reg1.replace_worker("90000")
            task = reg1._replacement_tasks["90000"]
            st = await wait_phase(reg1, "awaiting_approval")
            assert reg1._submit.await_args.kwargs["verification"]["deadline_seconds"] == 310
            marker = {"old": "90000", "new": st["new"], "phase": st["phase"], "op": st["op"],
                      "expires_epoch": time.time() + 600}
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # Simulate a new gateway process after handover/restart while candidate 90001 is still verifying.
            reg2, _, new2 = configured(tmp_path)
            marker_file = tmp_path / "registry/90000.replace"          # on the shared registry
            marker_file.write_text(json.dumps(marker))
            assert await reg2._sweep_orphaned_verifying() == 0
            reg2.stop_worker.assert_not_awaited()
            assert reg2.select_candidates({"90001": new2}, "glm-5.3", {"gateway-admin"}) == []
            # Once the .replace marker expires and no live operation owns 90001, the sweep cancels it.
            marker_file.unlink()
            assert await reg2._sweep_orphaned_verifying() == 1
            reg2.stop_worker.assert_awaited_once_with("90001")
    _run(go())


def test_submit_script_validates_quarantine_deadline(tmp_path):
    from test_b2a_worker_auth import _submit
    env = {
        "LLMGW_VERIFY_OP": "a" * 32,
        "LLMGW_VERIFY_MODEL_SHA256": "b" * 64,
        "LLMGW_VERIFY_DEADLINE_S": "900",
    }
    ok = _submit(tmp_path, env)
    assert ok.returncode == 0 and "LLMGW_VERIFY_DEADLINE_S=900" in ok.stderr
    for bad in ("0", "30", "99999", "not-an-int"):
        res = _submit(tmp_path, env | {"LLMGW_VERIFY_DEADLINE_S": bad})
        assert res.returncode != 0 and "LLMGW_VERIFY_DEADLINE_S" in res.stderr


def _near_walltime(reg, old):
    from datetime import datetime, timedelta, timezone
    reg.cfg.replacement_lead_seconds = 900
    old.walltime_seconds = 3600
    old.started_at = (datetime.now(timezone.utc) - timedelta(seconds=3000)).isoformat(timespec="seconds")
    reg.find_pending_submit = AsyncMock(return_value=None)
    reg.find_inflight_job = AsyncMock(return_value=None)


def _seed_verified_baseline(reg, worker, digest=None):
    spec = reg.cfg.models[worker.served_model_name]
    grp = reg.cfg.groups[worker.group]
    prof = reg._make_verification_profile(spec, grp, reg.cfg.replacement_verification)
    rec = {
        "operation": "0" * 32,
        "model_sha256": prof["model_sha256"],
        "config_digest": digest or prof["config_digest"],
        "binding": V.binding(worker),
        "report_id": "baseline-report",
        "approval": {"actor": "admin", "approved": True, "at_epoch": time.time(), "report_id": "baseline-report"},
    }
    jid = worker.jobid.split(".")[0]
    reg._verified_digests[jid] = rec
    permit_path = Path(reg.cfg.cluster_registry_dir) / f"{jid}.verify-approved"
    permit_path.write_text(json.dumps(rec))
    permit_path.chmod(0o600)
    return rec


def test_prewalltime_auto_releases_when_config_digest_unchanged(tmp_path):
    reg, old, new = configured(tmp_path)
    _near_walltime(reg, old)
    _seed_verified_baseline(reg, old)
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            submitted = await reg._maybe_submit_replacements()
            assert submitted == 1
            task = reg._replacement_tasks["90000"]
            await task
            st = reg._replacements["90000"]
            assert st["phase"] == "done" and st["pre_walltime"] and st["auto_approve"]
            assert st["approval"]["actor"] == "auto:pre-walltime"
            reg._release_verified_worker.assert_awaited_once()
            reg._open_forward.assert_awaited_once()
            reg.stop_worker.assert_awaited_once_with("90000", progress=st)
            assert reg._verified_digests["90001"]["config_digest"] == st["verification_profile"]["config_digest"]
            assert reg._verified_digests["90001"]["binding"] == V.binding(new)
    _run(go())


def test_prewalltime_requires_human_approval_when_config_digest_changes(tmp_path):
    reg, old, _ = configured(tmp_path)
    _near_walltime(reg, old)
    _seed_verified_baseline(reg, old, digest="0" * 64)
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            submitted = await reg._maybe_submit_replacements()
            assert submitted == 1
            task = reg._replacement_tasks["90000"]
            st = await wait_phase(reg, "awaiting_approval")
            assert st["pre_walltime"] and not st["auto_approve"]
            assert not reg._release_verified_worker.called and not reg._open_forward.called
            await reg.approve_verification("90000", st["op"], "report", "admin")
            await task
            assert st["phase"] == "done" and st["approval"]["actor"] == "admin"
    _run(go())


def test_prewalltime_failure_cancels_alerts_and_suppresses_retry_loop(tmp_path):
    reg, old, new = configured(tmp_path)
    _near_walltime(reg, old)
    reg._run_worker_verification = AsyncMock(return_value={"ok": False, "checks": [{"name": "chat", "ok": False}]})
    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            assert await reg._maybe_submit_replacements() == 1
            await reg._replacement_tasks["90000"]
            st = reg._replacements["90000"]
            assert st["phase"] == "failed" and st["failed_at"] == "verifying"
            assert "auto-retry suppressed" in st["alert"]
            assert "90000" in reg._prewalltime_alerts
            reg.stop_worker.assert_awaited_once_with("90001")
            assert not reg._open_forward.called and old.state == "ready" and new.state == "verifying"
            # Subsequent pre-walltime ticks do not re-submit in a loop.
            assert await reg._maybe_submit_replacements() == 0
            assert reg._submit.await_count == 1
    _run(go())


@pytest.mark.parametrize("target", ["chat", "alias", "stream", "anthropic", "tools"])
def test_reasoning_exhausting_max_tokens_fails_with_clear_error(target):
    assert V.Settings().max_tokens == 1024
    assert V.parse_settings({"max_tokens": 4096}).max_tokens == 4096
    with pytest.raises(ValueError):
        V.parse_settings({"max_tokens": 4097})

    def reasoning_only(req):
        if req.headers.get("Authorization") != "Bearer " + KEY:
            return httpx.Response(401)
        path = req.url.path
        body = json.loads(req.content or b"{}")
        if target == "alias":
            if path in ("/version", "/v1/models"):
                return vllm_backend(req)
            if path == "/v1/chat/completions" and body.get("model") == "default-group-medium":
                return httpx.Response(200, json={"choices": [{"message": {
                    "role": "assistant", "content": None, "reasoning_content": "still thinking..."}}]})
            return vllm_backend(req)
        if target == "chat" and path == "/v1/chat/completions" and not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": "", "reasoning_content": "still thinking..."}}]})
        if target == "stream" and body.get("stream"):
            chunk = {"choices": [{"delta": {"content": None, "reasoning_content": "still thinking..."}}]}
            return httpx.Response(200, text="data: " + json.dumps(chunk) + "\r\n\r\ndata: [DONE]\r\n\r\n")
        if target == "anthropic" and path == "/v1/messages":
            return httpx.Response(200, json={"content": [{"type": "thinking", "thinking": "still thinking..."}]})
        if target == "tools" and body.get("tool_choice") == "none":
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": "", "reasoning": "still thinking..."}}]})
        return backend(req)

    cfg = expected() | ({"backend": "vllm", "served_names": VLLM_NAMES} if target == "alias" else {})
    report = _run(run_suite(reasoning_only, config=cfg))
    assert not report["ok"]
    failed = report["checks"][-1]
    assert not failed["ok"] and "reasoning exhausted max_tokens before final answer" in failed["error"]


def test_worker_pbs_write_registry_preserves_verifying_in_outbox_and_marks_release(tmp_path):
    import os
    import subprocess
    from test_registration_diagnostics import _fn
    reg_file = tmp_path / "90001.json"
    outbox_log = tmp_path / "outbox.log"
    script = (
        "set -euo pipefail\n"
        + _fn("write_registry")
        + '\n_reg_enqueue() { printf "%s:%s\\n" "$1" "$(python3 -c \'import json,sys;print(json.load(open(sys.argv[1]))["state"])\' "$REG_FILE")" >> "$OUTBOX_LOG"; }\n'
        + 'LLMGW_VERIFY_RELEASED=0\n'
        + 'write_registry ready\n'
        + 'printf "released_before=%s\\n" "$LLMGW_VERIFY_RELEASED"\n'
        + 'python3 - "$REG_FILE" "$PERMIT_FILE" <<\'EOF\'\n'
        + 'import json, os, sys\n'
        + 'rec = json.load(open(sys.argv[1]))\n'
        + 'binding = {k: rec[k] for k in ("jobid", "host", "port", "started_at", "served_model_name", "group", "worker_key") if k in rec}\n'
        + 'binding["priority_scheduling"] = bool(rec.get("priority_scheduling"))\n'
        + 'permit = {"operation": os.environ["LLMGW_VERIFY_OP"], "model_sha256": os.environ["LLMGW_VERIFY_MODEL_SHA256"], "binding": binding, "report_id": "r"}\n'
        + 'fd = os.open(sys.argv[2], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n'
        + 'with os.fdopen(fd, "w") as f: json.dump(permit, f)\n'
        + 'EOF\n'
        + 'write_registry ready\n'
        + 'printf "released_after=%s\\n" "$LLMGW_VERIFY_RELEASED"\n'
    )
    env = dict(
        os.environ,
        REPO_DIR=str(ROOT),
        LLMGW_VERIFY_HELPERS=str(ROOT / "pbs" / "_backends"),
        REGISTRY_DIR=str(tmp_path),
        REG_FILE=str(reg_file),
        REG_TMP=str(tmp_path / "90001.json.tmp"),
        PERMIT_FILE=str(tmp_path / "90001.verify-approved"),
        OUTBOX_LOG=str(outbox_log),
        PBS_JOBID="90001.PBS_SERVER",
        SERVED_NAME="glm-5.3",
        MODEL_NAME="glm-5.3",
        BACKEND="sglang",
        HOST="node02",
        PORT="30001",
        STARTED_AT="2026-10-20T12:00:00+08:00",
        WALLTIME_SECONDS="3600",
        IDLE_TIMEOUT="600",
        LLMGW_GROUP="gateway-admin",
        PBS_PROJECT="13004268",
        LLMGW_SUBMIT_REASON="replacement",
        LLMGW_WORKER_KEY_ACTIVE="1",
        LLMGW_PRIORITY_ACTIVE="0",
        LLMGW_VERIFY_OP="a" * 32,
        LLMGW_VERIFY_MODEL_SHA256="b" * 64,
    )
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=15)
    assert res.returncode == 0, res.stderr
    assert outbox_log.read_text().splitlines() == ["verifying:verifying", "ready:ready"]
    assert "released_before=0" in res.stdout and "released_after=1" in res.stdout


def test_verify_approved_permit_cleaned_up_on_exit_stop_and_reap(tmp_path):
    import os
    import subprocess
    from datetime import datetime, timedelta, timezone
    from test_registration_diagnostics import _fn
    # 1. worker.pbs remove_registry deletes <jobid>.verify-approved alongside <jobid>.json.
    reg_file = tmp_path / "90001.json"
    permit_file = tmp_path / "90001.verify-approved"
    reg_file.write_text("{}")
    permit_file.write_text("{}")
    script = (
        "set -euo pipefail\n"
        + _fn("remove_registry")
        + "\n_reg_stop_reporter() { :; }\nself_register() { :; }\nremove_registry stopped\n"
    )
    res = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env=dict(os.environ, REG_FILE=str(reg_file), REG_TMP=str(tmp_path / "90001.json.tmp")),
        timeout=10,
    )
    assert res.returncode == 0, res.stderr
    assert not reg_file.exists() and not permit_file.exists()

    # 2. Gateway stop_worker and _reap_stale_registry remove <jobid>.verify-approved.
    reg = _reg()
    reg.stop_worker = W.WorkerRegistry.stop_worker.__get__(reg)
    reg._qdel_confirmed = AsyncMock(return_value=("qdel rc=0: ok", True))
    old_started = (datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat(timespec="seconds")
    stale_worker = dataclasses.replace(_wi(90001), started_at=old_started)
    reg.refresh = AsyncMock(return_value={"90001": stale_worker})
    reg.ssh.exec_remote = AsyncMock(return_value=(0, "90000\n", ""))
    with patch.object(W.asyncio, "sleep", _no_sleep):
        stop_res = _run(reg.stop_worker("90001"))
        assert stop_res["stopped"]
        stop_cmd = reg.ssh.exec_remote.await_args.args[0][-1]
        assert "90001.verify-approved" in stop_cmd
        reg.ssh.exec_remote.reset_mock()
        reg.ssh.exec_remote.side_effect = [(0, "90000\n", ""), (0, "", ""), (0, "copied\n", "")]
        reaped = _run(reg._reap_stale_registry())
        assert reaped == 1
        reap_cmds = [call.args[0][-1] for call in reg.ssh.exec_remote.await_args_list]
        assert any("90001.verify-approved" in c for c in reap_cmds)


def test_finding1_changed_config_or_missing_baseline_requires_manual_approval(tmp_path):
    # 1. Missing baseline + config change before first pre-walltime tick must NOT auto-approve.
    reg, old, _ = configured(tmp_path / "missing_baseline")
    _near_walltime(reg, old)
    reg.cfg.models["glm-5.3"].toml_path.write_text('''[model]
weights_dir="/changed/weights"
[backend_args]
max_model_len=8192
tensor_parallel_size=1
''')

    async def go_missing():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            submitted = await reg._maybe_submit_replacements()
            assert submitted == 1
            task = reg._replacement_tasks["90000"]
            st = await wait_phase(reg, "awaiting_approval")
            assert st["pre_walltime"] and not st["auto_approve"]
            assert st["predecessor_baseline"] is None
            assert not reg._release_verified_worker.called
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    _run(go_missing())

    # 2. Restarted gateway recovers attested baseline from <old>.verify-approved when binding and digest match,
    #    but requires manual approval if the model config or worker incarnation changed.
    reg_before, old_before, _ = configured(tmp_path / "before")
    _near_walltime(reg_before, old_before)
    _seed_verified_baseline(reg_before, old_before)

    reg_after, old_after, _ = configured(tmp_path / "after")
    old_after.started_at = old_before.started_at
    _near_walltime(reg_after, old_after)
    old_after.started_at = old_before.started_at
    reg_after.cfg.models["glm-5.3"].toml_path.write_text('''[model]
weights_dir="/changed/weights"
[backend_args]
max_model_len=8192
tensor_parallel_size=1
''')

    async def go_changed_after_restart():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            assert await reg_after._maybe_submit_replacements() == 1
            task = reg_after._replacement_tasks["90000"]
            st = await wait_phase(reg_after, "awaiting_approval")
            assert st["pre_walltime"] and not st["auto_approve"]
            assert st["predecessor_baseline"] is not None
            assert st["predecessor_baseline"]["config_digest"] != st["verification_profile"]["config_digest"]
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    _run(go_changed_after_restart())

    # 3. Incarnation mismatch (different port or started_at) rejects the persisted permit baseline.
    reg_reincarnated, old_reincarnated, _ = configured(tmp_path / "after")
    _near_walltime(reg_reincarnated, old_reincarnated)
    old_reincarnated.port += 10
    assert _run(reg_reincarnated._verified_baseline_for(old_reincarnated)) is None


def test_finding2_failed_marker_read_or_active_lease_defers_orphan_verifying_sweep(tmp_path):
    # 1. Postgres returns verifying worker while shared storage SSH scrape fails: sweep must NOT cancel.
    reg, old, new = configured(tmp_path)
    reg.cfg.registry_mode = "enforce"
    reg.cfg.postgres_dsn = "synthetic-not-connected"
    reg.pg = SimpleNamespace(upsert_worker=lambda *a: None, delete_worker=lambda *a: None)
    reg._registry_from_db = AsyncMock(return_value={"90000": old, "90001": new})
    reg.ssh.exec_remote = AsyncMock(return_value=(255, "", "ssh down"))
    reg.refresh = W.WorkerRegistry.refresh.__get__(reg)

    async def go_ssh_down():
        assert await reg._sweep_orphaned_verifying() == 0
        assert not reg._markers_fresh_ok
        reg.stop_worker.assert_not_awaited()

    _run(go_ssh_down())

    # 2. Unreadable .replace marker emitted by scrape marks _markers_fresh_ok=False and defers sweep.
    reg2, old2, new2 = configured(tmp_path / "unreadable")
    reg2.cfg.registry_mode = "enforce"
    reg2.cfg.postgres_dsn = "synthetic-not-connected"
    reg2.pg = SimpleNamespace(upsert_worker=lambda *a: None, delete_worker=lambda *a: None)
    reg2._registry_from_db = AsyncMock(return_value={"90000": old2, "90001": new2})
    reg2.ssh.exec_remote = AsyncMock(return_value=(0, '\n===REPLACE===\n{"_read_error":"90000.replace"}\n---END---\n', ""))
    reg2.refresh = W.WorkerRegistry.refresh.__get__(reg2)

    async def go_unreadable():
        assert await reg2._sweep_orphaned_verifying() == 0
        assert not reg2._markers_fresh_ok
        reg2.stop_worker.assert_not_awaited()

    _run(go_unreadable())

    # 3. When lease_mode != "off" and a predecessor replacement lease is held (or LeaseError occurs),
    #    the sweep defers cancellation even if no marker was seen yet.
    from llm_gateway.db import leases as L

    reg3, _, new3 = configured(tmp_path / "leased")
    reg3._cache["90001"] = new3
    reg3.cfg.submit_lease_mode = "enforce"
    reg3.cfg.postgres_dsn = "postgresql://synthetic"

    async def go_leased():
        with patch.object(L, "find", AsyncMock(return_value={"holder": "gw#1"})):
            assert await reg3._sweep_orphaned_verifying() == 0
            reg3.stop_worker.assert_not_awaited()
        with patch.object(L, "find", AsyncMock(side_effect=L.LeaseError("db down"))):
            assert await reg3._sweep_orphaned_verifying() == 0
            reg3.stop_worker.assert_not_awaited()

    _run(go_leased())


def test_finding3_prewalltime_failure_suppression_persists_across_restart_until_operator_retry_or_stop(tmp_path):
    reg1, old1, _ = configured(tmp_path / "before")
    _near_walltime(reg1, old1)
    reg1._run_worker_verification = AsyncMock(return_value={"ok": False, "checks": [{"name": "chat", "ok": False}]})

    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            assert await reg1._maybe_submit_replacements() == 1
            await reg1._replacement_tasks["90000"]
            assert reg1._replacements["90000"]["phase"] == "failed"
            assert reg1.prewalltime_failed("90000") is not None

            # Fresh gateway instance after restart or failover reads shared <old>.replace marker
            # and refuses automatic pre-walltime retries for the same predecessor.
            reg2, old2, _ = configured(tmp_path / "after")
            _near_walltime(reg2, old2)
            assert await reg2._maybe_submit_replacements() == 0
            assert reg2._submit.await_count == 0
            alert = reg2.prewalltime_failed("90000")
            assert alert is not None and "auto-retry suppressed" in alert["alert"]
            with pytest.raises(RuntimeError, match=r"suppressed: pre-walltime verification failed \(chat\)"):
                await reg2.replace_worker("90000", pre_walltime=True)

            # Explicit operator retry (pre_walltime=False) clears the suppression and starts replacement.
            await reg2.replace_worker("90000", pre_walltime=False)
            task = reg2._replacement_tasks["90000"]
            st = await wait_phase(reg2, "awaiting_approval")
            assert not st["pre_walltime"]
            assert reg2.prewalltime_failed("90000") is None
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # Confirmed predecessor termination (stop_worker) also clears persisted prewalltime_failed state.
            await reg2._replace_marker_write("90000", {"old": "90000", "served": "glm-5.3", "group": "gateway-admin",
                                                       "phase": "prewalltime_failed", "op": "op-fail",
                                                       "alert": "pre-walltime failed"}, 86400)
            reg2._prewalltime_alerts["90000"] = {"jobid": "90000", "alert": "pre-walltime failed"}
            assert reg2.prewalltime_failed("90000") is not None
            reg2.stop_worker = W.WorkerRegistry.stop_worker.__get__(reg2)
            reg2._qdel_confirmed = AsyncMock(return_value=("qdel rc=0: ok", True))
            stop_res = await reg2.stop_worker("90000")
            assert stop_res["stopped"]
            assert reg2.prewalltime_failed("90000") is None

    _run(go())


def test_review_949b4c6_1_rejected_contender_does_not_clobber_active_replacement_marker(tmp_path):
    reg, old, new = configured(tmp_path)
    _near_walltime(reg, old)
    marker = {
        "old": "90000", "new": "90001", "served": old.served_model_name,
        "models": [old.served_model_name], "group": old.group,
        "op": "other-gateway#owned", "phase": "awaiting_approval",
        "expires_epoch": 9999999999,
    }
    calls = 0

    async def refresh(**kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            # Another operation becomes visible between the scheduler's first
            # snapshot and replace_worker's forced refresh.
            reg._shared_replace["90000"] = marker.copy()
            (tmp_path / "registry/90000.replace").write_text(json.dumps(marker))
        reg._cache = {"90000": old, "90001": new}
        return reg._cache.copy()

    reg.refresh = AsyncMock(side_effect=refresh)

    async def go():
        assert await reg._maybe_submit_replacements() == 0
        written = json.loads((tmp_path / "registry/90000.replace").read_text())
        assert reg._submit.await_count == 0
        assert written["op"] == marker["op"]
        assert written["phase"] == "awaiting_approval"
        assert reg.prewalltime_failed("90000") is None

        # Direct marker write with a mismatched op is also rejected.
        assert not await reg._replace_marker_write(
            "90000",
            {
                "old": "90000",
                "new": None,
                "served": old.served_model_name,
                "models": [old.served_model_name],
                "group": old.group,
                "phase": "prewalltime_failed",
                "pre_walltime": True,
                "gateway_id": "gw2",
                "op": "gw2#contender",
                "started_at": "2026-10-20T00:00:00+00:00",
            },
            86400,
        )
        written_after = json.loads((tmp_path / "registry/90000.replace").read_text())
        assert written_after["op"] == marker["op"]
        assert written_after["phase"] == "awaiting_approval"

    _run(go())


def test_review_949b4c6_2_reaper_retains_active_replacement_and_orphan_sweep_honors_lease(tmp_path):
    from llm_gateway.db import leases as L

    reg, old, new = configured(tmp_path)
    reg.cfg.submit_lease_mode = "enforce"
    reg.cfg.postgres_dsn = "synthetic-only"
    marker = {
        "old": "90000", "new": "90001", "served": old.served_model_name,
        "models": [old.served_model_name], "group": old.group,
        "op": "live-owner#waiting", "phase": "awaiting_approval",
        "expires_epoch": 9999999999,
    }
    old.reg_file = "90000.json"
    new.reg_file = "90001.json"
    registry = {"90000": old, "90001": new}

    async def refresh(**kw):
        reg._cache = registry.copy()
        reg._shared_replace = {}
        for path in (tmp_path / "registry").glob("*.replace"):
            reg._shared_replace[path.stem] = json.loads(path.read_text())
        reg._markers_fresh_ok = True
        return reg._cache.copy()

    async def ssh(argv, **kw):
        command = argv[-1]
        if "qstat" in command:
            return 0, "90001\n", ""
        if command.startswith("rm -f "):
            if "90000.replace" in command:
                (tmp_path / "registry/90000.replace").unlink()
            registry.pop("90000", None)
            return 0, "", ""
        raise AssertionError(command)

    reg.refresh = AsyncMock(side_effect=refresh)
    reg.ssh.exec_remote = AsyncMock(side_effect=ssh)
    reg._finalize_worker_exit = AsyncMock()
    reg._pbs_users_expr = lambda: "synthetic"

    async def go():
        await reg._replace_marker_write("90000", marker, 600)
        assert await reg._reap_stale_registry() == 1
        assert (tmp_path / "registry/90000.replace").exists()

        find = AsyncMock(return_value={"owner": "live-owner#waiting"})
        with (
            patch.object(L, "find", find),
            patch.object(L, "acquire", AsyncMock(return_value=(True, None))),
            patch.object(L, "release", AsyncMock()),
        ):
            count = await reg._sweep_orphaned_verifying()
        assert count == 0
        assert reg.stop_worker.await_count == 0
        assert find.await_count == 1

    _run(go())


def test_review_949b4c6_3_temporary_capacity_refusal_does_not_suppress_subsequent_prewalltime_renewal(tmp_path):
    reg, old, _ = configured(tmp_path)
    _near_walltime(reg, old)
    reg.pbs_capacity = AsyncMock(return_value={
        "decision": "refused", "reason": "no_free_node", "detail": "temporarily full",
    })

    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            assert await reg._maybe_submit_replacements() == 0
            assert reg._submit.await_count == 0
            assert reg.pbs_capacity.await_count == 1
            assert reg.prewalltime_failed("90000") is None

            reg.pbs_capacity.return_value = {"decision": "allowed", "ok": True}
            assert await reg._maybe_submit_replacements() == 1
            assert reg.pbs_capacity.await_count == 2
            assert reg._submit.await_count == 1
            task = reg._replacement_tasks["90000"]
            await wait_phase(reg, "awaiting_approval")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    _run(go())


def test_review_949b4c6_4_failed_prewalltime_marker_write_retains_lease_until_persisted_or_cleared(tmp_path):
    """Lease mode: the Postgres record is the authority and is written first. While nothing
    durable exists the replacement lease is kept and no marker is written; once the record
    exists the lease is released, and the marker (details only) follows when it can."""
    outage = {"down": False}
    table, patches = _fake_lease_db(outage)
    reg, old, _ = configured(tmp_path)
    _near_walltime(reg, old)
    _lease_mode(reg)
    orig_write = reg._replace_marker_write
    reg._replace_marker_write = AsyncMock(return_value=False)
    failed = {"old": "90000", "new": "90001", "op": "owner#failed", "served": "glm-5.3", "group": "gateway-admin"}

    async def go():
        from llm_gateway.db import leases as L
        for p in patches:
            p.start()
        try:
            await L.acquire("synthetic-only", "replace:90000", "owner#failed", 600)
            outage["down"] = True                      # Postgres fails at the failure
            await reg._keep_prewalltime_failed("90000", failed)
            assert "replace:90000" in table and reg._replace_marker_write.await_count == 0
            assert reg.prewalltime_failed("90000") is not None
            assert reg._prewalltime_unpersisted["90000"]["recorded"] is False

            outage["down"] = False                     # back; the marker still cannot be written
            assert await reg._maybe_submit_replacements() == 0
            assert "replace:90000" not in table and "prewalltime_failed:90000" in table
            assert table["prewalltime_failed:90000"].owner == "prewalltime-failed#owner#failed"
            assert reg._prewalltime_unpersisted["90000"]["marker_ok"] is False

            reg._replace_marker_write = orig_write     # marker writes recover
            assert await reg._maybe_submit_replacements() == 0
            assert "90000" not in reg._prewalltime_unpersisted
            assert reg._shared_replace["90000"]["phase"] == "prewalltime_failed"
            assert reg.prewalltime_failed("90000")["op"] == "owner#failed"
        finally:
            for p in patches:
                p.stop()
    _run(go())


def test_prewalltime_failed_marker_does_not_expire_by_ttl():
    raw = json.dumps({
        "old": "90000",
        "new": "90001",
        "served": "glm-5.3",
        "models": ["glm-5.3"],
        "group": "gateway-admin",
        "phase": "prewalltime_failed",
        "pre_walltime": True,
        "gateway_id": "gateway-a",
        "op": "gateway-a#expired-ttl",
        "started_at": "2026-10-01T00:00:00+00:00",
        "expires_epoch": 1,
    })
    parsed, ok = W.WorkerRegistry._parse_replace_markers_checked(raw)
    assert ok
    assert "90000" in parsed
    assert parsed["90000"]["phase"] == "prewalltime_failed"






# ---- review of 462bab0 --------------------------------------------------------------
FAILED_SUITE = {"ok": False, "checks": [{"name": "chat", "ok": False}]}


def _fake_lease_db(outage=None):
    """In-memory stand-in for submit_leases with the CAS semantics of db.leases.
    `outage`: a dict; while outage["down"] is true every call raises LeaseError."""
    from llm_gateway.db import leases as L
    table = {}
    outage = outage if outage is not None else {"down": False}

    def _check():
        if outage.get("down"):
            raise L.LeaseError("synthetic outage")

    async def acquire(dsn, key, owner, ttl, *, slot=0, grp=None):
        _check()
        now = time.time()
        cur = table.get(key)
        if cur and cur.expires_at > now and cur.owner != owner:
            return False, cur
        table[key] = L.Lease(served_name=key, slot=slot, owner=owner, grp=grp, acquired_at=now, expires_at=now + ttl)
        return True, table[key]

    async def acquire_fenced(dsn, key, owner, ttl, *, fence, fence_owner, grp=None):
        _check()                                # one call = one statement: nothing interleaves
        f = table.get(fence)
        if not (f and f.owner == fence_owner and f.expires_at > time.time()):
            cur = table.get(key)
            return False, (cur if cur and cur.expires_at > time.time() and cur.owner != owner else None)
        return await acquire(dsn, key, owner, ttl, grp=grp)

    async def release(dsn, key, owner, *, slot=0):
        _check()
        cur = table.get(key)
        if cur and cur.owner == owner:
            table.pop(key)
            return True
        return False

    async def find(dsn, key, *, slot=0):
        _check()
        cur = table.get(key)
        return cur if cur and cur.expires_at > time.time() else None

    async def list_prefix(dsn, prefix):
        _check()
        return [v for k, v in sorted(table.items()) if k.startswith(prefix) and v.expires_at > time.time()]

    patches = [patch.object(L, name, AsyncMock(side_effect=fn))
               for name, fn in (("acquire", acquire), ("acquire_fenced", acquire_fenced), ("release", release),
                                ("find", find), ("list_prefix", list_prefix))]
    return table, patches


def _lease_mode(reg):
    reg.cfg.submit_lease_mode = "enforce"
    reg.cfg.postgres_dsn = "synthetic-only"


def test_review_462bab0_1_boot_failure_is_retried_then_suppressed_after_the_limit(tmp_path):
    """A candidate that dies while booting is no verdict on it: retried after a back-off,
    suppressed only after _PREWALLTIME_RETRY_LIMIT failures, with the real phase in the alert."""
    reg, old, new = configured(tmp_path)
    _near_walltime(reg, old)
    new.state = "booting"
    reg._check_boot_alive = AsyncMock(side_effect=RuntimeError("successor ended during boot"))
    limit = W.WorkerRegistry._PREWALLTIME_RETRY_LIMIT

    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            for attempt in range(1, limit + 1):
                assert await reg._maybe_submit_replacements() == 1
                await reg._replacement_tasks["90000"]
                assert reg._replacements["90000"]["failed_at"] == "booting"
                if attempt == limit:
                    break
                retry = reg._prewalltime_retry["90000"]
                assert retry["attempts"] == attempt and reg.prewalltime_failed("90000") is None
                assert not (tmp_path / "registry/90000.replace").exists()        # released, not suppressed
                status = reg.replacements_status(public=True)["90000"]
                assert status["prewalltime_retry"]["attempts"] == attempt
                assert "next_at_monotonic" not in status["prewalltime_retry"]
                assert await reg._maybe_submit_replacements() == 0               # inside the back-off
                retry["next_at_monotonic"] = 0                                    # back-off elapsed
            assert reg._run_worker_verification.await_count == 0
            assert reg._submit.await_count == limit
            alert = reg.prewalltime_failed("90000")
            assert alert["suppressed_reason"] == "retry_limit"
            assert f"failed {limit} times in a row (last at booting" in alert["alert"]
            assert "verification failed" not in alert["alert"]
            marker = json.loads((tmp_path / "registry/90000.replace").read_text())
            assert marker["phase"] == "prewalltime_failed" and marker["suppressed_reason"] == "retry_limit"
            assert await reg._maybe_submit_replacements() == 0
            assert reg._submit.await_count == limit
    _run(go())


@pytest.mark.parametrize("verdict", ["failed", "rejected", "approval_expired"])
def test_review_462bab0_1_only_a_verdict_on_the_candidate_suppresses_at_once(tmp_path, verdict):
    reg, old, _ = configured(tmp_path)
    _near_walltime(reg, old)
    if verdict == "failed":
        reg._run_worker_verification = AsyncMock(return_value=FAILED_SUITE)
    elif verdict == "approval_expired":                     # no attested baseline -> manual approval
        reg._run_worker_verification = AsyncMock(side_effect=lambda w, e, t: {
            "ok": True, "binding": V.binding(w), "config_digest": e["config_digest"],
            "report_id": "report", "finished_epoch": time.time() - 60, "checks": []})

    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            assert await reg._maybe_submit_replacements() == 1
            task = reg._replacement_tasks["90000"]
            if verdict == "rejected":
                st = await wait_phase(reg, "awaiting_approval")
                await reg.approve_verification("90000", st["op"], "report", "gateway-admin/admin", reject=True)
            await task
            st = reg._replacements["90000"]
            assert st["phase"] == "failed" and st["suppressed_reason"] == {
                "failed": "verification_failed", "rejected": "rejected", "approval_expired": "approval_expired"}[verdict]
            assert "auto-retry suppressed" in st["alert"] and "gateway-admin/admin" not in st["alert"]
            assert "90000" not in reg._prewalltime_retry
            assert await reg._maybe_submit_replacements() == 0
            assert reg._submit.await_count == 1
    _run(go())


def test_review_462bab0_2_suppression_survives_restart_via_postgres_record(tmp_path):
    """The marker cannot be written at the failure. The Postgres record is, so the lease is
    released; a gateway started afterwards shows the alert, does not renew, and an operator
    retry clears the record and proceeds (no 7-day lease to wait out)."""
    table, patches = _fake_lease_db()
    reg, old, _ = configured(tmp_path / "before")
    _near_walltime(reg, old)
    _lease_mode(reg)
    reg._run_worker_verification = AsyncMock(return_value=FAILED_SUITE)
    write = reg._replace_marker_write

    async def no_failure_marker(jid, st, ttl):
        if st.get("phase") == "prewalltime_failed":
            return False
        return await write(jid, st, ttl)
    reg._replace_marker_write = AsyncMock(side_effect=no_failure_marker)

    async def go():
        for p in patches:
            p.start()
        try:
            with patch.object(W.asyncio, "sleep", _no_sleep):
                assert await reg._maybe_submit_replacements() == 1
                await reg._replacement_tasks["90000"]
            record = table["prewalltime_failed:90000"]
            assert record.owner.startswith("prewalltime-failed#") and record.grp == "gateway-admin"
            assert record.expires_at - time.time() > 60 * 86400          # outlasts the longest walltime
            assert "replace:90000" not in table                            # released once recorded
            assert reg._prewalltime_unpersisted["90000"]["marker_ok"] is False

            # A new gateway process; the failed operation's own marker has expired.
            (tmp_path / "registry/90000.replace").unlink(missing_ok=True)
            reg2, old2, _ = configured(tmp_path / "after")
            _near_walltime(reg2, old2)
            _lease_mode(reg2)
            with patch.object(W.asyncio, "sleep", _no_sleep):
                assert await reg2._maybe_submit_replacements() == 0
                assert reg2._submit.await_count == 0
                status = reg2.replacements_status(public=True)["90000"]
                assert status["source"] == "postgres" and "auto-retry suppressed" in status["alert"]
                with pytest.raises(RuntimeError, match="suppressed"):
                    await reg2.replace_worker("90000", pre_walltime=True)
                st = await reg2.replace_worker("90000")                    # explicit operator retry
                assert st["new"] == "90001" and "prewalltime_failed:90000" not in table
                assert reg2.prewalltime_failed("90000") is None
                reg2._replacement_tasks["90000"].cancel()
        finally:
            for p in patches:
                p.stop()
    _run(go())


def test_review_462bab0_2_postgres_unreadable_never_renews(tmp_path):
    from llm_gateway.db import leases as L
    reg, old, _ = configured(tmp_path)
    _near_walltime(reg, old)
    _lease_mode(reg)

    async def go():
        with patch.object(L, "find", AsyncMock(side_effect=L.LeaseError("down"))), \
                patch.object(L, "list_prefix", AsyncMock(side_effect=L.LeaseError("down"))):
            assert await reg._maybe_submit_replacements() == 0
            assert reg._submit.await_count == 0
            assert "Postgres" in reg._prewalltime_deferrals["90000"]["error"]
    _run(go())


def _pbs(reg, listing="95000\n", jobs=None):
    """Cluster stand-in: `qstat -u` lists `listing`; `qstat -x -f -F json <jid>` answers from
    `jobs` ({jid: state letter, "unknown", or "fail"}; a job not listed is still running)."""
    jobs = jobs or {}

    async def exec_remote(argv, **kw):
        cmd = argv[-1]
        m = re.search(r"qstat -x -f -F json (\d+)", cmd)
        if m is None:
            return 0, listing, ""
        answer = jobs.get(m.group(1), "R")
        if answer == "fail":
            return 255, "", "ssh: connect timed out"
        if answer == "unknown":
            return 0, f"__ERR__=qstat: Unknown Job Id {m.group(1)}.PBS_SERVER\n__RC__=153\n", ""
        return 0, json.dumps({"Jobs": {f"{m.group(1)}.PBS_SERVER": {"job_state": answer}}}) + "\n__RC__=0\n", ""
    reg.ssh.exec_remote = AsyncMock(side_effect=exec_remote)


def _ended_predecessor(reg, tmp_path, qstat="95000\n", jobs=None):
    """90000 ended on its own (worker.pbs removed 90000.json); 95000 still runs."""
    other = _wi(95000, served="other-model")
    reg_dir = tmp_path / "registry"

    async def refresh(**kw):
        raw = "".join(f"{p.read_text()}\n---END---\n" for p in sorted(reg_dir.glob("*.replace")))
        reg._shared_replace, reg._markers_fresh_ok = W.WorkerRegistry._parse_replace_markers_checked(raw)
        reg._cache = {"95000": other}
        return dict(reg._cache)
    reg.refresh = AsyncMock(side_effect=refresh)
    _pbs(reg, qstat, jobs)


def test_review_462bab0_3_reaper_clears_suppression_once_the_predecessor_ended(tmp_path):
    table, patches = _fake_lease_db()
    reg, old, _ = configured(tmp_path)
    _near_walltime(reg, old)
    _lease_mode(reg)
    reg._run_worker_verification = AsyncMock(return_value=FAILED_SUITE)

    async def go():
        for p in patches:
            p.start()
        try:
            with patch.object(W.asyncio, "sleep", _no_sleep):
                assert await reg._maybe_submit_replacements() == 1
                await reg._replacement_tasks["90000"]
            marker = tmp_path / "registry/90000.replace"
            assert marker.exists() and "prewalltime_failed:90000" in table

            # While 90000 still runs, the reaper keeps the suppression.
            _pbs(reg, "90000\n90001\n")
            await reg._reap_stale_registry()
            assert marker.exists() and "prewalltime_failed:90000" in table

            # Unregistered, but PBS still runs it, or cannot tell: kept.
            for answer in ("R", "fail"):
                _ended_predecessor(reg, tmp_path, jobs={"90000": answer})
                await reg._reap_stale_registry()
                assert marker.exists() and "prewalltime_failed:90000" in table

            # PBS says it ended: marker, record and alert are cleared.
            _ended_predecessor(reg, tmp_path, jobs={"90000": "unknown"})
            await reg._reap_stale_registry()
            assert not marker.exists() and "prewalltime_failed:90000" not in table
            assert reg.prewalltime_failed("90000") is None
            reg2, _, _ = configured(tmp_path / "fresh")
            _ended_predecessor(reg2, tmp_path)
            await reg2.refresh()
            assert "90000" not in reg2.replacements_status()
        finally:
            for p in patches:
                p.stop()
    _run(go())


def test_review_462bab0_4_persistent_pre_submit_refusal_becomes_an_alert(tmp_path):
    reg, old, _ = configured(tmp_path)
    _near_walltime(reg, old)
    reg.pbs_capacity = AsyncMock(return_value={"decision": "refused", "reason": "no_free_node", "detail": "full"})
    after = W.WorkerRegistry._PREWALLTIME_DEFERRAL_ALERT_AFTER

    async def go():
        with patch.object(W.asyncio, "sleep", _no_sleep):
            for n in range(1, after + 1):
                assert await reg._maybe_submit_replacements() == 0
                d = reg.replacements_status(public=True)["90000"]
                assert d["phase"] == "prewalltime_deferred" and d["count"] == n and "no_free_node" in d["error"]
                assert ("alert" in d) == (n >= after)
            assert "with no successor" in d["alert"] and reg.prewalltime_failed("90000") is None
            reg.pbs_capacity.return_value = {"decision": "allowed", "ok": True}
            assert await reg._maybe_submit_replacements() == 1
            assert "90000" not in reg._prewalltime_deferrals
            reg._replacement_tasks["90000"].cancel()
    _run(go())


def test_review_462bab0_5_replacement_context_maps_are_bounded(tmp_path):
    reg, old, _ = configured(tmp_path)
    horizon = reg._verifying_horizon()
    reg._known_predecessors.update({"80000": ("glm-5.3", "gateway-admin"), "80001": ("glm-5.3", "gateway-admin")})
    reg._context_seen.update({"80000": time.monotonic() - horizon - 1, "80001": time.monotonic()})
    reg._retained_replace_ops.update({
        "80002": {"old": "80002", "new": "80003", "phase": "verifying", "expires_epoch": time.time() - 1},
        "80004": {"old": "80004", "new": "80005", "phase": "verifying", "expires_epoch": time.time() + 600},
    })
    reg._shared_replace["80006"] = {"old": "80006", "new": "80007", "served": "glm-5.3", "group": "gateway-admin",
                                 "phase": "verifying", "expires_epoch": time.time() + 600}
    reg._snapshot_replacement_context({"90000": old})
    assert "80000" not in reg._known_predecessors and "80000" not in reg._context_seen
    assert {"80001", "90000", "80006"} <= set(reg._known_predecessors)
    assert "80002" not in reg._retained_replace_ops
    assert {"80004", "80006"} <= set(reg._retained_replace_ops)


def test_review_462bab0_6_production_marker_write_checks_ownership_before_any_remote_write():
    """The fixture above replaces _replace_marker_write; this drives the production method."""
    from types import SimpleNamespace
    from test_replace_worker import _cfg
    reg = W.WorkerRegistry(cfg=_cfg(), ssh=SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "", ""))))
    later = time.time() + 600
    mine = {"old": "90000", "op": "mine#2", "phase": "prewalltime_failed", "pre_walltime": True}

    async def go():
        reg._shared_replace["90000"] = {"op": "other#1", "phase": "awaiting_approval", "expires_epoch": later}
        assert await reg._replace_marker_write("90000", mine, 60) is False
        assert reg.ssh.exec_remote.await_count == 0
        assert reg._shared_replace["90000"]["op"] == "other#1"
        reg._shared_replace["90000"] = {"op": "other#1", "phase": "awaiting_approval", "expires_epoch": time.time() - 1}
        assert await reg._replace_marker_write("90000", mine, 60) is True          # expired: reclaimable
        cmd = reg.ssh.exec_remote.await_args.args[0][-1]
        assert "mv -f" in cmd and "/reg/90000.replace" in cmd and '"op":"mine#2"' in cmd
        assert reg._shared_replace["90000"]["op"] == "mine#2"
        reg._shared_replace["90000"] = {"op": "other#1", "phase": "prewalltime_failed", "expires_epoch": time.time() - 1}
        assert await reg._replace_marker_write("90000", dict(mine, phase="booting"), 60) is False
        assert await reg._replace_marker_write("90000", dict(mine, phase="booting", pre_walltime=False), 60) is True
    _run(go())


# ---- review of f1e4e5c: two gateways, one shared registry and one Postgres ------------
REFUSED = {"decision": "refused", "reason": "no_free_node", "detail": "temporarily full"}


def _two_gateways(tmp_path):
    """A and B share the registry dir ("before"/"after" -> one registry) and, with
    _fake_lease_db, one lease table: two gateway processes of one deployment."""
    a, old_a, _ = configured(tmp_path / "before")
    b, old_b, _ = configured(tmp_path / "after")
    for reg, old in ((a, old_a), (b, old_b)):
        _near_walltime(reg, old)
        _lease_mode(reg)
    return a, b


async def _operator_retry_refused(reg):
    """An explicit /replace that lifts the suppression and is then refused for capacity
    (so no successor is submitted and the test stays on the suppression state)."""
    reg.pbs_capacity = AsyncMock(return_value=REFUSED)
    with pytest.raises(RuntimeError, match="would queue"):
        await reg.replace_worker("90000")
    reg.pbs_capacity = AsyncMock(return_value={"decision": "allowed", "ok": True})


def test_review_f1e4e5c_1_a_clear_on_one_gateway_reaches_the_other(tmp_path):
    table, patches = _fake_lease_db()
    a, b = _two_gateways(tmp_path)
    a._run_worker_verification = AsyncMock(return_value=FAILED_SUITE)

    async def go():
        for p in patches:
            p.start()
        try:
            with patch.object(W.asyncio, "sleep", _no_sleep):
                assert await a._maybe_submit_replacements() == 1
                await a._replacement_tasks["90000"]
                assert await b._maybe_submit_replacements() == 0          # B sees the suppression
                assert "verification failed (chat)" in b.prewalltime_failed("90000")["alert"]
                await _operator_retry_refused(a)                           # cleared on A
                assert not table and not (tmp_path / "registry/90000.replace").exists()
                assert await b._maybe_submit_replacements() == 1           # B renews
                assert b.prewalltime_failed("90000") is None
                b._replacement_tasks["90000"].cancel()
        finally:
            for p in patches:
                p.stop()
    _run(go())


def test_review_f1e4e5c_1_an_obsolete_pending_writer_never_restores_a_cleared_suppression(tmp_path):
    """A fails, its marker write fails (record written). A fails over to B; B shows the
    suppression from Postgres alone; the operator clears it on B; A's pending marker write
    must not bring it back, even when the clear lands while A is writing."""
    table, patches = _fake_lease_db()
    a, b = _two_gateways(tmp_path)
    a._run_worker_verification = AsyncMock(return_value=FAILED_SUITE)
    write = a._replace_marker_write
    marker = tmp_path / "registry/90000.replace"

    async def no_failure_marker(jid, st, ttl):
        return False if st.get("phase") == "prewalltime_failed" else await write(jid, st, ttl)

    async def go():
        for p in patches:
            p.start()
        try:
            a._replace_marker_write = AsyncMock(side_effect=no_failure_marker)
            with patch.object(W.asyncio, "sleep", _no_sleep):
                assert await a._maybe_submit_replacements() == 1
                await a._replacement_tasks["90000"]
                marker.unlink(missing_ok=True)                 # the failed op's own marker expired
                assert a._prewalltime_unpersisted["90000"]["recorded"] is True
                assert await b._maybe_submit_replacements() == 0          # failover: B suppresses
                assert b.replacements_status(public=True)["90000"]["source"] == "postgres"
                await _operator_retry_refused(b)                           # cleared on B
                a._replace_marker_write = write                            # A's writes recover
                await a._persist_prewalltime("90000")                      # A's pending write, no reconcile first
                assert not marker.exists() and not table
                assert a.prewalltime_failed("90000") is None and "90000" not in a._prewalltime_unpersisted
                assert await b._maybe_submit_replacements() == 1
                b._replacement_tasks["90000"].cancel()
        finally:
            for p in patches:
                p.stop()
    _run(go())


def test_review_f1e4e5c_1_a_clear_during_the_marker_write_is_taken_back(tmp_path):
    table, patches = _fake_lease_db()
    a, _ = _two_gateways(tmp_path)
    write = a._replace_marker_write
    marker = tmp_path / "registry/90000.replace"
    failed = {"old": "90000", "new": "90001", "op": "gw-a#failed", "served": "glm-5.3", "group": "gateway-admin"}

    async def cleared_meanwhile(jid, st, ttl):
        assert table.pop("prewalltime_failed:90000", None) is not None   # recorded, then cleared elsewhere
        return await write(jid, st, ttl)

    async def go():
        from llm_gateway.db import leases as L
        for p in patches:
            p.start()
        try:
            await L.acquire("synthetic-only", "replace:90000", failed["op"], 600)   # the failed operation's lease
            a._replace_marker_write = AsyncMock(side_effect=cleared_meanwhile)
            await a._keep_prewalltime_failed("90000", failed)
            assert a._replace_marker_write.await_count == 1
            assert not marker.exists() and not table
            assert a.prewalltime_failed("90000") is None and "90000" not in a._prewalltime_unpersisted
        finally:
            for p in patches:
                p.stop()
    _run(go())


def test_review_f1e4e5c_1_a_failure_marker_without_its_record_never_suppresses(tmp_path):
    table, patches = _fake_lease_db()
    a, b = _two_gateways(tmp_path)
    b.cfg.passive = True
    marker = tmp_path / "registry/90000.replace"
    marker.write_text(json.dumps({"old": "90000", "new": "90001", "served": "glm-5.3", "group": "gateway-admin",
                                  "phase": "prewalltime_failed", "op": "gone#1", "pre_walltime": True,
                                  "alert": "old; auto-retry suppressed", "expires_epoch": time.time() + 600}))

    async def go():
        for p in patches:
            p.start()
        try:
            await b.refresh()
            await b._reconcile_prewalltime(check_pbs=True)
            assert marker.exists()                                  # a passive gateway changes nothing
            assert "90000" not in b.replacements_status() and b.prewalltime_failed("90000") is None
            with patch.object(W.asyncio, "sleep", _no_sleep):
                assert await a._maybe_submit_replacements() == 1   # not suppressed; obsolete marker removed
            assert json.loads(marker.read_text())["phase"] == "booting"
            a._replacement_tasks["90000"].cancel()
        finally:
            for p in patches:
                p.stop()
    _run(go())


@pytest.mark.parametrize("passive", [False, True])
def test_review_f1e4e5c_2_an_empty_registry_still_clears_the_suppression_of_an_ended_job(tmp_path, passive):
    table, patches = _fake_lease_db()
    reg, _, _ = configured(tmp_path)
    _lease_mode(reg)
    reg.cfg.passive = passive
    marker = tmp_path / "registry/90000.replace"
    failed = {"old": "90000", "new": "90001", "op": "gw#failed", "served": "glm-5.3", "group": "gateway-admin"}

    async def go():
        from llm_gateway.db import leases as L
        for p in patches:
            p.start()
        try:
            await L.acquire("synthetic-only", "replace:90000", failed["op"], 600)   # the failed operation's lease
            await reg._keep_prewalltime_failed("90000", failed)
            assert marker.exists() and "prewalltime_failed:90000" in table

            async def empty(**kw):                              # the last worker has exited
                raw = "".join(f"{q.read_text()}\n---END---\n" for q in sorted(marker.parent.glob("*.replace")))
                reg._shared_replace, reg._markers_fresh_ok = W.WorkerRegistry._parse_replace_markers_checked(raw)
                reg._cache = {}
                return {}
            reg.refresh = AsyncMock(side_effect=empty)
            for answer in ("R", "Q", "fail"):                       # running, queued, PBS unreachable: kept
                _pbs(reg, "", {"90000": answer})
                assert await reg._reap_stale_registry() == 0
                assert marker.exists() and "prewalltime_failed:90000" in table
            _pbs(reg, "", {"90000": "F"})
            assert await reg._reap_stale_registry() == 0
            if passive:
                assert marker.exists() and "prewalltime_failed:90000" in table
            else:
                assert not marker.exists() and not table and reg.prewalltime_failed("90000") is None
        finally:
            for p in patches:
                p.stop()
    _run(go())


# ---- review of 26b7f51: the first suppression write is fenced by the operation's lease ----
UNRECORDED = {"old": "90000", "new": "90001", "op": "gw-a#old-failure", "served": "glm-5.3",
              "group": "gateway-admin", "failed_at": "verifying", "suppressed_reason": "verification_failed",
              "alert": "pre-walltime verification failed (chat); auto-retry suppressed"}


async def _unrecorded_failure(a, outage):
    """A's verification failed while Postgres was down: an unrecorded failure, lease kept."""
    from llm_gateway.db import leases as L
    await L.acquire("synthetic-only", "replace:90000", UNRECORDED["op"], 600)
    outage["down"] = True
    await a._keep_prewalltime_failed("90000", dict(UNRECORDED))
    assert a._prewalltime_unpersisted["90000"]["recorded"] is False
    outage["down"] = False


def _expire(table, key):
    table[key] = dataclasses.replace(table[key], expires_at=time.time() - 1)


@pytest.mark.parametrize("after_expiry", ["operator_clear", "takeover"])
def test_review_26b7f51_an_expired_or_superseded_operation_never_creates_a_suppression(tmp_path, after_expiry):
    """The reviewer's case: A's lease expires during the outage; then an operator retry on B
    (refused for capacity) or another operation's claim. A's next pass must not record its
    old failure: the fenced write finds A's lease gone and drops the failure."""
    outage = {"down": False}
    table, patches = _fake_lease_db(outage)
    a, b = _two_gateways(tmp_path)

    async def go():
        from llm_gateway.db import leases as L
        for p in patches:
            p.start()
        try:
            await _unrecorded_failure(a, outage)
            _expire(table, "replace:90000")
            if after_expiry == "operator_clear":
                await _operator_retry_refused(b)
            else:
                assert (await L.acquire("synthetic-only", "replace:90000", "gw-b#next", 600))[0]
            with patch.object(W.asyncio, "sleep", _no_sleep):
                submitted = await a._maybe_submit_replacements()             # A's next normal pass
            assert "prewalltime_failed:90000" not in table
            assert a.prewalltime_failed("90000") is None and "90000" not in a._prewalltime_unpersisted
            await b._reconcile_prewalltime()
            assert b.prewalltime_failed("90000") is None
            if after_expiry == "takeover":
                assert submitted == 0 and table["replace:90000"].owner == "gw-b#next"   # B's lease untouched
            else:
                assert submitted == 1                                          # renewal resumes
                a._replacement_tasks["90000"].cancel()
        finally:
            for p in patches:
                p.stop()
    _run(go())


def test_review_26b7f51_an_operator_retry_while_the_operation_holds_its_lease_is_refused_and_it_records(tmp_path):
    """An operator clear during persistence, while A still holds replace:<old>: the retry is
    refused (a replacement is in progress) and A, still the authority, records its failure;
    a later retry, after A released the lease, clears it."""
    outage = {"down": False}
    table, patches = _fake_lease_db(outage)
    a, b = _two_gateways(tmp_path)

    async def go():
        for p in patches:
            p.start()
        try:
            await _unrecorded_failure(a, outage)
            with pytest.raises(RuntimeError, match="already in progress"):
                await b.replace_worker("90000")
            await a._persist_prewalltime("90000")
            assert table["prewalltime_failed:90000"].owner == "prewalltime-failed#gw-a#old-failure"
            assert "replace:90000" not in table                                # released once recorded
            await _operator_retry_refused(b)
            assert "prewalltime_failed:90000" not in table
            await a._reconcile_prewalltime()
            assert a.prewalltime_failed("90000") is None
        finally:
            for p in patches:
                p.stop()
    _run(go())


@pytest.fixture(autouse=True)
def _writable_job_control_for_mocked_cluster(monkeypatch):
    # These tests model leases/identities separately and use deliberately bogus
    # DSNs. Containment failures are exercised in test_failover_containment.
    monkeypatch.setattr("llm_gateway.job_control.probe_writable", AsyncMock())
