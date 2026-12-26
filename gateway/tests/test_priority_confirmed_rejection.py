"""Confirmed pre-inference rejections are not charged (review 2026-10-30; rejections.py).

One lab-b client's glm-5.3 requests were answered HTTP 400 by SGLang after a median 2.4 s and
each was charged its full prompt estimate (about 1.09 M weighted tokens; 87.7 % of its 7-day
cost). SGLang 0.5.18 raises the context-length ValueError before the scheduler sees the request,
so such an answer is now recorded but not charged. Reported usage, a 200 without usage,
cancellations and every uncertain failure are still charged as before.
"""
import dataclasses
import json
import time
from unittest.mock import Mock, patch

import pytest
from fastapi.responses import JSONResponse

from llm_gateway import proxy as proxy_mod
from llm_gateway import rejections
from llm_gateway.priority import PriorityTracker
from llm_gateway.usage import UsageScanner
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)
from test_review_0344 import _Upstream, _proxy_reg, _run, _wi
from test_v0362_priority import T0, _Cfg, _chat, _set, worker  # noqa: F401

KEY = ("gateway-admin", "student2", "glm-5.2")      # test_rbac's member_other token
CHAT = "v1/chat/completions"


def _error(message, type_="BadRequestError"):
    """SGLang 0.5.18 OpenAIServingBase.create_error_response(message): ErrorResponse.model_dump()."""
    return {"object": "error", "message": message, "type": type_, "param": None, "code": 400}


def _input_too_long(n=1_100_000, ctx=503040):
    # TokenizerManager._validate_one_request, input length (tokenizer_manager.py:1216)
    return _error(f"The input ({n} tokens) is longer than the "
                  f"model's context length ({ctx} tokens).")


def _total_too_long(n=500_000, new=8192, ctx=503040):
    # TokenizerManager._validate_one_request, input + max_new_tokens (tokenizer_manager.py:1237)
    return _error(f"Requested token count exceeds the model's maximum context length "
                  f"of {ctx} tokens. You requested a total of {n + new} "
                  f"tokens: {n} tokens from the input messages and "
                  f"{new} tokens for the completion. Please reduce the number "
                  f"of tokens in the input messages or the completion to fit within the limit.")


def _bytes(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode()      # orjson's compact form


# -- the signature ------------------------------------------------------------
@pytest.mark.parametrize("body, label", [(_input_too_long(), "context_length"),
                                         (_total_too_long(), "context_length_total")])
def test_both_sglang_context_length_answers_are_confirmed(body, label):
    assert rejections.confirmed("sglang", CHAT, 400, _bytes(body)) == label
    assert rejections.confirmed("sglang", CHAT, 400, json.dumps(body).encode()) == label


@pytest.mark.parametrize("backend, path, status", [
    ("vllm", CHAT, 400), ("", CHAT, 400), ("hunyuanimage", CHAT, 400),
    ("sglang", "v1/completions", 400), ("sglang", "v1/messages", 400), ("sglang", "v1/responses", 400),
    ("sglang", CHAT, 499), ("sglang", CHAT, 502), ("sglang", CHAT, 500), ("sglang", CHAT, 200),
    ("sglang", CHAT, 422), ("sglang", CHAT, 413),
])
def test_only_the_confirmed_backend_route_and_status(backend, path, status):
    assert rejections.confirmed(backend, path, status, _bytes(_input_too_long())) is None


@pytest.mark.parametrize("body", [
    _error("Tool 'x' not found in tools list."),                                  # other validation
    _error("Input length (600000 tokens) exceeds the maximum allowed length (503040 tokens). "
           "Use a shorter input or enable --allow-auto-truncate."),             # scheduler's check
    _error("token_ids_logprob must be a flat list of integers."),
    _error("Error: " + _input_too_long()["message"]),                            # not in full
    _error(_input_too_long()["message"] + " Retry."),
    _error(_input_too_long()["message"], type_="Bad Request"),                  # request validation
    _error(_input_too_long()["message"], type_="400"),                          # HTTPException
    {**_input_too_long(), "code": 500},
    {**_input_too_long(), "param": "messages"},
    {**_input_too_long(), "object": "chat.completion"},
    {**_input_too_long(), "extra": 1},
    {k: v for k, v in _input_too_long().items() if k != "param"},
    {**_input_too_long(), "message": 1100000},
    {"error": _input_too_long()},                                                # nested envelope
])
def test_anything_else_is_not_confirmed(body):
    assert rejections.confirmed("sglang", CHAT, 400, _bytes(body)) is None


@pytest.mark.parametrize("raw", [
    None, b"", b"not json", b"\x1f\x8b\x08\x00compressed",
    b'data: ' + _bytes(_input_too_long()) + b'\n\n',                             # an SSE error event
    _bytes([_input_too_long()]),
])
def test_bodies_that_are_not_one_error_object_are_not_confirmed(raw):
    assert rejections.confirmed("sglang", CHAT, 400, raw) is None


def test_the_scanner_offers_only_a_whole_plain_body():
    sc = UsageScanner(Mock(), user="u", group="g", token_prefix="t", model="m")
    sc.feed(b'{"object":"error",')
    sc.feed(b'"code":400}')
    assert sc.plain_body() == b'{"object":"error","code":400}'
    sse = UsageScanner(Mock(), user="u", group="g", token_prefix="t", model="m")
    sse.feed(b'data: {"error":{}}\n\n')
    assert sse.plain_body() is None
    big = UsageScanner(Mock(), user="u", group="g", token_prefix="t", model="m")
    big.feed(b"x" * (70 * 1024))                                                 # more than the head keeps
    assert big.plain_body() is None


def test_a_rejection_ends_the_request_without_a_charge():
    tr = PriorityTracker(_Cfg())
    _d, hid = tr.reserve(user="u", role="member", group="default-group", model="m", now=T0)
    tr.end_rejected(hid, prompt_est=1_000_000, completion_est=35)
    a = tr.accounting
    assert a["rejected_pre_inference"] == 1 and a["rejected_waived_tokens"] == 1_000_000 + 4 * 35
    assert a["estimated"] == a["estimated_tokens"] == a["reported"] == a["released_unforwarded"] == 0
    assert tr.inflight(("default-group", "u", "m"), T0) == 0 and tr.score(("default-group", "u", "m"), T0) == 0
    tr.end_rejected(hid, prompt_est=1_000_000)                                   # already ended
    assert a["rejected_pre_inference"] == 1


# -- through the gateway ----------------------------------------------------
def _wait(client, done):
    tr = client.app.state.priority
    for _ in range(60):
        client.portal.call(client.app.state.priority_sync_once)
        if not tr._inflight and done(tr.accounting):
            return tr
        time.sleep(0.05)
    raise AssertionError(f"not settled: {tr.accounting}")


def _rows(client):
    db = client.app.state.usage_db
    cols = db.WINDOW_COLS + ("id",)
    return [dict(zip(cols, r)) for r in db.user_rows("student2", "gateway-admin", 0, int(time.time()) + 60)]


@pytest.mark.parametrize("stream", [True, False])
def test_a_confirmed_rejection_is_recorded_and_counted_but_not_charged(client, test_env, worker, stream):
    _set(client)
    worker.status, worker.error_body = 400, _input_too_long()
    content = "x" * 400_000
    r = _chat(client, test_env["tokens"]["member_other"], stream=stream,
              messages=[{"role": "user", "content": content}])
    assert r.status_code == 400 and r.json() == _input_too_long()               # the engine's answer, unchanged
    tr = _wait(client, lambda a: a["rejected_pre_inference"] == 1 and a["ledger_rows"] == 1)
    a = tr.accounting
    assert a["estimated"] == 0 and a["estimated_tokens"] == 0 and a["reported"] == 0
    assert a["rejected_waived_tokens"] >= len(content) // 4                      # what it would have cost
    assert tr.score(KEY) == 0
    assert client.app.state.usage_db.estimates_count(0) == 0                     # nothing persisted
    [row] = _rows(client)                                                        # still in the ledger
    assert (row["status"], row["error_class"], row["usage_quality"]) == (400, "client_error", "unreported")
    assert (row["prompt_tokens"], row["completion_tokens"], bool(row["stream"])) == (0, 0, stream)
    h = client.get("/health").json()["priority"]["accounting"]
    assert h["rejected_pre_inference"] == 1 and h["rejected_waived_tokens"] == a["rejected_waived_tokens"]


def test_reported_usage_is_still_charged(client, test_env, worker):
    _set(client)
    assert _chat(client, test_env["tokens"]["member_other"], stream=True).status_code == 200
    tr = _wait(client, lambda a: a["reported"] == 1 and a["ledger_rows"] == 1)
    assert tr.score(KEY) == pytest.approx(7 + 4 * 5, rel=1e-3)
    assert tr.accounting["rejected_pre_inference"] == 0 and tr.accounting["estimated"] == 0


@pytest.mark.parametrize("stream", [True, False])
def test_a_success_without_usage_is_still_estimated(client, test_env, worker, stream):
    _set(client)
    worker.send_usage = False
    assert _chat(client, test_env["tokens"]["member_other"], stream=stream).status_code == 200
    tr = _wait(client, lambda a: a["estimated"] == 1 and a["estimate_rows"] == 1)
    assert tr.score(KEY) > 0 and tr.accounting["rejected_pre_inference"] == 0
    assert client.app.state.usage_db.estimates_count(0) == 1


def test_another_400_from_the_worker_is_still_estimated(client, test_env, worker):
    _set(client)
    worker.status, worker.error_body = 400, _error("Tool 'x' not found in tools list.")
    assert _chat(client, test_env["tokens"]["member_other"]).status_code == 400
    tr = _wait(client, lambda a: a["estimated"] == 1 and a["estimate_rows"] == 1)
    assert tr.score(KEY) > 0 and tr.accounting["rejected_pre_inference"] == 0


def _answering(status, *chunks):
    """proxy_passthrough stand-in: the worker got the request, the scanner sees `chunks`, and
    the request ends with `status` (the proxy's own finish: 499 client left, 502 broken)."""
    async def proxy(method, path, fwd, body, headers, cfg, **kw):
        sc = kw["scanner"]
        sc.forwarded = True
        for c in chunks:
            sc.feed(c)
        sc.finish(status)
        return JSONResponse({})
    return proxy


REJECTED = _bytes(_input_too_long())


@pytest.mark.parametrize("status, chunks", [
    (499, (REJECTED,)),                          # the client left: a cancellation stays charged
    (499, ()),                                   # ... before any answer
    (502, (REJECTED,)),                          # the upstream broke while answering
    (502, (b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',)),
    (500, (_bytes({**_input_too_long(), "code": 500}),)),
    (400, (_bytes(_error("token_ids_logprob must be a flat list of integers.")),)),   # after output
    (400, (REJECTED, REJECTED)),                                                     # not one object
    (200, (b'data: ' + _bytes({"error": _input_too_long()}) + b'\n\n', b"data: [DONE]\n\n")),  # in-band
])
def test_cancellations_and_uncertain_failures_are_still_estimated(client, test_env, worker, status, chunks):
    _set(client)
    with patch("llm_gateway.main.proxy_passthrough", _answering(status, *chunks)):
        _chat(client, test_env["tokens"]["member_other"], stream=True)
    tr = _wait(client, lambda a: a["estimated"] == 1 and a["estimate_rows"] == 1)
    assert tr.score(KEY) > 0 and tr.accounting["rejected_pre_inference"] == 0


def test_the_closure_takes_the_confirmed_answer(client, test_env, worker):
    """The same stand-in with the confirmed answer: what separates the cases above is the answer."""
    _set(client)
    with patch("llm_gateway.main.proxy_passthrough", _answering(400, REJECTED[:40], REJECTED[40:])):
        _chat(client, test_env["tokens"]["member_other"], stream=True)
    tr = _wait(client, lambda a: a["rejected_pre_inference"] == 1)
    assert tr.score(KEY) == 0 and tr.accounting["estimated"] == 0


def test_another_backend_with_the_same_answer_is_still_estimated(client, test_env, worker):
    _set(client)
    cfg = test_env["cfg"]
    cfg.models["glm-5.2"] = dataclasses.replace(cfg.models["glm-5.2"], backend_name="vllm")
    with patch("llm_gateway.main.proxy_passthrough", _answering(400, REJECTED)):
        _chat(client, test_env["tokens"]["member_other"], stream=True)
    tr = _wait(client, lambda a: a["estimated"] == 1)
    assert tr.accounting["rejected_pre_inference"] == 0


def test_a_cold_start_relays_the_answer_and_the_scanner_sees_only_the_workers_bytes(monkeypatch):
    """A streamed cold start answers the client 200 with keepalive comments, then relays the
    worker's 400 body: the scanner must see only that body, so the answer is still confirmed."""
    fwd = proxy_mod.LocalForward(local_port=40011, served_name="glm-5.3", worker=_wi(11))
    reg = _proxy_reg()

    async def ensure_ready_iter(spec, group):
        yield "booting", None
        yield "ready", fwd
    reg.ensure_ready_iter = ensure_ready_iter
    upstream = _Upstream([REJECTED], status=400)
    upstream.headers = {"content-type": "application/json"}

    async def send(self, req, stream=True):
        return upstream
    monkeypatch.setattr(proxy_mod.httpx.AsyncClient, "send", send)
    scanner = UsageScanner(Mock(), user="u", group="g", token_prefix="t", model="glm-5.3")
    seen = []
    scanner.on_finish = lambda c, st: seen.append(
        (c.found, st, rejections.confirmed("sglang", CHAT, st, scanner.plain_body())))
    cfg = type("C", (), {"upstream_request_timeout": 5, "cold_start_max_seconds": 60})()
    spec = type("S", (), {"served_name": "glm-5.3"})()
    resp = _run(proxy_mod.proxy_with_coldstart_sse("POST", "/v1/chat/completions", spec, reg, b"{}", {}, cfg,
                                                   scanner=scanner))

    async def consume():
        return b"".join([c async for c in resp.body_iterator])
    out = _run(consume())
    assert resp.status_code == 200 and out.startswith(b": gateway connected") and out.endswith(REJECTED)
    assert seen == [(False, 400, "context_length")] and scanner.plain_body() == REJECTED
