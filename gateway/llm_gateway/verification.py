"""Bounded synthetic checks for quarantined replacement workers.

No gateway/user token, user prompt, usage ledger or routing forward is used here.
Reports retain assertions and timings, never response bodies or credentials.
"""
from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

SUITE_VERSION = 2
RAW_MARKERS = ("<think>", "</think>", "<|open|>", "<|sep|>", "<|close|>")


# Bounds shared with the per-model overrides in a model TOML's [gateway] section.
TIMEOUT_RANGE = (10, 600)
APPROVAL_RANGE = (10, 1800)


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    groups: tuple[str, ...] = ()
    timeout_seconds: int = 180
    approval_seconds: int = 600
    max_tokens: int = 1024
    anthropic: bool = True
    tools: bool = True
    # v0.5.14: served names the gate applies to within `groups`. Empty = every model of
    # those groups (the v0.5.13 behaviour); listing one model leaves the group's others alone.
    models: tuple[str, ...] = ()


def applies(settings, group, served) -> bool:
    """Is a replacement of `served` in `group` verified? course-101 never is."""
    return bool(settings.enabled and group in settings.groups and group != "course-101"
                and (not settings.models or served in settings.models))


def parse_settings(raw):
    if raw is None:
        return Settings()
    if not isinstance(raw, dict) or set(raw) - set(Settings.__dataclass_fields__):
        raise ValueError("invalid [replacement_verification] settings")
    values = asdict(Settings()) | raw
    for key in ("enabled", "anthropic", "tools"):
        if type(values[key]) is not bool:
            raise ValueError(f"replacement_verification.{key} must be boolean")
    groups = values["groups"]
    if not isinstance(groups, (list, tuple)) or any(not isinstance(g, str) or not g for g in groups):
        raise ValueError("replacement_verification.groups must be group names")
    if "course-101" in groups:
        raise ValueError("course-101 is excluded from replacement verification")
    models = values["models"]
    if not isinstance(models, (list, tuple)) or any(not isinstance(m, str) or not m for m in models):
        raise ValueError("replacement_verification.models must be served model names")
    for key, lo, hi in (("timeout_seconds", *TIMEOUT_RANGE), ("approval_seconds", *APPROVAL_RANGE),
                        ("max_tokens", 16, 4096)):
        if type(values[key]) is not int or not lo <= values[key] <= hi:
            raise ValueError(f"replacement_verification.{key} must be {lo}..{hi}")
    values["groups"] = tuple(groups)
    values["models"] = tuple(models)
    return Settings(**values)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def profile(spec, group, settings):
    """Fail closed on unreadable configuration; hash full TOML and group settings."""
    raw = spec.toml_path.read_bytes()
    config = tomllib.loads(raw.decode())
    args = config.get("backend_args", {})
    if spec.backend_name not in ("sglang", "vllm") or spec.model_type != "text":
        raise ValueError("verification currently supports SGLang/vLLM text models only")
    if getattr(group, "uses_identity", False) or getattr(group, "placement", "") == "cohost":
        raise ValueError("verification currently supports single-model gateway-account jobs only")
    if getattr(group, "model_overrides", {}).get(spec.served_name):
        raise ValueError("verification requires model settings in the model TOML, not group overrides")
    expected = {"model": spec.served_name, "backend": spec.backend_name,
                "weights": config.get("model", {}).get("weights_dir"),
                "context": args.get("max_model_len"), "tp": args.get("tensor_parallel_size"),
                "model_sha256": hashlib.sha256(raw).hexdigest(),
                "tools": settings.tools and config.get("capabilities", {}).get("tools", True),
                "anthropic": settings.anthropic, "max_tokens": settings.max_tokens,
                "suite_version": SUITE_VERSION}
    if not expected["weights"] or not expected["context"] or not expected["tp"]:
        raise ValueError("verification requires weights_dir, max_model_len and tensor_parallel_size")
    if spec.backend_name == "vllm":
        # Match the launcher's colon-separated VLLM_SERVED_ALIASES, with the
        # last assignment winning. Always require the canonical served name.
        aliases = ""
        for pair in args.get("sglang_env", []):
            if isinstance(pair, str) and pair.startswith("VLLM_SERVED_ALIASES="):
                aliases = pair.split("=", 1)[1]
        expected["served_names"] = list(dict.fromkeys(
            [spec.served_name] + aliases.replace(":", " ").split()))
    runtime_root = Path(__file__).resolve().parents[2]
    expected["runtime_files"] = {name: hashlib.sha256((runtime_root / name).read_bytes()).hexdigest()
        for name in ("gateway/llm_gateway/verification.py", "gateway/llm_gateway/workers.py",
                     "pbs/worker.pbs", "scripts/worker_submit.sh", "pbs/_backends/llmgw_verification.py",
                     "pbs/_backends/sglang.sh", "pbs/_backends/vllm.sh")}
    expected["config_digest"] = digest({"expected": expected, "group": asdict(group), "settings": asdict(settings)}
                                      if hasattr(group, "__dataclass_fields__") else
                                      {"expected": expected, "group": vars(group), "settings": asdict(settings)})
    return expected


def binding(worker):
    return {k: getattr(worker, k) for k in ("jobid", "served_model_name", "group", "host", "port", "started_at",
                                           "worker_key", "priority_scheduling")}


class CheckFailed(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise CheckFailed(message)


def sglang_server_args(info):
    """The server arguments from SGLang's /get_server_info.

    SGLang 0.5.18 returns them at the top level of the reply (observed on the real
    engine, GLM successor rehearsal 124211, 9 Dec 2026); a nested "server_args"
    object is also accepted. Any other shape fails."""
    require(isinstance(info, dict), "server info is not an object")
    if "server_args" in info:
        require(isinstance(info["server_args"], dict), "server info has an unexpected server_args shape")
        return info["server_args"]
    return info


def content_ok(text):
    return isinstance(text, str) and bool(text.strip()) and not any(m in text for m in RAW_MARKERS)


def _require_chat_answer(d, label):
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    content = msg.get("content")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if not content_ok(content) and reasoning and not (content or "").strip():
        raise CheckFailed(f"{label}: reasoning exhausted max_tokens before final answer")
    require(content_ok(content), f"{label} has no clean answer content")


async def run_suite(client: httpx.AsyncClient, expected, key, worker, *, timeout):
    """Client is scoped to a private loopback SSH tunnel, never a gateway URL."""
    report = {"suite_version": SUITE_VERSION, "binding": binding(worker),
              "config_digest": expected["config_digest"], "checks": [], "ok": False,
              "started_epoch": time.time(), "skipped": [name for name, enabled in
                  (("anthropic", expected["anthropic"]), ("tools_multi_turn", expected["tools"])) if not enabled]}
    headers = {"Authorization": "Bearer " + key}
    model = expected["model"]
    base = {"model": model, "max_tokens": expected["max_tokens"], "temperature": 0,
            "messages": [{"role": "user", "content": "Reply with a short greeting in English."}]}

    async def response(method, path, *, auth=True, **kwargs):
        # Limit even non-streaming replies and never follow a redirect with the worker key.
        async with client.stream(method, path, headers=headers if auth else {}, **kwargs) as r:
            body = bytearray()
            async for chunk in r.aiter_bytes():
                body.extend(chunk)
                require(len(body) <= 2_000_000, "response exceeds verification size limit")
            return r.status_code, bytes(body)

    async def json_response(method, path, **kwargs):
        code, body = await response(method, path, **kwargs)
        require(code == 200, f"{path} returned HTTP {code}")
        return json.loads(body)

    async def auth_check():
        require(bool(worker.worker_key and key), "verified replacements require a keyed worker")
        require(bool(worker.priority_scheduling) == expected.get("priority", False), "worker priority flag differs from launch policy")
        for path in ("/v1/models", "/get_server_info" if expected["backend"] == "sglang" else "/version"):
            code, _ = await response("GET", path, auth=False)
            require(code == 401, f"{path} does not reject an anonymous request")
            async with client.stream("GET", path, headers={"Authorization": "Bearer llmgw-verification-wrong-key"}) as r:
                require(r.status_code == 401, f"{path} does not reject an invalid key")

    async def identity_check():
        listing = await json_response("GET", "/v1/models")
        rows = [d for d in listing.get("data", []) if d.get("id") == model]
        require(bool(rows), "served model missing from model listing")
        # Engine adapters are deliberately strict. Unknown shapes fail, never guessed.
        if expected["backend"] == "sglang":
            args = sglang_server_args(await json_response("GET", "/get_server_info"))
            require(args.get("model_path") == expected["weights"], "weights path differs")
            require(args.get("context_length") == expected["context"], "context length differs")
            require(args.get("tp_size") == expected["tp"], "tensor parallel size differs")
            require(args.get("log_requests") is False, "request logging not confirmed disabled")
            require(bool(args.get("enable_priority_scheduling", False)) == bool(worker.priority_scheduling),
                    "priority scheduling differs")
        else:
            # /server_info requires dev mode in vLLM 0.31. Do not enable it just
            # for verification or silently relax a failed request to that route.
            version = await json_response("GET", "/version")
            require(isinstance(version.get("version"), str) and bool(version["version"].strip()),
                    "vLLM version missing")
            for name in expected.get("served_names", [model]):
                matches = [d for d in listing.get("data", []) if d.get("id") == name]
                require(len(matches) == 1, "expected served name missing or duplicated")
                require(matches[0].get("root") == expected["weights"], "weights path differs")
                require(matches[0].get("max_model_len") == expected["context"], "context length differs")
            report["limitations"] = [
                "vLLM tensor parallel size, request logging and scheduler policy are not "
                "proven by /v1/models; operator launch-setting confirmation is required"]

    async def chat_check():
        d = await json_response("POST", "/v1/chat/completions", json=base)
        _require_chat_answer(d, "chat")

    async def alias_check():
        # The gateway forwards alias names. A listing alone does not prove
        # inference accepts each of them.
        for name in expected.get("served_names", [model]):
            if name == model:
                continue
            d = await json_response("POST", "/v1/chat/completions", json=base | {"model": name})
            _require_chat_answer(d, "alias chat")

    async def stream_check():
        start = time.monotonic()
        first, text, done, saw_reasoning = None, "", False, False
        size, pending = 0, ""
        decoder = codecs.getincrementaldecoder("utf-8")()
        async with client.stream("POST", "/v1/chat/completions", headers=headers, json=base | {"stream": True}) as r:
            require(r.status_code == 200, f"stream returned HTTP {r.status_code}")
            async for chunk in r.aiter_bytes():
                size += len(chunk)
                require(size <= 2_000_000, "stream exceeds verification size limit")
                pending += decoder.decode(chunk)
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    line = line.rstrip("\r")
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    if not data:
                        continue
                    d = json.loads(data)
                    for choice in d.get("choices", []):
                        delta_obj = choice.get("delta") or {}
                        if delta_obj.get("reasoning_content") or delta_obj.get("reasoning"):
                            saw_reasoning = True
                        delta = delta_obj.get("content")
                        if delta:
                            first = first if first is not None else time.monotonic() - start
                            text += delta
                if done:
                    break
        if done and not text.strip() and saw_reasoning:
            raise CheckFailed("stream: reasoning exhausted max_tokens before final answer")
        require(done and content_ok(text), "stream incomplete or has no clean answer content")
        report["performance"] = {"ttft_seconds": first, "stream_seconds": time.monotonic() - start,
                                 "advisory_only": True}

    async def anthropic_check():
        d = await json_response("POST", "/v1/messages", json=base)
        blocks = d.get("content", [])
        answer = "".join(c.get("text", "") for c in blocks if c.get("type") == "text")
        saw_thinking = any(c.get("type") == "thinking" and c.get("thinking") for c in blocks)
        if not answer.strip() and saw_thinking:
            raise CheckFailed("Anthropic route: reasoning exhausted max_tokens before final answer")
        require(content_ok(answer), "Anthropic route has no clean answer content")

    async def tools_check():
        tool = {"type": "function", "function": {"name": "verification_echo", "description": "Return a greeting",
                "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}
        request = base | {"messages": [{"role": "user", "content": "Call verification_echo with text hello."}],
                          "tools": [tool], "tool_choice": {"type": "function", "function": {"name": "verification_echo"}}}
        d = await json_response("POST", "/v1/chat/completions", json=request)
        message = d["choices"][0]["message"]
        calls = message.get("tool_calls", [])
        require(len(calls) == 1 and calls[0]["function"]["name"] == "verification_echo", "tool call missing/wrong")
        require(isinstance(json.loads(calls[0]["function"]["arguments"]).get("text"), str), "invalid tool arguments")
        follow = base | {"messages": request["messages"] + [message, {"role": "tool", "tool_call_id": calls[0]["id"],
                                                                      "content": "hello"}], "tools": [tool], "tool_choice": "none"}
        d = await json_response("POST", "/v1/chat/completions", json=follow)
        _require_chat_answer(d, "multi-turn tool result")

    async def checks():
        for name, fn in [("authentication", auth_check), ("identity", identity_check), ("chat", chat_check)] + (
                         [("alias_chat", alias_check)] if expected["backend"] == "vllm" else []) + [
                         ("stream", stream_check)] + ([("anthropic", anthropic_check)] if expected["anthropic"] else []) + (
                         [("tools_multi_turn", tools_check)] if expected["tools"] else []):
            current = {"name": name, "ok": False}
            report["checks"].append(current)
            start = time.monotonic()
            try:
                await fn()
                current["ok"] = True
            except CheckFailed as e:
                current["error"] = str(e)
                raise
            finally:
                current["seconds"] = time.monotonic() - start
        report["ok"] = True
    try:
        await asyncio.wait_for(checks(), timeout)
    except Exception as e:
        # Do not serialize upstream bodies, httpx exceptions/URLs or secrets.
        report["error"] = type(e).__name__
    report["finished_epoch"] = time.time()
    report["report_id"] = digest(report)
    return report
