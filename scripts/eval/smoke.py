#!/usr/bin/env python3
"""smoke.py — Tier 0 deployment smoke test for gateway-served models.

Purpose is deployment VERIFICATION, not quality measurement: every check here
corresponds to a real failure this deployment has actually hit, so a green run
means "this model is wired up correctly", not "this model is good".

    check                     failure it catches (all observed 2026-07/08)
    ----------------------------------------------------------------------
    registry            served name missing from /v1/models  (alias traps:
                        `glm52hpcc`, `kimi3` -> HTTP 404 "unknown model")
    config_consistency  advertised context > real KV pool (GLM advertised
                        524288 against a 503040 pool; requests in the gap
                        passed the client check then died server-side)
    chat                /v1/chat/completions round-trip
    completions         /v1/completions + logprobs — the prerequisite for
                        every Tier-1 loglikelihood benchmark
    determinism         same seed twice -> identical text (silent sampling
                        or quantization drift)
    tool_call           tool_call_parser emits well-formed tool_calls
    reasoning           reasoning_parser separates thinking from content and
                        leaks no raw <|open|>/<|sep|>/<|close|> markers
    language_purity     CJK injected into English output, measured AGAINST
                        CONTEXT LENGTH. This is the one that matters: the
                        corruption we chased is invisible at short context
                        (0 CJK <=31K) and only appears at 200K+. A fix that
                        is not measured this way looks like it worked.

Cost ladder — models are tiered by total GPUs (nodes x gpus_per_node), read
straight from models/*.toml. ALWAYS validate on cheap tiers first: a bug in
this harness costs 1 GPU on tier S and 16 H200s on tier XL.

    S   1 GPU    gemma-3-*, qwen3-*            <- start here
    M   2-4      qwen3.5-397b-fp8
    L   8        glm-5.2  (full node)
    XL  16       kimi-k3, deepseek-v4-pro  (multi-node, ~22 min cold boot)

Default tier is S and cold boots are NOT triggered unless --boot is passed,
so an accidental run cannot silently occupy 16 H200s.

Stdlib only (urllib, no httpx/requests) so it runs anywhere without a venv.

Usage:
    python3 scripts/eval/smoke.py --list
    python3 scripts/eval/smoke.py --tier S
    python3 scripts/eval/smoke.py --model glm-5.2 --boot
    python3 scripts/eval/smoke.py --tier XL --boot --deep --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BASE = "https://<gateway-host>:8443/v1"

# CJK unified ideographs + extension A. Deliberately NOT matching kana or
# punctuation: we are looking for Han characters injected into English prose,
# and full-width punctuation alone is too noisy to gate on.
CJK = re.compile(r"[一-鿿㐀-䶿]")
# Reasoning markers that must never reach the user-visible content field.
RAW_MARKERS = ("<|open|>", "<|sep|>", "<|close|>", "<think>", "</think>")

# Non-text models: served over the same gateway but not chat-completable.
NON_TEXT = ("sdxl", "flux", "wan2", "ltx", "hidream", "cosmos", "image", "video", "embedding")


# ----------------------------------------------------------------- discovery
def discover_models() -> dict:
    """served_name -> {tier, gpus, nodes, params_b, max_model_len, toml}."""
    out = {}
    for f in sorted((REPO / "models").glob("*.toml")):
        try:
            d = tomllib.load(open(f, "rb"))
        except Exception:
            continue
        m, p, g = d.get("model", {}), d.get("pbs", {}), d.get("gateway", {})
        ba = d.get("backend_args", {})
        served = g.get("served_model_name") or m.get("name")
        if not served or not p:
            continue
        nodes = int(p.get("nodes") or 1)
        gpn = int(p.get("gpus_per_node") or 1)
        gpus = nodes * gpn
        tier = "S" if gpus <= 1 else "M" if gpus <= 4 else "L" if gpus <= 8 else "XL"
        out[served] = {
            "tier": tier, "gpus": gpus, "nodes": nodes,
            "params_b": m.get("parameters_b"),
            "max_model_len": ba.get("max_model_len"),
            "toml": f.name,
            "text": not any(k in served for k in NON_TEXT),
            # [capabilities] tools=false marks families with no native function
            # calling (gemma-3: the chat template never injects tool defs, so
            # the model never sees them). Without this the tool_call check
            # reports a FAIL that no configuration change can ever fix.
            "supports_tools": (d.get("capabilities", {}) or {}).get("tools", True),
        }
    return out


def agent_context_lengths() -> dict:
    """served_name -> context_length as advertised by the an internal agent client.

    Read so we can diff CLIENT-advertised context against the SERVER's
    max_model_len. That mismatch is silent until a request lands in the gap.
    """
    cfg = Path.home() / ".config" / "llm-gateway" / "client.yaml"
    if not cfg.exists():
        return {}
    try:
        import yaml  # optional; absent on minimal hosts
    except Exception:
        return {}
    try:
        c = yaml.safe_load(open(cfg))
        cp = c.get("custom_providers")
        if isinstance(cp, str):
            cp = json.loads(cp)
        items = cp if isinstance(cp, list) else [dict(v, name=k) for k, v in (cp or {}).items()]
        out = {}
        for e in items:
            if not str(e.get("base_url", "")).endswith("8443/v1"):
                continue
            for name, meta in (e.get("models") or {}).items():
                if isinstance(meta, dict) and meta.get("context_length"):
                    out[name] = int(meta["context_length"])
        return out
    except Exception:
        return {}


# ------------------------------------------------------------------ http i/o
def _post(base: str, path: str, token: str, body: dict, timeout: float):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.load(e)
        except Exception:
            return e.code, {"detail": e.read()[:200].decode("utf8", "replace")}
    except Exception as e:
        return 0, {"detail": f"{type(e).__name__}: {e}"}


def list_served(base: str, token: str, timeout: float = 20.0) -> list:
    req = urllib.request.Request(base.rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context()) as r:
            return [m["id"] for m in json.load(r).get("data", [])]
    except Exception:
        return []


def list_running(base: str, token: str, timeout: float = 20.0) -> set:
    """Served names with a worker already in state=ready, via GET /v1/workers.

    MUST be used instead of probing with a chat request. On this gateway ANY
    request for an idle model PBS-submits a worker, so a "is it warm?" probe
    silently cold-boots it. That bug in this script launched 22 GPU jobs on
    2026-08-04 while printing "SKIPPED (not warm)" for each one. /v1/workers is
    read-only and allocates nothing.
    """
    req = urllib.request.Request(base.rstrip("/") + "/workers",
                                 headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context()) as r:
            d = json.load(r)
        return {w.get("served_model_name") for w in (d.get("workers") or [])
                if w.get("state") == "ready" and w.get("served_model_name")}
    except Exception:
        return set()


def _text_of(msg: dict) -> str:
    return (msg.get("content") or "") + (msg.get("reasoning_content") or "")


# ------------------------------------------------------------------- checks
def chk_registry(model, served, **_):
    ok = model in served
    return ok, ("listed in /v1/models" if ok else "NOT in /v1/models (alias/served-name mismatch)")


def chk_config_consistency(model, meta, agent_ctx, **_):
    # The client context_length must leave headroom for max_tokens inside the
    # server budget. Equality (cli == srv) passes the old check but means a
    # max-length prompt plus any generation overruns server-side — the same
    # failure class as GLM's "Input length exceeds maximum allowed length".
    HEADROOM = 65536  # max_tokens the client sends on top of the prompt
    srv = meta.get("max_model_len")
    cli = agent_ctx.get(model)
    if srv is None:
        return None, "no max_model_len in TOML"
    if cli is None:
        return None, f"server={srv}; client does not advertise this model"
    if cli > srv:
        return False, f"client advertises {cli} > server max_model_len {srv} — requests in the gap will fail server-side"
    if cli + HEADROOM > srv:
        return False, f"client {cli} + {HEADROOM} max_tokens > server {srv} — no headroom, long prompts + generation will fail server-side"
    return True, f"client {cli} + {HEADROOM} <= server {srv} (headroom OK)"


def chk_chat(base, token, model, timeout, **_):
    code, d = _post(base, "/chat/completions", token, {
        "model": model, "max_tokens": 24, "temperature": 0,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    }, timeout)
    if code != 200:
        return False, f"HTTP {code}: {str(d)[:120]}"
    txt = _text_of(d["choices"][0]["message"]).strip()
    return (bool(txt), f"HTTP 200, {len(txt)} chars" if txt else "HTTP 200 but empty output")


def chk_completions(base, token, model, timeout, **_):
    """/v1/completions + logprobs — prerequisite for Tier-1 loglikelihood tasks.

    NOTE max_tokens=1, not 0: SGLang rejects 0 ("max_tokens must be positive"),
    which is exactly what lm-eval sends for loglikelihood. Tier 1 needs that
    one-line patch; this check proves the underlying capability is present.
    """
    code, d = _post(base, "/completions", token, {
        "model": model, "prompt": "The capital of France is",
        "max_tokens": 1, "logprobs": 1, "echo": True, "temperature": 0,
    }, timeout)
    if code != 200:
        return False, f"HTTP {code}: {str(d)[:120]}"
    lp = (d["choices"][0].get("logprobs") or {})
    n = len([x for x in (lp.get("token_logprobs") or []) if x is not None])
    return (n > 1, f"{n} prompt-token logprobs" if n > 1 else "no usable logprobs (Tier-1 loglikelihood unavailable)")


def chk_determinism(base, token, model, timeout, meta, **_):
    # Tests for silent sampling or quantization drift by sending the same
    # prompt twice at temperature=0 and comparing outputs. FP8 KV cache
    # introduces batch-dependent numerical variation that can cause divergence
    # — this is a known trade-off (2× KV pool vs bit-exact reproducibility)
    # and should be documented per-model, not suppressed globally.
    body = {"model": model, "max_tokens": 20, "temperature": 0, "seed": 42,
            "messages": [{"role": "user", "content": "List three primary colors."}]}
    outs = []
    for _ in range(2):
        code, d = _post(base, "/chat/completions", token, body, timeout)
        if code != 200:
            return False, f"HTTP {code}"
        outs.append(_text_of(d["choices"][0]["message"]))
    return (outs[0] == outs[1], "identical across runs" if outs[0] == outs[1] else "DIVERGED at temperature=0")


def chk_tool_call(base, token, model, timeout, meta, **_):
    if not meta.get("supports_tools", True):
        return None, "model family has no native function calling ([capabilities] tools=false)"
    tools = [{"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string", "description": "city name"}},
                       "required": ["city"]}}}]
    code, d = _post(base, "/chat/completions", token, {
        "model": model, "max_tokens": 200, "temperature": 0, "tools": tools, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "What is the weather in Singapore? Use the tool."}],
    }, timeout)
    if code != 200:
        return False, f"HTTP {code}: {str(d)[:120]}"
    msg = d["choices"][0]["message"]
    tc = msg.get("tool_calls") or []
    if not tc:
        return False, "no tool_calls emitted (tool_call_parser may be wrong/missing)"
    try:
        args = json.loads(tc[0]["function"]["arguments"] or "{}")
    except Exception as e:
        return False, f"tool_calls present but arguments are not valid JSON: {e}"
    return (tc[0]["function"]["name"] == "get_weather",
            f"{len(tc)} call(s), args={args}")


def chk_reasoning(base, token, model, timeout, **_):
    code, d = _post(base, "/chat/completions", token, {
        "model": model, "max_tokens": 300, "temperature": 0,
        "messages": [{"role": "user", "content": "A bat and ball cost $1.10. The bat costs $1 more than the ball. How much is the ball? Think first."}],
    }, timeout)
    if code != 200:
        return False, f"HTTP {code}: {str(d)[:120]}"
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    leaked = [m for m in RAW_MARKERS if m in content]
    if leaked:
        return False, f"RAW MARKERS leaked into content: {leaked}"
    has_r = bool(msg.get("reasoning_content"))
    return True, ("reasoning separated into reasoning_content" if has_r
                  else "no reasoning_content (non-reasoning model or thinking disabled) — no marker leak")


def chk_multimodal_server_args(base, token, model, meta, **_):
    """Boot-time assertion: a TOML declaring enable_multimodal=true must have a
    worker that actually launched with multimodal enabled (2026-08-12 finding:
    gemma's single-node path never emitted --enable-multimodal, so the worker
    served text-only while the TOML claimed vision). Fetches the worker's
    launch log via /v1/admin/workers/{jobid}/logs and asserts:
      1. server_args shows enable_multimodal=<non-None> (True)
      2. NO "Multimodal is disabled" warning
    Unfakeable (reads the actual server process args), no image needed.
    SKIP (None) when the model isn't declared-multimodal or has no ready worker.
    """
    import tomllib
    toml_name = meta.get("toml")
    toml_path = (REPO / "models" / toml_name) if toml_name else None
    if toml_path is None or not toml_path.exists():
        return None, "no TOML (not a managed model)"
    try:
        raw = tomllib.loads(toml_path.read_text())
    except Exception:
        return None, "TOML unparseable"
    declared = bool(raw.get("backend_args", {}).get("enable_multimodal"))
    if not declared:
        return None, "text-only model (multimodal not declared)"

    # find the ready worker for this model
    req = urllib.request.Request(base.rstrip("/") + "/workers",
        headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=20, context=ssl.create_default_context()) as r:
            workers = json.load(r).get("workers") or []
    except Exception as e:
        return None, f"cannot read registry: {type(e).__name__}"
    match = [w for w in workers
             if w.get("served_model_name") == model and w.get("state") == "ready"]
    if not match:
        return None, "declared-multimodal but no ready worker (cold — SKIP)"

    jobid = str(match[0].get("jobid", "")).split(".")[0]
    # base is .../v1 (OpenAI surface); the admin surface is /v1/admin/...
    # so strip a trailing /v1 before appending the admin path.
    gw_root = base.rstrip("/")
    if gw_root.endswith("/v1"):
        gw_root = gw_root[:-3]
    req2 = urllib.request.Request(f"{gw_root}/v1/admin/workers/{jobid}/logs",
        headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req2, timeout=30, context=ssl.create_default_context()) as r:
            log = r.read().decode("utf-8", "replace")
    except Exception as e:
        return None, f"cannot fetch worker log (job {jobid}): {type(e).__name__}"

    m = re.search(r"enable_multimodal=(\S+)", log)
    if not m:
        return False, f"enable_multimodal ABSENT from server_args (job {jobid}) — vision not wired"
    # server_args prints "enable_multimodal=None," / "True," — strip the comma
    val = m.group(1).rstrip(",")
    if val == "None":
        return False, f"enable_multimodal=None in server_args (job {jobid}) — vision DISABLED"
    if "Multimodal is disabled" in log:
        return False, f"server logged 'Multimodal is disabled' (job {jobid}) — vision tower not loaded"
    return True, f"enable_multimodal={val} in server_args (job {jobid}) — vision wired"


def chk_language_purity(base, token, model, timeout, deep, meta, **_):
    """CJK injected into English output, measured across context lengths.

    The corruption this exists to catch is context-length dependent: 0 CJK at
    <=31K, 1-27 at 230K+. A single short-prompt sample proves nothing, which is
    precisely how a previous 'fix' passed review while changing nothing.
    """
    # Clamp probes to what the model can actually accept, else small-context
    # models (qwen3-4b: 32768) return HTTP 400 and the check reports a failure
    # that is really a harness bug. Leave headroom for the 400-token reply.
    cap = meta.get("max_model_len") or 32_768
    budget = max(2_000, int(cap * 0.8) - 1_000)
    sizes = [s for s in ([4_000, 32_000] + ([120_000] if deep else [])) if s <= budget]
    if not sizes:
        sizes = [budget]
    filler = ("Node %d reports replica lag of %d ms; the coordinator issued a quorum read "
              "and observed a stale value, then triggered invalidation across the ring. ")
    worst, detail = True, []
    for target in sizes:
        n = max(1, target // 30)          # ~30 tokens per filler sentence
        ctx = "".join(filler % (i, i * 7 % 400) for i in range(n))
        code, d = _post(base, "/chat/completions", token, {
            "model": model, "max_tokens": 400, "temperature": 0,
            "messages": [{"role": "user",
                          "content": ctx + "\n\nIn English only: summarise the failure pattern above in detail."}],
        }, timeout)
        if code != 200:
            detail.append(f"{target//1000}K:HTTP{code}")
            worst = False
            continue
        txt = _text_of(d["choices"][0]["message"])
        cjk = len(CJK.findall(txt))
        ratio = cjk / max(len(txt), 1) * 100
        detail.append(f"{target//1000}K:{cjk}cjk/{len(txt)}ch({ratio:.4f}%)")
        if cjk:
            worst = False
    return worst, "  ".join(detail)


CHECKS = [
    ("registry",           chk_registry),
    ("config_consistency", chk_config_consistency),
    ("chat",               chk_chat),
    ("completions",        chk_completions),
    ("determinism",        chk_determinism),
    ("tool_call",          chk_tool_call),
    ("reasoning",          chk_reasoning),
    ("multimodal_args",    chk_multimodal_server_args),
    ("language_purity",    chk_language_purity),
]


def run_model(model, meta, base, token, served, agent_ctx, timeout, deep):
    res = {"model": model, "tier": meta["tier"], "gpus": meta["gpus"], "checks": {}}
    for name, fn in CHECKS:
        t0 = time.time()
        try:
            ok, msg = fn(base=base, token=token, model=model, meta=meta,
                         served=served, agent_ctx=agent_ctx, timeout=timeout, deep=deep)
        except Exception as e:
            ok, msg = False, f"harness error: {type(e).__name__}: {e}"
        res["checks"][name] = {"ok": ok, "detail": msg, "seconds": round(time.time() - t0, 1)}
        sym = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        print(f"    {sym:4}  {name:20} {msg}")
        # A dead endpoint makes every later check meaningless noise.
        if name == "chat" and ok is False:
            print("    ---   remaining checks skipped (chat endpoint unusable)")
            break
    vals = [c["ok"] for c in res["checks"].values()]
    res["passed"] = all(v is not False for v in vals)
    return res


def main():
    ap = argparse.ArgumentParser(description="Tier 0 deployment smoke test")
    ap.add_argument("--base-url", default=os.environ.get("LLM_GATEWAY_URL", DEFAULT_BASE))
    ap.add_argument("--token", default=os.environ.get("LLMGW_TOKEN", ""))
    ap.add_argument("--tier", default="S", help="S|M|L|XL|all (default S — cheapest)")
    ap.add_argument("--model", action="append", help="explicit served name (repeatable)")
    ap.add_argument("--boot", action="store_true",
                    help="allow COLD BOOT of models that are not already running "
                         "(XL = 2 nodes/16 H200s, ~22 min). Off by default.")
    ap.add_argument("--deep", action="store_true", help="add a 120K-token language-purity probe (slow/expensive)")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--json", help="write results to this path")
    ap.add_argument("--list", action="store_true", help="list models by tier and exit")
    a = ap.parse_args()

    models = discover_models()
    if a.list:
        for t in ("S", "M", "L", "XL"):
            names = sorted(k for k, v in models.items() if v["tier"] == t and v["text"])
            print(f"  tier {t:2} ({len(names):2} text models): {', '.join(names) or '-'}")
        return 0

    # Token resolution VALIDATES each candidate instead of trusting the first.
    # A long-lived shell keeps exporting whatever LLMGW_TOKEN was set at
    # login, so after a rotation the env var silently holds a revoked token
    # (observed 2026-08-05: env token 401'd while ~/.config/llm-gateway/client.yaml held the
    # active one). Blind env-first turns that into "gateway down or token
    # invalid", which sends you debugging the wrong layer entirely.
    candidates = []
    if a.token:
        candidates.append(("--token", a.token))
    if os.environ.get("LLMGW_TOKEN"):
        candidates.append(("$LLMGW_TOKEN", os.environ["LLMGW_TOKEN"]))
    try:
        import yaml
        c = yaml.safe_load(open(Path.home() / ".config" / "llm-gateway" / "client.yaml"))
        m = re.search(r"lgw_[A-Za-z0-9_-]+", json.dumps(c))
        if m:
            candidates.append(("~/.config/llm-gateway/client.yaml", m.group(0)))
    except Exception:
        pass
    if not candidates:
        print("ERROR: no token (set LLMGW_TOKEN or pass --token)", file=sys.stderr)
        return 2

    served, chosen = [], None
    for src, tok in candidates:
        served = list_served(a.base_url, tok)
        if served:
            a.token, chosen = tok, src
            break
        print(f"  token from {src} rejected by gateway — trying next source", file=sys.stderr)
    if not served:
        print(f"ERROR: no working token for {a.base_url} "
              f"(tried: {', '.join(s for s, _ in candidates)}) — gateway down or all tokens invalid",
              file=sys.stderr)
        return 2
    if chosen != "--token" and len(candidates) > 1:
        print(f"  (token source: {chosen})")
    agent_ctx = agent_context_lengths()

    if a.model:
        targets = [m for m in a.model]
    else:
        tiers = ("S", "M", "L", "XL") if a.tier == "all" else (a.tier.upper(),)
        targets = sorted(k for k, v in models.items() if v["tier"] in tiers and v["text"])

    # SERIALIZATION RULE (operator requirement, 2026-08-04): at most ONE test
    # PBS job at a time, and the previous must have closed before the next is
    # submitted. Enforced structurally rather than by convention, because the
    # convention already failed once: a fan-out probe booted 22 models at once.
    # --boot is therefore restricted to a single explicit --model. Sweeping a
    # whole tier can still run warm-only (it launches nothing).
    if a.boot and len(targets) != 1:
        print("ERROR: --boot may only be used with exactly one --model.\n"
              f"       Requested {len(targets)} targets, which would submit "
              f"{len(targets)} PBS jobs concurrently.\n"
              "       Boot one model, let it finish/close, then run the next.\n"
              "       (Warm-only sweeps are unrestricted: drop --boot.)",
              file=sys.stderr)
        return 2

    # Cost guard. Warmth is read from GET /v1/workers, never probed with a
    # chat request: on this gateway a request to an idle model submits a PBS
    # job, so probing IS booting. Getting this wrong once launched 22 jobs.
    running = list_running(a.base_url, a.token)
    results, skipped = [], []
    print(f"gateway: {a.base_url}")
    print(f"targets: {len(targets)}  tier={a.tier}  boot={'YES' if a.boot else 'no (warm-only)'}")
    print(f"already running: {sorted(running) or '(none)'}\n")
    for m in targets:
        meta = models.get(m, {"tier": "?", "gpus": 0, "max_model_len": None, "text": True})
        if not a.boot and m not in running:
            skipped.append(m)
            print(f"  {m} [{meta['tier']}] — SKIPPED (no ready worker; pass --boot to cold-start)")
            continue
        print(f"  {m} [tier {meta['tier']}, {meta['gpus']} GPU]")
        results.append(run_model(m, meta, a.base_url, a.token, served, agent_ctx, a.timeout, a.deep))
        print()

    ok = [r for r in results if r["passed"]]
    print(f"summary: {len(ok)}/{len(results)} models passed"
          + (f", {len(skipped)} skipped (cold)" if skipped else ""))
    for r in results:
        if not r["passed"]:
            bad = [k for k, v in r["checks"].items() if v["ok"] is False]
            print(f"  FAILED {r['model']}: {', '.join(bad)}")

    if a.json:
        Path(a.json).write_text(json.dumps(
            {"base_url": a.base_url, "tier": a.tier, "deep": a.deep,
             "results": results, "skipped_cold": skipped}, indent=2))
        print(f"\nwrote {a.json}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
