#!/usr/bin/env python3
"""bench_backend.py — apples-to-apples latency/throughput benchmark for the
LLM gateway. Targets one served model name through the gateway (which routes
to whichever backend has that name registered).

Three measurements:

1. **Cold-start TTFT** — already covered by the gateway's SSE cold-start path;
   we report when the first real `data:` line lands. Skipped here (single-shot
   anyway and we measured it during boot).

2. **Warm TTFT** — single request, measure time from POST to first non-comment
   SSE chunk. Run N times, report median.

3. **Warm decode throughput** — single request, max_tokens=512 (no
   reasoning_effort cap), measure time from first chunk to last and count
   completion tokens (from `usage` block in the final event).

4. **Concurrent throughput** — fire K requests in parallel, measure sum of
   completion tokens / wall-clock total.

Each test runs under matched sampling params so the only diff between two
runs against different `--model` is the inference backend.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx


def make_request(
    base_url: str,
    token: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 256,
    stream: bool = True,
    timeout: float = 600.0,
) -> tuple[float, float, int]:
    """Returns (ttft_sec, total_sec, completion_tokens)."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model,
        "stream": stream,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        # SGLang does NOT emit usage in streaming responses unless this is
        # explicitly set. vLLM emits it either way, so the flag is harmless.
        "stream_options": {"include_usage": True},
        # Disable thinking for honest decode-throughput numbers — the
        # reasoning chain padding distorts tok/s when the test prompt is
        # short. The compute path is identical otherwise.
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    t0 = time.perf_counter()
    ttft = None
    completion_tokens = 0
    # Honor SSL_CERT_FILE for self-signed gateway certs (Phase 6 setup).
    # httpx doesn't pick it up automatically the way curl/requests do.
    verify = os.environ.get("SSL_CERT_FILE", True)
    with httpx.Client(timeout=timeout, verify=verify) as client:
        if stream:
            with client.stream(
                "POST", f"{base_url}/v1/chat/completions",
                headers=headers, json=body
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data: "):
                        payload = line[6:]
                        if payload.strip() == "[DONE]":
                            continue
                        if ttft is None:
                            # First real data event
                            ttft = time.perf_counter() - t0
                        try:
                            obj = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        usage = obj.get("usage")
                        if usage and usage.get("completion_tokens"):
                            completion_tokens = int(usage["completion_tokens"])
        else:
            r = client.post(f"{base_url}/v1/chat/completions",
                            headers=headers, json=body)
            r.raise_for_status()
            ttft = time.perf_counter() - t0
            obj = r.json()
            usage = obj.get("usage") or {}
            completion_tokens = int(usage.get("completion_tokens") or 0)
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total
    return ttft, total, completion_tokens


def run_serial(args, prompts: list[str], max_tokens: int) -> dict:
    """N sequential requests; report median TTFT + median tok/s + total tokens."""
    ttfts, totals, toks = [], [], []
    for i, p in enumerate(prompts):
        ttft, total, ct = make_request(
            args.base_url, args.token, args.model, p,
            max_tokens=max_tokens, stream=True,
        )
        ttfts.append(ttft)
        totals.append(total)
        toks.append(ct)
        decode = total - ttft
        rate = ct / decode if decode > 0 else 0
        print(f"  [{i+1}/{len(prompts)}] ttft={ttft:.2f}s  total={total:.2f}s  "
              f"toks={ct}  decode_rate={rate:.1f} tok/s")
    decode_rates = [(t - tf) and (n / (t - tf)) for tf, t, n in zip(ttfts, totals, toks) if (t - tf) > 0]
    return {
        "n": len(prompts),
        "ttft_median_s": statistics.median(ttfts),
        "ttft_p95_s": _quantile(ttfts, 0.95),
        "total_median_s": statistics.median(totals),
        "decode_rate_median_tps": statistics.median(decode_rates) if decode_rates else 0.0,
        "completion_tokens_total": sum(toks),
    }


def run_concurrent(args, prompt: str, k: int, max_tokens: int) -> dict:
    """K concurrent requests, same prompt; report aggregate."""
    barrier = threading.Barrier(k + 1)
    results = []

    def task(i):
        barrier.wait()  # release all at once
        return make_request(
            args.base_url, args.token, args.model, prompt,
            max_tokens=max_tokens, stream=True,
        )

    with ThreadPoolExecutor(max_workers=k) as ex:
        futs = [ex.submit(task, i) for i in range(k)]
        time.sleep(0.05)  # give threads time to enter barrier
        wall_t0 = time.perf_counter()
        barrier.wait()
        for f in as_completed(futs):
            results.append(f.result())
        wall_total = time.perf_counter() - wall_t0

    total_tokens = sum(r[2] for r in results)
    ttfts = [r[0] for r in results]
    print(f"  concurrency={k}  wall={wall_total:.2f}s  total_toks={total_tokens}  "
          f"agg_rate={total_tokens/wall_total:.1f} tok/s  "
          f"ttft_p50={statistics.median(ttfts):.2f}s")
    return {
        "concurrency": k,
        "wall_total_s": wall_total,
        "completion_tokens_total": total_tokens,
        "aggregate_rate_tps": total_tokens / wall_total if wall_total > 0 else 0.0,
        "ttft_median_s": statistics.median(ttfts),
    }


def _quantile(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[k]


PROMPTS_SHORT = [
    "Sum the integers from 1 to 100. Return only the integer.",
    "Translate to French: 'The quick brown fox jumps over the lazy dog.'",
    "Reverse this string: 'large language models are wide'",
    "List five capital cities of Europe. Just the names.",
    "What is the chemical symbol for tungsten? One letter only.",
]
PROMPTS_LONG_GEN = [
    "Write a 200-word paragraph explaining how a Stirling engine works to a curious high-school student.",
    "Outline the architecture of a simple distributed key-value store with replication and quorum reads, ~200 words.",
    "Explain CAP theorem in ~200 words with one concrete example for each pair of properties.",
    "Describe how garbage collection works in CPython, ~200 words.",
    "Give a 200-word overview of how LoRA fine-tuning works for transformer language models.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--token", default=os.environ.get("LLM_GATEWAY_TOKEN", ""))
    ap.add_argument("--model", required=True, help="served model name (e.g. glm-5.2, glm-5.2-sglang)")
    ap.add_argument("--out",   help="write JSON summary to this file")
    ap.add_argument("--skip-concurrent", action="store_true")
    ap.add_argument("--concurrent-k", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1, help="warmup iterations before measurements")
    args = ap.parse_args()

    if not args.token:
        sys.exit("error: --token required (or set LLM_GATEWAY_TOKEN)")

    print(f"=== bench_backend.py model={args.model} ===")

    # Warmup — gets caches hot for fair comparison
    for i in range(args.warmup):
        print(f"  warmup {i+1}/{args.warmup}...")
        make_request(args.base_url, args.token, args.model, "ping", max_tokens=4)

    summary = {"model": args.model, "base_url": args.base_url}

    print("\n--- short-prompt sequential (5x, max_tokens=128) ---")
    summary["short"] = run_serial(args, PROMPTS_SHORT, max_tokens=128)

    print("\n--- long-generation sequential (5x, max_tokens=512) ---")
    summary["long"] = run_serial(args, PROMPTS_LONG_GEN, max_tokens=512)

    if not args.skip_concurrent:
        print(f"\n--- concurrent burst (k={args.concurrent_k}, max_tokens=512) ---")
        summary["concurrent"] = run_concurrent(
            args, PROMPTS_LONG_GEN[0], args.concurrent_k, max_tokens=512
        )

    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
