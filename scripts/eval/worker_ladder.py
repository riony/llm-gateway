#!/usr/bin/env python3
"""worker_ladder.py — per-worker concurrency ladder (Phase 0, §13.1 sizing input).

Drives N concurrent streaming chat requests at a LIVE worker through the
production gateway and reports, per level: aggregate output tok/s, per-stream
tok/s (p50/p10), TTFT p50/p99, wall p99, errors. Fixed max_tokens so every
request produces ~the same output; a prompt that keeps the model generating.

This loads a production model — run inside a change window. Bounded by design:
levels and max_tokens are arguments; default is modest.

The bearer token is read from ~/.config/llm-gateway/client.yaml (same as sweep.py) and is
never printed.  Usage:
  gateway/.venv/bin/python scripts/eval/worker_ladder.py --model deepseek-v4-flash-0731 \
      --levels 1,2,4,8,16,32 --max-tokens 256 --repeats 2
"""
from __future__ import annotations
import argparse, asyncio, json, os, re, sys, time
from pathlib import Path

def _token() -> str:
    t = os.environ.get("OPENAI_API_KEY")
    if t: return t
    m = re.search(r"lgw_[A-Za-z0-9_-]{20,}", Path.home().joinpath(".config/llm-gateway/client.yaml").read_text())
    if not m: sys.exit("no token: set OPENAI_API_KEY or have ~/.config/llm-gateway/client.yaml")
    return m.group(0)

PROMPT = ("Write a long, continuous, detailed essay about the history of numerical "
          "weather prediction. Do not stop early; keep writing until cut off.")

async def _one(client, url, hdr, model, max_tokens, seed):
    t0 = time.perf_counter(); first = None; toks = 0; code = None; usage = None
    try:
        async with client.stream("POST", url, headers=hdr, json={
                "model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0.7,
                "seed": seed, "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": PROMPT}]}) as r:
            code = r.status_code
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                try: obj = json.loads(line[6:])
                except json.JSONDecodeError: continue
                if obj.get("usage"): usage = obj["usage"]
                for ch in obj.get("choices", []):
                    d = ch.get("delta", {})
                    if d.get("content") or d.get("reasoning_content"):
                        if first is None: first = time.perf_counter() - t0
                        toks += 1                      # 1 chunk ≈ 1 token on SGLang
    except Exception as e:
        code = f"EXC:{type(e).__name__}"
    wall = time.perf_counter() - t0
    out = (usage or {}).get("completion_tokens") or toks
    decode = wall - (first or 0)
    return {"wall": wall, "ttft": first, "out_tokens": out, "code": code,
            "tok_s": (out / decode) if decode > 0 and out else 0.0}

async def _level(client, url, hdr, model, conc, max_tokens, repeats):
    res = []; t0 = time.perf_counter()
    for rep in range(repeats):
        res += await asyncio.gather(*[_one(client, url, hdr, model, max_tokens, rep*1000+i)
                                      for i in range(conc)])
    wall = time.perf_counter() - t0
    ok = [x for x in res if x["code"] == 200]
    q = lambda a, p: (sorted(a)[min(len(a)-1, int(p*len(a)))] if a else -1)
    return {"concurrency": conc, "requests": len(res), "errors": len(res)-len(ok),
            "error_kinds": sorted({str(x["code"]) for x in res if x["code"] != 200}),
            "aggregate_tok_s": round(sum(x["out_tokens"] for x in ok) / wall, 1),
            "per_stream_tok_s_p50": round(q([x["tok_s"] for x in ok], .5), 1),
            "per_stream_tok_s_p10": round(q([x["tok_s"] for x in ok], .1), 1),
            "ttft_p50_s": round(q([x["ttft"] for x in ok if x["ttft"]], .5), 2),
            "ttft_p99_s": round(q([x["ttft"] for x in ok if x["ttft"]], .99), 2),
            "wall_p99_s": round(q([x["wall"] for x in ok], .99), 1),
            "out_tokens_mean": round(sum(x["out_tokens"] for x in ok)/max(len(ok),1))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://<gateway-host>:8443/v1/chat/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default="1,2,4,8,16,32")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import httpx
    hdr = {"Authorization": f"Bearer {_token()}"}
    async def run():
        async with httpx.AsyncClient(timeout=600, verify=True,
                                     limits=httpx.Limits(max_connections=256)) as c:
            await _one(c, a.url, hdr, a.model, 16, 0)            # warm-up
            rows = []
            for conc in [int(x) for x in a.levels.split(",")]:
                row = await _level(c, a.url, hdr, a.model, conc, a.max_tokens, a.repeats)
                rows.append(row); print(json.dumps(row), flush=True)
            return rows
    rows = asyncio.run(run())
    out = a.out or f"docs/benchmarks/worker-ladder-{a.model}-{time.strftime('%Y%m%d-%H%M')}.json"
    Path(out).write_text(json.dumps({"model": a.model, "max_tokens": a.max_tokens,
                                     "repeats": a.repeats, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                     "rows": rows}, indent=1))
    print("wrote", out)

if __name__ == "__main__":
    main()
