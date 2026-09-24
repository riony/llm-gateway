#!/usr/bin/env python3
"""tier0_probe.py — Tier-0 smoke for newly onboarded models.

Boots each model through the gateway (cold-start via PBS worker if none live),
then probes: basic inference, a math answer, and latency/tok-s. Designed for the
4 new models (nemotron-ultra/lightning, muse, qwen3.8-27b) where a first-boot
cold-start is the load-bearing test (new arch / multimodal / trust_remote_code).

Usage: python3 tier0_probe.py MODEL [MODEL...]
Reads token from ~/.config/llm-gateway/client_token (never inline).
"""
import json, os, subprocess, sys, time, re, urllib.request, ssl

BASE = "https://<gateway-host>:8443/v1"
tokline = subprocess.run(["cat", os.path.expanduser("~/.config/llm-gateway/client_token")],
                         capture_output=True, text=True).stdout.strip()
CTX = ssl._create_unverified_context()

def chat(model, messages, max_tokens=400):
    body = json.dumps({"model": model, "messages": messages,
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(f"{BASE}/chat/completions", data=body,
        headers={"Authorization": f"Bearer {tokline}", "Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=900) as r:
            d = json.loads(r.read())
        dt = time.time() - t0
        msg = d["choices"][0]["message"]
        content = msg.get("content") or ""
        rt = d.get("usage", {}).get("completion_tokens") or 0
        return {"ok": True, "content": content, "lat": round(dt, 1),
                "ctok": rt, "tok_s": round(rt / dt, 1) if dt > 0 else 0}
    except Exception as e:
        return {"ok": False, "err": str(e)[:200], "lat": round(time.time() - t0, 1)}

def probe(model):
    print(f"\n{'='*62}\n  TIER-0: {model}\n{'='*62}", flush=True)
    # 1. basic inference (this triggers cold-boot; may take minutes)
    r = chat(model, [{"role": "user", "content": "Reply with exactly: OK"}])
    print(f"  [cold-boot+basic] ok={r.get('ok')} lat={r.get('lat')}s "
          f"ctok={r.get('ctok')} tok_s={r.get('tok_s')}", flush=True)
    if not r.get("ok"):
        print(f"  ERROR: {r.get('err')}", flush=True)
        return False
    print(f"  content: {r.get('content')[:40]!r}", flush=True)
    # 2. math
    m = chat(model, [{"role": "user",
        "content": "A store sells pencils at 3 for $1.20. How much would 12 pencils cost? "
                   "End with 'The answer is: $X'"}])
    print(f"  [math] ok={m.get('ok')} ans={m.get('content','')[:50]!r} tok_s={m.get('tok_s')}", flush=True)
    passed = r.get("ok") and ("OK" in (r.get("content") or "").upper())
    return passed

if __name__ == "__main__":
    models = sys.argv[1:] or ["nemotron-3-ultra-550b-fp8"]
    summary = {}
    for m in models:
        summary[m] = "PASS" if probe(m) else "FAIL"
        print(f"  => {m}: {summary[m]}", flush=True)
    print("\n=== SUMMARY ===")
    for m, s in summary.items():
        print(f"  {s}  {m}")
    sys.exit(0 if all(v == "PASS" for v in summary.values()) else 1)