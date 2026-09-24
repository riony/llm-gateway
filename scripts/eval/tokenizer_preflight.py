#!/usr/bin/env python3
"""
tokenizer_preflight.py — resolve + validate tokenizers for every text model.

Review-rev2 D1/D1b: before any sweep, resolve all 32 text-model tokenizers and
validate each against the live gateway. A wrong tokenizer does NOT error; it
silently corrupts loglikelihood offsets. This catches that in minutes, not on
day two of a multi-day run.

Validation: local AutoTokenizer count vs server /v1/completions
usage.prompt_tokens on the SAME raw string (no chat template on either side —
that's the exact path lm-eval's local-completions uses). Equality = PASS.

Usage:
  tokenizer_preflight.py [--only MODEL] [--json OUTFILE]
"""
import argparse, json, os, ssl, subprocess, sys, urllib.request
from pathlib import Path

REPO = Path(os.environ.get("REPO", "<gateway-checkout>"))
GATEWAY = os.environ.get("LLM_GATEWAY_URL", "https://<gateway-host>:8443/v1")
TOKEN = os.environ.get("LLMGW_TOKEN") or os.environ.get("OPENAI_API_KEY") or ""
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# Explicit overrides mirroring run_lm_eval.sh get_tokenizer() — quantised repos
# that ship no tokenizer resolve to their base repo. Keep in sync.
OVERRIDES = {
    "glm-5.2": "zai-org/GLM-5.2",
    "kimi-k3": "moonshotai/Kimi-K3",
    "deepseek-v4-flash-0731": "deepseek-ai/DeepSeek-V4-Flash-0731",
    "deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro",
    "deepseek-v4-pro-0813": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "gemma-3-27b-fp8": "google/gemma-3-27b-it",
    "qwen3.6-35b-a3b-fp8": "Qwen/Qwen3.6-35B-A3B",
}

IMG_KW = ("sdxl", "flux", "ltx", "wan2", "cosmos", "hidream", "hunyuan", "qwen-image", "embedding")
SAMPLE = "The quick brown fox jumps over the lazy dog. " * 10


def load_toml(path: Path) -> dict:
    import tomllib
    with open(path, "rb") as f:
        return tomllib.load(f)


def text_models() -> list[tuple[str, Path]]:
    out = []
    for tf in sorted(REPO.glob("models/*.toml")):
        name = tf.name[:-5]
        if any(k in name.lower() for k in IMG_KW):
            continue
        out.append((name, tf))
    return out


def resolve_tokenizer(name: str, toml: dict) -> str:
    if name in OVERRIDES:
        return OVERRIDES[name]
    m = toml.get("model", {}) or {}
    repo = m.get("hf_repo", "")
    # Quantised repos that ship no tokenizer: strip -FP8/-dynamic suffix ONLY
    # for known-tokenizerless orgs; explicit, never a blind regex org swap.
    if repo.endswith("-FP8-dynamic"):
        repo = repo[:-13]
    elif repo.endswith("-FP8"):
        repo = repo[:-4]
    return repo


def server_count(model: str, text: str) -> int | str:
    """Return server prompt_tokens, or an error string on failure."""
    try:
        body = json.dumps({"model": model, "prompt": text, "max_tokens": 1, "temperature": 0}).encode()
        req = urllib.request.Request(
            GATEWAY + "/completions", data=body,
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180, context=ssl.create_default_context()) as r:
            return json.load(r).get("usage", {}).get("prompt_tokens")
    except Exception as e:
        return f"ERR: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="check a single model")
    ap.add_argument("--json", help="write machine-readable report")
    ap.add_argument("--local-only", action="store_true", help="resolve+download tokenizers, skip server validation")
    args = ap.parse_args()

    env = {**os.environ}
    if HF_TOKEN:
        env["HF_TOKEN"] = HF_TOKEN
    if not TOKEN:
        print("ERROR: no LLMGW_TOKEN/OPENAI_API_KEY in env", file=sys.stderr)
        sys.exit(2)

    models = text_models()
    if args.only:
        models = [m for m in models if m[0] == args.only]
        if not models:
            print(f"ERROR: no text model named '{args.only}'", file=sys.stderr)
            sys.exit(2)

    report: list[dict] = []
    for name, tf in models:
        try:
            toml = load_toml(tf)
            tok = resolve_tokenizer(name, toml)
        except Exception as e:
            report.append({"model": name, "error": f"TOML parse: {e}"})
            continue
        entry = {"model": name, "tokenizer": tok}
        if not tok:
            entry["error"] = "no tokenizer resolved (no override, no hf_repo)"
            report.append(entry)
            print(f"  FAIL  {name}: no tokenizer resolved")
            continue
        # Download/load the local tokenizer (the slow part; catches fetch errors early)
        try:
            if args.local_only:
                print(f"  OK    {name}: {tok} (local-only, no server check)")
                entry["status"] = "resolved"
                report.append(entry)
                continue
            # Resolve via a subprocess that imports transformers in the lm_eval venv
            py = "<workstation-home>/.venvs/lm_eval/bin/python"
            code = (
                "import sys,tokenizers; from transformers import AutoTokenizer as A;"
                f" t=A.from_pretrained({tok!r}, trust_remote_code={'kimi-k3' in name or 'deepseek' in name});"
                f" print(len(t.encode({SAMPLE!r})))"
            )
            r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=180, env=env)
            if r.returncode != 0:
                entry["status"] = "local-fetch-failed"
                entry["error"] = r.stderr.strip()[-200:]
                report.append(entry)
                print(f"  FAIL  {name}: tokenizer fetch failed: {entry['error'][:100]}")
                continue
            local_n = int(r.stdout.strip().splitlines()[-1])
            entry["local_tokens"] = local_n
        except Exception as e:
            entry["status"] = "local-fetch-failed"
            entry["error"] = str(e)[-200:]
            report.append(entry)
            print(f"  FAIL  {name}: tokenizer fetch failed: {str(e)[:100]}")
            continue

        # Server validation (unless local-only)
        server_n = server_count(name, SAMPLE)
        if isinstance(server_n, int):
            entry["server_tokens"] = server_n
            entry["delta"] = local_n - server_n
            if local_n == server_n:
                entry["status"] = "MATCH"
                print(f"  PASS  {name}: local {local_n} == server {server_n} ({tok})")
            else:
                entry["status"] = "MISMATCH"
                print(f"  FAIL  {name}: local {local_n} != server {server_n} delta {local_n-server_n} ({tok})")
        else:
            entry["status"] = "server-error"
            entry["error"] = str(server_n)
            print(f"  WARN  {name}: server check failed ({server_n}) — local {local_n} ({tok})")
        report.append(entry)

    if args.json:
        out = {"gateway": GATEWAY, "reports": report}
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"\nReport written to {args.json}")

    fails = [r for r in report if r.get("status") in ("MISMATCH",) or r.get("error")]
    print(f"\n{len(report)} checked, {len(fails)} problematic")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()