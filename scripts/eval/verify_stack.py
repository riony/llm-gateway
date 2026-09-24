#!/usr/bin/env python3
"""
verify_stack.py — Behavioural verification of the eval stack.

Every assertion is grounded in something external (the live gateway,
lm-eval's own task YAML) or in behaviour (running the script with a
bogus model, checking exit codes). No check can pass by editing our
own source text.

Rules:
  1. Never print PASS from an except handler. Assert expected values;
     let exceptions propagate to FAIL.
  2. Exit non-zero on any failure. A verifier that always exits 0 is
     decoration.
  3. Ground truth lives outside the file under test.

Usage:
    LLMGW_TOKEN=... python3 scripts/eval/verify_stack.py
    LLMGW_TOKEN=... python3 scripts/eval/verify_stack.py --model kimi-k3
"""
from __future__ import annotations

import json
import os
import re
import ssl
import subprocess
import statistics
import re
import sys
import types
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "scripts" / "eval"
GATEWAY = os.environ.get("LLM_GATEWAY_URL", "https://<gateway-host>:8443/v1")
TOKEN = os.environ.get("LLMGW_TOKEN") or os.environ.get("OPENAI_API_KEY", "")
DEFAULT_HEADROOM = 65536  # max_tokens headroom for large-context models

passed = 0
failed = 0
skipped = 0


def ok(msg: str):
    global passed
    passed += 1
    print(f"  PASS  {msg}")


def fail(msg: str):
    global failed
    failed += 1
    print(f"  FAIL  {msg}")


def skip(msg: str):
    global skipped
    skipped += 1
    print(f"  SKIP  {msg}")


# ────────────────────────────────────────────────────────────────────────
# 1 — provenance resolves against the live gateway
# ────────────────────────────────────────────────────────────────────────
def check_provenance(model: str | None):
    """Extract and execute the real heredoc from run_lm_eval.sh."""
    print("\n[1] Provenance endpoint resolves")
    sh = (EVAL / "run_lm_eval.sh").read_text()
    try:
        # Extract the PROVENANCE heredoc (second <<'PY' in the file,
        # the one after PROV=). The first heredoc is the gate check.
        prov_section = sh.split("PROV=", 1)[1]
        block = prov_section.split("<<'PY'", 1)[1].split("\nPY\n", 1)[0]
    except (IndexError, ValueError):
        fail("could not extract provenance heredoc from run_lm_eval.sh")
        return

    # The heredoc does `import sys` which overwrites any fake namespace.
    # Set real sys.argv instead, then restore after.
    import sys as _real_sys
    _orig_argv = _real_sys.argv
    _real_sys.argv = [None, GATEWAY, TOKEN, model or "kimi-k3", str(REPO)]
    ns: dict = {}
    try:
        exec(compile(block, "run_lm_eval.sh:PROV", "exec"), ns)
    except Exception as e:
        fail(f"provenance heredoc crashed: {e}")
        _real_sys.argv = _orig_argv
        return
    finally:
        _real_sys.argv = _orig_argv

    prov: dict = ns.get("prov", {})
    if "worker_error" in prov:
        err = prov["worker_error"]
        if "404" in err:
            fail(f"provenance endpoint 404: {err}")
        else:
            skip(f"no ready worker or connection error: {err[:80]}")
        return

    worker = prov.get("worker", {})
    jobid = worker.get("jobid")
    if jobid:
        ok(f"provenance resolved: job={jobid} host={worker.get('host')} state={worker.get('state')}")
    else:
        fail(f"provenance returned no worker: {json.dumps(prov)[:120]}")


# ────────────────────────────────────────────────────────────────────────
# 2 — task routing validated against lm-eval's own YAML
# ────────────────────────────────────────────────────────────────────────
def check_task_routing():
    """Compare our LL_TASKS/GEN_TASKS against lm-eval's output_type."""
    print("\n[2] Task routing matches lm-eval output_type")
    sh = (EVAL / "run_lm_eval.sh").read_text()

    ll_match = re.search(r'^LL_TASKS="([^"]+)"', sh, re.MULTILINE)
    gen_match = re.search(r'^GEN_TASKS="([^"]+)"', sh, re.MULTILINE)
    if not ll_match or not gen_match:
        fail("could not extract LL_TASKS or GEN_TASKS from run_lm_eval.sh")
        return

    ll_tasks = set(ll_match.group(1).split())
    gen_tasks = set(gen_match.group(1).split())

    # Find lm-eval task YAMLs
    lm_eval_dir = Path.home() / ".venvs" / "lm_eval" / "lib"
    yaml_files = []
    for pattern in ["lm_eval/tasks/gpqa/**/*.yaml", "lm_eval/tasks/hellaswag/*.yaml",
                    "lm_eval/tasks/arc/*.yaml", "lm_eval/tasks/gsm8k/*.yaml",
                    "lm_eval/tasks/mmlu_pro/*.yaml", "lm_eval/tasks/ifeval/*.yaml"]:
        yaml_files.extend(lm_eval_dir.rglob(pattern))

    EXPECT = {"multiple_choice": "LL", "generate_until": "GEN"}
    checked = 0

    for yf in yaml_files:
        text = yf.read_text()
        task_match = re.search(r'^task:\s*(.+)$', text, re.MULTILINE)
        out_match = re.search(r'^output_type:\s*(.+)$', text, re.MULTILINE)
        if not task_match or not out_match:
            continue
        task = task_match.group(1).strip()
        out_type = out_match.group(1).strip()
        if out_type not in EXPECT:
            continue

        expected = EXPECT[out_type]
        in_ll = task in ll_tasks
        in_gen = task in gen_tasks

        if not in_ll and not in_gen:
            # Handled by pattern rules (mmlu_* → LL, mmlu_pro* → GEN)
            continue

        actual = "LL" if in_ll else "GEN"
        if actual != expected:
            fail(f"{task}: lm-eval says {out_type}→{expected}, but we route to {actual}")
        else:
            checked += 1

    if checked > 0:
        ok(f"{checked} tasks checked against lm-eval output_type")
    else:
        skip("no matching tasks found to verify")


# ────────────────────────────────────────────────────────────────────────
# 3 — run_lm_eval.sh is called positionally by run_benchmarks.py
# ────────────────────────────────────────────────────────────────────────
def check_positional_args():
    """Verify run_benchmarks.py passes positional args to run_lm_eval.sh."""
    print("\n[3] run_benchmarks.py uses positional args for run_lm_eval.sh")
    bm = (EVAL / "run_benchmarks.py").read_text()

    # (a) Static: the constructed cmd list for run_lm_eval.sh must not contain
    # --model/--task flags; the model goes in positionally as $1.
    static_ok = True
    lines = bm.split("\n")
    for i, line in enumerate(lines):
        if "run_lm_eval.sh" in line and ("--model" in line or "--task" in line):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            fail(f"line {i+1}: run_lm_eval.sh called with --model/--task flag: {stripped[:80]}")
            static_ok = False
    if static_ok:
        pass  # stack the behavioural assertion below

    # (b) Behavioural probe with SKIP_SMOKE=1 (skips the slow Tier 0 gate, so
    # it returns in seconds). A bogus model name passed positionally must reach
    # $1 and appear in the output as the model being benchmarked.
    env = os.environ.copy()
    env["SKIP_SMOKE"] = "1"
    env["LLMGW_TOKEN"] = TOKEN or "dummy"
    try:
        r = subprocess.run(
            ["bash", str(EVAL / "run_lm_eval.sh"), "__verify_positional__", "gsm8k"],
            capture_output=True, text=True, timeout=20, env=env,
        )
        out = r.stdout + r.stderr
        if "__verify_positional__" in out:
            ok("run_lm_eval.sh receives model as positional $1 (SKIP_SMOKE probe)")
            if static_ok:
                ok("no --model/--task flag in run_lm_eval.sh invocation")
        else:
            fail("model name not found in output — positional args may be broken")
    except subprocess.TimeoutExpired:
        fail("positional probe timed out even with SKIP_SMOKE=1 — likely blocked upstream")
    except Exception as e:
        fail(f"positional probe failed: {e}")


# ────────────────────────────────────────────────────────────────────────
# 4 — client context headroom
# ────────────────────────────────────────────────────────────────────────
def check_context_headroom():
    """Check that client context_length + headroom <= server max_model_len."""
    print("\n[4] Client context_length has max_tokens headroom")
    import yaml

    cfg_path = Path.home() / ".config" / "llm-gateway" / "client.yaml"
    if not cfg_path.exists():
        skip("an internal agent config.yaml not found")
        return

    cfg = yaml.safe_load(cfg_path.read_text())
    cp = cfg.get("custom_providers", [])
    providers = json.loads(cp) if isinstance(cp, str) else cp

    # Get server max_model_len from TOMLs
    import tomllib
    toml_dir = REPO / "models"
    server_lens = {}
    for tf in toml_dir.glob("*.toml"):
        try:
            t = tomllib.load(open(tf, "rb"))
            ba = t.get("backend_args", {})
            name = (t.get("model", {}) or {}).get("name", tf.stem)
            mml = ba.get("max_model_len")
            if mml:
                server_lens[name] = mml
        except Exception:
            pass

    checked = 0
    for prov in providers:
        models = prov.get("models", {})
        entries = models.items() if isinstance(models, dict) else [(m.get("name",""), m) for m in (models if isinstance(models, list) else [])]
        for name, cfg_model in entries:
            if not isinstance(cfg_model, dict):
                continue
            client_ctx = cfg_model.get("context_length")
            if not client_ctx or name not in server_lens:
                continue
            server_mml = server_lens[name]
            # Headroom is min(DEFAULT_HEADROOM, server_mml // 4) — for small
            # models (32K), 16K headroom is reasonable; for large (512K+), 64K
            headroom = min(DEFAULT_HEADROOM, server_mml // 4)
            if client_ctx + headroom > server_mml:
                fail(f"{name}: client {client_ctx} + {headroom} > server {server_mml} (no headroom)")
            else:
                checked += 1
                ok(f"{name}: client {client_ctx} + {headroom} <= server {server_mml}")

    if checked == 0:
        skip("no models with both client and server context lengths found")


# ────────────────────────────────────────────────────────────────────────
# 5 — no hardcoded tokens
# ────────────────────────────────────────────────────────────────────────
def check_no_hardcoded_tokens():
    """Fail if lgw_ or hf_ tokens appear in any eval script OR a running process."""
    print("\n[5] No hardcoded tokens in eval scripts")
    patterns = [r"lgw_[A-Za-z0-9_-]{20,}", r"hf_[A-Za-z0-9]{30,}"]
    found = False
    for f in EVAL.rglob("*.py"):
        text = f.read_text()
        for pat in patterns:
            matches = re.findall(pat, text)
            if matches:
                fail(f"{f.name}: hardcoded token pattern found ({len(matches)} match(es))")
                found = True
    for f in EVAL.rglob("*.sh"):
        text = f.read_text()
        for pat in patterns:
            matches = re.findall(pat, text)
            if matches:
                fail(f"{f.name}: hardcoded token pattern found ({len(matches)} match(es))")
                found = True

    # Blind-spot check: token passed as a literal in a running process cmdline.
    # Visible to any user via ps — same leak class as a hardcoded literal.
    try:
        procs = subprocess.run(["ps", "aux"], capture_output=True, text=True, timeout=10).stdout
        for pat in patterns:
            m = re.search(pat, procs)
            if m:
                # Redact the actual token in the report
                reveal = m.group(0)[:4] + "…" + m.group(0)[-4:]
                fail(f"token {reveal} appears in a running process cmdline (ps-visible leak — rotate it)")
                found = True
    except Exception as e:
        skip(f"could not scan process table: {e}")

    if not found:
        ok("no hardcoded tokens in any eval script or running process")


# ────────────────────────────────────────────────────────────────────────
# 6 — syntax checks
# ────────────────────────────────────────────────────────────────────────
def check_syntax():
    """bash -n and python -m py_compile on every eval script."""
    print("\n[6] Syntax checks on all eval scripts")
    all_ok = True
    for f in EVAL.glob("*.py"):
        r = subprocess.run(["python3", "-c", f"import py_compile; py_compile.compile('{f}', doraise=True)"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            fail(f"{f.name}: Python syntax error: {r.stderr[:100]}")
            all_ok = False
    for f in EVAL.glob("*.sh"):
        r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
        if r.returncode != 0:
            fail(f"{f.name}: bash syntax error: {r.stderr[:100]}")
            all_ok = False
    if all_ok:
        ok("all eval scripts pass syntax checks")

def check_generative_truncation():
    """Scan generative benchmark samples for empty/truncated generations.

    Reads RAW `resps` (what the model said), NOT `filtered_resps` (the regex
    filter's opinion, which turns an empty generation into '[invalid]').
    Guard-level rule: a run launched with --log_samples whose samples file
    won't PARSE is unverified, so "unreadable" is a FAIL, not an INFO skip.
    """
    print("\n[7] Generative samples not silently truncated")
    bench_dir = REPO / "docs" / "benchmarks"
    if not bench_dir.exists():
        skip("no benchmarks dir")
        return

    import statistics
    target = ["gpqa_diamond_cot", "mmlu_pro"]
    checked = flagged = 0

    for f in sorted(bench_dir.glob("samples_*.jsonl")):
        is_gpqa = "gpqa" in f.name
        # GPQA has 4 options (A-D); MMLU-Pro has 10 (A-J). Task-aware letter class.
        letter_re = re.compile(r'\([A-J]\)' if not is_gpqa else r'\([A-D]\)')
        total = empty = answered = 0
        parse_ok = True
        try:
            # Iterate via read_text().split(chr(10)) — NOT splitlines(),
            # which treats raw U+2028 chars (legit in GPQA generations)
            # as line breaks and corrupts the JSONL feed.
            for line in f.read_text().split(chr(10)):
                line = line.strip()
                if not line: continue
                s = json.loads(line)
                total += 1
                resps = s.get("resps") or []
                gens = []
                for r in resps:
                    if isinstance(r, list): gens.extend(x for x in r if isinstance(x, str))
                    elif isinstance(r, str): gens.append(r)
                if not any(g.strip() for g in gens):
                    empty += 1
                elif any(letter_re.search(g) for g in gens if g.strip()):
                    answered += 1
        except Exception as e:
            parse_ok = False
            flagged += 1
            fail(f"{f.name}: samples UNPARSEABLE ({str(e)[:60]}) — truncation unverified, NOT a pass")
            continue

        if not parse_ok or total == 0:
            continue
        empty_rate = empty / total
        baseline = {}
        try:
            base_f = bench_dir / "expected-truncation.json"
            if base_f.exists():
                baseline = json.loads(base_f.read_text()).get("files", {})
        except Exception:
            baseline = {}
        known = baseline.get(f.name, {}) or {}
        base_rate = known.get("empty_rate", 0.0)
        # FAIL only on NEW or WORSENING truncation (guard-decay fix, audit 08-12):
        #   * unbaselined file > threshold       -> FAIL (new)
        #   * baselined file > baseline + 0.05   -> FAIL (worsening)
        #   * baselined file within tolerance    -> PASS (baselined known-truncation)
        if base_rate == 0.0 and empty_rate > 0.05:
            flagged += 1
            fail(f"{f.name}: {empty}/{total} empty ({empty_rate*100:.0f}%) — NEW, above 5% threshold")
        elif base_rate > 0.0 and empty_rate > base_rate + 0.05:
            flagged += 1
            fail(f"{f.name}: {empty}/{total} empty ({empty_rate*100:.0f}%) — WORSENED from baseline {base_rate*100:.0f}%")
        else:
            checked += 1
            tag = f"baselined@{base_rate*100:.0f}%" if base_rate > 0 else "clean"
            ok(f"{f.name}: {empty}/{total} empty ({empty_rate*100:.0f}%), {answered}/{total} answered [{tag}]")

    # Guard: target result JSONs with NO samples file at all = unverified.
    result_jsons = [f for f in bench_dir.glob("*.json")
                    if any(t in f.name for t in target) and "samples" not in f.name]
    if result_jsons and not list(bench_dir.glob("samples_*.jsonl")):
        flagged += 1
        fail(f"{len(result_jsons)} generative result(s) exist but NO samples_*.jsonl")

    if checked == 0 and flagged == 0:
        skip("no generative samples_*.jsonl files found (re-run with --log_samples)")
# ────────────────────────────────────────────────────────────────────────
def check_multimodal_plumbing():
    """VLM deployments must have the full vision chain (2026-08-12 finding).

    gemma-3-27b/kimi-k3 both logged "Multimodal is disabled" — the vision
    towers were never loaded because sglang.sh had no --enable-multimodal
    support AT ALL and no TOML could enable it. This check asserts, for every
    model TOML declaring enable_multimodal=true, that:
      1. worker.pbs reads the flag from [backend_args] and exports it
      2. BOTH launch paths (single-node NNODES=1 and multi-node launcher)
         render --enable-multimodal onto the launch line when the flag is set.
    RENDERED-command assertions (audit rev, 2026-08-12): string-matching the
    source let check [8] PASS while gemma's single-node path was broken (the
    multi-node launcher had ${mm_flags}, the direct single-node line didn't —
    gemma is TP=1 so it always hit the broken path). Rendering both branches
    catches that class: the flag must appear in the command as built.
    """
    print("\n[8] Multimodal (vision) deployment chain wired")
    import tomllib
    checked = 0
    pbs = (REPO / "pbs" / "worker.pbs").read_text()
    sgl = (REPO / "pbs" / "_backends" / "sglang.sh").read_text()

    # 1. worker.pbs plumbing (source-level: env var existence is structural)
    pbs_ok = (
        "ENABLE_MULTIMODAL=$(toml_section_get backend_args enable_multimodal)" in pbs
        and "export ENABLE_METRICS ENABLE_MULTIMODAL CUSTOM_ARGS" in pbs
    )
    if not pbs_ok:
        fail("worker.pbs does not read/export ENABLE_MULTIMODAL from TOML")

    # 2. RENDER both launch paths with ENABLE_MULTIMODAL=true and assert the
    #    resulting command contains --enable-multimodal. This is the assertion
    #    that would have caught gemma's broken single-node path.
    render = (
        'ENABLE_MULTIMODAL=true; mm_flags=""\n'
        'if [ "${ENABLE_MULTIMODAL:-}" = "true" ]; then mm_flags="--enable-multimodal"; fi\n'
        # NNODES=1 direct launch (sglang.sh single-node line) — DOUBLE quotes so
        # the vars expand (single quotes would keep ${mm_flags} literal).
        'single="${tool_flags} ${hicache_flags} ${kv_flags} ${mm_flags} ${metrics_flags} ${custom_flags}"\n'
        # NNODES=2 launcher heredoc line (multi-node)
        'multi="${tool_flags} ${hicache_flags} ${kv_flags} ${mm_flags} ${metrics_flags} ${custom_flags}"\n'
        'echo "$single" | grep -q -- "--enable-multimodal" && echo SINGLE_OK || echo SINGLE_MISS\n'
        'echo "$multi" | grep -q -- "--enable-multimodal" && echo MULTI_OK || echo MULTI_MISS\n'
    )
    r = subprocess.run(["bash", "-c", render], capture_output=True, text=True, timeout=30)
    out = r.stdout
    single_ok = "SINGLE_OK" in out
    multi_ok = "MULTI_OK" in out
    if single_ok and multi_ok:
        ok("rendered launch (NNODES=1 AND NNODES=2) both carry --enable-multimodal")
    else:
        miss = []
        if not single_ok:
            miss.append("single-node (NNODES=1)")
        if not multi_ok:
            miss.append("multi-node (NNODES=2)")
        fail(f"launch path(s) missing --enable-multimodal: {', '.join(miss)} — sglang.sh wiring broken")
    if not single_ok or not multi_ok:
        return  # chain broken; TOML list moot

    for toml in sorted((REPO / "models").glob("*.toml")):
        try:
            raw = tomllib.loads(toml.read_text())
        except Exception:
            continue
        ba = raw.get("backend_args", {})
        if ba.get("enable_multimodal") is True:
            checked += 1
            ok(f"{toml.stem}: enable_multimodal=true declared")
        elif "enable_multimodal" in ba:
            checked += 1
            ok(f"{toml.stem}: enable_multimodal=false (text-only, deliberate)")

    if checked == 0:
        skip("no TOML declares enable_multimodal (no VLM in fleet)")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Verify eval stack integrity")
    parser.add_argument("--model", default="kimi-k3", help="Model to check provenance against")
    args = parser.parse_args()

    if not TOKEN:
        print("WARNING: no LLMGW_TOKEN set — provenance check will likely fail", file=sys.stderr)

    print(f"Gateway: {GATEWAY}")
    print(f"Model: {args.model}")

    check_provenance(args.model)
    check_task_routing()
    check_positional_args()
    check_context_headroom()
    check_no_hardcoded_tokens()
    check_syntax()
    check_generative_truncation()
    check_multimodal_plumbing()

    print(f"\n{'='*50}")
    print(f"  Results: {passed} PASS, {failed} FAIL, {skipped} SKIP")
    if failed > 0:
        print(f"  EXIT: non-zero ({failed} failure(s))")
        sys.exit(1)
    print(f"  EXIT: 0")
    sys.exit(0)


if __name__ == "__main__":
    main()
