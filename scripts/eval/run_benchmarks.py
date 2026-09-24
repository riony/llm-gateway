#!/usr/bin/env python3
"""
Unified benchmark orchestrator for the llm-gateway.

Runs all tiers of model testing as a single batchable job.
Delegates to run_lm_eval.sh (Tier 0+1), run_code_evals.py (Tier 1c),
and run_swe.py (Tier 3) — no lm-eval logic duplicated here.

Usage:
    # Run all tiers on a single model
    python3 run_benchmarks.py --model glm-5.2 --tier all

    # Specific tier
    python3 run_benchmarks.py --model kimi-k3 --tier 0
    python3 run_benchmarks.py --model glm-5.2 --tier 1 --tasks gsm8k,mmlu_pro
    python3 run_benchmarks.py --model kimi-k3 --tier 1c
    python3 run_benchmarks.py --model kimi-k3 --tier 3 --limit 25

    # Multiple models
    python3 run_benchmarks.py --models glm-5.2,kimi-k3 --tier 1

Architecture:
    Tier 0: Deployment smoke test via smoke.py (3 min/model, no GPU)
    Tier 1: Static benchmarks via run_lm_eval.sh (handles routing, gate, provenance)
    Tier 1c: Coding benchmarks via run_code_evals.py in Docker sandbox
    Tier 3: Agentic SWE-bench via run_swe.py (1-10 hours/model)

    Token comes from the environment (LLMGW_TOKEN or OPENAI_API_KEY).
    No hardcoded tokens anywhere in this file.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO / "docs" / "benchmarks"
EVAL_DIR = REPO / "scripts" / "eval"
SWE_VENV = Path.home() / ".venvs" / "swe" / "bin" / "python"
LM_EVAL_VENV = Path.home() / ".venvs" / "lm_eval" / "bin" / "python"

# Token: require it from the environment. No fallback, no hardcoding.
TOKEN = os.environ.get("LLMGW_TOKEN") or os.environ.get("OPENAI_API_KEY")
if not TOKEN:
    print("ERROR: set LLMGW_TOKEN or OPENAI_API_KEY in the environment", file=sys.stderr)
    sys.exit(1)


def run_tier0(model: str) -> dict:
    """Tier 0: Deployment smoke test."""
    print(f"\n{'='*60}")
    print(f"  Tier 0: Smoke test — {model}")
    print(f"{'='*60}")

    cmd = [sys.executable, str(EVAL_DIR / "smoke.py"), "--model", model]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    passed = r.returncode == 0
    print(r.stdout[-500:])
    return {"tier": 0, "model": model, "passed": passed}


def run_tier1(model: str, tasks: list[str] | None = None) -> dict:
    """Tier 1: Static benchmarks via run_lm_eval.sh.

    Delegates to the shell script, which handles:
    - Tier 0 gate (smoke test before benchmarks)
    - Loglikelihood vs generative routing
    - Tokenizer mapping
    - Provenance capture
    - --apply_chat_template for generative tasks

    It does NOT inject --limit, --num_fewshot or --gen_kwargs; those come from
    TASK_OPTS below. (An earlier version of this docstring claimed the shell
    script applied `--gen_kwargs until=[]` itself. It does not — there is no
    non-comment gen_kwargs handling in run_lm_eval.sh.)
    """
    print(f"\n{'='*60}")
    print(f"  Tier 1: Static benchmarks — {model}")
    print(f"{'='*60}")

    if tasks:
        task_list = " ".join(tasks)
    else:
        task_list = "gsm8k hellaswag arc_challenge mmlu_pro ifeval"

    # Per-task config that run_lm_eval.sh doesn't handle (it forwards "$@"
    # but doesn't inject --limit, --num_fewshot, or --gen_kwargs itself).
    # These MUST be passed here to avoid regressions (e.g. gsm8k scoring 0
    # without until=[] on reasoning models).
    TASK_OPTS = {
        "gsm8k":            ["--num_fewshot", "8", "--gen_kwargs", "until=[]", "--limit", "50"],
        "hellaswag":        ["--limit", "200"],
        "arc_challenge":    ["--limit", "200"],
        "mmlu_pro":         ["--limit", "10", "--gen_kwargs", "until=[],max_gen_toks=16384"],
        "ifeval":           ["--gen_kwargs", "until=[]", "--limit", "50"],
        "gpqa_diamond_cot_zeroshot": ["--limit", "50", "--gen_kwargs", "max_gen_toks=16384"],
    }

    results = {}
    for task in task_list.split():
        print(f"\n  --- {task} ---")
        # Positional args: run_lm_eval.sh <model> <task> [options]
        cmd = [
            "bash", str(EVAL_DIR / "run_lm_eval.sh"),
            model, task,
        ] + TASK_OPTS.get(task, [])
        env = os.environ.copy()
        env["LLMGW_TOKEN"] = TOKEN
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, env=env)
            print(r.stdout[-500:])
            if r.returncode != 0:
                print(f"  stderr: {r.stderr[-300:]}", file=sys.stderr)
                results[task] = None
            else:
                results[task] = "completed"
        except subprocess.TimeoutExpired:
            print(f"    TIMEOUT")
            results[task] = None

    return {"tier": 1, "model": model, "results": results}


def run_tier1c(model: str, tasks: list[str] | None = None) -> dict:
    """Tier 1c: Coding benchmarks via EvalPlus."""
    print(f"\n{'='*60}")
    print(f"  Tier 1c: Coding benchmarks — {model}")
    print(f"{'='*60}")

    tasks = tasks or ["humaneval", "mbpp"]
    results = {}

    for task_name in tasks:
        print(f"\n  --- {task_name}+ ---")
        env = os.environ.copy()
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONPATH"] = ""
        env["OPENAI_API_KEY"] = TOKEN

        cmd = [
            str(LM_EVAL_VENV), str(EVAL_DIR / "run_code_evals.py"),
            "--model", model,
            "--dataset", task_name,
        ]

        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
            for line in r.stdout.split('\n'):
                if "pass@1" in line:
                    print(f"    {line.strip()}")
                    results[task_name] = line.strip()
        except subprocess.TimeoutExpired:
            print(f"    TIMEOUT")
            results[task_name] = None

    return {"tier": "1c", "model": model, "results": results}


def run_tier3(model: str, limit: int = 5, max_iterations: int = 50) -> dict:
    """Tier 3: Agentic SWE-bench."""
    print(f"\n{'='*60}")
    print(f"  Tier 3: SWE-bench — {model}")
    print(f"  Instances: {limit}, Max iterations: {max_iterations}")
    print(f"{'='*60}")

    env = os.environ.copy()
    env["LLMGW_TOKEN"] = TOKEN
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""

    cmd = [
        str(SWE_VENV), str(EVAL_DIR / "run_swe.py"),
        "--model", model,
        "--limit", str(limit),
        "--max-iterations", str(max_iterations),
    ]

    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=86400, env=env)
        print(r.stdout[-2000:])

        pred_file = RESULTS_DIR / "swe" / f"predictions-{model}.jsonl"
        if pred_file.exists():
            with open(pred_file) as f:
                preds = [json.loads(line) for line in f if line.strip()]
            non_empty = sum(1 for p in preds if p.get("model_patch", "").strip())
            print(f"\n  Patches: {non_empty}/{len(preds)} non-empty")
            return {"tier": 3, "model": model, "patches": non_empty, "total": len(preds), "elapsed_s": time.time() - t0}
    except subprocess.TimeoutExpired:
        print(f"    TIMEOUT ({time.time()-t0:.0f}s)")

    return {"tier": 3, "model": model, "patches": 0, "total": 0}


def main():
    parser = argparse.ArgumentParser(description="Run benchmark suite")
    parser.add_argument("--model", help="Single model to test")
    parser.add_argument("--models", help="Comma-separated list of models")
    parser.add_argument("--tier", choices=["0", "1", "1c", "3", "all"], default="all",
                       help="Which tier to run")
    parser.add_argument("--tasks", help="Comma-separated task names within a tier")
    parser.add_argument("--limit", type=int, default=5, help="Instance limit for Tier 3")
    parser.add_argument("--max-iterations", type=int, default=50, help="Max iterations for Tier 3")
    args = parser.parse_args()

    models = []
    if args.models:
        models = args.models.split(",")
    elif args.model:
        models = [args.model]
    else:
        parser.error("--model or --models required")

    tasks = args.tasks.split(",") if args.tasks else None

    all_results = {}
    for model in models:
        model_results = {}
        if args.tier in ("0", "all"):
            model_results["tier0"] = run_tier0(model)
        if args.tier in ("1", "all"):
            model_results["tier1"] = run_tier1(model, tasks)
        if args.tier in ("1c", "all"):
            model_results["tier1c"] = run_tier1c(model, tasks)
        if args.tier in ("3", "all"):
            model_results["tier3"] = run_tier3(model, args.limit, args.max_iterations)
        all_results[model] = model_results

    summary_path = RESULTS_DIR / f"benchmark-summary-{time.strftime('%Y-%m-%d')}.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n{'='*60}")
    print(f"  Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
