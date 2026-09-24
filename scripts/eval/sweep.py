#!/usr/bin/env python3
"""
sweep.py — serialized small→large fleet benchmark sweep (SWEEP_PLAN.md D5).

Reads models/*.toml (kind=text filter), orders small→large by (gpus, params),
runs the Tier 1/1c suite per (model, task) with per-task resume checkpointing.

Resume granularity (review #3): lm-eval has NO --use_cache here, so a model that
died on task 5 of 8 re-runs ONLY task 5+. Each task is its own lm-eval process;
sweep-state.json is rewritten after every task.

Failure policy (review #7): Tier 0 fail (smoke) -> SKIP model, record reason,
continue. Per-model wall-clock cap (default 12h). -vllm variants = equivalence
check on gsm8k+hellaswag only (review #5). NO Tier 3 in the sweep (review #4).

Emits docs/benchmarks/fleet-report.json (machine-readable).

Usage:
  python3 scripts/eval/sweep.py --dry-run          # estimator, no GPU
  python3 scripts/eval/sweep.py --models qwen3-4b  # single model
  python3 scripts/eval/sweep.py --limit-tasks gsm8k,hellaswag
"""
import contextlib
import fcntl  # flock: atomic sweep-state read-modify-write across processes (Linux)
import argparse, datetime, glob, hashlib, json, os, subprocess, sys, time, tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent  # .../llm-gateway
MODELS = REPO / "models"
STATE = REPO / "docs" / "benchmarks" / "sweep-state.json"
REPORT = REPO / "docs" / "benchmarks" / "fleet-report.json"
SWEEP_LOGS = REPO / "docs" / "benchmarks" / "sweep-logs"   # CP0.1 live per-task logs
TOKENIZERS = REPO / "scripts" / "eval" / "tokenizer_preflight.py"
LM_EVAL = "<workstation-home>/.venvs/lm_eval/bin/python"

# Non-text markers by served-name (image/video/embedding) — smoke.py NON_TEXT.
NON_TEXT = ("sdxl", "flux", "wan", "ltx", "hunyuan", "cosmos", "qwen-image",
            "hidream", "embedding", "mux", "bfl", "veo")

# Tier 1 generative/LL tasks. Generative use the chat path with reasoning_effort.
T1_TASKS = ["gsm8k", "hellaswag", "arc_challenge", "mmlu_pro",
            "ifeval", "gpqa_diamond_cot_zeroshot", "aime25"]
# HumanEval+ / MBPP+ (the "_plus" evalplus variants). NOTE the registered
# lm-eval names are humaneval_plus / mbpp_plus (not "humanevalplus"/"mbppplus"
# — those raise "Tasks not found", broke the dsv4-f sweep 2026-08-13).
T1c_TASKS = ["humaneval_plus", "mbpp_plus"]
# -vllm variants get ONLY this equivalence check (review #5)
VLLM_EQUIV = ["gsm8k", "hellaswag"]

GEN_KWARGS = "until=[],max_gen_toks=16384,reasoning_effort=max"
GK_OVERRIDE = ""  # set from --gen-kwargs (CLI wins over TOML benchmark_gen_kwargs)
LL_TASKS = {"hellaswag", "arc_challenge"}  # loglikelihood -> completions path

# Durable local-task overrides: replace lm-eval's filter=none / no-filter
# extraction (which drops GLM-5.2's **N** / bare-code answers) with robust
# extraction. YAML+py live in scripts/eval/tasks/ (version-controlled, out of
# site-packages and out of models/, so no gateway restart). Root cause
# (2026-08-22): aime25=0.0 and mbpp_plus=0.0265 for GLM-5.2 were measurement
# errors — the answers were correct but wrapped in a format the built-in
# extractors don't parse.
TASKS_DIR = REPO / "scripts" / "eval" / "tasks"
ROBUST_TASK_OVERRIDES = {
    "aime25": "aime25_robust.yaml",
    "mbpp_plus": "mbpp_plus_robust.yaml",
}


def _task_arg(task: str) -> str:
    """--tasks value. Robust-extractor tasks (aime25/mbpp_plus) are run LIVE
    under the BUILT-IN task name and re-scored post-hoc via rescore_reasoning.py
    (which imports the robust extractor directly) — NOT via the override YAML.

    Why: the override YAMLs use `!function` (process_results / filter_list).
    lm-eval 0.4.12 resolves `!function` to a callable ONLY for REGISTERED tasks
    (_factory.py loads with resolve_func=True); a raw file path passed via
    --tasks is loaded with resolve_func=False (evaluate_config.py), which leaves
    the `!function` as a string path -> callable(process_results) is False ->
    _metric_fn_list[metric] is None -> "TypeError: 'NoneType' object is not
    callable" at scoring (hit 2026-08-23 on the aime25@32768 budget test)."""
    return task


def _validate_robust_overrides() -> None:
    """Fail loudly at startup if an override YAML or its `include:` target is
    missing (e.g. lm-eval upgraded -> the hardcoded site-packages path moved).
    A 404 at task-load time is easier to diagnose than a silently-wrong or
    silently-absent task."""
    for task, yaml_name in ROBUST_TASK_OVERRIDES.items():
        yaml_path = TASKS_DIR / yaml_name
        if not yaml_path.exists():
            raise FileNotFoundError(
                f"robust override for '{task}' missing: {yaml_path}")
        for line in yaml_path.read_text().splitlines():
            s = line.split("#", 1)[0].strip()
            if s.startswith("include:"):
                inc = s[len("include:"):].strip()
                if not Path(inc).exists():
                    raise FileNotFoundError(
                        f"override '{task}' include target missing: {inc} "
                        f"(lm-eval upgraded / path moved?)")

# measured tok/s for budget/estimator (from campaign; rough)
TOK_PER_S = {"small": 800, "medium": 400, "large": 120, "xl": 26}
# generative time per item (s), by tier
GEN_S_PER_ITEM = {"S": 8, "M": 15, "L": 25, "XL": 45}
LL_S_PER_ITEM = {"S": 0.5, "M": 1.0, "L": 2.0, "XL": 4.0}


def load_config() -> dict:
    cfg = {}
    for f in sorted(MODELS.glob("*.toml")):
        try:
            raw = tomllib.loads(f.read_text())
        except Exception:
            continue
        m, p, g, ba = raw.get("model", {}), raw.get("pbs", {}), \
            raw.get("gateway", {}), raw.get("backend_args", {})
        served = g.get("served_model_name") or m.get("name")
        if not served or not p:
            continue
        nodes = int(p.get("nodes") or 1)
        gpn = int(p.get("gpus_per_node") or 1)
        gpus = nodes * gpn
        tier = "S" if gpus <= 1 else "M" if gpus <= 4 else "L" if gpus <= 8 else "XL"
        is_vllm = served.endswith("-vllm")
        cfg[served] = {
            "name": m.get("name", served), "gpus": gpus, "tier": tier,
            "params_b": m.get("parameters_b"), "hf_repo": m.get("hf_repo"),
            "toml": f.name, "kind": ba.get("kind", "text"),
            "multimodal": ba.get("enable_multimodal", False),
            "is_vllm": is_vllm, "text": not any(k in served for k in NON_TEXT),
        }
    return cfg


def tasks_for(spec: dict) -> list[str]:
    if spec["is_vllm"]:
        return VLLM_EQUIV[:]  # equivalence check only
    return T1_TASKS + T1c_TASKS


def tokenizer_for(spec: dict) -> str:
    """Resolve tokenizer: local staged dir > explicit override > hf_repo.

    Local dirs avoid gated-repo auth failures (e.g. google/gemma-3-1b-it is
    a restricted repo; we stage its tokenizer locally from the cluster weights).
    """
    local = {"gemma-3-1b": "<workstation-home>/.cache/huggingface/gemma-3-1b-it-tokenizer",
             "gemma-3-4b": "<workstation-home>/.cache/huggingface/gemma-3-4b-it-tokenizer",
             "gemma-3-12b": "<workstation-home>/.cache/huggingface/gemma-3-12b-it-tokenizer"}
    if spec["name"] in local and Path(local[spec["name"]]).exists():
        return local[spec["name"]]
    over = {"deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro",
            "glm-5.2": "zai-org/GLM-5.2",
            "kimi-k3": "moonshotai/Kimi-K3"}
    if spec["name"] in over:
        return over[spec["name"]]
    hf = spec.get("hf_repo")
    if hf:
        return hf
    # fallback: strip quant suffixes or consult get_tokenizer in run_lm_eval.sh
    toml = MODELS / spec["toml"]
    if toml.exists():
        raw = tomllib.loads(toml.read_text())
        hf = raw.get("model", {}).get("hf_repo")
        if hf:
            return hf.split("-FP8")[0].replace("sgl-project/", "deepseek-ai/")
    return ""


def load_state():
    if STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except Exception:
            return {"models": {}}
    return {"models": {}}


@contextlib.contextmanager
def _state_lock():
    """Serialize the read-modify-write on the shared sweep-state.json.

    Closes the TOCTOU race in save_state(): a per-model sweep holds this kernel
    flock for the whole read->merge->replace cycle, so concurrent sweeps can't
    read the same snapshot and clobber each other's cross-model update. Held
    only for a local file read+write (microseconds) — never across the GATEWAY_HOST
    scp push or any network I/O.
    """
    lock_path = STATE.with_suffix(".json.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def save_state(state, owned_models=None):
    """Write state, but merge with the latest on-disk state first so concurrent
    sweep invocations (one per model) don't clobber each other's progress.

    P0 FIX (2026-08-19): the previous version merged EVERY model in the writer's
    in-memory snapshot. Each sweep loads the whole file at startup and holds it,
    so a long-running sweep (e.g. v4-pro, started 08-18 20:31) kept re-imposing
    its stale snapshot of OTHER models' rows on every task completion — silently
    rewriting flash's freshly-completed results back to yesterday's `fail` for
    hours. `owned_models` restricts the merge to the models THIS process runs;
    every other model's rows are left exactly as the latest on-disk state has
    them (dict.update adds/overwrites but the stale rows were the problem).

    FIXED (2026-08-23): the read->modify->replace cycle is now guarded by a
    kernel flock (see _state_lock()) so it is atomic across processes. The
    ts-check below still protects SAME-task rows, but concurrent per-model
    sweeps can no longer clobber each other's cross-model updates — the sweep
    no longer has to be serialised across models to protect this JSON blob.
    """
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with _state_lock():
        latest = load_state()
        for model, mdata in state.get("models", {}).items():
            if owned_models is not None and model not in owned_models:
                continue
            cur = latest.setdefault("models", {}).setdefault(model, {"tasks": {}})
            # Only overwrite a task row if THIS writer's ts is newer — belt-and-
            # suspenders against the same class of regression re-entering.
            for task, trow in (mdata.get("tasks") or {}).items():
                old = cur.setdefault("tasks", {}).get(task, {})
                if (not old.get("ts")) or (trow.get("ts") or "") >= (old.get("ts") or ""):
                    cur["tasks"][task] = trow
            if mdata.get("done"):
                cur["done"] = True
        tmp = STATE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(latest, indent=2))
        tmp.replace(STATE)
    _push_state_to_g001()


# Dashboard CP0.2 (PLAN_MLOPS_DASHBOARD.md): sweep-state.json is UNTRACKED, so
# GATEWAY_HOST's `git reset --hard` deploy pull can never ship it. The gateway-side
# benchmark board (/v1/admin/benchmarks, CP2) reads this pushed copy instead.
# Best-effort by design: a dead link must never fail a benchmark task, so any
# error is one warning line and the sweep continues (the board just goes stale).
_G001_STATE_DEST = os.environ.get(
    "SWEEP_STATE_PUSH_DEST",
    "CLUSTER_USER@GATEWAY_IP:/home/CLUSTER_USER/llm-gateway/docs/benchmarks/sweep-state.json",
)
# Throttle for the CP0.2 state push: min seconds between scps (burst of quick
# task completions must not fire a scp per save).
_PUSH_MIN_GAP_S = 30.0
_LAST_PUSH_TS = 0.0


def _push_state_to_g001():
    if not _G001_STATE_DEST:      # SWEEP_STATE_PUSH_DEST="" disables the push
        return
    # REVIEW 2026-08-16: throttle — a burst of quick task completions (common
    # with --concurrency raising throughput) would otherwise fire a scp per save.
    # Min gap between pushes; the board tolerates staleness up to _PUSH_MIN_GAP_S
    # anyway (it reads the synced snapshot at its own poll cadence).
    global _LAST_PUSH_TS
    now = time.monotonic()
    if now - _LAST_PUSH_TS < _PUSH_MIN_GAP_S:
        return
    try:
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
             str(STATE), _G001_STATE_DEST],
            timeout=15, check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        _LAST_PUSH_TS = now
    except Exception as e:
        print(f"  WARN: state push to GATEWAY_HOST failed (non-fatal, board goes stale): {e}")


def _provenance_for(spec: dict, concurrency: int) -> dict:
    """Config provenance for a benchmark result, captured at WRITE time (B2).

    Lets the board flag results measured under a *superseded* config (e.g. the
    v4-pro numbers taken under --disable-cuda-graph, or results under a swapped
    container / different concurrency) without guessing. The sha is the SEMANTIC
    config signature from config_sig.py (backend_args incl. custom_args,
    container, dtype, gpus, min_version) — NOT the raw file bytes, so a
    comment-only doc edit (these TOMLs are majority prose) cannot flip it and
    flag the whole corpus superseded.
    """
    # Guarded: this whole helper is DECORATIVE metadata and must never be able
    # to fail the task (its caller's docstring promises best-effort). It is
    # evaluated as an ARGUMENT at the call site, so _augment_result_with_
    # provenance's own `except Exception` cannot cover it, and run_task's only
    # handler is `except subprocess.TimeoutExpired`. An unguarded
    # `import config_sig` therefore raises AFTER rc==0 — killing the sweep at
    # the moment it records an already-completed, expensive benchmark task.
    # `python3 scripts/eval/sweep.py` puts scripts/eval on sys.path[0] so the
    # import normally resolves; `-m`, an import from a wrapper, or a copy
    # missing config_sig.py does not. sha=None means "cannot compare", which
    # the board already treats as NOT superseded — the correct fallback.
    try:
        import config_sig
        sha = config_sig.config_signature(MODELS / spec.get("toml", ""))
    except Exception:
        sha = None
    return {
        "model_toml_sha": sha,
        "toml": spec.get("toml"),
        "num_concurrent": concurrency,
        "worker_jobid": os.environ.get("LLM_GATEWAY_WORKER_JOBID"),
    }


def _augment_result_with_provenance(model: str, task: str, out_dir: Path,
                                    prov: dict, run_started: float = 0.0) -> None:
    """Inject `provenance` into the NEWEST lm-eval results_*.json for (model,
    task) after a successful run, atomically.

    lm-eval writes out_dir/results_<ts>.json with no provenance; we re-read the
    newest one and add the key so the durable artifact carries its own config.
    Best-effort: never fails the task if the file can't be opened/written.

    Defect fixes (2026-08-19):
    - WRONG-FILE GUARD: out_dir is per-MODEL, not per-task (flash-0731 holds 10
      results files from 8 tasks in one dir). Only stamp a file we can PROVE the
      run just wrote: its mtime must be >= run start. Otherwise lm-eval exiting
      0 without a new file would relabel the previous task's artifact with the
      current run's config — a false negative baked into durable data.
    - ATOMIC WRITE: write temp then os.replace() so an interrupted write can't
      truncate the JSON (which would make the result silently vanish from the
      board via JSONDecodeError).
    """
    if not run_started:
        run_started = time.time() - 3600  # conservative default: allow within last hour
    try:
        cands = sorted(glob.glob(str(out_dir / "results_*.json")))
        if not cands:
            return
        f = Path(cands[-1])  # newest result (ts suffix)
        try:
            if f.stat().st_mtime < run_started:
                return  # lm_eval wrote no new file; don't relabel an old one
        except OSError:
            return
        d = json.loads(f.read_text())
        d["provenance"] = prov
        d.setdefault("provenance", {}).update(_task_meta(model, task))
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=2))
        os.replace(tmp, f)
    except Exception:
        pass


def _task_meta(model: str, task: str) -> dict:
    """Minimal per-result facts already known at write time (nice-to-have)."""
    return {"model": model, "task": task}


def run_task(model: str, task: str, spec: dict, out_dir: Path, timeout_s: int,
             concurrency: int = 1, limit: float = 0) -> dict:
    tok = tokenizer_for(spec)
    base_url = os.environ.get("LLM_GATEWAY_URL",
                              "https://<gateway-host>:8443/v1/chat/completions")
    model_args = (f"model={model},base_url={base_url},num_concurrent={concurrency},"
                  f"max_retries=3,timeout=1800")
    gen_tasks = {"gsm8k", "mmlu_pro", "ifeval", "gpqa_diamond_cot_zeroshot",
                 "humaneval_plus", "mbpp_plus"}
    cmd = [LM_EVAL, "-m", "lm_eval"]
    if task in LL_TASKS:
        # loglikelihood -> completions API, needs explicit tokenizer
        ll_url = os.environ.get("LLM_GATEWAY_LL_URL", base_url.replace(
            "/chat/completions", "/completions"))
        model_args = (f"model={model},base_url={ll_url},tokenizer={tok},"
                      f"num_concurrent={concurrency},max_retries=3,timeout=1800,"
                      f"eos_string=</s>,trust_remote_code=True")
        # trust_remote_code=True: kimi-k3 (and other remote-code/custom-tokenizer
        # models) need it to load their HF tokenizer via the local-completions LL
        # path — without it lm-eval fails "Please pass trust_remote_code=True"
        # and the hellaswag/arc loglikelihood tasks abort (2026-08-18).
        cmd = [LM_EVAL, "-m", "lm_eval", "--model", "local-completions",
               "--model_args", model_args, "--tasks", task, "--num_fewshot", "5",
               "--batch_size", "1", "--output_path", str(out_dir)]
    else:
        # Per-model gen_kwargs. The effort vocabulary is NOT universal:
        # DeepSeek/Kimi use low/high/max, but Qwen3.8 uses a THIRD scheme
        # (xhigh/medium/low) and needs a larger max_gen_toks. A model TOML
        # can declare `[backend_args] benchmark_gen_kwargs` to override;
        # otherwise fall back to the DeepSeek/Kimi default.
        gk = GEN_KWARGS
        try:
            _raw = tomllib.loads((MODELS / spec["toml"]).read_text())
            gk = _raw.get("backend_args", {}).get(
                "benchmark_gen_kwargs", gk)
        except Exception:
            pass
        if GK_OVERRIDE:  # CLI --gen-kwargs wins over both default and TOML
            gk = GK_OVERRIDE
        cmd = [LM_EVAL, "-m", "lm_eval", "--model", "local-chat-completions",
               "--model_args", model_args, "--tasks", _task_arg(task), "--batch_size", "1",
               "--gen_kwargs", gk, "--output_path", str(out_dir)]
        if task == "gsm8k":
            cmd += ["--num_fewshot", "8"]
        if task in ("gsm8k", "ifeval", "mmlu_pro", "gpqa_diamond_cot_zeroshot",
                    "aime25", "humaneval_plus", "mbpp_plus"):
            cmd += ["--apply_chat_template"]
    cmd += ["--log_samples"]
    if limit:  # subsample (e.g. mmlu_pro -> 2000 of 12032)
        cmd += ["--limit", str(limit)]

    env = dict(os.environ)
    # PYTHONPATH contamination: the parent shell may carry a PYTHONPATH injected
    # by an internal agent (an agent venv) that breaks lm_eval's numpy (different
    # python). Strip it for the child like `env -u PYTHONPATH` does. Also drop
    # PYTHONNOUSERSITE mismatch.
    env.pop("PYTHONPATH", None)
    # Code-eval tasks (humaneval_plus/mbpp_plus) require lm-eval to run untrusted
    # code — set BOTH the env opt-in AND the CLI flag, else they fail with
    # "HF_ALLOW_CODE_EVAL=1" AND "confirm_run_unsafe_code=True" (this lm-eval
    # version checks the flag in evaluator.py:evaluate, independent of the env var).
    if task in ("humaneval_plus", "mbpp_plus"):
        env["HF_ALLOW_CODE_EVAL"] = "1"
        cmd += ["--confirm_run_unsafe_code"]
    # token resolved from config (never inline) — read the live scoped token
    if "OPENAI_API_KEY" not in env:
        import re as _re
        cfg_tok = _re.search(r"lgw_[A-Za-z0-9_-]+",
                             Path.home().joinpath(".config", "llm-gateway", "client.yaml").read_text())
        if cfg_tok:
            env["OPENAI_API_KEY"] = cfg_tok.group(0)

    # Dashboard CP0.1 (PLAN_MLOPS_DASHBOARD.md): stream lm_eval output to a
    # per-task file instead of capture_output. sweep-state.json only updates at
    # task END, so this log is the ONLY live progress source (tqdm "Requesting
    # API" lines) for the benchmark board's %-done/ETA — and it survives kills,
    # unlike the old in-memory capture (the restart-killed qwen3.8 runs left no
    # trace of how far they got). Truncated at task start; tail read back for
    # the state entry.
    # REVIEW 2026-08-16: truncation destroyed the failure evidence. A relaunched
    # failed task overwrote the log explaining WHY it failed — exactly what this
    # campaign keeps having to reconstruct from partial state. Rotate the prior
    # run to {model}__{task}.log.prev (with a run-header) before truncating, so
    # a failed run's tail survives the next attempt.
    log_path = SWEEP_LOGS / f"{model}__{task}.log"
    prev_path = SWEEP_LOGS / f"{model}__{task}.log.prev"
    SWEEP_LOGS.mkdir(parents=True, exist_ok=True)
    if log_path.exists() and prev_path.exists():
        prev_path.unlink()  # keep only the most recent prior run
    if log_path.exists():
        try:
            log_path.rename(prev_path)
        except OSError:
            pass  # non-fatal; continue if rotate fails

    def _log_tail(n: int = 600) -> str:
        try:
            raw = log_path.read_bytes()[-n:]
            # tqdm progress uses \r; keep only the final rewrite of each line
            return raw.decode(errors="replace").replace("\r", "\n")[-300:]
        except OSError:
            return ""

    t0 = datetime.datetime.now()
    try:
        with open(log_path, "w") as lf:
            header = (f"# run {model} / {task}  conc={concurrency}  "
                      f"started {datetime.datetime.now().isoformat(timespec='seconds')}\n")
            lf.write(header)
            lf.flush()
            proc = subprocess.run(cmd, env=env, stdout=lf,
                                  stderr=subprocess.STDOUT, text=True,
                                  timeout=timeout_s)
        dt = (datetime.datetime.now() - t0).total_seconds()
        if proc.returncode == 0:
            # B2 provenance: tag the durable result artifact with the config
            # that produced it, so the board can flag anything run under a
            # now-superseded config (TOML sha / container). t0 = run start
            # wall-clock epoch — guards against stamping an OLD result file.
            _augment_result_with_provenance(
                model, task, out_dir, _provenance_for(spec, concurrency),
                run_started=t0.timestamp())
        return {"model": model, "task": task, "rc": proc.returncode,
                "seconds": dt, "status": "ok" if proc.returncode == 0 else "fail",
                "tail": _log_tail(),
                "num_concurrent": concurrency}
    except subprocess.TimeoutExpired:
        return {"model": model, "task": task, "rc": -1, "status": "timeout",
                "seconds": timeout_s,
                "tail": "wall-clock cap reached | " + _log_tail(280),
                "num_concurrent": concurrency}


def _resolve_concurrency(m: str, spec: dict, flag: int, cmap: str) -> int:
    """Resolve num_concurrent for a model, once per model (not per task).
    Precedence: --concurrency-map (per-model override) > --concurrency flag > model
    TOML [backend_args].benchmark_concurrency. Returns >= 1.
    Warns (once) on --concurrency-map entries naming a model not being run,
    so a typo can't fail silently into a serial run."""
    conc = flag
    if cmap:
        for pair in cmap.split(","):
            if "=" in pair:
                mm, nn = pair.split("=", 1)
                if mm.strip() == m:
                    conc = (int(nn.strip()) if nn.strip().isdigit() else conc)
                    break
    if conc == 0:
        try:
            conc = int(tomllib.loads((MODELS / spec["toml"]).read_text())
                       .get("backend_args", {}).get("benchmark_concurrency", 0))
        except Exception:
            conc = 1
        conc = conc or 1
    return conc


def _resolve_limit(task: str, flag: float, lmap: str) -> float:
    """Resolve --limit for a task. Precedence: --limit-map (per-task) > --limit
    flag. 0 = full set; 0 < x < 1 = fraction of task; x >= 1 = N examples."""
    lim = flag
    if lmap:
        for pair in lmap.split(","):
            if "=" in pair:
                tt, nn = pair.split("=", 1)
                if tt.strip() == task:
                    try:
                        lim = float(nn.strip())
                    except ValueError:
                        pass
                    break
    return lim


def _warn_unmatched_concurrency_map(running_models: set[str], cmap: str) -> None:
    if not cmap:
        return
    for pair in cmap.split(","):
        if "=" in pair:
            mm = pair.split("=", 1)[0].strip()
            if mm and mm not in running_models:
                print(f"  WARN: --concurrency-map key '{mm}' is not among the running "
                      f"models {sorted(running_models)} — will have no effect "
                      f"(check spelling / --models).")


def main():
    global GK_OVERRIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="estimator, no GPU")
    ap.add_argument("--models", help="comma-separated subset (else all text)")
    ap.add_argument("--limit-tasks", help="comma-separated task subset")
    ap.add_argument("--max-hours", type=float, default=12.0, help="per-model cap")
    ap.add_argument("--only-missing", action="store_true",
                    help="only run models with incomplete state")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="per-task lm_eval num_concurrent (parallel requests to the "
                         "worker). Default 1 = serial. Latency-bound tasks (hellaswag/"
                         "arc) benefit most (~tunnel-limited); generative tasks "
                         "(gpqa/mmlu_pro) gain from batched decode. 8 for "
                         "loglikelihood-heavy, 4 for generative is a sane start. "
                         "0 = use the model TOML's [backend_args].benchmark_concurrency if set.")
    ap.add_argument("--concurrency-map", default="",
                    help="optional comma list 'model=n' to override --concurrency per "
                         "model, e.g. 'qwen3.8-2.4t-a95b-fp8=4,gemma-3-1b=2'")
    ap.add_argument("--gen-kwargs", default="",
                    help="override gen_kwargs string (wins over TOML "
                         "benchmark_gen_kwargs), e.g. "
                         "'until=[],max_gen_toks=32768,reasoning_effort=max'")
    ap.add_argument("--force", action="store_true",
                    help="re-run tasks even if sweep-state marks them 'ok'")
    ap.add_argument("--limit", type=float, default=0,
                    help="subsample every run task. int >= 1 = N examples; "
                         "0 < float < 1 = fraction of each task (use for groups "
                         "like mmlu_pro: 0.166 ~= 2000/12032 stratified). "
                         "0 = full set.")
    ap.add_argument("--limit-map", default="",
                    help="optional comma list 'task=n' to override --limit per task, "
                         "e.g. 'mmlu_pro=2000'")

    a = ap.parse_args()
    GK_OVERRIDE = a.gen_kwargs or ""
    _validate_robust_overrides()
    cfg = load_config()

    if a.models:
        wanted = set(a.models.split(","))
        text = {k: v for k, v in cfg.items() if k in wanted}
    else:
        text = {k: v for k, v in cfg.items() if v["text"] and not v["multimodal"]}

    # order small->large: (gpus, params)
    ordered = sorted(text.items(), key=lambda kv: (kv[1]["gpus"],
                                                   kv[1]["params_b"] or 1e9))
    if a.limit_tasks:
        allowed = set(a.limit_tasks.split(","))
    else:
        allowed = None

    state = load_state()
    if a.dry_run:
        total_h = 0.0
        queue_wait_h = 0.5 * len(ordered)  # rough PBS queue wait per model
        print(f"{'model':<26}{'gpus':>4}{'tier':>5}  tasks  est-h  est-h@cap")
        for m, spec in ordered:
            tasks = [t for t in tasks_for(spec) if not allowed or t in allowed]
            est = 0.0
            for t in tasks:
                n_items = {"gsm8k": 50, "hellaswag": 200, "arc_challenge": 200,
                           "mmlu_pro": 10, "ifeval": 50,
                           "gpqa_diamond_cot_zeroshot": 50,
                           "aime25": 30,
                           "humaneval_plus": 164, "mbpp_plus": 378}.get(t, 50)
                ti = spec["tier"]
                s_item = LL_S_PER_ITEM.get(ti, 1) if t in LL_TASKS \
                    else GEN_S_PER_ITEM.get(ti, 10)
                est += n_items * s_item / 3600
            est = min(est, a.max_hours)
            total_h += est
            print(f"{m:<26}{spec['gpus']:>4}{spec['tier']:>5}  "
                  f"{len(tasks):>5}  {est:6.2f}")
        print(f"\nEstimated total GPU-hours: {total_h:.1f} "
              f"(+ ~{queue_wait_h:.0f}h PBS queue wait serialized)")
        sys.exit(0)

    out_dir = REPO / "docs" / "benchmarks" / "sweep-results"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"started": datetime.datetime.now().isoformat(), "models": {},
              "skipped": []}
    running_models = {m for m, _ in ordered}
    _warn_unmatched_concurrency_map(running_models, a.concurrency_map)
    for m, spec in ordered:
        tasks = [t for t in tasks_for(spec) if not allowed or t in allowed]
        mstate = state.setdefault("models", {}).setdefault(m, {"tasks": {}})
        if a.only_missing and mstate.get("done"):
            print(f"  {m}: already complete — skip")
            report["models"][m] = mstate
            continue
        print(f"\n=== {m} (tier {spec['tier']}, {spec['gpus']} GPU, "
              f"{len(tasks)} tasks) ===")
        if not spec["text"]:
            continue
        # Resolve concurrency ONCE per model (flag -> map -> TOML), not per task.
        conc = _resolve_concurrency(m, spec, a.concurrency, a.concurrency_map)
        if conc != 1:
            print(f"    (num_concurrent={conc})")
        for task in tasks:
            if not a.force and mstate["tasks"].get(task, {}).get("status") == "ok":
                print(f"    {task}: previously done — skip")
                continue
            print(f"    {task}: running...")
            res = run_task(m, task, spec, out_dir, timeout_s=int(a.max_hours * 3600),
                           concurrency=conc,
                           limit=_resolve_limit(task, a.limit, a.limit_map))
            tt = datetime.datetime.now().isoformat()
            mstate["tasks"][task] = {**res, "ts": tt}
            save_state(state, running_models)
            print(f"    {task}: {res['status']} ({res['seconds']:.0f}s)")
            if res["status"] == "fail":
                print(f"      tail: {res['tail'][-200:]}")
        mstate["done"] = all(mstate["tasks"].get(t, {}).get("status") == "ok"
                             for t in tasks) if tasks else True
        save_state(state, running_models)
        report["models"][m] = mstate

    report["finished"] = datetime.datetime.now().isoformat()
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nFleet report: {REPORT}")


if __name__ == "__main__":
    main()