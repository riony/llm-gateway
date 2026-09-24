#!/usr/bin/env bash
# Tier 1 benchmark runner — standardized benchmarks against gateway-served models.
#
# Usage:
#   ./run_lm_eval.sh <model> <task> [--limit N] [--num_fewshot N]
#
# Examples:
#   ./run_lm_eval.sh glm-5.2 gsm8k --num_fewshot 8 --limit 200
#   ./run_lm_eval.sh glm-5.2 hellaswag --num_fewshot 0
#   ./run_lm_eval.sh kimi-k3 ifeval --limit 100
#
# Results: docs/benchmarks/<date>-<model>-<task>_<timestamp>.json
#
# ---------------------------------------------------------------------------
# TIER 0 GATE (2026-08-05)
# Refuses to benchmark a model whose smoke test fails. On 2026-08-04 qwen3.6
# was benchmarked while its worker (job 35685, 307h old) was running WITHOUT
# reasoning_parser/tool_call_parser — smoke.py had already flagged it. The
# resulting GSM8K 0% / IFEval 20% were then mis-explained as "format mismatch"
# and "not instruction-tuned", when the real cause was the thinking block
# landing in `content` and eating the generation budget. Numbers from a
# misconfigured deployment are worse than no numbers: they get published.
# Override with SKIP_SMOKE=1 only when you know why you are doing it.
#
# TOKEN BUDGET
# max_gen_toks defaults to 16384, not 4096. Reasoning models spend most of the
# budget thinking before emitting an answer; the 2026-08-08 probe proved 4096 is
# still too low — a hard GPQA question consumed all 4096 tokens on reasoning and
# emitted 0 chars of answer (finish_reason=length, empty content), scored wrong
# regardless of correctness. The earlier 1024→4096 jump (GLM HumanEval+ 43%→85%)
# taught this lesson; 4096→16384 applies it to frontier reasoning models.
#
# STOP-SEQUENCE COLLISION WITH REASONING MODELS  (2026-08-05)
# Stop strings are applied to the RAW token stream, which includes the thinking
# block — so a stop token that occurs naturally inside reasoning kills the
# generation before any answer exists. gsm8k's until list contains "Question:",
# and qwen3.6 opens its reasoning with:
#     "Here's a thinking process: 1. **Analyze User Input:** - Question: ..."
# It therefore stopped after 21 tokens with content='' and scored 0.00, while
# GLM (whose reasoning does not emit that token) scored 0.86 on the identical
# task config. Overriding the stops fixed it outright:
#     --gen_kwargs 'until=[]'      0.00 -> 0.96
# If a reasoning model scores ~0 on a generative task, CHECK THIS FIRST: inspect
# finish_reason and completion_tokens (21 tokens = stop collision, not model
# failure) before concluding anything about the model or the deployment.
# ---------------------------------------------------------------------------

set -euo pipefail

MODEL="${1:?Usage: $0 <model> <task> [options]}"
TASK="${2:?Usage: $0 <model> <task> [options]}"
shift 2

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GATEWAY="${LLM_GATEWAY_URL:-https://<gateway-host>:8443/v1}"
RESULTS_DIR="${REPO}/docs/benchmarks"
LM_EVAL="${LM_EVAL_BIN:-<workstation-home>/.venvs/lm_eval/bin/python} -m lm_eval"
MAX_GEN_TOKS="${MAX_GEN_TOKS:-16384}"

# Credential: env first, then the an internal agent client config. NEVER hardcode — the
# previously hardcoded token was revoked in a 2026-08-04 rotation and every
# caller that had baked it in started returning 401.
# Each candidate is VALIDATED against /v1/models, not just taken in order: a
# long-lived shell keeps exporting the LLMGW_TOKEN it had at login, so after
# a rotation the env var holds a revoked token while the config holds the live
# one (observed 2026-08-05).
_pick_token() {
    local cand src
    for src in "OPENAI_API_KEY" "LLMGW_TOKEN" "config"; do
        case "$src" in
            OPENAI_API_KEY) cand="${OPENAI_API_KEY:-}" ;;
            LLMGW_TOKEN) cand="${LLMGW_TOKEN:-}" ;;
            config) cand=$(grep -oE 'lgw_[A-Za-z0-9_-]+' "${HOME}/.config/llm-gateway/client.yaml" 2>/dev/null | head -1) ;;
        esac
        [ -n "$cand" ] || continue
        if [ "$(curl -s -m 15 -o /dev/null -w '%{http_code}' "${GATEWAY}/models" \
                 -H "Authorization: Bearer ${cand}")" = "200" ]; then
            echo "$cand"; return 0
        fi
        echo "  token from ${src} rejected by gateway — trying next" >&2
    done
    return 1
}
OPENAI_API_KEY="$(_pick_token)" || { echo "ERROR: no working gateway token" >&2; exit 2; }
export OPENAI_API_KEY

# Isolate from the an internal agent venv (its deps shadow lm-eval's tokenizers).
export PYTHONNOUSERSITE=1
export PYTHONPATH=""

mkdir -p "$RESULTS_DIR"
DATE=$(date +%Y-%m-%d)
OUTFILE="$RESULTS_DIR/${DATE}-${MODEL}-${TASK}.json"

# ---------------------------------------------------------------- Tier 0 gate
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
    echo "=== Tier 0 gate: $MODEL ==="
    SMOKE_JSON="$(mktemp)"
    trap 'rm -f "$SMOKE_JSON"' EXIT
    # Warm-only: never --boot. Benchmarking must run against an already-running
    # worker (one PBS job at a time), so a cold model is an operator decision.
    if ! python3 "${REPO}/scripts/eval/smoke.py" --model "$MODEL" --json "$SMOKE_JSON" >/dev/null 2>&1; then
        :   # non-zero also means "checks failed"; inspect the JSON below
    fi
    GATE=$(python3 - "$SMOKE_JSON" "$MODEL" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"ERROR|could not read smoke output: {e}"); raise SystemExit
if sys.argv[2] in (d.get("skipped_cold") or []):
    print("COLD|no ready worker — boot it first (one PBS job at a time), then re-run")
    raise SystemExit
res = [r for r in d.get("results", []) if r["model"] == sys.argv[2]]
if not res:
    print("ERROR|smoke produced no result for this model"); raise SystemExit
checks = res[0]["checks"]
# Hard-gate checks: these MUST pass — failure means the deployment is broken.
hard_gates = ["registry", "config_consistency", "chat", "completions", "tool_call", "reasoning"]
# Soft checks: reported but don't block. determinism can fail under fp8 KV
# (known trade-off: 2× pool vs bit-exact reproducibility). language_purity
# is informational until CJK threshold is exceeded.
soft = ["determinism", "language_purity"]
bad = [k for k in hard_gates if k in checks and checks[k]["ok"] is False]
warned = [k for k in soft if k in checks and checks[k]["ok"] is False]
if bad:
    print("FAIL|" + ",".join(bad))
elif warned:
    print("PASS|" + ",".join(warned) + " failed (soft — see smoke output)")
else:
    print("PASS|all checks green")
PY
)
    STATUS="${GATE%%|*}"; DETAIL="${GATE#*|}"
    echo "  $STATUS: $DETAIL"
    if [ "$STATUS" != "PASS" ]; then
        echo "" >&2
        echo "ABORT: Tier 0 must pass before Tier 1." >&2
        echo "  Benchmarking a misconfigured deployment produces numbers that look" >&2
        echo "  like model quality but are really config faults (see header)." >&2
        echo "  Fix the failing checks, or set SKIP_SMOKE=1 if you know why." >&2
        exit 3
    fi
    echo
fi

# ------------------------------------------------------------- task wiring
# Loglikelihood tasks score with /v1/completions + logprobs and need a local
# tokenizer; generative tasks use /v1/chat/completions.
LL_TASKS="hellaswag arc_challenge arc_easy piqa winogrande openbookqa truthfulqa_mc2 gpqa_diamond_zeroshot"
GEN_TASKS="gsm8k mmlu_pro gpqa_diamond_cot_zeroshot ifeval"

# is_loglikelihood <task> — pattern match, not just the exact list above.
# All 57 mmlu_* subject tasks score by loglikelihood, but mmlu_pro is
# generative (CoT). Routing an LL task to /v1/chat/completions fails with
# "Loglikelihood is not supported for chat completions", which reads like a
# gateway limitation but is really a routing bug here.
is_loglikelihood() {
    case "$1" in
        mmlu_pro*)          return 1 ;;   # generative despite the mmlu prefix
        gpqa_diamond_cot*)  return 1 ;;   # generative CoT reasoning
        mmlu*)              return 0 ;;
    esac
    echo "$LL_TASKS" | grep -qw "$1"
}

# Tokenizer resolution (review-rev2, 2026-08-11):
# 1. Explicit override first — models where the TOML hf_repo is a quantised
#    repo that ships no tokenizer, or where the base repo is the right choice.
# 2. Otherwise read hf_repo from the model's TOML (37/42 carry it).
# 3. Otherwise fall back to a manual mapping; NEVER rewrite org by regex
#    (sgl-project→deepseek-ai was fragile and mis-targeted).
get_tokenizer() {
    case "$1" in
        glm-5.2)   echo "zai-org/GLM-5.2" ; return ;;
        kimi-k3)                echo "moonshotai/Kimi-K3" ; return ;;
        deepseek-v4-flash-0731) echo "deepseek-ai/DeepSeek-V4-Flash-0731" ; return ;;
        deepseek-v4-pro)        echo "deepseek-ai/DeepSeek-V4-Pro" ; return ;;
        qwen3.6-35b-a3b-fp8)    echo "Qwen/Qwen3.6-35B-A3B" ; return ;;
        gemma-3-27b-fp8)        echo "google/gemma-3-27b-it" ; return ;;  # RedHatAI FP8 repo ships none
    esac
    # TOML lookup: [model].hf_repo
    local tf="$REPO/models/${1}.toml" repo
    [ -f "$tf" ] || { echo ""; return; }
    repo=$(sed -n 's/^hf_repo[[:space:]]*=[[:space:]]*"\([^"]*\)"/\1/p' "$tf" | head -1)
    [ -n "$repo" ] || echo "" 
    echo "$repo"
}

if is_loglikelihood "$TASK"; then
    MODEL_TYPE="local-completions"
    BASE_URL="${GATEWAY}/completions"
    TOKENIZER=$(get_tokenizer "$MODEL")
    if [ -z "$TOKENIZER" ]; then
        echo "ERROR: '$TASK' is a loglikelihood task but no tokenizer is mapped for '$MODEL'." >&2
        echo "       Add it to get_tokenizer(); without the exact tokenizer the" >&2
        echo "       loglikelihood offsets are wrong and the score is meaningless." >&2
        exit 2
    fi
    EXTRA_ARGS=",tokenizer=${TOKENIZER}"
    # Some tokenizers ship custom Python that transformers refuses to run
    # unless explicitly trusted (Kimi K3 uses tokenization_kimi.py; without it:
    # "The repository ... contains custom code which must be executed").
    # Opt-in PER MODEL rather than blanket-on: this executes code downloaded
    # from the HF repo, so it should be a deliberate choice per checkpoint.
    case "$MODEL" in
        kimi-k3|deepseek-v4-*)
            EXTRA_ARGS="${EXTRA_ARGS},trust_remote_code=True"
            echo "  (trust_remote_code=True — ${MODEL}'s tokenizer ships custom code)" ;;
    esac
else
    MODEL_TYPE="local-chat-completions"
    BASE_URL="${GATEWAY}/chat/completions"
    EXTRA_ARGS=",max_gen_toks=${MAX_GEN_TOKS}"
fi

echo "=== Tier 1 Benchmark ==="
echo "  Model:      $MODEL"
echo "  Task:       $TASK"
echo "  Model type: $MODEL_TYPE"
echo "  Endpoint:   $BASE_URL"
echo "  max_gen_toks: ${MAX_GEN_TOKS}$( [ "$MODEL_TYPE" = local-completions ] && echo ' (n/a — loglikelihood)')"
echo "  Output:     $OUTFILE"
echo

# Capture deployment provenance BEFORE the run, so the numbers are attributable
# to a specific worker + parser configuration. Without this a result file cannot
# be distinguished from one produced by a stale, misconfigured worker.
PROV="$(python3 - "$GATEWAY" "$OPENAI_API_KEY" "$MODEL" "$REPO" <<'PY'
import json, ssl, sys, urllib.request, glob, os
gw, tok, model, repo = sys.argv[1:5]
prov = {"model": model, "gateway": gw}
try:
    # DO NOT change this to "/v1/workers". `gw` is $GATEWAY, which ALREADY ends
    # in /v1 (line 53), so appending "/workers" yields …:8443/v1/workers -> 200.
    # Appending "/v1/workers" yields …:8443/v1/v1/workers -> 404, which silently
    # turns every provenance block into {"worker_error": ...}.
    # This was flipped to the broken form on 2026-08-08 by a check that probed
    # the bare host (…:8443, no /v1) — where /v1/workers IS correct — and then
    # asserted the same literal against a base that already contains /v1.
    # Verify by behaviour, not by string match:
    #   curl "$GATEWAY/workers"     -> 200
    #   curl "$GATEWAY/v1/workers"  -> 404
    req = urllib.request.Request(gw.rstrip("/") + "/workers", headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(req, timeout=20, context=ssl.create_default_context()) as r:
        for w in json.load(r).get("workers", []):
            if w.get("served_model_name") == model:
                prov["worker"] = {k: w.get(k) for k in ("jobid", "host", "state", "started_at")}
except Exception as e:
    prov["worker_error"] = str(e)
try:
    import tomllib
    for f in glob.glob(os.path.join(repo, "models", "*.toml")):
        d = tomllib.load(open(f, "rb"))
        served = (d.get("gateway", {}) or {}).get("served_model_name") or (d.get("model", {}) or {}).get("name")
        if served == model:
            ba = d.get("backend_args", {}) or {}
            prov["config"] = {k: ba.get(k) for k in
                              ("reasoning_parser", "tool_call_parser", "kv_cache_dtype",
                               "max_model_len", "custom_args")}
            prov["toml"] = os.path.basename(f)
            break
except Exception as e:
    prov["config_error"] = str(e)
print(json.dumps(prov))
PY
)"
echo "  Provenance: $(echo "$PROV" | python3 -c 'import sys,json;d=json.load(sys.stdin);w=d.get("worker",{});c=d.get("config",{});print(f"job={w.get(\"jobid\")} host={w.get(\"host\")} reasoning={c.get(\"reasoning_parser\")} tool={c.get(\"tool_call_parser\")}")' 2>/dev/null || echo unavailable)"
echo

set +e
eval "$LM_EVAL" \
    --model "$MODEL_TYPE" \
    --model_args "model=${MODEL},base_url=${BASE_URL},num_concurrent=1,max_retries=3,timeout=1800${EXTRA_ARGS}" \
    --tasks "$TASK" \
    --batch_size 1 \
    --output_path "$OUTFILE" \
    $(echo "$GEN_TASKS" | grep -qw "$TASK" && echo "--apply_chat_template") \
    "$@"
RC=$?
set -e

# Inject provenance into whichever file lm-eval just wrote (it appends its own
# timestamp to --output_path, so resolve the newest match).
NEWEST=$(ls -t "${RESULTS_DIR}/${DATE}-${MODEL}-${TASK}"*.json 2>/dev/null | head -1)
if [ -n "$NEWEST" ]; then
    python3 - "$NEWEST" "$PROV" <<'PY'
import json, sys
path, prov = sys.argv[1], json.loads(sys.argv[2])
d = json.load(open(path))
d["deployment_provenance"] = prov
json.dump(d, open(path, "w"), indent=2)
print(f"  provenance written to {path.rsplit('/',1)[-1]}")
PY
fi
exit $RC
