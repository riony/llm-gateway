#!/usr/bin/env bash
# kimi_boot.sh — single-boot sweep of kimi-k3's 7 outstanding tasks.
#
# Sequence (cheapest first, canary gate, mmlu_pro LAST):
#   [1] arc_challenge            — canary: proves the trust_remote_code fix in
#                                   ~5 min instead of discovering it 8h in.
#   [2] ifeval, gpqa, humaneval, mbpp   — mid-length @16384 (default)
#   [3] aime25                   — @32768 (budget-test re-stamp)
#   [4] mmlu_pro@2004            — @32768 (fleet decision), ~5-6h
#
# One worker boot: each leg hits the gateway back-to-back, so the gateway-admin
# idle_timeout=60 never elapses and the 22-min boot is paid once.
# Each leg gets its own --max-hours (per-task subprocess timeout).
set -u
cd "$(dirname "$0")/../.."      # repo root
MODEL=kimi-k3
CONC=8
LOG=docs/benchmarks/sweep-logs
STATE=docs/benchmarks/sweep-state.json
GK32768=( --gen-kwargs 'until=[],max_gen_toks=32768,reasoning_effort=max' )

canary_ok() {
  python3 -c "import json,sys; d=json.load(open('$STATE')); t=d['models']['$MODEL']['tasks'].get('arc_challenge',{}); sys.exit(0 if t.get('status')=='ok' else 1)"
}

echo "=== [1/4] arc_challenge canary (trust_remote_code check) ==="
python3 scripts/eval/sweep.py --models "$MODEL" --limit-tasks arc_challenge \
  --concurrency "$CONC" --max-hours 2 2>&1 | tee "$LOG/kimi_arc_canary.log"
if ! canary_ok; then
  echo "FATAL: arc_challenge canary FAILED — tokenizer fix did not hold. Aborting kimi boot."
  exit 1
fi
echo "canary OK — trust_remote_code verified, continuing"

echo "=== [2/4] mid-length @16384: ifeval, gpqa, humaneval_plus, mbpp_plus ==="
python3 scripts/eval/sweep.py --models "$MODEL" \
  --limit-tasks ifeval,gpqa_diamond_cot_zeroshot,humaneval_plus,mbpp_plus \
  --concurrency "$CONC" --max-hours 6 2>&1 | tee "$LOG/kimi_mid16k.log"

echo "=== [3/4] aime25 @32768 ==="
python3 scripts/eval/sweep.py --models "$MODEL" --limit-tasks aime25 \
  "${GK32768[@]}" --concurrency "$CONC" --max-hours 3 2>&1 | tee "$LOG/kimi_aime25.log"

echo "=== [4/4] mmlu_pro@2004 @32768 (last) ==="
python3 scripts/eval/sweep.py --models "$MODEL" --limit-tasks mmlu_pro \
  --limit 0.166 "${GK32768[@]}" --concurrency "$CONC" --max-hours 9 2>&1 | tee "$LOG/kimi_mmlu_pro.log"

echo "=== kimi boot complete ==="