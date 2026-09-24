# Reasoning-model benchmark findings (2026-08-23)

## The extraction bug was one of three — only one glm-specific

`aime25`/`humaneval_plus`/`mbpp_plus` all scored ~0.0 for GLM-5.2 on 2026-08-22.
Root cause split into three distinct bugs:

| bug | scope | cause |
|-----|-------|-------|
| `aime25 = 0.0` | **glm only** | GLM45 parser emits `**70**` / `$$…$$`; built-in extractor keys on `\boxed{}` |
| `mbpp_plus = 0.0265` | **glm only** | GLM45 emits bare code + `[DONE]`; `code_eval` gets a syntax error |
| `humaneval_plus = 0.0` | **all models** | `create_test` filter broken fleet-wide — separate, uninvestigated |

Fix: durable local task overrides at `scripts/eval/tasks/` (`aime25_robust.*`,
`mbpp_plus_robust.*`), wired into `sweep.py` via `_task_arg()` +
`_validate_robust_overrides()`. Extractor rule order is most-specific-first
(explicit "answer is X" precedes a generic last "= N"); the bare last-number
fallback is gated to short responses to avoid silent false-positives.

## The deeper finding: aime25@16384 measures conciseness, not capability

Re-scoring revealed the models do not diverge on the problems they *finish*:

| model | finished | correct | accuracy on finished | truncation |
|-------|----------|---------|----------------------|------------|
| deepseek-v4-flash-0731 | 24/30 | 23 | **95.8%** | 20% |
| glm-5.2 | 17/30 | 16 | **94.1%** | 43% |

The apparent 0.7667-vs-0.5333 gap is almost entirely a **truncation-rate**
difference, driven by `max_gen_toks=16384` + `reasoning_effort=max`. Flash's
0.7667 is equally budget-limited. **Neither number is a capability reading**;
both should be quoted as "0.7667 with 20% truncation" / "0.5333 with 43%
truncation" until the budget test lands.

## Budget test result (aime25@32768, 2026-08-23) — supersedes the above

`max_gen_toks` 16384→32768, both models, same conc=4, re-scored with the robust
extractor on saved samples. Truncation = extractor-empty response.

| model | @16384 trunc | @32768 trunc | rel. drop | accuracy on finished |
|-------|-------------|-------------|-----------|----------------------|
| flash | 20.0% (6/30) | 13.3% (4/30) | −33% | 100% (26/26) |
| glm   | 43.3% (13/30) | 16.7% (5/30) | −61% | 100% (25/25) |

**Verdict: budget is the dominant lever for glm, partial for flash; verbosity is
only the tail.**
- glm crosses the −50% threshold decisively → **budget-limited**. This supersedes
  the 08-09 runbook's "raising budget is the wrong lever" (that was GPQA CoT, a
  different task).
- flash drops 20→13% → **partial** (misses −50%), so a residual ~13% is non-budget.
- The residual ~13–17% is the **bimodal tail**: the hardest items consume the ENTIRE
  32768 and emit nothing (the 08-09 bimodal pattern, relocated to a higher ceiling).
  `reasoning_effort` max→high is the lever for that tail, not more budget.
- Accuracy on finished is 100% for both → the capability gap was never real; it was
  always truncation.

aime25 final numbers are re-stamped at **32768**, not 16384 (16384 understated both
models via truncation). mmlu_pro stays at 16384 (MC CoT is orthogonal to this).

## Corrected plan (remaining steps)

1. ✅ `max_gen_toks=32768` fleet test — DONE (this section). No aime25 number is
   quoted as capability; all are stamped with the extractor + budget.
2. Fleet re-run of aime25 + mbpp under the robust extractor, stamped
   non-comparable to prior runs and to published figures.
3. mmlu_pro subsampled to ~2,000 (stratified `--limit 0.166`), at 16384.
4. `humaneval_plus`/`mbpp_plus` HTTP 500 on pro-0813 + gemma-3-1b (now known to be
   a gateway 500, not a fleet-wide `create_test` bug — narrowed) and the
   `reasoning_parser` change + Kimi prefill pivot (both `models/` changes) remain
   parked.