# Nemotron-3-Ultra 550B BF16 — Tier-0 baseline (2026-08-22)

2-node TP16 (16×H200). First successful BF16 boot after the DP-attention fix.

## Deployment unblocked (root-cause, not a rebuild)

The BF16 2-node boot was blocked by a `MambaMixer2` TP assertion — but **the
container was never the problem.** Both the day-0 dev SIF
(`sglang_dev-nemotron3-5-lightning.sif`, `0.0.0.dev1+gd59c1ddf7`) and `sglang_v0517.sif`
already carry the DP-attention path (`MambaMixer2` keys off `get_parallel().
attn_tp_size` when `is_dp_attention_enabled()`, mamba.py:230-231). The fix was a
missing flag:

```
--dp-size 2 --enable-dp-attention   # -> attn_tp_size = 16/2 = 8, so n_groups=8 % 8 == 0
```

Prior failed boots (50980 argparse, 50995 stale head TOML, 51013 Mamba assert)
all stemmed from either the `flash_attention_3`→`fa3` rename or the missing DP
flags. Weights (1.1 TB BF16) verified present before boot. Served shape matches
the NVIDIA/SGLang cookbook: BF16 = 16×H200 = `--tp 16 --dp-size 2`.

## Boot

- Job 51172.PBS_SERVER, 2×8 H200, `avail mem=138.71 GB/GPU` (≈68.75 GB weights/GPU).
- All 16 ranks init as `DP0 TP0..TP7` (proves DP attention active) — ~47s ring.
- No assertion, clean weight load + CUDA-graph capture.

## Tier-0 (smoke.py, warm) — PASS 1/1

| Check | Result |
|---|---|
| registry | PASS (listed in /v1/models) |
| chat | PASS (HTTP 200) |
| completions | PASS (logprobs) |
| determinism | PASS (identical runs) |
| tool_call | PASS (city=Singapore) |
| reasoning | PASS (reasoning_content split) |
| language_purity | PASS (0% CJK @ 4K & 32K) |
| config_consistency | SKIP (client doesn't advertise) |
| multimodal_args | SKIP (text-only) |

This is the regression baseline for the eventual LoRA/retraining substrate (BF16
is the ONLY shape that accepts a LoRA adapter — see references/nemotron.md
RETRAINING PATH). Tier-1 lm-eval scores to be captured on a separate boot.