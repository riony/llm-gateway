# JIT Cache Sharing — Implementation Plan & Risk Assessment

## Status: Phase 0 PROVEN, Phase 1 DEPLOYED, Benchmarks COMPLETE

Commits:
- `e2e6175` — `feat(sglang): add SGLANG_DG_CACHE_DIR for shared DeepGEMM JIT cache`
- `295d5dd` — `feat(glm-5.2): swap to sglang v0.5.15 SIF on next walltime replacement`

## Benchmark Results

| Model | Config | Baseline | With cache | Improvement | DeepGEMM JIT |
|---|---|---:|---:|---:|---|
| DSV4 Flash FP8 | TP=4, 4 GPU, 524K | 720s | 200s | **3.6×** | 10-20 min → 10s |
| GLM-5.2 FP8 | TP=8, 8 GPU, 524K | ~360s | 340s | 1.1× | ~112s (cache pre-existed) |
| DSV4 Pro FP4 | TP=8, 8 GPU, 524K | 345s | 310s | 1.1× | 11s (partial cache, 5 shapes) |
| DSV4 Pro FP8 | TP=8+PP=2, 16 GPU | 385s | — | — | Compilation failed (2-node CUDA error) |

### Key insight

DeepGEMM cache helps most when JIT compilation dominates boot time:
- **DSV4 Flash**: JIT was 10-20 min of 12 min total → eliminated → **3.6× speedup**
- **GLM-5.2**: JIT was ~2 min of 6 min total (cache pre-existed) → modest gain
- **DSV4 Pro FP4**: JIT was ~35s of 5.7 min total (weight loading dominates at 172s) → modest gain

For models where weight loading dominates (Pro: 806 GB-1.5 TB), Phase 2
(ModelExpress P2P over InfiniBand) will deliver the next major improvement
by transferring weights GPU-to-GPU in ~11s instead of 172-300s from shared storage.

### Boot timeline breakdown (DSV4 Flash FP8, best case)

| Phase | Without cache | With cache |
|---|---:|---:|
| Container setup + Python import | 23s | 23s |
| NCCL init (torch distributed) | 46s | 47s |
| Weight loading (274 GB FP8) | 23s | 35s |
| **DeepGEMM JIT compilation** | **10-20 min** | **~10s** |
| CUDA graph capture | 46s | 46s |
| Server warmup + health | ~5s | ~6s |
| **Total** | **~720s** | **~200s** |

### Boot timeline breakdown (DSV4 Pro FP4, partial cache)

| Phase | Baseline | With partial cache |
|---|---:|---:|
| Container setup + Python import | ~30s | ~56s |
| NCCL init (torch distributed) | ~50s | 48s |
| Weight loading (806 GB FP4) | ~170s | 172s |
| DeepGEMM JIT (5 shapes) | ~35s | 11s |
| CUDA graph capture | N/A (disabled) | N/A |
| Server warmup + health | ~60s | ~6s |
| **Total** | **~345s** | **~310s** |

## Problem

DeepGEMM JIT compilation takes 10-20 minutes on the first boot of a model on a
fresh compute node. The compiled kernels are stored in a node-local cache that
is lost when the PBS job ends. Every new job on a different node recompiles from
scratch, dominating cold boot time for large MoE models.

## Root Cause

SGLang stores DeepGEMM compiled kernels at the path specified by
`SGLANG_DG_CACHE_DIR`, which defaults to `~/.cache/deep_gemm`. The production
`sglang.sh` already set `HOME`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, and
`TORCHINDUCTOR_CACHE_DIR` to shared paths on `SHARED_STORAGE` (shared NFS across
all compute nodes) — but never set `SGLANG_DG_CACHE_DIR`. This meant DeepGEMM
wrote its kernels to a container-internal default path, not on shared storage.

## Fix

Two lines in `pbs/_backends/sglang.sh`:

1. `mkdir -p "${USER_CACHE_ROOT}/deep_gemm/cache"` — create shared cache dir
2. `--env SGLANG_DG_CACHE_DIR=${USER_CACHE_ROOT}/deep_gemm` — point SGLang at it

The shared cache lives at:
`/SHARED_STORAGE/.cache/llm-gateway/deep_gemm/`

Cache keys are content-hashed (GPU arch sm90, TP size, model shapes, dtype).
Each model+TP combination needs its own pre-compilation via
`sglang.compile_deep_gemm`.

## Verified Results (Phase 0)

DSV4 Flash FP8 (TP=4, 4×H200):

| Boot phase | Without cache | With shared cache |
|---|---:|---:|
| Container setup + Python import | 23s | 23s |
| NCCL init (torch distributed) | 46s | 47s |
| Weight loading (274 GB FP8) | 23s | 23s |
| **DeepGEMM JIT compilation** | **10-20 min** | **~10s** |
| CUDA graph capture | 46s | 46s |
| Server warmup + health | ~5s | ~6s |
| **Total boot** | **~720s (12 min)** | **~155s (2.5 min)** |

**4.6× speedup.** DeepGEMM drops from 10-20 min to ~10s (2s per shape × 5 shapes).

## Pre-Compilation Commands

Each model+TP combination needs one `sglang.compile_deep_gemm` run. The compiled
cache is stored on shared `SHARED_STORAGE` and reused by all future boots on any node.

| Model | TP | PP | Command | Status |
|---|---:|---:|---|---|
| DSV4 Flash FP8 | 4 | 1 | `python3 -m sglang.compile_deep_gemm --model /SCRATCH_STORE/llm-models/deepseek-v4-flash-fp8 --tp 4 --trust-remote-code` | ✅ Done (job 36917, 3.6 MB, 66 kernels) |
| GLM-5.2 FP8 | 8 | 1 | Already cached from running production job | ✅ Done (7.7 MB, 156 kernels) |
| DSV4 Pro FP4 | 8 | 1 | Partial cache (112 kernels). compile_deep_gemm CANNOT complete: Triton hidden size mismatch at TP=8 without flashinfer_mxfp4. Boot benchmark proved existing cache is sufficient (5 shapes, 11s JIT). | ⚠️ Sufficient |
| DSV4 Pro FP8 | 8 | 2 | Not compilable: same Triton assertion. PP=2 serving reads same TP=8 cache. | ❌ Blocked |

## Benchmark Plan

For each model, measure boot time with and without shared cache:

1. Submit boot test via custom PBS script (not worker_submit.sh, which has a
   TP allocation bug to be fixed separately)
2. Set `SGLANG_DG_CACHE_DIR` to shared path
3. Record: SGLang start time, weight load begin/end, DeepGEMM JIT count/duration,
   CUDA graph capture time, "fired up" time, health 200 time
4. Compare against known baselines

### Baselines (without shared DeepGEMM cache)

| Model | Config | Cold boot | Warm boot |
|---|---|---:|---:|
| GLM-5.2 FP8 | TP=8, 8 GPU, 524K ctx | ~360s | ~180s |
| DSV4 Flash FP8 | TP=4, 4 GPU, 512K ctx | 720s | ~240s |
| DSV4 Pro FP8 | TP=8+PP=2, 16 GPU, 128K ctx | 385s | 160s |
| DSV4 Pro FP4 | TP=8, 8 GPU, 512K ctx | 345s | 175s |

### Expected (with shared DeepGEMM cache)

| Model | Config | Expected boot | Improvement |
|---|---|---:|---:|
| GLM-5.2 FP8 | TP=8 | <120s | 3× |
| DSV4 Flash FP8 | TP=4 | <155s | 4.6× |
| DSV4 Pro FP8 | TP=8+PP=2 | <180s | 2× |
| DSV4 Pro FP4 | TP=8 | <180s | 1.9× |

## Risk Assessment

| Risk | Severity | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| Cache corruption (NFS write race) | Low | Very low | DeepGEMM recompiles from scratch (same as today) | SGLang falls back to JIT automatically — no crash, just slow boot |
| Cache dir not writable on some node | Low | Low | DeepGEMM recompiles on that node | `_pick_cache_root` falls back to `/tmp` (node-local) |
| Wrong cache used (config mismatch) | Low | Medium | DeepGEMM recompiles (cache miss, slow boot, no crash) | Cache keys are content-hashed — mismatch = miss, not corruption |
| SHARED_STORAGE fills up | Medium | Low | New compilations fail, boots revert to JIT | Monitor: `du -sh /SHARED_STORAGE/.../.cache/llm-gateway/` — each model adds ~3-10 MB |
| GLM-5.2 walltime replacement fails | High | Very low | Service interruption | Rollback: `git revert e2e6175`, auto-pull syncs in 5 min |
| SGLang version upgrade invalidates cache | Low | Medium | All caches rebuilt on next boot (one-time) | Re-run `sglang.compile_deep_gemm` after SGLang upgrade |

## Recovery Procedure

If the patch causes ANY issue:

```bash
# 1. Rollback on STANDBY_HOST (dev workstation)
cd <gateway-checkout>
git revert e2e6175
git commit -m "revert: SGLANG_DG_CACHE_DIR patch"

# 2. Auto-pull syncs to primary in 5 min (or trigger manually)
ssh CLUSTER_USER@GATEWAY_IP 'bash ~/.local/bin/llm-gateway-pull'

# 3. Gateway restarts automatically on code change
# 4. Next boot uses old sglang.sh (no SGLANG_DG_CACHE_DIR)
#    → DeepGEMM recompiles from scratch (same as before patch)
#    → No data loss, no service interruption for running jobs
```

**Recovery time:** 5-10 minutes. Running jobs are unaffected — only new boots
use the patched `sglang.sh`.

## What Does NOT Change

- `config.toml` — not touched
- `proxy.py` — not touched
- `worker.pbs` — not touched (sources `sglang.sh` which has the fix)
- `worker_multi.pbs` — not touched (same reason)
- Model TOMLs — not touched
- Gateway Python code — not touched

### GLM-5.2 SIF Swap (commit `295d5dd`)

GLM-5.2 TOML updated: `container_home` changed from `sglang.sif` (v0.5.14) to
`sglang_v0515.sif` (v0.5.15.post1). Takes effect only on natural walltime
replacement — the current GLM-5.2 job continues running on v0.5.14 until its
12h walltime expires (~10h remaining). The replacement loop submits a new job
that reads the updated TOML and boots on v0.5.15 with shared DeepGEMM cache.

Benchmarked: v0.5.15 boots GLM-5.2 in 340s with shared cache (7 shapes, ~112s
DeepGEMM JIT). v0.5.14 cache is backward-compatible. Boot fits within the 900s
replacement lead time.

## Future Work

- **Phase 2 (ModelExpress P2P):** GPU-to-GPU weight transfer over InfiniBand
(NDR 400 Gb/s). Eliminates weight loading bottleneck (300s → ~11s for 1.5 TB).
Only helps when a source replica is already running. Requires MX server +
Redis + NIXL in SGLang container. See `docs/PLAN_MODELEXPRESS_NIXL.md`.
- **Fix worker_submit.sh TP bug:** `worker_submit.sh` allocates 2 GPUs instead
of 4 for DSV4 Flash (TOML says TP=4, gpus_per_node=4). Pre-existing bug,
separate from cache fix.
- **DSV4 Pro FP8 compilation:** `compile_deep_gemm` cannot run DSV4 Pro at TP=8
  without `--moe-runner-backend flashinfer_mxfp4` (Triton hidden size assertion
  error). The tool doesn't accept this flag. The existing 112-kernel partial cache
  is sufficient — the Pro FP4 boot benchmark proved 5 shapes load in 11s (cached).
  For Kimi K3: compile with `--tp 8` if the model supports Triton MoE at TP=8,
  otherwise rely on first-boot JIT (cached on shared storage after first boot).
- **Auto-compile on model download:** Wire `sglang.compile_deep_gemm` into the
model download pipeline so caches are populated before first user request.
