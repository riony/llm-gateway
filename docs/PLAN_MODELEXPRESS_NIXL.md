# ModelExpress + NIXL Cold Boot Optimization — Test Plan

## Background

NVIDIA's ModelExpress (MX) + NIXL enables GPU-to-GPU weight transfer over InfiniBand,
reducing DeepSeek V4 Pro cold start from 8 min to ~2 min. The the GPU cluster compute nodes have
ConnectX-7 InfiniBand (NDR, 400 Gb/sec) — matching NVIDIA's benchmark hardware.

Current cold boot times: DSV4 Pro FP8 385s (6.4 min), FP4 345s (5.7 min).
Dominant cost: DeepGEMM JIT compilation (10-20 min on fresh nodes) + weight loading from shared storage.

## Currently Running Jobs (must not disrupt)

| Job | Model | Nodes | GPUs | Purpose |
|-----|-------|-------|------|---------|
| 36893 | GLM-5.2 | 1 | 8×H200 | Production LLM gateway (primary) |
| 35685 | Qwen3.5 | 1 | 0 (CPU) | Long-running download/staging |

**Constraint: GLM-5.2 (36893) must stay running.** It uses 8 GPUs on one node.
Tests must use different nodes.

## Phase 0: JIT Cache Sharing via shared storage (Quick Win, No MX Needed)

**Goal:** Eliminate DeepGEMM JIT compilation on fresh nodes by pre-compiling and
storing caches on shared storage (shared filesystem).

**How:** SGLang's `sglang.compile_deep_gemm` pre-compiles DeepGEMM kernels for a
specific model+TP config. The compiled caches go to `SGLANG_DG_CACHE_DIR`,
`TRITON_CACHE_DIR`, and `FLASHINFER_WORKSPACE_BASE`. If these point to shared storage paths,
all nodes share the same compiled caches.

### Step 0.1: Pre-compile DSV4 Flash (smallest model, quick test)

```bash
# PBS job: 4×H200, 30 min walltime
# Set cache dirs to shared storage
export SGLANG_DG_CACHE_DIR=/SCRATCH_STORE/sglang_cache/deepseek-v4-flash/dg
export TRITON_CACHE_DIR=/SCRATCH_STORE/sglang_cache/deepseek-v4-flash/triton
export FLASHINFER_WORKSPACE_BASE=/SCRATCH_STORE/sglang_cache/deepseek-v4-flash/flashinfer

python3 -m sglang.compile_deep_gemm \
    --model-path /SCRATCH_STORE/llm-models/deepseek-v4-flash \
    --tp 4 --trust-remote-code --context-length 524288 \
    --kv-cache-dtype fp8_e4m3
```

### Step 0.2: Boot DSV4 Flash WITH shared storage cache (different node, same TP)

```bash
# PBS job: 4×H200, 15 min walltime
# Same cache dirs — should skip JIT compilation entirely
export SGLANG_DG_CACHE_DIR=/SCRATCH_STORE/sglang_cache/deepseek-v4-flash/dg
export TRITON_CACHE_DIR=/SCRATCH_STORE/sglang_cache/deepseek-v4-flash/triton
export FLASHINFER_WORKSPACE_BASE=/SCRATCH_STORE/sglang_cache/deepseek-v4-flash/flashinfer

python3 -m sglang.launch_server \
    --model-path /SCRATCH_STORE/llm-models/deepseek-v4-flash \
    --tp 4 --context-length 524288 --kv-cache-dtype fp8_e4m3 \
    --mem-fraction-static 0.90 --trust-remote-code
```

**Pass criteria:** Boot time drops from ~4 min to <2 min (no JIT compilation).

### Step 0.3: Repeat for DSV4 Pro FP8 (2-node, 16 GPUs)

```bash
# Pre-compile: 16×H200, 45 min walltime
export SGLANG_DG_CACHE_DIR=/SCRATCH_STORE/sglang_cache/deepseek-v4-pro-fp8/dg
export TRITON_CACHE_DIR=/SCRATCH_STORE/sglang_cache/deepseek-v4-pro-fp8/triton
export FLASHINFER_WORKSPACE_BASE=/SCRATCH_STORE/sglang_cache/deepseek-v4-pro-fp8/flashinfer

python3 -m sglang.compile_deep_gemm \
    --model-path /SCRATCH_STORE/llm-models/deepseek-v4-pro-fp8 \
    --tp 8 --pp-size 2 --nnodes 2 --trust-remote-code \
    --context-length 1048576 --kv-cache-dtype fp8_e4m3
```

**Pass criteria:** Boot drops from 385s to <120s on fresh nodes.

### Step 0.4: Repeat for DSV4 Pro FP4 (single-node, 8 GPUs)

```bash
export SGLANG_DG_CACHE_DIR=/SCRATCH_STORE/sglang_cache/deepseek-v4-pro/dg
export TRITON_CACHE_DIR=/SCRATCH_STORE/sglang_cache/deepseek-v4-pro/triton

python3 -m sglang.compile_deep_gemm \
    --model-path /SCRATCH_STORE/llm-models/deepseek-v4-pro \
    --tp 8 --moe-runner-backend flashinfer_mxfp4 \
    --trust-remote-code --context-length 524288 \
    --kv-cache-dtype fp8_e4m3 --disable-cuda-graph
```

## Phase 1: ModelExpress + NIXL P2P Weight Transfer

**Goal:** After JIT cache is solved, eliminate weight loading bottleneck by
transferring weights GPU-to-GPU over InfiniBand from a serving replica.

**Prerequisites:**
1. Phase 0 complete (JIT caches on shared storage)
2. Install Redis on head node (MX metadata backend)
3. Install ModelExpress Python package into SGLang SIF
4. NIXL already present in SGLang container ✅

### Step 1.1: Install Redis on head node

```bash
# On head node (HEAD_NODE_IP)
yum install redis -y  # or build from source
systemctl start redis
# Verify: redis-cli ping → PONG
```

### Step 1.2: Install ModelExpress into SGLang container

```bash
# Build new SIF with MX package
apptainer exec sglang_v0515.sif pip install --no-deps modelexpress
# Or build from Dockerfile:
# FROM lmsysorg/sglang:latest
# RUN pip install --no-deps modelexpress
```

### Step 1.3: Start MX server on head node

```bash
# On head node — MX server brokers metadata only (no weight bytes)
modelexpress-server --config mx.yaml &
# Config: metadata_backend=redis, redis_url=127.0.0.1:6379
```

### Step 1.4: Test DSV4 Flash P2P (2 replicas, same model)

```bash
# Replica 1 (bootstrap from shared storage):
SGLANG_DG_CACHE_DIR=/SCRATCH_STORE/.../flash/dg \
MX_METADATA_BACKEND=redis \
MX_P2P_METADATA=1 \
python3 -m sglang.launch_server \
    --model-path /SCRATCH_STORE/.../deepseek-v4-flash \
    --load-format remote_instance \
    --modelexpress-config '{"url":"http://head:8001","transport":"nixl"}' \
    --tp 4 ...

# Replica 2 (should load from replica 1 via NIXL RDMA):
# Same command — MX discovers replica 1 and transfers weights GPU-to-GPU
```

**Pass criteria:** Replica 2 boot time <60s (11s weight transfer + startup overhead).

### Step 1.5: Test DSV4 Pro FP8 P2P (2-node, 16 GPUs)

Same pattern but with `--tp 8 --pp-size 2 --nnodes 2`.

### Step 1.6: Test DSV4 Pro FP4 P2P (single-node, 8 GPUs)

Same pattern with `--moe-runner-backend flashinfer_mxfp4`.

## Phase 2: Integration into Gateway

**Goal:** Wire MX + JIT cache into the production gateway so every cold boot benefits.

### Changes needed:
1. **Model TOMLs:** Add `kv_cache_dtype`, cache dir env vars
2. **worker.pbs / sglang.sh:** Set `SGLANG_DG_CACHE_DIR` etc. to shared storage paths
3. **worker.pbs:** Option to use `--load-format remote_instance` when MX is available
4. **Gateway config:** MX server URL, Redis connection
5. **Pre-compilation:** Run `sglang.compile_deep_gemm` once per model after download

## Model Compatibility

### Which models benefit?

| Model | Uses DeepGEMM? | JIT cache benefit | MX P2P benefit |
|-------|---------------|-------------------|-----------------|
| DeepSeek V4 Pro/Flash | ✅ Yes (FP8 MoE) | ✅ Huge (10-20 min) | ✅ 1.5TB/806GB weights |
| GLM-5.2 | ✅ Yes (FP8 MoE) | ✅ Yes | ✅ 704GB weights |
| Kimi K3 | ✅ Yes (if FP8 MoE) | ✅ Yes | ✅ If large weights |
| Qwen 3.5/3.6 (FP8) | ✅ Yes (FP8 MoE) | ✅ Yes | ✅ 397B = 379GB |
| Qwen 3.8 Max (upcoming) | ✅ Likely (if FP8) | ✅ Yes | ✅ If large |
| Qwen 3.5/3.6 (BF16) | ❌ No DeepGEMM | ❌ No | ✅ Weight transfer still helps |
| Gemma 3/4 (BF16) | ❌ No DeepGEMM | ❌ No | ✅ Weight transfer helps if large |
| Cosmos3 / Hunyuan (vLLM) | ❌ Different backend | ❌ No | ✅ MX supports vLLM too |

### What's required for a model to benefit?

**JIT cache sharing (Phase 0):**
- Model must use SGLang with DeepGEMM (any FP8 MoE model) or Triton kernels
- Cache dirs must point to shared filesystem (shared storage)
- Cache must be pre-compiled with matching TP/PP/config
- **No special model-specific support needed** — any SGLang model with JIT kernels works

**ModelExpress P2P (Phase 1):**
- SGLang `--load-format remote_instance` with `modelexpress` backend
- ModelExpress Python package installed in container
- NIXL + UCX in container (already present ✅)
- MX server + Redis on head node
- InfiniBand between compute nodes (present ✅)
- **Works with ANY model** — MX transfers raw GPU memory tensors, model-agnostic
- For vLLM models: use `--load-format modelexpress` (vLLM 0.23.0+)

### Future models (Kimi K3, Qwen 3.8 Max)

**No model-specific work needed.** Both Phase 0 and Phase 1 are model-agnostic:

1. **JIT cache:** Run `sglang.compile_deep_gemm` with the model's config → caches on shared storage → all nodes reuse. Works for any FP8 MoE model.

2. **MX P2P:** First replica loads from shared storage, publishes to MX. Second replica discovers source, transfers weights GPU-to-GPU. Works for any model regardless of architecture.

The only model-specific requirement: the model must be served by SGLang (for `remote_instance` loader) or vLLM 0.23.0+ (for `modelexpress` loader). Both frameworks support any HuggingFace model.

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| GLM-5.2 job disrupted | Tests use different compute nodes; GLM stays on its node |
| MX server crashes | MX is metadata-only; SGLang falls back to normal shared storage loading |
| JIT cache corruption | Cache is read-only after compilation; PBS jobs don't write to it |
| New SIF breaks existing | Build new SIF alongside existing; test before swapping |
| shared storage cache fills up | DeepGEMM cache ~5-20 GB per model config; shared storage has TBs |
| InfiniBand issues | NIXL falls back to TCP; MX falls back to storage loading |

## Timeline

- **Phase 0 (JIT cache):** 1-2 hours — pre-compile + test 3 models
- **Phase 1 (MX P2P):** 2-3 hours — install Redis + MX, test P2P transfer
- **Phase 2 (Gateway integration):** 1-2 hours — wire into production code
