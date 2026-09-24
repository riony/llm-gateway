# llm-gateway — Model Catalog & GPU Requirements

**Gateway:** GATEWAY_HOST v0.3.1 (https://<gateway-host>:8443)
**Cluster:** the GPU cluster (HEAD_NODE_IP), 25×8 H200 (141 GB VRAM each), 200 GPUs total
**SGLang:** v0.5.15.post1 (`sglang_v0515.sif`)
**Updated:** July 21, 2026

---

## LLM Text Models

### Qwen Family (Hybrid Mamba/Attention, 262K Max Context)

All Qwen3.5/3.6 models use hybrid mamba/attention architecture — 262K is the architectural ceiling (not VRAM-limited). KV cache is negligible (2-6 GB) due to linear attention layers. TP must divide 16 attention heads (1, 2, 4, or 8 only).

| Model | Parameters | Active | Quant | Weights | Min GPUs | TP | Context | VRAM/GPU | Boot | Verified |
|-------|-----------|--------|-------|---------|---------:|---:|--------:|---------:|-----:|:--------:|
| qwen3.5-0.8b | 0.8B | 0.8B | BF16 | 2 GB | 1 | 1 | 262K | 5 GB | ~2 min | ✅ |
| qwen3.5-2b | 2B | 2B | BF16 | 4 GB | 1 | 1 | 262K | 7 GB | ~2 min | ✅ |
| qwen3.5-4b | 4B | 4B | BF16 | 8 GB | 1 | 1 | 262K | 13 GB | ~2 min | ✅ |
| qwen3.5-9b | 9B | 9B | BF16 | 18 GB | 1 | 1 | 262K | 25 GB | ~2 min | ✅ |
| qwen3.5-27b | 27B | 27B | FP8 | 29 GB | 1 | 1 | 262K | 37 GB | ~3 min | ✅ |
| qwen3.5-122b-a10b-fp8 | 122B | 10B | FP8 | 122 GB | 1 | 1 | 262K | 127 GB | 3 min | ✅ Boot tested |
| qwen3.5-122b-a10b | 122B | 10B | BF16 | 244 GB | 2 | 2 | 262K | 130 GB | 3 min | ✅ Boot tested |
| qwen3.5-397b-a17b-fp8 | 397B | 17B | FP8 | 379 GB | 4 | 4 | 262K | 101 GB | 6 min | ✅ Boot tested |
| qwen3.5-397b-a17b | 397B | 17B | BF16 | 752 GB | 8 | 8 | 262K | 100 GB | 10 min | ✅ Boot tested |
| qwen3.6-27b-fp8 | 27B | 27B | FP8 | 27 GB | 1 | 1 | 262K | 38 GB | 3 min | ✅ Boot tested |
| qwen3.6-27b | 27B | 27B | BF16 | 54 GB | 1 | 1 | 262K | 62 GB | 3 min | ✅ Boot tested |
| qwen3.6-35b-a3b-fp8 | 35B | 3B | FP8 | 35 GB | 1 | 1 | 262K | 56 GB | 3 min | ✅ |
| qwen3-4b | 4B | 4B | BF16 | 8 GB | 1 | 1 | 131K | 13 GB | ~2 min | |
| qwen3-14b | 14B | 14B | BF16 | 28 GB | 1 | 1 | 131K | 35 GB | ~2 min | |
| qwen3-30b-a3b | 30B | 3B | BF16 | 57 GB | 1 | 1 | 131K | 65 GB | ~2 min | |
| qwen3-30b-a3b-fp8 | 30B | 3B | FP8 | 31 GB | 1 | 1 | 131K | 39 GB | ~2 min | |

### Gemma Family (Standard Attention, Multimodal)

| Model | Parameters | Quant | Weights | Min GPUs | Context | VRAM/GPU | Notes |
|-------|-----------|-------|---------|---------:|--------:|---------:|-------|
| gemma-3-1b | 1B | BF16 | 2 GB | 1 | 32K | 5 GB | Text-only |
| gemma-3-4b | 4B | BF16 | 8 GB | 1 | 128K | 13 GB | Multimodal |
| gemma-3-12b | 12B | BF16 | 24 GB | 1 | 128K | 33 GB | Multimodal |
| gemma-3-27b | 27B | BF16 | 52 GB | 1 | 128K | 61 GB | Multimodal |
| gemma-3-27b-fp8 | 27B | FP8 | 28 GB | 1 | 128K | 37 GB | RedHatAI, ~20min boot |
| gemma-4-31b | 31B | BF16 | 59 GB | 1 | 128K | 68 GB | Multimodal |

### GLM Family

| Model | Parameters | Active | Quant | Weights | Min GPUs | Context | VRAM/GPU |
|-------|-----------|--------|-------|---------|---------:|---------|---------:|
| glm-5.2 | 753B | ~40B | FP8 | 704 GB | 8 | 524K | 94 GB |

### DeepSeek Family (Hybrid CSA+HCA Attention, 1M Max Context)

| Model | Parameters | Active | Quant | Weights | Min GPUs | TP | Context | VRAM/GPU | Status |
|-------|-----------|--------|-------|---------|---------:|---:|--------:|---------:|--------|
| deepseek-v4-flash | 284B | 13B | FP8 | 274 GB | 4 | 4 | 512K | 69 GB | ✅ Verified |
| deepseek-v4-pro | 1.6T | 49B | FP8 | 1.5 TB | 16 | 8 | 1M | 94 GB | ✅ Verified (128K–1M, fp8_e4m3 KV) |

#### DeepSeek V4 Pro Deployment Notes

**Working path (VERIFIED, job 35890):** FP8 weights + TP=8 + PP=2 on 16×H200 (2 nodes). KV cache `fp8_e4m3` (only supported FP8 KV dtype for DeepseekV4). Context verified 128K → 1M (full architectural limit). Boot: 385s first (DeepGEMM JIT), 160s subsequent. Multi-node launch via `pbsdsh` (SSH between compute nodes killed by PBS MOM).

**FP4 single-node (VERIFIED, job 35898):** Original FP4 weights (806 GB) + `--moe-runner-backend flashinfer_mxfp4` + TP=8 on single 8-GPU H200 node. flashinfer_mxfp4 keeps weights native FP4 (4-bit), ~101 GB/GPU. KV cache `fp8_e4m3`. Context verified 62K → 512K. Boot: 345s first (DeepGEMM JIT), 175s subsequent. `--disable-cuda-graph` required.

**Blocked paths (tested, do not work):**
- FP8 weights + TP=16 (no DP): `block_n=128` divisibility error (3072/16=192, 192%128≠0)
- FP4 + Marlin W4A16: de-quantizes FP4→FP16, OOM at 139 GB/GPU
- FP4 + auto kernel: selects Triton, `Hidden size mismatch` in MoE

---

## Image/Video Models

| Model | Backend | Weights | Min GPUs | Notes |
|-------|---------|---------|---------:|-------|
| sdxl-base | ComfyUI | 43 GB | 1 | Stable Diffusion XL |
| ltx-video | ComfyUI | 24 GB | 1 | LTX Video |
| qwen-image | ComfyUI | 29 GB | 1 | Qwen Image |
| flux2-dev | ComfyUI | 51 GB | 1 | Flux2 Dev |
| wan2.2 | ComfyUI | 44 GB | 1 | Wan 2.2 Video |
| hidream-i1 | ComfyUI | 32 GB | 1 | HiDream I1 |
| hunyuan-video-1.5 | ComfyUI | 50 GB | 1 | Hunyuan Video 1.5 |
| cosmos3-t2i | vLLM-Omni | 124 GB | 2 | 64B MoT, HSDP shard×2, ~61 GB/GPU |
| hunyuanimage-3 | vLLM fork | 158 GB | 8 | 80B MoE, custom fork hardcodes TP=8 (cannot reduce) |

---

## GPU Optimization Summary

### Qwen TP Divisibility Constraint
Qwen3.5/3.6 MoE models have **16 attention heads** — TP must be 1, 2, 4, or 8 (not 3, 5, 6, 7). TP=3 and TP=6 were tested and fail with `num_attention_heads not divisible by tensor_parallel_size`.

### FP8 as GPU Multiplier
- 122B FP8 fits on **1 GPU** (vs 2 for BF16)
- 397B FP8 fits on **4 GPUs** (vs 8 for BF16)
- FP8 halves the GPU count with negligible quality loss

### cosmos3-t2i: 8 → 2 GPUs ✅
Reduced from 8 GPUs to 2 GPUs. The model uses HSDP sharding (cfg-parallel 2 × hsdp-shard 2 = 2 GPUs). Each GPU uses ~61 GB of 141 GB available.

### hunyuanimage-3: 8 GPUs (unchanged) ⚠️
Weights would fit on 2 GPUs (79 GB/GPU), but the custom vLLM fork (`kippergong/vllm`) hardcodes `TP=8` in `run_vllm_server.sh`. Cannot reduce without patching the container script. Left at 8 GPUs until upstream adds TP flexibility.

### DeepSeek V4 Flash: 4 GPUs, 512K Context ✅
Uses `sgl-project/DeepSeek-V4-Flash-FP8` converted weights (not original FP4). The FP8 conversion unlocks Hopper compatibility. Verified at 512K context on 4× H200.

### SGLang v0.5.15 SIF
New container at `/SHARED_STORAGE/applications/containers/sglang_v0515.sif` (11 GB). Key improvements: SM90 FP8 MegaMoE, FlashMLA sparse prefill, breakable CUDA graph, GLM-5.2 stability fixes. Old `sglang.sif` (v0.5.14) retained for rollback.
