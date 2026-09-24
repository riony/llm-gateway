# Deployment Requirements: HunyuanImage-3.0, Cosmos3-Super-Text2Image, HunyuanVideo-1.5

**Research Date:** July 15, 2026  
**Target Platform:** the HPC centre — 25 nodes × 8 H200 GPUs (141GB HBM3e each), PBS Pro scheduler, Apptainer only  
**Serving Path:** vLLM / vLLM-Omni / SGLang (NOT ComfyUI)

---

## 1. HunyuanImage-3.0 (Tencent)

### Basic Info
| Field | Value |
|---|---|
| **HuggingFace** | https://huggingface.co/tencent/HunyuanImage-3.0 |
| **GitHub** | https://github.com/Tencent-Hunyuan/HunyuanImage-3.0 |
| **Technical Report** | https://arxiv.org/abs/2509.23951 |
| **License** | Tencent Hunyuan Community License Agreement |
| **Release Date** | September 28, 2025 (T2I); January 26, 2026 (Instruct/I2I) |

### Architecture
- **Type:** MoE (Mixture of Experts) — native multimodal autoregressive model
- **Total Parameters:** ~80B (over 80 billion)
- **Active Parameters:** ~13B per token
- **Experts:** 64 experts, 8 activated per token + 1 shared MLP
- **Base LLM:** Hunyuan-A13B (decoder-only MoE LLM)
- **Architecture Paradigm:** Unified AR + Diffusion (Transfusion-style). Text tokens use autoregressive next-token prediction; image tokens use diffusion-based prediction in a VAE latent space (32-dim, 16x downsampling). Uses "Generalized Causal Attention" — text tokens are causal, image tokens use full attention within their segment.
- **Not DiT-based** — this is a key differentiator from most image generation models.

### VRAM Requirements
| Precision | VRAM (Inference) | Notes |
|---|---|---|
| **BF16/FP16** | ~181 GB | Full precision; weights + activations + KV cache. Needs 2× H200 (141GB each) with TP. |
| **FP8** | ~90 GB | Not officially documented; estimated from 80B param count. Community FP8 quants exist. |
| **INT8** | ~90 GB | Estimated half of BF16. |
| **INT4/NF4** | ~45-48 GB | Community NF4 quant fits on single 48GB GPU (e.g., RTX PRO 6000). See `EricRollei/HunyuanImage-3-NF4-v2`. |
| **With model offloading** | 14 GB min | CPU offloading enabled (very slow) |

**Sources:** Spheron GPU Recommender reports ~181 GB at FP16. Technical report mentions compressed model can deploy on single 24GB RTX 4090.

### Serving Framework Support

| Framework | Supported? | Details |
|---|---|---|
| **vLLM-Omni** | ✅ Yes | Architecture: `HunyuanImage3ForCausalMM` (DiT-only mode). Listed in vLLM-Omni supported models. NVIDIA GPU ✅, AMD GPU ✅, Ascend NPU ✅, Intel GPU ✅. |
| **vLLM (standard)** | ❌ No | Not in standard vLLM supported models list. Requires vLLM-Omni extension. |
| **SGLang Diffusion** | ❌ No | Not listed in SGLang Diffusion compatibility matrix. SGLang supports HunyuanVideo (original) but not HunyuanImage-3.0. |
| **Transformers** | ✅ Yes | `AutoModelForCausalLM` with `trust_remote_code=True`. Primary official path. |
| **Diffusers** | ❌ No | Not a Diffusers pipeline. |

**vLLM-Omni serving docs:** https://github.com/vllm-project/vllm-omni/blob/main/docs/models/supported_models.md  
**RFC for full AR+DiT support:** https://github.com/vllm-project/vllm-omni/issues/653 (Phase 1 DiT-only is shipped; Phase 2 AR+DiT in progress)

### Multi-GPU Strategy
- **Tensor Parallel (TP):** Primary strategy. The Gradio demo defaults to `GPUS="0,1,2,3"` (4 GPUs).
- **device_map="auto":** Used in Transformers path for automatic sharding across available GPUs.
- **Expert Parallel:** Not explicitly documented; MoE experts are handled within the TP framework.
- **Recommended for H200 cluster:** 2× H200 (141GB each = 282GB total) with TP=2 for BF16. Or single H200 with INT4/NF4 quantization.

### Inference Speed
- **1024×1024 @ 50 steps:** ~4 seconds/step on single GPU (~200s total) with ~45GB VRAM usage
- **With FlashInfer:** Up to 3× faster MoE inference. First run ~10 min (kernel compilation), subsequent runs much faster.
- **Distilled model (HunyuanImage-3.0-Instruct-Distil):** 8 steps instead of 50, cutting inference time by 4-6×.
- **2× A100 80GB:** Reported as sufficient for production batch generation.

### Special Dependencies
- **PyTorch 2.8.0** (CUDA 12.8)
- **FlashInfer v0.5.0** — for optimized MoE inference (3× speedup). Critical that CUDA version matches system CUDA.
- **FlashAttention 2** — optional, for faster attention (`attn_implementation="flash_attention_2"`)
- **GCC ≥ 9** — for compiling FlashAttention and FlashInfer
- **tencentcloud-sdk-python** — only for Prompt Enhancement (PE) feature
- **trust_remote_code=True** required (custom modeling code)
- **Directory name caveat:** Cannot load via HF model_id directly due to dot in name — must download to local dir without dots (e.g., `./HunyuanImage-3`)

### License Details
- **Tencent Hunyuan Community License Agreement**
- **Commercial use allowed** if monthly active users < 100 million (MAU threshold)
- **Territory restriction:** Does NOT apply in EU, UK, or South Korea
- **Governing law:** Hong Kong SAR
- **Restrictions:** Cannot use outputs to improve other AI models; cannot use for military purposes
- **Source:** https://huggingface.co/tencent/HunyuanImage-3.0/blob/main/LICENSE

---

## 2. Cosmos3-Super-Text2Image (NVIDIA)

### Basic Info
| Field | Value |
|---|---|
| **HuggingFace** | https://huggingface.co/nvidia/Cosmos3-Super-Text2Image |
| **GitHub** | https://github.com/nvidia/cosmos |
| **Technical Report** | https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf |
| **License** | OpenMDW 1.1 (Open Model Defense License) |
| **Release Date** | May 31, 2026 |

### Architecture
- **Type:** Mixture-of-Transformers (MoT) — two-tower architecture
- **Total Parameters:** ~64.6B (64B nominal)
  - 32B reasoner tower (autoregressive transformer for text/reasoning)
  - 32B generator tower (diffusion transformer for image/video/audio generation)
- **Architecture Paradigm:** Unified omnimodal model. AR transformer handles discrete token generation (text reasoning); diffusion transformer handles continuous multimodal generation (images, video, audio, actions).
- **Not MoE** — this is a dense two-tower architecture (Mixture-of-Transformers, not Mixture-of-Experts)
- **Specialized checkpoint:** `Cosmos3-Super-Text2Image` is the T2I-specialized variant of the general `Cosmos3-Super` model. Both share the same pipeline; difference is checkpoint specialization.

### VRAM Requirements
| Precision | VRAM (Inference) | Notes |
|---|---|---|
| **BF16** | ~141 GB | Only BF16 is officially tested. Fits on single H200 (141GB). |
| **FP8** | Not officially supported | Model card explicitly states: "Only BF16 precision is tested. FP4, FP8, FP16 not officially supported." |
| **INT8** | ~70 GB (estimated) | Not officially tested. |
| **INT4** | ~35 GB (estimated) | Not officially tested. |

**Sources:** Spheron reports 141 GB at FP16 for inference (64.6B params). Model card states BF16-only.  
**Note:** VRAM estimates from Spheron are for the full Cosmos3-Super (both towers). For T2I-only inference, the reasoner tower may be partially offloadable.

### Serving Framework Support

| Framework | Supported? | Details |
|---|---|---|
| **vLLM-Omni** | ✅ Yes | Architecture: `Cosmos3OmniDiffusersPipeline`. Supports T2I, T2V, I2V, V2V, T2V with sound, action policy. NVIDIA GPU ✅, AMD ✅, Ascend ✅, Intel ✅. |
| **SGLang Diffusion** | ✅ Yes | Listed in compatibility matrix. Requires SGLang main branch + `cosmos-guardrail==0.3.1`. Cookbook: https://docs.sglang.io/cookbook/diffusion/Cosmos/Cosmos3 |
| **vLLM (standard)** | ❌ No | Requires vLLM-Omni extension for multimodal generation. |
| **Diffusers** | ✅ Yes | `Cosmos3OmniPipeline` class. Tested on GB200; H100 recommended via vLLM-Omni. |
| **NVIDIA NIM** | ✅ Yes | Available via NIM with FP8 precision. |

**vLLM-Omni serving recipe (from model card):**
```bash
vllm serve nvidia/Cosmos3-Super-Text2Image \
  --omni \
  --host 0.0.0.0 --port 8000 \
  --cfg-parallel-size 2 \
  --ulysses-degree 4 \
  --tensor-parallel-size 1 \
  --use-hsdp \
  --hsdp-shard-size 8 \
  --init-timeout 1800
```

**SGLang serving:**
```bash
sglang serve \
  --model-path nvidia/Cosmos3-Super-Text2Image \
  --num-gpus 4
```

**For 4× H200:** `--cfg-parallel-size 2 --ulysses-degree 2 --tensor-parallel-size 1`

### Multi-GPU Strategy
- **vLLM-Omni (8× H100):** CFG-parallel=2, Ulysses-degree=4, TP=1, HSDP shard=8
- **vLLM-Omni (4× H200/GB200):** CFG-parallel=2, Ulysses-degree=2, TP=1
- **SGLang:** `--num-gpus 4` for Cosmos3-Super (32B checkpoint needs multi-GPU)
- **HSDP (Hybrid Sharded Data Parallel):** Used for sharding the model across GPUs
- **Layer-wise offload:** `--enable-layerwise-offload` can help with memory but significant performance penalty for T2I
- **No expert parallel** (not MoE)

### Inference Speed (from official NVIDIA benchmarks)

**Text-to-Image (t2i) — Cosmos3-Super, BF16, batch=1:**

| GPU | Engine | 720p/1 (seconds) |
|---|---|---|
| H200 141GB | vLLM-Omni | ~2.6s |
| H200 141GB | PyTorch | ~3.3s |
| H200 NVL | vLLM-Omni | ~2.8s |
| H100 80GB | vLLM-Omni | ~2.6s |
| B200 | vLLM-Omni | ~1.8s |

**Text-to-Video (t2v) — Cosmos3-Super, BF16, 189 frames @ 24fps:**

| GPU | Engine | 720p/1 (seconds) |
|---|---|---|
| H200 141GB | vLLM-Omni | ~770s (~12.8 min) |
| H200 NVL | vLLM-Omni | ~911s (~15.2 min) |
| B200 | vLLM-Omni | ~390s (~6.5 min) |

**Source:** https://github.com/NVIDIA/cosmos/blob/main/inference_benchmarks.md

### Special Dependencies
- **PyTorch** with CUDA 12.x
- **cosmos-guardrail==0.3.1** — for safety guardrails (downloads gated NVIDIA weights; optional but default)
- **cosmos-framework** — for prompt upsampling (optional, uses external LLM API)
- **vLLM-Omni** — `docker pull vllm/vllm-omni:cosmos3` or install from source
- **SGLang** — from main branch with `pip install -e "python[diffusion]"`
- **BF16 only** — FP8/FP4/FP16 not officially supported
- **OpenAI-compatible API** — both vLLM-Omni and SGLang expose `/v1/images/generations` endpoint

### License Details
- **OpenMDW 1.1 (Open Model Defense License)** — https://openmdw.ai/license/1-1/
- **Commercial use allowed** — "This model is ready for commercial and non-commercial use."
- **No MAU threshold** (unlike Tencent Hunyuan license)
- **No territory restrictions** (unlike Tencent Hunyuan license)
- **Source:** https://huggingface.co/nvidia/Cosmos3-Super-Text2Image

---

## 3. HunyuanVideo-1.5 (Tencent)

### Basic Info
| Field | Value |
|---|---|
| **HuggingFace** | https://huggingface.co/tencent/HunyuanVideo-1.5 |
| **GitHub** | https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5 |
| **Technical Report** | https://arxiv.org/abs/2511.18870 |
| **License** | Tencent Hunyuan Community License Agreement |
| **Release Date** | November 21, 2025 |

### Architecture
- **Type:** Dense DiT (Diffusion Transformer) — NOT MoE
- **Total Parameters:** 8.3B
- **Active Parameters:** 8.3B (dense model, all params active)
- **Key Innovation:** Selective and Sliding Tile Attention (SSTA) — combines sparse attention patterns for efficiency
- **Other Components:** 3D causal VAE, glyph-aware text encoder (bilingual EN/CN), video super-resolution (VSR) network
- **Capabilities:** Text-to-Video (T2V) and Image-to-Video (I2V) at 480p and 720p, with 1080p super-resolution
- **Distillation variants:** CFG-distilled (2× speedup), step-distilled (75% speedup, 8-12 steps), sparse attention variants

### VRAM Requirements
| Precision | VRAM (Inference) | Notes |
|---|---|---|
| **BF16** | ~17-20 GB | Without offloading, 480p. 720p requires more. Fits on single H200 easily. |
| **BF16 + offloading** | 14 GB minimum | With model offloading enabled (slower) |
| **FP8** | ~9 GB (estimated) | sgl-kernel==0.3.18 enables FP8 GEMM for transformer |
| **INT4/GGUF** | ~6 GB | Community GGUF quants exist (Wan2GP reports 6GB min) |

**Sources:** Model card states "Minimum GPU Memory: 14 GB (with model offloading enabled)". Multiple variants (480p/720p, T2V/I2V, distilled) have different memory profiles.

### Serving Framework Support

| Framework | Supported? | Details |
|---|---|---|
| **vLLM-Omni** | ✅ Yes | Architecture: `HunyuanVideo15Pipeline` (T2V) and `HunyuanVideo15ImageToVideoPipeline` (I2V). NVIDIA GPU ✅, AMD ✅. Uses Diffusers-format checkpoints from `hunyuanvideo-community/`. |
| **SGLang Diffusion** | ⚠️ Partial | SGLang supports the original `hunyuanvideo-community/HunyuanVideo` (v1.0) but **HunyuanVideo-1.5 is NOT yet listed** in the SGLang compatibility matrix. Only HunyuanVideo (original) is listed. |
| **vLLM (standard)** | ❌ No | Requires vLLM-Omni extension. |
| **Diffusers** | ✅ Yes | `HunyuanVideo15Pipeline` class. Official Diffusers integration. |
| **Transformers** | ❌ No | Not a Transformers model. |
| **ComfyUI** | ✅ Yes | (But excluded from this research per instructions) |

**vLLM-Omni supported model IDs:**
- `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v`
- `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v`
- `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v`
- `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v`

### Multi-GPU Strategy
- **Multi-GPU inference:** `torchrun --nproc_per_node=8 generate.py` (official code uses up to 8 GPUs)
- **Tensor Parallel:** Not explicitly TP; uses `torchrun` for data-parallel style multi-GPU
- **FSDP/TP via SGLang:** SGLang Diffusion supports TP and SP (Unified Sequence Parallelism) for video models, but HunyuanVideo-1.5 not yet integrated
- **Group offloading:** CPU offloading with optional overlap (`--overlap_group_offloading true` uses more CPU RAM but faster)
- **For H200 cluster:** Single H200 (141GB) is more than sufficient for BF16 inference at any resolution. Multi-GPU only needed for throughput/batching.

### Inference Speed
- **480p I2V, step-distilled, 8 steps:** ~75 seconds for 10-second video on RTX 4090
- **480p, 50 steps, 8 GPUs:** Full generation with all optimizations (CFG distilled + SageAttention + caching)
- **720p, 50 steps:** Longer than 480p; sparse attention gives 1.5-2× speedup (H-series GPUs only)
- **Acceleration options:**
  - CFG distilled: ~2× speedup (50 steps, single-pass)
  - Step distilled (480p I2V): ~75% speedup (8-12 steps)
  - Sparse attention: ~1.5-2× speedup (720p only, requires H-series GPU)
  - SageAttention: faster attention computation
  - Feature caching (DeepCache/TeaCache/TaylorCache): skips computation on cached steps
  - FlashAttention-3: 1.87× speedup for 10s 720p synthesis

### Special Dependencies
- **PyTorch** with CUDA support
- **FlashAttention** — faster inference, reduced memory
- **flex-block-attn** — for sparse attention (SSTA). Custom install from `https://github.com/Tencent-Hunyuan/flex-block-attn.git`
- **SageAttention** — alternative attention backend. Install from `https://github.com/cooper1637/SageAttention.git`. Disables flex-block-attn when enabled.
- **sgl-kernel==0.3.18** — for FP8 GEMM support
- **tencentcloud-sdk-python** — for prompt rewriting (optional)
- **vLLM** — for prompt rewriting LLM backend (optional, any vLLM-compatible model)
- **kernels** (pip package) — prebuilt attention kernels for Diffusers path
- **Multiple model variants:** Must download specific checkpoints (480p_t2v, 720p_i2v, distilled variants, SR models) — see checkpoints-download.md

### License Details
- **Tencent Hunyuan Community License Agreement** (same as HunyuanImage-3.0)
- **Commercial use allowed** if MAU < 100 million
- **Territory restriction:** Does NOT apply in EU, UK, or South Korea
- **Governing law:** Hong Kong SAR
- **Restrictions:** Cannot use outputs to improve other AI models; no military use
- **Source:** https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE

---

## Summary Comparison Table

| Feature | HunyuanImage-3.0 | Cosmos3-Super-T2I | HunyuanVideo-1.5 |
|---|---|---|---|
| **Developer** | Tencent | NVIDIA | Tencent |
| **Parameters** | 80B total / 13B active (MoE) | 64B (32B+32B, dense MoT) | 8.3B (dense) |
| **Architecture** | AR + Diffusion (Transfusion) | MoT (AR + Diffusion towers) | DiT with SSTA |
| **Modality** | Image (T2I, I2I) | Image (T2I), also T2V/I2V/V2V | Video (T2V, I2V) |
| **VRAM BF16** | ~181 GB | ~141 GB | ~17-20 GB (480p) |
| **VRAM FP8** | ~90 GB (est.) | Not officially supported | ~9 GB (est.) |
| **VRAM INT4** | ~45 GB | ~35 GB (est.) | ~6 GB |
| **vLLM-Omni** | ✅ | ✅ | ✅ |
| **SGLang** | ❌ | ✅ | ❌ (only original HunyuanVideo) |
| **Diffusers** | ❌ | ✅ | ✅ |
| **Multi-GPU** | TP (2-4 GPUs) | HSDP/CFG-parallel/Ulysses | torchrun nproc |
| **Inference (image)** | ~200s/1024² @ 50 steps | ~2.6s/720p (vLLM-Omni) | N/A |
| **Inference (video)** | N/A | ~770s/720p/189 frames | ~75s/480p/8 steps (distilled) |
| **License** | Tencent Hunyuan Community | OpenMDW 1.1 | Tencent Hunyuan Community |
| **Commercial** | Yes (<100M MAU) | Yes (unrestricted) | Yes (<100M MAU) |
| **EU/UK/KR** | ❌ Not licensed | ✅ Allowed | ❌ Not licensed |
| **Key Dependency** | FlashInfer 0.5.0 | cosmos-guardrail | flex-block-attn / SageAttention |

---

## the HPC centre Deployment Recommendations

### HunyuanImage-3.0
- **Feasible:** ✅ Yes, with 2× H200 per node (282GB total VRAM)
- **Framework:** vLLM-Omni (best for OpenAI-compatible API) or Transformers (for development)
- **Config:** TP=2 on 2× H200 for BF16, or single H200 with INT4/NF4 quant
- **Apptainer note:** Need to build Apptainer image with PyTorch 2.8.0 + CUDA 12.8 + FlashInfer 0.5.0. FlashInfer JIT-compiles kernels on first run (~10 min).
- **Risk:** vLLM-Omni support is DiT-only (Phase 1). Full AR+DiT pipeline (Phase 2) still in development per RFC #653.

### Cosmos3-Super-Text2Image
- **Feasible:** ✅ Yes, fits on single H200 (141GB) at BF16
- **Framework:** vLLM-Omni (recommended for H100/H200) or SGLang Diffusion (main branch)
- **Config:** Single H200 for T2I. For video, use 4× H200 with `--num-gpus 4` (SGLang) or HSDP (vLLM-Omni).
- **Apptainer note:** Use `vllm/vllm-omni:cosmos3` Docker image as base, convert to Apptainer. Or install SGLang from source with diffusion deps.
- **Risk:** BF16 only — no official FP8/quantization support. SGLang support requires main branch (not yet in stable release).

### HunyuanVideo-1.5
- **Feasible:** ✅ Yes, easily fits on single H200
- **Framework:** vLLM-Omni or Diffusers (official). SGLang does not yet support v1.5.
- **Config:** Single H200 for BF16 at 720p. Multi-GPU via `torchrun --nproc_per_node=N` for throughput.
- **Apptainer note:** Need flex-block-attn and/or SageAttention compiled. Both require custom builds from GitHub repos.
- **Risk:** Multiple checkpoint variants needed (480p/720p, T2V/I2V, distilled, SR). SGLang integration pending. vLLM-Omni uses Diffusers-format community checkpoints, not the official Tencent format.

---

## Source URLs

### HunyuanImage-3.0
- Model card: https://huggingface.co/tencent/HunyuanImage-3.0
- GitHub: https://github.com/Tencent-Hunyuan/HunyuanImage-3.0
- Tech report: https://arxiv.org/abs/2509.23951
- License: https://huggingface.co/tencent/HunyuanImage-3.0/blob/main/LICENSE
- vLLM-Omni supported models: https://github.com/vllm-project/vllm-omni/blob/main/docs/models/supported_models.md
- vLLM-Omni RFC for HunyuanImage: https://github.com/vllm-project/vllm-omni/issues/653
- VRAM estimates: https://www.spheron.network/tools/gpu-recommender/tencent/HunyuanImage-3.0
- NF4 quant model: https://huggingface.co/EricRollei/HunyuanImage-3-NF4-v2

### Cosmos3-Super-Text2Image
- Model card: https://huggingface.co/nvidia/Cosmos3-Super-Text2Image
- GitHub: https://github.com/nvidia/cosmos
- Tech report: https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf
- License: https://openmdw.ai/license/1-1/
- Inference benchmarks: https://github.com/NVIDIA/cosmos/blob/main/inference_benchmarks.md
- SGLang cookbook: https://docs.sglang.io/cookbook/diffusion/Cosmos/Cosmos3
- SGLang compatibility matrix: https://docs.sglang.io/docs/sglang-diffusion/compatibility_matrix
- vLLM-Omni supported models: https://github.com/vllm-project/vllm-omni/blob/main/docs/models/supported_models.md
- VRAM estimates: https://www.spheron.network/tools/gpu-recommender/nvidia/Cosmos3-Super

### HunyuanVideo-1.5
- Model card: https://huggingface.co/tencent/HunyuanVideo-1.5
- GitHub: https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5
- Tech report: https://arxiv.org/abs/2511.18870
- License: https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE
- vLLM-Omni supported models: https://github.com/vllm-project/vllm-omni/blob/main/docs/models/supported_models.md
- SGLang compatibility matrix: https://docs.sglang.io/docs/sglang-diffusion/compatibility_matrix
- SGLang Diffusion blog: https://www.lmsys.org/blog/2025-11-07-sglang-diffusion
- Diffusers collection: https://huggingface.co/collections/hunyuanvideo-community/hunyuanvideo-15

### Framework Documentation
- vLLM-Omni: https://github.com/vllm-project/vllm-omni
- vLLM supported models: https://docs.vllm.ai/en/latest/models/supported_models.html
- SGLang Diffusion: https://docs.sglang.io/docs/sglang-diffusion
- SGLang GitHub: https://github.com/sgl-project/sglang
