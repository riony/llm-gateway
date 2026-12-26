# Deployment Plan: vLLM-Omni Backend for Image/Video Generation Models

**Date:** July 15, 2026  
**Author:** the operator (via an internal agent)  
**Context:** llm-gateway at `<gateway-checkout>/`  
**Hardware:** the HPC centre — 25 nodes × 8 H200 GPUs (141GB HBM3e each), PBS Pro, Apptainer only  
**Goal:** Add vLLM-Omni as an alternative backend (alongside ComfyUI) for serving HunyuanImage-3.0, Cosmos3-Super-Text2Image, and HunyuanVideo-1.5 via the gateway

---

## Executive Summary

The gateway currently uses ComfyUI for all image/video generation. We want to add a **vLLM-Omni** backend path for 3 models that offer superior quality or unique capabilities. The gateway's architecture is explicitly designed for backend swappability ("backend swap = one TOML edit"), and `VIDEO_SERVING_RESEARCH.md` already laid the groundwork.

**Key finding:** All 3 models are supported by vLLM-Omni's OpenAI-compatible API. The gateway's existing `proxy_passthrough()` is modality-agnostic — it forwards raw HTTP bytes. The main work is: (1) build the vLLM-Omni Apptainer SIF, (2) add `--omni` flag support to `vllm.sh`, (3) branch video/image routes in `main.py` to proxy vLLM-Omni endpoints, (4) create 3 model TOMLs.

---

## Model Summary

| Feature | HunyuanImage-3.0 | Cosmos3-Super-T2I | HunyuanVideo-1.5 |
|---|---|---|---|
| **Developer** | Tencent | NVIDIA | Tencent |
| **Parameters** | 80B total / 13B active (MoE) | 64B (32B+32B, dense MoT) | 8.3B (dense DiT) |
| **Architecture** | AR + Diffusion (Transfusion) | Mixture-of-Transformers | DiT with SSTA |
| **Modality** | Image (T2I, I2I) | Image (T2I), also T2V/I2V | Video (T2V, I2V) |
| **VRAM BF16** | ~181 GB (2× H200 TP) | ~141 GB (1× H200, fits exactly) | ~17-20 GB (1× H200) |
| **VRAM FP8** | ~90 GB (est., 1× H200) | Not officially supported | ~9 GB (est.) |
| **VRAM INT4** | ~45 GB (1× H200, NF4) | ~35 GB (est.) | ~6 GB |
| **vLLM-Omni** | ✅ (DiT-only Phase 1) | ✅ | ✅ |
| **SGLang** | ❌ | ✅ (main branch) | ❌ (only v1.0) |
| **H200 GPUs needed** | 2 (BF16) or 1 (FP8/INT4) | 1 (BF16) | 1 (BF16) |
| **Inference** | ~200s/1024² @ 50 steps | ~2.6s/720p image | ~75s/480p/8 steps (distilled) |
| **License** | Tencent Hunyuan Community | OpenMDW 1.1 (unrestricted) | Tencent Hunyuan Community |
| **Commercial** | Yes (<100M MAU) | Yes (unrestricted) | Yes (<100M MAU) |
| **Key dependency** | FlashInfer 0.5.0 | cosmos-guardrail==0.3.1 | flex-block-attn / SageAttention |

### vLLM-Omni Supported Model IDs

| Gateway model name | vLLM-Omni model ID | HF repo |
|---|---|---|
| `hunyuan-image-3` | `tencent/HunyuanImage-3.0` | https://huggingface.co/tencent/HunyuanImage-3.0 |
| `cosmos3-t2i` | `nvidia/Cosmos3-Super-Text2Image` | https://huggingface.co/nvidia/Cosmos3-Super-Text2Image |
| `hunyuan-video-1.5` | `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v` | https://huggingface.co/tencent/HunyuanVideo-1.5 |

---

## Architecture: Current vs Proposed

### Current State

```
User → Gateway (main.py) → ComfyUI Bridge → ComfyUI /prompt → poll /history → /view
                              ↑ workflow JSON translation per model
```

- Image routes (`POST /v1/images/generations`) hardcode `comfyui_bridge` when `model_type == "image_gen"`
- Video routes (`POST /v1/video/generations` + `GET /v1/video/tasks/{id}`) hardcode `comfyui_bridge` when `model_type == "video_gen"`
- Standard LLM backends (vLLM/SGLang for text) use `proxy_passthrough()` — raw HTTP byte forwarding

### Proposed State

```
User → Gateway (main.py) → branch on [backend].name in TOML
                              ├── "comfyui"  → ComfyUI Bridge (existing)
                              └── "vllm"     → proxy_passthrough() → vLLM-Omni /v1/videos or /v1/images
```

- Add `backend_name` to `ModelSpec` (parsed from TOML `[backend].name`)
- Branch image/video routes: if `backend_name == "vllm"` → proxy to vLLM-Omni's native OpenAI-compatible endpoints
- vLLM-Omni exposes: `/v1/images/generations` (sync) and `/v1/videos` (async submit) + `/v1/videos/{id}` (poll) + `/v1/videos/{id}/content` (download)

---

## Implementation Plan

### Phase 1: Container & Infrastructure (Day 1-2)

#### 1.1 Build vLLM-Omni Apptainer SIF

```bash
# Base image from official Docker
apptainer pull vllm-omni.sif docker://vllm/vllm-omni:v0.24.0

# For Cosmos3 specifically, NVIDIA provides a specialized image
apptainer pull vllm-omni-cosmos3.sif docker://vllm/vllm-omni:cosmos3
```

**Verification:** `apptainer run --nv vllm-omni.sif python3 -c "import vllm; print(vllm.__version__)"`

**Location:** `/usr/local/containers/vllm-omni.sif` (or SCRATCH_STORE path used by existing containers)

#### 1.2 Download Model Weights to SCRATCH_STORE

```bash
# HunyuanImage-3.0 (~160GB BF16, ~90GB FP8)
huggingface-cli download tencent/HunyuanImage-3.0 \
  --local-dir /SCRATCH_STORE/llm-models/hunyuan-image-3
# Note: directory must NOT contain dots (HunyuanImage-3.0 → hunyuan-image-3)

# Cosmos3-Super-Text2Image (~128GB BF16)
huggingface-cli download nvidia/Cosmos3-Super-Text2Image \
  --local-dir /SCRATCH_STORE/llm-models/cosmos3-super-t2i

# HunyuanVideo-1.5 (~45GB, 720p T2V variant)
huggingface-cli download hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v \
  --local-dir /SCRATCH_STORE/llm-models/hunyuan-video-1.5-720p-t2v
```

#### 1.3 Verify Special Dependencies in SIF

| Dependency | Required by | Verification |
|---|---|---|
| FlashInfer 0.5.0 | HunyuanImage-3.0 | `python3 -c "import flashinfer; print(flashinfer.__version__)"` |
| PyTorch 2.8.0 / CUDA 12.8 | HunyuanImage-3.0 | `python3 -c "import torch; print(torch.__version__, torch.version.cuda)"` |
| cosmos-guardrail==0.3.1 | Cosmos3 | `python3 -c "import cosmos_guardrail; print(cosmos_guardrail.__version__)"` |
| flex-block-attn | HunyuanVideo-1.5 | `python3 -c "import flex_block_attn"` |
| SageAttention | HunyuanVideo-1.5 (optional) | `python3 -c "import sageattention"` |

If any are missing, build a custom Apptainer definition file that extends the base vLLM-Omni image.

---

### Phase 2: Gateway Code Changes (Day 2-3)

#### 2.1 Add `backend_name` to ModelSpec (`config.py`)

```python
# In ModelSpec dataclass:
backend_name: str = ""  # parsed from [backend].name in TOML
```

```python
# In _parse_model_toml():
backend_section = data.get("backend", {})
spec.backend_name = backend_section.get("name", "")
```

**~5 lines changed.** This is the only change to `config.py`.

#### 2.2 Add `--omni` flag support to `vllm.sh` (`pbs/_backends/vllm.sh`)

In `vllm_launch_server()`, after the existing flag construction (around line 480), add:

```bash
# vLLM-Omni: enable omni-modality serving for image/video models
local omni_flag=""
if [ "${MODEL_TYPE:-}" = "image_gen" ] || [ "${MODEL_TYPE:-}" = "video_gen" ]; then
    omni_flag="--omni"
    _vllm_log "omni mode: ON (image/video generation enabled)"
fi
```

Then add `${omni_flag}` to the `python3 -m vllm.entrypoints.openai.api_server` command line.

Also need: pass `MODEL_TYPE` env var from `worker.pbs` to the backend script. The `worker.pbs` already reads `model_type` from TOML — just export it as `MODEL_TYPE` before sourcing the backend script.

**~10 lines changed.**

#### 2.3 Branch image/video routes in `main.py`

**Image generation** — modify `images_generations()` (line ~336):

```python
# Current: if spec.model_type == "image_gen": → comfyui_bridge
# New: check backend_name

if spec.model_type == "image_gen":
    if spec.backend_name == "vllm":
        # vLLM-Omni serves /v1/images/generations natively (OpenAI-compatible)
        return await _handle(request, "v1/images/generations")
    else:
        # ComfyUI path (existing code)
        ...
```

**Video generation** — modify `video_generations()` (line ~400) and `video_task_status()` (line ~449):

```python
# POST /v1/video/generations
if spec.model_type == "video_gen":
    if spec.backend_name == "vllm":
        # vLLM-Omni async video API: POST /v1/videos → returns {id, status}
        return await _handle(request, "v1/videos")
    else:
        # ComfyUI path (existing code)
        ...

# GET /v1/video/tasks/{task_id}
if spec.model_type == "video_gen":
    if spec.backend_name == "vllm":
        # Poll: GET /v1/videos/{id} → status
        return await _handle(request, f"v1/videos/{task_id}")
    else:
        # ComfyUI path (existing code)
        ...
```

Also add a new route for video content download:

```python
@app.get("/v1/video/tasks/{task_id}/content")
async def video_task_content(task_id: str, request: Request):
    """Download generated video from vLLM-Omni."""
    model_name = request.query_params.get("model", "")
    spec = cfg.models.get(model_name)
    if spec and spec.backend_name == "vllm":
        return await _handle(request, f"v1/videos/{task_id}/content")
    raise HTTPException(404, "content endpoint only for vLLM-Omni backend")
```

**~40 lines changed.**

#### 2.4 Update an internal agent Plugin (`<agent-plugin>` + `tool.py`)

The an internal agent plugin currently always polls via the gateway's ComfyUI-style task API. For vLLM-Omni models, the poll endpoint is the same (`GET /v1/video/tasks/{task_id}?model=...`), so the plugin works unchanged — the gateway handles the backend routing internally.

No plugin changes needed.

---

### Phase 3: Model TOML Configs (Day 3)

#### 3.1 HunyuanImage-3.0

```toml
# models/hunyuan-image-3.toml
[model]
name           = "hunyuan-image-3"
display_name   = "HunyuanImage 3.0 (80B MoE / 13B active)"
model_type     = "image_gen"
hf_repo        = "tencent/HunyuanImage-3.0"
parameters_b   = 80
dtype          = "bf16"
weights_dir    = "/SCRATCH_STORE/llm-models/hunyuan-image-3"
default_resolution = "1024x1024"

[backend]
name           = "vllm"
container      = "/usr/local/containers/vllm-omni.sif"
container_home = "/SHARED_STORAGE/applications/containers/vllm-omni.sif"

[pbs]
project        = "PBS_PROJECT"
queue          = "SCHEDULER_QUEUE"
nodes          = 1
gpus_per_node  = 2          # TP=2 for 80B MoE at BF16
ncpus          = 24
mem            = "200gb"
walltime       = "04:00:00"

[backend_args]
tensor_parallel_size   = 2
pipeline_parallel_size = 1
gpu_memory_utilization = 0.90
trust_remote_code      = true
# FlashInfer for MoE optimization (3x speedup)
# First run JIT-compiles kernels (~10 min warmup)

[gateway]
idle_timeout_minutes   = 30
served_model_name      = "hunyuan-image-3"
```

**Note:** If TP=2 BF16 is too tight, switch to 1 GPU with FP8/INT4 quant. The NF4 quant (`EricRollei/HunyuanImage-3-NF4-v2`) fits in ~45GB.

#### 3.2 Cosmos3-Super-Text2Image

```toml
# models/cosmos3-t2i.toml
[model]
name           = "cosmos3-t2i"
display_name   = "Cosmos3 Super Text2Image (64B MoT)"
model_type     = "image_gen"
hf_repo        = "nvidia/Cosmos3-Super-Text2Image"
parameters_b   = 64
dtype          = "bf16"
weights_dir    = "/SCRATCH_STORE/llm-models/cosmos3-super-t2i"
default_resolution = "1280x720"

[backend]
name           = "vllm"
container      = "/usr/local/containers/vllm-omni-cosmos3.sif"
container_home = "/SHARED_STORAGE/applications/containers/vllm-omni-cosmos3.sif"

[pbs]
project        = "PBS_PROJECT"
queue          = "SCHEDULER_QUEUE"
nodes          = 1
gpus_per_node  = 1          # fits on 1× H200 at BF16 (~141GB)
ncpus          = 12
mem            = "120gb"
walltime       = "04:00:00"

[backend_args]
tensor_parallel_size   = 1
pipeline_parallel_size = 1
gpu_memory_utilization = 0.95   # squeeze every GB — 141GB model on 141GB GPU
trust_remote_code      = true
# BF16 only — FP8/FP4 not officially supported by NVIDIA

[gateway]
idle_timeout_minutes   = 30
served_model_name      = "cosmos3-t2i"
```

**Risk:** `gpu_memory_utilization = 0.95` is aggressive. If OOM occurs, bump to 2 GPUs with TP=2 and `0.90`.

#### 3.3 HunyuanVideo-1.5

```toml
# models/hunyuan-video-1.5.toml
[model]
name           = "hunyuan-video-1.5"
display_name   = "HunyuanVideo 1.5 (8.3B, 720p T2V)"
model_type     = "video_gen"
hf_repo        = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v"
parameters_b   = 8.3
dtype          = "bf16"
weights_dir    = "/SCRATCH_STORE/llm-models/hunyuan-video-1.5-720p-t2v"
default_resolution = "1280x720"

[backend]
name           = "vllm"
container      = "/usr/local/containers/vllm-omni.sif"
container_home = "/SHARED_STORAGE/applications/containers/vllm-omni.sif"

[pbs]
project        = "PBS_PROJECT"
queue          = "SCHEDULER_QUEUE"
nodes          = 1
gpus_per_node  = 1          # 8.3B fits easily on 1× H200
ncpus          = 12
mem            = "100gb"
walltime       = "04:00:00"

[backend_args]
tensor_parallel_size   = 1
pipeline_parallel_size = 1
gpu_memory_utilization = 0.85
trust_remote_code      = true

[gateway]
idle_timeout_minutes   = 30
served_model_name      = "hunyuan-video-1.5"
```

---

### Phase 4: Testing & Validation (Day 4)

#### 4.1 Unit Tests

| Test | What it verifies |
|---|---|
| `test_model_spec_backend_name` | `ModelSpec.backend_name` parsed from TOML `[backend].name` |
| `test_image_route_vllm_branch` | Image route proxies to `_handle()` when `backend_name == "vllm"` |
| `test_video_route_vllm_branch` | Video submit/poll routes proxy to `_handle()` when `backend_name == "vllm"` |
| `test_video_content_route` | New `/v1/video/tasks/{id}/content` route works |
| `test_comfyui_still_works` | Existing ComfyUI models unaffected by branch logic |

#### 4.2 Integration Tests (manual, on HPC)

| Step | Command | Expected |
|---|---|---|
| 1. Cold boot HunyuanVideo-1.5 | `curl -X POST gateway/v1/video/generations -d '{"model":"hunyuan-video-1.5","prompt":"a cat playing"}'` | Returns `{"id":"...", "status":"processing"}` |
| 2. Poll for completion | `curl gateway/v1/video/tasks/{id}?model=hunyuan-video-1.5` | Returns `{"data":[{"b64_json":"..."}]}` or `{"status":"processing"}` (202) |
| 3. Cold boot Cosmos3-T2I | `curl -X POST gateway/v1/images/generations -d '{"model":"cosmos3-t2i","prompt":"a sunset"}'` | Returns image b64_json |
| 4. Cold boot HunyuanImage-3 | `curl -X POST gateway/v1/images/generations -d '{"model":"hunyuan-image-3","prompt":"a cat"}'` | Returns image b64_json |
| 5. ComfyUI regression | `curl -X POST gateway/v1/images/generations -d '{"model":"sdxl-base","prompt":"a cat"}'` | Still works (ComfyUI path) |
| 6. ComfyUI video regression | `curl -X POST gateway/v1/video/generations -d '{"model":"wan2.2","prompt":"a cat"}'` | Still works (ComfyUI path) |

#### 4.3 Existing Feature Regression Tests

Per the operator's requirement: **explicitly test that existing features still work**:
- [ ] HA / failover: kill a vLLM-Omni worker mid-request → gateway returns 503, not hang
- [ ] Replacement loop: worker near walltime → successor boots → traffic swaps
- [ ] Usage tracking: requests to vLLM-Omni models are logged in UsageDB
- [ ] RBAC: group-based model access still enforced
- [ ] Idle timeout: vLLM-Omni worker self-terminates after idle period
- [ ] ComfyUI models (sdxl, flux2, wan2.2, ltx-video) all still function

---

### Phase 5: Demo Session Integration (Day 5)

#### Demo Flow (per GPU tier)

| Demo Step | Model | GPUs | What to Show |
|---|---|---|---|
| 1. Fast image | Cosmos3-Super-T2I | 1× H200 | ~2.6s per 720p image — "fastest state-of-art T2I" |
| 2. High-quality image | HunyuanImage-3.0 | 2× H200 | 80B MoE, highest Elo among Tencent models |
| 3. Fast video | HunyuanVideo-1.5 (distilled) | 1× H200 | ~75s for 480p 8-step video |
| 4. ComfyUI comparison | Wan2.2 (ComfyUI) | 1× H200 | Same model, different backend — show architecture flexibility |
| 5. I2V pipeline | HunyuanVideo-1.5 I2V | 1× H200 | Image from step 1 → video |

#### Calendar Integration

Generate .ics file + Google Calendar link for the demo session using the `calendar-event` skill.

---

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **Cosmos3 OOM on 1 GPU** | Medium | Blocks demo | Bump to 2 GPUs with TP=2, or use `--enable-layerwise-offload` |
| **HunyuanImage vLLM-Omni DiT-only limitation** | Medium | Reduced quality | Phase 1 (DiT-only) is shipped; full AR+DiT (Phase 2) still in dev. Use Transformers path as fallback. |
| **FlashInfer JIT compilation takes 10+ min on first boot** | High | Slow cold boot | Pre-compile kernels during SIF build, or accept 10-min first boot |
| **vLLM-Omni `--omni` flag not in stable vLLM release** | Low | Won't start | Use `vllm/vllm-omni:v0.24.0` Docker image which bundles vLLM-Omni |
| **flex-block-attn missing in base SIF** | Medium | HunyuanVideo-1.5 won't use SSTA | Build custom Apptainer def file that installs it from GitHub |
| **cosmos-guardrail gated download** | Low | Guardrails disabled | Set `HF_TOKEN` env; or disable guardrails (non-critical for demo) |
| **ComfyUI regression** | Low | Existing models break | Branch logic is additive — ComfyUI path runs only when `backend_name != "vllm"` |

---

## File Change Summary

| File | Change | Lines |
|---|---|---|
| `gateway/llm_gateway/config.py` | Add `backend_name` to `ModelSpec` + parse from TOML | ~5 |
| `gateway/llm_gateway/main.py` | Branch image/video routes on `backend_name`; add video content route | ~40 |
| `pbs/_backends/vllm.sh` | Add `--omni` flag when `MODEL_TYPE` is image_gen/video_gen | ~10 |
| `pbs/worker.pbs` | Export `MODEL_TYPE` env var before sourcing backend script | ~3 |
| `models/hunyuan-image-3.toml` | New model config | ~35 |
| `models/cosmos3-t2i.toml` | New model config | ~35 |
| `models/hunyuan-video-1.5.toml` | New model config | ~35 |
| `gateway/tests/test_vllm_omni_backend.py` | New test file | ~80 |
| **Total** | | **~240 lines** |

---

## Open Questions

| # | Question | Owner | Decision needed before |
|---|---|---|---|
| 1 | Use BF16 or FP8 for HunyuanImage-3.0? BF16 needs 2 GPUs (TP=2), FP8 fits on 1 but not officially supported by vLLM-Omni | the operator | Phase 1 (SIF build) |
| 2 | Use `vllm-omni.sif` (general) or `vllm-omni-cosmos3.sif` (Cosmos3-specific) as the container for all 3 models? | the operator | Phase 1 |
| 3 | Pre-compile FlashInfer kernels during SIF build, or accept 10-min first-boot delay? | the operator | Phase 1 |
| 4 | Need separate I2V checkpoint for HunyuanVideo-1.5? (720p_t2v vs 720p_i2v are different files) | the operator | Phase 3 |
| 5 | SGLang path for Cosmos3 instead of vLLM-Omni? (SGLang is the production default for text models) | the operator | Phase 2 |

---

## Changelog

| Date | Change |
|---|---|
| 2026-07-15 | Initial plan created from model deployment research + gateway architecture analysis |
