# Image Generation Server Research: Serving Flux/SDXL/SD3.5 on H200

**Date:** 2026-07-13  
**Context:** llm-gateway, PBS/Torque cluster, Apptainer SIF containers, NVIDIA H200 (141GB VRAM), shared storage shared storage  
**Goal:** Find the best server for image generation models that the gateway can proxy to via SSH port-forwards

---

## Executive Summary

| Server | OpenAI-Compatible? | Flux.1-schnell | SDXL | SD3.5 | Container | Maintenance | Fit for the HPC centre |
|--------|-------------------|----------------|------|-------|-----------|-------------|--------------|
| **SGLang Diffusion** | ✅ Native `/v1/images/generations` | ✅ | ❌ (no native pipeline) | ✅ | Existing `sglang.sif` + `[diffusion]` extra | Active (LMSYS, very active) | **Best — zero new infra** |
| **Aquiles-Image** | ✅ Native `/v1/images/generations` | ✅ | ✅ (AutoPipeline) | ✅ | Docker image → Apptainer SIF | Active (weekly commits) | **Best alternative** |
| **ComfyUI** | ❌ Custom `/prompt` workflow JSON | ✅ | ✅ | ✅ | Community Docker | Active (huge ecosystem) | Overkill — needs translation layer |
| **AUTOMATIC1111** | ❌ Custom `/sdapi/v1/txt2img` | ❌ (no native Flux) | ✅ | ❌ | Community Docker | Slow maintenance | Not recommended |
| **openedai-images-flux** | ✅ | ✅ | ❌ | ❌ | Docker | **Archived** (Jan 2026) | Dead project |

### Recommendation

**Primary: SGLang Diffusion** — The existing `sglang.sif` container just needs the `[diffusion]` pip extra installed. It natively serves Flux.1 via OpenAI-compatible `/v1/images/generations`, uses the same `sglang serve` CLI the gateway already supports, and needs minimal changes to the existing `sglang.sh` backend launcher.

**Secondary (for SDXL/broader model support): Aquiles-Image** — A purpose-built OpenAI-compatible image gen server on FastAPI+Diffusers. Supports Flux, SD3.5, and SDXL (via AutoPipeline). Has prebuilt Docker images, `pip install` simplicity, and `/health` endpoint for readiness checks. Convert Docker → Apptainer SIF in one command.

---

## Detailed Analysis

### 1. SGLang Diffusion (RECOMMENDED)

**What it is:** SGLang's native diffusion serving engine, added in SGLang v0.4.0+ and actively developed by LMSYS. Uses the same `sglang serve` command with automatic model-type detection (checks for `model_index.json` with `_diffusers_version`).

**Documentation:** https://docs.sglang.io/docs/sglang-diffusion

#### 1.1 How to start as API server

```bash
# Install the diffusion extra (inside the container or during SIF build)
pip install "sglang[diffusion]" --prerelease=allow

# Serve Flux.1-schnell from a local path
sglang serve \
  --model-path /MODEL_STORE/llm-models/flux-schnell \
  --model-type diffusion \
  --host 0.0.0.0 \
  --port 30000
```

The `--model-type diffusion` flag forces diffusion mode (auto-detection also works for local dirs with `model_index.json`).

#### 1.2 API format

**Native OpenAI-compatible** — implements the full Images API under `/v1/images/`:

```bash
# Generate an image
curl -sS -X POST "http://localhost:30000/v1/images/generations" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A futuristic city at sunset, cyberpunk style",
    "size": "1024x1024",
    "n": 1,
    "response_format": "b64_json"
  }'

# Also supports: /v1/images/edits, GET /models, GET /v1/images/{id}/content
# Health check: GET /models (returns model info) or GET /health
```

Response follows the standard OpenAI format:
```json
{
  "created": 1720600000,
  "data": [{"b64_json": "iVBORw0KGgo..."}]
}
```

Also supports LoRA management via `/v1/set_lora`, `/v1/list_loras`, etc.

#### 1.3 Loading model from local path

```bash
# --model-path accepts both HF repo IDs and local directory paths
sglang serve --model-path /MODEL_STORE/llm-models/flux-schnell
```

The local directory must contain the standard diffusers layout (`model_index.json`, `transformer/`, `vae/`, `text_encoder/`, etc.). Auto-detection checks for `model_index.json` with `_diffusers_version`.

#### 1.4 Container availability

The existing `sglang.sif` in the the HPC centre cluster can be reused — it just needs the diffusion pip extra. Two options:

**Option A: Rebuild the SIF from the latest SGLang Docker image:**
```bash
# Pull the dev image (includes diffusion support)
docker pull lmsysorg/sglang:dev
apptainer build sglang-diffusion.sif docker://lmsysorg/sglang:dev

# Or build from a specific release
apptainer build sglang-diffusion.sif docker://lmsysorg/sglang:v0.5.6.post2
```

**Option B: Overlay install on existing SIF (non-persistent, per-job):**
```bash
# Inside the apptainer exec, before launching:
pip install "sglang[diffusion]" --prerelease=allow
```
This is fragile (pip writes to a read-only SIF's overlay). Better to rebuild.

#### 1.5 OpenAI compatibility

**✅ Native** — no translation layer needed. The gateway's existing `POST /v1/images/generations` route can proxy directly to SGLang's endpoint. The existing `demo_image_gen.py` and Open WebUI integration will work unchanged.

#### 1.6 Installation complexity inside Apptainer

**Low** — the SGLang Docker images already include the base. The `[diffusion]` extra adds `diffusers`, `transformers`, `accelerate`, etc. Building a new SIF from `lmsysorg/sglang:dev` is a single `apptainer build` command. The existing `sglang.sh` backend launcher already handles the `apptainer exec --nv` pattern, cache dirs, and env vars — only the launch command changes from `python3 -m sglang.launch_server` to `sglang serve`.

#### 1.7 Supported models (from compatibility matrix)

| Model Family | Model IDs |
|-------------|-----------|
| FLUX | `black-forest-labs/FLUX.1-dev`, `FLUX.1-schnell`, `FLUX.2-dev`, `FLUX.2-klein-4B/9B` |
| SD3/SD3.5 | `stabilityai/stable-diffusion-3-medium`, `sd-3.5-medium`, `sd-3.5-large` |
| Qwen-Image | `Qwen/Qwen-Image`, `Qwen-Image-2512`, `Qwen-Image-Edit` |
| Z-Image | `Tongyi-MAI/Z-Image`, `Z-Image-Turbo` |
| SANA | Various SANA models |
| **SDXL** | **Not natively supported** (no dedicated pipeline) |

#### 1.8 Performance optimizations available

- `SGLANG_CACHE_DIT_ENABLED=true` — Cache-DiT acceleration (up to 7.4x speedup)
- `--dit-cpu-offload`, `--text-encoder-cpu-offload`, `--vae-cpu-offload`
- `--ulysses-degree`, `--ring-degree` for sequence parallelism
- `--backend auto|sglang|diffusers` — choose backend engine
- `--num-gpus` for multi-GPU serving
- Benchmark on B200: FLUX.1-dev 1024x1024 in ~51s single-request, ~67s mean at concurrency 20

---

### 2. Aquiles-Image (BEST ALTERNATIVE for SDXL + broad model support)

**What it is:** A purpose-built, production-ready OpenAI-compatible image generation server built on FastAPI + Diffusers. Actively maintained (541 commits, last commit last week as of July 2026).

**Repository:** https://github.com/Aquiles-ai/Aquiles-Image  
**Docs:** https://aquiles-ai.github.io/aquiles-image-docs/  
**PyPI:** `pip install aquiles-image`  
**Docker:** `f4k3r22/aquiles-image:latest`

#### 2.1 How to start as API server

```bash
# Install
pip install aquiles-image

# Serve Flux.1-schnell
aquiles-image serve \
  --model "black-forest-labs/FLUX.1-schnell" \
  --host 0.0.0.0 \
  --port 5500 \
  --set-steps 4

# Serve SDXL via AutoPipeline
aquiles-image serve \
  --model "stabilityai/stable-diffusion-xl-base-1.0" \
  --auto-pipeline \
  --auto-pipeline-type t2i \
  --host 0.0.0.0 \
  --port 5500
```

#### 2.2 API format

**Native OpenAI-compatible:**

```bash
# Generate
curl -X POST "http://localhost:5500/images/generations" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "black-forest-labs/FLUX.1-schnell",
    "prompt": "a white siamese cat",
    "size": "1024x1024"
  }'

# Health check
curl http://localhost:5500/health
# Returns 200 when ready, 503 while loading

# Stats
curl http://localhost:5500/stats
```

Works with the official OpenAI Python client:
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:5500", api_key="not-needed")
result = client.images.generate(model="...", prompt="...", size="1024x1024")
```

#### 2.3 Loading model from local path

Aquiles-Image uses Diffusers' `from_pretrained()` under the hood, which accepts:
- HuggingFace repo IDs (downloads to HF cache)
- Local directory paths (standard diffusers layout)

```bash
# Point HF_HOME to the shared storage cache so models load from local cache
export HF_HOME=/MODEL_STORE/.cache/huggingface
aquiles-image serve --model "black-forest-labs/FLUX.1-schnell" --host 0.0.0.0 --port 5500
```

For models downloaded to a flat directory:
```bash
# The --model arg accepts any path that diffusers' from_pretrained can load
aquiles-image serve --model "/MODEL_STORE/llm-models/flux-schnell" --host 0.0.0.0 --port 5500
```

#### 2.4 Container availability

**Prebuilt Docker image:** `f4k3r22/aquiles-image:latest` (CUDA 13.0, Ubuntu 22.04)

```bash
# Convert to Apptainer SIF
apptainer build aquiles-image.sif docker://f4k3r22/aquiles-image:latest

# Or build from source
git clone https://github.com/Aquiles-ai/Aquiles-Image.git
cd Aquiles-Image
docker build -f docker/Dockerfile.image -t aquiles-image .
apptainer build aquiles-image.sif docker-daemon://aquiles-image:latest
```

The Dockerfile is based on `nvidia/cuda:13.0.0-base-ubuntu22.04`, installs Python 3.12, PyTorch 2.9, diffusers 0.38.0, transformers 5.12.1, flash-attention 3, and aquiles-image 0.7.3.

#### 2.5 OpenAI compatibility

**✅ Native** — implements `/images/generations` and `/images/edits` following the OpenAI API spec. The gateway can proxy directly. The `/health` endpoint returns 200/503, perfect for the worker's readiness check.

#### 2.6 Installation complexity inside Apptainer

**Low-Medium** — `pip install aquiles-image` in a CUDA container. The prebuilt Docker image converts to SIF in one command. Key considerations:
- Requires CUDA 13.0+ (H200 is fine)
- Needs flash-attention wheel for the Hopper architecture
- The Docker entrypoint is just `exec "$@"` — clean for Apptainer
- Volumes for HF cache: bind `/MODEL_STORE/.cache/huggingface` → `/root/.cache/huggingface`

#### 2.7 Supported models

18+ image models natively: FLUX.1-dev/schnell, FLUX.2-dev, SD3.5 medium/large/turbo, Qwen-Image, Z-Image, GLM-Image, and more. Plus **any** diffusers-compatible model via AutoPipeline (SDXL, SD 1.5, etc.).

---

### 3. ComfyUI (NOT RECOMMENDED for this use case)

**What it is:** Node-based image generation UI with an API mode. Huge ecosystem of custom nodes, workflows, and community support.

#### 3.1 How to start as API server

```bash
python main.py --listen 0.0.0.0 --port 8188 --headless
# --headless disables the web UI, keeping only the API
```

#### 3.2 API format

**Custom workflow JSON** — NOT OpenAI-compatible:

```bash
# Submit a workflow
curl -X POST "http://localhost:8188/prompt" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": { ... complex workflow JSON with node IDs, class types, inputs ... },
    "client_id": "some-uuid"
  }'

# Poll for results
curl "http://localhost:8188/history/{prompt_id}"
# Then download from /view?filename=...
```

The workflow JSON is a serialized graph of nodes (CheckpointLoader, CLIPTextEncode, KSampler, VAEDecode, SaveImage, etc.). Each model requires a different workflow. You'd need to design and export workflows from the GUI first.

#### 3.3 Loading model from local path

Via `extra_model_paths.yaml`:
```yaml
# extra_model_paths.yaml
shared_models:
    base_path: /MODEL_STORE/llm-models
    checkpoints: flux-schnell/
    vae: flux-schnell/vae/
    unet: flux-schnell/transformer/
    clip: flux-schnell/text_encoder/
```

Or bind-mount into `ComfyUI/models/`.

#### 3.4 Container availability

Community Docker images exist (e.g., `yanwk/comfyui-boot`, `comfyui/comfyui`). Not officially maintained as a Docker image.

#### 3.5 OpenAI compatibility

**❌ No** — requires a translation layer. The gateway would need to:
1. Accept OpenAI `/v1/images/generations` requests
2. Translate to a ComfyUI workflow JSON (different per model)
3. POST to `/prompt`
4. Poll `/history/{id}` for completion
5. Download and re-encode the image

This is ~200-300 lines of adapter code and adds latency from polling.

#### 3.6 Why not recommended

- Custom API format requires a translation layer (significant gateway work)
- Polling-based async model adds latency vs. SGLang's synchronous response
- Workflow JSON varies per model — maintenance burden
- Overkill for simple text-to-image generation (ComfyUI's strength is complex multi-node pipelines)

---

### 4. AUTOMATIC1111 (NOT RECOMMENDED)

#### 4.1-4.6 Summary

- **API server:** `./webui.sh --api --listen --xformers` (or `--api-only` in forks)
- **API format:** Custom `/sdapi/v1/txt2img`, `/sdapi/v1/img2img` — NOT OpenAI-compatible
- **Local model:** Place in `models/Stable-diffusion/` directory
- **Container:** Community Docker images exist
- **OpenAI compatible:** ❌ No — needs translation layer
- **Flux support:** ❌ No native Flux support (requires Forge fork or extensions)
- **SD3.5 support:** ❌ Limited
- **Maintenance:** Slow — the main repo hasn't had major updates; community moved to Forge/reForge

**Not recommended** because: no native Flux support, custom API needs translation, and the project is in maintenance mode.

---

### 5. openedai-images-flux / openedai-images (DEAD)

- **matatonic/openedai-images-flux:** Archived January 2026, 2 years since last commit
- **jannikstdl/openedai-images:** Fork, also 2 years stale, 0 stars, no commits

Both were OpenAI-compatible Flux servers built on Diffusers, but are abandoned. **Not recommended.**

---

## Implementation Recommendation for llm-gateway

### Option A: SGLang Diffusion (fastest path, reuse existing infra)

The existing `sglang.sh` backend launcher already handles the full Apptainer lifecycle. The only changes needed:

1. **Rebuild the SIF** with the diffusion extra:
```bash
apptainer build sglang-diffusion.sif docker://lmsysorg/sglang:dev
# Or pull a specific tag
apptainer build sglang-diffusion.sif docker://lmsysorg/sglang:v0.5.6.post2
```

2. **Modify `sglang.sh`** (or create `sglang-diffusion.sh`) to change the launch command:
```bash
# Current (LLM mode):
python3 -m sglang.launch_server --model-path "${WEIGHTS_DIR}" ...

# New (diffusion mode):
sglang serve --model-path "${WEIGHTS_DIR}" --model-type diffusion --host 0.0.0.0 --port "${PORT}"
```

3. **Update `worker.pbs`** backend validation regex to accept `sglang-diffusion`:
```bash
# In _validate:
_validate "backend.name" "${BACKEND}" '^(vllm|sglang|sglang-diffusion|trtllm)$'
```

4. **Model TOML** (`models/flux-schnell.toml`):
```toml
[backend]
name = "sglang-diffusion"
container = "/usr/local/containers/sglang-diffusion.sif"
```

5. **Gateway readiness check** stays the same: `curl /v1/models` returns 200 when ready.

**Effort: ~2-4 hours** (rebuild SIF + create backend launcher + test)

### Option B: Aquiles-Image (for SDXL + broader model support)

1. **Build SIF from Docker:**
```bash
apptainer build aquiles-image.sif docker://f4k3r22/aquiles-image:latest
```

2. **Create `aquiles.sh` backend launcher** (peer of `sglang.sh`):
```bash
# Key launch command:
apptainer exec --nv --cleanenv \
    --bind /MODEL_STORE:/MODEL_STORE \
    --bind /SHARED_STORAGE:/SHARED_STORAGE \
    --env HF_HOME=/MODEL_STORE/.cache/huggingface \
    --env PYTHONNOUSERSITE=1 \
    aquiles-image.sif \
    aquiles-image serve \
        --model "${WEIGHTS_DIR}" \
        --host 0.0.0.0 \
        --port "${PORT}" \
        --set-steps 4
```

3. **Readiness check:** `curl /health` returns 200 when ready (simpler than SGLang's `/v1/models`).

4. **Gateway routes:** No changes — Aquiles-Image exposes `/images/generations` natively. The gateway's existing image gen route can proxy directly.

**Effort: ~4-8 hours** (build SIF + create backend launcher + test)

### Recommended hybrid approach

- **Flux.1-schnell:** Use SGLang Diffusion (reuse existing infra, best performance with Cache-DiT)
- **SDXL (if needed later):** Use Aquiles-Image (SGLang Diffusion doesn't support SDXL natively)

This matches the gateway's design principle of "best server for each modality" — SGLang for Flux (optimized kernel stack), Aquiles-Image for SDXL (AutoPipeline support).

---

## API Examples (for gateway proxy testing)

### SGLang Diffusion
```bash
# Health
curl http://worker:30000/models

# Generate
curl -X POST http://worker:30000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A futuristic city at sunset",
    "size": "1024x1024",
    "n": 1,
    "response_format": "b64_json"
  }'
```

### Aquiles-Image
```bash
# Health
curl http://worker:5500/health

# Generate
curl -X POST http://worker:5500/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "black-forest-labs/FLUX.1-schnell",
    "prompt": "A futuristic city at sunset",
    "size": "1024x1024"
  }'
```

---

## Key Decision Factors

| Factor | SGLang Diffusion | Aquiles-Image |
|--------|-----------------|---------------|
| Reuses existing container infra | ✅ (sglang.sh pattern) | ❌ (new container) |
| OpenAI-compatible API | ✅ `/v1/images/generations` | ✅ `/images/generations` |
| Flux.1-schnell support | ✅ Native pipeline | ✅ Native pipeline |
| SDXL support | ❌ No native pipeline | ✅ AutoPipeline |
| SD3.5 support | ✅ Native pipeline | ✅ Native pipeline |
| Health/readiness endpoint | `GET /models` or `/v1/models` | `GET /health` (200/503) |
| Performance optimizations | Cache-DiT, CPU offload, SP, custom kernels | Batching, multi-GPU dist inference |
| LoRA support | ✅ Dynamic load/unload via API | ✅ Via JSON config at startup |
| Maintenance activity | Very active (LMSYS, 30k+ stars) | Active (weekly commits) |
| SIF build complexity | 1 command from Docker | 1 command from Docker |
| Backend launcher complexity | Modify existing sglang.sh | New aquiles.sh (~similar to sglang.sh) |
