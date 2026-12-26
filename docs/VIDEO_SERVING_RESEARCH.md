# Video Generation Serving on H200 GPUs — Research Report

**Date:** July 2026  
**Context:** llm-gateway at `/workspace/CHECKOUT_ROOT/llm-gateway/`  
**Hardware:** 25 nodes × 8 NVIDIA H200 GPUs (141 GB VRAM each), PBS/Torque, Apptainer containers

---

## Executive Summary

**Recommendation: vLLM-Omni (v0.24.x) as primary, ComfyUI as fallback/advanced workflows.**

vLLM-Omni provides an OpenAI-compatible **async video API** (`/v1/videos` → poll → `/v1/videos/{id}/content`) with first-class support for Wan2.1/2.2, LTX-2/2.3, HunyuanVideo 1.5, and Cosmos3. It has an official Docker image (`vllm/vllm-omni:v0.24.0`), runs on H100/H200, and the gateway's existing proxy architecture maps directly — no gateway code changes needed for async polling, just new routes.

ComfyUI is a viable alternative for complex pipelines (ControlNet, chaining, CogVideoX/Mochi which vLLM-Omni doesn't support), but its API is workflow-JSON-based and requires a translation adapter. The existing `comfyui.sh` backend and `build_comfyui_sif.def` are already partially built.

---

## Option 1: vLLM-Omni (RECOMMENDED)

### What it is
An official vLLM project extension (`vllm-project/vllm-omni`) for omni-modality serving — text, image, video, audio. Extends vLLM's AR engine to diffusion transformers (DiT). Current version: **v0.24.1** (5.5k GitHub stars, actively maintained, releases monthly).

### API Format — OpenAI-compatible async video API

**Endpoints:**

| Endpoint | Method | Description |
|---|---|---|
| `/v1/videos` | POST | Create async video generation job (multipart/form-data) |
| `/v1/videos/sync` | POST | Synchronous generation — blocks, returns raw video bytes |
| `/v1/videos/{video_id}` | GET | Poll job status and metadata |
| `/v1/videos` | GET | List stored video jobs |
| `/v1/videos/{video_id}/content` | GET | Download generated MP4 |
| `/v1/videos/{video_id}` | DELETE | Delete job and stored output |

**Async flow (submit → poll → download):**
```bash
# 1. Submit job
resp=$(curl -s http://localhost:8091/v1/videos \
  -F "prompt=A cinematic tracking shot of a mountain lake at sunrise" \
  -F "width=1280" \
  -F "height=720" \
  -F "num_frames=80" \
  -F "fps=16" \
  -F "num_inference_steps=40")
# → {"id": "video-123", "status": "queued", "created_at": 1701234567}

video_id=$(echo "$resp" | jq -r '.id')

# 2. Poll until status == "completed"
curl -s "http://localhost:8091/v1/videos/${video_id}" | jq .
# → {"id": "video-123", "status": "completed", ...}

# 3. Download the MP4
curl -L "http://localhost:8091/v1/videos/${video_id}/content" -o output.mp4
```

**Key request parameters (multipart/form-data):**
- `prompt` (string, required) — text prompt
- `width`, `height` (integer) — output dimensions
- `num_frames` (integer) — number of generated frames
- `fps` (integer) — output FPS
- `num_inference_steps` (integer) — diffusion steps
- `guidance_scale` (number) — CFG guidance
- `seed` (integer) — random seed
- `negative_prompt` (string)
- `input_reference` (file upload) — reference image/video for I2V/V2V
- `image_reference` / `video_reference` (JSON string) — URL or base64 references
- `audio_reference` (JSON string) — for speech-to-video
- `lora` (JSON string) — LoRA configuration
- `enable_frame_interpolation` (boolean) + `frame_interpolation_exp` (integer)
- `extra_params` (JSON string) — model-specific parameters
- `generate_sound` (boolean) — for models that support audio generation

### How to start as a server

```bash
# Install (Python 3.12)
uv pip install vllm==0.24.0 --torch-backend=auto
uv pip install vllm-omni

# Start server
vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers --omni --port 8091
```

**Docker launch (verified on 2× H100):**
```bash
docker run --runtime nvidia --gpus 2 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --env "HF_TOKEN=***" \
    -p 8091:8091 \
    --ipc=host \
    vllm/vllm-omni:v0.24.0 \
    vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers --omni --port 8091
```

**Apptainer for HPC:**
```bash
apptainer pull vllm-omni.sif docker://vllm/vllm-omni:v0.24.0
apptainer run --nv vllm-omni.sif \
    vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers --omni --port 8091
```

**Storage path for generated videos:**
```bash
export VLLM_OMNI_SERVER_STORAGE__PATH=/var/tmp/vllm-omni-videos
```

### Supported video models (NVIDIA GPU — all confirmed ✅)

| Architecture | Models | Example HF Models |
|---|---|---|
| WanPipeline | Wan2.1-T2V, Wan2.2-T2V, Wan2.2-TI2V | Wan-AI/Wan2.1-T2V-1.3B-Diffusers, Wan-AI/Wan2.1-T2V-14B-Diffusers, Wan-AI/Wan2.2-T2V-A14B-Diffusers |
| WanImageToVideoPipeline | Wan2.2-I2V | Wan-AI/Wan2.2-I2V-A14B-Diffusers |
| Wan22S2VPipeline | Wan2.2-S2V (speech-to-video) | Wan-AI/Wan2.2-S2V-14B |
| Wan22VACEPipeline | Wan2.1-VACE, Wan2.2-VACE | Wan-AI/Wan2.1-VACE-1.3B-diffusers, Wan-AI/Wan2.1-VACE-14B-diffusers |
| LTX2Pipeline | LTX-2-T2V | Lightricks/LTX-2 |
| LTX2ImageToVideoPipeline | LTX-2-I2V | Lightricks/LTX-2 |
| LTX2TwoStagesPipeline | LTX-2-T2V (distilled) | rootonchair/LTX-2-19b-distilled |
| LTX23Pipeline | LTX-2.3-T2V | dg845/LTX-2.3-Diffusers |
| LTX23ImageToVideoPipeline | LTX-2.3-I2V | dg845/LTX-2.3-Diffusers |
| HunyuanVideo15Pipeline | HunyuanVideo-1.5-T2V | hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v, ...720p_t2v |
| HunyuanVideo15ImageToVideoPipeline | HunyuanVideo-1.5-I2V | hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v, ...720p_i2v |
| Cosmos3OmniDiffusersPipeline | Cosmos3 T2I/T2V/I2V/V2V + sound | nvidia/Cosmos3-Nano, nvidia/Cosmos3-Super |
| HeliosPipeline | Helios | BestWishYsh/Helios-Base, Helios-Mid, Helios-Distilled |
| MagiHumanPipeline | MagiHuman | SII-GAIR/daVinci-MagiHuman-Base-1080p |

**NOT supported by vLLM-Omni:** CogVideoX, Mochi-1, Open-Sora. Use ComfyUI or diffusers for those.

### Async support
✅ **Native async.** POST `/v1/videos` returns immediately with a job ID. Poll `GET /v1/videos/{id}` for status. Download from `GET /v1/videos/{id}/content`. Also has `/v1/videos/sync` for blocking generation.

### Container availability
✅ **Official Docker image:** `vllm/vllm-omni:v0.24.0` on Docker Hub. Apptainer-compatible via `apptainer pull docker://vllm/vllm-omni:v0.24.0`.

### Video retrieval
`GET /v1/videos/{video_id}/content` — downloads raw MP4 bytes. Not base64, not a URL — direct binary download.

### VRAM requirements (H200 = 141 GB)

| Model | Params | Min VRAM (480p) | VRAM (720p) | Weights Size | H200 fit? |
|---|---|---|---|---|---|
| Wan2.1 1.3B | 1.3B | 8 GB | 16 GB | ~6 GB | ✅ 1 GPU |
| Wan2.1 14B | 14B | 24 GB | 40 GB+ | ~54 GB | ✅ 1 GPU |
| Wan2.2 T2V A14B | 14B | 24 GB | 40 GB+ | ~54 GB | ✅ 1 GPU |
| LTX-2/2.3 | 2B | 8 GB | 12 GB | ~6-8 GB | ✅ 1 GPU |
| HunyuanVideo 1.5 | 8.3B | 14 GB (offload) | ~24 GB | ~45 GB (FP8) | ✅ 1 GPU |
| HunyuanVideo 13B | 13B | 24 GB | 40 GB+ | ~87 GB | ✅ 1 GPU |
| Cosmos3 | varies | varies | varies | varies | ✅ 1+ GPU |

All models fit comfortably on a single H200 (141 GB). Multi-GPU via tensor/sequence parallelism for faster generation.

### Latency on H200 (single GPU, estimates)

| Model | 480p / 5s | 720p / 5s |
|---|---|---|
| LTX-Video | ~30s | ~2 min |
| Wan2.1 1.3B | ~20s | ~3 min |
| Wan2.1 14B | ~5 min | ~15 min |
| HunyuanVideo 13B | ~15 min | ~45 min |

With 8× H200 sequence parallelism: 3–5× additional speedup. HunyuanVideo 720p 5s: ~3–5 min on 8× H200.

---

## Option 2: ComfyUI (Alternative / Advanced Workflows)

### What it is
Node-based visual workflow engine for generative AI. Supports ALL major video models through custom nodes. Has a REST API for headless operation. Already partially integrated in the gateway (`comfyui.sh` backend, `build_comfyui_sif.def`).

### API Format — Workflow JSON submission

**Endpoints:**

| Endpoint | Method | Description |
|---|---|---|
| `/prompt` | POST | Submit workflow JSON for async execution, returns `prompt_id` |
| `/prompt` | GET | Retrieve current queue status |
| `/history/{prompt_id}` | GET | Retrieve execution results (empty if not done) |
| `/history` | GET | Retrieve all history |
| `/view` | GET | Retrieve output file by filename + subfolder + type |
| `/upload/image` | POST | Upload input image/mask |
| `/system_stats` | GET | Health check (system info, VRAM, devices) |
| `/queue` | GET | Current execution queue state |
| `/queue` | POST | Manage queue (clear pending/running) |
| `/interrupt` | POST | Stop current workflow execution |
| `/object_info` | GET | List all available node types and their schemas |
| `/ws` | WebSocket | Real-time execution progress updates |
| `/free` | POST | Free memory by unloading models |

**Async flow (submit → poll → retrieve):**
```bash
# 1. Submit workflow JSON
resp=$(curl -s http://localhost:8188/prompt \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": { ... workflow JSON ... },
    "client_id": "my-client"
  }')
# → {"prompt_id": "abc-123", "number": 1, "node_errors": {}}

prompt_id=$(echo "$resp" | jq -r '.prompt_id')

# 2. Poll history until results appear
curl -s "http://localhost:8188/history/${prompt_id}"
# → {} if still running
# → {"abc-123": {"outputs": {"node_id": {"videos": [{"filename": "output.mp4", "subfolder": "", "type": "output"}]}}}} when done

# 3. Retrieve the video file
curl -s "http://localhost:8188/view?filename=output.mp4&subfolder=&type=output" -o output.mp4
```

### How to start as a server

```bash
# Install ComfyUI
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
pip install -r requirements.txt

# Start server
python main.py --listen 0.0.0.0 --port 8188 --gpu-only
```

**Docker:**
```bash
docker run --runtime nvidia --gpus all \
    -v ./models:/comfy/models \
    -v ./output:/comfy/output \
    -v ./input:/comfy/input \
    -p 8188:8188 \
    yanwk/comfyui-boot:latest
```

**Apptainer SIF (already built in gateway — see `pbs/build_comfyui_sif.def`):**
```bash
apptainer build comfyui.sif pbs/build_comfyui_sif.def
apptainer run --nv comfyui.sif
# → runs /opt/comfyui-entrypoint.sh which calls:
#   python3 main.py --listen 0.0.0.0 --port ${COMFYUI_PORT:-8188} --gpu-only
```

### Supported video models (via custom nodes)
- ✅ **Wan2.1/2.2** — native ComfyUI support (built-in nodes)
- ✅ **LTX-Video / LTX-2** — `Lightricks/ComfyUI-LTXVideo` + native nodes
- ✅ **HunyuanVideo** — `kijai/ComfyUI-HunyuanVideoWrapper`
- ✅ **CogVideoX** — community nodes
- ✅ **Mochi-1** — community nodes
- ✅ **All image models** (Flux, SDXL, SD3.5) — same server

### Async support
✅ **Async by design.** `POST /prompt` queues the workflow and returns immediately. Poll `GET /history/{id}` until results appear. WebSocket `/ws` provides real-time progress.

### Container availability
✅ Multiple Docker images: `yanwk/comfyui-boot`, `ai-dock/comfyui`, `mmartial/comfyui-nvidia-docker`. Gateway already has `build_comfyui_sif.def` for Apptainer.

### Video retrieval
`GET /view?filename=...&subfolder=...&type=output` — downloads the file directly (binary). The history endpoint tells you the filename.

### Pros vs vLLM-Omni
- Supports ALL video models (including CogVideoX, Mochi — which vLLM-Omni doesn't)
- Also serves image generation (Flux, SDXL, SD3.5)
- Complex pipelines: ControlNet, LoRA chaining, upscaling, multi-step workflows
- Already partially integrated in the gateway

### Cons vs vLLM-Omni
- API is workflow-JSON-based — requires a translation adapter to expose a clean REST API
- No OpenAI-compatible endpoint out of the box
- Less standardized request/response schema
- Workflow JSON must be constructed per-model (each model has different node graph)

---

## Option 3: Diffusers + Custom FastAPI Wrapper

### What it is
Use HuggingFace `diffusers` library directly, wrapped in a custom FastAPI server. Most flexible for research, least production-ready.

### API Format — Custom (you design it)
No standard API. You'd build something like:
```python
@app.post("/v1/video/generate")
async def generate(prompt: str, width: int = 832, height: int = 480, ...):
    # Submit to background task queue
    task_id = str(uuid4())
    background_tasks.add_task(run_generation, task_id, prompt, ...)
    return {"task_id": task_id, "status": "queued"}

@app.get("/v1/video/status/{task_id}")
async def status(task_id: str):
    return tasks.get(task_id, {"status": "not_found"})

@app.get("/v1/video/download/{task_id}")
async def download(task_id: str):
    return FileResponse(f"/output/{task_id}.mp4")
```

### How to start
```python
from diffusers import WanPipeline
from diffusers.utils import export_to_video
import torch

pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=torch.bfloat16)
pipe.to("cuda")
```

### Supported models
All models with diffusers pipeline support: Wan2.1/2.2, HunyuanVideo, CogVideoX, LTX-Video, Mochi-1.

### Async support
❌ **Must build yourself.** Diffusers is a library, not a server. You'd need to implement async task queue (Celery, asyncio background tasks, etc.), polling, storage, and cleanup.

### Container availability
❌ **No official container.** Must build from `nvidia/cuda` base image + pip install diffusers + your FastAPI code.

### Verdict
Only choose this if you need maximum customization and are willing to build+maintain the entire serving infrastructure. vLLM-Omni already does this better for most models.

---

## Comparison Matrix

| Feature | vLLM-Omni | ComfyUI | Diffusers + FastAPI |
|---|---|---|---|
| **API format** | OpenAI-compatible REST | Workflow JSON REST | Custom (you build) |
| **Async support** | ✅ Native (submit/poll/download) | ✅ Native (queue/history/view) | ❌ Must build |
| **Sync endpoint** | ✅ `/v1/videos/sync` | ❌ (always async) | You decide |
| **Wan2.1/2.2** | ✅ | ✅ | ✅ |
| **LTX-2/2.3** | ✅ | ✅ | ✅ |
| **HunyuanVideo 1.5** | ✅ | ✅ | ✅ |
| **CogVideoX** | ❌ | ✅ | ✅ |
| **Mochi-1** | ❌ | ✅ | ✅ |
| **Image generation** | ✅ (FLUX, SD, etc.) | ✅ (all models) | ✅ |
| **Multi-GPU** | ✅ (tensor parallelism) | ✅ (via workflow) | Manual (torchrun) |
| **Official Docker** | ✅ `vllm/vllm-omni` | Community images | ❌ |
| **Apptainer-ready** | ✅ `apptainer pull docker://` | ✅ (existing SIF def) | ❌ |
| **Actively maintained** | ✅ Monthly releases | ✅ Very active | ✅ (diffusers lib) |
| **Gateway integration** | Easy (same as vLLM) | Medium (needs adapter) | Hard (build everything) |
| **Video retrieval** | Binary download | Binary download via /view | You decide |

---

## Recommendation for llm-gateway

### Primary: vLLM-Omni for video generation

**Why:** The gateway already proxies to vLLM workers via PBS. vLLM-Omni uses the same `vllm serve` command with `--omni` flag. The async `/v1/videos` API maps perfectly to the gateway's needs:

1. **Gateway proxy is modality-agnostic** — `proxy_passthrough()` forwards raw HTTP bytes. No changes needed to proxy code.
2. **Same container pattern** — `apptainer pull docker://vllm/vllm-omni:v0.24.0` → run in PBS job
3. **Async by default** — POST returns immediately, poll for status, download MP4. No long-held connections.
4. **H200 is massive overkill** — all models fit on a single GPU (141 GB). Can run multiple model instances per node.

### Gateway integration plan

**Step 1: New model TOML** (`models/wan2.1-t2v.toml`)
```toml
[model]
name           = "wan2.1-t2v"
display_name   = "Wan2.1 Text-to-Video (14B)"
model_type     = "video_gen"
hf_repo        = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
parameters_b   = 14
dtype          = "bf16"
weights_dir    = "/SCRATCH_STORE/llm-models/wan2.1-t2v-14b"

[backend]
name           = "vllm"              # reuse existing vllm backend
container      = "/usr/local/containers/vllm-omni.sif"

[pbs]
project        = "PBS_PROJECT"
queue          = "SCHEDULER_QUEUE"
nodes          = 1
gpus_per_node  = 1                   # all video models fit on 1 H200
ncpus          = 12
mem            = "100gb"
walltime       = "04:00:00"

[backend_args]
tensor_parallel_size   = 1
extra_serve_args       = "--omni"    # enables video API

[gateway]
idle_timeout_minutes   = 30
served_model_name      = "wan2.1-t2v"
```

**Step 2: Add video routes to gateway** (`main.py`)
```python
@app.post("/v1/videos")
async def create_video(request: Request):
    """Async video generation — submit job, return task ID."""
    return await _handle(request, "v1/videos")

@app.get("/v1/videos/{video_id}")
async def get_video_status(video_id: str, request: Request):
    """Poll video job status."""
    return await _handle(request, f"v1/videos/{video_id}")

@app.get("/v1/videos/{video_id}/content")
async def get_video_content(video_id: str, request: Request):
    """Download generated video."""
    return await _handle(request, f"v1/videos/{video_id}/content")

@app.delete("/v1/videos/{video_id}")
async def delete_video(video_id: str, request: Request):
    """Delete video job."""
    return await _handle(request, f"v1/videos/{video_id}")
```

**Step 3: Build vLLM-Omni SIF**
```bash
apptainer pull vllm-omni.sif docker://vllm/vllm-omni:v0.24.0
```

**Step 4: Modify vllm.sh backend** to pass `--omni` flag when `model_type == "video_gen"`.

### Recommended models to deploy first

| Priority | Model | HF Repo | Why |
|---|---|---|---|
| 1st | LTX-2 | `Lightricks/LTX-2` | Fastest (30s for 5s 480p), up to 2-min videos, only 8 GB VRAM |
| 2nd | Wan2.1 14B T2V | `Wan-AI/Wan2.1-T2V-14B-Diffusers` | Best quality, Apache 2.0, strong I2V |
| 3rd | Wan2.1 1.3B T2V | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Lightweight, fast (20s for 5s 480p) |
| 4th | HunyuanVideo 1.5 | `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v` | Top quality, FP8 fits in 24 GB |

### Fallback: ComfyUI for CogVideoX / Mochi / complex pipelines

If CogVideoX or Mochi-1 are needed (not supported by vLLM-Omni), or for advanced pipelines (ControlNet, multi-step workflows), use the ComfyUI backend that's already partially built. The gateway would need a translation adapter to convert a clean REST request into ComfyUI workflow JSON.

---

## References

- vLLM-Omni docs: https://docs.vllm.ai/projects/vllm-omni/en/stable/serving/videos_api/
- vLLM-Omni GitHub: https://github.com/vllm-project/vllm-omni (v0.24.1, 5.5k stars)
- vLLM-Omni Docker: https://hub.docker.com/r/vllm/vllm-omni/tags
- ComfyUI API routes: https://docs.comfy.org/development/comfyui-server/comms_routes
- ComfyUI API examples: https://docs.comfy.org/development/comfyui-server/api-examples
- Existing gateway skill: `serving-video-models` (loaded with `skill_view`)
- Existing gateway code: `/workspace/CHECKOUT_ROOT/llm-gateway/` (comfyui.sh, build_comfyui_sif.def, main.py, config.py, proxy.py)
