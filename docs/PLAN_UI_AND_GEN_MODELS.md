# Plan: Admin Console UI Views + Image/Video Generation Feasibility

**Status:** Draft — July 2026
**Author:** Gateway development

---

## Part A: Admin Console UI — New Views

### A.1 Current state

The admin console at `/admin` is a single-page HTML/JS app (no external
assets, dark theme, ~200 lines of JS). It currently shows:

- ✅ Group budgets table
- ✅ Serving policy editor (idle, walltime, placement, perpetual)
- ✅ Usage table (by user/model/day, time-windowed)
- ✅ Token management (issue/revoke)
- ✅ Live workers table (with stop button)

**Missing (flagged in code review):**

1. Role dropdown only has `member` and `owner` — missing `admin`
2. No groups management view (create/delete — SA only)
3. No metrics dashboard view (usage by model/user, latency, backend info)
4. No model overrides view (set/clear per-group overrides)
5. No models-with-backend-info view

All backend API endpoints for these views already exist and are tested.

### A.2 Plan: Fix role dropdown (5 min)

**File:** `webadmin.py` line 633

```html
<!-- Current -->
<select id="nrole"><option selected>member</option><option>owner</option></select>

<!-- Fixed -->
<select id="nrole">
  <option value="member" selected>member</option>
  <option value="admin">admin (TA)</option>
  <option value="owner">owner</option>
</select>
```

### A.3 Plan: Add tab navigation

Replace the single-scroll layout with a tab bar to organize the new views:

```
[ Overview ] [ Groups ] [ Models ] [ Metrics ] [ Tokens ] [ Workers ]
```

- **Overview** — existing group budgets + serving policy + usage (current page)
- **Groups** — group management (SA: create/delete; owners: view own)
- **Models** — model list with backend info + overrides editor
- **Metrics** — dashboard with usage charts, latency, worker stats
- **Tokens** — existing token management (moved to its own tab)
- **Workers** — existing live workers table (moved to its own tab)

Implementation: Add a `showTab(name)` JS function that hides all
`<div class="tab">` elements and shows the selected one. Each tab fetches
its own data on activation.

### A.4 Plan: Groups view (SA-only)

```
┌─────────────────────────────────────────────────────────────┐
│ Groups Management                              [super admin] │
├─────────────────────────────────────────────────────────────┤
│ [+ Create Group]                                             │
│                                                               │
│ Group        PBS Project    Queue   Models        Members  Budget │
│ gateway-admin   PBS_PROJECT     SCHEDULER_QUEUE  glm-5.2       3        ∞    │
│ demo-lab     PBS_PROJECT     SCHEDULER_QUEUE  gemma, qwen   6        12%  │
│ course-102       PBS_PROJECT_COURSE     SCHEDULER_QUEUE  glm-5.2       0        0%   │
│                                                               │
│ [Delete] (non-default groups only, confirm dialog)           │
└─────────────────────────────────────────────────────────────┘
```

**Create dialog:**
```
Group name:     [___________]
PBS project:    [___________]
Queue:          [SCHEDULER_QUEUE ▼]
SSH user:       [CLUSTER_USER]
SSH key:        [(optional)]
Max monthly tok:[0 = unlimited]
Models:         [glm-5.2, qwen3.5-9b]
Idle timeout:   [60] minutes
Walltime:       [HH:MM:SS]
Placement:      [separate ▼]
```

**API calls:**
- `GET /v1/admin/groups` — list
- `POST /v1/admin/groups` — create
- `DELETE /v1/admin/groups/{name}` — delete (confirm dialog, block on gateway-admin)

**Visibility:** Tab visible only to super admins. Owners/admins don't see it.

### A.5 Plan: Models view with overrides

```
┌─────────────────────────────────────────────────────────────┐
│ Models                                                       │
├─────────────────────────────────────────────────────────────┤
│ Model            Backend   Dtype  Params  Context  GPUs  TP  │
│ glm-5.2          sglang    fp8    753B    512K     8     8   │
│ glm-5.2-vllm     vllm      fp8    753B    128K     8     8   │
│ qwen3.5-9b       sglang    bf16   9B      32K      1     1   │
│ qwen3.5-9b-vllm  vllm      bf16   9B      32K      1     1   │
│ qwen3.5-27b      sglang    fp8    27B     128K     2     2   │
│ gemma-4-31b      sglang    bf16   31B     32K      1     1   │
│                                                               │
│ Available backends: [sglang] [vllm]                           │
│                                                               │
│ ── Overrides for demo-lab ────────────────────────────────── │
│ Model: qwen3.5-9b   [Edit] [Clear]                           │
│   max_model_len: 16384                                       │
│   custom_args: --enable-prefix-caching                       │
│   ⚠ applied: false — not yet consumed by worker.pbs          │
└─────────────────────────────────────────────────────────────┘
```

**Override editor dialog:**
```
Model: qwen3.5-9b
Group: demo-lab (locked to caller's group for non-SA)

Override fields (key=value, one per line):
  max_model_len = 16384
  gpu_memory_utilization = 0.90
  custom_args = --enable-prefix-caching

[Save]  [Cancel]
```

**API calls:**
- `GET /v1/admin/models` — list with backend info + overrides
- `PUT /v1/admin/models/{model}/overrides` — set
- `DELETE /v1/admin/models/{model}/overrides` — clear

**Visibility:** All owner/admin roles. Non-SA only sees own group's overrides.

### A.6 Plan: Metrics dashboard view

```
┌─────────────────────────────────────────────────────────────┐
│ Metrics Dashboard                          Last 7 days ▼     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│ Workers: 5 total (5 warm, 0 cold)                           │
│   gateway-admin: 3    demo-lab: 2                              │
│                                                              │
│ ── Usage by Model ───────────────────────────────────────── │
│ Model            Requests  Prompt     Completion  Avg Latency│
│ glm-5.2          142       1.2M       340K        3.4s      │
│ qwen3.5-9b       89        45K        12K         0.8s      │
│ gemma-4-31b      23        8K         3K          1.2s      │
│                                                              │
│ ── Usage by User ────────────────────────────────────────── │
│ User             Requests  Prompt     Completion  Avg Latency│
│ student.alice    67        580K       180K        2.9s      │
│ prof.tanaka      45        400K       120K        3.8s      │
│ ta.bob           23        8K         3K          1.2s      │
│                                                              │
│ ── Group Budgets ────────────────────────────────────────── │
│ Group        Used        Budget       % Used                │
│ gateway-admin   1.5M        ∞            —                     │
│ demo-lab     68K         50M          0.14%                 │
│                                                              │
│ ── Model Backends ───────────────────────────────────────── │
│ Model            Backend  Container    VRAM Util  KV Cache  │
│ glm-5.2          sglang   sglang.sif   0.85       fp8_e4m3  │
│ qwen3.5-9b       sglang   sglang.sif   0.90       auto      │
│ qwen3.5-9b-vllm  vllm     vllm.sif     0.90       auto      │
└─────────────────────────────────────────────────────────────┘
```

**API calls:**
- `GET /v1/admin/metrics` — all data in one call

**Visibility:** All owner/admin roles. Scoped to own group for non-SA.

### A.7 Implementation effort

| Item | Effort | Lines (est.) |
|------|--------|-------------|
| Fix role dropdown | 5 min | 1 line |
| Tab navigation | 30 min | ~30 lines JS + CSS |
| Groups view | 1 hour | ~80 lines JS/HTML |
| Models + overrides view | 1.5 hours | ~120 lines JS/HTML |
| Metrics view | 1 hour | ~80 lines JS/HTML |
| Testing | 30 min | — |
| **Total** | **~4.5 hours** | **~310 lines** |

All views are pure frontend — no new backend endpoints needed. The APIs
are already implemented, tested, and deployed.

---

## Part B: Image Generation Model Hosting — Feasibility Assessment

### B.1 Gateway architecture compatibility

The gateway's proxy layer is **modality-agnostic**. `proxy_passthrough()`
and `proxy_with_coldstart_sse()` forward raw HTTP/SSE bytes without
inspecting content type. An image generation API returning JSON with
base64-encoded images or binary PNG data would pass through correctly.

**What works without changes:**
- ✅ SSH port-forward proxy (forwards any HTTP, not just OpenAI format)
- ✅ PBS worker submission and registry discovery
- ✅ shared storage registry JSON (worker writes {host, port, state} — backend-agnostic)
- ✅ Idle timeout / self-idle backstop (metrics-driven, works with any HTTP server)
- ✅ Pre-walltime replacement loop
- ✅ HA failover
- ✅ RBAC / token auth / group scoping

**What needs changes:**

| Component | Change | Effort |
|-----------|--------|--------|
| `worker.pbs` line 157 | Extend backend regex: `^(vllm\|sglang\|trtllm\|comfyui\|diffusers)$` | 1 line |
| `pbs/_backends/` | New `comfyui.sh` launcher following the same interface as `sglang.sh` | ~200 lines |
| `main.py` | New route: `POST /v1/images/generations` (OpenAI-compatible image API) | ~30 lines |
| `config.py` | `ModelSpec` gains `model_type` field ("text" / "image_gen" / "video_gen") | ~10 lines |
| `usage.py` | `UsageScanner` needs an image-gen path (count images, not tokens) | ~30 lines |
| Model TOMLs | New `[model]` fields: `model_type`, `default_resolution`, `max_batch_size` | per-model |
| Apptainer container | Build a ComfyUI or diffusers SIF with CUDA support | ~1 day |

**Total gateway code changes: ~70 lines Python + ~200 lines shell.**

### B.2 Candidate models for H200

| Model | Parameters | VRAM (FP16) | VRAM (FP8) | H200 fit? | License |
|-------|-----------|-------------|------------|-----------|---------|
| **Flux.1-dev** | 12B | ~24 GB | ~12 GB | ✅ 1 GPU | Non-commercial |
| **Flux.1-schnell** | 12B | ~24 GB | ~12 GB | ✅ 1 GPU | Apache 2.0 |
| **SDXL 1.0** | 6.6B (3.5B+3.5B) | ~12 GB | ~8 GB | ✅ 1 GPU | OpenRAIL-M |
| **SD3.5 Large** | 8B | ~16 GB | ~10 GB | ✅ 1 GPU | Stability AI |
| **SD3.5 Medium** | 2.5B | ~6 GB | ~4 GB | ✅ 1 GPU | Stability AI |
| **PixArt-Σ** | 0.6B | ~4 GB | ~3 GB | ✅ 1 GPU | OpenRAIL-M |

**Recommendation:** Start with **Flux.1-schnell** (Apache 2.0, fast, high
quality) and **SDXL 1.0** (most widely supported, huge ecosystem). Both
fit on a single H200 with room to spare — no multi-GPU needed.

### B.3 Serving options

| Server | API format | OpenAI-compatible? | Container | Models supported |
|--------|-----------|-------------------|-----------|------------------|
| **SGLang Diffusion** | OpenAI `/v1/images/generations` | ✅ | Existing `sglang.sif` | Flux, SD3, SD1.5 (not SDXL) |
| **ComfyUI API** | Custom JSON workflow | ❌ (needs adapter) | Community Docker | All (SDXL, Flux, SD3, etc.) |
| **diffusers-server** | Custom REST | ❌ | Custom | All diffusers models |
| **BentoML/CEB** | OpenAI-compatible | ✅ | Custom | All |

**Two recommended paths:**

1. **SGLang Diffusion (fastest to deploy):** Reuse existing `sglang.sif`
   container. SGLang natively serves Flux.1, SD3, and SD1.5 via
   `/v1/images/generations`. No new container needed — just a new model
   TOML and a 1-line worker.pbs regex extension (or possibly no change
   if the backend name stays "sglang"). Doesn't support SDXL.

2. **ComfyUI (full ecosystem):** Build a ComfyUI Apptainer SIF, add a
   `comfyui.sh` backend launcher, and write a gateway adapter that
   translates OpenAI `/v1/images/generations` → ComfyUI workflow JSON.
   Supports everything (SDXL, Flux, ControlNet, LoRA, img2img).
   ~1 week effort.

### B.4 Latency expectations (H200, single GPU)

| Model | Resolution | Steps | Time/image | Notes |
|-------|-----------|-------|------------|-------|
| Flux.1-schnell | 1024×1024 | 4 | ~1-2s | Fastest, good quality |
| Flux.1-dev | 1024×1024 | 28 | ~8-12s | Best quality |
| SDXL | 1024×1024 | 30 | ~3-5s | Mature, lots of LoRAs |
| SD3.5 Large | 1024×1024 | 30 | ~4-6s | Newer, good text rendering |

H200 is significantly faster than A100/A6000 for these workloads due to
FP8 support and higher memory bandwidth. Batch generation (multiple
images per request) scales near-linearly up to VRAM limits.

### B.5 Proposed model TOML format (image gen)

```toml
[model]
name           = "flux-schnell"
display_name   = "Flux.1 Schnell (image generation)"
model_type     = "image_gen"            # NEW — "text" | "image_gen" | "video_gen"
hf_repo        = "black-forest-labs/FLUX.1-schnell"
parameters_b   = 12
dtype          = "bf16"
weights_dir    = "/MODEL_STORE/llm-models/flux-schnell"
default_resolution = "1024x1024"        # NEW
max_batch_size = 4                      # NEW — images per request

[backend]
name           = "vllm"                 # or "comfyui"
container      = "/usr/local/containers/vllm.sif"

[pbs]
project        = "PBS_PROJECT"
queue          = "SCHEDULER_QUEUE"
nodes          = 1
gpus_per_node  = 1                      # image gen needs 1 GPU, not 8
ncpus          = 12
mem            = "100gb"
walltime       = "04:00:00"

[backend_args]
tensor_parallel_size   = 1
gpu_memory_utilization = 0.90

[gateway]
idle_timeout_minutes   = 30
served_model_name      = "flux-schnell"
```

### B.6 Proposed API (OpenAI-compatible)

```bash
# Generate an image
curl -X POST https://<gateway-host>:8443/v1/images/generations \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flux-schnell",
    "prompt": "A futuristic city at sunset, cyberpunk style",
    "n": 1,
    "size": "1024x1024",
    "response_format": "b64_json"
  }'
```

Response follows the OpenAI images API format:
```json
{
  "created": 1720600000,
  "data": [
    {"b64_json": "iVBORw0KGgo..."}
  ]
}
```

### B.7 Implementation phases

**Phase 1 (1-2 days): SGLang Diffusion — image gen with zero new containers**
1. Download Flux.1-schnell weights to shared storage (`/MODEL_STORE/llm-models/flux-schnell`)
2. Create `models/flux-schnell.toml` with `model_type = "image_gen"`, backend = "sglang"
3. Test SGLang Diffusion server boot on a single H200 via manual qsub
4. Add `POST /v1/images/generations` route to `main.py` (routes to `_handle` with model extraction from body)
5. Add `model_type` to `ModelSpec` in `config.py`
6. Test end-to-end through the gateway
7. Build a Gradio demo app (~100 lines)

**Phase 2 (3-5 days): ComfyUI backend for SDXL + advanced features**
1. Build ComfyUI Apptainer SIF with CUDA + diffusers + ComfyUI
2. Create `pbs/_backends/comfyui.sh` launcher
3. Extend `worker.pbs` backend regex to accept "comfyui"
4. Add OpenAI-compatible adapter (translate `/v1/images/generations` → ComfyUI workflow JSON)
5. Create `models/sdxl.toml` with backend = "comfyui"
6. Support advanced features (ControlNet, LoRA, img2img, inpainting)

---

## Part C: Video Generation Model Hosting — Feasibility Assessment

### C.1 Candidate models

| Model | Parameters | VRAM (720p) | H200 fit? | Max video length | License |
|-------|-----------|-------------|-----------|-----------------|---------|
| **Wan2.1 (1.3B)** | 1.3B | 16 GB | ✅ 1 GPU | 5s | Apache 2.0 |
| **Wan2.1 (14B)** | 14B | 40 GB+ | ✅ 1 GPU | 5s | Apache 2.0 |
| **CogVideoX-5B** | 5B | 24 GB | ✅ 1 GPU | 6s @ 960p | Apache 2.0 |
| **CogVideoX-2B** | 2B | 16 GB | ✅ 1 GPU | 6s @ 960p | Apache 2.0 |
| **LTX-Video** | 2B | 12 GB | ✅ 1 GPU | **2 min** | OpenRAIL |
| **Mochi-1** | 10B | ❌ (480p only) | ✅ 1 GPU (480p) | 5.4s @ 480p | Apache 2.0 |
| **HunyuanVideo** | 13B | 40 GB+ | ✅ 1 GPU | 5s | Custom (CLA) |
| **HunyuanVideo 1.5** | 8.3B | 24 GB | ✅ 1 GPU | 5s+ | Custom |
| **Open-Sora** | ~11B | ~24 GB | ✅ 1 GPU | 4s (240p) | Apache 2.0 |

**Recommendation:** Start with **LTX-Video** (lowest VRAM at 12 GB, can
generate up to **2 minutes** of video — far longer than other models)
and **CogVideoX-5B** (Apache 2.0, well-documented, good quality at 720p).
**Wan2.1 1.3B** is an excellent lightweight starter (8 GB at 480p,
Apache 2.0).

### C.2 Serving challenges vs image gen

| Challenge | Image gen | Video gen |
|-----------|-----------|-----------|
| Generation time | 1-12s | 30s-10min |
| VRAM pressure | Moderate | High (temporal frames) |
| API format | OpenAI `/v1/images/generations` | No standard (custom REST) |
| Output size | 1-5 MB (PNG/base64) | 10-500 MB (MP4) |
| Streaming | Not needed | Desirable (progress frames) |
| Storage | Minimal | Significant (videos on shared storage) |
| Multi-GPU | Not needed | Optional (faster generation) |

### C.3 Serving approach

**Key finding from research:** **vLLM-Omni** extends vLLM with an
OpenAI-compatible video API (`/v1/videos` async + `/v1/videos/sync`).
This means the existing vLLM container pattern could be reused —
the gateway's PBS → vLLM worker → OpenAI API architecture maps directly:

- **Text gen:** PBS job → `vllm serve` → `/v1/chat/completions`
- **Video gen:** PBS job → `vllm serve --omni` → `/v1/videos` (async)

Docker images for vLLM-Omni are Apptainer-compatible.

**API design (async — recommended for video):**
```
POST /v1/video/generations
{
  "model": "ltx-video",
  "prompt": "A cat playing piano",
  "duration_seconds": 5,
  "resolution": "720p",
  "fps": 24
}
→ 202 Accepted
{
  "task_id": "vid_abc123",
  "status": "processing",
  "estimated_seconds": 120
}

GET /v1/video/tasks/vid_abc123
→ 200
{
  "status": "complete",
  "video_url": "https://.../v1/video/results/vid_abc123.mp4"
}
```

**Alternative — vLLM-Omni sync endpoint** (`/v1/videos/sync`): blocks
until the video is ready. Simpler client code but risks gateway timeout
(video gen takes 30s-10min). Only suitable for short clips with extended
`upstream_request_timeout`.

### C.4 Gateway changes needed

| Component | Change | Effort |
|-----------|--------|--------|
| `main.py` | New routes: `POST /v1/video/generations`, `GET /v1/video/tasks/{id}`, `GET /v1/video/results/{id}` | ~80 lines |
| `pbs/_backends/cogvideo.sh` | New backend launcher for CogVideo/LTX | ~250 lines |
| `worker.pbs` | Backend regex extension | 1 line |
| Apptainer container | CogVideo SIF | ~1 day |
| shared storage storage | `/MODEL_STORE/video-output/` for results | filesystem |
| Usage tracking | New usage type (video seconds generated, not tokens) | ~40 lines |
| Result cleanup | Cron job to delete old videos (e.g. >7 days) | ~20 lines |

**Total: ~390 lines Python/shell + 1 day container build.**

### C.5 Latency expectations (H200, single GPU)

| Model | Resolution | Duration | Generation time | Ratio |
|-------|-----------|----------|----------------|-------|
| LTX-Video | 768×512 | 5s | ~30s | 6:1 |
| LTX-Video | 768×512 | 10s | ~60s | 6:1 |
| Wan2.1 1.3B | 480p | 5s | ~20s | 4:1 |
| CogVideoX-5B | 720p | 6s | ~90s | 15:1 |
| CogVideoX-2B | 720p | 6s | ~45s | 7.5:1 |
| Mochi-1 | 480p | 5.4s | ~180s | 33:1 |
| HunyuanVideo | 720p | 5s | ~120s | 24:1 |
| Wan2.1 14B | 720p | 5s | ~100s | 20:1 |

**Note:** LTX-Video is the standout — 6:1 ratio and can generate up to
**2 minutes** of video (vs 5-6s for most others). It's the best model
for demos where users want to see a meaningful clip, not a 5-second
snippet.

### C.6 Implementation phases

**Phase 1 (3-5 days): LTX-Video via vLLM-Omni — fastest path**
1. Download LTX-Video weights to shared storage (only ~8 GB, smallest model)
2. Build vLLM-Omni Apptainer SIF (or test if existing vLLM SIF supports `--omni`)
3. Test vLLM-Omni `/v1/videos` endpoint on a single H200 via manual qsub
4. Add async video API to gateway: `POST /v1/video/generations` + `GET /v1/video/tasks/{id}`
5. Implement task tracking (SQLite table for video tasks)
6. Add shared storage storage for video results at `/MODEL_STORE/video-output/`
7. Build Gradio video demo app with async polling
8. End-to-end test — LTX-Video can generate up to 2-min clips, best for demos

**Phase 2 (later): More models + streaming progress**
1. Add CogVideoX-5B (better quality, Apache 2.0)
2. Add Wan2.1 1.3B (lightweight, fast — 4:1 ratio)
3. Stream progress frames via SSE during generation
4. Add img2video (animate an existing image)
5. Result cleanup cron (delete videos >7 days old)

---

## Part D: User-Side Applications for Demos

### D.1 Chat / LLM demos

A full comparison of 13 client applications is in
[CLIENT_APPS.md](CLIENT_APPS.md). Key recommendations:

| App | Custom base URL? | Custom TLS? | Install | Difficulty |
|-----|-----------------|-------------|---------|------------|
| **Open WebUI** | ✅ Settings → Connections | ✅ (env var + mount cert) | Docker / pip | Beginner |
| **LibreChat** | ✅ .env file | ⚠️ (`NODE_TLS_REJECT_UNAUTHORIZED=0`) | Docker | Intermediate |
| **LobeChat** | ✅ Settings | ⚠️ (Node env workaround) | Docker / npx | Beginner |
| **AnythingLLM** | ✅ Settings | ⚠️ (Docker env workaround) | Docker / Desktop | Intermediate |
| **Jan** | ✅ Settings | ⚠️ (OS cert store) | Desktop installer | Beginner |

**Recommendation:** **Open WebUI** — easiest setup, Docker one-liner,
supports custom OpenAI base URL natively, handles self-signed certs via
`SSL_CERT_FILE` env var. Also supports multi-user with its own auth,
making it ideal for classroom demos.

```bash
# Open WebUI connected to the gateway
docker run -d -p 3000:8080 \
  -e OPENAI_API_BASE_URL=https://<gateway-host>:8443/v1 \
  -e OPENAI_API_KEY=lgw_your_token \
  -e SSL_CERT_FILE=/certs/tls.crt \
  -v ~/.config/llm-gateway/tls.crt:/certs/tls.crt:ro \
  -v an internal client:/app/backend/data \
  --name an internal client \
  ghcr.io/an internal client/an internal client:main
```

### D.2 Image generation demos

| App | Custom endpoint? | OpenAI API? | Install | Difficulty |
|-----|-----------------|-------------|---------|------------|
| **ComfyUI** | ❌ (local only) | ❌ | Git + pip | Advanced |
| **AUTOMATIC1111** | ❌ (local only) | ❌ | Git + venv | Intermediate |
| **Fooocus** | ❌ (local only) | ❌ | Git + conda | Beginner |
| **Open WebUI** (image gen) | ✅ (via OpenAI API) | ✅ | Docker | Beginner |
| **Custom Gradio app** | ✅ | ✅ | pip install gradio | Intermediate |

**Key issue:** Most image gen UIs (ComfyUI, A1111, Fooocus) run the model
locally — they don't talk to a remote API. To use the gateway for image
gen, you need either:

1. **Open WebUI** — has built-in image gen support via OpenAI-compatible
   `/v1/images/generations` endpoint. If the gateway implements this,
   Open WebUI works out of the box.

2. **Custom Gradio app** — a ~50-line Python script that calls the
   gateway's image API and displays results. Easy to build and customize
   for demos.

**Recommendation:** Build a **simple Gradio demo app** (~100 lines) that
connects to the gateway, lets users type a prompt, pick a model, and
displays generated images. This is the fastest path to a demo and can
be shared as a single Python file.

```python
# demo_image_gen.py — Gradio app for gateway image generation
import gradio as gr
import requests, base64

GATEWAY = "https://<gateway-host>:8443"
TOKEN = "lgw_..."
CERT = "~/.config/llm-gateway/tls.crt"

def generate(prompt, model, size, n):
    r = requests.post(f"{GATEWAY}/v1/images/generations",
        headers={"Authorization": f"Bearer {TOKEN}"},
        json={"model": model, "prompt": prompt,
              "size": size, "n": n, "response_format": "b64_json"},
        verify=CERT)
    images = []
    for item in r.json().get("data", []):
        img_data = base64.b64decode(item["b64_json"])
        images.append(img_data)
    return images

gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt", value="A cat in space"),
        gr.Dropdown(["flux-schnell", "sdxl"], label="Model"),
        gr.Dropdown(["1024x1024", "512x512"], label="Size"),
        gr.Slider(1, 4, 1, label="Number of images"),
    ],
    outputs=gr.Gallery(label="Generated Images"),
).launch()
```

### D.3 Video generation demos

No ready-made UI exists for remote video generation APIs. A Gradio app
similar to the image gen demo, but with async polling for video tasks,
is the recommended approach.

### D.4 All-in-one workbench

**ComfyUI** can be configured as both a backend (running on the cluster)
and a frontend (running locally with a workflow that references the
remote API). This is powerful but complex — save for Phase 2.

**Pinokio** is a one-click AI app installer that can deploy ComfyUI,
Fooocus, and other tools locally. Not directly useful for remote API
demos but worth mentioning for users who want local image gen alongside
the gateway.

---

## Part E: Combined Implementation Roadmap

### Sprint 1: Admin Console UI (1 week)
1. Fix role dropdown (add `admin`)
2. Add tab navigation
3. Implement Groups tab (SA-only)
4. Implement Models + overrides tab
5. Implement Metrics tab
6. Test all views against live gateway

### Sprint 2: Image Generation (1-2 weeks)
1. Test vLLM image gen with Flux.1-schnell on single H200
2. Add `model_type` to ModelSpec + model TOML format
3. Add `POST /v1/images/generations` route to gateway
4. Extend worker.pbs backend regex
5. Download weights, create model TOML
6. Build Gradio demo app
7. End-to-end test through gateway

### Sprint 3: Video Generation (2-3 weeks)
1. Build vLLM-Omni Apptainer container (or test if existing vLLM SIF supports `--omni`)
2. Download LTX-Video weights (~8 GB, smallest/fastest model, up to 2-min clips)
3. Add async video API (`POST /v1/video/generations` + task polling)
4. Implement video task tracking (SQLite)
5. Add shared storage storage for video results + cleanup cron
6. Build Gradio video demo app with async polling
7. End-to-end test — LTX-Video first, then add CogVideoX-5B and Wan2.1

### Sprint 4: ComfyUI Backend (optional, 1-2 weeks)
1. Build ComfyUI Apptainer SIF
2. Create `pbs/_backends/comfyui.sh` launcher
3. Add OpenAI-compatible adapter for ComfyUI workflows
4. Support ControlNet, LoRA, img2img, inpainting
5. Advanced Gradio demo with workflow control

---

## Open Questions

| # | Question | Default |
|---|----------|---------|
| Q1 | Use SGLang Diffusion (Flux/SD3) or build a ComfyUI backend first? | SGLang first (zero new containers), ComfyUI later for SDXL |
| Q2 | Sync vs async API for video gen? | Async (task polling) — video takes minutes |
| Q3 | Where to store generated videos? | `/MODEL_STORE/video-output/` with 7-day TTL |
| Q4 | Budget model for image/video gen? | Per-image cost + per-video-second cost (not token-based) |
| Q5 | Allow image gen on shared 8-GPU nodes or require dedicated? | Shared — image gen uses 1 GPU, others can co-host |
| Q6 | Open WebUI as the default classroom frontend? | Yes — easiest setup, supports chat + image gen |
