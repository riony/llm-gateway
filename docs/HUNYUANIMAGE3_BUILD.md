# HunyuanImage-3.0 Build Guide (multi-GPU vLLM path)

How to serve **HunyuanImage-3.0** (80B autoregressive MoE image model) through the the HPC centre LLM gateway. Unlike the ComfyUI models (SDXL/Qwen/FLUX.2/Wan/HiDream), this is **not a diffusion model** — it's a causal LM that emits image tokens, so it runs on a **tensor-parallel vLLM worker** (like GLM-5.2), not ComfyUI.

> **Scale warning.** This holds **3–4× H200 per generation**, needs a **~168 GB** download and a **custom container**. Budget several hours. It is the "frontier, genuinely-multi-GPU" showpiece — not a quick model-add.

---

## Facts (verified from Tencent's repo)

- Loads via `transformers` `AutoModelForCausalLM`; **vLLM server** provided: `vllm_infer/run_vllm_server.sh /path/to/model` → **OpenAI-compatible API on :8000** (released Oct 2025).
- **Base** variant: **≥3×80 GB**. **Instruct**: **≥8×80 GB**. **Distilled**: fewer steps (8 vs 50), same footprint.
- Deps: `transformers`, their vLLM, **FlashInfer v0.5.0**, **FlashAttention**, torch.
- Repo: `tencent/HunyuanImage-3.0` (HF, **ungated**); code: github.com/Tencent-Hunyuan/HunyuanImage-3.0.
- On **H200 (141 GB each)**: 80B bf16 ≈ 160 GB weights → likely fits **2–3 H200**; use **4** for headroom + KV. Confirm empirically.

---

## Phase 0 — Decisions

| Choice | Recommendation |
|---|---|
| Variant | **Base** (or **Distilled** for speed). Skip Instruct (needs 8 GPUs). |
| GPUs | **4× H200, single node** (`nodes=1`, `gpus_per_node=4`, `tensor_parallel_size=4`). |
| Idle timeout | **10–15 min** (it's holding 4 H200s). |
| shared storage | ~168 GB free under `/MODEL_STORE/llm-models/`. |

---

## Phase 1 — Download weights (~168 GB)

The vLLM server needs the **full raw repo** (all shards + config + tokenizer), not selective ComfyUI files. Mirror the existing download-job pattern but do a full `snapshot_download`.

Create `pbs/download_hunyuanimage3.pbs`:
```bash
#!/bin/bash
#PBS -N HYIMG3_DL
#PBS -P PBS_PROJECT
#PBS -q SCHEDULER_QUEUE
#PBS -l select=1:ncpus=8:ngpus=1:mem=64gb
#PBS -l walltime=06:00:00
#PBS -j oe
set -u
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/13.1 apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null || true
HF=$(cat <gateway-checkout>/secrets/hf_token | tr -d '[:space:]')
DEST=/MODEL_STORE/llm-models/hunyuanimage-3
mkdir -p "$DEST"
# huggingface_hub snapshot (resumable). Use an existing container that has it,
# or `pip install --user huggingface_hub` on the compute node.
apptainer exec --nv --bind /MODEL_STORE:/MODEL_STORE \
  /SHARED_STORAGE/applications/containers/vllm.sif bash -c "
export HF_TOKEN='$HF'
python3 -c \"from huggingface_hub import snapshot_download; \
snapshot_download('tencent/HunyuanImage-3.0', local_dir='$DEST', \
max_workers=8, resume_download=True)\" "
du -sh "$DEST"; ls "$DEST"
echo DONE
```
Submit from the the GPU cluster head: `bash -lc "cd <gateway-checkout> && qsub pbs/download_hunyuanimage3.pbs"`.

---

## Phase 2 — Container

HunyuanImage-3.0 needs its own code + FlashInfer/FlashAttention, which the stock vLLM SIF won't have. Two options:

**Option A — build from their Docker (cleanest):**
```bash
# On a build host with apptainer + fakeroot (the GPU cluster head or a compute node):
apptainer build /SHARED_STORAGE/applications/containers/hunyuanimage3.sif \
  docker://hunyuanimage/hunyuanimage3:latest      # if Tencent publishes one; else Option B
```

**Option B — extend a PyTorch/vLLM base** (`pbs/build_hunyuanimage3_sif.def`):
```
Bootstrap: docker
From: nvcr.io/nvidia/pytorch:25.01-py3      # or pytorch/pytorch:2.5.1-cuda12.4

%post
    pip install "transformers>=4.46" accelerate safetensors sentencepiece einops
    pip install vllm                          # or Tencent's pinned vllm version
    pip install flashinfer==0.5.0 -i https://flashinfer.ai/whl/cu124/torch2.5
    pip install flash-attn --no-build-isolation
    git clone https://github.com/Tencent-Hunyuan/HunyuanImage-3.0.git /opt/HunyuanImage-3.0

%environment
    export HUNYUAN_HOME=/opt/HunyuanImage-3.0
```
Build: `apptainer build .../hunyuanimage3.sif pbs/build_hunyuanimage3_sif.def` (run on a compute node via PBS — the head can't build large SIFs; see the login-node watchdog note).

> **Gotcha:** `flash-attn` + `flashinfer` compile against a specific torch/CUDA. Pin them to the base image's versions or the build fails. Verify the exact versions in Tencent's `requirements.txt`/Dockerfile first.

---

## Phase 3 — Backend launcher

Create `pbs/_backends/hunyuanimage.sh`, mirroring `vllm.sh`'s interface (the aliases `vllm_setup_env`, `vllm_launch_server`, `vllm_wait_server_ready`, `vllm_cleanup` that `worker.pbs` calls). Key differences: it runs **their** `run_vllm_server.sh`, not `vllm serve`.

```bash
#!/usr/bin/env bash
# pbs/_backends/hunyuanimage.sh — HunyuanImage-3.0 multi-GPU vLLM backend.
source /opt/hpc_env.sh 2>/dev/null || true

hunyuan_setup_env() {
    source /etc/profile.d/modules.sh 2>/dev/null || true
    module load cuda/13.1 apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null || true
    HUNYUAN_SIF="${CONTAINER:-$CONTAINER_HOME}"
    NNODES=1; export NNODES
    HEAD_NODE="$(hostname)"; HEAD_IP="$(hostname -I | awk '{print $1}')"; export HEAD_IP
    USER_CACHE_ROOT="/MODEL_STORE/.cache/llm-gateway"
}

hunyuan_launch_server() {
    _log "launching HunyuanImage-3.0 vLLM server (TP=${TP}) on :${PORT}"
    apptainer exec --nv \
        --bind /MODEL_STORE:/MODEL_STORE --bind /SHARED_STORAGE:/SHARED_STORAGE \
        --env HF_HOME="${USER_CACHE_ROOT}/huggingface" \
        --env VLLM_PORT="${PORT}" \
        --env TENSOR_PARALLEL_SIZE="${TP}" \
        "${HUNYUAN_SIF}" bash -lc "
            cd /opt/HunyuanImage-3.0 &&
            sh vllm_infer/run_vllm_server.sh '${WEIGHTS_DIR}' \
               --tensor-parallel-size ${TP} --port ${PORT} --host 0.0.0.0
        " &
    HUNYUAN_PID=$!; VLLM_PID=$HUNYUAN_PID   # worker.pbs watches VLLM_PID
}

hunyuan_wait_server_ready() {   # 80B load across 4 GPUs is slow — allow ~15 min
    local max="${COLD_START_MAX_SECONDS:-1200}" el=0
    while [ "$el" -lt "$max" ]; do
        kill -0 "${HUNYUAN_PID}" 2>/dev/null || { _die "server died"; return 1; }
        [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/v1/models)" = "200" ] && return 0
        sleep 10; el=$((el+10))
    done; _die "not ready in ${max}s"; return 1
}
hunyuan_cleanup() { kill "${HUNYUAN_PID}" 2>/dev/null; }

# worker.pbs calls the vllm_* names:
vllm_setup_env()         { hunyuan_setup_env "$@"; }
vllm_start_ray_cluster() { :; }   # single-node TP — no Ray
vllm_wait_ray_cluster()  { :; }
vllm_launch_server()     { hunyuan_launch_server "$@"; }
vllm_wait_server_ready() { hunyuan_wait_server_ready "$@"; }
vllm_cleanup()           { hunyuan_cleanup "$@"; }
```
Add `hunyuanimage` to the backend allowlist in `pbs/worker.pbs` (the `_validate "backend.name" … '^(vllm|sglang|trtllm|comfyui)$'` regex → add `|hunyuanimage`), and source `_backends/hunyuanimage.sh` when `BACKEND=hunyuanimage`.

---

## Phase 4 — Model TOML

`models/hunyuanimage-3.toml` (mirrors `glm-5.2-vllm.toml`'s TP settings, 4 GPUs):
```toml
[model]
name           = "hunyuanimage-3"
display_name   = "HunyuanImage-3.0 (80B MoE, image)"
model_type     = "image_gen_native"     # NOT plain image_gen — see Phase 5
weights_dir    = "/MODEL_STORE/llm-models/hunyuanimage-3"

[backend]
name           = "hunyuanimage"
container      = "/SHARED_STORAGE/applications/containers/hunyuanimage3.sif"
container_home = "/SHARED_STORAGE/applications/containers/hunyuanimage3.sif"

[pbs]
project = "PBS_PROJECT"
queue   = "SCHEDULER_QUEUE"
nodes   = 1
gpus_per_node = 4
ncpus   = 48
mem     = "500gb"
walltime = "04:00:00"

[backend_args]
tensor_parallel_size   = 4
pipeline_parallel_size = 1

[gateway]
idle_timeout_minutes = 15
served_model_name    = "hunyuanimage-3"
```

---

## Phase 5 — Gateway routing (the key integration point)

**Problem:** in `main.py`, the `/v1/images/generations` handler sends **every** `model_type == "image_gen"` model to `comfyui_bridge`. HunyuanImage-3.0's vLLM server is native OpenAI — it must **not** go through the ComfyUI translator.

**Step 5a — route native image backends past the bridge.** In `main.py`'s `images_generations`, change the branch to:
```python
if spec.model_type == "image_gen":            # ComfyUI diffusion models
    ... comfyui_generate ...
elif spec.model_type == "image_gen_native":   # native OpenAI image server (HunyuanImage-3.0)
    return await _handle(request, "v1/images/generations")   # proxy straight through
else:
    return await _handle(request, "v1/images/generations")
```
`_handle` already boots the worker + opens the SSH forward + proxies — the same path LLM chat uses.

**Step 5b — confirm the endpoint format.** Their `openai_client.py --bot-task` suggests image output may come back via **`/v1/chat/completions` with an image in the response**, not a DALL·E-style `/v1/images/generations`. Verify by hand once the server is up:
```bash
# from the worker node, or via an SSH forward:
python /opt/HunyuanImage-3.0/vllm_infer/openai_client.py --prompt "a red apple" --width 1024 --height 1024
# and inspect the raw HTTP the client sends (add `-v`/print the request)
```
- **If** it's genuinely `/v1/images/generations` → Step 5a is enough.
- **If** it's chat-completions-with-image → write a small `hunyuanimage_bridge.py` (like `comfyui_bridge`): translate the incoming OpenAI `/v1/images/generations` body into their chat request, POST to the worker, extract the base64 image from the response, and return the OpenAI images shape. Route `image_gen_native` to it instead of `_handle`.

**Step 5c — serving.** Add `hunyuanimage-3` to `groups/gateway-admin.toml` `[serving].models` **on the primary** (it syncs to STANDBY_HOST). Restart the primary.

---

## Phase 6 — Boot + test

```bash
# On the the GPU cluster head:
cd <gateway-checkout> && export LLM_GATEWAY_HOME=$PWD
scripts/worker_submit.sh models/hunyuanimage-3.toml --idle-minutes 15 --group gateway-admin
# -> prints a jobid; it requests select=1:ngpus=4. Watch state/workers/<jobid>.json for "ready"
#    (cold boot is minutes — 80B load across 4 GPUs).
```
Then E2E-test through the gateway (temp token, revoke after — the pattern used all session):
```python
httpx.post("https://localhost:8443/v1/images/generations",
    headers={"Authorization": f"Bearer {tok}"},
    json={"model": "hunyuanimage-3", "prompt": "an astronaut on a horse, photoreal", "size": "1024x1024"},
    verify=False, timeout=600)   # long timeout: cold boot + 50-step AR generation
```
Verify the returned bytes are a valid image. Then add `hunyuan` to an internal client's image keyword filter (`scripts/generation_studio.py`, `image_models()` + `check_gateway()`), restart `an internal client`, and confirm it renders in the UI.

---

## Phase 7 — Ops & risks

- **GPU cost:** 4 H200 per generation. Keep `idle_timeout_minutes` low; do **not** put it in a perpetual list. Consider a separate group so students can't accidentally boot it.
- **Cold boot:** minutes (80B load). The gateway's image request will block through boot — use a long client timeout, or pre-warm it before a demo via `worker_submit.sh`.
- **Fit:** if 3 GPUs OOM, the guidance was for 80 GB cards; on H200 try `gpus_per_node=3`/`TP=3` first to save a GPU, else 4.
- **Unknowns to nail during the build:** (1) exact image API format (Phase 5b); (2) their vLLM version vs upstream; (3) FlashInfer/FlashAttention build pins; (4) whether TP=4 is valid for the MoE expert layout (some MoE need TP divisible by expert count).
- **Distilled variant:** if base is too slow, swap `weights_dir` to the distilled checkpoint (8 steps) — same backend, faster.

---

## Effort summary

| Phase | Effort | Blocking? |
|---|---|---|
| 1 Download (168 GB) | ~1–2 h wall (background) | yes |
| 2 Container build | 1–3 h (flash-attn compile) | yes |
| 3 Backend script | ~30 min | |
| 4 TOML | 5 min | |
| 5 Gateway routing (+ maybe bridge) | 30 min – 2 h (depends on API format) | |
| 6 Boot + test | 30–60 min (cold boots) | |

The two real risk items are the **container build** (flash-attn/flashinfer pinning) and the **endpoint format** (Phase 5b) — everything else follows the exact patterns already used for GLM-5.2 (TP worker) and the ComfyUI models (image routing).
