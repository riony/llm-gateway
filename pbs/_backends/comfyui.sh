#!/usr/bin/env bash
# pbs/_backends/comfyui.sh — ComfyUI backend launcher for image/video generation.
#
# Required env (caller-provided, same as sglang.sh/vllm.sh):
#   WEIGHTS_DIR      — path to model weights on shared storage (shared filesystem)
#   PORT             — HTTP port to listen on
#   SERVED_NAME      — served model name (for registry JSON)
#   MODEL_NAME       — display name
#   HF_TOKEN         — (optional) HuggingFace token for gated models
#   LLM_GATEWAY_HOME — gateway home dir (for secrets, cache)
#
# Exposes (same interface as sglang.sh):
#   comfyui_setup_env        — module loads, cache dirs, container resolution
#   comfyui_launch_server    — starts ComfyUI API server
#   comfyui_wait_server_ready — polls /system_stats until responsive
#   comfyui_cleanup          — kills the server on shutdown
#
# API: ComfyUI exposes a REST API at http://host:port/ with:
#   POST /prompt          — submit a workflow (JSON) for async execution
#   GET  /history/{id}    — check status / get results
#   GET  /view?filename=  — retrieve generated images/videos
#   GET  /system_stats    — health check
#   GET  /object_info     — list available nodes/models
#
# The gateway translates OpenAI /v1/images/generations → ComfyUI /prompt.

# ============================ Sourcing ======================================
_HPC_ENV="/opt/hpc_env.sh"
if [ -f "${_HPC_ENV}" ]; then
    source "${_HPC_ENV}"
    echo "[comfyui.sh] sourced IB/NCCL constants from ${_HPC_ENV}" >&2
else
    echo "[comfyui.sh] WARN: hpc_env.sh not found; using inline IB/NCCL constants" >&2
    IB_HCA="mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9"
    MPI_IFACE="bond0.103"
    APPTAINER_BINDS="--bind /dev/infiniband:/dev/infiniband --bind /tmp:/tmp"
fi

# ============================ Helpers ========================================
_comfyui_log() { printf '[%s] [comfyui] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
_comfyui_die() { _comfyui_log "ERROR: $*" >&2; return 1; }

_comfyui_validate_path() {
    local name="$1" value="$2"
    if ! [[ "${value}" =~ ^[A-Za-z0-9_./@:-]+$ ]]; then
        echo "[comfyui.sh] ERROR: ${name} contains unsafe characters: ${value}" >&2
        return 1
    fi
}

# ============================ comfyui_setup_env ==============================
comfyui_setup_env() {
    source /etc/profile.d/modules.sh 2>/dev/null || true
    module purge || true
    module load cuda/13.1
    module load apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null || true

    command -v apptainer >/dev/null 2>&1 || { _comfyui_die "apptainer not on PATH"; return 1; }

    # Resolve container — prefer COMFYUI_SIF, fall back to CONTAINER from TOML.
    if [ -z "${COMFYUI_SIF:-}" ] && [ -n "${CONTAINER:-}" ]; then
        COMFYUI_SIF="${CONTAINER}"
    fi
    if [ -z "${COMFYUI_SIF:-}" ] && [ -n "${CONTAINER_HOME:-}" ] && [ -f "${CONTAINER_HOME}" ]; then
        COMFYUI_SIF="${CONTAINER_HOME}"
    fi
    [ -n "${COMFYUI_SIF:-}" ] || { _comfyui_die "COMFYUI_SIF (or CONTAINER from TOML) not set"; return 1; }
    [ -f "${COMFYUI_SIF}" ] || { _comfyui_die "COMFYUI_SIF not found: ${COMFYUI_SIF}"; return 1; }

    _comfyui_validate_path COMFYUI_SIF "${COMFYUI_SIF}" || return 1

    _comfyui_log "COMFYUI_SIF       : ${COMFYUI_SIF}"
    _comfyui_log "WEIGHTS_DIR        : ${WEIGHTS_DIR}"
    _comfyui_log "PORT               : ${PORT}"
    _comfyui_log "SERVED_NAME        : ${SERVED_NAME}"

    # worker.pbs expects NNODES and GPUS_PER_NODE for EXPECTED_GPUS calculation.
    # ComfyUI is single-node only.
    NNODES=1
    export NNODES

    # HEAD_IP is used by worker.pbs for the readiness log line and idle loop.
    HEAD_NODE="${HEAD_NODE:-$(hostname)}"
    HEAD_IP=$(getent ahostsv4 "${HEAD_NODE}" 2>/dev/null | awk '/STREAM/ {print $1; exit}')
    [ -n "${HEAD_IP}" ] || HEAD_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
    [ -n "${HEAD_IP}" ] || HEAD_IP="127.0.0.1"
    export HEAD_IP

    # Cache dirs — same logic as sglang.sh
    _pick_cache_root() {
        local cand free_kb
        for cand in "/MODEL_STORE/.cache/llm-gateway" \
                    "/SHARED_STORAGE/.cache/llm-gateway"; do
            if mkdir -p "${cand}/comfyui" 2>/dev/null; then
                free_kb=$(df -k --output=avail "$(dirname "${cand}")" 2>/dev/null | tail -1 | tr -d ' ')
                if [ "${free_kb:-0}" -ge 2097152 ]; then
                    echo "${cand}"
                    return 0
                fi
            fi
        done
        echo "/tmp/llm-gateway-cache-${USER}"
    }
    USER_CACHE_ROOT="$(_pick_cache_root)"
    _comfyui_log "cache root: ${USER_CACHE_ROOT}"
    mkdir -p "${USER_CACHE_ROOT}/comfyui" "${USER_CACHE_ROOT}/home" 2>/dev/null || true
}

_comfyui_apptainer_cmd() {
    local hf_env=""
    if [ -n "${HF_TOKEN:-}" ]; then
        hf_env="--env HF_TOKEN=${HF_TOKEN}"
    fi
    # ComfyUI expects models in subdirs under models/ (checkpoints, vae, etc.)
    # We bind WEIGHTS_DIR and set --model-dir-base so ComfyUI finds them.
    # ComfyUI's --model-dir-base sets the root for all model subdirectories.
    echo "apptainer exec --nv --cleanenv ${APPTAINER_BINDS} \
        --bind /SHARED_STORAGE:/SHARED_STORAGE \
        --bind /MODEL_STORE:/MODEL_STORE \
        --env PYTHONNOUSERSITE=1 \
        --env HOME=${USER_CACHE_ROOT}/home \
        --env XDG_CACHE_HOME=${USER_CACHE_ROOT} \
        --env HF_HOME=${USER_CACHE_ROOT}/huggingface \
        ${hf_env} \
        --env COMFYUI_PORT=${PORT} \
        --env COMFYUI_EXTRA_ARGS=\"--gpu-only --lowvram\""
}

# ============================ comfyui_launch_server ==========================
comfyui_launch_server() {
    _comfyui_log "launching ComfyUI server on port ${PORT}..."

    # Set up a model directory on the shared filesystem that ComfyUI can use.
    # ComfyUI expects subdirs: checkpoints/, diffusion_models/, vae/,
    # text_encoders/, clip/, unet/, loras/, audio_encoders/.
    local comfyui_models="${WEIGHTS_DIR}/comfyui_models"
    local _mdirs="checkpoints diffusion_models vae text_encoders clip unet loras audio_encoders"
    for d in ${_mdirs}; do mkdir -p "${comfyui_models}/${d}" 2>/dev/null || true; done

    if [ -d "${WEIGHTS_DIR}" ]; then
        _comfyui_log "setting up model links from ${WEIGHTS_DIR}"
        # (a) All-in-one checkpoints in the weights-dir ROOT (SDXL/LTX legacy).
        for f in "${WEIGHTS_DIR}"/*.safetensors; do
            [ -f "$f" ] || continue
            ln -sf "$f" "${comfyui_models}/checkpoints/$(basename "$f")" 2>/dev/null || true
        done
        # (b) Comfy-Org split_files layout: mirror each ComfyUI model subdir 1:1
        #     (Qwen-Image, Wan 2.2, FLUX.2 ship diffusion_models/ + text_encoders/ + vae/).
        for d in diffusion_models text_encoders vae clip loras unet audio_encoders; do
            for f in "${WEIGHTS_DIR}/${d}"/*.safetensors; do
                [ -f "$f" ] || continue
                ln -sf "$f" "${comfyui_models}/${d}/$(basename "$f")" 2>/dev/null || true
            done
        done
        # (c) Legacy diffusers-style text_encoder/ + text_encoder_2/ dirs (SDXL).
        for f in "${WEIGHTS_DIR}"/text_encoder/*.safetensors "${WEIGHTS_DIR}"/text_encoder_2/*.safetensors; do
            [ -f "$f" ] || continue
            ln -sf "$f" "${comfyui_models}/text_encoders/$(basename "$f")" 2>/dev/null || true
        done
        _comfyui_log "checkpoints: $(ls "${comfyui_models}/checkpoints/" 2>/dev/null | tr '\n' ' ')"
        _comfyui_log "diffusion_models: $(ls "${comfyui_models}/diffusion_models/" 2>/dev/null | tr '\n' ' ')"
    fi

    # Bind-mount the model directory to ComfyUI's actual install path.
    # ComfyUI is installed at ${CACHE_ROOT}/ComfyUI (set by bootstrap script).
    # So models go to ${CACHE_ROOT}/ComfyUI/models.
    local comfyui_install="${USER_CACHE_ROOT}/ComfyUI"
    local comfyui_models_src="${WEIGHTS_DIR}/comfyui_models"
    local hf_env=""
    if [ -n "${HF_TOKEN:-}" ]; then
        hf_env="--env HF_TOKEN=${HF_TOKEN}"
    fi

    # Launch ComfyUI via bootstrap script:
    # - First boot: installs ComfyUI + PyTorch + deps to shared storage cache (persistent)
    # - Subsequent boots: skips install, launches directly
    # The bootstrap script is bound into the container from the shared filesystem.
    local bootstrap_script="${LLM_GATEWAY_HOME:-/home/CLUSTER_USER/llm-gateway}/pbs/_backends/comfyui_bootstrap.sh"
    
    # Use --writable-tmpfs with increased size for apt-get to work.
    # The tmpfs needs ~1GB for apt package lists + python3 install.
    # If tmpfs is too small, use an overlay on shared storage instead.
    local writable_flag="--writable-tmpfs"
    # Try to create a persistent overlay dir on shared storage for apt caches
    local overlay_dir="${USER_CACHE_ROOT}/overlay"
    mkdir -p "${overlay_dir}" 2>/dev/null
    if [ -d "${overlay_dir}" ]; then
        writable_flag="--overlay ${overlay_dir}"
    fi

    apptainer exec --nv ${APPTAINER_BINDS} \
        ${writable_flag} \
        --bind /SHARED_STORAGE:/SHARED_STORAGE \
        --bind /MODEL_STORE:/MODEL_STORE \
        --bind "${comfyui_models_src}:${comfyui_install}/models" \
        --bind "${bootstrap_script}:/opt/bootstrap.sh" \
        --env "PYTHONNOUSERSITE=1" \
        --env "HOME=${USER_CACHE_ROOT}/home" \
        --env "XDG_CACHE_HOME=${USER_CACHE_ROOT}" \
        --env "HF_HOME=${USER_CACHE_ROOT}/huggingface" \
        --env "USER_CACHE_ROOT=${USER_CACHE_ROOT}" \
        --env "DEBIAN_FRONTEND=noninteractive" \
        ${hf_env} \
        --env "COMFYUI_PORT=${PORT}" \
        "${COMFYUI_SIF}" \
        /usr/bin/bash /opt/bootstrap.sh &
    COMFYUI_PID=$!
    _comfyui_log "ComfyUI PID: ${COMFYUI_PID}"
}

# ============================ comfyui_wait_server_ready ======================
comfyui_wait_server_ready() {
    local max_wait="${COLD_START_MAX_SECONDS:-1500}"
    local elapsed=0
    _comfyui_log "waiting for ComfyUI to be ready (max ${max_wait}s)..."

    while [ "${elapsed}" -lt "${max_wait}" ]; do
        # Check if process is still alive
        if ! kill -0 "${COMFYUI_PID}" 2>/dev/null; then
            _comfyui_die "ComfyUI process died during startup"
            return 1
        fi

        # Poll health endpoint
        local resp
        resp=$(curl -s -o /dev/null -w '%{http_code}' \
              "http://127.0.0.1:${PORT}/system_stats" 2>/dev/null) || true
        if [ "${resp}" = "200" ]; then
            _comfyui_log "ComfyUI is ready (${elapsed}s)"
            return 0
        fi

        sleep 5
        elapsed=$((elapsed + 5))
        if [ $((elapsed % 30)) -eq 0 ]; then
            _comfyui_log "still waiting... (${elapsed}s elapsed)"
        fi
    done

    _comfyui_die "ComfyUI failed to become ready within ${max_wait}s"
    return 1
}

# ============================ comfyui_cleanup ================================
comfyui_cleanup() {
    _comfyui_log "cleaning up ComfyUI (PID ${COMFYUI_PID:-none})..."
    if [ -n "${COMFYUI_PID:-}" ] && kill -0 "${COMFYUI_PID}" 2>/dev/null; then
        kill "${COMFYUI_PID}" 2>/dev/null || true
        sleep 2
        kill -9 "${COMFYUI_PID}" 2>/dev/null || true
    fi
}

# ============================ Module load (same as sglang.sh) ================
module load cuda/13.1 >/dev/null 2>&1 || true
module load apptainer/1.4.1 squashfuse/0.5.2 >/dev/null 2>&1 || true

# ============================ Backend-agnostic aliases ========================
# worker.pbs calls vllm_* functions. Expose aliases under the vllm_ prefix
# that delegate to our comfyui_ implementations. Ray cluster functions are
# no-ops (ComfyUI doesn't use Ray — it's a single-process server).
vllm_setup_env()          { comfyui_setup_env "$@"; }
vllm_start_ray_cluster()  { :; }  # no-op — ComfyUI doesn't use Ray
vllm_wait_ray_cluster()   { :; }  # no-op
vllm_launch_server()      { comfyui_launch_server "$@"; }
vllm_wait_server_ready()  { comfyui_wait_server_ready "$@"; }
vllm_cleanup()            { comfyui_cleanup "$@"; }
