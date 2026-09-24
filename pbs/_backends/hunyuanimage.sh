#!/usr/bin/env bash
# pbs/_backends/hunyuanimage.sh — HunyuanImage-3.0 multi-GPU vLLM backend.
#
# Mirrors vllm.sh's interface (vllm_setup_env, vllm_launch_server, etc.)
# but runs Tencent's run_vllm_server.sh instead of bare `vllm serve`.
# This is needed because HunyuanImage-3.0 is an AR+Diffusion (Transfusion)
# model with custom serving code — not standard vLLM.

source /opt/hpc_env.sh 2>/dev/null || true

_log() { echo "[hunyuanimage] $*"; }
_die() { echo "[hunyuanimage] FATAL: $*" >&2; exit 1; }

hunyuan_setup_env() {
    source /etc/profile.d/modules.sh 2>/dev/null || true
    module load cuda/13.1 apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null || true
    HUNYUAN_SIF="${CONTAINER:-$CONTAINER_HOME}"
    NNODES=1; export NNODES
    HEAD_NODE="$(hostname)"
    HEAD_IP="$(getent ahostsv4 "$(hostname)" | awk '{print $1}' | head -1)"
    export HEAD_IP
    USER_CACHE_ROOT="/MODEL_STORE/.cache/llm-gateway"
    export VLLM_SIF="$HUNYUAN_SIF"
    _log "SIF=${HUNYUAN_SIF}, TP=${TP}, WEIGHTS_DIR=${WEIGHTS_DIR}"
}

hunyuan_launch_server() {
    # Tencent's vllm_infer/run_vllm_server.sh takes ONLY the model path ($1)
    # and hardcodes -tp 8 + default port 8000 — extra args are silently
    # ignored. So replicate its exact `vllm serve` invocation directly, with
    # our --port/--served-model-name and the toml's TP. (Repo lives at
    # /root/HunyuanImage-3.0 in the official-recipe container, but no cd is
    # needed: the custom fork registers HunyuanImage3ForCausalMM natively.)
    local log="${VLLM_LOG:-/MODEL_STORE/.cache/llm-gateway/hunyuan_${PORT}.log}"
    # PBS exports CUDA_VISIBLE_DEVICES as GPU UUIDs; vLLM int()s them. Remap
    # to indices (same fix as vllm_omni.sh).
    local cvd="${CUDA_VISIBLE_DEVICES:-}"
    if printf '%s' "${cvd}" | grep -q 'GPU-'; then
        local ngpu; ngpu=$(printf '%s' "${cvd}" | tr ',' '\n' | grep -c 'GPU-')
        cvd=$(seq -s, 0 $((ngpu - 1)))
        _log "remapped CUDA_VISIBLE_DEVICES UUIDs -> indices: ${cvd}"
    fi
    _log "launching HunyuanImage-3.0 vLLM server (TP=${TP}) on :${PORT} (log ${log})"
    # Two compat fixes vs the current tencent/HunyuanImage-3.0 package (3.0.0):
    #  (a) its __init__ does `from utils import ...` — needs the repo dir on
    #      PYTHONPATH so top-level `utils`/`hunyuan_image_3` resolve.
    #  (b) the kippergong vLLM fork imports `hunyuan_image_3.hunyuan`, renamed to
    #      `modeling_hunyuan_image_3` in 3.0.0 — bind a patched orchestrator that
    #      imports the class from the new module name.
    local orch_patch=/SHARED_STORAGE/hyi3_patch/hunyuan_image3_orchestrator.py
    apptainer exec --nv \
        --bind /MODEL_STORE:/MODEL_STORE \
        --bind /SHARED_STORAGE:/SHARED_STORAGE \
        --bind "${orch_patch}:/root/vllm-hyi3/vllm/multimodal/tasks/hunyuan_image3_orchestrator.py" \
        --env HF_HOME="${USER_CACHE_ROOT}/huggingface" \
        --env PYTHONNOUSERSITE=1 \
        --env PYTHONPATH=/root/HunyuanImage-3.0 \
        --env CUDA_VISIBLE_DEVICES="${cvd}" \
        --env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        --env VLLM_ENABLE_HUNYUAN_IMAGE3_TASK=1 \
        --env MULTI_MODA_SAVE_PATH=/tmp/hunyuan_image3/png/ \
        "${HUNYUAN_SIF}" \
        vllm serve "${WEIGHTS_DIR}" \
            --trust-remote-code \
            --served-model-name "${SERVED_NAME}" \
            --host 0.0.0.0 --port "${PORT}" \
            --max-model-len 10000 \
            --gpu-memory-utilization 0.6 \
            --no-enable-prefix-caching \
            --no-enable-chunked-prefill \
            --max-num-batched-tokens 10000 \
            --max-num-seqs 1 \
            --enforce-eager \
            --trust-request-chat-template \
            -tp "${TP}" \
        > "${log}" 2>&1 &
    HUNYUAN_PID=$!
    export VLLM_LOG="${log}"
    VLLM_PID=$HUNYUAN_PID   # worker.pbs watches VLLM_PID
}

hunyuan_wait_server_ready() {
    # 80B load across multiple GPUs is slow — allow ~20 min
    local max="${READY_TIMEOUT_S:-1800}" el=0
    while [ "$el" -lt "$max" ]; do
        if ! kill -0 "${HUNYUAN_PID}" 2>/dev/null; then
            _log "server died — last 40 log lines:"
            tail -40 "${VLLM_LOG}" 2>/dev/null | sed 's/^/[hunyuan-fail] /'
            _die "server died"; return 1
        fi
        [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/v1/models 2>/dev/null)" = "200" ] && return 0
        sleep 10; el=$((el+10))
        [ $((el % 60)) -eq 0 ] && _log "waiting for server... (${el}s/${max}s)"
    done
    _die "not ready in ${max}s"
    return 1
}

hunyuan_cleanup() { kill "${HUNYUAN_PID}" 2>/dev/null; }

# worker.pbs calls the vllm_* names:
vllm_setup_env()         { hunyuan_setup_env "$@"; }
vllm_start_ray_cluster() { :; }   # single-node TP — no Ray
vllm_wait_ray_cluster()  { :; }
vllm_launch_server()     { hunyuan_launch_server "$@"; }
vllm_wait_server_ready() { hunyuan_wait_server_ready "$@"; }
vllm_cleanup()           { hunyuan_cleanup "$@"; }
