#!/usr/bin/env bash
# pbs/_backends/vllm_omni.sh — vLLM-Omni backend for diffusion image/video models.
#
# vLLM-Omni serves diffusion models via the `vllm serve <model> --omni` CLI
# wrapper (which registers the omni plugin), NOT `python3 -m
# vllm.entrypoints.openai.api_server` (that rejects --omni). Authoritative
# launch commands are the in-container examples at
# /app/vllm-omni/examples/online_serving/{text_to_image,text_to_video}/run_server.sh:
#   image: vllm serve <model> --omni --port P
#   video: vllm serve <model> --omni --port P --flow-shift 5.0 [--boundary-ratio ..]
#
# Exposes the same vllm_* interface worker.pbs calls.

source /opt/hpc_env.sh 2>/dev/null || true
_log() { printf '[%s] [vllm-omni] %s\n' "$(date '+%H:%M:%S')" "$*"; }
_die() { echo "[vllm-omni] FATAL: $*" >&2; exit 1; }

vomni_setup_env() {
    source /etc/profile.d/modules.sh 2>/dev/null || true
    module load cuda/13.1 apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null || true
    OMNI_SIF="${CONTAINER:-$CONTAINER_HOME}"
    [ -f "${OMNI_SIF}" ] || _die "SIF not found: ${OMNI_SIF}"
    export VLLM_SIF="${OMNI_SIF}"
    NNODES=1; export NNODES
    HEAD_NODE="$(hostname)"
    HEAD_IP="$(getent ahostsv4 "$(hostname)" | awk '{print $1}' | head -1)"
    [ -n "${HEAD_IP}" ] || HEAD_IP="127.0.0.1"
    export HEAD_IP
    USER_CACHE_ROOT="/MODEL_STORE/.cache/llm-gateway"
    mkdir -p "${USER_CACHE_ROOT}/huggingface" 2>/dev/null || true
    _log "SIF=${OMNI_SIF} TP=${TP:-1} MODEL_TYPE=${MODEL_TYPE:-?} WEIGHTS=${WEIGHTS_DIR}"
}

vomni_launch_server() {
    local extra=""
    case "${MODEL_TYPE:-}" in
        video_gen_native) extra="--flow-shift ${FLOW_SHIFT:-5.0}" ;;
    esac
    local tp_flag=""
    [ "${TP:-1}" -gt 1 ] && tp_flag="--tensor-parallel-size ${TP}"
    local custom="${CUSTOM_ARGS:-}"
    local log="${VLLM_LOG:-/MODEL_STORE/.cache/llm-gateway/vllm_omni_${PORT}.log}"
    # PBS exports CUDA_VISIBLE_DEVICES as GPU UUIDs (e.g. GPU-fd01695d-...); vLLM's
    # device_id_to_physical_device_id does int(...) on each entry and crashes on
    # UUIDs. The cgroup already isolates the allocated GPUs, exposing them as
    # indices 0..N-1, so remap the UUID list to integer indices.
    local cvd="${CUDA_VISIBLE_DEVICES:-}"
    if printf '%s' "${cvd}" | grep -q 'GPU-'; then
        local ngpu; ngpu=$(printf '%s' "${cvd}" | tr ',' '\n' | grep -c 'GPU-')
        cvd=$(seq -s, 0 $((ngpu - 1)))
        _log "remapped CUDA_VISIBLE_DEVICES UUIDs -> indices: ${cvd}"
    fi
    # The SCHEDULER_QUEUE queue hands out whole exclusive 8-GPU nodes, but a diffusion
    # parallel config may use fewer (world_size = cfg×tp×usp = hsdp_shard×repl).
    # vLLM-Omni asserts visible-device count == world_size, so cap the visible
    # set to exactly the GPUs this config uses (OMNI_NUM_GPUS from the -v env).
    if [ -n "${OMNI_NUM_GPUS:-}" ]; then
        cvd=$(printf '%s' "${cvd}" | tr ',' '\n' | head -n "${OMNI_NUM_GPUS}" | paste -sd, -)
        _log "capped CUDA_VISIBLE_DEVICES to OMNI_NUM_GPUS=${OMNI_NUM_GPUS}: ${cvd}"
    fi
    _log "vllm serve ${WEIGHTS_DIR} --omni ${tp_flag} ${extra} ${custom} -> :${PORT} (log ${log})"
    # shellcheck disable=SC2086
    apptainer exec --nv \
        --bind /MODEL_STORE:/MODEL_STORE --bind /SHARED_STORAGE:/SHARED_STORAGE \
        --env HF_HOME="${USER_CACHE_ROOT}/huggingface" \
        --env PYTHONNOUSERSITE=1 \
        --env CUDA_VISIBLE_DEVICES="${cvd}" \
        --env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        --env VLLM_HOST_IP="${HEAD_IP}" \
        "${OMNI_SIF}" \
        vllm serve "${WEIGHTS_DIR}" --omni \
            --served-model-name "${SERVED_NAME}" \
            --host 0.0.0.0 --port "${PORT}" \
            --trust-remote-code \
            ${tp_flag} ${extra} ${custom} \
        > "${log}" 2>&1 &
    VLLM_PID=$!
    export VLLM_LOG="${log}"
    _log "vLLM-Omni PID: ${VLLM_PID}"
}

vomni_wait_ready() {
    local max="${COLD_START_MAX_SECONDS:-1500}" el=0
    _log "waiting for /v1/models (max ${max}s)..."
    while [ "${el}" -lt "${max}" ]; do
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            _log "server died — last 40 log lines:"; tail -40 "${VLLM_LOG}" 2>/dev/null | sed 's/^/[vllm-omni-fail] /'
            _die "server process exited"; return 1
        fi
        [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null)" = "200" ] && { _log "ready (${el}s)"; return 0; }
        sleep 10; el=$((el+10))
        [ $((el % 60)) -eq 0 ] && _log "still waiting... (${el}s)"
    done
    _die "not ready in ${max}s"; return 1
}

vomni_cleanup() {
    [ -n "${VLLM_PID:-}" ] && kill "${VLLM_PID}" 2>/dev/null
    sleep 1; [ -n "${VLLM_PID:-}" ] && kill -9 "${VLLM_PID}" 2>/dev/null || true
}

# worker.pbs interface
vllm_setup_env()         { vomni_setup_env "$@"; }
vllm_start_ray_cluster() { :; }   # single-node only
vllm_wait_ray_cluster()  { :; }
vllm_launch_server()     { vomni_launch_server "$@"; }
vllm_wait_server_ready() { vomni_wait_ready "$@"; }
vllm_cleanup()           { vomni_cleanup "$@"; }
