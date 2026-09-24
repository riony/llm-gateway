#!/usr/bin/env bash
# _backends/meralion_asr.sh — MERaLiON-3 ASR sidecar backend for worker.pbs (2026-09-15).
#
# Launches the vendor sidecar (`meralion_3_asr.serve`, from the meralion-3-asr wheel in a
# PYTHONPATH overlay on shared storage) instead of a bare `vllm serve`. The sidecar owns an internal
# vLLM on 127.0.0.1 and exposes OpenAI-compatible POST /v1/audio/transcriptions plus
# GET /v1/models on ${HEAD_IP}:${PORT}. Same alias interface as comfyui.sh: worker.pbs
# calls vllm_setup_env / vllm_launch_server / vllm_wait_server_ready / vllm_cleanup.
#
# Facts baked in (probe job 65019, bench 64818):
#   - CUDA_VISIBLE_DEVICES: PBS exports a GPU UUID; the sidecar's vLLM needs an index.
#   - PYTHONNOUSERSITE=1: the host user-site (flashinfer 0.6.12) leaks into the container.
#   - --served-model-name: without it /v1/models reports the weights path as the id.
#   - --internal-port: pinned to a free local port picked here (0 = auto would race a
#     second 1-GPU worker on the same node) and exported as METRICS_URL, because the
#     sidecar has NO /metrics; worker.pbs's idle loop scrapes the internal vLLM instead.
#   - the sidecar ignores the `model` and `response_format` form fields; the gateway
#     enforces those.
# Overlay path: [backend_args].python_overlay in the model TOML (default below).

_masr_log() { printf '[%s] [meralion_asr] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
_masr_die() { _masr_log "ERROR: $*" >&2; return 1; }

_masr_validate_path() {
    local name="$1" val="$2"
    case "${val}" in
        ""|*[\;\&\|\`\$\(\)\<\>]*|*..*) _masr_die "${name}=${val@Q} is empty or unsafe"; return 1 ;;
    esac
}

masr_setup_env() {
    source /etc/profile.d/modules.sh 2>/dev/null || true
    module load apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null || true
    command -v apptainer >/dev/null 2>&1 || { _masr_die "apptainer not on PATH"; return 1; }

    HEAD_NODE="$(head -1 "${PBS_NODEFILE}")"
    NNODES=$(sort -u "${PBS_NODEFILE}" | wc -l)
    [ "${NNODES}" = 1 ] || { _masr_die "meralion_asr is single-node only (NNODES=${NNODES})"; return 1; }
    HEAD_IP=$(getent ahostsv4 "${HEAD_NODE}" 2>/dev/null | awk '/STREAM/ {print $1; exit}')
    [ -n "${HEAD_IP}" ] || HEAD_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
    [ -n "${HEAD_IP}" ] || HEAD_IP="${HEAD_NODE}"
    export HEAD_NODE HEAD_IP NNODES

    # PBS exports CUDA_VISIBLE_DEVICES as a UUID; the 1-GPU job sees exactly one GPU.
    export CUDA_VISIBLE_DEVICES=0

    MASR_OVERLAY="$(toml_section_get backend_args python_overlay 2>/dev/null || true)"
    MASR_OVERLAY="${MASR_OVERLAY:-/MODEL_STORE/llm-models/meralion_pkgs}"
    _masr_validate_path VLLM_SIF "${VLLM_SIF}" || return 1
    _masr_validate_path WEIGHTS_DIR "${WEIGHTS_DIR}" || return 1
    _masr_validate_path MASR_OVERLAY "${MASR_OVERLAY}" || return 1
    [ -d "${MASR_OVERLAY}/meralion_3_asr" ] || { _masr_die "overlay ${MASR_OVERLAY} has no meralion_3_asr package"; return 1; }

    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
    READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
    MASR_LOG_DIR="${LLM_GATEWAY_HOME:-/home/${USER}/CHECKOUT_ROOT/llm-gateway}/logs/workers"
    mkdir -p "${MASR_LOG_DIR}" 2>/dev/null || MASR_LOG_DIR="/tmp"
    VLLM_LOG="${MASR_LOG_DIR}/worker_${PBS_JOBID%%.*}.sidecar.log"
    MASR_INTERNAL_LOG="${MASR_LOG_DIR}/worker_${PBS_JOBID%%.*}.internal-vllm.log"
    export VLLM_LOG

    _masr_log "HEAD_NODE      : ${HEAD_NODE} (${HEAD_IP})"
    _masr_log "SIF            : ${VLLM_SIF}"
    _masr_log "WEIGHTS_DIR    : ${WEIGHTS_DIR}"
    _masr_log "OVERLAY        : ${MASR_OVERLAY}"
    _masr_log "SERVED_NAME    : ${SERVED_NAME}"
    _masr_log "PORT           : ${PORT}   GPU_MEM_UTIL: ${GPU_MEM_UTIL}"
}

# A free TCP port on 127.0.0.1 for the sidecar's internal vLLM, in the 18000-18999 range
# the vendor auto-picker uses (so nothing else on the node collides with it).
_masr_pick_internal_port() {
    python3 - <<'PY'
import socket, random
for _ in range(200):
    p = random.randint(18000, 18999)
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", p)); print(p); break
    except OSError:
        continue
    finally:
        s.close()
PY
}

masr_launch_server() {
    MASR_INTERNAL_PORT="$(_masr_pick_internal_port)"
    [ -n "${MASR_INTERNAL_PORT}" ] || { _masr_die "no free internal port"; return 1; }
    # worker.pbs's idle-loop backstop scrapes ${METRICS_URL} when set (the sidecar has no
    # /metrics); the internal server is plain vLLM, so the vllm:* metric names apply.
    export METRICS_URL="http://127.0.0.1:${MASR_INTERNAL_PORT}/metrics"
    _masr_log "launching sidecar on ${HEAD_IP}:${PORT} (internal vLLM on 127.0.0.1:${MASR_INTERNAL_PORT})"
    _masr_log "sidecar log    : ${VLLM_LOG}"
    _masr_log "internal log   : ${MASR_INTERNAL_LOG}"

    # setsid: the sidecar spawns the internal vLLM; killing the process group in cleanup
    # takes both down.
    setsid apptainer exec --nv \
        --bind /MODEL_STORE:/MODEL_STORE \
        --bind /SHARED_STORAGE:/SHARED_STORAGE \
        --env PYTHONPATH="${MASR_OVERLAY}" \
        --env PYTHONNOUSERSITE=1 \
        --env CUDA_VISIBLE_DEVICES=0 \
        --env HF_HUB_OFFLINE=1 \
        "${VLLM_SIF}" \
        python3 -m meralion_3_asr.serve serve \
            --model "${WEIGHTS_DIR}" \
            --served-model-name "${SERVED_NAME}" \
            --host "${HEAD_IP}" --port "${PORT}" \
            --internal-port "${MASR_INTERNAL_PORT}" \
            --gpu-memory-utilization "${GPU_MEM_UTIL}" \
            --internal-log "${MASR_INTERNAL_LOG}" \
        > "${VLLM_LOG}" 2>&1 &
    VLLM_PID=$!
    export VLLM_PID
    _masr_log "sidecar PID: ${VLLM_PID}"
}

masr_wait_server_ready() {
    local deadline=$(( $(date +%s) + READY_TIMEOUT_S )) started_at=$(date +%s) out id
    _masr_log "waiting for the sidecar on ${HEAD_IP}:${PORT} (timeout ${READY_TIMEOUT_S}s)..."
    while [ "$(date +%s)" -lt "${deadline}" ]; do
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            _masr_log "ERROR: sidecar died — last 60 log lines:"
            tail -60 "${VLLM_LOG}" 2>/dev/null | sed 's|^|[sidecar-fail] |' || true
            tail -30 "${MASR_INTERNAL_LOG}" 2>/dev/null | sed 's|^|[internal-fail] |' || true
            return 1
        fi
        out="$(curl -fsS --max-time 3 "http://${HEAD_IP}:${PORT}/v1/models" 2>/dev/null || true)"
        if [ -n "${out}" ]; then
            id="$(printf '%s' "${out}" | python3 -c 'import sys,json; print((json.load(sys.stdin).get("data") or [{}])[0].get("id",""))' 2>/dev/null || true)"
            if [ "${id}" = "${SERVED_NAME}" ]; then
                _masr_log "sidecar ready after $(( $(date +%s) - started_at ))s (model id ${id})"
                return 0
            fi
            _masr_die "sidecar up but /v1/models reports id ${id@Q}, expected ${SERVED_NAME@Q}"
            return 1
        fi
        sleep 5
    done
    _masr_log "ERROR: sidecar not ready within ${READY_TIMEOUT_S}s"
    tail -60 "${VLLM_LOG}" 2>/dev/null | sed 's|^|[sidecar-fail] |' || true
    return 1
}

masr_cleanup() {
    _masr_log "cleaning up sidecar (PID ${VLLM_PID:-none}) and its internal vLLM..."
    if [ -n "${VLLM_PID:-}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        kill -TERM -- "-${VLLM_PID}" 2>/dev/null || kill -TERM "${VLLM_PID}" 2>/dev/null || true
        sleep 10
        kill -KILL -- "-${VLLM_PID}" 2>/dev/null || kill -KILL "${VLLM_PID}" 2>/dev/null || true
    fi
}

# ============================ Backend-agnostic aliases ========================
vllm_setup_env()          { masr_setup_env "$@"; }
vllm_start_ray_cluster()  { :; }
vllm_wait_ray_cluster()   { :; }
vllm_launch_server()      { masr_launch_server "$@"; }
vllm_wait_server_ready()  { masr_wait_server_ready "$@"; }
vllm_cleanup()            { masr_cleanup "$@"; }
