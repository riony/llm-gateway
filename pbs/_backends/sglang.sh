# Shellcheck shell=bash
# sglang.sh — SGLang backend launcher (peer of _backends/vllm.sh).
#
# Sourced (not executed) by worker.pbs when [backend].name = "sglang".
# Same public surface as vllm.sh — caller does:
#   sglang_setup_env
#   sglang_start_ray_cluster <gpus_per_node>     # no-op single-node
#   sglang_wait_ray_cluster  <expected_gpus>     # no-op single-node
#   sglang_launch_server
#   sglang_wait_server_ready
#   ...                                          # idle loop in worker.pbs
#   sglang_cleanup
#
# SGLang vs vLLM differences:
#   - Single binary entry point: `python3 -m sglang.launch_server`
#   - Flag names mostly aligned: --model-path, --tp, --host, --port,
#     --max-running-requests, --tool-call-parser, --reasoning-parser
#   - Multi-node uses --nnodes/--node-rank/--dist-init-addr (no Ray needed),
#     so multi-node is simpler than vLLM here; still scoped to single-node
#     for the GLM-5.2-FP8 / H200 target.
#   - Health endpoint is the same /v1/models OpenAI surface.
#
# Required env (caller-provided): SGLANG_SIF (or CONTAINER from TOML),
#   WEIGHTS_DIR, SERVED_NAME, TP, PP, MAX_LEN, GPU_MEM_UTIL, PORT.
# Optional: TOOL_CALL_PARSER, REASONING_PARSER, READY_TIMEOUT_S.

set -u

# ============================ Source canonical cluster env ===================
# Same hpc_env.sh search as vllm.sh so NCCL/IB constants come from one place.
_find_hpc_env() {
    local p
    for p in "${HPC_ENV:-}" \
             "${LLM_GATEWAY_HOME:-}/../pbs/common/hpc_env.sh" \
             "/home/${USER}/CHECKOUT_ROOT/pbs/common/hpc_env.sh" \
             "/home/CLUSTER_USER/CHECKOUT_ROOT/pbs/common/hpc_env.sh" \
             "<cluster-env-script>" \
             "/usr/local/CHECKOUT_ROOT/pbs/common/hpc_env.sh"; do
        [ -n "${p}" ] && [ -f "${p}" ] && { echo "${p}"; return 0; }
    done
    return 1
}
_HPC_ENV="$(_find_hpc_env || true)"
if [ -n "${_HPC_ENV}" ]; then
    # shellcheck disable=SC1090
    source "${_HPC_ENV}"
    echo "[sglang.sh] sourced IB/NCCL constants from ${_HPC_ENV}" >&2
else
    echo "[sglang.sh] WARN: hpc_env.sh not found; using inline IB/NCCL constants" >&2
    IB_HCA="mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9"
    MPI_IFACE="bond0.103"
    APPTAINER_BINDS="--bind /dev/infiniband:/dev/infiniband --bind /tmp:/tmp"
fi

# ============================ Helpers ========================================
_sglang_log() { printf '[%s] [sglang] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
_sglang_die() { _sglang_log "ERROR: $*" >&2; return 1; }

_sglang_validate_path() {
    local name="$1" value="$2"
    if ! [[ "${value}" =~ ^[A-Za-z0-9_./@:-]+$ ]]; then
        echo "[sglang.sh] ERROR: ${name} contains unsafe characters: ${value}" >&2
        return 1
    fi
}

# ============================ sglang_setup_env ================================
# Mirrors vllm_setup_env: module loads, IP discovery, cache dirs.
# Renames VLLM_SIF -> SGLANG_SIF; everything else is identical so the worker
# can swap backends with no env changes upstream.
sglang_setup_env() {
    source /etc/profile.d/modules.sh 2>/dev/null || true
    module purge || true
    module load cuda/13.1
    module load apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null || true

    command -v apptainer >/dev/null 2>&1 || { _sglang_die "apptainer not on PATH"; return 1; }

    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"   # SGLang names this --mem-fraction-static
    READY_TIMEOUT_S="${READY_TIMEOUT_S:-1500}"

    export NCCL_IB_HCA="${IB_HCA}"
    export NCCL_SOCKET_IFNAME="${MPI_IFACE}"
    export GLOO_SOCKET_IFNAME="${MPI_IFACE}"
    export UCX_NET_DEVICES="${UCX_DEVS:-}"
    export UCX_TLS="${UCX_TLS:-sm,cuda_copy,rc,self}"
    export UCX_WARN_UNUSED_ENV_VARS=n

    # Kimi K3 / SGLang kimi-k3 image env vars (harmless on other models).
    export NCCL_MNNVL_ENABLE="${NCCL_MNNVL_ENABLE:-1}"
    export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-1}"
    export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK="${SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK:-0}"
    export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-1}"
    # trtllm_gen_moe_cubin_pool: pre-compiled MoE kernels for K3.
    local cubin="/SHARED_STORAGE/trtllm_gen_moe_cubin_pool/trtllm_gen_moe_cubin_pool_20260617_v0613rc1"
    [ -d "${cubin}" ] && export SGLANG_TRTLLM_GEN_MOE_CUBIN_POOL="${cubin}"

    # Distinct hosts in PBS's OWN vnode order — deliberately not `sort -u`.
    # The rank loop targets peers with `pbsdsh -n <rank>`, which indexes vnodes
    # in nodefile order. `sort -u` reorders alphabetically, so on a nodefile PBS
    # hands back unsorted (e.g. node19,node13,node14,node17) the old list dropped the
    # alphabetically-first host and kept HEAD_NODE, making every
    # "launching rank N on <node>" line name the wrong machine — precisely when
    # someone is reading those logs to debug a multi-node boot. Rank targeting
    # was still correct (pbsdsh -n drives it), so this only ever mislabelled.
    # `awk '!seen[$0]++'` dedupes while preserving first-occurrence order, so
    # element 0 is mother superior (where this script runs) and element i is
    # the target of `pbsdsh -n i`.
    HEAD_NODE="$(head -1 "${PBS_NODEFILE}")"
    WORKER_NODES="$(awk '!seen[$0]++' "${PBS_NODEFILE}" | tail -n +2 | tr '\n' ' ')"
    NNODES=$(awk '!seen[$0]++' "${PBS_NODEFILE}" | wc -l)
    HEAD_IP=$(getent ahostsv4 "${HEAD_NODE}" 2>/dev/null | awk '/STREAM/ {print $1; exit}')
    [ -n "${HEAD_IP}" ] || HEAD_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
    [ -n "${HEAD_IP}" ] || HEAD_IP="${HEAD_NODE}"

    # Resolve container — prefer SGLANG_SIF, fall back to CONTAINER from TOML.
    if [ -z "${SGLANG_SIF:-}" ] && [ -n "${VLLM_SIF:-}" ]; then
        # worker.pbs exports VLLM_SIF from [backend].container — repurpose so
        # the caller can use the same code path for either backend's container.
        SGLANG_SIF="${VLLM_SIF}"
    fi
    [ -n "${SGLANG_SIF:-}" ] || { _sglang_die "SGLANG_SIF (or CONTAINER from TOML) not set"; return 1; }
    [ -f "${SGLANG_SIF}" ] || { _sglang_die "SGLANG_SIF not found: ${SGLANG_SIF}"; return 1; }

    _sglang_validate_path SGLANG_SIF "${SGLANG_SIF}"  || return 1
    _sglang_validate_path WEIGHTS_DIR "${WEIGHTS_DIR}" || return 1

    _sglang_log "HEAD_NODE          : ${HEAD_NODE} (${HEAD_IP})"
    _sglang_log "NNODES             : ${NNODES}"
    _sglang_log "NCCL_IB_HCA        : ${NCCL_IB_HCA}"
    _sglang_log "NCCL_SOCKET_IFNAME : ${NCCL_SOCKET_IFNAME}"
    _sglang_log "SGLANG_SIF         : ${SGLANG_SIF}"
}

# Apptainer launcher mirrors the vLLM one — same cache discipline.
# Cache root preference (2026-07-04, after the shared volume hit 100%):
#   1. /MODEL_STORE/.cache   — 23 TB scratch, mounted on all compute
#      + datamover nodes (NOT the head node — this code runs inside jobs)
#   2. /SHARED_STORAGE (legacy)      — if scratch is missing on some node class
#   3. node-local /tmp             — last resort; costs a per-node kernel
#      recompile (~1-2 min first boot) but never blocks serving
# A candidate must be mkdir-able AND have >= 2 GB free.
_pick_cache_root() {
    local cand free_kb
    for cand in "/MODEL_STORE/.cache/llm-gateway" \
                "/SHARED_STORAGE/.cache/llm-gateway"; do
        if mkdir -p "${cand}/triton" 2>/dev/null; then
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
# Container-scoped cache dirs (2026-09-10): dev-preview SIFs ship a different
# Triton than release SIFs; sharing one triton/ dir across them corrupts cache
# entries cross-version (KeyError "Unknown key: 'cubin'" at CUDA-graph capture,
# job 61779). Scope triton + deep_gemm (version-stamped compilers) by container
# basename; sglang/torch/home stay shared (version-agnostic).
_sif_tag="$(basename "${SGLANG_SIF:-${VLLM_SIF:-none}}" .sif)"
if [ -n "${_sif_tag}" ] && [ "${_sif_tag}" != "none" ]; then
    USER_CACHE_ROOT="${USER_CACHE_ROOT}/${_sif_tag}"
    echo "[sglang.sh] cache root (container-scoped): ${USER_CACHE_ROOT}" >&2
fi
echo "[sglang.sh] cache root: ${USER_CACHE_ROOT}" >&2
mkdir -p "${USER_CACHE_ROOT}/sglang" "${USER_CACHE_ROOT}/triton" \
         "${USER_CACHE_ROOT}/torch" "${USER_CACHE_ROOT}/home" \
         "${USER_CACHE_ROOT}/deep_gemm/cache" 2>/dev/null || true

# B2a (v0.5.1): this file's own directory (the redaction filter and the key helper live here).
_LLMGW_BACKEND_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# v0.4.0: start sglang.launch_server's own __main__ with --api-key appended IN MEMORY from
# the environment (LLMGW_WORKER_KEY, removed before any child process starts).
_LLMGW_SGLANG_SHIM='import os, runpy, sys
k = os.environ.pop("LLMGW_WORKER_KEY", "")
if not k:
    sys.exit("llmgw: LLMGW_WORKER_KEY missing; refusing to start without the worker key")
sys.argv = ["sglang.launch_server"] + sys.argv[1:] + ["--api-key", k]
runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)'

# v0.4.0 (review of f2cc64f, finding 3): is the listening socket on ${PORT} held by THIS
# job's server? Every LISTEN socket on the port (/proc/net/tcp{,6}) must belong to our uid
# and its inode must be an open fd of a process in VLLM_PID's tree. Checked before the
# job ever sends its key to the port, and again every 10 s while it serves. Exit 0 = ours.
# v0.5.4: the check lives in llmgw_listener.py, shared with vllm.sh.
sglang_listener_is_ours() {
    python3 "${_LLMGW_BACKEND_HERE}/llmgw_listener.py" "${PORT}" "${VLLM_PID}"
}

_sglang_apptainer_cmd() {
    local hf_env=""
    if [ -n "${HF_TOKEN:-}" ]; then
        hf_env="--env HF_TOKEN=${HF_TOKEN}"
    fi
    echo "apptainer exec --nv --cleanenv ${APPTAINER_BINDS} \
        --bind /SHARED_STORAGE:/SHARED_STORAGE \
        --bind /MODEL_STORE:/MODEL_STORE \
        --env PYTHONNOUSERSITE=1 \
        --env PYTHONPATH= \
        --env HOME=${USER_CACHE_ROOT}/home \
        --env XDG_CACHE_HOME=${USER_CACHE_ROOT} \
        --env SGLANG_CACHE_DIR=${USER_CACHE_ROOT}/sglang \
        --env SGLANG_DG_CACHE_DIR=${USER_CACHE_ROOT}/deep_gemm \
        --env TRITON_CACHE_DIR=${USER_CACHE_ROOT}/triton \
        --env TORCHINDUCTOR_CACHE_DIR=${USER_CACHE_ROOT}/torch/inductor \
        --env HF_HOME=${USER_CACHE_ROOT}/huggingface \
        ${hf_env} \
        --env NCCL_IB_HCA=${IB_HCA} \
        --env NCCL_SOCKET_IFNAME=${MPI_IFACE} \
        --env GLOO_SOCKET_IFNAME=${MPI_IFACE} \
        --env UCX_NET_DEVICES=${UCX_DEVS:-} \
        --env UCX_TLS=${UCX_TLS:-sm,cuda_copy,rc,self} \
        --env NCCL_MNNVL_ENABLE=${NCCL_MNNVL_ENABLE:-1} \
        --env NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-1} \
        --env SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=${SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK:-0} \
        --env FLASHINFER_DISABLE_VERSION_CHECK=${FLASHINFER_DISABLE_VERSION_CHECK:-1} \
        ${SGLANG_DSV4_FP4_EXPERTS:+--env SGLANG_DSV4_FP4_EXPERTS=${SGLANG_DSV4_FP4_EXPERTS}} \
        ${SGLANG_TRTLLM_GEN_MOE_CUBIN_POOL:+--env SGLANG_TRTLLM_GEN_MOE_CUBIN_POOL=${SGLANG_TRTLLM_GEN_MOE_CUBIN_POOL}} \
        ${SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE:+--env SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE=${SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE}} \
        ${SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D:+--env SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=${SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D}}"
}

# ============================ sglang_start_ray_cluster =======================
# SGLang doesn't use Ray — multi-node uses its own --nnodes/--node-rank
# torch.distributed bootstrap, launched inside sglang_launch_server. These
# remain no-ops so the worker.pbs control flow stays backend-agnostic.
sglang_start_ray_cluster() {
    if [ "${NNODES:-1}" -le 1 ]; then
        _sglang_log "single-node mode — no cluster bootstrap needed"
    else
        _sglang_log "multi-node mode (${NNODES} nodes) — ranks launch in sglang_launch_server"
    fi
    return 0
}
sglang_wait_ray_cluster() {
    return 0
}

# ============================ sglang_launch_server ============================
sglang_launch_server() {
    VLLM_LOG="${VLLM_LOG:-${LLM_GATEWAY_HOME:-${PBS_O_WORKDIR}}/logs/workers/sglang_${PBS_JOBID%%.*}.log}"
    _sglang_log "launching SGLang server on ${HEAD_IP}:${PORT} (TP=${TP})"
    _sglang_log "log -> ${VLLM_LOG}"

    local apptainer_run
    apptainer_run="$(_sglang_apptainer_cmd)"

    # Tool/reasoning parser flags (same registered names as vLLM 0.23: glm47/glm45)
    local tool_flags=""
    if [ -n "${TOOL_CALL_PARSER:-}" ]; then
        tool_flags="${tool_flags} --tool-call-parser ${TOOL_CALL_PARSER}"
        _sglang_log "tool-call-parser: ${TOOL_CALL_PARSER}"
    fi
    if [ -n "${REASONING_PARSER:-}" ]; then
        tool_flags="${tool_flags} --reasoning-parser ${REASONING_PARSER}"
        _sglang_log "reasoning-parser: ${REASONING_PARSER}"
    fi

    # SGLang does not have a direct --override-generation-config equivalent;
    # sampling defaults are baked into the request-level sampling_params or
    # come from the model's generation_config.json (already temp=1.0/top_p=0.95
    # for our weights). The chat template's reasoning_effort='max' default is
    # already the implicit fallback in the GLM-5.2 chat_template.jinja, so we
    # don't need a server-side --default-chat-template-kwargs flag here.
    # Reasoning thus matches vLLM behavior by default.

    # Hierarchical KV cache — extends the radix cache with a CPU tier so
    # cold pages spill to host RAM instead of capping max_total_num_tokens
    # at the GPU pool. Critical for very long contexts on DSA models where
    # only top-K tokens are attended at any decode step.
    #   hicache_ratio  = CPU pool size / GPU pool size  (2.0 default; we use
    #                    larger ratios because we have plenty of host RAM)
    #   hicache_io_backend = kernel | direct  (kernel = use kernel DMA, faster)
    #   hicache_mem_layout = page_first | layer_first
    local hicache_flags=""
    if [ "${ENABLE_HICACHE:-}" = "true" ]; then
        hicache_flags="--enable-hierarchical-cache"
        if [ -n "${HICACHE_RATIO:-}" ]; then
            hicache_flags="${hicache_flags} --hicache-ratio ${HICACHE_RATIO}"
        fi
        if [ -n "${HICACHE_IO_BACKEND:-}" ]; then
            hicache_flags="${hicache_flags} --hicache-io-backend ${HICACHE_IO_BACKEND}"
        fi
        _sglang_log "hierarchical-cache: ON (ratio=${HICACHE_RATIO:-default}, io=${HICACHE_IO_BACKEND:-default})"
    fi

    # KV-cache dtype + attention backend overrides — used to test FP8 KV on
    # Hopper (default behavior is bf16 + DSA dispatcher). Setting either
    # disables some auto-selection logic, so leave unset unless probing.
    local kv_flags=""
    if [ -n "${KV_CACHE_DTYPE:-}" ]; then
        kv_flags="${kv_flags} --kv-cache-dtype ${KV_CACHE_DTYPE}"
        _sglang_log "kv-cache-dtype override: ${KV_CACHE_DTYPE}"
    fi
    if [ -n "${ATTENTION_BACKEND:-}" ]; then
        kv_flags="${kv_flags} --attention-backend ${ATTENTION_BACKEND}"
        _sglang_log "attention-backend override: ${ATTENTION_BACKEND}"
    fi
    # Cap on concurrent request slots. Hybrid-attention models (gemma4:
    # mamba/linear-attn state cache ~49 MB PER SLOT) allocate per-slot state
    # up front — the SGLang default (~2048 slots) blows the memory budget on
    # co-hosted / small-fraction deployments. Set from the model TOML.
    if [ -n "${MAX_RUNNING_REQUESTS:-}" ]; then
        kv_flags="${kv_flags} --max-running-requests ${MAX_RUNNING_REQUESTS}"
        _sglang_log "max-running-requests: ${MAX_RUNNING_REQUESTS}"
    fi

    # Prometheus /metrics endpoint. SGLang ships it off by default; we want it
    # on so the worker idle backstop sees activity counters and operators can
    # attribute TTFT regressions to queue depth vs KV pressure.
    local metrics_flags=""
    if [ "${ENABLE_METRICS:-}" = "true" ]; then
        metrics_flags="--enable-metrics"
        _sglang_log "metrics: ON (/metrics will expose sglang:* counters)"
    fi

    # Multimodal (vision). Declared per-model via [backend_args].enable_multimodal
    # in the model TOML. SGLang does NOT auto-detect vision towers for all
    # checkpoints (gemma3/kimi-k3 both log "Multimodal is disabled" without
    # this flag, 2026-08-12). Enabling loads the vision encoder + multimodal
    # cache into HBM — verify memory headroom before flipping on a tight pool.
    local mm_flags=""
    if [ "${ENABLE_MULTIMODAL:-}" = "true" ]; then
        mm_flags="--enable-multimodal"
        _sglang_log "multimodal: ON (vision encoder loaded)"
    fi

    # v0.3.64 request priority: set only by the gateway ([priority] mode = "enforce",
    # for the groups in [priority].groups) via worker_submit.sh. Each request carries
    # the gateway's per-user priority; when the server is full, higher values start
    # first. A running request is paused only for an arrival at least the threshold
    # higher. Requests without the field get the default (the user base level).
    local priority_flags=""
    if [ "${LLMGW_PRIORITY_SCHEDULING:-}" = "1" ]; then
        priority_flags="--enable-priority-scheduling"
        if [ -n "${LLMGW_PRIORITY_PREEMPT_THRESHOLD:-}" ]; then
            priority_flags="${priority_flags} --priority-scheduling-preemption-threshold ${LLMGW_PRIORITY_PREEMPT_THRESHOLD}"
        fi
        if [ -n "${LLMGW_PRIORITY_DEFAULT:-}" ]; then
            priority_flags="${priority_flags} --default-priority-value ${LLMGW_PRIORITY_DEFAULT}"
        fi
        _sglang_log "priority scheduling: ON (${priority_flags})"
    fi

    # Custom args from model TOML [backend_args].custom_args — free-text
    # SGLang flags passed verbatim (e.g. --ep-size, --moe-runner-backend).
    local custom_flags="${CUSTOM_ARGS:-}"
    if [ -n "${custom_flags}" ]; then
        _sglang_log "custom_args: ${custom_flags}"
    fi

    # Multi-node (2x4 split shape): identical launch args on every rank plus
    # --nnodes/--node-rank/--dist-init-addr. Only rank 0 serves HTTP. Ranks
    # 1..N-1 are launched over pbsdsh (part of the PBS job, so PBS kills
    # them with the job) via a generated launcher script on the shared home
    # FS — sidesteps positional-arg escaping across two shell layers.
    local dist_flags=""
    if [ "${NNODES:-1}" -ge 2 ]; then
        local dist_port=$(( PORT + 1 ))
        dist_flags="--nnodes ${NNODES} --dist-init-addr ${HEAD_IP}:${dist_port}"
        _sglang_log "multi-node: nnodes=${NNODES} dist-init=${HEAD_IP}:${dist_port}"

        local rank=1
        local node
        for node in ${WORKER_NODES}; do
            local launcher="${PBS_O_WORKDIR}/sglang_rank_${PBS_JOBID%%.*}_${rank}.sh"
            cat > "${launcher}" <<RANKEOF
#!/bin/bash
# Auto-generated rank-${rank} launcher for job ${PBS_JOBID} — safe to delete.
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge >/dev/null 2>&1 || true
module load cuda/13.1 >/dev/null 2>&1 || true
module load apptainer/1.4.1 squashfuse/0.5.2 >/dev/null 2>&1 || true
# Pipe this remote rank's OWN stdout/stderr to a shared-FS path the head can
# read. `pbsdsh -n <rank> -- bash launcher` does NOT forward the remote
# process's stdout back to the outer `> file 2>&1` — only pbsdsh's own "task
# exit status" message lands there (2026-08-13: masked a fatal 137/SIGKILL as a
# bare "Connection closed by peer"). Redirect here so the rank's real apptainer
# output is preserved for diagnosis.
exec > "${VLLM_LOG}.rank${rank}" 2>&1
exec $(_sglang_apptainer_cmd) \\
    "${SGLANG_SIF}" \\
    python3 -m sglang.launch_server \\
        --model-path "${WEIGHTS_DIR}" \\
        --served-model-name "${SERVED_NAME}" \\
        --tp "${TP}" \\
        $([ "${PP:-1}" -gt 1 ] && echo "--pp-size ${PP}") \\
        --context-length "${MAX_LEN}" \\
        --mem-fraction-static "${GPU_MEM_UTIL}" \\
        --trust-remote-code \\
        ${tool_flags} \\
        ${hicache_flags} \\
        ${kv_flags} \\
        ${mm_flags} \\
        ${metrics_flags} \\
        ${priority_flags} \\
        ${custom_flags} \\
        --nnodes ${NNODES} \\
        --node-rank ${rank} \\
        --dist-init-addr ${HEAD_IP}:${dist_port} \\
        --host 0.0.0.0 \\
        --port "${PORT}"
RANKEOF
            chmod +x "${launcher}"
            _sglang_log "launching rank ${rank} on ${node} (log: ${VLLM_LOG}.rank${rank})"
            pbsdsh -n ${rank} -- bash "${launcher}" \
                > "${VLLM_LOG}.rank${rank}.pbsdsh" 2>&1 &
            RANK_PIDS="${RANK_PIDS:-} $!"
            rank=$(( rank + 1 ))
        done
        dist_flags="${dist_flags} --node-rank 0"
    fi

    # v0.4.0: with a per-job worker key (identity groups), start SGLang's own __main__
    # through a shim that appends --api-key from the environment: the key never appears in
    # /proc/<pid>/cmdline (sys.argv is changed in memory only). Unset = unchanged launch.
    local entry=(python3 -m sglang.launch_server)
    local keyed=0
    if [ -n "${APPTAINERENV_LLMGW_WORKER_KEY:-}" ]; then
        entry=(python3 -c "${_LLMGW_SGLANG_SHIM}")
        keyed=1
        # B2a: only the gateway can reach a keyed server, so it may set request ids and
        # priorities by header (x-override-rid / x-override-priority; it strips any a client
        # sends). Never on an unkeyed server, where anyone could use them.
        export APPTAINERENV_SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1
        _sglang_log "worker key: ON (the server enforces this job's key; /health and /metrics stay open; header overrides on; log redacted)"
    fi
    # B2a: the argv is built once, with exactly the word splitting the launch always had,
    # then started one of two ways. Unkeyed (every launch before B2a, and course-101's
    # worker_multi.pbs): output straight to the log, as before. Keyed: through the redaction
    # filter (_sglang_redact_sink). $! is the server either way, never the filter.
    # shellcheck disable=SC2086,SC2206
    local cmd=(${apptainer_run}
        "${SGLANG_SIF}"
        "${entry[@]}"
            --model-path "${WEIGHTS_DIR}"
            --served-model-name "${SERVED_NAME}"
            --tp "${TP}"
            $([ "${PP:-1}" -gt 1 ] && echo "--pp-size ${PP}")
            --context-length "${MAX_LEN}"
            --mem-fraction-static "${GPU_MEM_UTIL}"
            --trust-remote-code
            ${tool_flags}
            ${hicache_flags}
            ${kv_flags}
            ${mm_flags}
            ${metrics_flags}
            ${priority_flags}
            ${custom_flags}
            ${dist_flags}
            --host 0.0.0.0
            --port "${PORT}")
    if [ "${keyed}" = "1" ]; then
        "${cmd[@]}" > >(_sglang_redact_sink) 2>&1 &
    else
        "${cmd[@]}" > "${VLLM_LOG}" 2>&1 &
    fi
    VLLM_PID=$!
    _sglang_log "SGLang PID: ${VLLM_PID}"
}

# B2a: a keyed server's output passes through llmgw_redact.py before it reaches the log:
# SGLang prints its ServerArgs with api_key in plain text (B0 test, job 88067). The key
# reaches the filter through the environment, never its argv.
_sglang_redact_sink() {
    exec python3 -u "${_LLMGW_BACKEND_HERE}/llmgw_redact.py" APPTAINERENV_LLMGW_WORKER_KEY > "${VLLM_LOG}"
}

# ============================ sglang_wait_server_ready ========================
sglang_wait_server_ready() {
    local deadline=$(( $(date +%s) + READY_TIMEOUT_S ))
    local started_at=$(date +%s)
    _sglang_log "waiting for SGLang to bind ${HEAD_IP}:${PORT} (timeout ${READY_TIMEOUT_S}s)..."
    while [ "$(date +%s)" -lt "${deadline}" ]; do
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            _sglang_log "ERROR: SGLang process died — last 80 log lines:"
            tail -80 "${VLLM_LOG}" 2>/dev/null | sed 's|^|[sglang-fail] |' || true
            return 1
        fi
        if [ -n "${LLMGW_WORKER_HDR_FILE:-}" ]; then
            # v0.4.0: ready only when the server on this port enforces THIS job's key:
            # 401 without it AND 200 with it (a squatter on the port cannot do both).
            local anon
            anon=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://${HEAD_IP}:${PORT}/v1/models" 2>/dev/null || true)
            if [ "${anon}" = "401" ] && sglang_listener_is_ours && \
               curl -fsS --max-time 3 -H @"${LLMGW_WORKER_HDR_FILE}" "http://${HEAD_IP}:${PORT}/v1/models" >/dev/null 2>&1; then
                local elapsed=$(( $(date +%s) - started_at ))
                _sglang_log "SGLang ready after ${elapsed}s (worker key enforced)"
                return 0
            fi
        elif curl -fsS --max-time 3 "http://${HEAD_IP}:${PORT}/v1/models" >/dev/null 2>&1; then
            local elapsed=$(( $(date +%s) - started_at ))
            _sglang_log "SGLang ready after ${elapsed}s"
            return 0
        fi
        sleep 5
    done
    _sglang_log "ERROR: SGLang did not become ready within ${READY_TIMEOUT_S}s"
    tail -80 "${VLLM_LOG}" 2>/dev/null | sed 's|^|[sglang-fail] |' || true
    return 1
}

# ============================ sglang_cleanup ==================================
sglang_cleanup() {
    if [ -n "${VLLM_PID:-}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        _sglang_log "stopping SGLang rank 0 (pid ${VLLM_PID})..."
        kill -INT "${VLLM_PID}" 2>/dev/null || true
        sleep 5
        kill -KILL "${VLLM_PID}" 2>/dev/null || true
    fi
    # Multi-node: kill the pbsdsh stubs (their remote children are part
    # of the PBS job and die with it, but be explicit for mid-job restarts).
    for pid in ${RANK_PIDS:-}; do
        kill "${pid}" 2>/dev/null || true
    done
    # Best-effort remote pkill so a mid-job cleanup doesn't leave rank 1
    # holding GPU memory until walltime. Use pbsdsh (pbs_tmrsh is deliberately
    # disabled on this cluster — processes launched via tmrsh left orphaned
    # processes after job termination).
    local rank=1
    local node
    for node in ${WORKER_NODES:-}; do
        pbsdsh -n ${rank} -- bash -lc 'pkill -f "sglang.launch_server" 2>/dev/null || true' \
            >/dev/null 2>&1 || true
        rank=$(( rank + 1 ))
    done
    # Remove generated rank launchers
    rm -f "${PBS_O_WORKDIR}"/sglang_rank_"${PBS_JOBID%%.*}"_*.sh 2>/dev/null || true
}

# ============================ Backend-agnostic aliases ========================
# worker.pbs calls vllm_* functions today. To make it call us, expose aliases
# under the vllm_ prefix that delegate to our sglang_ implementations. Cheap
# and avoids changing worker.pbs.
vllm_setup_env()          { sglang_setup_env "$@"; }
vllm_start_ray_cluster()  { sglang_start_ray_cluster "$@"; }
vllm_wait_ray_cluster()   { sglang_wait_ray_cluster "$@"; }
vllm_launch_server()      { sglang_launch_server "$@"; }
vllm_wait_server_ready()  { sglang_wait_server_ready "$@"; }
vllm_cleanup()            { sglang_cleanup "$@"; }
vllm_listener_is_ours()   { sglang_listener_is_ours "$@"; }
