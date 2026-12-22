# Shellcheck shell=bash
# vllm.sh — Shared multi-node vLLM bootstrap for the SITE PBS workers.
#
# Sourced (not executed) by smoke_vllm.pbs and worker.pbs. Provides:
#
#   vllm_setup_env            — module purge/load, HPC-X path, NCCL/IB env
#   vllm_start_ray_cluster    — ray head on this node + ray workers on others
#   vllm_wait_ray_cluster     — poll `ray status` until expected GPU count
#   vllm_launch_server        — apptainer exec ... vllm.entrypoints...
#   vllm_wait_server_ready    — curl /v1/models until 200 OK (keyed: see v0.5.4 below)
#   vllm_listener_is_ours     — v0.5.4: the port is held by this job's server
#   vllm_cleanup              — kill server + ray stop on every node
#
# Caller must set (env): VLLM_SIF, WEIGHTS_DIR, SERVED_NAME, TP, PP, MAX_LEN,
# PORT. Optional: GPU_MEM_UTIL (0.92), RAY_PORT (6379), READY_TIMEOUT_S (1200).
#
# Critical multi-node correctness (per SITE pbs/common/hpc_env.sh — sourced):
#   - APPTAINER_BINDS includes --bind /dev/infiniband:/dev/infiniband — required
#     or NCCL silently regresses to TCP over the management NIC.
#   - IB_HCA="mlx5_0..5,8,9" — the explicit list of CONNECTED HCAs on the cluster1
#     compute nodes. Defaulting to "mlx5" picks unconnected interfaces.
#   - MPI_IFACE="bond0.103" — the bootstrap NIC. NCCL_SOCKET_IFNAME and
#     GLOO_SOCKET_IFNAME MUST point at this; defaulting to "ib0" or "bond0.*"
#     matches the wrong VLAN.
#   - These env vars must reach the worker rayletS too — `pbs_tmrsh` does NOT
#     inherit local env, and `apptainer exec` does NOT propagate host env
#     without --env. Both are explicit below.

set -u

# ============================ Source canonical cluster env ===================
# Search order: explicit HPC_ENV env var, then $LLM_GATEWAY_HOME/../pbs/common/,
# then a few well-known install paths. Inline fallback if nothing found.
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
    echo "[vllm.sh] sourced IB/NCCL constants from ${_HPC_ENV}" >&2
else
    echo "[vllm.sh] WARN: hpc_env.sh not found; using inline IB/NCCL constants" >&2
    IB_HCA="mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9"
    MPI_IFACE="bond0.103"
    APPTAINER_BINDS="--bind /dev/infiniband:/dev/infiniband --bind /tmp:/tmp"
fi

# ============================ Safe-path validation ===========================
# Defensive: every value that flows into a remote shell command via pbs_tmrsh
# or into apptainer exec must match a strict regex. This is the only thing
# protecting workers from an attacker-controlled model TOML in Phase 2+.
_vllm_validate_path() {
    local name="$1" value="$2"
    if ! [[ "${value}" =~ ^[A-Za-z0-9_./@:-]+$ ]]; then
        echo "[vllm.sh] ERROR: ${name} contains unsafe characters: ${value}" >&2
        return 1
    fi
}

# ============================ Helpers ========================================
_vllm_log() { printf '[%s] [vllm] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
_vllm_die() { _vllm_log "ERROR: $*" >&2; return 1; }

# ============================ vllm_setup_env =================================
vllm_setup_env() {
    source /etc/profile.d/modules.sh 2>/dev/null || true
    module purge || true
    module load cuda/13.1
    module load nvhpc/26.3
    # squashfuse so apptainer mounts the SIF in place (no extract-to-sandbox)
    module load apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null || true

    # HPC-X mpirun (NVHPC) — for pbs_tmrsh helper. Guard against module silently
    # failing: bare dirname of an empty string yields '.', which corrupts PATH.
    local nvf
    nvf="$(command -v nvfortran 2>/dev/null || true)"
    [ -n "${nvf}" ] || _vllm_die "nvfortran not on PATH after 'module load nvhpc/26.3'" || return 1
    local nvroot
    nvroot=$(dirname "$(dirname "$(dirname "${nvf}")")")
    export PATH="${nvroot}/comm_libs/hpcx/bin:${PATH}"
    export LD_LIBRARY_PATH="${nvroot}/comm_libs/hpcx/lib:${LD_LIBRARY_PATH:-}"

    command -v apptainer >/dev/null 2>&1 || { _vllm_die "apptainer not on PATH"; return 1; }
    command -v pbs_tmrsh >/dev/null 2>&1 || _vllm_log "WARN: pbs_tmrsh not on PATH — multi-node bring-up will fail"

    # Defaults
    RAY_PORT="${RAY_PORT:-6379}"
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
    READY_TIMEOUT_S="${READY_TIMEOUT_S:-1500}"

    # IB / NCCL environment — sourced from hpc_env.sh, explicit fallback above.
    export NCCL_IB_HCA="${IB_HCA}"
    export NCCL_SOCKET_IFNAME="${MPI_IFACE}"
    export GLOO_SOCKET_IFNAME="${MPI_IFACE}"
    export UCX_NET_DEVICES="${UCX_DEVS:-}"
    export UCX_TLS="${UCX_TLS:-sm,cuda_copy,rc,self}"
    export UCX_WARN_UNUSED_ENV_VARS=n

    # Topology vars derived from PBS allocation
    HEAD_NODE="$(head -1 "${PBS_NODEFILE}")"
    WORKER_NODES="$(sort -u "${PBS_NODEFILE}" | tail -n +2 | tr '\n' ' ')"
    NNODES=$(sort -u "${PBS_NODEFILE}" | wc -l)
    # Prefer IPv4 explicitly. `getent hosts` may return IPv6 link-local first
    # (e.g. fe80::...) for hostnames that have both — vLLM binds 0.0.0.0 (v4)
    # so probes to the v6 address fail. ahostsv4 filters to v4 only.
    HEAD_IP=$(getent ahostsv4 "${HEAD_NODE}" 2>/dev/null | awk '/STREAM/ {print $1; exit}')
    [ -n "${HEAD_IP}" ] || HEAD_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
    [ -n "${HEAD_IP}" ] || HEAD_IP="${HEAD_NODE}"
    export VLLM_HOST_IP="${HEAD_IP}"

    # vLLM / Ray performance knobs
    export VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE="${VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE:-shm}"
    export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

    # Validate sensitive paths before they get spliced into remote shells
    _vllm_validate_path VLLM_SIF "${VLLM_SIF}"     || return 1
    _vllm_validate_path WEIGHTS_DIR "${WEIGHTS_DIR}" || return 1

    _vllm_log "HEAD_NODE          : ${HEAD_NODE} (${HEAD_IP})"
    _vllm_log "WORKER_NODES       : ${WORKER_NODES:-(none)}"
    _vllm_log "NNODES             : ${NNODES}"
    _vllm_log "NCCL_IB_HCA        : ${NCCL_IB_HCA}"
    _vllm_log "NCCL_SOCKET_IFNAME : ${NCCL_SOCKET_IFNAME}"
    _vllm_log "APPTAINER_BINDS    : ${APPTAINER_BINDS}"
}

# ============================ Apptainer launcher (consistent flags) ==========
# Three protections against host Python contamination:
#
# 1. --cleanenv strips ALL host env vars before entering the container.
#    Anything the container needs is passed back via explicit --env flags.
#
# 2. PYTHONNOUSERSITE=1 disables Python user-site loading. Necessary because
#    `module load apptainer/1.4.1` sets APPTAINER_HOME=/usr/local/apptainer/
#    1.4.1, which apptainer treats as $HOME inside the container. Python's
#    `site` module then looks at $HOME/.local/lib/.../site-packages — that
#    path is NFS-mounted with a STALE transformers install. PYTHONNOUSERSITE=1
#    forces Python to use only the container's /usr/local/lib/.../dist-packages.
#
# 3. HOME / cache dirs pointed at a WRITABLE persistent location under
#    /SHARED_STORAGE — flashinfer / triton / xformers / torch all need
#    ~/.cache/<thing> for JIT compilation. The apptainer $HOME (NFS apptainer
#    install path) is READ-ONLY → JIT writes fail → kernel cubin lookup
#    aborts with "cubin.empty() || isPathValid(path_)" at first inference.
# Cache root preference mirrors sglang.sh (2026-07-04): scratch first
# (23 TB), legacy SHARED_STORAGE second, node-local /tmp last.
_vllm_pick_cache_root() {
    local cand free_kb
    for cand in "/MODEL_STORE/.cache/llm-gateway" \
                "/SHARED_STORAGE/.cache/llm-gateway"; do
        if mkdir -p "${cand}/triton" 2>/dev/null; then
            free_kb=$(df -k --output=avail "$(dirname "${cand}")" 2>/dev/null | tail -1 | tr -d ' ')
            if [ "${free_kb:-0}" -ge 2097152 ]; then
                echo "${cand}"; return 0
            fi
        fi
    done
    echo "/tmp/llm-gateway-cache-${USER}"
}
USER_CACHE_ROOT="$(_vllm_pick_cache_root)"
mkdir -p "${USER_CACHE_ROOT}/flashinfer" "${USER_CACHE_ROOT}/triton" \
         "${USER_CACHE_ROOT}/torch" "${USER_CACHE_ROOT}/home" 2>/dev/null || true

# v0.5.4: this file's own directory (the key helpers and the vLLM auth middleware live here).
_LLMGW_BACKEND_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# v0.5.4: a keyed vLLM server starts vLLM's own __main__ through this shim. vLLM's built-in
# key covers only /v1-style paths, so the shim puts llmgw_vllm_auth (its directory bound
# read-only at /opt/llmgw-vllm-auth) on the path of this process and of every API-server
# process it spawns, refuses to start without the key, and appends --middleware to the argv
# in memory. The key itself stays in the environment (LLMGW_WORKER_KEY: /proc/<pid>/environ
# is private to the account) because each API-server process reads it there; it is never on
# a command line.
_LLMGW_VLLM_SHIM='import os, runpy, sys
d = "/opt/llmgw-vllm-auth"
sys.path.insert(0, d)
os.environ["PYTHONPATH"] = os.pathsep.join([d] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
import llmgw_vllm_auth
llmgw_vllm_auth.WorkerKeyMiddleware(None)
sys.argv = ["vllm.entrypoints.openai.api_server"] + sys.argv[1:] + ["--middleware", "llmgw_vllm_auth.WorkerKeyMiddleware"]
runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__", alter_sys=True)'

# v0.5.4: is the listening socket on ${PORT} held by THIS job's server (VLLM_PID's tree)?
# The same check as a keyed SGLang job (llmgw_listener.py). Exit 0 = ours.
vllm_listener_is_ours() {
    python3 "${_LLMGW_BACKEND_HERE}/llmgw_listener.py" "${PORT}" "${VLLM_PID}"
}

_vllm_apptainer_cmd() {
    # /SHARED_STORAGE holds the weights; shared storage mounts are bind-passed too.
    local hf_env=""
    if [ -n "${HF_TOKEN:-}" ]; then
        hf_env="--env HF_TOKEN=${HF_TOKEN}"
    fi
    echo "apptainer exec --nv --cleanenv ${APPTAINER_BINDS} \
        --bind /SHARED_STORAGE:/SHARED_STORAGE \
        --bind /MODEL_STORE:/MODEL_STORE \
        --env PYTHONNOUSERSITE=1 \
        --env HOME=${USER_CACHE_ROOT}/home \
        --env XDG_CACHE_HOME=${USER_CACHE_ROOT} \
        --env FLASHINFER_CACHE_DIR=${USER_CACHE_ROOT}/flashinfer \
        --env FLASHINFER_WORKSPACE_DIR=${USER_CACHE_ROOT}/flashinfer \
        --env TRITON_CACHE_DIR=${USER_CACHE_ROOT}/triton \
        --env TORCHINDUCTOR_CACHE_DIR=${USER_CACHE_ROOT}/torch/inductor \
        --env HF_HOME=${USER_CACHE_ROOT}/huggingface \
        ${hf_env} \
        --env NCCL_IB_HCA=${IB_HCA} \
        --env NCCL_SOCKET_IFNAME=${MPI_IFACE} \
        --env GLOO_SOCKET_IFNAME=${MPI_IFACE} \
        --env UCX_NET_DEVICES=${UCX_DEVS:-} \
        --env UCX_TLS=${UCX_TLS:-sm,cuda_copy,rc,self} \
        --env VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE=${VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE} \
        --env VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD}"
}

# ============================ vllm_start_ray_cluster =========================
# Brings up Ray head on this (rank 0) node and workers on the rest via
# pbs_tmrsh. Remote commands receive VLLM_SIF / HEAD_IP / RAY_PORT / gpus /
# node_ip as POSITIONAL args ($1..$5) so a malicious model.toml cannot inject
# arbitrary shell.
#
# SHORT-CIRCUIT: vllm/vllm-openai:v0.23.0 does NOT ship Ray (confirmed by
# `pip list | grep -i ray` returning empty inside the container). For
# single-node deployments vLLM's default `mp` (multiprocessing) backend
# handles TP across NVLink without Ray. So skip Ray entirely when NNODES==1.
# Multi-node deployments WILL need a SIF rebuilt with Ray (see TODO above
# vllm_launch_server).
vllm_start_ray_cluster() {
    local gpus_per_node="${1:-8}"
    if [ "${NNODES:-1}" -le 1 ]; then
        _vllm_log "single-node mode — skipping Ray cluster bootstrap (using vLLM's mp backend)"
        return 0
    fi
    local apptainer_run
    apptainer_run="$(_vllm_apptainer_cmd) ${VLLM_SIF}"

    _vllm_log "stopping any stale Ray on every node..."
    ${apptainer_run} ray stop --force 2>/dev/null || true
    for node in ${WORKER_NODES}; do
        pbs_tmrsh "${node}" bash -lc 'apptainer exec --nv "$1" ray stop --force 2>/dev/null || true' \
            ray-stop "${VLLM_SIF}" 2>/dev/null || true
    done
    sleep 3

    _vllm_log "starting Ray head on ${HEAD_NODE} (port ${RAY_PORT})..."
    ${apptainer_run} ray start --head \
        --port="${RAY_PORT}" \
        --num-gpus="${gpus_per_node}" \
        --node-ip-address="${HEAD_IP}" \
        --include-dashboard=false \
        --disable-usage-stats \
        2>&1 | sed 's|^|[ray-head] |'

    sleep 5

    # Launch worker raylets in parallel; capture per-pid exit codes.
    local -a pids=()
    local -a nodes_for_pid=()
    for node in ${WORKER_NODES}; do
        local node_ip
        node_ip=$(getent hosts "${node}" | awk '{print $1; exit}')
        [ -n "${node_ip}" ] || node_ip="${node}"
        _vllm_log "starting Ray worker on ${node} (${node_ip})..."

        # Remote command is a quoted single-string. All variable values are
        # passed POSITIONALLY ($1..$5) — never interpolated into the script.
        pbs_tmrsh "${node}" bash -lc '
            set -eu
            sif="$1"; head_ip="$2"; ray_port="$3"; ngpus="$4"; node_ip="$5"
            ib_hca="$6"; mpi_iface="$7"; ucx_devs="$8"
            source /etc/profile.d/modules.sh 2>/dev/null || true
            module purge >/dev/null 2>&1 || true
            module load cuda/13.1 >/dev/null 2>&1 || true
            module load nvhpc/26.3 >/dev/null 2>&1 || true
            apptainer exec --nv \
                --bind /dev/infiniband:/dev/infiniband \
                --bind /tmp:/tmp \
                --bind /SHARED_STORAGE:/SHARED_STORAGE \
                --bind /MODEL_STORE:/MODEL_STORE \
                --env NCCL_IB_HCA="$ib_hca" \
                --env NCCL_SOCKET_IFNAME="$mpi_iface" \
                --env GLOO_SOCKET_IFNAME="$mpi_iface" \
                --env UCX_NET_DEVICES="$ucx_devs" \
                "$sif" \
                ray start \
                    --address="${head_ip}:${ray_port}" \
                    --num-gpus="$ngpus" \
                    --node-ip-address="$node_ip" \
                    --disable-usage-stats
        ' ray-start "${VLLM_SIF}" "${HEAD_IP}" "${RAY_PORT}" "${gpus_per_node}" "${node_ip}" \
          "${IB_HCA}" "${MPI_IFACE}" "${UCX_DEVS:-}" \
          2>&1 | sed "s|^|[ray-${node}] |" &
        pids+=("$!")
        nodes_for_pid+=("${node}")
    done

    # Wait on each pid individually; bare `wait` only returns the LAST exit.
    local i
    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            _vllm_die "Ray worker bootstrap on ${nodes_for_pid[$i]} failed"
            return 1
        fi
    done
    sleep 5
}

# ============================ vllm_wait_ray_cluster ==========================
# Polls `ray status` until total cluster GPUs == expected, or fails after 90 s.
# Carefully tolerant: `grep -oE` and `awk` can both exit non-zero before Ray
# has converged, and we MUST NOT abort the surrounding script.
vllm_wait_ray_cluster() {
    local expected_gpus="$1"
    if [ "${NNODES:-1}" -le 1 ]; then
        _vllm_log "single-node mode — skipping Ray converge wait"
        return 0
    fi
    local apptainer_run
    apptainer_run="$(_vllm_apptainer_cmd) ${VLLM_SIF}"
    local deadline=$(( $(date +%s) + 90 ))
    while [ "$(date +%s)" -lt "${deadline}" ]; do
        local status
        status=$(${apptainer_run} ray status 2>&1 || true)
        # `ray status` prints lines like "  0.0/16.0 GPU" — parse total as int.
        # Every step has `|| true` because grep can exit 1 on no-match during
        # bootstrap, and pipefail+set -e would abort the polling loop.
        local actual_gpus
        actual_gpus=$( { echo "${status}" \
            | grep -oE '[0-9.]+/[0-9.]+ GPU' \
            | head -1 \
            | awk -F'/' '{printf("%d\n", $2)}' ; } 2>/dev/null || true)
        if [ -n "${actual_gpus}" ] && [ "${actual_gpus}" -eq "${expected_gpus}" ] 2>/dev/null; then
            _vllm_log "Ray cluster ready: ${actual_gpus} GPUs across ${NNODES} nodes"
            ${apptainer_run} ray status 2>&1 | sed 's|^|[ray-status] |'
            return 0
        fi
        sleep 3
    done
    _vllm_log "ERROR: Ray cluster did not converge to ${expected_gpus} GPUs in 90 s"
    ${apptainer_run} ray status 2>&1 | sed 's|^|[ray-status] |' || true
    return 1
}

# ============================ vllm_launch_server =============================
vllm_launch_server() {
    VLLM_LOG="${VLLM_LOG:-${LLM_GATEWAY_HOME:-${PBS_O_WORKDIR}}/logs/workers/vllm_${PBS_JOBID%%.*}.log}"
    _vllm_log "launching vLLM OpenAI server on ${HEAD_IP}:${PORT} (TP=${TP} PP=${PP})"
    _vllm_log "log -> ${VLLM_LOG}"

    local apptainer_run
    apptainer_run="$(_vllm_apptainer_cmd)"

    # Executor backend: 'ray' for multi-node, 'mp' (multiprocessing) for
    # single-node. The vllm-openai container does not ship Ray, so multi-node
    # currently fails — single-node uses mp and works out of the box.
    local exec_backend="mp"
    if [ "${NNODES:-1}" -gt 1 ] || [ "${PP:-1}" -gt 1 ]; then
        exec_backend="ray"
    fi
    _vllm_log "executor backend: ${exec_backend}"

    # --enforce-eager disables CUDA graph capture. GLM-5.2-FP8 with TP=8
    # hangs during graph capture at ~88% (only 3 of 8 workers finish, the
    # remaining 5 wait on a missing barrier) — likely a vLLM 0.23 / DSA-MoE
    # interaction. Eager mode is ~10-20% slower but boots reliably in ~10
    # min vs hanging forever. Set ENFORCE_EAGER=0 to override once vLLM is
    # patched (likely a future release fixes this).
    local eager_flag=""
    if [ "${ENFORCE_EAGER:-1}" = "1" ]; then
        eager_flag="--enforce-eager"
        _vllm_log "enforce-eager: ON (CUDA graphs disabled)"
    fi

    # Backend selection. Override LINEAR to bypass flashinfer's broken cubin
    # loading for FP8 GEMM (first inference would die with "Assertion failed:
    # !cubin.empty() || isPathValid(path_)"). Leave MOE at vLLM's auto choice
    # — forcing it to cutlass was rejected by `select_fp8_moe_backend` with
    # "CUTLASS FP8 MoE backend is disabled for this configuration"; auto
    # picks a working backend (likely flashinfer or triton internally).
    # V4.1-spec configs assembled from scalar env (sglang_env pairs arrive
    # comma/quote-free — toml_section_get cannot pass inline JSON through
    # custom_args, hit twice on 2026-10-20). Format: k=v;k=v;... booleans
    # unquoted, everything else JSON-quoted.
    # vLLM enforces --served-model-name; the gateway forwards the alias as the
    # model field (verbatim body). Colons in VLLM_SERVED_ALIASES survive the
    # sglang_env pair-splitting and the APPTAINERENV_ eval-export; convert here.
    local served_aliases=""
    if [ -n "${VLLM_SERVED_ALIASES:-}" ]; then
        served_aliases="$(echo "${VLLM_SERVED_ALIASES}" | tr ':' ' ')"
        _vllm_log "served aliases: ${served_aliases}"
    fi
    local engram_flag=""
    if [ -n "${VLLM_ENGRAM_OPTS:-}" ]; then
        local ej="" p
        for p in $(echo "${VLLM_ENGRAM_OPTS}" | tr ';' ' '); do
            case "${p}" in
                *=true|*=false|*=[0-9]*) ej="${ej},\"${p%%=*}\":${p##*=}" ;;
                *=*) ej="${ej},\"${p%%=*}\":\"${p##*=}\"" ;;
            esac
        done
        engram_flag="--engram-config {${ej#,}}"
        _vllm_log "engram-config: ${engram_flag#* }"
    fi
    local spec_flag=""
    if [ -n "${VLLM_SPEC_OPTS:-}" ]; then
        local sj="" p
        for p in $(echo "${VLLM_SPEC_OPTS}" | tr ';' ' '); do
            case "${p}" in
                *=true|*=false|*=[0-9]*) sj="${sj},\"${p%%=*}\":${p##*=}" ;;
                *=*) sj="${sj},\"${p%%=*}\":\"${p##*=}\"" ;;
            esac
        done
        spec_flag="--speculative-config {${sj#,}}"
        _vllm_log "speculative-config: ${spec_flag#* }"
    fi
    # 2026-10-20 (tuning axis 1): pin the CUDA-graph capture list. The engine
    # default captures up to bs=512 (14.4 GiB/GPU on V4.1-Flash); the GB300
    # recipe list caps at 128 (6.2 GiB) and the freed budget lands in KV
    # (3.69M -> 13.49M tokens at util 0.92). No-op when the env is empty.
    local compile_flag=""
    if [ -n "${VLLM_CAPTURE_SIZES:-}" ]; then
        local cs="" n
        for n in $(echo "${VLLM_CAPTURE_SIZES}" | tr ',' ' '); do
            cs="${cs},${n}"
        done
        compile_flag="--compilation-config {\"cudagraph_capture_sizes\":[${cs#,}]}"
        _vllm_log "compilation-config: ${compile_flag#* }"
    fi
    local linear_flag="--linear-backend ${LINEAR_BACKEND:-cutlass}"
    # 2026-10-20: none|auto skips the flag (V4.1 MXFP8 resolves Marlin on auto;
    # legacy models keep the cutlass default — v0.23-era cubin workaround).
    case "${LINEAR_BACKEND:-cutlass}" in
        none|auto) linear_flag="" ;;
    esac
    if [ -n "${linear_flag}" ]; then
        _vllm_log "linear-backend: ${LINEAR_BACKEND:-cutlass}  (moe-backend left at auto)"
    else
        _vllm_log "linear-backend: skipped (${LINEAR_BACKEND}) — engine auto-selects"
    fi
    local moe_flag=""
    if [ -n "${MOE_BACKEND:-}" ]; then
        moe_flag="--moe-backend ${MOE_BACKEND}"
        _vllm_log "moe-backend override: ${MOE_BACKEND}"
    fi

    # Tool-calling + reasoning parsers — required when serving agentic clients
    # (OpenCode, Claude Code) that pass a tools array with `tool_choice=auto`.
    # All three flags are no-ops when their env vars are empty.
    local tool_flags=""
    if [ "${ENABLE_AUTO_TOOL_CHOICE:-}" = "true" ]; then
        tool_flags="--enable-auto-tool-choice"
        _vllm_log "enable-auto-tool-choice: ON"
    fi
    if [ -n "${TOOL_CALL_PARSER:-}" ]; then
        tool_flags="${tool_flags} --tool-call-parser ${TOOL_CALL_PARSER}"
        _vllm_log "tool-call-parser: ${TOOL_CALL_PARSER}"
    fi
    if [ -n "${REASONING_PARSER:-}" ]; then
        tool_flags="${tool_flags} --reasoning-parser ${REASONING_PARSER}"
        _vllm_log "reasoning-parser: ${REASONING_PARSER}"
    fi

    # Built JSON for --default-chat-template-kwargs and --override-generation-
    # config. We build only the keys that are actually set so a missing TOML
    # entry doesn't crash JSON parsing on the vLLM side. Each pair is appended
    # with a leading comma; we strip the leading ',' at the end.
    local kw_parts=""
    if [ -n "${ENABLE_THINKING_DEFAULT:-}" ]; then
        kw_parts="${kw_parts},\"enable_thinking\":${ENABLE_THINKING_DEFAULT}"
    fi
    if [ -n "${REASONING_EFFORT_DEFAULT:-}" ]; then
        kw_parts="${kw_parts},\"reasoning_effort\":\"${REASONING_EFFORT_DEFAULT}\""
    fi
    local chat_kw_json=""
    if [ -n "${kw_parts}" ]; then
        chat_kw_json="{${kw_parts#,}}"
        _vllm_log "default-chat-template-kwargs: ${chat_kw_json}"
    fi

    local gen_parts=""
    if [ -n "${TEMPERATURE_DEFAULT:-}" ]; then
        gen_parts="${gen_parts},\"temperature\":${TEMPERATURE_DEFAULT}"
    fi
    if [ -n "${TOP_P_DEFAULT:-}" ]; then
        gen_parts="${gen_parts},\"top_p\":${TOP_P_DEFAULT}"
    fi
    local gen_cfg_json=""
    if [ -n "${gen_parts}" ]; then
        gen_cfg_json="{${gen_parts#,}}"
        _vllm_log "override-generation-config: ${gen_cfg_json}"
    fi

    # Pre-pack into a bash array so JSON values stay one-token each through
    # word-splitting; empty strings are silently dropped via parameter expansion.
    local -a defaults_args=()
    [ -n "${chat_kw_json}" ] && defaults_args+=(--default-chat-template-kwargs "${chat_kw_json}")
    [ -n "${gen_cfg_json}" ] && defaults_args+=(--override-generation-config  "${gen_cfg_json}")

    # vLLM KV-cache dtype (fp8 / fp8_e5m2 / auto). Distinct from SGLang's
    # `kv_cache_dtype` env: vLLM uses --kv-cache-dtype with a slightly
    # different value set ("fp8" auto-picks e4m3 on Hopper).
    local kv_flag=""
    if [ -n "${KV_CACHE_DTYPE:-}" ]; then
        kv_flag="--kv-cache-dtype ${KV_CACHE_DTYPE}"
        _vllm_log "kv-cache-dtype: ${KV_CACHE_DTYPE}"
    fi

    # Throughput-oriented flags. Defaults to ON when the env var equals "true";
    # absent → vLLM's own defaults (which usually have prefix caching enabled).
    local perf_flags=""
    if [ "${ENABLE_PREFIX_CACHING:-}" = "true" ]; then
        perf_flags="${perf_flags} --enable-prefix-caching"
    fi
    if [ "${ENABLE_CHUNKED_PREFILL:-}" = "true" ]; then
        perf_flags="${perf_flags} --enable-chunked-prefill"
    fi
    if [ -n "${MAX_NUM_SEQS:-}" ]; then
        perf_flags="${perf_flags} --max-num-seqs ${MAX_NUM_SEQS}"
    fi
    # B2.2 (docs/B2_PRIORITY.md section 3): request priority, set only by the gateway's enforce
    # mode (priority.launch_env -> LLMGW_PRIORITY_SCHEDULING=1, which worker.pbs also registers
    # as priority_scheduling). vLLM runs LOWER values first, so the gateway sends negated
    # levels; it never preempts on arrival. Unset = the launch is unchanged.
    if [ "${LLMGW_PRIORITY_SCHEDULING:-}" = "1" ]; then
        perf_flags="${perf_flags} --scheduling-policy priority"
        _vllm_log "priority scheduling: ON (--scheduling-policy priority; lower values first)"
    fi

    # LMCache CPU KV offload (Phase 4-bis 1M-context experiment). When
    # ENABLE_KV_OFFLOAD=true, register the LMCacheConnectorV1 and tell it
    # how much host RAM to reserve. Plumbed via env vars that LMCache reads
    # directly (LMCACHE_LOCAL_CPU, LMCACHE_MAX_LOCAL_CPU_SIZE) — passed into
    # the apptainer container at exec time.
    local kv_offload_args=()
    local kv_offload_env=""
    if [ "${ENABLE_KV_OFFLOAD:-}" = "true" ]; then
        local size_gb="${KV_OFFLOAD_SIZE_GB:-400}"
        kv_offload_args+=(--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}')
        kv_offload_env="--env LMCACHE_LOCAL_CPU=True --env LMCACHE_MAX_LOCAL_CPU_SIZE=${size_gb}"
        _vllm_log "kv-offload (LMCache): ${size_gb} GB CPU pool"
    fi

    # vLLM-Omni serves diffusion (image/video) models via AUTO-DETECTION from the
    # model config — the shipped vllm/vllm-omni:v0.24.0 build rejects `--omni`
    # (docs lag the release). It exposes --diffusion-config/--video-pruning-rate
    # instead; no extra flag is needed for a standard diffusion checkpoint.
    local omni_flag=""
    case "${MODEL_TYPE:-}" in
        image_gen|video_gen|image_gen_native|video_gen_native)
            _vllm_log "diffusion model_type=${MODEL_TYPE} — relying on vLLM-Omni auto-detect (no --omni)" ;;
    esac

    # v0.5.4: with a per-job worker key (B2a groups), start vLLM through _LLMGW_VLLM_SHIM,
    # which puts llmgw_vllm_auth in front of every route. Unset = unchanged launch.
    local entry=(python3 -m vllm.entrypoints.openai.api_server)
    local keyed_binds=()
    local keyed=0
    if [ -n "${APPTAINERENV_LLMGW_WORKER_KEY:-}" ]; then
        local auth_dir="${_LLMGW_BACKEND_HERE}/vllm_auth"
        # spliced into a --bind spec: no ':' or ',' and no shell metacharacters
        [[ "${auth_dir}" =~ ^[A-Za-z0-9_./@-]+$ ]] && [ -r "${auth_dir}/llmgw_vllm_auth.py" ] \
            || { _vllm_die "worker key: unusable middleware directory ${auth_dir}"; return 1; }
        entry=(python3 -c "${_LLMGW_VLLM_SHIM}")
        keyed_binds=(--bind "${auth_dir}:/opt/llmgw-vllm-auth:ro")
        keyed=1
        _vllm_log "worker key: ON (every route needs this job's key except GET /health and /metrics; log redacted)"
    fi
    # v0.5.4: the argv is built once, with exactly the word splitting the launch always had,
    # then started one of two ways. Unkeyed: output straight to the log, as before. Keyed:
    # through the redaction filter (_vllm_redact_sink). $! is the server either way.
    # shellcheck disable=SC2086,SC2206
    local cmd=(${apptainer_run} --env VLLM_HOST_IP="${VLLM_HOST_IP}"
        ${kv_offload_env}
        "${keyed_binds[@]}"
        "${VLLM_SIF}"
        "${entry[@]}"
            --model "${WEIGHTS_DIR}"
            --served-model-name ${SERVED_NAME} ${served_aliases}
            --tensor-parallel-size "${TP}"
            --pipeline-parallel-size "${PP}"
            --max-model-len "${MAX_LEN}"
            --gpu-memory-utilization "${GPU_MEM_UTIL}"
            --trust-remote-code
            --distributed-executor-backend "${exec_backend}"
            ${eager_flag} \
            ${linear_flag} \
            ${moe_flag} \
            ${engram_flag} \
            ${spec_flag} \
            ${compile_flag} \
            ${tool_flags}
            ${kv_flag}
            ${perf_flags}
            "${defaults_args[@]}"
            "${kv_offload_args[@]}"
            ${omni_flag}
            ${CUSTOM_ARGS:-}
            --host 0.0.0.0
            --port "${PORT}")
    if [ "${keyed}" = "1" ]; then
        "${cmd[@]}" > >(_vllm_redact_sink) 2>&1 &
    else
        "${cmd[@]}" > "${VLLM_LOG}" 2>&1 &
    fi
    VLLM_PID=$!
    _vllm_log "vLLM PID: ${VLLM_PID}"
}

# v0.5.4: a keyed server's output passes through llmgw_redact.py before it reaches the log
# (the key reaches the filter through the environment, never its argv), as for SGLang.
_vllm_redact_sink() {
    exec python3 -u "${_LLMGW_BACKEND_HERE}/llmgw_redact.py" APPTAINERENV_LLMGW_WORKER_KEY > "${VLLM_LOG}"
}

# ============================ vllm_wait_server_ready =========================
vllm_wait_server_ready() {
    local deadline=$(( $(date +%s) + READY_TIMEOUT_S ))
    local started_at=$(date +%s)
    _vllm_log "waiting for vLLM to bind ${HEAD_IP}:${PORT} (timeout ${READY_TIMEOUT_S}s)..."
    while [ "$(date +%s)" -lt "${deadline}" ]; do
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            _vllm_log "ERROR: vLLM process died — last 80 log lines:"
            tail -80 "${VLLM_LOG}" 2>/dev/null | sed 's|^|[vllm-fail] |' || true
            return 1
        fi
        if [ -n "${LLMGW_WORKER_HDR_FILE:-}" ]; then
            # v0.5.4: ready only when the server on this port enforces THIS job's key on every
            # route: 401 without it on /v1/models AND on /version (vLLM's own key covers only
            # /v1-style paths, so a 200 or 404 there means llmgw_vllm_auth is not in front),
            # the port is held by this job's server, and 200 with the key.
            local anon anon_other
            anon=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://${HEAD_IP}:${PORT}/v1/models" 2>/dev/null || true)
            anon_other=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://${HEAD_IP}:${PORT}/version" 2>/dev/null || true)
            if [ "${anon}" = "401" ] && [ "${anon_other}" = "401" ] && vllm_listener_is_ours && \
               curl -fsS --max-time 3 -H @"${LLMGW_WORKER_HDR_FILE}" "http://${HEAD_IP}:${PORT}/v1/models" >/dev/null 2>&1; then
                local elapsed=$(( $(date +%s) - started_at ))
                _vllm_log "vLLM ready after ${elapsed}s (worker key enforced on every route)"
                return 0
            fi
        elif curl -fsS --max-time 3 "http://${HEAD_IP}:${PORT}/v1/models" >/dev/null 2>&1; then
            local elapsed=$(( $(date +%s) - started_at ))
            _vllm_log "vLLM ready after ${elapsed}s"
            return 0
        fi
        sleep 5
    done
    _vllm_log "ERROR: vLLM did not become ready within ${READY_TIMEOUT_S}s"
    tail -80 "${VLLM_LOG}" 2>/dev/null | sed 's|^|[vllm-fail] |' || true
    return 1
}

# ============================ vllm_cleanup ===================================
vllm_cleanup() {
    if [ -n "${VLLM_PID:-}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        _vllm_log "stopping vLLM (pid ${VLLM_PID})..."
        kill -INT "${VLLM_PID}" 2>/dev/null || true
        sleep 5
        kill -KILL "${VLLM_PID}" 2>/dev/null || true
    fi
    # Only attempt ray-stop when we actually started Ray (multi-node).
    if [ "${NNODES:-1}" -le 1 ]; then
        return 0
    fi
    local apptainer_run
    apptainer_run="$(_vllm_apptainer_cmd) ${VLLM_SIF}"
    _vllm_log "ray stop on every node..."
    ${apptainer_run} ray stop --force 2>/dev/null || true
    for node in ${WORKER_NODES:-}; do
        pbs_tmrsh "${node}" bash -lc 'apptainer exec --nv "$1" ray stop --force 2>/dev/null || true' \
            ray-cleanup "${VLLM_SIF}" 2>/dev/null || true
    done
}
