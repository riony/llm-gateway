#!/bin/bash
###############################################################################
# worker_submit.sh — submit a worker.pbs job for a given model TOML
#
# Reads the model TOML's [pbs] section to derive -P/-q/-l flags, then submits
# pbs/worker.pbs with MODEL_TOML and friends passed via -v. Prints the bare
# PBS jobid on success (so callers can `JID=$(worker_submit.sh model.toml)`).
#
# Usage:
#   worker_submit.sh <model.toml> [--idle-minutes N] [--registry-dir DIR]
#                                  [--walltime HH:MM:SS] [--dry-run]
#                                  [--force-split] [--no-split]
#
# GPU availability / split mode:
#   Before submitting, probes pbsnodes for the SCHEDULER_QUEUE nodes (g06-g24).
#   If at least one node has 8/8 GPUs free (plus enough cpu+mem) → normal
#   single-node submit. If NOT, and >=2 nodes have >=4 GPUs free → submits
#   a 2-node x 4-GPU job instead; worker.pbs + sglang.sh run TP=8 across
#   both nodes over InfiniBand (--nnodes 2). ~10-25% slower decode than
#   single-node NVLink, but boots instead of queueing behind full nodes.
#   --force-split  always uses 2x4 (for testing)
#   --no-split     disable the fallback; queue for a full node instead
#
# Env overrides:
#   LLM_GATEWAY_HOME (defaults to dirname of this script's parent)
#   REGISTRY_DIR     (defaults to ${LLM_GATEWAY_HOME}/state/workers)
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_GATEWAY_HOME="${LLM_GATEWAY_HOME:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
WORKER_PBS="${LLM_GATEWAY_HOME}/pbs/worker.pbs"
BACKEND_DIR="${LLM_GATEWAY_HOME}/pbs/_backends"

usage() { sed -n '2,15p' "$0"; exit 1; }

[ $# -ge 1 ] || usage
# First arg: one TOML, or comma-separated TOMLs for a co-hosted multi-model
# job (one PBS job, N sglang processes sharing the GPU allocation —
# submitted via worker_multi.pbs instead of worker.pbs).
RAW_TOMLS="$1"; shift
IFS=',' read -r -a TOML_LIST <<< "${RAW_TOMLS}"
for idx in "${!TOML_LIST[@]}"; do
    [ -f "${TOML_LIST[$idx]}" ] || { echo "ERROR: model TOML not found: ${TOML_LIST[$idx]}" >&2; exit 1; }
    TOML_LIST[$idx]="$(readlink -f "${TOML_LIST[$idx]}")"
done
MULTI=0
[ "${#TOML_LIST[@]}" -gt 1 ] && MULTI=1
MODEL_TOML="${TOML_LIST[0]}"   # single-model path + shared [pbs] defaults

IDLE_OVERRIDE=""
WALLTIME_OVERRIDE=""
PROJECT_OVERRIDE=""
QUEUE_OVERRIDE=""
GROUP_NAME=""
HF_TOKEN_FILE=""
REGISTRY_DIR="${REGISTRY_DIR:-${LLM_GATEWAY_HOME}/state/workers}"
DRY_RUN=0
FORCE_SPLIT=0
NO_SPLIT=0
while [ $# -gt 0 ]; do
    case "$1" in
        --idle-minutes) IDLE_OVERRIDE="$2"; shift 2 ;;
        --registry-dir) REGISTRY_DIR="$2"; shift 2 ;;
        --walltime)     WALLTIME_OVERRIDE="$2"; shift 2 ;;
        --project)      PROJECT_OVERRIDE="$2"; shift 2 ;;   # group's PBS code
        --queue)        QUEUE_OVERRIDE="$2"; shift 2 ;;     # SCHEDULER_QUEUE | SCHEDULER_QUEUE_DEDICATED
        --group)        GROUP_NAME="$2"; shift 2 ;;         # tag in registry
        --hf-token-file) HF_TOKEN_FILE="$2"; shift 2 ;;     # path to HF token
        --hosts)        HOSTS_OVERRIDE="$2"; shift 2 ;;        # comma-separated, pins exec nodes
        --dry-run)      DRY_RUN=1; shift ;;
        --force-split)  FORCE_SPLIT=1; shift ;;
        --no-split)     NO_SPLIT=1; shift ;;
        -h|--help)      usage ;;
        *) echo "ERROR: unknown flag: $1" >&2; exit 1 ;;
    esac
done

# ----- TOML reader (mirrors worker.pbs implementation) -----------------------
toml_section_get() {
    local section="$1" key="$2"
    awk -v s="${section}" -v k="${key}" '
        $0 ~ "^[[:space:]]*\\["s"\\]"     { in_s = 1; next }
        $0 ~ "^[[:space:]]*\\[[a-zA-Z]"   { in_s = 0 }
        in_s && $1 ~ "^[[:space:]]*"k"[[:space:]]*$" {
            line = $0
            sub(/^[^=]*=[[:space:]]*/, "", line)
            if (line ~ /^"/) {
                sub(/^"/, "", line); sub(/".*$/, "", line)
            } else {
                sub(/#.*$/, "", line)
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
            }
            print line; exit
        }
    ' "${MODEL_TOML}"
}

MODEL_NAME=$(toml_section_get model name)
PROJECT=$(toml_section_get pbs project)
QUEUE=$(toml_section_get pbs queue)
NODES=$(toml_section_get pbs nodes)
GPUS=$(toml_section_get pbs gpus_per_node)
NCPUS=$(toml_section_get pbs ncpus)
MEM=$(toml_section_get pbs mem)
WALLTIME=$(toml_section_get pbs walltime)
IDLE_DEFAULT=$(toml_section_get gateway idle_timeout_minutes)

# Multi-model job shape: gpus = max over models, ncpus/mem = sum, walltime =
# max. Assumes co-hosted models share the SAME gpu count (they partition one
# card's HBM by mem fraction; distinct gpu counts would need placement logic
# that doesn't exist yet).
if [ "${MULTI}" = "1" ]; then
    _saved_toml="${MODEL_TOML}"
    total_ncpus=0; total_mem=0; max_gpus=0; max_wt="00:00:00"
    for t in "${TOML_LIST[@]}"; do
        MODEL_TOML="$t"          # toml_section_get reads this global
        _g=$(toml_section_get pbs gpus_per_node); _g="${_g:-1}"
        _c=$(toml_section_get pbs ncpus);         _c="${_c:-12}"
        _m=$(toml_section_get pbs mem);           _m="${_m:-100gb}"
        _w=$(toml_section_get pbs walltime);      _w="${_w:-12:00:00}"
        [ "${_g}" -gt "${max_gpus}" ] && max_gpus="${_g}"
        total_ncpus=$(( total_ncpus + _c ))
        total_mem=$(( total_mem + ${_m%[gmGM]*} ))
        [[ "${_w}" > "${max_wt}" ]] && max_wt="${_w}"
    done
    MODEL_TOML="${_saved_toml}"
    GPUS="${max_gpus}"; NCPUS="${total_ncpus}"; MEM="${total_mem}gb"; WALLTIME="${max_wt}"
    NODES=1
    MODEL_NAME="multi"
    echo "[worker_submit] MULTI-MODEL job: ${#TOML_LIST[@]} models, shape ngpus=${GPUS} ncpus=${NCPUS} mem=${MEM}" >&2
fi

[ -n "${WALLTIME_OVERRIDE}" ] && WALLTIME="${WALLTIME_OVERRIDE}"
[ -n "${IDLE_OVERRIDE}" ] && IDLE_DEFAULT="${IDLE_OVERRIDE}"
IDLE_DEFAULT="${IDLE_DEFAULT:-20}"
# Group overrides: the gateway resolves a request's token → group and
# passes that group's PBS project code + queue here. This is the line
# that bills each group's GPU hours to THEIR code.
[ -n "${PROJECT_OVERRIDE}" ] && PROJECT="${PROJECT_OVERRIDE}"
if [ -n "${QUEUE_OVERRIDE}" ]; then
    case "${QUEUE_OVERRIDE}" in
        SCHEDULER_QUEUE|SCHEDULER_QUEUE_DEDICATED) QUEUE="${QUEUE_OVERRIDE}" ;;
        *) echo "ERROR: --queue must be SCHEDULER_QUEUE or SCHEDULER_QUEUE_DEDICATED (got ${QUEUE_OVERRIDE})" >&2; exit 1 ;;
    esac
fi
if [ -n "${GROUP_NAME}" ] && ! [[ "${GROUP_NAME}" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "ERROR: --group must be alphanumeric/-/_ (got ${GROUP_NAME})" >&2; exit 1
fi

# ----- COHOST GUARD (2026-08-19) --------------------------------------------
# Model TOMLs describe the DEDICATED single-GPU deployment. A model that also
# belongs to a cohost group (e.g. course-101's 4-model course deployment sharing
# one H200) gets its constrained memory budget from that group's
# [serving.model_overrides] — which is applied ONLY when --group is passed.
# Submitting such a model WITHOUT --group silently uses the dedicated
# gpu_memory_utilization and will OOM / evict its co-tenants. Refuse instead.
# Override with --no-cohost-guard when a standalone worker is genuinely wanted.
if [ -z "${GROUP_NAME}" ] && [ "${NO_COHOST_GUARD:-0}" != "1" ]; then
    for _gf in "${LLM_GATEWAY_HOME}"/groups/*.toml; do
        [ -f "${_gf}" ] || continue
        grep -qE '^[[:space:]]*placement[[:space:]]*=[[:space:]]*"cohost"' "${_gf}" || continue
        _models_line="$(grep -E '^[[:space:]]*models[[:space:]]*=' "${_gf}" | head -1)"
        case "${_models_line}" in
            *"\"${MODEL_NAME}\""*)
                _gname="$(basename "${_gf}" .toml)"
                echo "ERROR: '${MODEL_NAME}' is a COHOST model of group ${_gname}." >&2
                echo "       Submitting without --group would apply the DEDICATED" >&2
                echo "       gpu_memory_utilization from the model TOML and can OOM" >&2
                echo "       the shared deployment (live course workload)." >&2
                echo "       Use: --group ${_gname}   (or NO_COHOST_GUARD=1 to force)" >&2
                exit 1 ;;
        esac
    done
fi

# ----- Validate ALL values before they're spliced into qsub ------------------
_chk() {
    local n="$1" v="$2" p="$3"
    [ -n "${v}" ] || { echo "ERROR: TOML ${n} is empty" >&2; exit 1; }
    [[ "${v}" =~ ${p} ]] || { echo "ERROR: TOML ${n}='${v}' fails ${p}" >&2; exit 1; }
}
_chk model.name             "${MODEL_NAME}" '^[A-Za-z0-9._-]+$'
_chk pbs.project            "${PROJECT}"    '^[A-Za-z0-9_-]+$'
_chk pbs.queue              "${QUEUE}"      '^[A-Za-z0-9_-]+$'
_chk pbs.nodes              "${NODES}"      '^[0-9]+$'
_chk pbs.gpus_per_node      "${GPUS}"       '^[0-9]+$'
_chk pbs.ncpus              "${NCPUS}"      '^[0-9]+$'
# v0.3.60: the gateway marks the jobs it submits (see VENV_LIST below)
[ -n "${LLMGW_SUBMITTED_BY:-}" ] && _chk env.LLMGW_SUBMITTED_BY "${LLMGW_SUBMITTED_BY}" '^[A-Za-z0-9._-]+$'
# v0.4.0: per-group submit identity markers (set only by llmgw-submit-shell)
[ -n "${LLMGW_GROUP:-}" ] && _chk env.LLMGW_GROUP "${LLMGW_GROUP}" '^[A-Za-z0-9_-]{1,64}$'
[ -n "${LLMGW_CLAIM:-}" ] && _chk env.LLMGW_CLAIM "${LLMGW_CLAIM}" '^[A-Za-z0-9._-]{1,64}$'
[ -n "${LLMGW_KEY_ID:-}" ] && _chk env.LLMGW_KEY_ID "${LLMGW_KEY_ID}" '^k[0-9a-f]{16}$'
[ -n "${LLMGW_LOG_DIR:-}" ] && _chk env.LLMGW_LOG_DIR "${LLMGW_LOG_DIR}" '^/[A-Za-z0-9._/-]+$'
[ -n "${LLMGW_WORKER_KEY_FILE:-}" ] && _chk env.LLMGW_WORKER_KEY_FILE "${LLMGW_WORKER_KEY_FILE}" '^/[A-Za-z0-9._/-]+$'
[ -n "${LLMGW_WORKER_HDR_FILE:-}" ] && _chk env.LLMGW_WORKER_HDR_FILE "${LLMGW_WORKER_HDR_FILE}" '^/[A-Za-z0-9._/-]+$'
# B2a (v0.5.1): the per-job worker key of a [worker_auth] group: the PATH of the worker-key
# secret on this cluster and the fingerprint of the gateway's copy (never the secret).
# Single-model submits only: a cohost job (worker_multi.pbs) is never keyed by this path.
if [ -n "${LLMGW_WORKER_KEY_SECRET_FILE:-}" ] || [ -n "${LLMGW_WORKER_KEY_FP:-}" ]; then
    [ "${MULTI}" = "0" ] || { echo "ERROR: a worker key is not supported for a multi-model (cohost) job" >&2; exit 1; }
    _chk env.LLMGW_WORKER_KEY_SECRET_FILE "${LLMGW_WORKER_KEY_SECRET_FILE:-}" '^/[A-Za-z0-9._/-]+$'
    _chk env.LLMGW_WORKER_KEY_FP "${LLMGW_WORKER_KEY_FP:-}" '^[0-9a-f]{16}$'
fi
# v0.3.64: request priority scheduling (set only by the gateway in [priority] enforce)
if [ -n "${LLMGW_VERIFY_OP:-}" ]; then
    _chk env.LLMGW_VERIFY_OP "${LLMGW_VERIFY_OP}" '^[0-9a-f]{32}$'
    _chk env.LLMGW_VERIFY_MODEL_SHA256 "${LLMGW_VERIFY_MODEL_SHA256:-}" '^[0-9a-f]{64}$'
    if [ -n "${LLMGW_VERIFY_DEADLINE_S:-}" ]; then
        _chk env.LLMGW_VERIFY_DEADLINE_S "${LLMGW_VERIFY_DEADLINE_S}" '^[0-9]{1,6}$'
        if [ "${LLMGW_VERIFY_DEADLINE_S}" -lt 60 ] || [ "${LLMGW_VERIFY_DEADLINE_S}" -gt 86400 ]; then
            echo "ERROR: env.LLMGW_VERIFY_DEADLINE_S='${LLMGW_VERIFY_DEADLINE_S}' out of bounds (60..86400)" >&2
            exit 1
        fi
    fi
    [ "${#TOML_LIST[@]}" = "1" ] || { echo "verification refuses cohost jobs" >&2; exit 1; }
fi
if [ -n "${LLMGW_PRIORITY_SCHEDULING:-}" ]; then
    _chk env.LLMGW_PRIORITY_SCHEDULING "${LLMGW_PRIORITY_SCHEDULING}" '^1$'
    [ -n "${LLMGW_PRIORITY_PREEMPT_THRESHOLD:-}" ] && _chk env.LLMGW_PRIORITY_PREEMPT_THRESHOLD "${LLMGW_PRIORITY_PREEMPT_THRESHOLD}" '^[0-9]{1,6}$'
    [ -n "${LLMGW_PRIORITY_DEFAULT:-}" ] && _chk env.LLMGW_PRIORITY_DEFAULT "${LLMGW_PRIORITY_DEFAULT}" '^-?[0-9]{1,6}$'
fi
_chk pbs.mem                "${MEM}"        '^[0-9]+[gmGM][bB]?$'
# 4-digit hours (2026-08-13): SCHEDULER_QUEUE_DEDICATED's PBS ceiling is 1440:00:00 (60 days),
# which the old {1,3} cap (max 999:59:59) rejected. PBS enforces the real
# per-queue maximum, so an over-long value fails at qsub with a clear error.
_chk pbs.walltime           "${WALLTIME}"   '^[0-9]{1,4}:[0-9]{2}:[0-9]{2}$'
_chk gateway.idle_minutes   "${IDLE_DEFAULT}" '^[0-9]+$'

mkdir -p "${REGISTRY_DIR}"
# v0.4.0: an identity group's job (submitted by scripts/cluster/llmgw-submit-shell) keeps
# its logs in that account's private state dir; the shared tree is read-only to it.
LOG_DIR="${LLMGW_LOG_DIR:-${LLM_GATEWAY_HOME}/logs}/pbs"
mkdir -p "${LOG_DIR}"

# ----- GPU availability probe + split decision --------------------------------
# Only relevant for the standard 1-node x 8-GPU shape on the SCHEDULER_QUEUE queue.
# Probes pbsnodes on g06-g24: a node is "full-free" when 8 GPUs, >=NCPUS cpus
# and >=MEM are all unassigned; "half-free" when >=4 GPUs, >=NCPUS/2 cpus and
# >=MEM/2 are unassigned. If no full-free node exists but >=2 half-free nodes
# do, submit 2x4 instead (SGLang --nnodes 2, TP=8 over IB).
GPU_AS_NODES="$(printf 'node%02d ' $(seq 6 24))"

probe_split_decision() {
    # prints "single" or "split" on stdout; diagnostics to stderr
    local mem_kb need_cpus
    mem_kb=$(( ${MEM%[gmGM]*} * 1024 * 1024 ))     # NNNgb -> kb
    need_cpus="${NCPUS}"

    local full_free=0 half_free=0
    local node state avail_g used_g avail_c used_c avail_m used_m free_g free_c free_m
    for node in ${GPU_AS_NODES}; do
        # one pbsnodes call per node; skip nodes PBS doesn't know
        local out
        out="$(pbsnodes "${node}" 2>/dev/null)" || continue
        state=$(awk '/^ *state =/{print $3; exit}' <<<"${out}")
        case "${state}" in *down*|*offline*|*stale*) continue ;; esac
        avail_g=$(awk '/resources_available.ngpus/{print $3; exit}' <<<"${out}")
        used_g=$(awk '/resources_assigned.ngpus/{print $3; exit}' <<<"${out}")
        avail_c=$(awk '/resources_available.ncpus/{print $3; exit}' <<<"${out}")
        used_c=$(awk '/resources_assigned.ncpus/{print $3; exit}' <<<"${out}")
        avail_m=$(awk '/resources_available.mem/{gsub(/kb/,"",$3); print $3; exit}' <<<"${out}")
        used_m=$(awk '/resources_assigned.mem/{gsub(/kb/,"",$3); print $3; exit}' <<<"${out}")
        free_g=$(( ${avail_g:-0} - ${used_g:-0} ))
        free_c=$(( ${avail_c:-0} - ${used_c:-0} ))
        free_m=$(( ${avail_m:-0} - ${used_m:-0} ))
        if [ "${free_g}" -ge 8 ] && [ "${free_c}" -ge "${need_cpus}" ] && [ "${free_m}" -ge "${mem_kb}" ]; then
            full_free=$(( full_free + 1 ))
        elif [ "${free_g}" -ge 4 ] && [ "${free_c}" -ge $(( need_cpus / 2 )) ] && [ "${free_m}" -ge $(( mem_kb / 2 )) ]; then
            half_free=$(( half_free + 1 ))
        fi
    done
    echo "[worker_submit] availability: full-free=${full_free} half-free=${half_free}" >&2
    if [ "${full_free}" -ge 1 ]; then
        echo "single"
    elif [ "${half_free}" -ge 2 ]; then
        echo "split"
    else
        # neither shape fits right now — submit single and let PBS queue it
        echo "single"
    fi
}

SPLIT_MODE=0
if [ "${MULTI}" = "0" ] && [ "${NODES}" = "1" ] && [ "${GPUS}" = "8" ]; then
    if [ "${FORCE_SPLIT}" = "1" ]; then
        SPLIT_MODE=1
        echo "[worker_submit] --force-split: using 2x4 split mode" >&2
    elif [ "${NO_SPLIT}" = "1" ]; then
        SPLIT_MODE=0
    elif command -v pbsnodes >/dev/null 2>&1; then
        DECISION="$(probe_split_decision)"
        [ "${DECISION}" = "split" ] && SPLIT_MODE=1
    fi
fi

if [ "${SPLIT_MODE}" = "1" ]; then
    NODES=2
    GPUS=4
    NCPUS=$(( NCPUS / 2 ))
    # halve memory too — a half-occupied node won't fit the full request
    MEM="$(( ${MEM%[gmGM]*} / 2 ))gb"
    echo "[worker_submit] SPLIT MODE: select=2:ngpus=4 (TP=8 across 2 nodes over IB)" >&2
fi

SELECT="select=${NODES}:ncpus=${NCPUS}:ngpus=${GPUS}:mpiprocs=1:mem=${MEM}"

# --hosts: pin the job to specific exec nodes (2026-08-05). PBS has no "run on
# these hosts" flag, so the only way is to expand the select into one chunk per
# host with an explicit host= resource, joined by '+'. Used to place kimi-k3 on
# dedicated nodes (SCHEDULER_QUEUE_DEDICATED node04+node05) instead of letting the scheduler pick from
# the shared SCHEDULER_QUEUE pool. The host count MUST equal pbs.nodes or the shapes
# disagree and PBS silently runs a different topology than the model expects
# (kimi is nnodes=2/TP=16 — a 1-chunk select would break tensor parallelism).
if [ -n "${HOSTS_OVERRIDE:-}" ]; then
    IFS=',' read -r -a _HOSTS <<< "${HOSTS_OVERRIDE}"
    if [ "${#_HOSTS[@]}" -ne "${NODES}" ]; then
        echo "ERROR: --hosts has ${#_HOSTS[@]} host(s) but pbs.nodes=${NODES};" \
             "counts must match (model needs ${NODES} chunks)" >&2
        exit 1
    fi
    _sel=""
    for _h in "${_HOSTS[@]}"; do
        [ -n "${_sel}" ] && _sel="${_sel}+"
        _sel="${_sel}1:ncpus=${NCPUS}:ngpus=${GPUS}:mpiprocs=1:mem=${MEM}:host=${_h}"
    done
    SELECT="select=${_sel}"
    echo "[worker_submit] host-pinned select: ${SELECT}" >&2
fi

# Job name is uppercased model with non-alnum stripped; PBS rejects most punctuation.
JOB_NAME="LLM_$(printf '%s' "${MODEL_NAME}" | tr '[:lower:]' '[:upper:]' | tr -cd 'A-Z0-9_')"

if [ "${MULTI}" = "1" ]; then
    WORKER_PBS="${LLM_GATEWAY_HOME}/pbs/worker_multi.pbs"
    # worker_multi.pbs takes MODEL_TOMLS (colon-separated)
    MODEL_TOMLS_JOINED=$(IFS=':'; echo "${TOML_LIST[*]}")
    VENV_LIST="MODEL_TOMLS=${MODEL_TOMLS_JOINED},REGISTRY_DIR=${REGISTRY_DIR}"
else
    VENV_LIST="MODEL_TOML=${MODEL_TOML},REGISTRY_DIR=${REGISTRY_DIR}"
fi
VENV_LIST+=",LLM_GATEWAY_BACKEND_DIR=${BACKEND_DIR}"
VENV_LIST+=",LLM_GATEWAY_HOME=${LLM_GATEWAY_HOME}"
# Phase 2 self-registration: URL + a PATH to the secret (never the secret itself —
# qstat -f exposes Variable_List). Both optional; the worker skips if unset.
[ -n "${LLMGW_REG_URL:-}" ] && VENV_LIST+=",LLMGW_REG_URL=${LLMGW_REG_URL}"
[ -n "${LLMGW_REG_SECRET_FILE:-}" ] && VENV_LIST+=",LLMGW_REG_SECRET_FILE=${LLMGW_REG_SECRET_FILE}"
# v0.3.60: set only by the gateway. Its queued-boot deadline sweep cancels ONLY
# jobs carrying this marker, never a manual submission.
[ -n "${LLMGW_SUBMITTED_BY:-}" ] && VENV_LIST+=",LLMGW_SUBMITTED_BY=${LLMGW_SUBMITTED_BY}"
# v0.4.0: identity markers. The gateway confirms a registered worker against these (owner,
# group, claim, key) before routing to it; the forced command checks LLMGW_GROUP before
# any qdel/qstat. LLMGW_LOG_DIR moves the worker's own log out of the read-only tree.
[ -n "${LLMGW_GROUP:-}" ] && VENV_LIST+=",LLMGW_GROUP=${LLMGW_GROUP}"
[ -n "${LLMGW_CLAIM:-}" ] && VENV_LIST+=",LLMGW_CLAIM=${LLMGW_CLAIM}"
[ -n "${LLMGW_KEY_ID:-}" ] && VENV_LIST+=",LLMGW_KEY_ID=${LLMGW_KEY_ID}"
[ -n "${LLMGW_LOG_DIR:-}" ] && VENV_LIST+=",LLMGW_LOG_DIR=${LLMGW_LOG_DIR}"
# the per-job worker key: PATHS to 0600 files in the account's state dir (qstat -f shows
# the Variable_List to every user; the key itself never appears there or in argv)
[ -n "${LLMGW_WORKER_KEY_FILE:-}" ] && VENV_LIST+=",LLMGW_WORKER_KEY_FILE=${LLMGW_WORKER_KEY_FILE}"
[ -n "${LLMGW_WORKER_HDR_FILE:-}" ] && VENV_LIST+=",LLMGW_WORKER_HDR_FILE=${LLMGW_WORKER_HDR_FILE}"
# B2a: the job derives its own key from this secret (validated above)
[ -n "${LLMGW_WORKER_KEY_SECRET_FILE:-}" ] && VENV_LIST+=",LLMGW_WORKER_KEY_SECRET_FILE=${LLMGW_WORKER_KEY_SECRET_FILE}"
[ -n "${LLMGW_WORKER_KEY_FP:-}" ] && VENV_LIST+=",LLMGW_WORKER_KEY_FP=${LLMGW_WORKER_KEY_FP}"
if [ -n "${LLMGW_VERIFY_OP:-}" ]; then
    VENV_LIST+=",LLMGW_VERIFY_OP=${LLMGW_VERIFY_OP},LLMGW_VERIFY_MODEL_SHA256=${LLMGW_VERIFY_MODEL_SHA256}"
    [ -n "${LLMGW_VERIFY_DEADLINE_S:-}" ] && VENV_LIST+=",LLMGW_VERIFY_DEADLINE_S=${LLMGW_VERIFY_DEADLINE_S}"
fi
# v0.3.64: the gateway's per-user request priority needs the engine flag (sglang.sh).
if [ "${LLMGW_PRIORITY_SCHEDULING:-}" = "1" ]; then
    VENV_LIST+=",LLMGW_PRIORITY_SCHEDULING=1"
    [ -n "${LLMGW_PRIORITY_PREEMPT_THRESHOLD:-}" ] && VENV_LIST+=",LLMGW_PRIORITY_PREEMPT_THRESHOLD=${LLMGW_PRIORITY_PREEMPT_THRESHOLD}"
    [ -n "${LLMGW_PRIORITY_DEFAULT:-}" ] && VENV_LIST+=",LLMGW_PRIORITY_DEFAULT=${LLMGW_PRIORITY_DEFAULT}"
fi
VENV_LIST+=",IDLE_TIMEOUT_MINUTES=${IDLE_DEFAULT}"
VENV_LIST+=",GPUS_PER_NODE=${GPUS}"
# Final walltime (after any --walltime override) in seconds. The worker
# writes this into its registry JSON so the gateway's replacement loop sees
# the job's REAL lifetime, not the model TOML's default.
if [[ "${WALLTIME}" =~ ^([0-9]+):([0-9]+):([0-9]+)$ ]]; then
    VENV_LIST+=",WALLTIME_SECONDS=$(( 10#${BASH_REMATCH[1]}*3600 + 10#${BASH_REMATCH[2]}*60 + 10#${BASH_REMATCH[3]} ))"
fi
[ -n "${GROUP_NAME}" ] && VENV_LIST+=",WORKER_GROUP=${GROUP_NAME}"
# Pass HF token file path so worker.pbs can load and export HF_TOKEN for
# the Apptainer container (enables download of gated models like Flux.1).
if [ -n "${HF_TOKEN_FILE}" ]; then
    VENV_LIST+=",HF_TOKEN_FILE=${HF_TOKEN_FILE}"
fi
# Guarded pass-through: SGLANG_DSV4_FP4_EXPERTS lets an FP8-recipe worker read
# on-disk FP8 experts as FP8 (re-enabling CUDA-graph decode on H200) instead of
# forcing them to FP4. Only set when the submitter exports it; no prod impact
# otherwise (used by the v4-pro 2-node FP8 throughput test, 2026-08-17).
if [ -n "${SGLANG_DSV4_FP4_EXPERTS:-}" ]; then
    VENV_LIST+=",SGLANG_DSV4_FP4_EXPERTS=${SGLANG_DSV4_FP4_EXPERTS}"
fi
# v0.5.17 guarded pass-through: SM90 FP8 MegaMoE A2A (#29016) + contiguous
# weight-view H2D copy (#32315). Only set when the submitter exports; no prod
# impact otherwise (used by the 2-node FP8 v4-pro path on the v0.5.17 SIF).
if [ -n "${SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE:-}" ]; then
    VENV_LIST+=",SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE=${SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE}"
fi
if [ -n "${SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D:-}" ]; then
    VENV_LIST+=",SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=${SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D}"
fi

cat >&2 <<HDR
[worker_submit] model            : ${MODEL_NAME}
[worker_submit] project / queue  : ${PROJECT} / ${QUEUE}
[worker_submit] select           : ${SELECT}
[worker_submit] walltime         : ${WALLTIME}
[worker_submit] idle_minutes     : ${IDLE_DEFAULT}
[worker_submit] registry_dir     : ${REGISTRY_DIR}
[worker_submit] worker.pbs       : ${WORKER_PBS}
HDR

CMD=(qsub
    -N "${JOB_NAME}"
    -P "${PROJECT}"
    -q "${QUEUE}"
    -l "${SELECT}"
    -l "walltime=${WALLTIME}"
    -j oe
    -o "${LOG_DIR}/"
    -e "${LOG_DIR}/"
    -v "${VENV_LIST}"
    "${WORKER_PBS}"
)

if [ "${DRY_RUN}" = "1" ]; then
    { printf '[dry-run] '; printf '%q ' "${CMD[@]}"; echo; } >&2
    exit 0
fi

JID=$("${CMD[@]}")
echo "${JID}"
