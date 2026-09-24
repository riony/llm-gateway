#!/bin/bash
###############################################################################
# worker_stop.sh — qdel a worker and clean its registry entry
#
# The worker.pbs trap removes the registry file itself on a clean exit. This
# helper is for cases where the gateway proactively reaps a worker (idle
# timeout, manual stop) and wants the registry pruned immediately so other
# requests don't race onto the dying job.
#
# Usage:
#   worker_stop.sh <jobid>                # qdel + remove registry entry
#   worker_stop.sh --all                  # qdel every registered worker
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_GATEWAY_HOME="${LLM_GATEWAY_HOME:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
REGISTRY_DIR="${REGISTRY_DIR:-${LLM_GATEWAY_HOME}/state/workers}"

[ $# -ge 1 ] || { sed -n '2,12p' "$0"; exit 1; }

qdel_one() {
    local jid="$1"
    local short="${jid%%.*}"
    local reg="${REGISTRY_DIR}/${short}.json"
    echo "[stop] qdel ${jid}"
    if command -v qdel >/dev/null 2>&1; then
        qdel "${jid}" 2>&1 || echo "[stop] qdel returned non-zero (job may already be gone)"
    else
        # Try sourcing pbs profile if module system not loaded
        source /etc/profile.d/pbs.sh 2>/dev/null || source /etc/profile 2>/dev/null || true
        qdel "${jid}" 2>&1 || echo "[stop] qdel returned non-zero (job may already be gone)"
    fi
    if [ -f "${reg}" ]; then
        rm -f "${reg}"
        echo "[stop] removed registry ${reg}"
    else
        echo "[stop] no registry entry at ${reg}"
    fi
}

if [ "$1" = "--all" ]; then
    shopt -s nullglob
    for f in "${REGISTRY_DIR}"/*.json; do
        jid=$(python3 -c "import json;print(json.load(open('$f')).get('jobid',''))")
        [ -n "${jid}" ] && qdel_one "${jid}"
    done
    shopt -u nullglob
else
    qdel_one "$1"
fi
