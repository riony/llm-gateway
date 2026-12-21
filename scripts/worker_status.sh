#!/bin/bash
###############################################################################
# worker_status.sh — list registered workers and basic health
#
# Reads ${REGISTRY_DIR:-${LLM_GATEWAY_HOME}/state/workers}/*.json and prints
# {jobid model state host:port idle_for}. Also pings /v1/models per entry.
#
# Usage:
#   worker_status.sh [--registry-dir DIR] [--quiet]
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_GATEWAY_HOME="${LLM_GATEWAY_HOME:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
REGISTRY_DIR="${REGISTRY_DIR:-${LLM_GATEWAY_HOME}/state/workers}"
QUIET=0

while [ $# -gt 0 ]; do
    case "$1" in
        --registry-dir) REGISTRY_DIR="$2"; shift 2 ;;
        --quiet)        QUIET=1; shift ;;
        -h|--help)      sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "ERROR: unknown flag: $1" >&2; exit 1 ;;
    esac
done

[ -d "${REGISTRY_DIR}" ] || { echo "no registry at ${REGISTRY_DIR}"; exit 0; }

shopt -s nullglob
files=( "${REGISTRY_DIR}"/*.json )
shopt -u nullglob

if [ "${#files[@]}" = "0" ]; then
    echo "(no registered workers)"
    exit 0
fi

now=$(date +%s)
for f in "${files[@]}"; do
    python3 - "$f" "$now" <<'PY'
import json, sys, os
path = sys.argv[1]; now = int(sys.argv[2])
try:
    with open(path) as fh: d = json.load(fh)
except Exception as e:
    print(f"{os.path.basename(path)} BROKEN: {e}"); sys.exit(0)
la = d.get("last_activity"); idle = (now - int(la)) if isinstance(la, int) else None
print(f"jobid={d.get('jobid','?')} model={d.get('model','?')} "
      f"state={d.get('state','?')} {d.get('host','?')}:{d.get('port','?')} "
      f"idle_for={idle if idle is not None else '-'}s "
      f"timeout={d.get('idle_timeout_minutes','?')}m")
PY
    if [ "${QUIET}" = "0" ]; then
        host=$(python3 -c "import json;d=json.load(open('$f'));print(d.get('host',''))")
        port=$(python3 -c "import json;d=json.load(open('$f'));print(d.get('port',''))")
        if [ -n "${host}" ] && [ -n "${port}" ] && [ "${host}" != "pending" ]; then
            # B2a: a keyed worker answers 401 without its key -- reachable, and protected
            code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://${host}:${port}/v1/models" 2>/dev/null || true)"
            if [ "${code}" = "200" ]; then
                echo "  /v1/models : OK"
            elif [ "${code}" = "401" ]; then
                echo "  /v1/models : OK (keyed: refuses requests without the worker key)"
            else
                echo "  /v1/models : UNREACHABLE"
            fi
        fi
    fi
done
