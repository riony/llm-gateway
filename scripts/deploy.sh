#!/bin/bash
###############################################################################
# deploy.sh — sync worker-launch artifacts from the workstation to the HEAD node
#
# Run from the WORKSTATION (where <gateway-checkout> lives).
#
# WHAT IT SYNCs (hardened 2026-08-27): ONLY the subdirs the head actually reads
# when it launches workers — models/, scripts/, pbs/, containers/ — NOT the whole
# tree, and with NO --delete. The whole-tree --delete form was the load-bearing
# bug: it inverted the direction of truth for host-authoritative state.
#
#   * groups/, state/, secrets/, tokens.json are HOST-AUTHORITATIVE (gitignored;
#     edited on GATEWAY_HOST via admin API / direct edit only). The workstation copy is a
#     stale FOSSIL. A whole-tree --delete run on 2026-08-27 would have stripped
#     qwen3.8 from gateway-admin/lab-b and re-emptied the tier aliases — dropping
#     worker 53151 out of serving with no error.
#   * GATEWAY_HOST (GATEWAY_IP) is NOT an rsync target: it is git PULL-managed
#     (commit + the 5-min llm-gateway-pull). A second write path to it is a
#     hazard, not a convenience.
#
# Usage:
#   bash scripts/deploy.sh                 # sync worker-launch files to the head
#   bash scripts/deploy.sh --check         # dry-run diff only (read-only)
#   CLUSTER_USER=CLUSTER_USER bash deploy.sh
#   DEST=/home/CLUSTER_USER/llm-gateway bash deploy.sh
###############################################################################
set -euo pipefail

SRC="${SRC:-<gateway-checkout>/}"
CLUSTER_USER="${CLUSTER_USER:-CLUSTER_USER}"
# CLUSTER_HEAD (scripts/cluster-head.env) = HEAD_NODE. Hostname does NOT
# resolve from this workstation; the IP is the canonical address.
_CHE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/./cluster-head.env"
[ -f "$_CHE" ] && . "$_CHE"
CLUSTER_HOST="${CLUSTER_HOST:-$CLUSTER_HEAD}"
DEST="${DEST:-/home/${CLUSTER_USER}/CHECKOUT_ROOT/llm-gateway}"

CHECK_ONLY=false
if [[ "${1:-}" == "--check" ]]; then
    CHECK_ONLY=true
fi

[ -d "${SRC}" ] || { echo "ERROR: ${SRC} does not exist"; exit 1; }

# Only these subdirs are synced (see header). Trailing slash on the rsync source
# args copies their CONTENTS into the matching target subdir.
SYNC_DIRS=(models scripts pbs containers)

RSYNC_EXCLUDES=(
    --exclude '__pycache__'
    --exclude '*.pyc'
    --exclude '.git'
    --exclude '*.bak-*'
    --exclude '.bak-*/'
    --exclude '_pending/'
    --exclude '*.o[0-9]*'
    --exclude '*.e[0-9]*'
    --exclude 'worker_*.vllm.log*'
    --exclude 'worker_*.log*'
    # Defense-in-depth (none of these is in SYNC_DIRS, so they are already out of
    # scope): host-authoritative state that must NEVER be pushed from the
    # workstation fossil over live config.
    --exclude 'groups/'
    --exclude 'state/'
    --exclude 'secrets/'
    --exclude 'tokens.json'
)

# ---- guard: refuse on gitignored-but-present state (instance-N protection) ----
# This repo gitignores exactly the host-authoritative/host-local paths that must
# never be rsync'd from the workstation (which holds a stale fossil). The
# --exclude list enforces it at runtime; this asserts on the CLASS so a 4th
# instance (after secrets/ 2026-07-22, worker logs 2026-07-31, groups/ 2026-08-27)
# fails fast here instead of in production. Any gitignored-but-present path inside
# the synced dirs that is not obvious build junk aborts the run.
_GUARD_JUNK='(__pycache__|\.venv|node_modules|\.pyc$|\.egg-info|/\.git/)'
_GUARD_HIT="$(git -C "$SRC" ls-files --others --ignored --exclude-standard \
    -- "${SYNC_DIRS[@]}" 2>/dev/null | grep -vE "$_GUARD_JUNK" || true)"
if [ -n "$_GUARD_HIT" ]; then
    echo "ERROR: refusing to deploy — gitignored-but-present path(s) inside the synced dirs:" >&2
    printf '  %s\n' $_GUARD_HIT | sort -u >&2
    echo "Host-authoritative/ignored state must not be pushed; add an --exclude or clean it." >&2
    exit 1
fi

# ---- rsync (HEAD only) ------------------------------------------------------

echo "=== deploy plan ==="
echo "  src    : ${SRC}"
echo "  target : ${CLUSTER_USER}@${CLUSTER_HOST}:${DEST}   (HEAD — worker scripts only)"
echo "  dirs   : ${SYNC_DIRS[*]}"
echo "  mode   : $(${CHECK_ONLY} && echo 'CHECK-ONLY (dry-run)' || echo 'LIVE')"
echo "  (GATEWAY_HOST is pull-managed — never rsync'd)"
echo

# NOTE: no trailing slash on the source args. Trailing slash on MULTIPLE
# sources flat-merges each source's CONTENTS into the destination root (rsync
# gotcha) — that would scatter models/*.toml and scripts/* into the head's top
# level instead of their subdirs. Bare dir names copy each AS a subdir.
_SRCARGS=()
for _d in "${SYNC_DIRS[@]}"; do
    _SRCARGS+=("${SRC}${_d}")
done

if $CHECK_ONLY; then
    echo "[dry-run] diffing ${SYNC_DIRS[*]} -> ${CLUSTER_USER}@${CLUSTER_HOST} ..."
    rsync -avhn -i "${RSYNC_EXCLUDES[@]}" "${_SRCARGS[@]}" \
        "${CLUSTER_USER}@${CLUSTER_HOST}:${DEST}/" 2>&1 \
        | grep -E '^[<>]|^\*deleting' || echo "  (no changes)"
    echo
    echo "=== dry-run complete — re-run without --check to deploy ==="
    exit 0
fi

ssh -o BatchMode=yes -o ConnectTimeout=10 "${CLUSTER_USER}@${CLUSTER_HOST}" \
    "mkdir -p '${DEST}'" \
    || { echo "ERROR: cannot reach ${CLUSTER_USER}@${CLUSTER_HOST}"; exit 1; }

rsync -avh "${RSYNC_EXCLUDES[@]}" "${_SRCARGS[@]}" \
    "${CLUSTER_USER}@${CLUSTER_HOST}:${DEST}/"

# Mirror the canonical IB/NCCL env file so pbs/_backends can source it.
HPC_ENV_SRC="<cluster-env-script>"
HPC_ENV_DEST="$(dirname "${DEST}")/pbs/common/hpc_env.sh"
if [ -f "${HPC_ENV_SRC}" ]; then
    echo
    echo "=== rsync hpc_env.sh (canonical IB/NCCL constants) → cluster head ==="
    rsync -avh "${HPC_ENV_SRC}" "${CLUSTER_USER}@${CLUSTER_HOST}:${HPC_ENV_DEST}"
fi

echo
echo "=== deploy complete (HEAD only; GATEWAY_HOST is pull-managed) ==="