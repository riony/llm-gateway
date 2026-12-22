#!/bin/bash
# B2.0 probe: every arm's launch WITHOUT starting anything. apptainer is a shell function that
# records its argv, so the output is the exact command the job would run. For a node that has
# /SCRATCH_STORE and /SHARED_STORAGE but is NOT a GPU node (DATAMOVER_NODE_1). A random key file only.
#   bash dryrun.sh <probe directory>
set -u
D="${1:?probe directory}"
# shellcheck disable=SC1091
source "$D/arm.sh"
T="$(mktemp -d /dev/shm/b2c-dry.XXXXXX)"
trap 'rm -rf "$T"' EXIT
KEYDIR="$T/key"
mkdir -m 700 "$KEYDIR"
python3 -c 'import secrets; print(secrets.token_hex(32))' > "$KEYDIR/key"
printf 'Authorization: Bearer %s\n' "$(cat "$KEYDIR/key")" > "$KEYDIR/hdr"
export PBS_JOBID=b2cdry.PBS_SERVER PBS_NODEFILE="$T/nodes" PBS_O_WORKDIR="$T"
hostname > "$PBS_NODEFILE"
for arm in ${B2C_ARMS:-sglang-large sglang-small vllm-fcfs vllm-prio}; do
    A="$T/$arm"
    mkdir -p "$A"
    (
        apptainer() { printf '%s\n' "$@" > "$A/argv"; }
        # a data-mover node has no module system; compute nodes do (vllm.sh needs nvhpc there)
        command -v module >/dev/null 2>&1 || module() { :; }
        command -v nvfortran >/dev/null 2>&1 || nvfortran() { :; }
        arm_prepare "$arm" "$A" > "$A/prepare.out" 2>&1 || { echo "== $arm: TOML setup FAILED"; tail -5 "$A/prepare.out"; exit 3; }
        vllm_setup_env > "$A/setup.out" 2>&1 || { echo "== $arm: setup_env FAILED"; tail -5 "$A/setup.out"; exit 4; }
        APPTAINERENV_LLMGW_WORKER_KEY="$(cat "$KEYDIR/key")"
        export APPTAINERENV_LLMGW_WORKER_KEY
        vllm_launch_server > "$A/launch.out" 2>&1
        wait
        echo "== $arm  (container $(grep -m1 '\.sif$' "$A/argv"))"
        grep -hoE '\] \[(sglang|vllm)\] (priority|worker key|max-running|multimodal|metrics|enforce-eager|linear-backend)[^(]*(\([^)]*\))?' "$A/launch.out" | sed 's/^\] /   /'
        echo "   argv: $(sed -n '/^--model/,$p' "$A/argv" | tr '\n' ' ')"
        grep -q -F -f "$KEYDIR/key" "$A/argv" && echo "   KEY IN ARGV" || echo "   key in argv: no"
        grep -c '^--bind' "$A/argv" | sed 's/^/   binds: /'
    )
done
