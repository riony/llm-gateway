#!/bin/bash
###############################################################################
# stage_model.sh — Download HF weights to shared storage via a head-node-class PBS job
#
# Usage:
#   bash stage_model.sh <model.toml>
#
# Example:
#   bash stage_model.sh <gateway-checkout>/models/glm-5.2.toml
#
# What it does:
#   1. Parses the model TOML for `hf_repo` and `weights_dir`.
#   2. Submits a CPU-only PBS job that uses huggingface-cli (parallel,
#      resumable) to mirror the repo into weights_dir.
#   3. Prints the JOBID; check progress with `qstat -f $JOBID` or the
#      job's .o<JOBID> log.
#
# Sizing note:
#   GLM-5.2 is ~1.5 TB. With parallel downloads (HF_HUB_ENABLE_HF_TRANSFER=1
#   + 8 workers) typical wall time is 2–5 h depending on the cluster's
#   outbound HF bandwidth.
#
# Queue:
#   We submit to `DATAMOVER_QUEUE` (project `PBS_PROJECT_ADMIN`). This is the the GPU cluster PBS
#   queue purpose-built for bulk-transfer jobs (per memory:
#   internal notes — the GPU cluster queues include QUEUE_FREE / SCHEDULER_QUEUE_DEDICATED /
#   SCHEDULER_QUEUE / QUEUE_B / DATAMOVER_QUEUE).
#
#   CAVEAT: An older note in the same memory says the `dm1` datamover queue
#   was broken at some point. If qsub or the job fails with a queue/host
#   error, fall back to a direct head-node download:
#     ssh CLUSTER_USER@HEAD_NODE \
#       'nohup bash -lc "<download body from this PBS heredoc>" \
#        > stage.log 2>&1 &'
#   The head node is on the GPU cluster and has outbound HTTPS; that path avoids the
#   queue entirely.
###############################################################################
set -euo pipefail

TOML="${1:-}"
[ -n "${TOML}" ] || { echo "Usage: $0 <model.toml>"; exit 1; }
[ -f "${TOML}" ] || { echo "ERROR: ${TOML} not found"; exit 1; }

# Section-aware TOML reader (mirrors worker.pbs). Handles inline comments and
# quoted strings.
toml_section_get() {
    local section="$1" key="$2"
    awk -v s="${section}" -v k="${key}" '
        $0 ~ "^[[:space:]]*\\["s"\\]"     { in_s = 1; next }
        $0 ~ "^[[:space:]]*\\[[a-zA-Z]"   { in_s = 0 }
        in_s && $1 ~ "^[[:space:]]*"k"[[:space:]]*$" {
            line = $0
            sub(/^[^=]*=[[:space:]]*/, "", line)
            if (line ~ /^"/) {
                sub(/^"/, "", line)
                sub(/".*$/, "", line)
            } else {
                sub(/#.*$/, "", line)
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
            }
            print line
            exit
        }
    ' "${TOML}"
}

MODEL_NAME="$(toml_section_get model name)"
HF_REPO="$(toml_section_get model hf_repo)"
WEIGHTS_DIR="$(toml_section_get model weights_dir)"
PARAMETERS_B="$(toml_section_get model parameters_b)"

# Strict validation — every value flows into the PBS job body and a remote
# shell, so reject anything that isn't a benign identifier / path / HF repo.
_validate() {
    local name="$1" value="$2" pattern="$3"
    [ -n "${value}" ] || { echo "ERROR: TOML ${name} is empty"; exit 1; }
    [[ "${value}" =~ ${pattern} ]] || { echo "ERROR: TOML ${name}='${value}' fails ${pattern}"; exit 1; }
}
_validate "model.name"        "${MODEL_NAME}"  '^[A-Za-z0-9._-]+$'
_validate "model.hf_repo"     "${HF_REPO}"     '^[A-Za-z0-9._/-]+$'
_validate "model.weights_dir" "${WEIGHTS_DIR}" '^/[A-Za-z0-9._/-]+$'

echo "=== staging plan ==="
echo "  model           : ${MODEL_NAME} (${PARAMETERS_B}B)"
echo "  hf_repo         : ${HF_REPO}"
echo "  weights_dir     : ${WEIGHTS_DIR}"
echo ""

# Idempotent check — refuse to clobber an existing populated dir
if [ -d "${WEIGHTS_DIR}" ] && [ "$(find "${WEIGHTS_DIR}" -maxdepth 2 -name '*.safetensors' -o -name '*.bin' 2>/dev/null | head -1)" ]; then
    echo "Weights already present in ${WEIGHTS_DIR}:"
    du -sh "${WEIGHTS_DIR}"
    echo "Delete the directory to re-download, or set FORCE=1 to overwrite."
    [ "${FORCE:-0}" = "1" ] || exit 0
fi

# MODEL_STORE is NOT mounted on the head node (compute/datamover only).
# The PBS job body does its own mkdir on the datamover, so a local mkdir
# failure here is expected and harmless for shared storage targets.
mkdir -p "${WEIGHTS_DIR}" 2>/dev/null || true

# ============================ Optional: direct download =====================
# Set STAGE_DIRECT=1 to skip the queue entirely and download on the current
# node (head). Useful when the DATAMOVER_QUEUE queue / dm1 is broken.
if [ "${STAGE_DIRECT:-0}" = "1" ]; then
    LOG_DIR="$(cd "$(dirname "${TOML}")/.." && pwd)/logs"
    mkdir -p "${LOG_DIR}"
    LOG_FILE="${LOG_DIR}/stage_${MODEL_NAME//./_}_direct_$(date +%Y%m%d_%H%M%S).log"
    cat <<NOTE
=== STAGE_DIRECT=1 — bypassing PBS, downloading on $(hostname) ===
  log: ${LOG_FILE}
  watch: tail -f ${LOG_FILE}
NOTE
    nohup bash -c "
        set -euo pipefail
        source /etc/profile.d/modules.sh 2>/dev/null || true
        module load python/3.12.13 2>/dev/null || true
        export PYTHONUSERBASE=/SHARED_STORAGE/.local
        export PATH=\$PYTHONUSERBASE/bin:\$PATH
        export HF_HUB_ENABLE_HF_TRANSFER=1
        export HF_HOME=${WEIGHTS_DIR}/.hf-cache
        mkdir -p ${WEIGHTS_DIR} \$HF_HOME
        python3 -m pip install --user --upgrade --quiet 'huggingface_hub[hf_transfer]'
        huggingface-cli download '${HF_REPO}' --local-dir '${WEIGHTS_DIR}' --max-workers 8 --resume-download
        echo '==== STAGE PASSED ===='
        du -sh '${WEIGHTS_DIR}'
    " > "${LOG_FILE}" 2>&1 &
    BG_PID=$!
    echo "Background PID: ${BG_PID}"
    echo "Disown so logout doesn't kill it:"
    echo "  disown ${BG_PID}    # run this in your current shell"
    exit 0
fi

# Build the PBS script as a tempfile
JOB_NAME="stage_${MODEL_NAME//./_}"
LOG_DIR="$(dirname "${TOML}")/../logs"
mkdir -p "${LOG_DIR}"
PBS_TMP="${LOG_DIR}/${JOB_NAME}_$(date +%Y%m%d_%H%M%S).pbs"

# PBS script body is a QUOTED heredoc so nothing expands at write-time.
# TOML-derived values reach the job via `qsub -v MODEL_NAME=...,HF_REPO=...,WEIGHTS_DIR=...`
# below. qsub handles its own arg escaping; the job body uses the env vars.
cat > "${PBS_TMP}" << 'EOF'
#!/bin/bash
#PBS -j oe

set -euo pipefail

# dm1 has a broken passwd entry — don't trust $HOME or PBS_O_WORKDIR here.
# Land somewhere known-good first; the actual download uses absolute paths.
cd "/SHARED_STORAGE" 2>/dev/null \
    || cd /tmp \
    || cd /

# Modules — dm1 datamover does NOT have environment-modules installed.
# Gracefully fall through to system python3 (3.9.x is fine for hf-cli).
if source /etc/profile.d/modules.sh 2>/dev/null && command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load python/3.12.13 2>/dev/null \
        || echo "WARN: python/3.12.13 module not loaded — using system python3"
else
    echo "WARN: environment-modules not available on $(hostname) — using system python3"
fi
python3 --version

echo "=== ${MODEL_NAME} weights stage ==="
echo "JOBID    : ${PBS_JOBID}"
echo "NODE     : $(hostname)"
echo "DATE     : $(date)"
echo "HF_REPO  : ${HF_REPO}"
echo "DEST     : ${WEIGHTS_DIR}"
echo ""

# Use a dedicated venv on /SHARED_STORAGE — avoids:
#  - touching ~/.local (sometimes has stale partial installs from older runs)
#  - the dot-vs-underscore $HOME confusion
#  - the deprecated 'huggingface_hub[hf_transfer]' extra (now a separate pkg)
VENV_DIR="/SHARED_STORAGE/.venvs/hf-tools"
if [ ! -x "${VENV_DIR}/bin/huggingface-cli" ]; then
    echo "creating venv ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade --quiet pip
    # Try with binary-only hf_transfer (needs Rust to build from source);
    # fall back to plain huggingface_hub if the binary wheel isn't available
    if ! "${VENV_DIR}/bin/pip" install --upgrade --quiet --only-binary=:all: \
            huggingface_hub hf_transfer; then
        echo "WARN: hf_transfer wheel unavailable — falling back to standard hub download"
        "${VENV_DIR}/bin/pip" install --upgrade --quiet huggingface_hub
        HF_FALLBACK=1
    fi
fi
export PATH="${VENV_DIR}/bin:${PATH}"
export HF_HOME="${WEIGHTS_DIR}/.hf-cache"
[ -n "${HF_FALLBACK:-}" ] || export HF_HUB_ENABLE_HF_TRANSFER=1

mkdir -p "${WEIGHTS_DIR}" "${HF_HOME}"

echo "Downloading ${HF_REPO} → ${WEIGHTS_DIR} ..."
# huggingface_hub 1.x renamed `huggingface-cli` → `hf`. The download is
# resumable by default in this version; --resume-download is no longer a flag.
hf download "${HF_REPO}" \
    --local-dir "${WEIGHTS_DIR}" \
    --max-workers 8 \
    || { echo "ERROR: hf download failed"; exit 1; }

echo ""
echo "=== download complete ==="
du -sh "${WEIGHTS_DIR}"
echo ""
echo "Top-level files:"
ls -lh "${WEIGHTS_DIR}" | head -20
echo ""
echo "Safetensors count: $(find "${WEIGHTS_DIR}" -name '*.safetensors' | wc -l)"
echo "==== STAGE PASSED ===="
EOF

echo "Submitting PBS job: ${PBS_TMP}"
# DATAMOVER_QUEUE queue has tight per-job CPU/mem caps. Start small and let the
# user tune up after seeing what qstat -Qf DATAMOVER_QUEUE allows.
STAGE_NCPUS="${STAGE_NCPUS:-2}"
STAGE_MEM="${STAGE_MEM:-8gb}"
STAGE_WALL="${STAGE_WALL:-12:00:00}"

# Use the dir-trailing-slash form of -o so PBS appends <JOBNAME>.o<JOBID>
# automatically.
#
# We do NOT pass -W init_work_dir=... here because not all PBS Pro versions
# accept that attribute (causes qsub Error 15002). Instead, the script body
# above does a fallback chdir to /SHARED_STORAGE or /tmp — but PBS's pre-exec
# chdir to $HOME runs first and can still fail if CLUSTER_USER's home is not
# resolvable on the dm1 datamover (the underscore-vs-dot bug). If the new
# job exits 28 with "can't chdir" again, run with STAGE_DIRECT=1 to download
# on the head node instead.
JOBID=$(qsub \
    -N "${JOB_NAME}" \
    -P PBS_PROJECT_ADMIN \
    -q DATAMOVER_QUEUE \
    -l "select=1:ncpus=${STAGE_NCPUS}:mem=${STAGE_MEM}" \
    -l "walltime=${STAGE_WALL}" \
    -o "${LOG_DIR}/" \
    -v "MODEL_NAME=${MODEL_NAME},HF_REPO=${HF_REPO},WEIGHTS_DIR=${WEIGHTS_DIR}" \
    "${PBS_TMP}")
echo ""
echo "JOBID: ${JOBID}"
echo ""
echo "Watch progress:"
echo "  qstat -f ${JOBID}"
echo "  tail -f ${LOG_DIR}/${JOB_NAME}.o${JOBID%%.*}"
echo ""
echo "When complete, verify with:"
echo "  ls -lh ${WEIGHTS_DIR}"
echo "  du -sh ${WEIGHTS_DIR}"
