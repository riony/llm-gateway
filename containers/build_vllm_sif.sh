#!/bin/bash
###############################################################################
# build_vllm_sif.sh — Pull the official vLLM Docker image into an Apptainer SIF
#
# Produces a reusable vLLM container with the OpenAI-compatible API server
# entrypoint:
#   apptainer exec --nv vllm.sif python3 -m vllm.entrypoints.openai.api_server ...
#
# Usage:
#   bash build_vllm_sif.sh home   — install to ~/applications/containers/  (default)
#   bash build_vllm_sif.sh prod   — install to /usr/local/containers/      (requires sudo)
#
# Set VLLM_VERSION env var to override (default: latest stable).
#
# Outputs:
#   <BASE>/containers/vllm-<VLLM_VERSION>.sif
#   <BASE>/containers/vllm.sif                  (symlink to current)
#   <BASE>/software/vllm_<VLLM_VERSION>_config.log.bak
#   <MODULES>/modulefiles/vllm/<VLLM_VERSION>   — `module load vllm/...`
#
# Modulefile exports VLLM_SIF for downstream consumers (worker.pbs reads it).
#
# References:
#   - https://hub.docker.com/r/vllm/vllm-openai
#   - https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
###############################################################################
set -euo pipefail

BUILD_TARGET="${1:-home}"

case "${BUILD_TARGET}" in
    home)
        # Containers live on /SHARED_STORAGE (5 TB) per hpc_env.sh convention —
        # home is only 1 TB and the SIF + apptainer cache together can be 20+ GB.
        APP_BASE="${APP_BASE:-/SHARED_STORAGE/applications}"
        MODULEFILE_DIR="${APP_BASE}/modulefiles/vllm"
        ;;
    prod)
        APP_BASE="/usr/local"
        MODULEFILE_DIR="/usr/local/modules-5.6.1/modulefiles/vllm"
        ;;
    *)
        echo "Usage: $0 [home|prod]"
        echo "  home  — build to /SHARED_STORAGE/\$USER/applications/  (5TB quota)"
        echo "  prod  — build to /usr/local/                                    (requires sudo)"
        echo
        echo "Override APP_BASE env var to use a different root for the 'home' target."
        exit 1
        ;;
esac

# ========================== Configuration ====================================
# Pinned vLLM release.
#   v0.23.0 (2026-06-15) is the OFFICIAL baseline named by the vLLM GLM-5.2
#   recipe. Load-bearing kernels for GLM-5.2 land in this window:
#     - PR #46385: Kernel: GLM5 Router GEMM (merged Jun 24)
#     - PR #46189: FLASH_ATTN_MLA_SPARSE backend (Hopper sparse MLA)
#     - PR #46452: Doc: fix missing GLM-5.x in supported models
#   v0.22.1 release notes do not mention GLM-5.x — a 2-node 8×H200 BF16
#   deploy on 0.22.1 will either refuse to load or fall back to a slow path.
# Bump with care; verify against any future model architectures we add.
VLLM_VERSION="${VLLM_VERSION:-v0.23.0}"
VLLM_IMAGE="docker://vllm/vllm-openai:${VLLM_VERSION}"

CONTAINER_DIR="${APP_BASE}/containers"
SOFTWARE_DIR="${APP_BASE}/software"
SIF_PATH="${CONTAINER_DIR}/vllm-${VLLM_VERSION}.sif"
SIF_LINK="${CONTAINER_DIR}/vllm.sif"
CONFIG_LOG="${SOFTWARE_DIR}/vllm_${VLLM_VERSION}_config.log.bak"

# Apptainer cache on shared storage so re-pulls of the same image don't blow away
# the local NVMe (also lets prod/home share the layer cache).
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${SOFTWARE_DIR}/apptainer-cache}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${SOFTWARE_DIR}/apptainer-tmp}"

# ========================== Helpers ==========================================
timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $*"; }
die() { echo "[$(timestamp)] ERROR: $*" >&2; exit 1; }

# ========================== Pre-flight =======================================
log "=== vLLM ${VLLM_VERSION} SIF build (${BUILD_TARGET}) ==="
log "Target: ${APP_BASE}"
log "User:   $(whoami) | Host: $(hostname)"
log "Image:  ${VLLM_IMAGE}"

if [ "${BUILD_TARGET}" = "prod" ] && [ "$(id -u)" -ne 0 ]; then
    die "Production build requires root — run with sudo"
fi

# Apptainer + squashfuse live behind modules on this cluster
source /etc/profile.d/modules.sh 2>/dev/null || true
module load apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null \
    || log "WARN: 'module load apptainer/1.4.1 squashfuse/0.5.2' failed — falling back to PATH"

command -v apptainer >/dev/null 2>&1 || die "apptainer not found (try: module avail apptainer)"
log "Apptainer: $(apptainer --version)"

mkdir -p "${CONTAINER_DIR}" "${SOFTWARE_DIR}" "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

# ========================== Build =============================================
if [ -f "${SIF_PATH}" ]; then
    log "SIF already at ${SIF_PATH} ($(du -h "${SIF_PATH}" | cut -f1)) — skipping pull"
    log "  (Delete to force re-pull)"
else
    log "Pulling ${VLLM_IMAGE} → ${SIF_PATH}"
    log "  (first pull is ~12–18 GB; subsequent pulls reuse APPTAINER_CACHEDIR)"
    apptainer pull --force "${SIF_PATH}" "${VLLM_IMAGE}" \
        2>&1 | tee "${SOFTWARE_DIR}/vllm_${VLLM_VERSION}_pull.log"
    [ -f "${SIF_PATH}" ] || die "pull failed — see pull.log"
    log "Pulled: $(du -h "${SIF_PATH}" | cut -f1)"
fi

# Refresh "current" symlink
ln -sfn "${SIF_PATH##*/}" "${SIF_LINK}"
log "Symlink: ${SIF_LINK} -> ${SIF_PATH##*/}"

# ========================== Quick container check =============================
log "Verifying container — python + vllm import:"
apptainer exec "${SIF_PATH}" python3 -c "import vllm; print('vllm', vllm.__version__)" \
    2>&1 | tee -a "${SOFTWARE_DIR}/vllm_${VLLM_VERSION}_pull.log" \
    || log "WARN: vllm import inside container failed (might still be usable on GPU)"

apptainer exec "${SIF_PATH}" python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    2>&1 | tee -a "${SOFTWARE_DIR}/vllm_${VLLM_VERSION}_pull.log" \
    || log "WARN: torch probe inside container failed"

# ========================== Audit log =========================================
cat > "${CONFIG_LOG}" << EOF
# vLLM ${VLLM_VERSION} SIF build
# Generated: $(date)
# Host: $(hostname)
# User: $(whoami)

BUILD_TARGET=${BUILD_TARGET}
APP_BASE=${APP_BASE}
SIF_PATH=${SIF_PATH}
SIF_LINK=${SIF_LINK}
VLLM_VERSION=${VLLM_VERSION}
VLLM_IMAGE=${VLLM_IMAGE}
APPTAINER_VERSION=$(apptainer --version)
APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR}
SIZE=$(du -h "${SIF_PATH}" | cut -f1)
SHA256=$(sha256sum "${SIF_PATH}" | cut -d' ' -f1)
EOF
log "Config log: ${CONFIG_LOG}"

# ========================== Modulefile ========================================
# Surface a clear error if ${MODULEFILE_DIR} exists as a non-directory.
if [ -e "${MODULEFILE_DIR}" ] && [ ! -d "${MODULEFILE_DIR}" ]; then
    log "WARN: ${MODULEFILE_DIR} exists but is not a directory. Skipping modulefile."
    log "      To enable 'module load vllm/${VLLM_VERSION}', remove or rename:"
    log "        ${MODULEFILE_DIR}"
    log "      then re-run this script. (The SIF is already built and usable via VLLM_SIF.)"
else
    mkdir -p "${MODULEFILE_DIR}"
    cat > "${MODULEFILE_DIR}/${VLLM_VERSION}" << EOF
#%Module1.0
proc ModulesHelp { } {
    puts stderr "\tvLLM ${VLLM_VERSION} — Apptainer SIF wrapping vllm/vllm-openai"
    puts stderr "\n\tUse via:"
    puts stderr "\t  apptainer exec --nv \$VLLM_SIF python3 -m vllm.entrypoints.openai.api_server \\\\"
    puts stderr "\t      --model <path> --tensor-parallel-size N --port \$PORT"
    puts stderr "\n\tSee <gateway-checkout>/pbs/smoke_vllm.pbs for a working example."
}
module-whatis "vLLM ${VLLM_VERSION} — Apptainer SIF (vllm/vllm-openai)"

conflict vllm

set     version   ${VLLM_VERSION}
set     sif       ${SIF_PATH}

setenv          VLLM_SIF      \${sif}
setenv          VLLM_VERSION  \${version}
EOF
    log "Modulefile: ${MODULEFILE_DIR}/${VLLM_VERSION}"
fi

# ========================== Summary ===========================================
log ""
log "=== vLLM ${VLLM_VERSION} SIF ready (${BUILD_TARGET}) ==="
log "  SIF        : ${SIF_PATH}"
log "  Symlink    : ${SIF_LINK}"
log "  Modulefile : ${MODULEFILE_DIR}/${VLLM_VERSION}"
log "  Config log : ${CONFIG_LOG}"
log ""
log "Next steps:"
log "  module use $(dirname "${MODULEFILE_DIR}")"
log "  module load vllm/${VLLM_VERSION}"
log "  bash <gateway-checkout>/scripts/stage_model.sh \\\\"
log "       <gateway-checkout>/models/glm-5.2.toml"
log "  qsub <gateway-checkout>/pbs/smoke_vllm.pbs"
