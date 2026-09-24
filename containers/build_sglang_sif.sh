#!/bin/bash
###############################################################################
# build_sglang_sif.sh — Pull the official SGLang Docker image into an
#                       Apptainer SIF, mirroring build_vllm_sif.sh layout.
#
# Produces a reusable SGLang container with the OpenAI-compatible launch_server
# entrypoint:
#   apptainer exec --nv sglang.sif python3 -m sglang.launch_server ...
#
# Usage:
#   bash build_sglang_sif.sh home   — install to /SHARED_STORAGE/.../applications  (default)
#   bash build_sglang_sif.sh prod   — install to /usr/local/                     (requires sudo)
#
# Set SGLANG_VERSION env var to override (default: v0.5.14-cu130).
#
# Why this pinned version:
#   - v0.5.11 added GLM-5.1 / glm_moe_dsa
#   - v0.5.14 (2026-06-26) is the first version where GLM-5.2 is explicitly
#     called out in the cookbook recipe at docs.sglang.io/cookbook/.../GLM-5.2
#   - Tag suffix `-cu130` matches our H200 driver (CUDA 13)
#
# References:
#   - https://hub.docker.com/r/lmsysorg/sglang/tags
#   - https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.2
###############################################################################
set -euo pipefail

BUILD_TARGET="${1:-home}"

case "${BUILD_TARGET}" in
    home)
        APP_BASE="${APP_BASE:-/SHARED_STORAGE/applications}"
        MODULEFILE_DIR="${APP_BASE}/modulefiles/sglang"
        ;;
    prod)
        APP_BASE="/usr/local"
        MODULEFILE_DIR="/usr/local/modules-5.6.1/modulefiles/sglang"
        ;;
    *)
        echo "Usage: $0 [home|prod]"
        exit 1
        ;;
esac

SGLANG_VERSION="${SGLANG_VERSION:-v0.5.14-cu130}"
SGLANG_IMAGE="docker://lmsysorg/sglang:${SGLANG_VERSION}"

CONTAINER_DIR="${APP_BASE}/containers"
SOFTWARE_DIR="${APP_BASE}/software"
SIF_PATH="${CONTAINER_DIR}/sglang-${SGLANG_VERSION}.sif"
SIF_LINK="${CONTAINER_DIR}/sglang.sif"
CONFIG_LOG="${SOFTWARE_DIR}/sglang_${SGLANG_VERSION}_config.log.bak"

export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${SOFTWARE_DIR}/apptainer-cache}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${SOFTWARE_DIR}/apptainer-tmp}"

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $*"; }
die() { echo "[$(timestamp)] ERROR: $*" >&2; exit 1; }

log "=== SGLang ${SGLANG_VERSION} SIF build (${BUILD_TARGET}) ==="
log "Target: ${APP_BASE}"
log "User:   $(whoami) | Host: $(hostname)"
log "Image:  ${SGLANG_IMAGE}"

if [ "${BUILD_TARGET}" = "prod" ] && [ "$(id -u)" -ne 0 ]; then
    die "Production build requires root — run with sudo"
fi

source /etc/profile.d/modules.sh 2>/dev/null || true
module load apptainer/1.4.1 squashfuse/0.5.2 2>/dev/null \
    || log "WARN: 'module load apptainer/1.4.1 squashfuse/0.5.2' failed — falling back to PATH"

command -v apptainer >/dev/null 2>&1 || die "apptainer not found"
log "Apptainer: $(apptainer --version)"

mkdir -p "${CONTAINER_DIR}" "${SOFTWARE_DIR}" "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

if [ -f "${SIF_PATH}" ]; then
    log "SIF already at ${SIF_PATH} ($(du -h "${SIF_PATH}" | cut -f1)) — skipping pull"
else
    log "Pulling ${SGLANG_IMAGE} → ${SIF_PATH}"
    log "  (first pull is ~15-25 GB; subsequent reuse APPTAINER_CACHEDIR)"
    apptainer pull --force "${SIF_PATH}" "${SGLANG_IMAGE}" \
        2>&1 | tee "${SOFTWARE_DIR}/sglang_${SGLANG_VERSION}_pull.log"
    [ -f "${SIF_PATH}" ] || die "pull failed — see pull.log"
    log "Pulled: $(du -h "${SIF_PATH}" | cut -f1)"
fi

ln -sfn "${SIF_PATH##*/}" "${SIF_LINK}"
log "Symlink: ${SIF_LINK} -> ${SIF_PATH##*/}"

log "Verifying container — python + sglang import:"
apptainer exec "${SIF_PATH}" python3 -c "import sglang; print('sglang', sglang.__version__)" \
    2>&1 | tee -a "${SOFTWARE_DIR}/sglang_${SGLANG_VERSION}_pull.log" \
    || log "WARN: sglang import inside container failed (may still work on GPU)"

apptainer exec "${SIF_PATH}" python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    2>&1 | tee -a "${SOFTWARE_DIR}/sglang_${SGLANG_VERSION}_pull.log" \
    || log "WARN: torch probe inside container failed"

cat > "${CONFIG_LOG}" << EOF
# SGLang ${SGLANG_VERSION} SIF build
# Generated: $(date)
# Host: $(hostname)
# User: $(whoami)

BUILD_TARGET=${BUILD_TARGET}
APP_BASE=${APP_BASE}
SIF_PATH=${SIF_PATH}
SIF_LINK=${SIF_LINK}
SGLANG_VERSION=${SGLANG_VERSION}
SGLANG_IMAGE=${SGLANG_IMAGE}
APPTAINER_VERSION=$(apptainer --version)
APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR}
SIZE=$(du -h "${SIF_PATH}" | cut -f1)
SHA256=$(sha256sum "${SIF_PATH}" | cut -d' ' -f1)
EOF
log "Config log: ${CONFIG_LOG}"

if [ -e "${MODULEFILE_DIR}" ] && [ ! -d "${MODULEFILE_DIR}" ]; then
    log "WARN: ${MODULEFILE_DIR} exists but is not a directory. Skipping modulefile."
else
    mkdir -p "${MODULEFILE_DIR}"
    cat > "${MODULEFILE_DIR}/${SGLANG_VERSION}" << EOF
#%Module1.0
proc ModulesHelp { } {
    puts stderr "\tSGLang ${SGLANG_VERSION} — Apptainer SIF wrapping lmsysorg/sglang"
    puts stderr "\n\tUse via:"
    puts stderr "\t  apptainer exec --nv \$SGLANG_SIF python3 -m sglang.launch_server \\\\"
    puts stderr "\t      --model-path <path> --tp 8 --port \$PORT"
}
module-whatis "SGLang ${SGLANG_VERSION} — Apptainer SIF (lmsysorg/sglang)"

conflict sglang

set     version   ${SGLANG_VERSION}
set     sif       ${SIF_PATH}

setenv          SGLANG_SIF      \${sif}
setenv          SGLANG_VERSION  \${version}
EOF
    log "Modulefile: ${MODULEFILE_DIR}/${SGLANG_VERSION}"
fi

log ""
log "=== SGLang ${SGLANG_VERSION} SIF ready (${BUILD_TARGET}) ==="
log "  SIF        : ${SIF_PATH}"
log "  Symlink    : ${SIF_LINK}"
log "  Modulefile : ${MODULEFILE_DIR}/${SGLANG_VERSION}"
log "  Config log : ${CONFIG_LOG}"
