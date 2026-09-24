#!/bin/bash
# ComfyUI bootstrap script — runs inside the Apptainer container.
# Uses pytorch/pytorch base image which has Python 3 + PyTorch + CUDA pre-installed.
# On first boot: clones ComfyUI + installs deps to SHARED_CACHE (persistent).
# On subsequent boots: skips install, just launches ComfyUI.

set -ex

CACHE_ROOT="${USER_CACHE_ROOT:-/tmp/comfyui-cache}"
COMFYUI_INSTALL="${CACHE_ROOT}/ComfyUI"
COMFYUI_PORT="${COMFYUI_PORT:-8188}"

mkdir -p "${CACHE_ROOT}"

if [ ! -f "${COMFYUI_INSTALL}/main.py" ]; then
    echo "[comfyui-bootstrap] First boot — installing ComfyUI to ${COMFYUI_INSTALL}"

    # Python + pip already available from base image.
    # Install ComfyUI requirements to the venv.
    # Use --target to install to shared storage cache (persistent, no root needed).
    PIP_TARGET="${CACHE_ROOT}/site-packages"
    mkdir -p "${PIP_TARGET}"
    export PYTHONPATH="${PIP_TARGET}:${PYTHONPATH:-}"

    # Clone ComfyUI — use tarball download since git may not be available
    if command -v git >/dev/null 2>&1; then
        git clone https://github.com/comfyanonymous/ComfyUI.git "${COMFYUI_INSTALL}"
    else
        echo "[comfyui-bootstrap] git not found, downloading tarball"
        pip3 install --no-cache-dir --target="${PIP_TARGET}" wget
        python3 -c "
import urllib.request, tarfile, io
url = 'https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz'
print('Downloading ComfyUI...')
urllib.request.urlretrieve(url, '/tmp/comfyui.tar.gz')
import tarfile
with tarfile.open('/tmp/comfyui.tar.gz') as t:
    t.extractall('${CACHE_ROOT}')
import os
os.rename('${CACHE_ROOT}/ComfyUI-master', '${COMFYUI_INSTALL}')
print('ComfyUI downloaded')
"
    fi
    cd "${COMFYUI_INSTALL}"

    # Install ComfyUI requirements (torch already in base image)
    pip3 install --no-cache-dir --target="${PIP_TARGET}" -r requirements.txt

    # Install additional deps
    pip3 install --no-cache-dir --target="${PIP_TARGET}" \
        diffusers accelerate safetensors sentencepiece einops \
        imageio imageio-ffmpeg opencv-python-headless huggingface_hub

    # Clone ComfyUI Manager (skip if git not available)
    cd custom_nodes
    if command -v git >/dev/null 2>&1; then
        git clone https://github.com/ltdrdata/ComfyUI-Manager.git
    else
        echo "[comfyui-bootstrap] Skipping ComfyUI-Manager (git not available)"
    fi

    echo "[comfyui-bootstrap] Install complete"
else
    echo "[comfyui-bootstrap] ComfyUI already installed at ${COMFYUI_INSTALL}"
fi

# Set PYTHONPATH to include our installed packages
export PYTHONPATH="${CACHE_ROOT}/site-packages:${PYTHONPATH:-}"

# Launch ComfyUI
cd "${COMFYUI_INSTALL}"
exec python3 main.py \
    --listen 0.0.0.0 \
    --port "${COMFYUI_PORT}" \
    --gpu-only \
    --preview-method none
