#!/usr/bin/env bash
# Create the non-ROS GraspNet runtime on the large data volume.
# Run this only from the actual GPU server session, not from a CPU-only shell.
set -euo pipefail

CONDA_EXE="${CONDA_EXE:-/home/kaly-guo/anaconda3/bin/conda}"
WORKSPACE_ROOT="/home/kaly-guo/CodeSpcae"
PROJECT_ROOT="${WORKSPACE_ROOT}/gello_teleop"
GRASPNET_SOURCE="${WORKSPACE_ROOT}/Elite_ros/src/GraspNet_ros"
DATA_ROOT="/media/kaly-guo/gello_data"
ENV_PREFIX="${DATA_ROOT}/envs/graspnet"
CACHE_ROOT="${DATA_ROOT}/cache/graspnet"

if [[ ! -x "${CONDA_EXE}" ]]; then
    echo "Conda executable not found: ${CONDA_EXE}" >&2
    exit 1
fi
if [[ ! -f "${GRASPNET_SOURCE}/checkpoint-rs.tar" ]]; then
    echo "Existing RealSense checkpoint not found: ${GRASPNET_SOURCE}/checkpoint-rs.tar" >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
    echo "No usable NVIDIA driver/GPU is visible; refusing to create a CUDA GraspNet runtime." >&2
    exit 1
fi
mkdir -p "${ENV_PREFIX}" "${CACHE_ROOT}/conda" "${CACHE_ROOT}/pip" \
    "${CACHE_ROOT}/tmp" "${CACHE_ROOT}/torch_extensions"
export CONDA_PKGS_DIRS="${CACHE_ROOT}/conda"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export TMPDIR="${CACHE_ROOT}/tmp"
export TORCH_EXTENSIONS_DIR="${CACHE_ROOT}/torch_extensions"
export MPLCONFIGDIR="${CACHE_ROOT}/matplotlib"
# CUDA wheels are large.  Keep partial successful downloads in the data-volume
# cache and tolerate transient CDN/proxy disconnects when this script is rerun.
export PIP_DEFAULT_TIMEOUT="600"
export PIP_RETRIES="20"
export PIP_RESUME_RETRIES="20"
export PIP_DISABLE_PIP_VERSION_CHECK="1"
PYPI_INDEX_URL="${PYPI_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    "${CONDA_EXE}" create --yes --prefix "${ENV_PREFIX}" python=3.10 pip
fi

PYTHON="${ENV_PREFIX}/bin/python"
# PyTorch wheels ship CUDA runtime libraries, but not nvcc.  Put a matching
# compiler in this dedicated environment rather than changing the system CUDA.
if [[ ! -x "${ENV_PREFIX}/bin/nvcc" ]]; then
    "${CONDA_EXE}" install --yes --prefix "${ENV_PREFIX}" -c nvidia cuda-nvcc=12.4
fi
export CUDA_HOME="${ENV_PREFIX}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
nvcc --version

# Conda has already proved more reliable than pip on this host for medium-size
# binary packages.  Install the pinned scientific stack and Torch's pure-Python
# runtime dependencies here so pip does not resolve/download an unnecessary
# latest NumPy wheel before it fetches the CUDA wheels.
"${CONDA_EXE}" install --yes --prefix "${ENV_PREFIX}" \
    numpy=1.23.5 scipy=1.14.1 \
    filelock networkx jinja2 fsspec typing_extensions

# The environment created above already includes a usable pip.  Do not upgrade
# it here: that adds an unrelated PyPI download before the model dependencies
# and makes a transient network failure needlessly block setup.

# This is the upstream GraspNet ROS project's supported CUDA 12.4 wheel set.
# Do not substitute the host's SmolVLA Torch version: the custom CUDA extensions
# must be compiled against the exact Torch ABI installed in this environment.
"${PYTHON}" -m pip install \
    --retries "${PIP_RETRIES}" --resume-retries "${PIP_RESUME_RETRIES}" \
    --timeout "${PIP_DEFAULT_TIMEOUT}" \
    torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 \
    --index-url "${PYPI_INDEX_URL}" --extra-index-url "${TORCH_INDEX_URL}"
"${PYTHON}" -m pip install --retries "${PIP_RETRIES}" \
    --resume-retries "${PIP_RESUME_RETRIES}" --timeout "${PIP_DEFAULT_TIMEOUT}" \
    --index-url "${PYPI_INDEX_URL}" -r "${GRASPNET_SOURCE}/requirements.txt"
# Keep simulation and GraspNet in one CUDA environment for the first
# perception-loop milestone.  These are runtime-only packages, not datasets.
"${PYTHON}" -m pip install --retries "${PIP_RETRIES}" \
    --resume-retries "${PIP_RESUME_RETRIES}" --timeout "${PIP_DEFAULT_TIMEOUT}" \
    --index-url "${PYPI_INDEX_URL}" mujoco==3.6.0 gymnasium==1.3.0
# Build the two required CUDA extensions into the dedicated environment.
"${PYTHON}" -m pip install --retries "${PIP_RETRIES}" \
    --resume-retries "${PIP_RESUME_RETRIES}" --timeout "${PIP_DEFAULT_TIMEOUT}" \
    --no-build-isolation "${GRASPNET_SOURCE}/pointnet2"
"${PYTHON}" -m pip install --retries "${PIP_RETRIES}" \
    --resume-retries "${PIP_RESUME_RETRIES}" --timeout "${PIP_DEFAULT_TIMEOUT}" \
    --no-build-isolation "${GRASPNET_SOURCE}/knn"

# Install only the small NMS extension.  The full graspnetAPI package pulls an
# unrelated evaluation/data/visualisation stack; candidate display is handled
# directly with the already-installed Open3D runtime instead.
"${PYTHON}" -m pip install --retries "${PIP_RETRIES}" \
    --resume-retries "${PIP_RESUME_RETRIES}" --timeout "${PIP_DEFAULT_TIMEOUT}" \
    --index-url "${PYPI_INDEX_URL}" --no-build-isolation grasp_nms==1.0.2

export PYTHONPATH="${PROJECT_ROOT}:${GRASPNET_SOURCE}/models:${GRASPNET_SOURCE}/dataset:${GRASPNET_SOURCE}/utils:${GRASPNET_SOURCE}/graspnetAPI:${PYTHONPATH:-}"
"${PYTHON}" -c "import torch, grasp_nms; assert torch.cuda.is_available(), 'CUDA disappeared after installation'; print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda); from planning.graspnet_runtime import GraspNetRuntime; GraspNetRuntime().load(); print('GraspNet checkpoint and NMS loaded in place')"

echo "GraspNet environment is ready: ${ENV_PREFIX}"
echo "All package caches and build artifacts are under: ${CACHE_ROOT}"
