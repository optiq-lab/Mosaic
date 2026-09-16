#!/usr/bin/env bash
#
#   conda create -yn mosaic python=3.10
#   conda activate mosaic
#   conda install -y -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8
#   bash install.sh
#
# nvcc is installed into the conda env: the extension is compiled by nvcc and
# linked against torch's CUDA runtime, so the toolkit's major version has to
# match torch's.
set -euo pipefail


if [ -n "${TORCH_CUDA_ARCH_LIST:-}" ] && grep -qF "TORCH_CUDA_ARCH_LIST=\"${TORCH_CUDA_ARCH_LIST}\"" \
        "${CONDA_PREFIX:-/nonexistent}"/etc/conda/activate.d/*.sh 2>/dev/null; then
    echo "[install] ignoring cuda-nvcc's default TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
    unset TORCH_CUDA_ARCH_LIST
fi

if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
        | tr -d ' ' | grep -E '^[0-9]+\.[0-9]+$' | sort -u | paste -sd';' || true)"
    if [ -z "${TORCH_CUDA_ARCH_LIST}" ]; then
        echo "ERROR: no GPU detected — set the target architecture explicitly:" >&2
        echo "    TORCH_CUDA_ARCH_LIST=8.0 bash install.sh" >&2
        exit 1
    fi
    echo "[install] TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} (from nvidia-smi)"
    export TORCH_CUDA_ARCH_LIST
else
    echo "[install] TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} (from the environment)"
fi



export CUDA_HOME="${CUDA_HOME:-${CONDA_PREFIX:-}}"
if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
    echo "ERROR: no nvcc at ${CUDA_HOME}/bin/nvcc" >&2
    echo "Activate the env, then install the toolkit into it:" >&2
    echo "    conda activate mosaic" >&2
    echo "    conda install -y -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8" >&2
    exit 1
fi

check_cuda_match() {
    local torch_cuda nvcc_cuda
    torch_cuda="$(python -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null || true)"
    nvcc_cuda="$("${CUDA_HOME}/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' | head -1)"
    echo "[install] nvcc ${nvcc_cuda} (${CUDA_HOME}), torch CUDA ${torch_cuda:-unknown}"

    [ -n "${torch_cuda}" ] || return 0   # no torch on a fresh env

    if [ "${torch_cuda%%.*}" != "${nvcc_cuda%%.*}" ]; then
        echo "ERROR: CUDA major version mismatch — torch is ${torch_cuda}, nvcc is ${nvcc_cuda}." >&2
        echo "Set CUDA_HOME to a ${torch_cuda%%.*}.x toolkit and re-run." >&2
        exit 1
    fi
    if [ "${torch_cuda}" != "${nvcc_cuda}" ]; then
        echo "[install] note: nvcc ${nvcc_cuda} != torch ${torch_cuda} (minor; continuing)" >&2
    fi
}


check_cuda_match
pip install --no-build-isolation -r requirements.txt

check_cuda_match
pip install -e . --no-build-isolation


echo "[install] running the attention correctness test"
python -m unittest mosaic.attention.test_attention -v
