#!/bin/bash
# ==============================================================================
# Optional Login-Node Asset Pre-Fetcher (run ONCE on Aoraki login node if GPU
# compute nodes have restricted outbound internet or slow downloads).
#
# Usage (from Diabetes `code/` root):
#   bash experiments/ts_encoders/slurm/prepare_assets.sh
# ==============================================================================

set -eo pipefail

REPO_ROOT="$(pwd)"
if [ ! -f "${REPO_ROOT}/experiments/ts_encoders/extract_embeddings.py" ]; then
    echo "ERROR: Please run this script from the Diabetes code/ root directory."
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-/home/sheju99p/.conda/envs/dl/bin/python}"
export HF_HOME="${HF_HOME:-/projects/sciences/computing/sheju99p/.cache/huggingface}"

CACHE_DIR="${REPO_ROOT}/experiments/ts_encoders/cache"
mkdir -p "${CACHE_DIR}/weights"

echo ">>> [1/5] Ensuring Python packages (chronos-forecasting, mantis-tsfm, einops, momentfm)..."
"${PYTHON_BIN}" -c "from chronos import Chronos2Pipeline" 2>/dev/null || \
    "${PYTHON_BIN}" -m pip install --no-deps "chronos-forecasting>=3.0.0"
"${PYTHON_BIN}" -c "import einops" 2>/dev/null || \
    "${PYTHON_BIN}" -m pip install --no-deps einops
"${PYTHON_BIN}" -c "from mantis.architecture import MantisV2" 2>/dev/null || \
    "${PYTHON_BIN}" -m pip install --no-deps "mantis-tsfm>=1.1.0"
"${PYTHON_BIN}" -c "import momentfm" 2>/dev/null || \
    "${PYTHON_BIN}" -m pip install --no-deps momentfm

echo ">>> [2/5] Cloning Pulse-PPG & downloading Zenodo weights..."
PULSEPPG_REPO="${CACHE_DIR}/pulseppg_repo"
if [ ! -d "${PULSEPPG_REPO}" ]; then
    git clone --depth 1 https://github.com/maxxu05/pulseppg.git "${PULSEPPG_REPO}"
fi
if ! find "${PULSEPPG_REPO}" -name "checkpoint_best.pkl" 2>/dev/null | grep -qv -i motif; then
    curl -fL "https://zenodo.org/records/17345536/files/pulseppg_model_weights.zip?download=1" \
        -o "${CACHE_DIR}/pulseppg_model_weights.zip"
    unzip -o -q "${CACHE_DIR}/pulseppg_model_weights.zip" -d "${PULSEPPG_REPO}"
    rm -f "${CACHE_DIR}/pulseppg_model_weights.zip"
fi

echo ">>> [3/5] Cloning AnyPPG (includes bundled 16MB anyppg_ckpt.pth)..."
ANYPPG_REPO="${CACHE_DIR}/anyppg_repo"
if [ ! -d "${ANYPPG_REPO}" ]; then
    git clone --depth 1 https://github.com/PKUDigitalHealth/AnyPPG.git "${ANYPPG_REPO}"
fi

echo ">>> [4/5] Ensuring PaPaGei-S repo & Zenodo weights..."
PAPAGEI_REPO="${CACHE_DIR}/papagei_repo"
if [ ! -d "${PAPAGEI_REPO}" ]; then
    git clone --depth 1 https://github.com/Nokia-Bell-Labs/papagei-foundation-model.git "${PAPAGEI_REPO}"
fi
if [ ! -f "${CACHE_DIR}/weights/papagei_s.pt" ]; then
    curl -fL "https://zenodo.org/records/13983110/files/papagei_s.pt?download=1" \
        -o "${CACHE_DIR}/weights/papagei_s.pt"
fi

echo ">>> [5/5] Pre-caching HuggingFace snapshots into ${HF_HOME}..."
"${PYTHON_BIN}" - <<'PY'
from huggingface_hub import snapshot_download
for repo_id in (
    "amazon/chronos-2",
    "paris-noah/MantisV2",
    "paris-noah/Mantis-8M",
    "AutonLab/MOMENT-1-small",
):
    path = snapshot_download(repo_id=repo_id)
    print(f"  Cached {repo_id} -> {path}")
PY

echo ">>> All assets ready! Recommended Slurm submissions:"
echo "  sbatch experiments/ts_encoders/slurm/slurm_full_benchmark.sh"
echo "  sbatch experiments/ts_encoders/slurm/slurm_scale_pooling_ablation.sh   # optional parallel ablation"
