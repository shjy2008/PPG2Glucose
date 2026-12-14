#!/bin/bash
#SBATCH --job-name=ppg_overnight
#SBATCH --account=sheju99p
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32GB
#SBATCH --time=08:00:00
#SBATCH --output=ppg_overnight_%j.log

# ==============================================================================
# Full Overnight Pure-Regression Suite (PPG -> Blood Glucose mmol/L)
#
# Phase 1: Extract & probe ALL priority + comparison foundation models
#          (auto-skips any already-cached .npz and .json files!):
#          chronos2, mantisv2, mantis, pulseppg, anyppg, papagei, moment
#          (+ chronos3, timesfm3, timestral if not already cached on cluster)
# Phase 2: Backbone-agnostic PhysioResGate v3 sweep across ALL cached single
#          encoders + top Dual combinations (6-pair OOD vs 3 offline UDA +
#          all 3 cohorts 5x5 LSPO + IPS->MUST few-shot intercept calibration).
#
# Expected runtime: ~2.5 - 3.5 hours (8h limit gives >2x safety margin).
#
# Submit from Diabetes `code/` root:
#   sbatch experiments/ts_encoders/slurm/slurm_overnight.sh
# ==============================================================================

set -eo pipefail

ENCODERS="${1:-chronos2 mantisv2 mantis pulseppg anyppg papagei moment}"
RUN_VITALDB_CV="${2:-1}"

if [ -f "./experiments/ts_encoders/slurm/_run_encoder_suite.sh" ]; then
    REPO_ROOT="$(pwd)"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/experiments/ts_encoders/slurm/_run_encoder_suite.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/../../../experiments/ts_encoders/slurm/_run_encoder_suite.sh" ]; then
    REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}/../../.." && pwd)"
else
    REPO_ROOT="$(cd ../../.. && pwd)"
fi
cd "${REPO_ROOT}"

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "/home/sheju99p/.conda/envs/dl/bin/python" ]; then
        PYTHON_BIN="/home/sheju99p/.conda/envs/dl/bin/python"
    else
        PYTHON_BIN="$(which python)"
    fi
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

echo "==================== OVERNIGHT PHASE 1: EXTRACT + REGRESSION PROBES ===================="
bash "${REPO_ROOT}/experiments/ts_encoders/slurm/_run_encoder_suite.sh" "${ENCODERS}" "${RUN_VITALDB_CV}"

echo ""
echo "==================== OVERNIGHT PHASE 2: PHYSIORESGATE V3 BACKBONE SWEEP ===================="
"${PYTHON_BIN}" -u experiments/proposed/run_backbone_sweep.py \
    --save-json results/overnight_backbone_sweep.json

echo ""
echo "========== ALL OVERNIGHT REGRESSION EXPERIMENTS COMPLETED =========="
date
