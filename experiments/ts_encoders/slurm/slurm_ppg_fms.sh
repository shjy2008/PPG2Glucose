#!/bin/bash
#SBATCH --job-name=ppg_fms
#SBATCH --account=sheju99p
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32GB
#SBATCH --time=03:00:00
#SBATCH --output=ppg_fms_%j.log

# ==============================================================================
# Priority 2: Next-Gen PPG-Specific Foundation Models (2025-2026)
#   - Pulse-PPG (IMWUT 2025, field smartwatch PPG, 50 Hz, 0% VitalDB overlap!)
#   - AnyPPG    (KDD 2026 Oral, ECG-guided >100k hrs, 125 Hz, #1 on PPG-Bench)
#
# Submit from Diabetes `code/` root (or `experiments/ts_encoders/slurm/`):
#   sbatch experiments/ts_encoders/slurm/slurm_ppg_fms.sh
#   sbatch experiments/ts_encoders/slurm/slurm_ppg_fms.sh "pulseppg" 1
#   sbatch experiments/ts_encoders/slurm/slurm_ppg_fms.sh "anyppg" 1
# ==============================================================================

set -eo pipefail
ENCODERS="${1:-pulseppg anyppg}"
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

bash "${REPO_ROOT}/experiments/ts_encoders/slurm/_run_encoder_suite.sh" "${ENCODERS}" "${RUN_VITALDB_CV}"
