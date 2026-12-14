#!/bin/bash
#SBATCH --job-name=ppg_chronos2
#SBATCH --account=sheju99p
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --output=ppg_chronos2_%j.log

# ==============================================================================
# Priority 1a: Amazon Chronos-2 (amazon/chronos-2, 120M)
#
# Submit from Diabetes `code/` root (or `experiments/ts_encoders/slurm/`):
#   sbatch experiments/ts_encoders/slurm/slurm_chronos2.sh
#   sbatch experiments/ts_encoders/slurm/slurm_chronos2.sh 0   # skip VitalDB 5x5 CV (OOD only)
# ==============================================================================

set -eo pipefail
RUN_VITALDB_CV="${1:-1}"

if [ -f "./experiments/ts_encoders/slurm/_run_encoder_suite.sh" ]; then
    REPO_ROOT="$(pwd)"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/experiments/ts_encoders/slurm/_run_encoder_suite.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/../../../experiments/ts_encoders/slurm/_run_encoder_suite.sh" ]; then
    REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}/../../.." && pwd)"
else
    REPO_ROOT="$(cd ../../.. && pwd)"
fi

bash "${REPO_ROOT}/experiments/ts_encoders/slurm/_run_encoder_suite.sh" "chronos2" "${RUN_VITALDB_CV}"
