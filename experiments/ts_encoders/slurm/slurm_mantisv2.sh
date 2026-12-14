#!/bin/bash
#SBATCH --job-name=ppg_mantisv2
#SBATCH --account=sheju99p
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --output=ppg_mantisv2_%j.log

# ==============================================================================
# Priority 1b: MantisV2 (paris-noah/MantisV2, 4.2M, synthetic-pretrained,
#              non-forecasting classification/representation TSFM; layer 2 + combined)
#
# Submit from Diabetes `code/` root (or `experiments/ts_encoders/slurm/`):
#   sbatch experiments/ts_encoders/slurm/slurm_mantisv2.sh
#   sbatch experiments/ts_encoders/slurm/slurm_mantisv2.sh "mantisv2 mantis" 1
# ==============================================================================

set -eo pipefail
ENCODERS="${1:-mantisv2}"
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
