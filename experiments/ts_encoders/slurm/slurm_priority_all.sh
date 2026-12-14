#!/bin/bash
#SBATCH --job-name=ppg_priority_all
#SBATCH --account=sheju99p
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=ppg_priority_all_%j.log

# ==============================================================================
# One-Shot Combined Job: ALL 4 Priority New Models
#   1. chronos2  (Amazon Chronos-2, 120M)
#   2. mantisv2  (MantisV2, 4.2M, non-forecasting TS encoder, 0% PPG overlap)
#   3. pulseppg  (Pulse-PPG, field smartwatch PPG FM, 0% VitalDB overlap)
#   4. anyppg    (AnyPPG, ECG-guided PPG FM, #1 on PPG-Bench)
#
# Tip: For faster wall-clock time, submit the 3 standalone jobs in parallel:
#   sbatch experiments/ts_encoders/slurm/slurm_chronos2.sh
#   sbatch experiments/ts_encoders/slurm/slurm_mantisv2.sh
#   sbatch experiments/ts_encoders/slurm/slurm_ppg_fms.sh
# ==============================================================================

set -eo pipefail
ENCODERS="${1:-chronos2 mantisv2 pulseppg anyppg}"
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
