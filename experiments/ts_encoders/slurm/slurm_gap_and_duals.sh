#!/bin/bash
#SBATCH --job-name=ppg_gap_duals
#SBATCH --account=sheju99p
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32GB
#SBATCH --time=06:00:00
#SBATCH --output=ppg_gap_duals_%j.log

# ==============================================================================
# Gap-Fill, MOMENT-large Scaling Law & Zero-Overlap Dual PhysioResGate v3 Sweep
#
# Completes every remaining cell from the first two benchmark runs:
#   Phase 1: Extract & probe missing models:
#            - chronos3     (amazon/chronos-3-mini, 46M, 512-d)
#            - moment_large (AutonLab/MOMENT-1-large, 385M, 1024-d)
#            + missing VitalDB 5x5 probes for moment_base / chronos2_reg /
#              chronos3_small / chronos3_base / chronos3_reg
#   Phase 2: Full PhysioResGate v3 (6-pair OOD + ALL 3 cohorts 5x5 LSPO incl.
#            VitalDB MAE/RMSE + Few-Shot calibration) on the scaling & pooling
#            family: chronos3, moment_base, moment_large, chronos2_reg,
#            chronos3_small, chronos3_base, chronos3_reg
#            -> results/resgate_v3_scaling_full_lspo.json
#   Phase 3: Full PhysioResGate v3 on top 0%-VitalDB-overlap Dual combinations
#            built around MOMENT-base (our #1 0%-overlap backbone):
#            moment_base+pulseppg, moment_base+chronos2_reg,
#            moment_base+mantisv2, moment_base+papagei,
#            chronos3+moment, pulseppg+chronos3
#            -> results/resgate_v3_zero_overlap_duals.json
#
# Expected runtime: ~3.5 - 4.2 hours on 1x L40S + 8 CPUs (6h limit).
#
# Submit from PPG2Glucose root:
#   sbatch experiments/ts_encoders/slurm/slurm_gap_and_duals.sh
# ==============================================================================

set -eo pipefail

if [ -f "./experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="$(pwd)"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/../../../experiments/ts_encoders/extract_embeddings.py" ]; then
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

export HF_HOME="${HF_HOME:-/projects/sciences/computing/sheju99p/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "========== Gap-Fill, MOMENT Scaling & Zero-Overlap Dual Sweep =========="
date
hostname
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
fi

DEVICE="${DEVICE:-$("${PYTHON_BIN}" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
mkdir -p results experiments/ts_encoders/cache

run_probe_if_missing() {
    local outj="$1"
    shift
    if [ -f "${outj}" ]; then
        echo ">>> [Skip probe] ${outj}"
        return 0
    fi
    echo ">>> [Probe] -> ${outj}"
    "${PYTHON_BIN}" -u experiments/ts_encoders/probe_embeddings.py "$@" --save-json "${outj}"
}

extract_and_probe_full() {
    local tag="$1"
    local enc="$2"
    local ckpt="$3"
    local bs="$4"
    shift 4

    echo ""
    echo "==================== EXTRACT + PROBE: ${tag} (${ckpt}) ===================="
    for DS in IPS MUST vitaldb; do
        local cache="experiments/ts_encoders/cache/${tag}_${DS}.npz"
        if [ ! -f "${cache}" ]; then
            "${PYTHON_BIN}" -u experiments/ts_encoders/extract_embeddings.py \
                --encoder "${enc}" --checkpoint "${ckpt}" --dataset "${DS}" \
                --device "${DEVICE}" --batch-size "${bs}" --out "${cache}" "$@"
        else
            echo ">>> [Skip extract] ${cache}"
        fi
    done

    local vcache="experiments/ts_encoders/cache/${tag}_vitaldb.npz"
    for DS in IPS MUST; do
        local cache="experiments/ts_encoders/cache/${tag}_${DS}.npz"
        run_probe_if_missing "results/expB_${tag}_${DS}_ridge_emb.json"               --cache "${cache}" --head ridge    --features emb
        run_probe_if_missing "results/expB_${tag}_${DS}_ridge_emb_demo.json"          --cache "${cache}" --head ridge    --features emb+demo
        run_probe_if_missing "results/expB_${tag}_${DS}_ridge_emb_hc_demo.json"       --cache "${cache}" --head ridge    --features emb+hc+demo
        run_probe_if_missing "results/expB_${tag}_${DS}_cb_emb_demo_pca16.json"       --cache "${cache}" --head catboost --features emb+demo    --emb-compress pca --emb-pca 16
        run_probe_if_missing "results/expB_${tag}_${DS}_cb_emb_hc_demo_pca16.json"    --cache "${cache}" --head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16
        run_probe_if_missing "results/expB_${tag}_${DS}_cb_emb_hc_demo_ridgeoof.json" --cache "${cache}" --head catboost --features emb+hc+demo --emb-compress ridge-oof
    done

    for TGT in IPS MUST; do
        local tcache="experiments/ts_encoders/cache/${tag}_${TGT}.npz"
        run_probe_if_missing "results/expB_ood_${tag}_v2${TGT}_ridge_emb.json"               --cache "${vcache}" --ood-test-cache "${tcache}" --head ridge    --features emb
        run_probe_if_missing "results/expB_ood_${tag}_v2${TGT}_ridge_emb_demo.json"          --cache "${vcache}" --ood-test-cache "${tcache}" --head ridge    --features emb+demo
        run_probe_if_missing "results/expB_ood_${tag}_v2${TGT}_cb_emb_demo_pca16.json"       --cache "${vcache}" --ood-test-cache "${tcache}" --head catboost --features emb+demo    --emb-compress pca --emb-pca 16
        run_probe_if_missing "results/expB_ood_${tag}_v2${TGT}_cb_emb_hc_demo_pca16.json"    --cache "${vcache}" --ood-test-cache "${tcache}" --head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16
        run_probe_if_missing "results/expB_ood_${tag}_v2${TGT}_cb_emb_hc_demo_ridgeoof.json" --cache "${vcache}" --ood-test-cache "${tcache}" --head catboost --features emb+hc+demo --emb-compress ridge-oof
    done

    run_probe_if_missing "results/expB_${tag}_vitaldb_ridge_emb.json"                      --cache "${vcache}" --head ridge    --features emb
    run_probe_if_missing "results/expB_${tag}_vitaldb_ridge_emb_demo.json"                 --cache "${vcache}" --head ridge    --features emb+demo
    run_probe_if_missing "results/expB_${tag}_vitaldb_cb_mae_emb_demo_pca16.json"          --cache "${vcache}" --head catboost --features emb+demo    --emb-compress pca --emb-pca 16
    run_probe_if_missing "results/expB_${tag}_vitaldb_cb_mae_emb_hc_demo_pca16.json"       --cache "${vcache}" --head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16
    run_probe_if_missing "results/expB_${tag}_vitaldb_cb_mae_emb_hc_demo_ridgeoof.json"    --cache "${vcache}" --head catboost --features emb+hc+demo --emb-compress ridge-oof
}

echo "==================== PHASE 1: EXTRACT & COMPLETE SINGLE-MODEL PROBES ===================="
# 1a. Missing full extractions on cluster
extract_and_probe_full "chronos3"     "chronos3" "amazon/chronos-3-mini"   256 --chronos-pool ctx_mean
extract_and_probe_full "moment_large" "moment"   "AutonLab/MOMENT-1-large"  64

# 1b. Fill missing VitalDB 5x5 probes for already-cached scaling/pooling variants
for TAG in moment_base chronos2_reg chronos3_small chronos3_base chronos3_reg; do
    VCACHE="experiments/ts_encoders/cache/${TAG}_vitaldb.npz"
    if [ -f "${VCACHE}" ]; then
        echo "--- Completing VitalDB 5x5 probes for ${TAG} ---"
        run_probe_if_missing "results/expB_${TAG}_vitaldb_ridge_emb.json"                   --cache "${VCACHE}" --head ridge    --features emb
        run_probe_if_missing "results/expB_${TAG}_vitaldb_ridge_emb_demo.json"              --cache "${VCACHE}" --head ridge    --features emb+demo
        run_probe_if_missing "results/expB_${TAG}_vitaldb_cb_mae_emb_demo_pca16.json"       --cache "${VCACHE}" --head catboost --features emb+demo    --emb-compress pca --emb-pca 16
        run_probe_if_missing "results/expB_${TAG}_vitaldb_cb_mae_emb_hc_demo_pca16.json"    --cache "${VCACHE}" --head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16
        run_probe_if_missing "results/expB_${TAG}_vitaldb_cb_mae_emb_hc_demo_ridgeoof.json" --cache "${VCACHE}" --head catboost --features emb+hc+demo --emb-compress ridge-oof
    fi
done

echo ""
echo "==================== PHASE 2: PHYSIORESGATE V3 SCALING & POOLING (FULL 5x5 LSPO) ===================="
"${PYTHON_BIN}" -u experiments/proposed/run_backbone_sweep.py \
    --backbones "chronos3,moment_base,moment_large,chronos2_reg,chronos3_small,chronos3_base,chronos3_reg" \
    --save-json results/resgate_v3_scaling_full_lspo.json

echo ""
echo "==================== PHASE 3: PHYSIORESGATE V3 ZERO-OVERLAP DUAL COMBINATIONS ===================="
"${PYTHON_BIN}" -u experiments/proposed/run_backbone_sweep.py \
    --backbones "moment_base+pulseppg,moment_base+chronos2_reg,moment_base+mantisv2,moment_base+papagei,chronos3+moment,pulseppg+chronos3" \
    --save-json results/resgate_v3_zero_overlap_duals.json

echo ""
echo "========== GAP-FILL, SCALING & DUAL SWEEP COMPLETED =========="
date
