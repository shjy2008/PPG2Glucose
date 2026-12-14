#!/bin/bash
#SBATCH --job-name=ppg_scale_ablation
#SBATCH --account=sheju99p
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32GB
#SBATCH --time=03:00:00
#SBATCH --output=ppg_scale_ablation_%j.log

# ==============================================================================
# Model-Scaling & Token-Pooling Ablation (PPG -> Blood Glucose Regression)
#
# Tests whether larger backbones or [REG] token pooling break the PPG-BGL SNR ceiling:
#   1. chronos3_small  (amazon/chronos-3-small, 156M, 768-d)
#   2. chronos3_base   (amazon/chronos-3-base,  473M, 1024-d)
#   3. moment_base     (AutonLab/MOMENT-1-base, 115M, 768-d)
#   4. chronos2_reg    (amazon/chronos-2, 120M, --chronos-pool reg)
#   5. chronos3_reg    (amazon/chronos-3-mini, 46M, --chronos-pool reg)
#
# Expected runtime: ~45 - 70 minutes on 1 GPU + 8 CPUs.
# Submit in parallel with slurm_full_benchmark.sh:
#   sbatch experiments/ts_encoders/slurm/slurm_scale_pooling_ablation.sh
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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

DEVICE="${DEVICE:-$("${PYTHON_BIN}" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
mkdir -p results experiments/ts_encoders/cache

run_variant() {
    local tag="$1"
    local enc="$2"
    local ckpt="$3"
    local bs="$4"
    shift 4
    echo ""
    echo "==================== SCALING VARIANT: ${tag} (${ckpt}) ===================="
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
        for spec in \
            "ridge_emb:--head ridge --features emb" \
            "ridge_emb_demo:--head ridge --features emb+demo" \
            "cb_emb_demo_pca16:--head catboost --features emb+demo --emb-compress pca --emb-pca 16" \
            "cb_emb_hc_demo_pca16:--head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16"; do
            local name="${spec%%:*}"
            local flags="${spec#*:}"
            local outj="results/expB_${tag}_${DS}_${name}.json"
            [ -f "${outj}" ] || "${PYTHON_BIN}" -u experiments/ts_encoders/probe_embeddings.py --cache "${cache}" ${flags} --save-json "${outj}"
        done
    done
    for TGT in IPS MUST; do
        local tcache="experiments/ts_encoders/cache/${tag}_${TGT}.npz"
        for spec in \
            "ridge_emb_demo:--head ridge --features emb+demo" \
            "cb_emb_demo_pca16:--head catboost --features emb+demo --emb-compress pca --emb-pca 16" \
            "cb_emb_hc_demo_pca16:--head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16"; do
            local name="${spec%%:*}"
            local flags="${spec#*:}"
            local outj="results/expB_ood_${tag}_v2${TGT}_${name}.json"
            [ -f "${outj}" ] || "${PYTHON_BIN}" -u experiments/ts_encoders/probe_embeddings.py --cache "${vcache}" --ood-test-cache "${tcache}" ${flags} --save-json "${outj}"
        done
    done
}

run_variant "chronos3_small" "chronos3" "amazon/chronos-3-small" 128 --chronos-pool ctx_mean
run_variant "chronos3_base"  "chronos3" "amazon/chronos-3-base"   64 --chronos-pool ctx_mean
run_variant "moment_base"    "moment"   "AutonLab/MOMENT-1-base" 128
run_variant "chronos2_reg"   "chronos2" "amazon/chronos-2"       128 --chronos-pool reg
run_variant "chronos3_reg"   "chronos3" "amazon/chronos-3-mini"  256 --chronos-pool reg

# Also run PhysioResGate v3 6-pair OOD on all newly extracted scaling variants!
echo ""
echo "==================== PHYSIORESGATE V3 ON SCALING VARIANTS ===================="
"${PYTHON_BIN}" -u experiments/proposed/run_backbone_sweep.py \
    --backbones "chronos3_small,chronos3_base,moment_base,chronos2_reg,chronos3_reg" \
    --skip-vitaldb-lspo \
    --save-json results/resgate_v3_scale_pooling_ablation.json

echo "========== Scaling & Pooling Ablation Finished =========="
date
