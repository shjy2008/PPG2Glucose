#!/bin/bash
#SBATCH --job-name=ppg_tsfm
#SBATCH --account=sheju99p
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --output=ppg_tsfm_%j.log

# ==============================================================================
# Aoraki Slurm script for Time-Series Forecasting Foundation Models (TSFMs):
#   - TimesFM-3.0  (google/timesfm-3.0-pytorch, 330M, 1280-d)
#   - Timestral    (mistralai/Timestral-28M, 28M, 384-d)
#   - Chronos-3    (amazon/chronos-3-mini, 46M, 512-d)
#
# Usage (from Diabetes `code/` root or `experiments/ts_forecasters/`):
#   sbatch experiments/ts_forecasters/slurm_tsfms.sh
#   sbatch experiments/ts_forecasters/slurm_tsfms.sh "timesfm3 timestral"
#   sbatch experiments/ts_forecasters/slurm_tsfms.sh "chronos3 timesfm3 timestral"
#   sbatch experiments/ts_forecasters/slurm_tsfms.sh "timesfm3 timestral" 0   # skip VitalDB 5x5 CV (OOD only, fast!)
#
# Optional env overrides (via --export=ALL,...):
#   PYTHON_BIN=/path/to/python
#   VITALDB_DIR=/path/to/vitaldb
#   TIMESTRAL_CKPT=mistralai/Timestral-209M
#   CHRONOS3_CKPT=amazon/chronos-3-small
#   FORCE_EXTRACT=1   # re-extract existing .npz caches
#   FORCE_PROBE=1     # overwrite existing result JSONs
# ==============================================================================

set -eo pipefail

echo "========== PPG-to-Glucose TSFM Linear Probing & OOD =========="
date
hostname
nvidia-smi

# --- Locate Python (matches Aoraki `dl` conda env, overridable via PYTHON_BIN) ---
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "/home/sheju99p/.conda/envs/dl/bin/python" ]; then
        PYTHON_BIN="/home/sheju99p/.conda/envs/dl/bin/python"
    else
        PYTHON_BIN="$(which python)"
    fi
fi
echo ">>> Using python: ${PYTHON_BIN} ($("${PYTHON_BIN}" --version 2>&1))"

# --- Aoraki cache & runtime settings ---
export HF_HOME="${HF_HOME:-/projects/sciences/computing/sheju99p/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# --- Resolve Diabetes `code/` repo root ---
if [ -f "./experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="$(pwd)"
elif [ -f "../../experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="$(cd ../.. && pwd)"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/../../experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}/../.." && pwd)"
else
    echo "ERROR: Cannot find experiments/ts_encoders/extract_embeddings.py."
    echo "Submit from Diabetes code/ root or experiments/ts_forecasters/."
    exit 1
fi
cd "${REPO_ROOT}"
mkdir -p results experiments/ts_encoders/cache

# --- Positional args & defaults ---
ENCODERS="${1:-timesfm3 timestral}"
RUN_VITALDB_CV="${2:-1}"
FORCE_EXTRACT="${FORCE_EXTRACT:-0}"
FORCE_PROBE="${FORCE_PROBE:-0}"

CHRONOS3_CKPT="${CHRONOS3_CKPT:-amazon/chronos-3-mini}"
TIMESFM3_CKPT="${TIMESFM3_CKPT:-google/timesfm-3.0-pytorch}"
TIMESTRAL_CKPT="${TIMESTRAL_CKPT:-mistralai/Timestral-28M}"

echo "REPO_ROOT      : ${REPO_ROOT}"
echo "HF_HOME        : ${HF_HOME}"
echo "ENCODERS       : ${ENCODERS}"
echo "RUN_VITALDB_CV : ${RUN_VITALDB_CV}"
echo "VITALDB_DIR    : ${VITALDB_DIR:-dataset/vitaldb (default)}"

# --- Auto-install missing TSFM packages with --no-deps (preserves torch/numpy/catboost) ---
ensure_pkg() {
    local import_name="$1"
    local pip_spec="$2"
    if ! "${PYTHON_BIN}" -c "import ${import_name}" >/dev/null 2>&1; then
        echo ">>> Installing missing package: ${pip_spec} (--no-deps)"
        "${PYTHON_BIN}" -m pip install --no-deps "${pip_spec}"
    fi
}

for ENC in ${ENCODERS}; do
    case "${ENC}" in
        timesfm3)  ensure_pkg "timesfm3" "timesfm>=3.0.0" ;;
        timestral) ensure_pkg "timestral" "git+https://github.com/mistralai/timestral.git" ;;
        chronos3)  ensure_pkg "chronos" "chronos-forecasting>=3.0.0" ;;
        *)
            echo "ERROR: Unsupported encoder '${ENC}'. Expected: chronos3, timesfm3, timestral."
            exit 1
            ;;
    esac
done

# Verify core downstream deps exist before burning GPU time
"${PYTHON_BIN}" -c "import torch, numpy, scipy, sklearn, catboost, safetensors, huggingface_hub; print('>>> Core deps OK | torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"

DEVICE="${DEVICE:-$("${PYTHON_BIN}" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
echo ">>> Extraction device: ${DEVICE}"

run_extract() {
    local enc="$1"
    local ds="$2"
    local ckpt="$3"
    local bs="$4"
    local cache="experiments/ts_encoders/cache/${enc}_${ds}.npz"

    if [ "${FORCE_EXTRACT}" != "1" ] && [ -f "${cache}" ]; then
        echo ">>> [Skip extract] Reusing existing cache: ${cache}"
        return 0
    fi
    echo ">>> [Extract] encoder=${enc} dataset=${ds} ckpt=${ckpt} device=${DEVICE} bs=${bs}"
    "${PYTHON_BIN}" -u experiments/ts_encoders/extract_embeddings.py \
        --encoder "${enc}" \
        --checkpoint "${ckpt}" \
        --dataset "${ds}" \
        --device "${DEVICE}" \
        --batch-size "${bs}" \
        --out "${cache}"
}

run_probe() {
    local out_json="$1"
    shift
    if [ "${FORCE_PROBE}" != "1" ] && [ -f "${out_json}" ]; then
        echo ">>> [Skip probe] Reusing existing JSON: ${out_json}"
        return 0
    fi
    echo ">>> [Probe] -> ${out_json}"
    "${PYTHON_BIN}" -u experiments/ts_encoders/probe_embeddings.py "$@" --save-json "${out_json}"
}

for ENC in ${ENCODERS}; do
    case "${ENC}" in
        chronos3)
            CKPT="${CHRONOS3_CKPT}"
            BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64)
            ;;
        timesfm3)
            CKPT="${TIMESFM3_CKPT}"
            BS=$([ "${DEVICE}" = "cuda" ] && echo 128 || echo 32)
            ;;
        timestral)
            CKPT="${TIMESTRAL_CKPT}"
            BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64)
            ;;
    esac

    echo ""
    echo "==================== ${ENC} (${CKPT}) ===================="

    # Step 1: Extract frozen embeddings (IPS, MUST, VitalDB)
    for DS in IPS MUST vitaldb; do
        run_extract "${ENC}" "${DS}" "${CKPT}" "${BS}"
    done

    V_CACHE="experiments/ts_encoders/cache/${ENC}_vitaldb.npz"

    # Step 2: IPS & MUST 5x5 CV (Linear probing + CatBoost fusion)
    for DS in IPS MUST; do
        CACHE="experiments/ts_encoders/cache/${ENC}_${DS}.npz"
        run_probe "results/expB_${ENC}_${DS}_ridge_emb.json" \
            --cache "${CACHE}" --head ridge --features emb
        run_probe "results/expB_${ENC}_${DS}_ridge_emb_demo.json" \
            --cache "${CACHE}" --head ridge --features emb+demo
        run_probe "results/expB_${ENC}_${DS}_ridge_emb_hc_demo.json" \
            --cache "${CACHE}" --head ridge --features emb+hc+demo
        run_probe "results/expB_${ENC}_${DS}_cb_emb_demo_pca16.json" \
            --cache "${CACHE}" --head catboost --features emb+demo --emb-compress pca --emb-pca 16
        run_probe "results/expB_${ENC}_${DS}_cb_emb_hc_demo_pca16.json" \
            --cache "${CACHE}" --head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16
        run_probe "results/expB_${ENC}_${DS}_cb_emb_hc_demo_ridgeoof.json" \
            --cache "${CACHE}" --head catboost --features emb+hc+demo --emb-compress ridge-oof
    done

    # Step 3: Cross-dataset OOD (VitalDB -> IPS and VitalDB -> MUST)
    for TGT in IPS MUST; do
        TCACHE="experiments/ts_encoders/cache/${ENC}_${TGT}.npz"
        run_probe "results/expB_ood_${ENC}_v2${TGT}_ridge_emb.json" \
            --cache "${V_CACHE}" --ood-test-cache "${TCACHE}" --head ridge --features emb
        run_probe "results/expB_ood_${ENC}_v2${TGT}_ridge_emb_demo.json" \
            --cache "${V_CACHE}" --ood-test-cache "${TCACHE}" --head ridge --features emb+demo
        run_probe "results/expB_ood_${ENC}_v2${TGT}_cb_emb_demo_pca16.json" \
            --cache "${V_CACHE}" --ood-test-cache "${TCACHE}" --head catboost --features emb+demo --emb-compress pca --emb-pca 16
        run_probe "results/expB_ood_${ENC}_v2${TGT}_cb_emb_hc_demo_pca16.json" \
            --cache "${V_CACHE}" --ood-test-cache "${TCACHE}" --head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16
        run_probe "results/expB_ood_${ENC}_v2${TGT}_cb_emb_hc_demo_ridgeoof.json" \
            --cache "${V_CACHE}" --ood-test-cache "${TCACHE}" --head catboost --features emb+hc+demo --emb-compress ridge-oof
    done

    # Step 4: VitalDB 5x5 LSPO CV (optional; pass arg2=0 to skip)
    if [ "${RUN_VITALDB_CV}" = "1" ]; then
        run_probe "results/expB_${ENC}_vitaldb_ridge_emb.json" \
            --cache "${V_CACHE}" --head ridge --features emb
        run_probe "results/expB_${ENC}_vitaldb_ridge_emb_demo.json" \
            --cache "${V_CACHE}" --head ridge --features emb+demo
        run_probe "results/expB_${ENC}_vitaldb_cb_mae_emb_demo_pca16.json" \
            --cache "${V_CACHE}" --head catboost --features emb+demo --emb-compress pca --emb-pca 16
        run_probe "results/expB_${ENC}_vitaldb_cb_mae_emb_hc_demo_pca16.json" \
            --cache "${V_CACHE}" --head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16
        run_probe "results/expB_${ENC}_vitaldb_cb_mae_emb_hc_demo_ridgeoof.json" \
            --cache "${V_CACHE}" --head catboost --features emb+hc+demo --emb-compress ridge-oof
    fi
done

echo ""
echo "========== SUMMARY TABLE (MAE / R2 / Clarke Zone A) =========="
"${PYTHON_BIN}" - <<'PY'
import json, os

root = "results"

def fmt_cv(fn):
    p = os.path.join(root, fn)
    if not os.path.exists(p):
        return "—"
    s = json.load(open(p))["summary"][0]
    return f"{s['mae_mean']:.2f} / {s['r2_mean']:+.2f} / {s['zone_a_mean']:.1f}%"

def fmt_ood(fn):
    p = os.path.join(root, fn)
    if not os.path.exists(p):
        return "—"
    m = json.load(open(p))["metrics"]
    za = m.get("zone_a_pct", m.get("clarke_a_pct", m.get("zone_a", 0.0)))
    if za <= 1.0:
        za *= 100.0
    return f"{m['mae']:.2f} / {m['r2']:+.2f} / {za:.1f}%"

header = f"{'Method':38s} | {'VitalDB':20s} | {'IPS':20s} | {'MUST':20s} | {'V->IPS (OOD)':20s} | {'V->MUST (OOD)':20s}"
print(header)
print("-" * len(header))

for label, enc in [
    ("Chronos-3", "chronos3"),
    ("TimesFM-3.0", "timesfm3"),
    ("Timestral", "timestral"),
    ("MOMENT-small", "moment"),
]:
    specs = [
        (f"{label} Ridge (emb)", "ridge_emb", "ridge_emb", "ridge_emb"),
        (f"{label} Ridge (emb+demo)", "ridge_emb_demo", "ridge_emb_demo", "ridge_emb_demo"),
        (f"{label} PCA16+demo -> CB", "cb_mae_emb_demo_pca16", "cb_emb_demo_pca16", "cb_emb_demo_pca16"),
        (f"{label} PCA16+hc+demo -> CB", "cb_mae_emb_hc_demo_pca16", "cb_emb_hc_demo_pca16", "cb_emb_hc_demo_pca16"),
        (f"{label} RidgeOOF+hc+demo -> CB", "cb_mae_emb_hc_demo_ridgeoof", "cb_emb_hc_demo_ridgeoof", "cb_emb_hc_demo_ridgeoof"),
    ]
    printed = False
    for name, v_tag, im_tag, ood_tag in specs:
        row = (
            fmt_cv(f"expB_{enc}_vitaldb_{v_tag}.json"),
            fmt_cv(f"expB_{enc}_IPS_{im_tag}.json"),
            fmt_cv(f"expB_{enc}_MUST_{im_tag}.json"),
            fmt_ood(f"expB_ood_{enc}_v2IPS_{ood_tag}.json"),
            fmt_ood(f"expB_ood_{enc}_v2MUST_{ood_tag}.json"),
        )
        if any(cell != "—" for cell in row):
            print(f"{name:38s} | {row[0]:20s} | {row[1]:20s} | {row[2]:20s} | {row[3]:20s} | {row[4]:20s}")
            printed = True
    if printed:
        print("-" * len(header))
PY

date
echo "========== Job Finished Successfully =========="
