#!/bin/bash
# ==============================================================================
# Shared Aoraki GPU runner for modular PPG / TS foundation model experiments.
# Called by:
#   - slurm_chronos2.sh
#   - slurm_mantisv2.sh
#   - slurm_ppg_fms.sh
#   - slurm_priority_all.sh
#
# Usage:
#   bash experiments/ts_encoders/slurm/_run_encoder_suite.sh "<encoders>" [RUN_VITALDB_CV]
# Example:
#   bash experiments/ts_encoders/slurm/_run_encoder_suite.sh "chronos2 mantisv2" 1
# ==============================================================================

set -eo pipefail

ENCODERS="${1:?Usage: _run_encoder_suite.sh \"<enc1> <enc2> ...\" [RUN_VITALDB_CV]}"
RUN_VITALDB_CV="${2:-1}"
FORCE_EXTRACT="${FORCE_EXTRACT:-0}"
FORCE_PROBE="${FORCE_PROBE:-0}"

echo "========== PPG-to-Glucose Foundation Model Suite =========="
date
hostname
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
fi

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
elif [ -f "../../../experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="$(cd ../../.. && pwd)"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/../../experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}/../.." && pwd)"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/../../../experiments/ts_encoders/extract_embeddings.py" ]; then
    REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}/../../.." && pwd)"
else
    echo "ERROR: Cannot locate experiments/ts_encoders/extract_embeddings.py."
    echo "Submit from Diabetes code/ root or experiments/ts_encoders/slurm/."
    exit 1
fi
cd "${REPO_ROOT}"

CACHE_DIR="${REPO_ROOT}/experiments/ts_encoders/cache"
WEIGHTS_DIR="${CACHE_DIR}/weights"
mkdir -p results "${CACHE_DIR}" "${WEIGHTS_DIR}"

# --- Optional checkpoint overrides ---
CHRONOS2_CKPT="${CHRONOS2_CKPT:-amazon/chronos-2}"
CHRONOS3_CKPT="${CHRONOS3_CKPT:-amazon/chronos-3-mini}"
TIMESFM3_CKPT="${TIMESFM3_CKPT:-google/timesfm-3.0-pytorch}"
TIMESTRAL_CKPT="${TIMESTRAL_CKPT:-mistralai/Timestral-28M}"
MOMENT_CKPT="${MOMENT_CKPT:-AutonLab/MOMENT-1-small}"
MANTIS_CKPT="${MANTIS_CKPT:-paris-noah/Mantis-8M}"
MANTISV2_CKPT="${MANTISV2_CKPT:-paris-noah/MantisV2}"
PAPAGEI_CKPT="${PAPAGEI_CKPT:-${WEIGHTS_DIR}/papagei_s.pt}"
PULSEPPG_REPO="${PULSEPPG_REPO:-${CACHE_DIR}/pulseppg_repo}"
PULSEPPG_CKPT="${PULSEPPG_CKPT:-${PULSEPPG_REPO}/pulseppg/experiments/out/pulseppg/checkpoint_best.pkl}"
ANYPPG_REPO="${ANYPPG_REPO:-${CACHE_DIR}/anyppg_repo}"
ANYPPG_CKPT="${ANYPPG_CKPT:-${ANYPPG_REPO}/load_anyppg/anyppg_ckpt.pth}"

echo "REPO_ROOT      : ${REPO_ROOT}"
echo "HF_HOME        : ${HF_HOME}"
echo "ENCODERS       : ${ENCODERS}"
echo "RUN_VITALDB_CV : ${RUN_VITALDB_CV}"
echo "VITALDB_DIR    : ${VITALDB_DIR:-dataset/vitaldb (default)}"

# --- Auto-install Python deps (--no-deps preserves torch/numpy/catboost) ---
ensure_py_check() {
    local check_stmt="$1"
    local pip_spec="$2"
    if ! "${PYTHON_BIN}" -c "${check_stmt}" >/dev/null 2>&1; then
        echo ">>> Installing missing package: ${pip_spec} (--no-deps)"
        "${PYTHON_BIN}" -m pip install --no-deps ${pip_spec}
    fi
}

ensure_pulseppg_assets() {
    if [ ! -d "${PULSEPPG_REPO}" ]; then
        echo ">>> Cloning Pulse-PPG repo -> ${PULSEPPG_REPO}"
        git clone --depth 1 https://github.com/maxxu05/pulseppg.git "${PULSEPPG_REPO}"
    fi
    if ! find "${PULSEPPG_REPO}" -name "checkpoint_best.pkl" 2>/dev/null | grep -qv -i motif; then
        echo ">>> Downloading Pulse-PPG pretrained weights from Zenodo (record 17345536)"
        local zip_path="${CACHE_DIR}/pulseppg_model_weights.zip"
        curl -fL "https://zenodo.org/records/17345536/files/pulseppg_model_weights.zip?download=1" -o "${zip_path}"
        unzip -o -q "${zip_path}" -d "${PULSEPPG_REPO}"
        rm -f "${zip_path}"
    fi
}

ensure_anyppg_assets() {
    if [ ! -d "${ANYPPG_REPO}" ]; then
        echo ">>> Cloning AnyPPG repo (with bundled anyppg_ckpt.pth) -> ${ANYPPG_REPO}"
        git clone --depth 1 https://github.com/PKUDigitalHealth/AnyPPG.git "${ANYPPG_REPO}"
    fi
    if [ ! -f "${ANYPPG_REPO}/load_anyppg/anyppg_ckpt.pth" ]; then
        echo ">>> Downloading AnyPPG checkpoint -> ${ANYPPG_REPO}/load_anyppg/anyppg_ckpt.pth"
        mkdir -p "${ANYPPG_REPO}/load_anyppg"
        curl -fL "https://raw.githubusercontent.com/PKUDigitalHealth/AnyPPG/main/load_anyppg/anyppg_ckpt.pth" \
            -o "${ANYPPG_REPO}/load_anyppg/anyppg_ckpt.pth"
    fi
}

ensure_papagei_assets() {
    local repo="${CACHE_DIR}/papagei_repo"
    if [ ! -d "${repo}" ]; then
        echo ">>> Cloning PaPaGei repo -> ${repo}"
        git clone --depth 1 https://github.com/Nokia-Bell-Labs/papagei-foundation-model.git "${repo}"
    fi
    if [ ! -f "${PAPAGEI_CKPT}" ]; then
        echo ">>> Downloading PaPaGei-S weights -> ${PAPAGEI_CKPT}"
        curl -fL "https://zenodo.org/records/13983110/files/papagei_s.pt?download=1" -o "${PAPAGEI_CKPT}"
    fi
}

for ENC in ${ENCODERS}; do
    case "${ENC}" in
        chronos2)  ensure_py_check "from chronos import Chronos2Pipeline" "chronos-forecasting>=2.0.0" ;;
        chronos3)  ensure_py_check "from chronos import Chronos3Pipeline" "chronos-forecasting>=3.0.0" ;;
        timesfm3)  ensure_py_check "import timesfm3" "timesfm>=3.0.0" ;;
        timestral) ensure_py_check "import timestral" "git+https://github.com/mistralai/timestral.git" ;;
        moment)    ensure_py_check "import momentfm" "momentfm" ;;
        mantis)    ensure_py_check "import einops" "einops"
                   ensure_py_check "from mantis.architecture import MantisV1" "mantis-tsfm>=1.1.0" ;;
        mantisv2)  ensure_py_check "import einops" "einops"
                   ensure_py_check "from mantis.architecture import MantisV2" "mantis-tsfm>=1.1.0" ;;
        pulseppg)  ensure_pulseppg_assets ;;
        anyppg)    ensure_anyppg_assets ;;
        papagei)   ensure_papagei_assets ;;
        *)
            echo "ERROR: Unsupported encoder '${ENC}'."
            exit 1
            ;;
    esac
done

"${PYTHON_BIN}" -c "import torch, numpy, scipy, sklearn, catboost, safetensors, huggingface_hub; print('>>> Core deps OK | torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"

DEVICE="${DEVICE:-$("${PYTHON_BIN}" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
echo ">>> Extraction device: ${DEVICE}"

run_extract() {
    local enc="$1"
    local ds="$2"
    local ckpt="$3"
    local bs="$4"
    shift 4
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
        --out "${cache}" \
        "$@"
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
    EXTRA_ARGS=()
    case "${ENC}" in
        chronos2)  CKPT="${CHRONOS2_CKPT}";  BS=$([ "${DEVICE}" = "cuda" ] && echo 128 || echo 32) ;;
        chronos3)  CKPT="${CHRONOS3_CKPT}";  BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64) ;;
        timesfm3)  CKPT="${TIMESFM3_CKPT}";  BS=$([ "${DEVICE}" = "cuda" ] && echo 128 || echo 32) ;;
        timestral) CKPT="${TIMESTRAL_CKPT}"; BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64) ;;
        moment)    CKPT="${MOMENT_CKPT}";    BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64) ;;
        mantis)    CKPT="${MANTIS_CKPT}";    BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64) ;;
        mantisv2)  CKPT="${MANTISV2_CKPT}";  BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64) ;;
        papagei)   CKPT="${PAPAGEI_CKPT}";   BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64) ;;
        pulseppg)  CKPT="${PULSEPPG_CKPT}";  BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64)
                   EXTRA_ARGS+=(--pulseppg-repo "${PULSEPPG_REPO}") ;;
        anyppg)    CKPT="${ANYPPG_CKPT}";    BS=$([ "${DEVICE}" = "cuda" ] && echo 256 || echo 64)
                   EXTRA_ARGS+=(--anyppg-repo "${ANYPPG_REPO}") ;;
    esac

    echo ""
    echo "==================== ${ENC} (${CKPT}) ===================="

    # Step 1: Extract frozen embeddings (IPS, MUST, VitalDB)
    for DS in IPS MUST vitaldb; do
        run_extract "${ENC}" "${DS}" "${CKPT}" "${BS}" "${EXTRA_ARGS[@]}"
    done

    V_CACHE="experiments/ts_encoders/cache/${ENC}_vitaldb.npz"

    # Step 2: IPS & MUST 5x5 LSPO CV (Linear probing + CatBoost fusion)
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
ENCODERS_STR="${ENCODERS}" "${PYTHON_BIN}" - <<'PY'
import json, os

root = "results"
wanted = set(os.environ.get("ENCODERS_STR", "").split())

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

catalog = [
    ("Chronos-2", "chronos2"),
    ("Chronos-3", "chronos3"),
    ("TimesFM-3.0", "timesfm3"),
    ("Timestral", "timestral"),
    ("MantisV2", "mantisv2"),
    ("Mantis-8M", "mantis"),
    ("MOMENT-small", "moment"),
    ("PaPaGei-S", "papagei"),
    ("Pulse-PPG (0% VDB)", "pulseppg"),
    ("AnyPPG", "anyppg"),
]

for label, enc in catalog:
    if wanted and enc not in wanted:
        continue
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
