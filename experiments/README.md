# Experimental Models & Ablations (`exp/foundation-models`)

This directory isolates exploratory models, ablations, and diagnostic artifacts away from the stable PAKDD 2027 baseline scripts in the repository root (`train_catboost.py`, `train_resnet.py`, `train_cbhff.py`, `data_loader.py`, `utils.py`, `config.py`).

## Directory Layout

```text
experiments/
├── tabular/          # Tabular Foundation & DL models (aligned with train_catboost.py)
│   ├── common.py           # Shared CLI, dataset prep, split protocols, CV runner, JSON export
│   ├── train_tabicl.py     # TabICLRegressor (Priority 1)
│   ├── train_tabpfn.py     # TabPFNRegressor (Priority 1)
│   ├── train_tabm.py       # TabM + optional PiecewiseLinearEmbeddings (Priority 2)
│   ├── eval_ood.py         # Unified cross-dataset OOD runner (catboost/tabicl/tabpfn/tabm)
│   └── requirements.txt
├── ts_encoders/      # Bidirectional TS / PPG Encoders (BERT²S direction, Priority 3)
│   ├── extract_embeddings.py  # Frozen PPG waveform -> cached .npz embeddings
│   ├── probe_embeddings.py    # LSPO/STTS/PAS/RTTS & OOD downstream probe (Ridge/CatBoost/TabM/TabICL)
│   ├── README.md
│   └── requirements.txt
├── ts_forecasters/   # Notes & isolated deps for forecasting TSFMs (TimesFM/Timestral; Priority 4)
├── classic_ml/       # Earlier classical ML & hybrid experiments moved out of root
├── ablations/        # Feature, SQA, trim/crop, residualization & AutoML export scripts
└── artifacts/        # Feature ranking CSVs & diagnostic PPG figures
```

## Reference CatBoost LSPO Baselines (Target to Beat)

| Dataset | Samples / Subjects | CatBoost MAE (mmol/L) | CatBoost RMSE | CatBoost R² | CatBoost Pearson r |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **IPS-PPG** | 258 / 258 | `0.5786 ± 0.1285` | `0.9900 ± 0.2858` | `0.4285 ± 0.1197` | `0.6765` |
| **MUST** | 67 / 23 | `0.7075 ± 0.1777` | `0.9474 ± 0.2811` | `0.0003 ± 0.2226` | `0.3551` |
| **VitalDB** | 7,506 / 3,097 | `1.3401 ± 0.0476` | `1.9430 ± 0.1109` | `0.0428 ± 0.0180` | `0.3005` |

## Quick Start (Run From `code/` Root)

### 1. Environment Note
- **macOS x86_64**: PyTorch max wheel is `2.2.2`, which requires `numpy<2`. Use an environment like `conda activate AIML402` (Python 3.11 + `numpy 1.26.4` + `torch 2.2.2`) and install `pip install -r experiments/tabular/requirements.txt`.
- **Linux GPU server (e.g., NVIDIA L4)**: Standard PyTorch 2.x + CUDA works cleanly; pass `--device cuda` (or omit it, since `--device auto` picks CUDA automatically when available).

### 2. Tabular Models (Same Protocol as `train_catboost.py`)

```bash
# Fast 1-seed screening on IPS and MUST (LSPO)
python experiments/tabular/train_tabicl.py --dataset IPS --seeds 42
python experiments/tabular/train_tabicl.py --dataset MUST --seeds 42
python experiments/tabular/train_tabpfn.py --dataset IPS --seeds 42
python experiments/tabular/train_tabm.py   --dataset IPS --seeds 42

# Full 5-fold x 5-seed LSPO evaluation (matches paper protocol)
python experiments/tabular/train_tabicl.py --dataset IPS --save-json results/tabicl_ips_lspo.json
python experiments/tabular/train_tabicl.py --dataset vitaldb --device cuda --save-json results/tabicl_vitaldb_lspo.json
python experiments/tabular/train_tabm.py   --dataset vitaldb --device cuda --save-json results/tabm_vitaldb_lspo.json

# Other paper protocols (PAS / STTS / RTTS)
python experiments/tabular/train_tabicl.py --dataset vitaldb --pas
python experiments/tabular/train_tabicl.py --dataset IPS --window-seconds 10                  # STTS
python experiments/tabular/train_tabicl.py --dataset IPS --sample-wise --window-seconds 10    # RTTS

# Cross-dataset OOD evaluation
python experiments/tabular/eval_ood.py --model tabicl --train-dataset vitaldb --test-dataset IPS
python experiments/tabular/eval_ood.py --model tabm   --train-dataset vitaldb --test-dataset IPS --device cuda
```

### 3. Bidirectional Time-Series / PPG Encoders

See [ts_encoders/README.md](ts_encoders/README.md) for extracting frozen embeddings (MOMENT / Mantis / PaPaGei) into `experiments/ts_encoders/cache/` and evaluating them with `probe_embeddings.py`.
