# Time-Series & PPG Foundation Model Encoders

Modular two-stage pipeline for extracting frozen PPG embeddings and running leakage-free downstream probing (LSPO / STTS / PAS / RTTS / Cross-Device OOD).

## Directory Layout (One File Per Model)

```text
experiments/ts_encoders/
├── extract_embeddings.py    # Thin CLI entry point (routes via backbones.ENCODER_REGISTRY)
├── signal_utils.py          # Shared resampling, bandpass filters, chunking, pooling, compat shims
├── backbones/               # Self-contained per-model extractors (~85-115 lines each)
│   ├── __init__.py          # ENCODER_REGISTRY
│   ├── papagei.py           # PaPaGei-S (Nokia Bell Labs, 10s @ 125 Hz, 512-d)
│   ├── pulseppg.py          # Pulse-PPG (IMWUT 2025, smartwatch field PPG, 50 Hz, 512-d, 0% VitalDB overlap)
│   ├── anyppg.py            # AnyPPG (KDD 2026 Oral, ECG-guided >100k hrs, 10s @ 125 Hz, 512-d)
│   ├── moment.py            # MOMENT-1 (CMU, masked TS encoder, 512 steps)
│   ├── mantis.py            # Mantis-8M (contrastive TS encoder, 512 steps)
│   ├── mantisv2.py          # MantisV2 (ICML 2026, 4.2M, synthetic-pretrained, layer 2 + combined -> 512-d)
│   ├── chronos2.py          # Amazon Chronos-2 (120M, encoder-only, ctx_mean/reg/all_mean)
│   ├── chronos3.py          # Amazon Chronos-3 (46M mini, encoder-only, ctx_mean/reg/all_mean)
│   ├── timesfm3.py          # Google TimesFM-3.0 (330M, 1280-d)
│   └── timestral.py         # Mistral Timestral (28M, 384-d)
├── probe_embeddings.py      # Downstream Ridge / CatBoost / TabM / TabICL probe
└── slurm/                          # Ready-to-submit Aoraki GPU cluster scripts
    ├── prepare_assets.sh           # Optional login-node pre-fetch (repos, Zenodo weights, HF snapshots)
    ├── slurm_full_benchmark.sh     # End-to-end extraction, regression probes, and PhysioResGate v3 sweep
    ├── slurm_scale_pooling_ablation.sh # Model-scale (156M/473M/115M) and [REG] token pooling ablation
    ├── slurm_gap_and_duals.sh      # MOMENT-large scaling, Chronos-3/scaling full VitalDB LSPO & zero-overlap Duals
    ├── slurm_chronos2.sh           # Standalone: Chronos-2
    ├── slurm_mantisv2.sh           # Standalone: MantisV2
    ├── slurm_ppg_fms.sh            # Standalone: Pulse-PPG + AnyPPG
    ├── slurm_priority_all.sh       # Combined job for the 4 priority models
    └── _run_encoder_suite.sh       # Shared extract + probe + summary runner
```

## Supported Encoders

| `--encoder` | Family | Default Checkpoint | Input Geometry | VitalDB Pretrain Overlap |
| :--- | :--- | :--- | :--- | :---: |
| `chronos2` | Forecasting TSFM | `amazon/chronos-2` (120M) | 10s → 512 steps @ 51.2 Hz | **0%** |
| `chronos3` | Forecasting TSFM | `amazon/chronos-3-mini` (46M) | 10s → 512 steps @ 51.2 Hz | **0%** |
| `timesfm3` | Forecasting TSFM | `google/timesfm-3.0-pytorch` (330M) | 10s → 512 steps @ 51.2 Hz | **0%** |
| `timestral` | Forecasting TSFM | `mistralai/Timestral-28M` (28M) | 10s → 512 steps @ 51.2 Hz | **0%** |
| `moment` | Representation TSFM | `AutonLab/MOMENT-1-small` (~35M) | 10s → 512 steps @ 51.2 Hz | **0%** |
| `mantis` | Representation TSFM | `paris-noah/Mantis-8M` (8M) | 10s → 512 steps @ 51.2 Hz | **0%** |
| `mantisv2` | Representation TSFM | `paris-noah/MantisV2` (4.2M) | 10s → 512 steps @ 51.2 Hz | **0%** |
| `pulseppg` | PPG Foundation Model | Zenodo `checkpoint_best.pkl` (28.5M) | 10s → 500 steps @ 50 Hz | **0%** (smartwatch field) |
| `papagei` | PPG Foundation Model | Zenodo `papagei_s.pt` (~5M) | 10s → 1250 steps @ 125 Hz | Unlabeled VitalDB |
| `anyppg` | PPG Foundation Model | GitHub `anyppg_ckpt.pth` (~16MB) | 10s → 1250 steps @ 125 Hz | Unlabeled PulseDB/VitalDB |

## Quick Start on Aoraki Cluster (Run From `code/` Root)

```bash
# (Optional) Pre-download repos, Zenodo weights & HF models on login node:
bash experiments/ts_encoders/slurm/prepare_assets.sh

# Option A (fastest wall-clock): submit 3 independent GPU jobs in parallel
sbatch experiments/ts_encoders/slurm/slurm_chronos2.sh
sbatch experiments/ts_encoders/slurm/slurm_mantisv2.sh
sbatch experiments/ts_encoders/slurm/slurm_ppg_fms.sh

# Option C: full end-to-end regression benchmark + PhysioResGate v3 backbone sweep
sbatch experiments/ts_encoders/slurm/slurm_full_benchmark.sh
sbatch experiments/ts_encoders/slurm/slurm_scale_pooling_ablation.sh   # optional parallel ablation
```

## Single-Model CLI Usage (Local or Interactive GPU)

```bash
python experiments/ts_encoders/extract_embeddings.py --encoder chronos2 --dataset IPS
python experiments/ts_encoders/extract_embeddings.py --encoder mantisv2 --dataset IPS
python experiments/ts_encoders/extract_embeddings.py --encoder pulseppg --dataset IPS
python experiments/ts_encoders/extract_embeddings.py --encoder anyppg   --dataset IPS
```
