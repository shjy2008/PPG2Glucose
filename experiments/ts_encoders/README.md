# Time-Series & PPG Encoders (BERT²S Direction)

Aligned with the NeurIPS BERT²S workshop (*Have We Reached the BERT Moment?*), this folder focuses on **bidirectional representation encoders** rather than autoregressive forecasting decoders, since PPG → BGL is a **signal-to-scalar regression** task.

## Workflow (Two Decoupled Stages)

1. **Extract frozen embeddings once** (`extract_embeddings.py`) into `experiments/ts_encoders/cache/*.npz` (gitignored).
2. **Run downstream regression probes** (`probe_embeddings.py`) with `ridge`, `catboost`, `tabicl`, `tabpfn`, or `tabm` under exact LSPO / STTS / PAS / RTTS / OOD splits — comparing `emb` vs `emb+demo` vs `demo`.

## Recommended Encoders

| Encoder | Type | Input | Notes |
| :--- | :--- | :--- | :--- |
| **MOMENT** (`AutonLab/MOMENT-1-small`) | General bidirectional masked TS encoder | 512 steps | Easiest out-of-the-box install (`pip install momentfm`) |
| **Mantis** (`paris-noah/Mantis-8M`) | Lightweight contrastive TS encoder | 512 steps | Fast frozen feature extractor |
| **PaPaGei** (`Nokia-Bell-Labs/papagei-foundation-model`) | PPG-specific foundation encoder | 10s @ 125 Hz (1250 steps) | Strongest domain prior for PPG morphology. **Leakage caution**: self-supervised pretrained on VitalDB/MIMIC/MESA (no glucose labels) → treat IPS & MUST as completely unseen cohorts. |

## Usage Examples (Run From `code/` Root)

```bash
# 1. Extract embeddings (in a dedicated TS env)
python experiments/ts_encoders/extract_embeddings.py --encoder moment --dataset IPS
python experiments/ts_encoders/extract_embeddings.py --encoder moment --dataset MUST
python experiments/ts_encoders/extract_embeddings.py --encoder moment --dataset vitaldb --device cuda

# 2. Evaluate LSPO with Ridge / CatBoost / TabM heads
python experiments/ts_encoders/probe_embeddings.py \
    --cache experiments/ts_encoders/cache/moment_IPS.npz --head ridge --features emb
python experiments/ts_encoders/probe_embeddings.py \
    --cache experiments/ts_encoders/cache/moment_IPS.npz --head ridge --features emb+demo
python experiments/ts_encoders/probe_embeddings.py \
    --cache experiments/ts_encoders/cache/moment_IPS.npz --head catboost --features emb+demo

# 3. Cross-dataset OOD probe
python experiments/ts_encoders/probe_embeddings.py \
    --cache experiments/ts_encoders/cache/moment_vitaldb.npz \
    --ood-test-cache experiments/ts_encoders/cache/moment_IPS.npz \
    --head ridge --features emb+demo
```
