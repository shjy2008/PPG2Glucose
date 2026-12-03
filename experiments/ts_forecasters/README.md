# Time-Series Forecasting Foundation Models (TimesFM / Timestral)

> **Task-Mismatch Note**: **TimesFM**, **Timestral**, and **N-BEATS** are built for **time-series forecasting** ($x_{1:T} \rightarrow x_{T+1:T+H}$), whereas PPG-based BGL estimation is **signal-to-scalar cross-modal regression** (10s–60s PPG waveform → single blood glucose scalar).

## Practical Guidance

- **N-BEATS**: Trained from scratch (no pretrained weights) for univariate forecasting; lower priority than pretrained encoders and not recommended here.
- **TimesFM / Timestral**: Cannot zero-shot predict blood glucose directly. If evaluated as an exploratory comparison, extract **frozen intermediate hidden states** (mean-pooled over patches), save them in the same `.npz` schema used by `experiments/ts_encoders/extract_embeddings.py` (`embeddings`, `demographics`, `targets`, `groups`, `sessions`, `meta_json`), and evaluate directly via `experiments/ts_encoders/probe_embeddings.py`.
