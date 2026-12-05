# Proposed Model: PhysioResGate v3 (Paper #2)

**PhysioResGate v3** is a single-sample online (`batch_size = 1`), OOD precision-gated multimodal regression framework for cross-device non-invasive PPG blood glucose level (BGL) estimation.

## Problem Diagnosed: Modality-Asymmetric Covariate Shift

Across heterogeneous sensing hardware (`VitalDB` 500 Hz clinical intraoperative finger PPG, `IPS` 200 Hz 950 nm finger PPG, and `MUST` smartphone camera PPG), different input modalities experience orders-of-magnitude different distribution shifts:

- **Handcrafted PPG features (39-dim)** shift by **>6,000× in RMS-Z** (`0.47 → 2959.2` on `VitalDB → IPS`), causing joint GBDTs (`CatBoost HC+Demo`) to suffer severe negative transfer relative to `Demo-only` (`R² +0.153 vs +0.231`, `Zone A 59.9% vs 72.2%`) and tabular foundation models (`TabICL`) to collapse (`R² = -3.00`).
- **Pretrained waveform foundation embeddings** (`PaPaGei-S` 125 Hz CNN + `MOMENT-1-small` 51.2 Hz Transformer, concatenated as `Dual`) remain nearly domain-invariant across clinical/portable finger pulse oximeters (`RMS-Z 0.73 → 0.95` on `VitalDB → IPS`) while still detecting genuine sensor-physics breakdown on smartphone camera PPG (`RMS-Z 0.73 → 4.51` on `VitalDB → MUST`).
- **Fine-tuning negative finding**: under low physiological PPG–BGL SNR (`r ≈ 0.30`), fine-tuning the top-2 ResNet blocks (`2.1M` params, even with frozen BatchNorm and L2-SP regularization) degrades cross-device OOD generalization (`VitalDB → IPS` Zone A `79.8% → 72.6%`) relative to keeping the backbone frozen with zero-parameter physiological SQI-weighted chunk pooling.

## Canonical Model Architecture (`PhysioResGateV3`)

Implemented in `resgate_v3.py` (with `_FastEighRidgeCV` and `_OODConfidenceGate` in `resgate.py`):

1. **Clinical Log-BGL Target Space (`z = log(y)`)**: naturally matches relative clinical error metrics (MARD & Clarke Zone A ±20%) and reduces right-skewed glucose heteroscedasticity, using exact median inverse `exp(z)` under MAE and **Duan's non-parametric smearing estimator** under RMSE.
2. **Zero-Parameter Physiological SQI-Weighted Chunk Pooling**: weights per-window `PaPaGei-S` embeddings using unsupervised waveform quality indices (`skewness`, `kurtosis`, cardiac band power ratio, autocorrelation peak), optionally fused with zero-overlap `MOMENT-1-small` embeddings (`Dual` canonical backbone).
3. **Orthogonal Zero-Dilution Residual Experts (strictly subject-aware nested inner-OOF)**:
   - Population anchor $\mu_0$ (safe fallback when demographics are uninformative, e.g., `MUST`);
   - Demographic prior $\hat{z}_{\text{demo}}(d)$ (`CatBoost(d → z)`);
   - Full joint in-domain expert $\hat{z}_{\text{hc}}(x_{\text{hc}}, d)$ (`CatBoost([x_hc, d] → z)`) preserving in-domain `PPG × Demo` interactions;
   - Foundation residual expert $\hat{z}_{\text{fm}}(e_{\text{fm}}, d) = \hat{z}_{\text{demo}}(d) + \beta_{\text{fm}} r_{\text{fm}}(e_{\text{fm}}, d)$ trained via closed-form `eigh` LOO-CV Ridge with L1-optimal median residual centering and subject-clustered paired t-test gating (`t >= 1.65`) to prevent in-domain noise injection.
4. **Bidirectional Unsupervised OOD Manifold Gate (`q = 0.99, tau = 0.5`)**:
   - Shrinkage-regularized (`cov + 0.1 I`), sample-size-capped (`k = min(16, D, max(1, n // 15))`) PCA-Mahalanobis + RMS-Z gates calibrated strictly on training folds.
   - **Backward gating** (training time): automatically enables (`IPS`, `compat = 0.999`) or blocks (`MUST`, `compat = 0.578`) cross-cohort `VitalDB` foundation prior transfer (`compat >= 0.90`).
   - **Forward gating** (online `batch_size = 1` inference): routes single test samples smoothly across surviving modalities via $\hat{z}_{\text{ppg}} = g_{\text{hc}} \hat{z}_{\text{in}} + (1 - g_{\text{hc}}) \hat{z}_{\text{fm}}$ and $\hat{z} = (1 - g_{\text{surv}}) \mu_0 + g_{\text{surv}} \hat{z}_{\text{ppg}}$ with zero access to unlabeled target batches.

## Key Scripts & Reproducible Commands (run from `code/`)

- `extract_chunk_cache.py`: extracts chunk-level `PaPaGei-S` embeddings and unsupervised SQI descriptors (`experiments/ts_encoders/cache/papagei_chunks_*.npz`).
- `resgate.py` & `resgate_v3.py`: core `eigh` Ridge, OOD manifold gate, and `PhysioResGateV3` regressor.
- `run_p0_adapt.py` & `residual_adapt.py`: P0 frozen vs. SQI vs. attention adapter vs. top-2 L2-SP fine-tuning ablation.
- `run_v3_benchmark.py`: within-dataset 5×5 LSPO & OOD benchmark across `papagei`, `moment`, and `dual` backbones.
- `run_ood_matrix_and_uda.py`: all 6 directed cross-device OOD pairs across `{VitalDB, IPS, MUST}` comparing online `PhysioResGate v3` (`bs=1`) vs. `CatBoost`, `Demo-only`, and offline transductive UDA (`Target Z-score`, `CORAL`, `Target Quantile Alignment`).
- `run_sensitivity_and_figures.py`: `q × tau` (`20`-point) hyperparameter sensitivity sweep and 300-DPI PDF/PNG publication figure generator (`results/figures/`).

```bash
# 1. Within-dataset 5x5 LSPO (Canonical Dual backbone)
python experiments/proposed/run_v3_benchmark.py \
    --backbone dual --tasks lspo_vdb_mae,lspo_vdb_rmse \
    --vdb-seeds 42,52,62,72,82 \
    --save-json results/v3_dual_vitaldb_5x5.json

python experiments/proposed/run_v3_benchmark.py \
    --backbone dual --tasks lspo_ips,lspo_must,ood_ips,ood_must \
    --save-json results/v3_dual_full_benchmark.json

# 2. All 6 directed cross-device OOD pairs vs. offline batch UDA baselines
python experiments/proposed/run_ood_matrix_and_uda.py \
    --save-json results/closure12_6pair_ood_and_uda.json

# 3. Hyperparameter sensitivity sweep (q x tau) + 4 publication-grade figures
python experiments/proposed/run_sensitivity_and_figures.py \
    --backbone dual --target-space log \
    --save-json results/closure4_sensitivity_q_tau_dual_log.json \
    --fig-dir results/figures
```
