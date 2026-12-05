# Proposed Model: PhysioResGate (Paper #2 Prototype)

**PhysioResGate** is a hierarchical, OOD precision-gated multimodal regression framework for PPG-based blood glucose level (BGL) estimation across heterogeneous sensing hardware.

## Problem Diagnosed

Cross-dataset OOD transfer (`VitalDB 500 Hz clinical finger PPG → IPS 200 Hz 950 nm finger PPG` and `VitalDB → MUST smartphone camera PPG`) reveals severe **modality-asymmetric covariate shift**:

- **Handcrafted PPG features (39-dim)** shift by **>6,000× in RMS-Z** (`0.47 → 2959.2`) across devices/sampling rates (`VitalDB → IPS`), causing joint trees (`CatBoost HC+Demo`) to suffer negative transfer relative to `Demo-only` (`R² +0.153 vs +0.231`, `Zone A 59.9% vs 72.2%`) and column-attention tabular foundation models (`TabICL`) to collapse (`R² = -3.00`).
- **Pretrained PPG foundation embeddings (`PaPaGei-S`, 10 s @ 125 Hz, 512-dim)** remain virtually domain-invariant across finger pulse oximeters (`RMS-Z 0.73 → 0.95` on `VitalDB → IPS`) while still detecting true sensor-physics breakdown on smartphone camera PPG (`RMS-Z 0.73 → 4.51` on `VitalDB → MUST`).
- **Loss-skewness bias**: under MAE loss on right-skewed intraoperative glucose (`VitalDB`: `mean 6.72` vs `median 6.28`), uncentered L2 residual learners inject `+0.43 mmol/L` systematic bias into OOD fasting cohorts.

## Formulation

Inside each training fold (strictly subject-aware, zero test-set leakage), `PhysioResGateRegressor` fits four hierarchical experts:

1. **Population Anchor** $\mu_0$: training-fold median (MAE) or mean (RMSE), invariant ($g_0 \equiv 1$).
2. **Demographic Prior** $\hat{y}_{\text{demo}}(d)$: `CatBoost(d → y)`, gated by $g_{\text{demo}}(d)$.
3. **Handcrafted-PPG Expert** $\hat{y}_{\text{hc}}(x_{\text{hc}}, d)$: full joint `CatBoost([x_hc, d] → y)` preserving in-domain `PPG × Demo` interactions, gated by $g_{\text{hc}}(x_{\text{hc}}) \cdot g_{\text{demo}}(d)$.
4. **Foundation-PPG Residual Expert** $\hat{y}_{\text{fm}}(e_{\text{fm}}, d) = \hat{y}_{\text{demo}}(d) + \beta_{\text{fm}} r_{\text{fm}}(e_{\text{fm}}, d)$: trained on nested subject-aware out-of-fold residuals $y - \hat{y}_{\text{demo}}^{\text{OOF}}(d)$ with exact closed-form `eigh` LOO-CV Ridge (or FiLM neural ensemble), L1-optimal median residual centering (eliminating right-skew bias), and inner-OOF 1D scale calibration $\beta_{\text{fm}}$, gated by $g_{\text{fm}}(e_{\text{fm}}) \cdot g_{\text{demo}}(d)$.

In-domain simplex weights $\boldsymbol{\pi} = (\pi_{\text{const}}, \pi_{\text{demo}}, \pi_{\text{hc}}, \pi_{\text{fm}})$ are fitted strictly on nested subject-aware inner-OOF predictions. Each modality gate $g_m(x_m) = \exp(-\tau \max(0, \text{excess}_m))$ is calibrated strictly on training-fold RMS-Z and top-16 PCA-Mahalanobis `q99` quantiles (so $g_m = 1$ in-domain with zero tax on high-glucose diabetic tails). Effective reliabilities decay as $\tilde{\pi}_m = \pi_m g_m$, routing smoothly to surviving in-domain modalities under partial shift (`VitalDB → IPS`) and falling back toward $\mu_0$ under total sensor shift (`VitalDB → MUST`).

## Usage (run from `code/`)

```bash
# Cross-dataset OOD ablation (VitalDB -> IPS)
python experiments/proposed/run_ablation.py \
    --cache experiments/ts_encoders/cache/papagei_vitaldb.npz \
    --ood-test-cache experiments/ts_encoders/cache/papagei_IPS.npz \
    --loss mae --fm-expert ridge \
    --save-json results/proposed_final_ood_vitaldb_to_IPS_ridge_mae.json

# Cross-dataset OOD ablation (VitalDB -> MUST)
python experiments/proposed/run_ablation.py \
    --cache experiments/ts_encoders/cache/papagei_vitaldb.npz \
    --ood-test-cache experiments/ts_encoders/cache/papagei_MUST.npz \
    --loss mae --fm-expert ridge \
    --save-json results/proposed_final_ood_vitaldb_to_MUST_ridge_mae.json

# Within-dataset 5x5 LSPO ablations
python experiments/proposed/run_ablation.py \
    --cache experiments/ts_encoders/cache/papagei_IPS.npz \
    --loss mae --fm-expert ridge \
    --save-json results/proposed_final_lspo_IPS_ridge_mae.json

python experiments/proposed/run_ablation.py \
    --cache experiments/ts_encoders/cache/papagei_MUST.npz \
    --loss mae --fm-expert ridge \
    --save-json results/proposed_final_lspo_MUST_ridge_mae.json
```
