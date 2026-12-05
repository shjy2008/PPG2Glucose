"""PhysioResGate v3: Unified Log-BGL, SQI-Foundation, Bidirectional OOD-Gated Regressor.

Unifies four validated components into ONE clean, zero-special-case model:
  1. Clinical Log-BGL Target Space (log(y)) — matches log-normal glucose skewness and
     clinical relative-error metrics (Clarke Zone A ±20%, MARD); uses exact inverse
     exp(z) under MAE and Duan's non-parametric smearing estimator under RMSE.
  2. Zero-Parameter Physiological SQI-Weighted Chunk Pooling on frozen PaPaGei-S
     embeddings (cardiac band ratio + autocorrelation periodicity - spike kurtosis).
  3. Bidirectional Unsupervised Manifold Gate (RMS-Z + PCA-16 Mahalanobis, q99):
     - Training-time (Backward): gates cross-cohort foundation prior transfer from a
       large source cohort (e.g. VitalDB 7506) into a small target cohort — opens when
       sensor physics match (IPS, mean g = 0.999) and blocks negative transfer when
       imaging modality breaks (smartphone camera MUST, mean g = 0.62).
     - Inference-time (Forward, batch_size=1 online): routes cleanly via
           z_ppg = g_hc * z_in + (1 - g_hc) * z_fm
           z_hat = (1 - g_surv) * mu0 + g_surv * z_ppg,  g_surv = max(g_hc, g_fm)
       guaranteeing zero in-domain dilution, surgical shutdown of 6,000x shifted HC
       features under partial OOD, and graceful contraction to mu0 under total OOD.
  4. Zero-Dilution In-Domain Residual Enhancement — never mixes weak y_demo back into
     y_hc in-domain; selects strictly via regularized nested subject-aware inner-OOF.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.proposed.resgate import (  # noqa: E402
    _FastEighRidgeCV,
    _OODConfidenceGate,
    _iter_inner_splits,
)


def _impute_scale_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X64 = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
    med = np.nanmedian(X64, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isnan(X64), med, X64)
    mu = X_imp.mean(axis=0)
    sd = X_imp.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (X_imp - mu) / sd, med, mu, sd


def _impute_scale_apply(X: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    X64 = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
    X_imp = np.where(np.isnan(X64), med, X64)
    return (X_imp - mu) / sd


def _loss_val(y_true: np.ndarray, y_pred: np.ndarray, loss: str) -> float:
    err = y_true - y_pred
    return float(np.mean(err ** 2)) if loss == 'rmse' else float(np.mean(np.abs(err)))


def _paired_improve_tstat(
    y_true: np.ndarray,
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
    loss: str,
    groups: Optional[np.ndarray] = None,
) -> float:
    """One-sided subject-clustered paired t-statistic for loss(base) - loss(cand) > 0."""
    lb = (y_true - base_pred) ** 2 if loss == 'rmse' else np.abs(y_true - base_pred)
    lc = (y_true - cand_pred) ** 2 if loss == 'rmse' else np.abs(y_true - cand_pred)
    diff = lb - lc
    if groups is not None:
        uniq, inv = np.unique(groups, return_inverse=True)
        if len(uniq) >= 5 and len(uniq) < len(diff):
            sums = np.bincount(inv, weights=diff)
            cnts = np.bincount(inv)
            diff = sums / np.maximum(cnts, 1)
    if len(diff) < 5:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(diff) / (sd / np.sqrt(len(diff))))


class SourceFoundationPrior:
    """Domain-invariant PPG foundation prior trained strictly on a large source cohort."""

    def __init__(
        self,
        *,
        loss: str = 'mae',
        target_space: str = 'log',
        gate_tau: float = 0.5,
        gate_quantile: float = 0.99,
        seed: int = 42,
    ) -> None:
        self.loss = loss.lower()
        self.target_space = target_space.lower()
        self.gate_tau = float(gate_tau)
        self.gate_quantile = float(gate_quantile)
        self.seed = int(seed)

    def fit(
        self,
        *,
        E_src: np.ndarray,
        D_src: np.ndarray,
        y_src: np.ndarray,
        groups_src: Optional[np.ndarray] = None,
        cb_factory=None,
    ) -> 'SourceFoundationPrior':
        z_src = np.log(np.maximum(y_src, 1.0)) if self.target_space == 'log' else y_src.astype(np.float64)
        E_sc, self._e_med, self._e_mu, self._e_sd = _impute_scale_fit(E_src)
        D_sc, _, _, _ = _impute_scale_fit(D_src)

        self._src_gate = _OODConfidenceGate(
            tau=self.gate_tau, quantile=self.gate_quantile, enabled=True
        ).fit(E_sc)

        # Subject-aware OOF demographic prior strictly inside source cohort.
        demo_oof = np.zeros(len(z_src), dtype=np.float64)
        for itr, iva in _iter_inner_splits(len(z_src), 5, self.seed, groups_src):
            md = cb_factory(depth=3, iterations=300, seed=self.seed).fit(D_sc[itr], z_src[itr])
            demo_oof[iva] = md.predict(D_sc[iva])
        r_src = z_src - demo_oof

        self._ridge_res = _FastEighRidgeCV(loss=self.loss).fit(E_sc, r_src)
        self._ridge_raw = _FastEighRidgeCV(loss=self.loss).fit(E_sc, z_src)
        return self

    def compatibility(self, E_tgt: np.ndarray) -> float:
        """Unsupervised mean manifold confidence of target cohort under source FM gate."""
        E_sc = _impute_scale_apply(E_tgt, self._e_med, self._e_mu, self._e_sd)
        return float(np.mean(self._src_gate.score(E_sc)))

    def predict_priors(self, E_tgt: np.ndarray) -> np.ndarray:
        """Return (N, 2) domain-invariant source predictions [r_src_res, r_src_raw]."""
        E_sc = _impute_scale_apply(E_tgt, self._e_med, self._e_mu, self._e_sd)
        return np.column_stack([self._ridge_res.predict(E_sc), self._ridge_raw.predict(E_sc)])


class PhysioResGateV3:
    """Unified PhysioResGate v3 regressor operating on (D, X_hc, E_fm) arrays."""

    def __init__(
        self,
        *,
        dataset_name: str = 'IPS',
        loss: str = 'mae',               # 'mae' or 'rmse'
        target_space: str = 'log',       # 'log' or 'linear'
        use_hc: bool = True,
        use_fm: bool = True,
        use_ood_gate: bool = True,
        use_source_transfer: bool = True,
        gate_tau: float = 0.5,
        gate_quantile: float = 0.99,
        transfer_compat_thresh: float = 0.90,
        min_tstat: float = 1.65,         # one-sided p < 0.05 subject-clustered inner-OOF gate
        inner_splits: int = 5,
        seed: int = 42,
    ) -> None:
        self.dataset_name = dataset_name
        self.loss = loss.lower()
        self.target_space = target_space.lower()
        self.use_hc = bool(use_hc)
        self.use_fm = bool(use_fm)
        self.use_ood_gate = bool(use_ood_gate)
        self.use_source_transfer = bool(use_source_transfer)
        self.gate_tau = float(gate_tau)
        self.gate_quantile = float(gate_quantile)
        self.transfer_compat_thresh = float(transfer_compat_thresh)
        self.min_tstat = float(min_tstat)
        self.inner_splits = int(inner_splits)
        self.seed = int(seed)

    def _make_cb(self, *, depth: Optional[int] = None, iterations: Optional[int] = None, seed: Optional[int] = None):
        from catboost import CatBoostRegressor
        import train_catboost
        from config import catboost_kwargs

        params = dict(train_catboost.load_params(self.dataset_name))
        if depth is not None:
            params['depth'] = depth
        if iterations is not None:
            params['iterations'] = iterations
        return CatBoostRegressor(
            loss_function='RMSE' if self.loss == 'rmse' else 'MAE',
            random_seed=self.seed if seed is None else seed,
            verbose=False,
            **params,
            **catboost_kwargs(),
        )

    def _to_z(self, y: np.ndarray) -> np.ndarray:
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)
        if self.target_space == 'log':
            return np.log(np.maximum(y64, 1.0))
        return y64

    def _from_z(self, z: np.ndarray, smearing: float = 1.0) -> np.ndarray:
        if self.target_space == 'log':
            return np.exp(np.clip(z, -2.0, 5.0)) * smearing
        return z

    def fit(
        self,
        *,
        D: np.ndarray,
        X_hc: np.ndarray,
        E_fm: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        source_prior: Optional[SourceFoundationPrior] = None,
    ) -> 'PhysioResGateV3':
        y_np = np.asarray(y, dtype=np.float64).reshape(-1)
        z_np = self._to_z(y_np)
        n = len(z_np)

        use_g = groups if (groups is not None and len(np.unique(groups)) >= self.inner_splits and len(np.unique(groups)) < n) else None

        self._has_demo = D.shape[1] > 0
        self._has_hc = self.use_hc and X_hc.shape[1] > 0
        self._has_fm = self.use_fm and E_fm.shape[1] > 0

        if self._has_demo:
            D_sc, self._d_med, self._d_mu, self._d_sd = _impute_scale_fit(D)
        else:
            D_sc = np.zeros((n, 0), dtype=np.float64)

        if self._has_hc:
            H_sc, self._h_med, self._h_mu, self._h_sd = _impute_scale_fit(X_hc)
            self._gate_hc = _OODConfidenceGate(
                tau=self.gate_tau, quantile=self.gate_quantile, enabled=self.use_ood_gate
            ).fit(H_sc)
        else:
            H_sc = np.zeros((n, 0), dtype=np.float64)
            self._gate_hc = None

        if self._has_fm:
            E_sc, self._e_med, self._e_mu, self._e_sd = _impute_scale_fit(E_fm)
            self._gate_fm = _OODConfidenceGate(
                tau=self.gate_tau, quantile=self.gate_quantile, enabled=self.use_ood_gate
            ).fit(E_sc)
        else:
            E_sc = np.zeros((n, 0), dtype=np.float64)
            self._gate_fm = None

        # Direction A: Bidirectional Unsupervised Gated Cross-Cohort Transfer.
        self._source_prior = None
        self.src_compat_ = 0.0
        self.transfer_active_ = False
        S_tr = np.zeros((n, 0), dtype=np.float64)
        if self.use_source_transfer and source_prior is not None and self._has_fm:
            self.src_compat_ = source_prior.compatibility(E_fm)
            if self.src_compat_ >= self.transfer_compat_thresh:
                self._source_prior = source_prior
                self.transfer_active_ = True
                raw_s = source_prior.predict_priors(E_fm)
                self._s_loc = np.median(raw_s, axis=0) if self.loss == 'mae' else np.mean(raw_s, axis=0)
                S_tr = raw_s - self._s_loc

        # Level 0: Population anchor in z-space.
        self._mu0 = float(np.median(z_np) if self.loss == 'mae' else np.mean(z_np))

        splits = list(_iter_inner_splits(n, self.inner_splits, self.seed, use_g))

        # Level 1: Subject-aware inner-OOF Demographic Prior (falls back safely to mu0 if
        # demographics overfit on tiny cohorts, e.g. MUST where Demo-only R2 = -0.42 < 0).
        const_oof = np.zeros(n, dtype=np.float64)
        for itr, iva in splits:
            const_oof[iva] = float(np.median(z_np[itr]) if self.loss == 'mae' else np.mean(z_np[itr]))

        demo_oof = const_oof.copy()
        self._demo_model = None
        if self._has_demo:
            raw_demo_oof = np.zeros(n, dtype=np.float64)
            for itr, iva in splits:
                md = self._make_cb(depth=3, iterations=300).fit(D_sc[itr], z_np[itr])
                raw_demo_oof[iva] = md.predict(D_sc[iva])
            # In pure demo_only mode always keep demo; otherwise only use demo prior if it beats const!
            if (not self._has_hc and not self._has_fm) or (_loss_val(z_np, raw_demo_oof, self.loss) < _loss_val(z_np, const_oof, self.loss)):
                demo_oof = raw_demo_oof
                self._demo_model = self._make_cb(depth=3, iterations=300).fit(D_sc, z_np)
        r_demo_oof = z_np - demo_oof

        # Level 2: Full joint Handcrafted-PPG (+ Demo + gated cross-cohort source prior) Expert.
        hc_oof = None
        if self._has_hc:
            parts = [H_sc]
            if self._has_demo:
                parts.append(D_sc)
            if self.transfer_active_:
                parts.append(S_tr)
            X_hcd = np.hstack(parts)
            hc_oof = np.zeros(n, dtype=np.float64)
            for itr, iva in splits:
                hc_oof[iva] = self._make_cb().fit(X_hcd[itr], z_np[itr]).predict(X_hcd[iva])
            self._hc_model = self._make_cb().fit(X_hcd, z_np)
        else:
            self._hc_model = None

        # Level 3: Standalone Foundation-PPG Residual Expert (on y - y_demo, OOD survivor!).
        fm_oof = None
        self.beta_fm_ = 0.0
        if self._has_fm:
            r_fm_oof = np.zeros(n, dtype=np.float64)
            for itr, iva in splits:
                r_fm_oof[iva] = _FastEighRidgeCV(loss=self.loss).fit(E_sc[itr], r_demo_oof[itr]).predict(E_sc[iva])
            grid_b = np.linspace(0.0, 1.2, 49)
            b_scores = [_loss_val(r_demo_oof, b * r_fm_oof, self.loss) for b in grid_b]
            self.beta_fm_ = float(grid_b[int(np.argmin(b_scores))])
            fm_oof = demo_oof + self.beta_fm_ * r_fm_oof
            self._fm_prior_model = _FastEighRidgeCV(loss=self.loss).fit(E_sc, r_demo_oof)
        else:
            self._fm_prior_model = None

        # Level 4: Zero-Dilution In-Domain Residual Enhancement (strictly validated on inner-OOF!).
        self.id_mode_ = 'hc_only'
        self.id_weight_ = 0.0
        self._fm_ortho_model = None
        z_in_oof = demo_oof

        if self._has_hc and self._has_fm:
            best_loss = _loss_val(z_np, hc_oof, self.loss)
            z_in_oof = hc_oof

            # Option A: Convex blend of z_hc and z_fm (ONLY if z_fm genuinely beats z_demo AND
            # passes subject-clustered paired t-test >= min_tstat over z_hc -> zero small-N dilution!).
            t_fm_demo = _paired_improve_tstat(z_np, demo_oof, fm_oof, self.loss, use_g)
            if t_fm_demo >= self.min_tstat:
                grid_w = np.linspace(0.0, 0.5, 26)
                w_losses = [_loss_val(z_np, (1.0 - w) * hc_oof + w * fm_oof, self.loss) for w in grid_w]
                w_idx = int(np.argmin(w_losses))
                cand_a = (1.0 - grid_w[w_idx]) * hc_oof + grid_w[w_idx] * fm_oof
                if (
                    grid_w[w_idx] > 0.0
                    and w_losses[w_idx] < best_loss
                    and _paired_improve_tstat(z_np, hc_oof, cand_a, self.loss, use_g) >= self.min_tstat
                ):
                    best_loss = w_losses[w_idx]
                    self.id_mode_ = 'blend_fm'
                    self.id_weight_ = float(grid_w[w_idx])
                    z_in_oof = cand_a

            # Option B: Pure orthogonal residual on top of z_hc (zero y_demo dilution, t-test gated!).
            res_hc = z_np - hc_oof
            ro_oof = np.zeros(n, dtype=np.float64)
            for itr, iva in splits:
                ro_oof[iva] = _FastEighRidgeCV(loss=self.loss).fit(E_sc[itr], res_hc[itr]).predict(E_sc[iva])
            grid_a = np.linspace(0.0, 0.8, 33)
            a_losses = [_loss_val(z_np, hc_oof + a * ro_oof, self.loss) for a in grid_a]
            a_idx = int(np.argmin(a_losses))
            cand_b = hc_oof + grid_a[a_idx] * ro_oof
            if (
                grid_a[a_idx] > 0.0
                and a_losses[a_idx] < best_loss
                and _paired_improve_tstat(z_np, hc_oof, cand_b, self.loss, use_g) >= self.min_tstat
            ):
                best_loss = a_losses[a_idx]
                self.id_mode_ = 'ortho_add'
                self.id_weight_ = float(grid_a[a_idx])
                self._fm_ortho_model = _FastEighRidgeCV(loss=self.loss).fit(E_sc, res_hc)
                z_in_oof = cand_b
        elif self._has_hc:
            self.id_mode_ = 'hc_only'
            z_in_oof = hc_oof
        elif self._has_fm:
            self.id_mode_ = 'fm_only'
            z_in_oof = fm_oof

        # Duan's non-parametric smearing factor strictly for log+RMSE unbiased mean recovery.
        if self.target_space == 'log' and self.loss == 'rmse':
            self._smearing_in = float(np.mean(np.exp(np.clip(z_np - z_in_oof, -3.0, 3.0))))
            fm_ref = fm_oof if fm_oof is not None else demo_oof
            self._smearing_fm = float(np.mean(np.exp(np.clip(z_np - fm_ref, -3.0, 3.0))))
        else:
            self._smearing_in = 1.0
            self._smearing_fm = 1.0

        return self

    def predict_components(
        self,
        *,
        D: np.ndarray,
        X_hc: np.ndarray,
        E_fm: np.ndarray,
    ) -> dict[str, np.ndarray]:
        n = len(D) if len(D) else (len(X_hc) if len(X_hc) else len(E_fm))
        mu0 = np.full(n, self._mu0, dtype=np.float64)

        if self._has_demo:
            D_sc = _impute_scale_apply(D, self._d_med, self._d_mu, self._d_sd)
        else:
            D_sc = np.zeros((n, 0), dtype=np.float64)

        if self._has_demo and self._demo_model is not None:
            z_demo = np.asarray(self._demo_model.predict(D_sc), dtype=np.float64)
        else:
            z_demo = mu0.copy()

        if self._has_fm and self._fm_prior_model is not None:
            E_sc = _impute_scale_apply(E_fm, self._e_med, self._e_mu, self._e_sd)
            r_fm = self.beta_fm_ * self._fm_prior_model.predict(E_sc)
            z_fm = z_demo + r_fm
            g_fm = self._gate_fm.score(E_sc)
        else:
            E_sc = np.zeros((n, 0), dtype=np.float64)
            z_fm = z_demo.copy()
            g_fm = np.ones(n, dtype=np.float64)

        if self._has_hc and self._hc_model is not None:
            H_sc = _impute_scale_apply(X_hc, self._h_med, self._h_mu, self._h_sd)
            parts = [H_sc]
            if self._has_demo:
                parts.append(D_sc)
            if self.transfer_active_ and self._source_prior is not None:
                S_te = self._source_prior.predict_priors(E_fm) - self._s_loc
                parts.append(S_te)
            z_hc = np.asarray(self._hc_model.predict(np.hstack(parts)), dtype=np.float64)
            g_hc = self._gate_hc.score(H_sc)
        else:
            z_hc = z_demo.copy()
            g_hc = np.zeros(n, dtype=np.float64)

        # In-domain composite z_in (zero y_demo dilution!).
        if self.id_mode_ == 'blend_fm':
            z_in = (1.0 - self.id_weight_) * z_hc + self.id_weight_ * z_fm
        elif self.id_mode_ == 'ortho_add' and self._fm_ortho_model is not None:
            z_in = z_hc + self.id_weight_ * self._fm_ortho_model.predict(E_sc)
        elif self.id_mode_ == 'fm_only':
            z_in = z_fm
        else:
            z_in = z_hc

        # Forward Unsupervised OOD Precision Routing (batch_size = 1 online!).
        if self._has_hc and self._has_fm:
            z_ppg = g_hc * z_in + (1.0 - g_hc) * z_fm
            g_surv = np.maximum(g_hc, g_fm)
            smear = g_hc * self._smearing_in + (1.0 - g_hc) * self._smearing_fm
        elif self._has_hc:
            z_ppg = z_in
            g_surv = g_hc
            smear = self._smearing_in
        elif self._has_fm:
            z_ppg = z_fm
            g_surv = g_fm
            smear = self._smearing_fm
        else:
            z_ppg = z_demo
            g_surv = np.ones(n, dtype=np.float64)
            smear = 1.0

        z_hat = (1.0 - g_surv) * mu0 + g_surv * z_ppg
        y_hat = self._from_z(z_hat, smearing=smear)
        return {
            'y_hat': y_hat,
            'z_hat': z_hat,
            'g_hc': g_hc,
            'g_fm': g_fm,
            'g_surv': g_surv,
        }

    def predict(self, *, D: np.ndarray, X_hc: np.ndarray, E_fm: np.ndarray) -> np.ndarray:
        return self.predict_components(D=D, X_hc=X_hc, E_fm=E_fm)['y_hat']
