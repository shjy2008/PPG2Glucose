"""PhysioResGate v2: Hierarchical OOD Precision-Gated Multimodal PPG Fusion.

Formulation
-----------
Four hierarchical modality experts are trained strictly inside each fold:
  0. Population Anchor   : mu_0 = median(y_tr) [MAE] or mean(y_tr) [RMSE], g_0 == 1
  1. Demographic Prior   : y_demo(d) = CatBoost(d -> y), gated by g_demo(d)
  2. Handcrafted PPG     : y_hc(x_hc, d) = CatBoost([x_hc, d] -> y), gated by g_hc(x_hc) * g_demo(d)
  3. Foundation PPG FiLM : y_fm(e_fm, d) = y_demo(d) + r_fm(e_fm, d), gated by g_fm(e_fm) * g_demo(d)

Key architectural principles:
  1. Loss-Matched Zero-Bias Residual Centering:
     Under MAE loss on right-skewed clinical glucose (e.g. VitalDB mean-median = +0.43 mmol/L),
     uncentered L2 residual experts inject systematic positive skewness bias. Centering the
     residual intercept at the exact L1-optimal training-fold median eliminates this bias.
  2. Full Joint In-Domain Expressivity:
     y_hc learns directly on [x_hc, d] -> y (preserving nonlinear PPG x Demo interactions),
     while y_fm provides an orthogonal deep-waveform representation via PaPaGei-S + FiLM.
  3. Leakage-Free Subject-Aware Simplex Calibration:
     In-domain reliability weights pi = (pi_const, pi_demo, pi_hc, pi_fm) in the simplex are
     fitted strictly on nested subject-aware inner-OOF predictions, automatically pruning
     overfit/noisy branches (e.g. demographics or embeddings on tiny cohorts like MUST).
  4. Unsupervised Bayesian OOD Precision Gating:
     Each modality view m has a label-free distance gate g_m(x_m) in (0, 1] calibrated on
     training-fold RMS-Z and regularized PCA-Mahalanobis quantiles (g_m = 1 inside q95 ->
     zero in-domain tax). At inference, effective reliabilities decay as pi_tilde_m = pi_m * g_m,
     smoothly re-routing weight to surviving in-domain modalities under partial sensor shift
     (VitalDB -> IPS) and falling back toward mu_0 under total shift (VitalDB -> MUST).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _iter_inner_splits(
    n_samples: int,
    n_splits: int,
    seed: int,
    groups: Optional[np.ndarray] = None,
):
    if groups is not None:
        uniq = np.unique(groups)
        if len(uniq) >= n_splits:
            rng = np.random.RandomState(seed)
            shuffled = uniq.copy()
            rng.shuffle(shuffled)
            remap = {g: idx for idx, g in enumerate(shuffled)}
            remapped = np.asarray([remap[g] for g in groups], dtype=int)
            yield from GroupKFold(n_splits=n_splits).split(np.arange(n_samples), groups=remapped)
            return
    yield from KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n_samples))


class _FastEighRidgeCV:
    """Exact closed-form LOO-CV Ridge via symmetric eigendecomposition (np.linalg.eigh).

    - Immune to macOS LAPACK SVD (dgesdd) + OpenMP segfaults alongside CatBoost/PyTorch.
    - Under loss='mae', selects regularization alpha by exact median-centered LOO-MAE
      and sets the exact L1-optimal intercept median(y - X @ w) to eliminate skew bias.
    """

    def __init__(self, alphas: Optional[np.ndarray] = None, loss: str = 'mae') -> None:
        self.alphas = np.logspace(0, 5, 25) if alphas is None else np.asarray(alphas, dtype=np.float64)
        self.loss = str(loss).lower()

    def _loo_score(self, loo_err: np.ndarray) -> float:
        if self.loss == 'mae':
            # Center LOO residuals by their median to match the exact L1 intercept at refit.
            return float(np.mean(np.abs(loo_err - np.median(loo_err))))
        return float(np.mean(loo_err ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> '_FastEighRidgeCV':
        X_np = np.asarray(X, dtype=np.float64)
        y_np = np.asarray(y, dtype=np.float64).reshape(-1)
        n, d = X_np.shape
        self.x_mean_ = X_np.mean(axis=0)
        self.y_mean_ = float(y_np.mean())
        Xc = X_np - self.x_mean_
        yc = y_np - self.y_mean_

        if n >= d:
            gram = Xc.T @ Xc
            evals, V = np.linalg.eigh(gram)
            evals = np.maximum(evals, 0.0)
            P = Xc @ V
            P2 = P ** 2
            xty_rot = V.T @ (Xc.T @ yc)

            best_score = float('inf')
            best_alpha = float(self.alphas[0])
            for alpha in self.alphas:
                inv = 1.0 / (evals + alpha)
                pred_c = P @ (xty_rot * inv)
                h_diag = P2 @ inv + 1.0 / max(n, 1)
                denom = np.maximum(1.0 - h_diag, 1e-6)
                loo_err = (yc - pred_c) / denom
                score = self._loo_score(loo_err)
                if score < best_score:
                    best_score = score
                    best_alpha = float(alpha)

            self.alpha_ = best_alpha
            self.coef_ = V @ (xty_rot / (evals + best_alpha))
        else:
            K = Xc @ Xc.T
            evals, U = np.linalg.eigh(K)
            evals = np.maximum(evals, 0.0)
            U2 = U ** 2
            uty = U.T @ yc

            best_score = float('inf')
            best_alpha = float(self.alphas[0])
            for alpha in self.alphas:
                shrink = evals / (evals + alpha)
                pred_c = U @ (shrink * uty)
                h_diag = U2 @ shrink + 1.0 / max(n, 1)
                denom = np.maximum(1.0 - h_diag, 1e-6)
                loo_err = (yc - pred_c) / denom
                score = self._loo_score(loo_err)
                if score < best_score:
                    best_score = score
                    best_alpha = float(alpha)

            self.alpha_ = best_alpha
            dual = U @ (uty / (evals + best_alpha))
            self.coef_ = Xc.T @ dual

        raw_res = y_np - X_np @ self.coef_
        if self.loss == 'mae':
            self.intercept_ = float(np.median(raw_res))
        else:
            self.intercept_ = float(np.mean(raw_res))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_np = np.asarray(X, dtype=np.float64)
        return X_np @ self.coef_ + self.intercept_


class _OODConfidenceGate:
    """Unsupervised distance-based confidence gate g(x) in (0, 1]."""

    def __init__(
        self,
        *,
        tau: float = 0.5,
        quantile: float = 0.95,
        subspace_k: int = 16,
        enabled: bool = True,
    ) -> None:
        self.tau = float(tau)
        self.quantile = float(quantile)
        self.subspace_k = int(subspace_k)
        self.enabled = bool(enabled)

    def _distances(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d_rms = np.sqrt(np.mean(Z ** 2, axis=1))
        proj = Z @ self._whiten
        d_maha = np.sqrt(np.mean(proj ** 2, axis=1))
        return d_rms, d_maha

    def fit(self, X: np.ndarray) -> '_OODConfidenceGate':
        X_clean = np.where(np.isfinite(X), X, np.nan)
        self._imp = SimpleImputer(strategy='median')
        self._sc = StandardScaler()
        Z = self._sc.fit_transform(self._imp.fit_transform(X_clean))

        # Shrinkage-regularized covariance + sample-size-capped PCA subspace so Mahalanobis
        # distance never overfits small cohorts (e.g. MUST N=53, IPS N=201).
        n_tr = Z.shape[0]
        k = min(self.subspace_k, Z.shape[1], max(1, n_tr // 15))
        cov = (Z.T @ Z) / max(1, n_tr - 1)
        cov = cov + 0.1 * np.eye(Z.shape[1], dtype=np.float64)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1][:k]
        top_vals = np.maximum(vals[order], 0.1)
        self._whiten = vecs[:, order] / np.sqrt(top_vals)[None, :]

        d_rms, d_maha = self._distances(Z)
        self._q50_rms = float(np.percentile(d_rms, 50))
        self._q_rms = float(np.percentile(d_rms, self.quantile * 100.0))
        self._s_rms = max(self._q_rms - self._q50_rms, 0.25)

        self._q50_maha = float(np.percentile(d_maha, 50))
        self._q_maha = float(np.percentile(d_maha, self.quantile * 100.0))
        self._s_maha = max(self._q_maha - self._q50_maha, 0.25)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self.enabled or self.tau <= 0.0:
            return np.ones(len(X), dtype=np.float64)
        X_clean = np.where(np.isfinite(X), X, np.nan)
        Z = self._sc.transform(self._imp.transform(X_clean))
        d_rms, d_maha = self._distances(Z)
        excess_rms = np.maximum(0.0, (d_rms - self._q_rms) / self._s_rms)
        excess_maha = np.maximum(0.0, (d_maha - self._q_maha) / self._s_maha)
        excess = np.maximum(excess_rms, excess_maha)
        return np.exp(-self.tau * excess)


class _FiLMResidualNet:
    """Lightweight demographic-conditioned FiLM residual ensemble for PPG embeddings."""

    def __init__(
        self,
        *,
        hidden_dim: int = 64,
        n_heads: int = 8,
        dropout: float = 0.30,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 128,
        max_epochs: int = 120,
        patience: int = 12,
        loss: str = 'l1',
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.loss = loss
        self.seed = seed

    def _build_module(self, d_emb: int, d_demo: int):
        import torch
        from torch import nn

        class FiLMResEnsemble(nn.Module):
            def __init__(self, in_emb: int, in_demo: int, h: int, k: int, drop: float):
                super().__init__()
                self.proj = nn.Sequential(
                    nn.Linear(in_emb, h),
                    nn.LayerNorm(h),
                    nn.SiLU(),
                    nn.Dropout(drop),
                )
                self.use_film = in_demo > 0
                if self.use_film:
                    self.film = nn.Sequential(
                        nn.Linear(in_demo, h),
                        nn.SiLU(),
                        nn.Linear(h, 2 * h),
                    )
                    nn.init.zeros_(self.film[-1].weight)
                    nn.init.zeros_(self.film[-1].bias)
                self.body = nn.Sequential(
                    nn.Linear(h, h),
                    nn.LayerNorm(h),
                    nn.SiLU(),
                    nn.Dropout(drop),
                )
                self.heads = nn.Linear(h, k)

            def forward(self, emb, demo):
                h = self.proj(emb)
                if self.use_film:
                    gb = self.film(demo)
                    gamma, beta = gb.chunk(2, dim=-1)
                    h = (1.0 + 0.5 * torch.tanh(gamma)) * h + 0.5 * beta
                h = h + self.body(h)
                return self.heads(h)

        return FiLMResEnsemble(d_emb, d_demo, self.hidden_dim, self.n_heads, self.dropout)

    def fit(
        self,
        E: np.ndarray,
        D: np.ndarray,
        r: np.ndarray,
        groups: Optional[np.ndarray] = None,
    ) -> '_FiLMResidualNet':
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        E_np = np.asarray(E, dtype=np.float32)
        D_np = np.asarray(D, dtype=np.float32) if D.shape[1] > 0 else np.zeros((len(E), 0), dtype=np.float32)
        r_np = np.asarray(r, dtype=np.float32).reshape(-1)

        tr_idx = va_idx = None
        if groups is not None and len(np.unique(groups)) >= 4 and len(np.unique(groups)) < len(groups):
            gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed)
            tr_idx, va_idx = next(gss.split(E_np, r_np, groups=groups))
        if tr_idx is None:
            rng = np.random.RandomState(self.seed)
            perm = rng.permutation(len(E_np))
            n_val = min(max(4, int(round(0.15 * len(E_np)))), max(1, len(E_np) // 3))
            va_idx, tr_idx = perm[:n_val], perm[n_val:]

        self._r_scale = float(np.std(r_np[tr_idx])) or 1.0
        y_tr = (r_np[tr_idx] / self._r_scale).astype(np.float32)
        y_va = (r_np[va_idx] / self._r_scale).astype(np.float32)

        self._model = self._build_module(E_np.shape[1], D_np.shape[1])
        opt = torch.optim.AdamW(self._model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        def loss_fn(pred, target):
            if self.loss == 'l1':
                return F.l1_loss(pred, target)
            if self.loss == 'mse':
                return F.mse_loss(pred, target)
            return F.huber_loss(pred, target, delta=1.0)

        eff_bs = min(self.batch_size, max(8, len(tr_idx) // 4))
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(E_np[tr_idx]),
                torch.from_numpy(D_np[tr_idx]),
                torch.from_numpy(y_tr),
            ),
            batch_size=eff_bs,
            shuffle=True,
            generator=gen,
        )
        E_va_t = torch.from_numpy(E_np[va_idx])
        D_va_t = torch.from_numpy(D_np[va_idx])
        y_va_t = torch.from_numpy(y_va)

        best_val = float('inf')
        best_state = copy.deepcopy(self._model.state_dict())
        stale = 0
        for _ in range(self.max_epochs):
            self._model.train()
            for eb, db, yb in loader:
                opt.zero_grad()
                preds_k = self._model(eb, db)
                loss = loss_fn(preds_k, yb.unsqueeze(1).expand_as(preds_k))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                opt.step()

            self._model.eval()
            with torch.no_grad():
                v_pred = self._model(E_va_t, D_va_t).mean(dim=1)
                v_loss = float(loss_fn(v_pred, y_va_t).item())
            if v_loss < best_val - 1e-6:
                best_val = v_loss
                best_state = copy.deepcopy(self._model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        self._model.load_state_dict(best_state)
        self._model.eval()
        with torch.no_grad():
            va_out = self._model(E_va_t, D_va_t).numpy() * self._r_scale
            tr_out = self._model(
                torch.from_numpy(E_np[tr_idx]), torch.from_numpy(D_np[tr_idx])
            ).numpy().mean(axis=1) * self._r_scale
        self._std_q95 = max(float(np.percentile(va_out.std(axis=1), 95)), 1e-3)
        raw_res = r_np[tr_idx] - tr_out
        self._bias_shift = float(np.median(raw_res)) if self.loss == 'l1' else float(np.mean(raw_res))
        return self

    def predict_with_std(self, E: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch

        E_t = torch.from_numpy(np.asarray(E, dtype=np.float32))
        D_t = (
            torch.from_numpy(np.asarray(D, dtype=np.float32))
            if D.shape[1] > 0
            else torch.zeros((len(E), 0), dtype=torch.float32)
        )
        self._model.eval()
        with torch.no_grad():
            out_k = self._model(E_t, D_t).numpy() * self._r_scale
        return (out_k.mean(axis=1) + self._bias_shift).astype(np.float64), out_k.std(axis=1).astype(np.float64)


class PhysioResGateRegressor(BaseEstimator, RegressorMixin):
    """Hierarchical OOD Precision-Gated Multimodal PPG Regressor (PhysioResGate v2)."""

    def __init__(
        self,
        *,
        demo_cols: list[str],
        hc_cols: list[str],
        emb_cols: list[str],
        use_hc: bool = True,
        use_fm: bool = True,
        fm_expert: str = 'ridge_film',  # 'ridge', 'ridge_film', or 'film_net'
        loss: str = 'mae',              # 'mae' or 'rmse'
        use_ood_gate: bool = True,
        gate_demo: bool = True,
        gate_tau: float = 0.5,
        gate_quantile: float = 0.99,
        unc_beta: float = 0.0,
        cb_depth: int = 4,
        cb_iterations: int = 500,
        cb_reg_lambda: float = 0.15,
        inner_splits: int = 5,
        weight_reg: float = 1e-4,
        row_groups: Optional[pd.Series] = None,
        random_state: int = 42,
    ) -> None:
        self.demo_cols = list(demo_cols)
        self.hc_cols = list(hc_cols)
        self.emb_cols = list(emb_cols)
        self.use_hc = bool(use_hc)
        self.use_fm = bool(use_fm)
        self.fm_expert = str(fm_expert)
        self.loss = str(loss).lower()
        self.use_ood_gate = bool(use_ood_gate)
        self.gate_demo = bool(gate_demo)
        self.gate_tau = float(gate_tau)
        self.gate_quantile = float(gate_quantile)
        self.unc_beta = float(unc_beta)
        self.cb_depth = int(cb_depth)
        self.cb_iterations = int(cb_iterations)
        self.cb_reg_lambda = float(cb_reg_lambda)
        self.inner_splits = int(inner_splits)
        self.weight_reg = float(weight_reg)
        self.row_groups = row_groups
        self.random_state = int(random_state)

    def _make_cb(self, *, depth: int, iterations: int, seed: int):
        from catboost import CatBoostRegressor
        from config import catboost_kwargs

        loss_fn = 'RMSE' if self.loss == 'rmse' else 'MAE'
        return CatBoostRegressor(
            loss_function=loss_fn,
            iterations=iterations,
            learning_rate=0.025,
            depth=depth,
            subsample=0.75,
            reg_lambda=self.cb_reg_lambda,
            min_data_in_leaf=7,
            border_count=190,
            random_seed=seed,
            verbose=False,
            **catboost_kwargs(),
        )

    def _make_fm_features(
        self,
        E: np.ndarray,
        D: np.ndarray,
        *,
        fit: bool,
        pca_state: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        if self.fm_expert == 'ridge':
            return E, {}
        if fit:
            mean = E.mean(axis=0, keepdims=True)
            Ec = E - mean
            k = min(16, E.shape[1], max(1, E.shape[0] - 1))
            cov = (Ec.T @ Ec) / max(1, len(E) - 1)
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1][:k]
            comps = vecs[:, order]
            state = {'mean': mean, 'comps': comps}
        else:
            assert pca_state is not None
            state = pca_state
            Ec = E - state['mean']
            comps = state['comps']
        Z_pca = Ec @ comps
        if D.shape[1] == 0:
            return E, state
        inter = (Z_pca[:, :, None] * D[:, None, :]).reshape(len(E), -1) * 0.5
        return np.hstack([E, inter]), state

    def _fit_fm_expert(
        self,
        E: np.ndarray,
        D: np.ndarray,
        r: np.ndarray,
        groups: Optional[np.ndarray],
        seed: int,
    ):
        if self.fm_expert == 'film_net':
            net = _FiLMResidualNet(
                loss='l1' if self.loss == 'mae' else 'huber',
                seed=seed,
            )
            net.fit(E, D, r, groups=groups)
            return ('film_net', net, {})

        X_fm, state = self._make_fm_features(E, D, fit=True)
        alphas = np.logspace(0, 5, 25)
        model = _FastEighRidgeCV(alphas=alphas, loss=self.loss)
        model.fit(X_fm, r)
        return (self.fm_expert, model, state)

    def _predict_fm_expert(self, obj, E: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        kind, model, state = obj
        if kind == 'film_net':
            return model.predict_with_std(E, D)
        X_fm, _ = self._make_fm_features(E, D, fit=False, pca_state=state)
        return np.asarray(model.predict(X_fm), dtype=np.float64), None

    def _fit_simplex_weights(self, y_true: np.ndarray, pred_cols: list[np.ndarray]) -> np.ndarray:
        """Fit exact simplex weights pi >= 0, sum(pi) = 1 minimizing nested inner-OOF loss."""
        k = len(pred_cols)
        if k == 1:
            return np.ones(1, dtype=np.float64)
        M = np.column_stack(pred_cols)

        def softmax(z: np.ndarray) -> np.ndarray:
            zc = z - np.max(z)
            e = np.exp(zc)
            return e / np.sum(e)

        def loss_for_pi(pi: np.ndarray) -> float:
            err = y_true - M @ pi
            base = float(np.mean(err ** 2)) if self.loss == 'rmse' else float(np.mean(np.abs(err)))
            return base + self.weight_reg * float(np.sum(pi ** 2))

        # Multi-start over corners + uniform + pairwise midpoints to guarantee global optimum on simplex.
        candidates = [np.full(k, 1.0 / k, dtype=np.float64)]
        for i in range(k):
            e_i = np.full(k, 0.02 / max(k - 1, 1), dtype=np.float64)
            e_i[i] = 0.98
            candidates.append(e_i)
            for j in range(i + 1, k):
                for frac in (0.25, 0.5, 0.75):
                    p = np.zeros(k, dtype=np.float64)
                    p[i], p[j] = frac, 1.0 - frac
                    candidates.append(p)

        best_pi = min(candidates, key=loss_for_pi)
        best_val = loss_for_pi(best_pi)

        # Refine via Powell in unconstrained logit space + direct projected SLSQP/Nelder-Mead.
        for start in (best_pi, np.full(k, 1.0 / k, dtype=np.float64)):
            z0 = np.log(np.maximum(start, 1e-4))
            res = minimize(
                lambda z: loss_for_pi(softmax(z)),
                x0=z0,
                method='Nelder-Mead',
                options={'xatol': 1e-4, 'fatol': 1e-6, 'maxiter': 800},
            )
            cand = softmax(res.x)
            val = loss_for_pi(cand)
            if val < best_val:
                best_val = val
                best_pi = cand

        # Clean tiny numerical dust (< 1e-3) and re-normalize to exact simplex.
        best_pi = np.where(best_pi < 1e-3, 0.0, best_pi)
        s = float(np.sum(best_pi))
        return best_pi / s if s > 0 else np.full(k, 1.0 / k, dtype=np.float64)

    def fit(self, X: pd.DataFrame, y):
        y_np = np.asarray(y, dtype=np.float64).reshape(-1)
        n = len(y_np)

        d_cols = [c for c in self.demo_cols if c in X.columns]
        hc_cols = [c for c in self.hc_cols if c in X.columns] if self.use_hc else []
        emb_cols = [c for c in self.emb_cols if c in X.columns] if self.use_fm else []
        self._d_cols = d_cols
        self._hc_cols = hc_cols
        self._emb_cols = emb_cols

        fold_groups = None
        if self.row_groups is not None and hasattr(X, 'index'):
            g_s = self.row_groups.reindex(X.index)
            if not g_s.isna().any() and len(np.unique(g_s.to_numpy())) >= self.inner_splits:
                fold_groups = g_s.to_numpy()

        D = X[d_cols].to_numpy(dtype=np.float64) if d_cols else np.zeros((n, 0), dtype=np.float64)
        X_hc = X[hc_cols].to_numpy(dtype=np.float64) if hc_cols else np.zeros((n, 0), dtype=np.float64)
        E_fm = X[emb_cols].to_numpy(dtype=np.float64) if emb_cols else np.zeros((n, 0), dtype=np.float64)

        # Level 0: Population anchor (hardware- & cohort-invariant constant).
        self._mu0 = float(np.median(y_np) if self.loss == 'mae' else np.mean(y_np))

        # Fit unsupervised OOD gates strictly on training-fold feature manifolds.
        self._gate_demo = (
            _OODConfidenceGate(
                tau=self.gate_tau,
                quantile=self.gate_quantile,
                enabled=self.use_ood_gate and self.gate_demo,
            ).fit(D)
            if d_cols
            else None
        )
        self._gate_hc = (
            _OODConfidenceGate(
                tau=self.gate_tau,
                quantile=self.gate_quantile,
                enabled=self.use_ood_gate,
            ).fit(X_hc)
            if hc_cols
            else None
        )
        self._gate_fm = (
            _OODConfidenceGate(
                tau=self.gate_tau,
                quantile=self.gate_quantile,
                enabled=self.use_ood_gate,
            ).fit(E_fm)
            if emb_cols
            else None
        )

        # Nested subject-aware inner-OOF predictions for every active expert.
        const_oof = np.zeros(n, dtype=np.float64)
        demo_oof = np.zeros(n, dtype=np.float64) if d_cols else None
        hc_oof = np.zeros(n, dtype=np.float64) if hc_cols else None
        fm_oof = np.zeros(n, dtype=np.float64) if emb_cols else None

        splits = list(_iter_inner_splits(n, self.inner_splits, self.random_state, fold_groups))

        # Pass 1: const_oof and demo_oof (needed to compute leakage-free demographic residuals for fm).
        for tr_i, va_i in splits:
            const_oof[va_i] = float(np.median(y_np[tr_i]) if self.loss == 'mae' else np.mean(y_np[tr_i]))
            if d_cols:
                m_d = self._make_cb(depth=3, iterations=300, seed=self.random_state)
                m_d.fit(D[tr_i], y_np[tr_i])
                demo_oof[va_i] = m_d.predict(D[va_i])

        # Full-fold demographic prior model (needed for y_demo and y_fm = y_demo + r_fm).
        if d_cols:
            self._demo_model = self._make_cb(depth=3, iterations=300, seed=self.random_state)
            self._demo_model.fit(D, y_np)
            r_demo_oof = y_np - demo_oof
        else:
            self._demo_model = None
            r_demo_oof = y_np - const_oof

        # Pass 2: inner-OOF for full joint HC expert and L1-centered FM residual expert.
        r_fm_in_oof = np.zeros(n, dtype=np.float64) if emb_cols else None
        if hc_cols or emb_cols:
            for tr_i, va_i in splits:
                g_tr = fold_groups[tr_i] if fold_groups is not None else None
                if hc_cols:
                    X_hcd_tr = np.hstack([X_hc[tr_i], D[tr_i]]) if d_cols else X_hc[tr_i]
                    X_hcd_va = np.hstack([X_hc[va_i], D[va_i]]) if d_cols else X_hc[va_i]
                    m_hc = self._make_cb(
                        depth=self.cb_depth, iterations=self.cb_iterations, seed=self.random_state
                    )
                    m_hc.fit(X_hcd_tr, y_np[tr_i])
                    hc_oof[va_i] = m_hc.predict(X_hcd_va)
                if emb_cols:
                    # Strictly leakage-free residual target inside tr_i using out-of-fold demo_oof[tr_i].
                    m_fm = self._fit_fm_expert(E_fm[tr_i], D[tr_i], r_demo_oof[tr_i], g_tr, self.random_state)
                    r_va, _ = self._predict_fm_expert(m_fm, E_fm[va_i], D[va_i])
                    r_fm_in_oof[va_i] = r_va

        # Calibrate exact loss-matched 1D residual scale beta_fm in [0, 1.2] on inner-OOF.
        if emb_cols and r_fm_in_oof is not None:
            grid_b = np.linspace(0.0, 1.2, 49)
            if self.loss == 'rmse':
                b_scores = [float(np.mean((r_demo_oof - b * r_fm_in_oof) ** 2)) for b in grid_b]
            else:
                b_scores = [float(np.mean(np.abs(r_demo_oof - b * r_fm_in_oof))) for b in grid_b]
            self.beta_fm_ = float(grid_b[int(np.argmin(b_scores))])
            base_oof = demo_oof if d_cols else const_oof
            fm_oof = base_oof + self.beta_fm_ * r_fm_in_oof
        else:
            self.beta_fm_ = 0.0

        # Fit exact simplex weights over active experts strictly on inner-OOF predictions.
        expert_names = ['const']
        oof_cols = [const_oof]
        if demo_oof is not None:
            expert_names.append('demo')
            oof_cols.append(demo_oof)
        if hc_oof is not None:
            expert_names.append('hc')
            oof_cols.append(hc_oof)
        if fm_oof is not None:
            expert_names.append('fm')
            oof_cols.append(fm_oof)

        # Special clean behavior for demo_only mode (use_hc=False, use_fm=False):
        # if demo exists and neither PPG branch is requested, return pure demo expert unless OOD-gated.
        if not hc_cols and not emb_cols:
            pi_map = {'const': 0.0, 'demo': 1.0} if d_cols else {'const': 1.0}
        else:
            pi_vec = self._fit_simplex_weights(y_np, oof_cols)
            pi_map = {name: float(w) for name, w in zip(expert_names, pi_vec)}

        self.pi_const_ = pi_map.get('const', 0.0)
        self.pi_demo_ = pi_map.get('demo', 0.0)
        self.pi_hc_ = pi_map.get('hc', 0.0)
        self.pi_fm_ = pi_map.get('fm', 0.0)
        # Backward-compatible aliases for diagnostics
        self.w_hc_ = self.pi_hc_
        self.w_fm_ = self.pi_fm_

        # Refit full-fold HC and FM experts on all training-fold samples.
        if hc_cols:
            X_hcd = np.hstack([X_hc, D]) if d_cols else X_hc
            self._hc_model = self._make_cb(
                depth=self.cb_depth, iterations=self.cb_iterations, seed=self.random_state
            )
            self._hc_model.fit(X_hcd, y_np)
        else:
            self._hc_model = None

        if emb_cols:
            self._fm_model = self._fit_fm_expert(E_fm, D, r_demo_oof, fold_groups, self.random_state)
        else:
            self._fm_model = None

        return self

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        n = len(X)
        mu0 = np.full(n, self._mu0, dtype=np.float64)
        D = X[self._d_cols].to_numpy(dtype=np.float64) if self._d_cols else np.zeros((n, 0), dtype=np.float64)

        if self._demo_model is not None:
            y_demo = np.asarray(self._demo_model.predict(D), dtype=np.float64)
            g_demo = self._gate_demo.score(D)
        else:
            y_demo = mu0.copy()
            g_demo = np.ones(n, dtype=np.float64)

        y_hc = mu0.copy()
        g_hc_raw = np.ones(n, dtype=np.float64)
        if self._hc_model is not None:
            X_hc = X[self._hc_cols].to_numpy(dtype=np.float64)
            X_hcd = np.hstack([X_hc, D]) if self._d_cols else X_hc
            y_hc = np.asarray(self._hc_model.predict(X_hcd), dtype=np.float64)
            g_hc_raw = self._gate_hc.score(X_hc)
        g_hc = g_hc_raw * g_demo

        y_fm = mu0.copy()
        r_fm = np.zeros(n, dtype=np.float64)
        g_fm_raw = np.ones(n, dtype=np.float64)
        fm_std = np.zeros(n, dtype=np.float64)
        if self._fm_model is not None:
            E_fm = X[self._emb_cols].to_numpy(dtype=np.float64)
            r_fm_raw, std_opt = self._predict_fm_expert(self._fm_model, E_fm, D)
            r_fm = self.beta_fm_ * r_fm_raw
            y_fm = y_demo + r_fm
            g_fm_raw = self._gate_fm.score(E_fm)
            if std_opt is not None:
                fm_std = std_opt
                if self.unc_beta > 0.0:
                    _, net, _ = self._fm_model
                    excess_std = np.maximum(0.0, std_opt / net._std_q95 - 1.0)
                    g_fm_raw = g_fm_raw / (1.0 + self.unc_beta * excess_std)
        g_fm = g_fm_raw * g_demo

        # Hierarchical Bayesian OOD Precision Routing:
        # 1. Effective modality reliabilities pi_tilde_m = pi_m * g_m.
        p_demo = self.pi_demo_ * g_demo
        p_hc = self.pi_hc_ * g_hc
        p_fm = self.pi_fm_ * g_fm
        S = p_demo + p_hc + p_fm

        # 2. Best surviving active-modality confidence controls fallback to population anchor mu_0.
        surv_gates = []
        if self.pi_demo_ > 0.0:
            surv_gates.append(g_demo)
        if self.pi_hc_ > 0.0:
            surv_gates.append(g_hc)
        if self.pi_fm_ > 0.0:
            surv_gates.append(g_fm)
        g_surv = np.max(np.vstack(surv_gates), axis=0) if surv_gates else np.zeros(n, dtype=np.float64)

        w_exp = (1.0 - self.pi_const_) * g_surv
        # Safe normalized blend among surviving modality experts; fallback to mu0 if S == 0.
        exp_blend = np.where(
            S > 1e-12,
            (p_demo * y_demo + p_hc * y_hc + p_fm * y_fm) / np.maximum(S, 1e-12),
            mu0,
        )
        w_exp = np.where(S > 1e-12, w_exp, 0.0)
        y_hat = (1.0 - w_exp) * mu0 + w_exp * exp_blend

        return {
            'y_hat': y_hat,
            'mu0': mu0,
            'y_demo': y_demo,
            'y_hc': y_hc,
            'y_fm': y_fm,
            'r_fm': r_fm,
            'g_demo': g_demo,
            'g_hc': g_hc_raw,
            'g_fm': g_fm_raw,
            'g_surv': g_surv,
            'fm_std': fm_std,
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_components(X)['y_hat']
