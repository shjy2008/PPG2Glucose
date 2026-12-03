"""Train and evaluate TabM (Yandex Research, ICLR 2025) under the unified protocol.

Wraps ``tabm.TabM`` (with optional ``rtdl_num_embeddings.PiecewiseLinearEmbeddings``)
in a scikit-learn-compatible regressor so it runs through the exact same
leakage-aware CV splits (LSPO / STTS / PAS / RTTS) and OOD evaluator as CatBoost.

Examples (run from code/):
  python experiments/tabular/train_tabm.py --dataset IPS
  python experiments/tabular/train_tabm.py --dataset MUST
  python experiments/tabular/train_tabm.py --dataset vitaldb --device cuda
  python experiments/tabular/train_tabm.py --dataset vitaldb --loss l1 --device cuda
  python experiments/tabular/train_tabm.py --dataset IPS --seeds 42   # quick 1-seed check
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path
from typing import Optional

if sys.platform == 'darwin':
    # Pre-import torch before sklearn/scipy so PyTorch initializes OpenMP cleanly
    # with full CPU threads instead of segfaulting against sklearn's libomp.
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    try:
        import torch as _torch  # noqa: F401
    except ImportError:
        pass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import QuantileTransformer

_TABULAR_DIR = Path(__file__).resolve().parent
if str(_TABULAR_DIR) not in sys.path:
    sys.path.insert(0, str(_TABULAR_DIR))

import common  # noqa: E402

DEFAULT_PARAMS = {
    'arch_type': 'tabm',
    'k': 32,
    'n_blocks': 3,
    'd_block': 256,
    'dropout': 0.15,
    'lr': 2e-3,
    'weight_decay': 3e-4,
    'batch_size': 128,
    'max_epochs': 200,
    'patience': 16,
    'val_fraction': 0.15,
    'loss': 'huber',          # 'huber', 'l1' (MAE), or 'mse'
    'preprocess': 'quantile', # 'quantile' (recommended by TabM paper) or 'standard'
    'use_ple': 'auto',        # 'auto', True, or False (requires rtdl_num_embeddings)
    'n_bins': 48,
    'd_embedding': 16,
}

# Dataset-specific defaults scaled to sample count (MUST=67, IPS=258, VitalDB=7506).
DATASET_PARAMS = {
    'IPS': {
        'arch_type': 'tabm-mini',
        'n_blocks': 2,
        'd_block': 128,
        'dropout': 0.20,
        'batch_size': 32,
        'n_bins': 16,
    },
    'MUST': {
        'arch_type': 'tabm-mini',
        'n_blocks': 2,
        'd_block': 128,
        'dropout': 0.25,
        'batch_size': 16,
        'use_ple': False,
    },
    'vitaldb': {
        'arch_type': 'tabm',
        'n_blocks': 3,
        'd_block': 256,
        'dropout': 0.15,
        'batch_size': 256,
        'patience': 12,
        'n_bins': 48,
    },
    'Hb_PPG': {
        'arch_type': 'tabm-mini',
        'n_blocks': 2,
        'd_block': 128,
        'dropout': 0.20,
        'batch_size': 32,
        'n_bins': 16,
    },
}


class TabMRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn-compatible wrapper around Yandex Research's ``tabm.TabM``."""

    def __init__(
        self,
        *,
        arch_type: str = 'tabm',
        k: int = 32,
        n_blocks: int = 3,
        d_block: int = 256,
        dropout: float = 0.15,
        lr: float = 2e-3,
        weight_decay: float = 3e-4,
        batch_size: int = 128,
        max_epochs: int = 200,
        patience: int = 16,
        val_fraction: float = 0.15,
        loss: str = 'huber',
        preprocess: str = 'quantile',
        use_ple: str | bool = 'auto',
        n_bins: int = 48,
        d_embedding: int = 16,
        device: str = 'auto',
        random_state: int = 42,
        row_groups: Optional[pd.Series] = None,
    ) -> None:
        self.arch_type = arch_type
        self.k = k
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.loss = loss
        self.preprocess = preprocess
        self.use_ple = use_ple
        self.n_bins = n_bins
        self.d_embedding = d_embedding
        self.device = device
        self.random_state = random_state
        self.row_groups = row_groups

    def _make_loss(self):
        import torch.nn.functional as F

        mode = str(self.loss).lower()
        if mode == 'mse':
            return lambda pred, target: F.mse_loss(pred, target, reduction='none').mean()
        if mode in ('l1', 'mae'):
            return lambda pred, target: F.l1_loss(pred, target, reduction='none').mean()
        if mode == 'huber':
            return lambda pred, target: F.huber_loss(pred, target, delta=1.0, reduction='none').mean()
        raise ValueError(f'Unsupported loss={self.loss!r}; choose from huber, l1, mse')

    def _build_num_embeddings(self, X_tr: np.ndarray):
        import torch

        if self.use_ple is False or str(self.use_ple).lower() == 'false':
            return None
        if len(X_tr) < 64:
            return None
        try:
            import rtdl_num_embeddings
        except ImportError:
            if self.use_ple is True or str(self.use_ple).lower() == 'true':
                raise SystemExit(
                    'use_ple=True requires rtdl-num-embeddings. '
                    'Install with: pip install rtdl-num-embeddings'
                )
            return None

        eff_bins = min(int(self.n_bins), max(4, len(X_tr) // 6))
        try:
            bins = rtdl_num_embeddings.compute_bins(
                torch.as_tensor(X_tr, dtype=torch.float32),
                n_bins=eff_bins,
            )
            return rtdl_num_embeddings.PiecewiseLinearEmbeddings(
                bins=bins,
                d_embedding=int(self.d_embedding),
                activation=False,
                version='B',
            )
        except Exception:
            # Constant/near-constant features on small folds can make quantile binning degenerate.
            return None

    def fit(self, X, y):
        common.require_torch_numpy('TabM')
        try:
            import tabm
        except ImportError as exc:
            raise SystemExit(
                'tabm is not installed in this environment. '
                'Install with: pip install -r experiments/tabular/requirements.txt'
            ) from exc

        import torch
        from torch.utils.data import DataLoader, TensorDataset

        seed = int(self.random_state)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32).reshape(-1)
        n_samples, n_features = X_np.shape

        # Inner train/val split strictly within this training fold for early stopping.
        # Use subject-wise splitting when subject groups are available to prevent
        # within-fold subject leakage on multi-recording datasets (VitalDB, MUST).
        tr_idx = val_idx = None
        if self.row_groups is not None and hasattr(X, 'index'):
            fold_groups_s = self.row_groups.reindex(X.index)
            if not fold_groups_s.isna().any():
                fold_groups = fold_groups_s.to_numpy()
                if len(np.unique(fold_groups)) >= 3:
                    splitter = GroupShuffleSplit(
                        n_splits=1,
                        test_size=float(self.val_fraction),
                        random_state=seed,
                    )
                    tr_idx, val_idx = next(splitter.split(X_np, y_np, groups=fold_groups))

        if tr_idx is None or val_idx is None:
            rng = np.random.RandomState(seed)
            perm = rng.permutation(n_samples)
            n_val = max(4, int(round(n_samples * float(self.val_fraction))))
            n_val = min(n_val, max(1, n_samples // 3))
            val_idx = perm[:n_val]
            tr_idx = perm[n_val:]

        X_tr_raw, y_tr_raw = X_np[tr_idx], y_np[tr_idx]
        X_va_raw, y_va_raw = X_np[val_idx], y_np[val_idx]

        # Fit feature preprocessor strictly on inner-train.
        self._transformer = None
        if str(self.preprocess).lower() == 'quantile':
            n_quantiles = min(1000, max(10, len(X_tr_raw) // 2))
            self._transformer = QuantileTransformer(
                n_quantiles=n_quantiles,
                output_distribution='normal',
                subsample=100_000,
                random_state=seed,
            )
            X_tr = self._transformer.fit_transform(X_tr_raw).astype(np.float32)
            X_va = self._transformer.transform(X_va_raw).astype(np.float32)
        else:
            X_tr, X_va = X_tr_raw, X_va_raw

        # Target standardization (fit on inner-train only).
        self._y_mean = float(y_tr_raw.mean())
        self._y_std = float(y_tr_raw.std()) or 1.0
        y_tr = ((y_tr_raw - self._y_mean) / self._y_std).astype(np.float32)
        y_va = ((y_va_raw - self._y_mean) / self._y_std).astype(np.float32)

        self._device = torch.device(common.resolve_device(self.device))
        num_embeddings = self._build_num_embeddings(X_tr)

        make_kwargs = {
            'n_num_features': n_features,
            'd_out': 1,
            'k': int(self.k),
            'arch_type': str(self.arch_type),
            'n_blocks': int(self.n_blocks),
            'd_block': int(self.d_block),
            'dropout': float(self.dropout),
        }
        if num_embeddings is not None:
            make_kwargs['num_embeddings'] = num_embeddings

        self._model = tabm.TabM.make(**make_kwargs).to(self._device)
        optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=float(self.lr),
            weight_decay=float(self.weight_decay),
        )
        loss_fn = self._make_loss()

        eff_batch = min(int(self.batch_size), max(8, len(X_tr) // 4))
        gen = torch.Generator()
        gen.manual_seed(seed)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=eff_batch,
            shuffle=True,
            generator=gen,
        )

        X_va_t = torch.from_numpy(X_va).to(self._device)
        y_va_t = torch.from_numpy(y_va).to(self._device)

        best_val = float('inf')
        best_state = copy.deepcopy(self._model.state_dict())
        stale = 0
        slow_fold = False

        for epoch in range(1, int(self.max_epochs) + 1):
            t_ep = time.perf_counter()
            self._model.train()
            for xb, yb in loader:
                xb = xb.to(self._device)
                yb = yb.to(self._device)
                optimizer.zero_grad()
                # Shape: (B, k, 1). Supervise each ensemble head independently.
                preds_k = self._model(xb).squeeze(-1)
                target_k = yb.unsqueeze(1).expand_as(preds_k)
                loss = loss_fn(preds_k, target_k)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()

            self._model.eval()
            with torch.no_grad():
                val_pred = self._model(X_va_t).squeeze(-1).mean(dim=1)
                val_loss = float(loss_fn(val_pred, y_va_t).item())

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = copy.deepcopy(self._model.state_dict())
                stale = 0
            else:
                stale += 1

            ep_dt = time.perf_counter() - t_ep
            if epoch == 1 and ep_dt >= 0.5:
                slow_fold = True
            if slow_fold and (epoch == 1 or epoch % 5 == 0 or stale >= int(self.patience)):
                print(
                    f'    [TabM] ep {epoch}/{int(self.max_epochs)} '
                    f'val={val_loss:.4f} best={best_val:.4f} '
                    f'stale={stale}/{int(self.patience)} ({ep_dt:.1f}s/ep)',
                    flush=True,
                )

            if stale >= int(self.patience):
                break

        self._model.load_state_dict(best_state)
        self._model.eval()
        return self

    def predict(self, X) -> np.ndarray:
        import torch

        X_np = np.asarray(X, dtype=np.float32)
        if self._transformer is not None:
            X_np = self._transformer.transform(X_np).astype(np.float32)

        self._model.eval()
        preds = []
        batch = max(256, int(self.batch_size))
        with torch.no_grad():
            for start in range(0, len(X_np), batch):
                xb = torch.from_numpy(X_np[start : start + batch]).to(self._device)
                out = self._model(xb).squeeze(-1).mean(dim=1)
                preds.append(out.detach().cpu().numpy())
        y_norm = np.concatenate(preds, axis=0)
        return (y_norm * self._y_std + self._y_mean).astype(np.float64)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Evaluate TabM on PPG tabular features (aligned with train_catboost.py).'
    )
    common.add_common_tabular_args(p)
    p.add_argument(
        '--arch-type',
        choices=('tabm', 'tabm-mini', 'plain'),
        default=None,
        help='TabM architecture variant (default: tabm-mini on IPS/MUST, tabm on vitaldb)',
    )
    p.add_argument(
        '--loss',
        choices=('huber', 'l1', 'mse'),
        default=None,
        help='Training loss function (default: huber)',
    )
    p.add_argument(
        '--preprocess',
        choices=('quantile', 'standard'),
        default=None,
        help='Per-fold feature preprocessing (default: quantile)',
    )
    p.add_argument('--k', type=int, default=None, help='Ensemble head count k (default: 32)')
    p.add_argument('--batch-size', type=int, default=None, help='Training mini-batch size')
    p.add_argument('--max-epochs', type=int, default=None, help='Max epochs per fold')
    p.add_argument('--patience', type=int, default=None, help='Early-stopping patience (epochs)')
    p.add_argument('--no-ple', action='store_true', help='Disable PiecewiseLinearEmbeddings')
    p.add_argument(
        '--random-inner-val',
        action='store_true',
        help='Disable subject-aware inner validation (for ablating inner-val subject leakage)',
    )
    return p


def load_params(dataset: str, path: Optional[str] = None) -> dict:
    return common.load_json_params(dataset, DEFAULT_PARAMS, DATASET_PARAMS, path)


def build_model(
    seed: int,
    params: Optional[dict] = None,
    *,
    device: str = 'auto',
    row_groups: Optional[pd.Series] = None,
) -> TabMRegressor:
    model_params = dict(DEFAULT_PARAMS if params is None else params)
    resolved_device = common.resolve_device(model_params.pop('device', device))
    return TabMRegressor(
        device=resolved_device,
        random_state=seed,
        row_groups=row_groups,
        **model_params,
    )


def main() -> None:
    args = build_parser().parse_args()
    data = common.prepare_tabular_data(args)
    params = load_params(args.dataset, args.params)
    if args.arch_type is not None:
        params['arch_type'] = args.arch_type
    if args.loss is not None:
        params['loss'] = args.loss
    if args.preprocess is not None:
        params['preprocess'] = args.preprocess
    if args.k is not None:
        params['k'] = args.k
    if args.batch_size is not None:
        params['batch_size'] = args.batch_size
    if args.max_epochs is not None:
        params['max_epochs'] = args.max_epochs
    if args.patience is not None:
        params['patience'] = args.patience
    if args.no_ple:
        params['use_ple'] = False

    row_groups = None
    if data.groups is not None and not args.random_inner_val:
        mask = data.y.notna().to_numpy()
        cleaned_groups = np.asarray(data.groups)[mask]
        # Only useful when subjects have repeated recordings (e.g. VitalDB, MUST).
        if len(np.unique(cleaned_groups)) < len(cleaned_groups):
            row_groups = pd.Series(cleaned_groups, index=np.arange(len(cleaned_groups)))

    inner_val_mode = 'subject-aware' if row_groups is not None else 'random'
    resolved_device = common.resolve_device(args.device)
    print(f'TabM config: device={resolved_device}, inner_val={inner_val_mode}, params={params}')

    common.run_tabular_cv(
        data,
        lambda seed: build_model(seed, params, device=resolved_device, row_groups=row_groups),
        model_name='tabm',
        args=args,
        extra_meta={'device': resolved_device, 'inner_val': inner_val_mode, 'params': params},
    )


if __name__ == '__main__':
    main()
