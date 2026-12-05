"""Evaluate cached time-series / PPG embeddings under unified CV and OOD protocols.

Supports direct probing AND leakage-free hybrid fusion with the existing 39
handcrafted PPG features + demographics:

  --features emb           : frozen encoder embeddings only (vs TinyML / CBHFF)
  --features emb+demo      : embeddings + demographics (vs CatBoost)
  --features emb+hc        : embeddings + handcrafted PPG features (no demo)
  --features emb+hc+demo   : DECISIVE FUSION TEST (embeddings + handcrafted + demo)
  --features hc+demo       : handcrafted + demo control baseline on exact same splits
  --features demo          : demographics-only control baseline

Anti-overfitting embedding compression (fit STRICTLY inside each training fold):
  --emb-compress none      : raw embedding concatenation
  --emb-compress pca       : StandardScaler + PCA(--emb-pca K) on emb_* cols only
  --emb-compress ridge-oof : nested subject-aware RidgeCV out-of-fold meta-feature
                             from emb_* cols (1 scalar feature, zero leakage!)

Examples (run from code/):
  python experiments/ts_encoders/probe_embeddings.py \
      --cache experiments/ts_encoders/cache/papagei_IPS.npz --head ridge --features emb
  python experiments/ts_encoders/probe_embeddings.py \
      --cache experiments/ts_encoders/cache/papagei_IPS.npz --head catboost --features emb+hc+demo --emb-compress pca --emb-pca 16
  python experiments/ts_encoders/probe_embeddings.py \
      --cache experiments/ts_encoders/cache/papagei_vitaldb.npz \
      --ood-test-cache experiments/ts_encoders/cache/papagei_IPS.npz \
      --head tabm_l1 --features emb+hc+demo --emb-compress pca --emb-pca 16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

if sys.platform == 'darwin':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    # Only pre-import torch when a PyTorch head is requested; loading PyTorch's
    # libiomp5 ahead of pure sklearn/LAPACK SVD (RidgeCV/PCA) can segfault on macOS.
    _NEEDS_TORCH = any(
        tok in ('tabm', 'tabm_l1', 'tabicl', 'tabpfn')
        for tok in sys.argv[1:]
    )
    if _NEEDS_TORCH:
        os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
        os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
        try:
            import torch as _torch  # noqa: F401
        except ImportError:
            pass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import data_loader  # noqa: E402
import evaluation  # noqa: E402
import utils  # noqa: E402
from config import (  # noqa: E402
    DEFAULT_SEEDS,
    DEFAULT_VITALDB_PPG_SECONDS,
    basic_feature_keys,
    resolve_config_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Downstream regression & hybrid fusion probe on cached PPG encoder embeddings.'
    )
    p.add_argument('--cache', required=True, help='Path to .npz embedding cache')
    p.add_argument(
        '--ood-test-cache',
        default=None,
        help='Optional target-dataset .npz cache for cross-dataset OOD evaluation',
    )
    p.add_argument(
        '--head',
        choices=('ridge', 'catboost', 'catboost_rmse', 'tabicl', 'tabpfn', 'tabm', 'tabm_l1'),
        default='ridge',
        help='Downstream regressor trained on features (default: ridge)',
    )
    p.add_argument(
        '--features',
        choices=('emb', 'emb+demo', 'emb+hc', 'emb+hc+demo', 'hc+demo', 'demo'),
        default='emb+demo',
        help='Feature subset to feed the downstream head (default: emb+demo)',
    )
    p.add_argument(
        '--emb-compress',
        choices=('none', 'pca', 'ridge-oof'),
        default='none',
        help='Leakage-free in-fold compression for emb_* columns (default: none)',
    )
    p.add_argument(
        '--emb-pca',
        type=int,
        default=16,
        help='PCA components when --emb-compress pca (default: 16)',
    )
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--seeds', default=None, help='Comma-separated seeds (default: config.DEFAULT_SEEDS)')
    p.add_argument('--subject-wise', action='store_true')
    p.add_argument('--sample-wise', action='store_true')
    p.add_argument('--pas', action='store_true')
    p.add_argument('--device', default='auto')
    p.add_argument('--save-json', default=None)
    return p


class EmbeddingCompressionWrapper(BaseEstimator, RegressorMixin):
    """Fit PCA or nested-CV Ridge compression strictly on emb_* cols inside each fold."""

    def __init__(
        self,
        base_model,
        *,
        mode: str = 'none',
        n_components: int = 16,
        row_groups: Optional[pd.Series] = None,
        seed: int = 42,
    ) -> None:
        self.base_model = base_model
        self.mode = mode
        self.n_components = n_components
        self.row_groups = row_groups
        self.seed = seed

    def _split_cols(self, X: pd.DataFrame) -> tuple[list[str], list[str]]:
        emb_cols = [c for c in X.columns if str(c).startswith('emb_')]
        other_cols = [c for c in X.columns if not str(c).startswith('emb_')]
        return emb_cols, other_cols

    def _transform_other_and_emb(self, X: pd.DataFrame, emb_feat: np.ndarray, emb_names: list[str]) -> pd.DataFrame:
        _, other_cols = self._split_cols(X)
        parts = []
        if other_cols:
            parts.append(X[other_cols].copy())
        parts.append(pd.DataFrame(emb_feat, columns=emb_names, index=X.index))
        return pd.concat(parts, axis=1)

    def fit(self, X: pd.DataFrame, y):
        emb_cols, _ = self._split_cols(X)
        self._emb_cols = emb_cols
        if self.mode == 'none' or not emb_cols:
            self.base_model.fit(X, y)
            return self

        X_emb = X[emb_cols].to_numpy(dtype=np.float64)
        y_np = np.asarray(y, dtype=np.float64).reshape(-1)

        if self.mode == 'pca':
            k = min(int(self.n_components), X_emb.shape[1], max(1, X_emb.shape[0] - 1))
            # Exact covariance eigendecomposition on D x D (D <= 1024): fast,
            # deterministic, and avoids macOS sklearn/LAPACK + OpenMP collisions.
            self._pca_mean = X_emb.mean(axis=0, keepdims=True)
            X_c = X_emb - self._pca_mean
            cov = (X_c.T @ X_c) / max(1, X_c.shape[0] - 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(eigvals)[::-1][:k]
            self._pca_components = eigvecs[:, order].astype(np.float64)
            Z_tr = X_c @ self._pca_components
            self._emb_names = [f'emb_pca_{i}' for i in range(Z_tr.shape[1])]
            X_fit = self._transform_other_and_emb(X, Z_tr, self._emb_names)
            self.base_model.fit(X_fit, y)
            return self

        if self.mode == 'ridge-oof':
            alphas = np.logspace(-1, 5, 25)
            oof = np.zeros(len(y_np), dtype=np.float64)
            inner_splits = 5

            use_groups = None
            if self.row_groups is not None and hasattr(X, 'index'):
                g_s = self.row_groups.reindex(X.index)
                if not g_s.isna().any() and len(np.unique(g_s.to_numpy())) >= inner_splits:
                    use_groups = g_s.to_numpy()

            if use_groups is not None:
                splitter = GroupKFold(n_splits=inner_splits)
                split_iter = splitter.split(X_emb, y_np, groups=use_groups)
            else:
                splitter = KFold(n_splits=inner_splits, shuffle=True, random_state=self.seed)
                split_iter = splitter.split(X_emb)

            for tr_i, va_i in split_iter:
                r_in = RidgeCV(alphas=alphas)
                r_in.fit(X_emb[tr_i], y_np[tr_i])
                oof[va_i] = r_in.predict(X_emb[va_i])

            self._ridge_full = RidgeCV(alphas=alphas)
            self._ridge_full.fit(X_emb, y_np)
            self._emb_names = ['emb_ridge_pred']
            X_fit = self._transform_other_and_emb(X, oof[:, None], self._emb_names)
            self.base_model.fit(X_fit, y)
            return self

        raise ValueError(f'Unknown emb compression mode: {self.mode}')

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.mode == 'none' or not self._emb_cols:
            return np.asarray(self.base_model.predict(X), dtype=float)
        X_emb = X[self._emb_cols].to_numpy(dtype=np.float64)
        if self.mode == 'pca':
            Z = (X_emb - self._pca_mean) @ self._pca_components
        else:
            Z = self._ridge_full.predict(X_emb)[:, None]
        X_pred = self._transform_other_and_emb(X, Z, self._emb_names)
        return np.asarray(self.base_model.predict(X_pred), dtype=float)


def _load_handcrafted_for_cache(meta: dict, groups: np.ndarray, targets: pd.Series) -> pd.DataFrame:
    """Load exact aligned handcrafted PPG features (excluding demographics) for the cache's dataset."""
    common.enable_numpy_pickle_compat()
    ds_name = str(meta.get('dataset') or meta.get('resolved_dataset'))
    ppg_seconds = meta.get('ppg_seconds')
    if resolve_config_dataset(ds_name) == 'vitaldb' and ppg_seconds is None:
        ppg_seconds = DEFAULT_VITALDB_PPG_SECONDS
    window_seconds = float(meta.get('window_seconds') or 0.0)
    ds = data_loader.load_dataset(
        ds_name,
        window_seconds=window_seconds,
        ppg_seconds=ppg_seconds,
        refresh_cache=False,
    )
    X_hc, y_hc, _, hc_groups = data_loader.split(ds, return_groups=True)
    if len(X_hc) != len(targets):
        raise SystemExit(
            f'Row mismatch between embedding cache ({len(targets)}) and handcrafted table ({len(X_hc)}) '
            f'for dataset {ds_name}. Re-extract embeddings with matching dataset/ppg_seconds.'
        )
    if hc_groups is not None and not np.array_equal(np.asarray(hc_groups, dtype=str), groups):
        raise SystemExit(f'Subject order mismatch between embedding cache and handcrafted table for {ds_name}.')
    if not np.allclose(y_hc.to_numpy(dtype=float), targets.to_numpy(dtype=float), atol=1e-3):
        raise SystemExit(f'Target value mismatch between embedding cache and handcrafted table for {ds_name}.')

    demo_cols = {'sex', 'age', 'height', 'weight', 'bmi'}
    ppg_only_cols = [c for c in X_hc.columns if c not in demo_cols]
    return X_hc[ppg_only_cols].reset_index(drop=True)


def _load_cache(
    path: str | Path,
    features_mode: str,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray, dict]:
    npz = np.load(path, allow_pickle=False)
    meta = json.loads(str(npz['meta_json'].item()))
    embs = np.asarray(npz['embeddings'], dtype=np.float64)
    demos = np.asarray(npz['demographics'], dtype=np.float64)
    targets = pd.Series(np.asarray(npz['targets'], dtype=np.float64), name='glucose')
    groups = np.asarray(npz['groups'], dtype=str)
    sessions = np.asarray(npz['sessions'], dtype=str)

    emb_cols = [f'emb_{i}' for i in range(embs.shape[1])]
    demo_names = list(meta.get('demo_names') or [f'demo_{i}' for i in range(demos.shape[1])])
    if demos.ndim == 2 and demos.shape[1] != len(demo_names):
        from config import ATTACH_DEMO_KEYS
        if demos.shape[1] == len(ATTACH_DEMO_KEYS) and all(k in ATTACH_DEMO_KEYS for k in demo_names):
            full_demo_df = pd.DataFrame(demos, columns=list(ATTACH_DEMO_KEYS))
            demos = full_demo_df[demo_names].to_numpy(dtype=np.float64)
        else:
            demo_names = [f'demo_{i}' for i in range(demos.shape[1])]

    parts = []
    if 'emb' in features_mode:
        parts.append(pd.DataFrame(embs, columns=emb_cols))
    if 'hc' in features_mode:
        parts.append(_load_handcrafted_for_cache(meta, groups, targets))
    if 'demo' in features_mode:
        if demos.ndim == 2 and demos.shape[1] > 0:
            parts.append(pd.DataFrame(demos, columns=demo_names))
        else:
            raise SystemExit(f'{path} has no demographic columns stored.')

    X = pd.concat(parts, axis=1)
    return X, targets, groups, sessions, meta


def _build_head_factory(
    head: str,
    dataset_name: str,
    device: str,
    *,
    emb_compress: str,
    emb_pca: int,
    row_groups: Optional[pd.Series],
    features_mode: str,
):
    def _wrap(model, seed):
        if emb_compress == 'none' or 'emb' not in features_mode:
            return model
        return EmbeddingCompressionWrapper(
            model,
            mode=emb_compress,
            n_components=emb_pca,
            row_groups=row_groups,
            seed=seed,
        )

    if head == 'ridge':
        alphas = np.logspace(-2, 5, 29)
        return lambda seed: _wrap(RidgeCV(alphas=alphas), seed)

    if head in ('catboost', 'catboost_rmse'):
        import train_catboost
        from catboost import CatBoostRegressor
        from config import catboost_kwargs

        params = train_catboost.load_params(dataset_name)
        loss_fn = 'RMSE' if head == 'catboost_rmse' else 'MAE'
        return lambda seed: _wrap(
            CatBoostRegressor(
                loss_function=loss_fn,
                random_seed=seed,
                verbose=False,
                **params,
                **catboost_kwargs(),
            ),
            seed,
        )

    if head == 'tabicl':
        import train_tabicl

        params = train_tabicl.load_params(dataset_name)
        return lambda seed: _wrap(train_tabicl.build_model(seed, params, device=device), seed)

    if head == 'tabpfn':
        import train_tabpfn

        params = train_tabpfn.load_params(dataset_name)
        return lambda seed: _wrap(train_tabpfn.build_model(seed, params, device=device), seed)

    if head in ('tabm', 'tabm_l1'):
        import train_tabm

        params = train_tabm.load_params(dataset_name)
        params['arch_type'] = 'tabm-mini'
        params['k'] = 16
        params['use_ple'] = False
        params['loss'] = 'l1' if head == 'tabm_l1' else 'huber'
        if features_mode in ('emb', 'emb+demo') and emb_compress == 'none':
            params['preprocess'] = 'standard'
        return lambda seed: _wrap(
            train_tabm.build_model(seed, params, device=device, row_groups=row_groups),
            seed,
        )

    raise ValueError(f'Unknown head: {head}')


def main() -> None:
    args = build_parser().parse_args()
    device = common.resolve_device(args.device)
    X, y, groups, sessions, meta = _load_cache(args.cache, args.features)
    dataset_name = str(meta.get('resolved_dataset', meta.get('dataset', 'IPS')))
    encoder_name = str(meta.get('encoder', 'encoder'))
    comp_tag = f'_{args.emb_compress}{args.emb_pca if args.emb_compress == "pca" else ""}' if args.emb_compress != 'none' else ''
    model_label = f'{encoder_name}_{args.head}_{args.features}{comp_tag}'

    if meta.get('pretraining_overlap_warning'):
        print('NOTE: Cache flagged unsupervised pretraining overlap on this dataset.')

    row_groups = None
    if len(np.unique(groups)) < len(groups):
        row_groups = pd.Series(groups, index=X.index)

    factory = _build_head_factory(
        args.head,
        dataset_name,
        device,
        emb_compress=args.emb_compress,
        emb_pca=args.emb_pca,
        row_groups=row_groups,
        features_mode=args.features,
    )

    if args.ood_test_cache:
        X_test, y_test, _, _, test_meta = _load_cache(args.ood_test_cache, args.features)
        cols = [c for c in X.columns if c in X_test.columns]
        if not cols:
            raise SystemExit('No shared columns between train and test caches.')
        train_mask = y.notna().to_numpy()
        X_tr, y_tr = utils._prepare_xy(X[cols], y)
        X_te, y_te = utils._prepare_xy(X_test[cols], y_test)
        X_tr, X_te, _ = utils._impute_features(X_tr, X_te)

        ood_row_groups = None
        cleaned_g = groups[train_mask]
        if len(np.unique(cleaned_g)) < len(cleaned_g):
            ood_row_groups = pd.Series(cleaned_g, index=X_tr.index)

        factory = _build_head_factory(
            args.head,
            dataset_name,
            device,
            emb_compress=args.emb_compress,
            emb_pca=args.emb_pca,
            row_groups=ood_row_groups,
            features_mode=args.features,
        )

        seeds = common.parse_seeds(args.seeds) or tuple(DEFAULT_SEEDS)
        preds = []
        for seed in seeds:
            model = factory(seed)
            model.fit(X_tr, y_tr)
            preds.append(np.asarray(model.predict(X_te), dtype=float).reshape(-1))
        y_pred = np.mean(np.column_stack(preds), axis=1)
        mean_pred = np.full(len(y_te), float(y_tr.mean()), dtype=float)

        test_name = str(test_meta.get('resolved_dataset', args.ood_test_cache))
        evaluation.print_regression_report(
            f'{model_label} ({dataset_name} -> {test_name})', y_te, y_pred
        )
        evaluation.print_regression_report('Mean baseline (mean train y)', y_te, mean_pred)

        if args.save_json:
            out_path = Path(args.save_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {
                        'model': model_label,
                        'train_meta': meta,
                        'test_meta': test_meta,
                        'features_mode': args.features,
                        'emb_compress': args.emb_compress,
                        'emb_pca': args.emb_pca,
                        'n_shared_features': len(cols),
                        'metrics': evaluation.evaluate_regression(y_te.to_numpy(float), y_pred),
                        'mean_baseline': evaluation.evaluate_regression(y_te.to_numpy(float), mean_pred),
                    },
                    indent=2,
                    default=str,
                ),
                encoding='utf-8',
            )
            print(f'Saved OOD probe JSON to {out_path}')
        return

    mode = utils.exclusive_split_mode(
        sample_wise=args.sample_wise,
        subject_wise=args.subject_wise,
        pas=args.pas,
    )
    multi_sample = len(np.unique(groups)) < len(groups)
    use_groups: Optional[np.ndarray] = None
    use_sessions: Optional[np.ndarray] = None
    if mode == 'pas':
        use_groups, use_sessions = groups, sessions
        print(utils.pas_split_summary(use_groups, use_sessions))
    elif mode != 'sample' and (mode == 'subject' or multi_sample):
        use_groups = groups
        print(f'Subject-wise CV: {len(np.unique(groups))} unique subjects across {len(y)} samples')
    else:
        print(f'KFold CV: {len(y)} samples')

    print(
        f'Probing {model_label}: X={X.shape}, dataset={dataset_name}, '
        f'emb_compress={args.emb_compress}'
    )
    seeds_override = common.parse_seeds(args.seeds)
    with common._override_default_seeds(seeds_override):
        summary_df, _ = utils.run_repeated_kfold_training(
            X,
            y,
            factory,
            feature_names=list(X.columns),
            model_name=model_label,
            n_splits=args.n_splits,
            groups=use_groups,
            sessions=use_sessions,
            y_unit='mmol/L',
            plot_clarke=True,
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    'model': model_label,
                    'meta': meta,
                    'features_mode': args.features,
                    'emb_compress': args.emb_compress,
                    'emb_pca': args.emb_pca,
                    'summary': summary_df.to_dict(orient='records'),
                },
                indent=2,
                default=str,
            ),
            encoding='utf-8',
        )
        print(f'Saved probe JSON to {out_path}')


if __name__ == '__main__':
    main()
