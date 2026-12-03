"""Unified cross-dataset OOD evaluation for tabular models (CatBoost / TabICL / TabPFN / TabM).

Mirrors root ``train_catboost_cross.py`` so every new tabular model is tested
under the exact same OOD protocol (train on full source dataset, test on full
target dataset, report Mean baseline alongside the model).

Examples (run from code/):
  python experiments/tabular/eval_ood.py --model tabicl --train-dataset vitaldb --test-dataset IPS
  python experiments/tabular/eval_ood.py --model tabicl --train-dataset vitaldb --test-dataset MUST
  python experiments/tabular/eval_ood.py --model tabm --train-dataset vitaldb --test-dataset IPS --device cuda
  python experiments/tabular/eval_ood.py --model catboost --train-dataset vitaldb --test-dataset MUST
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform == 'darwin':
    # Pre-import torch before sklearn/scipy so PyTorch initializes OpenMP cleanly
    # with full CPU threads instead of segfaulting against sklearn's libomp.
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    try:
        import torch as _torch  # noqa: F401
    except ImportError:
        pass

import numpy as np

_TABULAR_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TABULAR_DIR.parents[1]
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
        description='Cross-dataset OOD evaluation for CatBoost, TabICL, TabPFN, and TabM.'
    )
    p.add_argument(
        '--model',
        choices=('catboost', 'tabicl', 'tabpfn', 'tabm'),
        required=True,
        help='Tabular model to evaluate',
    )
    p.add_argument('--train-dataset', default='vitaldb')
    p.add_argument('--test-dataset', default='MUST')
    p.add_argument('--params', default=None, help='Optional JSON hyperparameter override')
    p.add_argument(
        '--seeds',
        default=None,
        help=f'Comma-separated seeds (default: {",".join(map(str, DEFAULT_SEEDS))})',
    )
    p.add_argument(
        '--device',
        default='auto',
        help='Compute device for neural/foundation models (auto, cpu, cuda, mps)',
    )
    p.add_argument(
        '--only-basic',
        action='store_true',
        help='Evaluate demographics-only OOD transfer',
    )
    p.add_argument(
        '--refresh-cache',
        action='store_true',
        default=False,
        help='Force feature cache rebuild instead of reusing cached PPG features',
    )
    p.add_argument(
        '--save-json',
        default=None,
        help='Optional path to save OOD metrics as JSON',
    )
    return p


def _load_xy(dataset: str, *, only_basic: bool, refresh_cache: bool):
    common.enable_numpy_pickle_compat()
    resolved = resolve_config_dataset(dataset)
    ppg_seconds = DEFAULT_VITALDB_PPG_SECONDS if resolved == 'vitaldb' else None
    ds = data_loader.load_dataset(
        dataset,
        ppg_seconds=ppg_seconds,
        refresh_cache=refresh_cache,
    )
    X, y, _ = data_loader.split(ds)
    allowed = set(basic_feature_keys(dataset))
    if only_basic:
        cols = [k for k in basic_feature_keys(dataset) if k in X.columns]
        if not cols:
            raise SystemExit(f'--only-basic: no BASIC_FEATURE_KEYS found in {dataset}')
        X = X[cols]
    else:
        extra = [
            k for k in ('sex', 'age', 'height', 'weight', 'bmi')
            if k in X.columns and k not in allowed
        ]
        if extra:
            X = X.drop(columns=extra)
    return X, y


def _build_factory(model_name: str, train_dataset: str, params_path: str | None, device: str):
    if model_name == 'catboost':
        import train_catboost

        params = train_catboost.load_params(train_dataset, params_path)
        return lambda seed: train_catboost.build_model(seed, params), params

    if model_name == 'tabicl':
        import train_tabicl

        params = train_tabicl.load_params(train_dataset, params_path)
        return lambda seed: train_tabicl.build_model(seed, params, device=device), params

    if model_name == 'tabpfn':
        import train_tabpfn

        params = train_tabpfn.load_params(train_dataset, params_path)
        return lambda seed: train_tabpfn.build_model(seed, params, device=device), params

    if model_name == 'tabm':
        import train_tabm

        params = train_tabm.load_params(train_dataset, params_path)
        return lambda seed: train_tabm.build_model(seed, params, device=device), params

    raise ValueError(f'Unknown model: {model_name}')


def main() -> None:
    args = build_parser().parse_args()
    resolved_device = common.resolve_device(args.device)
    seeds = common.parse_seeds(args.seeds) or tuple(DEFAULT_SEEDS)

    X_train, y_train = _load_xy(
        args.train_dataset,
        only_basic=args.only_basic,
        refresh_cache=args.refresh_cache,
    )
    X_test, y_test = _load_xy(
        args.test_dataset,
        only_basic=args.only_basic,
        refresh_cache=args.refresh_cache,
    )

    cols = [c for c in X_train.columns if c in X_test.columns]
    if not cols:
        raise SystemExit(
            f'No shared features between {args.train_dataset} and {args.test_dataset}'
        )
    X_train, X_test = X_train[cols], X_test[cols]
    X_train, y_train = utils._prepare_xy(X_train, y_train)
    X_test, y_test = utils._prepare_xy(X_test, y_test)
    X_train, X_test, _ = utils._impute_features(X_train, X_test)

    print(
        f'OOD {args.train_dataset} ({len(y_train)}) -> {args.test_dataset} ({len(y_test)}) | '
        f'shared features={len(cols)}, model={args.model}, device={resolved_device}, '
        f'seeds={list(seeds)}'
    )

    factory, params = _build_factory(args.model, args.train_dataset, args.params, resolved_device)
    preds = []
    for seed in seeds:
        model = factory(seed)
        model.fit(X_train, y_train)
        preds.append(np.asarray(model.predict(X_test), dtype=float).reshape(-1))
    y_pred = np.mean(np.column_stack(preds), axis=1)

    metrics = evaluation.evaluate_regression(y_test.to_numpy(dtype=float), y_pred)
    mean_pred = np.full(len(y_test), float(y_train.mean()), dtype=float)
    mean_metrics = evaluation.evaluate_regression(y_test.to_numpy(dtype=float), mean_pred)

    evaluation.print_regression_report(
        f'{args.model} ({args.train_dataset} -> {args.test_dataset})',
        y_test,
        y_pred,
    )
    evaluation.print_regression_report(
        'Mean baseline (mean train y)',
        y_test,
        mean_pred,
    )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'model': args.model,
            'train_dataset': args.train_dataset,
            'test_dataset': args.test_dataset,
            'n_train': int(len(y_train)),
            'n_test': int(len(y_test)),
            'n_shared_features': int(len(cols)),
            'only_basic': bool(args.only_basic),
            'device': resolved_device,
            'seeds': list(seeds),
            'params': params,
            'metrics': metrics,
            'mean_baseline_metrics': mean_metrics,
        }
        out_path.write_text(json.dumps(payload, indent=2, default=str), encoding='utf-8')
        print(f'Saved OOD JSON to {out_path}')


if __name__ == '__main__':
    main()
