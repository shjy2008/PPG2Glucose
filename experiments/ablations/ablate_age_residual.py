"""PPG-only CatBoost on glucose leftover after demographics (train-fold residualization).

Fits LinearRegression(demo → glucose) on the training fold only, subtracts that
prediction from train and val glucose, then trains CatBoost on PPG features to
predict the residual. Same 5×5 subject-wise CatBoost as train_catboost.py.

  python ablate_age_residual.py --dataset IPS
  python ablate_age_residual.py --dataset MUST
  python ablate_age_residual.py --dataset vitaldb
  python ablate_age_residual.py --dataset IPS --covariates age,bmi

Read residual R² (PPG vs leftover). ~0 means no usable PPG→glucose beyond those
covariates. Reconstructed R² is leftover PPG added back onto the linear demo
prediction (original mmol/L scale).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import data_loader
import evaluation
import train_catboost
import utils
from config import (
    DEFAULT_SEEDS,
    DEFAULT_WINDOW_SECONDS,
    DEFAULT_VITALDB_PPG_SECONDS,
    basic_feature_keys,
    resolve_config_dataset,
    resolve_ppg_center_window_seconds,
)

ID_COLS = ('subject_ID', 'session_ID', 'window_ID', 'target')


def parse_covariates(raw: str, available: list[str]) -> list[str]:
    names = [part.strip() for part in raw.split(',') if part.strip()]
    missing = [name for name in names if name not in available]
    if missing:
        raise SystemExit(
            f'Covariates {missing} not in the table. Available: {available}'
        )
    if not names:
        raise SystemExit('--covariates must list at least one column, e.g. age')
    return names


def load_frame(dataset: str, window_seconds: float, ppg_seconds: float | None):
    profile = resolve_config_dataset(dataset)
    seconds = ppg_seconds
    if profile == 'vitaldb' and seconds is None:
        seconds = DEFAULT_VITALDB_PPG_SECONDS
    ds = data_loader.load_dataset(
        dataset,
        window_seconds=window_seconds,
        ppg_seconds=seconds,
    )
    demo_keys = [key for key in basic_feature_keys(dataset) if key in ds.columns]
    ppg_cols = [c for c in ds.columns if c not in ID_COLS and c not in demo_keys]
    if not ppg_cols:
        raise SystemExit('No PPG feature columns found')
    return ds, demo_keys, ppg_cols, profile


def summarize(name: str, fold_metrics: list[dict], y: np.ndarray, oof: np.ndarray) -> None:
    _, summary_df, _ = evaluation.report_cv(
        {name: fold_metrics},
        {name: oof},
        y,
        plot_model=name,
        verbose=False,
    )
    row = summary_df.iloc[0]
    print(
        f'{name:28s}  MAE={row["mae_mean"]:.4f}±{row["mae_std"]:.4f}  '
        f'R2={row["r2_mean"]:.4f}±{row["r2_std"]:.4f}  '
        f'r={row["pearson_r_mean"]:.4f}',
        flush=True,
    )


def run_residual(
    X_ppg: pd.DataFrame,
    X_demo: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    *,
    dataset_key: str,
    n_splits: int,
    verbose: bool,
):
    params = train_catboost.load_params(dataset_key)
    n = len(y)
    names = ('linear_demo', 'ppg_on_residual', 'linear_demo_plus_ppg')
    fold_metrics = {name: [] for name in names}
    oof_sum = {name: np.zeros(n, dtype=float) for name in names}
    oof_count = {name: np.zeros(n, dtype=float) for name in names}
    residual_metrics = []
    residual_oof_sum = np.zeros(n, dtype=float)
    residual_true_sum = np.zeros(n, dtype=float)
    residual_oof_count = np.zeros(n, dtype=float)

    seeds = DEFAULT_SEEDS
    for seed_index, seed in enumerate(seeds, start=1):
        if verbose:
            print(f'--- Seed {seed} ({seed_index}/{len(seeds)}) ---', flush=True)
        for fold_index, (train_index, val_index) in enumerate(
            utils._iter_cv_splits(y, n_splits, seed, groups=groups),
            start=1,
        ):
            demo_train = X_demo.iloc[train_index]
            demo_val = X_demo.iloc[val_index]
            linear = LinearRegression().fit(demo_train, y[train_index])
            demo_hat_train = linear.predict(demo_train)
            demo_hat_val = linear.predict(demo_val)
            resid_train = y[train_index] - demo_hat_train
            resid_val = y[val_index] - demo_hat_val

            model = train_catboost.build_model(seed, params)
            model.fit(X_ppg.iloc[train_index], resid_train)
            resid_hat_val = np.asarray(model.predict(X_ppg.iloc[val_index]), dtype=float)
            recon_val = demo_hat_val + resid_hat_val

            for name, pred in (
                ('linear_demo', demo_hat_val),
                ('linear_demo_plus_ppg', recon_val),
            ):
                metrics = evaluation.evaluate_regression(y[val_index], pred)
                fold_metrics[name].append(metrics)
                oof_sum[name][val_index] += pred
                oof_count[name][val_index] += 1.0

            resid_metrics = evaluation.evaluate_regression(resid_val, resid_hat_val)
            residual_metrics.append(resid_metrics)
            residual_oof_sum[val_index] += resid_hat_val
            residual_true_sum[val_index] += resid_val
            residual_oof_count[val_index] += 1.0
            fold_metrics['ppg_on_residual'].append(resid_metrics)
            oof_sum['ppg_on_residual'][val_index] += resid_hat_val
            oof_count['ppg_on_residual'][val_index] += 1.0

            if verbose:
                print(
                    f'  Fold {fold_index}: demo R2={fold_metrics["linear_demo"][-1]["r2"]:.4f}  '
                    f'PPG|resid R2={resid_metrics["r2"]:.4f}  '
                    f'recon R2={fold_metrics["linear_demo_plus_ppg"][-1]["r2"]:.4f}',
                    flush=True,
                )

    def oof(name: str) -> np.ndarray:
        out = np.full(n, np.nan)
        seen = oof_count[name] > 0
        out[seen] = oof_sum[name][seen] / oof_count[name][seen]
        return out

    residual_true = np.full(n, np.nan)
    residual_pred = np.full(n, np.nan)
    seen = residual_oof_count > 0
    residual_true[seen] = residual_true_sum[seen] / residual_oof_count[seen]
    residual_pred[seen] = residual_oof_sum[seen] / residual_oof_count[seen]
    return fold_metrics, oof, residual_true, residual_pred


def main():
    parser = argparse.ArgumentParser(description='PPG CatBoost on age-residual glucose')
    parser.add_argument('--dataset', default='IPS')
    parser.add_argument(
        '--covariates',
        default='age',
        help='Comma-separated demo columns to residualize on (default: age)',
    )
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--window-seconds', type=float, default=None)
    parser.add_argument('--ppg-seconds', type=float, default=None)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()

    window_seconds = (
        DEFAULT_WINDOW_SECONDS if args.window_seconds is None else args.window_seconds
    )
    ds, demo_keys, ppg_cols, profile = load_frame(
        args.dataset, window_seconds, args.ppg_seconds
    )
    covariates = parse_covariates(args.covariates, demo_keys if demo_keys else list(ds.columns))

    keep = ds[list(covariates) + ['target']].notna().all(axis=1)
    dropped = int((~keep).sum())
    ds = ds.loc[keep].reset_index(drop=True)
    if dropped:
        print(f'Dropped {dropped} row(s) with missing {covariates} or target')

    y = ds['target'].to_numpy(float)
    X_ppg = ds[ppg_cols]
    X_demo = ds[covariates]
    groups = ds['subject_ID'].to_numpy() if 'subject_ID' in ds.columns else None
    n_subj = 0 if groups is None else int(pd.unique(groups).size)
    multi = groups is not None and ds.groupby('subject_ID').size().max() > 1
    if groups is not None and (multi or n_subj >= args.n_splits):
        use_groups = groups
        print(f'Subject-wise CV: {n_subj} subjects, {len(y)} samples')
    else:
        use_groups = None
        print(f'KFold over {len(y)} rows (one sample per subject)')

    print(
        f'{args.dataset}: residualize on {covariates}; PPG features={len(ppg_cols)}; '
        f'glucose std={y.std(ddof=1):.3f}'
    )
    resid_std = np.std(
        y - LinearRegression().fit(X_demo, y).predict(X_demo),
        ddof=1,
    )
    print(
        f'In-sample leftover std after linear {covariates}: {resid_std:.3f} mmol/L '
        f'(this overfits; CV residual R² is the test)\n'
    )

    fold_metrics, oof, residual_true, residual_pred = run_residual(
        X_ppg,
        X_demo,
        y,
        use_groups,
        dataset_key=profile,
        n_splits=args.n_splits,
        verbose=not args.quiet,
    )

    print('\n=== Linear demo on original glucose ===')
    summarize('linear_demo', fold_metrics['linear_demo'], y, oof('linear_demo'))

    print('\n=== PPG CatBoost on residual glucose (the diagnostic) ===')
    seen = np.isfinite(residual_true) & np.isfinite(residual_pred)
    summarize(
        'ppg_on_residual',
        fold_metrics['ppg_on_residual'],
        residual_true[seen],
        residual_pred[seen],
    )
    print(
        '  (R² here is leftover glucose. ~0 ⇒ PPG adds nothing beyond the covariates.)'
    )

    print('\n=== Linear demo + PPG residual, original glucose scale ===')
    summarize(
        'linear_demo_plus_ppg',
        fold_metrics['linear_demo_plus_ppg'],
        y,
        oof('linear_demo_plus_ppg'),
    )
    print(
        '  (Compare to your CatBoost demo+PPG table. Linear demo, not CatBoost demo.)'
    )


if __name__ == '__main__':
    main()
