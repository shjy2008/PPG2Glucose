"""Sweep CatBoost over PPG_TARGET_FS downsampling rates.

  python ablate_target_fs.py --dataset MUST
  python ablate_target_fs.py --dataset vitaldb
  python ablate_target_fs.py --dataset IPS
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import config
import data_loader
import evaluation
import train_catboost
import utils

# Per-dataset rates below native sampling rate (None = keep native).
TARGET_FS_BY_DATASET: dict[str, list[float | None]] = {
    'MUST': [None, 1000.0, 500.0, 200.0, 100.0],
    'vitaldb': [None, 250.0, 200.0, 100.0, 50.0],
    'IPS': [None, 100.0, 50.0, 25.0],
}


def method_label(dataset: str, target_fs: float | None) -> str:
    native = config.PPG_SAMPLING_RATE[dataset]
    if target_fs is None:
        return f'native {native:g}Hz (no downsample)'
    return f'downsample to {target_fs:g}Hz'


def row_from_summary(label: str, summary_df: pd.DataFrame) -> dict:
    row = summary_df.iloc[0]
    return {
        'Method used': label,
        'MAE(mmol/L)': evaluation.format_metric_summary(row['mae_mean'], row['mae_std']),
        'RMSE(mmol/L)': evaluation.format_metric_summary(row['rmse_mean'], row['rmse_std']),
        'R2': evaluation.format_metric_summary(row['r2_mean'], row['r2_std']),
        'Accuracy': evaluation.format_metric_summary(row['acc_mean'], row['acc_std'], decimals=2),
        'Zone A': evaluation.format_metric_summary(row['zone_a_mean'], row['zone_a_std'], decimals=2),
        'Zone B': evaluation.format_metric_summary(row['zone_b_mean'], row['zone_b_std'], decimals=2),
        'Zone A+B': evaluation.format_metric_summary(row['zone_ab_mean'], row['zone_ab_std'], decimals=2),
        'MARD': evaluation.format_metric_summary(row['mard_mean'], row['mard_std'], decimals=2),
        "Pearson's r": evaluation.format_pearson_summary(
            row['pearson_oof_r'], row['pearson_oof_p']
        ),
    }


def prepare_xy(dataset: str, ppg_seconds: float | None):
    ds = data_loader.load_dataset(dataset, ppg_seconds=ppg_seconds)
    multi = 'subject_ID' in ds.columns and ds.groupby('subject_ID').size().max() > 1
    if multi:
        X, y, feature_names, groups = data_loader.split(ds, return_groups=True)
    else:
        X, y, feature_names = data_loader.split(ds)
        groups = None

    allowed = set(config.basic_feature_keys(dataset))
    extra = [
        k for k in ('sex', 'age', 'height', 'weight', 'bmi')
        if k in X.columns and k not in allowed
    ]
    if extra:
        X = X.drop(columns=extra)
        feature_names = [name for name in feature_names if name not in extra]
    return X, y, feature_names, groups


def run_one(dataset: str, target_fs: float | None, ppg_seconds: float | None) -> dict:
    config.PPG_TARGET_FS[dataset] = target_fs
    label = method_label(dataset, target_fs)
    print(f'\n===== {dataset}: {label} =====', flush=True)

    X, y, feature_names, groups = prepare_xy(dataset, ppg_seconds)
    n_subj = len(np.unique(groups)) if groups is not None else len(y)
    print(
        f'{len(y)} samples, {n_subj} subjects, {X.shape[1]} features, '
        f'target_fs={target_fs}, groups={"subject" if groups is not None else "none"}',
        flush=True,
    )
    params = train_catboost.load_params(dataset)
    summary_df, _ = utils.run_repeated_kfold_training(
        X,
        y,
        lambda seed: train_catboost.build_model(seed, params),
        feature_names,
        model_name='catboost',
        n_splits=5,
        groups=groups,
        y_unit='mmol/L',
        plot_clarke=False,
    )
    return row_from_summary(label, summary_df)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=sorted(TARGET_FS_BY_DATASET))
    p.add_argument(
        '--ppg-seconds',
        type=float,
        default=None,
        help='Center-crop seconds; default 60 for vitaldb, full otherwise',
    )
    args = p.parse_args()
    dataset = args.dataset
    ppg_seconds = args.ppg_seconds
    if dataset == 'vitaldb' and ppg_seconds is None:
        ppg_seconds = config.DEFAULT_VITALDB_PPG_SECONDS

    results_path = Path(f'results/{dataset.lower()}_target_fs.csv')
    results_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for target_fs in TARGET_FS_BY_DATASET[dataset]:
        rows.append(run_one(dataset, target_fs, ppg_seconds))

    display_cols = [
        'Method used',
        'MAE(mmol/L)',
        'RMSE(mmol/L)',
        'R2',
        'Accuracy',
        'Zone A',
        'Zone B',
        'Zone A+B',
        'MARD',
        "Pearson's r",
    ]
    out = pd.DataFrame(rows)[display_cols]
    out.to_csv(results_path, index=False)
    print(f'\n===== {dataset} pasteable table (TSV) =====')
    print(out.to_csv(index=False, sep='\t').rstrip('\n'))
    print(f'\nSaved {results_path}')
    config.PPG_TARGET_FS[dataset] = None


if __name__ == '__main__':
    main()
