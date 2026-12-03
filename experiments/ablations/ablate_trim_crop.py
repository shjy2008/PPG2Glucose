"""Sweep MUST/IPS CatBoost LSPO over trim fractions and/or center-crop seconds.

Examples:
  python ablate_trim_crop.py --dataset MUST --trims 0:0,0.05:0,0.1:0,0.1:0.1
  python ablate_trim_crop.py --dataset MUST --ppg-seconds 0,5,10,30
  python ablate_trim_crop.py --dataset IPS --trims 0:0,0.1:0,0.2:0 --ppg-seconds 0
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


def parse_trims(raw: str) -> list[tuple[float, float]]:
    out = []
    for part in raw.split(','):
        part = part.strip()
        if not part:
            continue
        a, b = part.split(':')
        out.append((float(a), float(b)))
    if not out:
        raise SystemExit('--trims needs entries like 0:0,0.1:0')
    return out


def parse_floats(raw: str) -> list[float]:
    return [float(p.strip()) for p in raw.split(',') if p.strip()]


def method_label(trim: tuple[float, float], ppg_seconds: float | None) -> str:
    tip, tail = trim
    trim_s = f'trim tip={tip:g} tail={tail:g}'
    if ppg_seconds is None or ppg_seconds <= 0:
        crop_s = 'full signal'
    else:
        crop_s = f'center-crop {ppg_seconds:g}s'
    return f'{trim_s}, {crop_s}'


def row_from_summary(label: str, summary_df: pd.DataFrame, n: int, n_subj: int) -> dict:
    row = summary_df.iloc[0]
    return {
        'Method used': label,
        'n': n,
        'n_subjects': n_subj,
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


def run_one(dataset: str, trim: tuple[float, float], ppg_seconds: float | None) -> dict:
    config.PPG_TRIM_FRACTIONS[dataset] = trim
    label = method_label(trim, ppg_seconds)
    print(f'\n===== {dataset}: {label} =====', flush=True)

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

    n_subj = len(np.unique(groups)) if groups is not None else len(y)
    print(f'{len(y)} samples, {n_subj} subjects, {X.shape[1]} features', flush=True)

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
    return row_from_summary(label, summary_df, len(y), n_subj)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=('MUST', 'IPS', 'vitaldb', 'Hb_PPG'))
    p.add_argument(
        '--trims',
        default='0:0',
        help='Comma-separated tip:tail fractions. Default: 0:0',
    )
    p.add_argument(
        '--ppg-seconds',
        default='0',
        help='Comma-separated center-crop lengths; 0 = full signal. Default: 0',
    )
    args = p.parse_args()

    dataset = config.resolve_config_dataset(args.dataset)
    trims = parse_trims(args.trims)
    crops = [None if v <= 0 else v for v in parse_floats(args.ppg_seconds)]

    results_path = Path(f'results/{dataset.lower()}_trim_crop.csv')
    results_path.parent.mkdir(parents=True, exist_ok=True)

    prev_trim = config.PPG_TRIM_FRACTIONS.get(dataset)
    rows = []
    try:
        for trim in trims:
            for crop in crops:
                rows.append(run_one(dataset, trim, crop))
    finally:
        if prev_trim is not None:
            config.PPG_TRIM_FRACTIONS[dataset] = prev_trim

    cols = [
        'Method used', 'n', 'n_subjects',
        'MAE(mmol/L)', 'RMSE(mmol/L)', 'R2', 'Accuracy',
        'Zone A', 'Zone B', 'Zone A+B', 'MARD', "Pearson's r",
    ]
    out = pd.DataFrame(rows)[cols]
    out.to_csv(results_path, index=False)
    print(f'\n===== {dataset} pasteable table (TSV) =====')
    print(out.to_csv(index=False, sep='\t').rstrip('\n'))
    print(f'\nSaved {results_path}')


if __name__ == '__main__':
    main()
