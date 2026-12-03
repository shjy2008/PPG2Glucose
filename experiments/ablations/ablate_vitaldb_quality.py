"""Compare CatBoost with and without train-fold PPG quality filtering.

Filters run on the training fold only, so every validation fold keeps all rows
and the metrics stay comparable to the unfiltered baseline.

  python ablate_vitaldb_quality.py
  python ablate_vitaldb_quality.py --dataset MUST --only "ssqi > 0.3"

Quality values come from the g7 feature group, which is enabled here even when
the model itself is trained on the configured groups only. Enabling g7 changes
the feature cache key, so the first run re-extracts PPG features.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Optional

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

QUALITY_PREFIX = 'g7_'
BASELINE_NAME = 'unfiltered'

SSQI = f'{QUALITY_PREFIX}ppg_ssqi'
ACCEPTED_FRACTION = f'{QUALITY_PREFIX}ppg_accepted_window_fraction'
NOISE_RATIO = f'{QUALITY_PREFIX}ppg_noise_ratio'
PEAK_REGULARITY = f'{QUALITY_PREFIX}ppg_peak_regularity'

FILTER_NAMES = (
    'ssqi > 0',
    'ssqi > 0.3',
    'accepted window frac > 0.5',
    'peak regularity > 0.8',
    'noise ratio < 0.3',
    'drop worst 10% ssqi',
    'drop worst 25% ssqi',
)


class TrainFilter:
    """Keep-mask for the training fold that records how much it removes."""

    def __init__(self, name: str, predicate: Callable[[pd.Series], pd.Series]):
        self.name = name
        self.predicate = predicate
        self.rows_seen = 0
        self.rows_kept = 0

    def __call__(self, X_train: pd.DataFrame, _y_train: pd.Series) -> np.ndarray:
        keep = np.asarray(self.predicate(X_train), dtype=bool)
        self.rows_seen += keep.size
        self.rows_kept += int(keep.sum())
        return keep

    @property
    def kept_percent(self) -> float:
        if self.rows_seen == 0:
            return 100.0
        return 100.0 * self.rows_kept / self.rows_seen


def keep_above(quality: pd.DataFrame, column: str, minimum: float):
    def predicate(X_train: pd.DataFrame) -> pd.Series:
        # Negated comparison keeps rows whose quality is NaN and cannot be judged.
        return ~(quality.loc[X_train.index, column] <= minimum)

    return predicate


def keep_below(quality: pd.DataFrame, column: str, maximum: float):
    def predicate(X_train: pd.DataFrame) -> pd.Series:
        return ~(quality.loc[X_train.index, column] >= maximum)

    return predicate


def drop_worst(quality: pd.DataFrame, column: str, fraction: float):
    def predicate(X_train: pd.DataFrame) -> pd.Series:
        values = quality.loc[X_train.index, column]
        # Cutoff comes from the training fold only.
        return ~(values <= values.quantile(fraction))

    return predicate


def build_filters(quality: pd.DataFrame) -> list[Optional[TrainFilter]]:
    specs = [
        ('ssqi > 0', keep_above(quality, SSQI, 0.0)),
        ('ssqi > 0.3', keep_above(quality, SSQI, 0.3)),
        ('accepted window frac > 0.5', keep_above(quality, ACCEPTED_FRACTION, 0.5)),
        ('peak regularity > 0.8', keep_above(quality, PEAK_REGULARITY, 0.8)),
        ('noise ratio < 0.3', keep_below(quality, NOISE_RATIO, 0.3)),
        ('drop worst 10% ssqi', drop_worst(quality, SSQI, 0.10)),
        ('drop worst 25% ssqi', drop_worst(quality, SSQI, 0.25)),
    ]
    return [None] + [TrainFilter(name, predicate) for name, predicate in specs]


def select_filters(
    quality: pd.DataFrame,
    only: str | None,
) -> list[Optional[TrainFilter]]:
    filters = build_filters(quality)
    if only is None:
        return filters
    if only == BASELINE_NAME:
        return [None]
    named = [f for f in filters if f is not None and f.name == only]
    if not named:
        choices = ', '.join([BASELINE_NAME, *FILTER_NAMES])
        raise SystemExit(f'Unknown --only {only!r}. Choose from: {choices}')
    return named


def _paired_stats(baseline: list[dict], candidate: list[dict], metric: str, lower_is_better: bool):
    base = np.array([m[metric] for m in baseline], dtype=float)
    cand = np.array([m[metric] for m in candidate], dtype=float)
    delta = cand - base
    improved = delta < 0 if lower_is_better else delta > 0

    if np.allclose(delta, 0.0):
        p_value = 1.0
    else:
        from scipy.stats import wilcoxon

        p_value = float(wilcoxon(cand, base).pvalue)
    return float(delta.mean()), float(delta.std(ddof=1)), int(improved.sum()), p_value


def paired_table(fold_metrics_by_config: dict[str, list[dict]]) -> pd.DataFrame:
    baseline = fold_metrics_by_config[BASELINE_NAME]
    n_folds = len(baseline)
    rows = []
    for name, folds in fold_metrics_by_config.items():
        if name == BASELINE_NAME:
            continue
        mae_delta, mae_sd, mae_wins, mae_p = _paired_stats(baseline, folds, 'mae', True)
        r2_delta, r2_sd, r2_wins, r2_p = _paired_stats(baseline, folds, 'r2', False)
        rows.append({
            'filter': name,
            'dMAE': f'{mae_delta:+.4f} ± {mae_sd:.4f}',
            'MAE better': f'{mae_wins}/{n_folds}',
            'MAE p': f'{mae_p:.4f}',
            'dR2': f'{r2_delta:+.4f} ± {r2_sd:.4f}',
            'R2 better': f'{r2_wins}/{n_folds}',
            'R2 p': f'{r2_p:.4f}',
        })
    return pd.DataFrame(rows)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--dataset',
        default='vitaldb',
        choices=('MUST', 'IPS', 'vitaldb', 'Hb_PPG'),
    )
    p.add_argument(
        '--ppg-seconds',
        type=float,
        default=None,
        help='Center-crop seconds; default is full signal except vitaldb uses '
             f'{config.DEFAULT_VITALDB_PPG_SECONDS:g}s',
    )
    p.add_argument(
        '--only',
        default=None,
        metavar='NAME',
        help='Run one setting only, e.g. "ssqi > 0.3" or "unfiltered". '
             'Default: run the full filter sweep.',
    )
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--max-samples', type=int, default=None)
    p.add_argument('--refresh-cache', action='store_true')
    p.add_argument(
        '--keep-quality-features',
        action='store_true',
        help='Also train on the g7 quality columns (default: use them for filtering only)',
    )
    return p


def main():
    args = build_parser().parse_args()
    dataset = config.resolve_config_dataset(args.dataset)
    ppg_seconds = args.ppg_seconds
    if ppg_seconds is None and dataset == 'vitaldb':
        ppg_seconds = config.DEFAULT_VITALDB_PPG_SECONDS

    results_path = Path(f'results/{dataset.lower()}_quality_filter.csv')
    paired_path = Path(f'results/{dataset.lower()}_quality_filter_paired.csv')

    model_groups = tuple(config.PPG_FEATURE_GROUPS[dataset])
    config.PPG_FEATURE_GROUPS[dataset] = tuple(dict.fromkeys(model_groups + ('g7',)))

    ds = data_loader.load_dataset(
        dataset,
        max_samples=args.max_samples,
        refresh_cache=args.refresh_cache,
        ppg_seconds=ppg_seconds,
        window_seconds=0.0,
    )
    if 'subject_ID' in ds.columns:
        X, y, _, subject_groups = data_loader.split(ds, return_groups=True)
    else:
        X, y, _ = data_loader.split(ds)
        subject_groups = None

    # Reset here so the CV loop drops nothing and quality stays aligned by index.
    valid = y.notna().to_numpy()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    if subject_groups is not None:
        subject_groups = np.asarray(subject_groups)[valid]

    quality_columns = [c for c in X.columns if c.startswith(QUALITY_PREFIX)]
    missing = [c for c in (SSQI, ACCEPTED_FRACTION, NOISE_RATIO, PEAK_REGULARITY)
               if c not in quality_columns]
    if missing:
        raise SystemExit(f'Missing quality columns {missing}; re-run with --refresh-cache')
    quality = X[quality_columns].copy()
    if not args.keep_quality_features:
        X = X.drop(columns=quality_columns)
    feature_names = list(X.columns)

    params = train_catboost.load_params(dataset)
    n_subj = len(np.unique(subject_groups)) if subject_groups is not None else len(y)
    print(
        f'\n{dataset}: {len(y)} samples, {n_subj} subjects, '
        f'{X.shape[1]} model features (groups={model_groups}, '
        f'quality-only columns={len(quality_columns)})'
    )
    print('\nQuality distribution (thresholds below should sit inside these ranges):')
    print(quality.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_string())

    summaries = []
    fold_metrics_by_config: dict[str, list[dict]] = {}
    for train_filter in select_filters(quality, args.only):
        name = BASELINE_NAME if train_filter is None else train_filter.name
        print(f'\n=== {name} ===')
        summary_df, _, fold_metrics = utils.run_repeated_kfold_training(
            X,
            y,
            lambda seed: train_catboost.build_model(seed, params),
            feature_names,
            model_name=name,
            n_splits=args.n_splits,
            groups=subject_groups,
            train_filter=train_filter,
            verbose=False,
            return_fold_metrics=True,
        )
        fold_metrics_by_config[name] = fold_metrics
        kept = 100.0 if train_filter is None else train_filter.kept_percent
        summary_df = summary_df.copy()
        summary_df['train_rows_kept_pct'] = kept
        summary_df['model'] = f'{name} (train kept {kept:.1f}%)'
        summaries.append(summary_df)
        print(
            f"  MAE {summary_df['mae_mean'].iloc[0]:.4f} "
            f"R2 {summary_df['r2_mean'].iloc[0]:.4f} "
            f"train rows kept {kept:.1f}%"
        )

    results = pd.concat(summaries, ignore_index=True)
    print('\n=== Train-fold quality filtering (validation folds unfiltered) ===')
    evaluation.print_comparison_table(results)

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    if BASELINE_NAME in fold_metrics_by_config and len(fold_metrics_by_config) > 1:
        paired = paired_table(fold_metrics_by_config)
        print('\n=== Paired per-fold deltas vs unfiltered (same splits; negative dMAE is better) ===')
        print(paired.to_string(index=False))
        print(
            'Folds of a repeated CV share training rows, so these p-values are optimistic; '
            'read them alongside the fold win counts.'
        )
        paired.to_csv(paired_path, index=False)
        print(f'\nSaved {results_path} and {paired_path}')
    else:
        print(f'\nSaved {results_path}')


if __name__ == '__main__':
    main()
