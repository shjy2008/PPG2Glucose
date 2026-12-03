"""Sweep windowed CatBoost (STTS) with product-style SQA filtering.

Protocol:
  1. Cut all windows; load every subject / every window as rows.
  2. Drop low-quality windows for both train and eval, either by:
       --sqa THRESH       absolute score cutoff (score <= THRESH dropped), or
       --drop-worst FRAC  drop the lowest FRAC of scores (e.g. 0.1 = worst 10%).
  3. If a subject has no accepted window, keep that subject's best-score window
     (fallback so nobody is dropped).
  4. Subject-wise CV; metrics pool by recording (subject+session mean).

Quality score comes from g7 (scoring only; not fed to the model):
  --method template       → g7_ppg_template_sqi
  --method ssqi           → g7_ppg_ssqi (skewness)
  --method ksqi           → 1/(1+kurtosis), higher=better
  --method skew_kurt      → skewness gated by kurtosis <= 5 (spike reject)
  --method template_kurt  → template gated by kurtosis <= 5

Examples:
  python ablate_window_sqa.py --dataset IPS --windows 20 --method ssqi --drop-worst 0.1,0.25
  python ablate_window_sqa.py --dataset IPS --windows 5,10 --sqa 0,0.85
  python ablate_window_sqa.py --dataset MUST --windows 1,2 --method ssqi --sqa 0,0.3
  python ablate_window_sqa.py --dataset IPS --windows 20 --method ssqi --drop-worst 0.20 --consensus-top 10
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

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

SCORE_COLS = {
    'template': 'g7_ppg_template_sqi',
    'ssqi': 'g7_ppg_ssqi',
    'ksqi': 'g7_ppg_ksqi',
    'skew_kurt': 'g7_ppg_skew_kurt_sqi',
    'template_kurt': 'g7_ppg_template_kurt_sqi',
}


def parse_floats(raw: str) -> list[float]:
    parts = [p.strip() for p in raw.split(',') if p.strip()]
    if not parts:
        raise SystemExit('expected a comma-separated list of numbers')
    return [float(p) for p in parts]


def normalize_method(raw: str) -> str:
    name = str(raw).strip().lower()
    if name in ('template', 'template_sqi', 'tsqi'):
        return 'template'
    if name in ('ssqi', 'skew', 'skewness'):
        return 'ssqi'
    if name in ('ksqi', 'kurt', 'kurtosis'):
        return 'ksqi'
    if name in ('skew_kurt', 'ssqi_kurt', 'skewness_kurtosis'):
        return 'skew_kurt'
    if name in ('template_kurt', 'template_ksqi', 'tsqi_kurt'):
        return 'template_kurt'
    raise SystemExit(
        f'unknown --method {raw!r} '
        f'(expected template|ssqi|ksqi|skew_kurt|template_kurt)'
    )


def score_col(method: str) -> str:
    return SCORE_COLS[normalize_method(method)]


def method_label(
    window_seconds: float,
    sqa: float | None,
    method: str,
    drop_worst: float | None = None,
) -> str:
    if window_seconds <= 0:
        cut = 'full signal (LSPO)'
    else:
        cut = f'window {window_seconds:g}s (STTS, session-mean eval)'
    if drop_worst is not None:
        drop = (
            f'drop worst {100.0 * float(drop_worst):.0f}% {method} '
            f'(subject best-window fallback)'
        )
    elif sqa is None:
        drop = 'no SQA drop'
    else:
        drop = f'drop {method}<={sqa:g} (subject best-window fallback)'
    return f'{cut}, {drop}'


def recording_eval_groups(
    subjects: Optional[np.ndarray],
    sessions: Optional[np.ndarray],
    n_rows: int,
) -> tuple[Optional[np.ndarray], int]:
    """One eval unit per recording = (subject_ID, session_ID)."""
    if subjects is None and sessions is None:
        return None, n_rows
    if sessions is None:
        groups = np.asarray(subjects)
        return groups, int(len(np.unique(groups)))
    if subjects is None:
        groups = np.asarray(sessions).astype(str)
        return groups, int(len(np.unique(groups)))
    groups = np.asarray(
        [f'{subject}:{session}' for subject, session in zip(subjects, sessions)]
    )
    return groups, int(len(np.unique(groups)))


def sqa_keep_mask(
    scores: pd.Series,
    subjects: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, int]:
    """Keep score > threshold; if a subject keeps nothing, keep their best window."""
    scores_np = scores.to_numpy(dtype=float)
    keep = np.asarray(~(scores_np <= float(threshold)), dtype=bool)
    n_fallback = 0
    for subject in np.unique(subjects):
        idx = np.flatnonzero(subjects == subject)
        if keep[idx].any():
            continue
        best = idx[int(np.nanargmax(scores_np[idx]))]
        keep[best] = True
        n_fallback += 1
    return keep, n_fallback


def sqa_drop_worst_mask(
    scores: pd.Series,
    subjects: np.ndarray,
    fraction: float,
) -> tuple[np.ndarray, int, float]:
    """Drop the lowest ``fraction`` of scores globally; subject best-window fallback."""
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError(f'drop-worst fraction must be in (0, 1), got {fraction}')
    scores_np = scores.to_numpy(dtype=float)
    threshold = float(np.nanquantile(scores_np, float(fraction)))
    return (*sqa_keep_mask(scores, subjects, threshold), threshold)


def row_from_summary(
    label: str,
    summary_df: pd.DataFrame,
    n_rows: int,
    n_subj: int,
    n_sessions: int,
    kept_pct: float,
    n_fallback: int,
) -> dict:
    row = summary_df.iloc[0]
    return {
        'Method used': label,
        'n_rows': n_rows,
        'n_subjects': n_subj,
        'n_eval_sessions': n_sessions,
        'kept_%': f'{kept_pct:.1f}',
        'n_fallback_subj': n_fallback,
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


def load_windowed(
    dataset: str,
    window_seconds: float,
    ppg_seconds: float | None,
    method: str,
):
    """Load all windows; never apply PPG_SQA_THRESHOLD. g7 enabled for scoring only."""
    config.PPG_SQA_THRESHOLD[dataset] = None
    config.PPG_SQA_METHOD[dataset] = method
    model_groups = tuple(config.PPG_FEATURE_GROUPS[dataset])
    config.PPG_FEATURE_GROUPS[dataset] = tuple(dict.fromkeys(model_groups + ('g7',)))

    ds = data_loader.load_dataset(
        dataset,
        window_seconds=window_seconds,
        ppg_seconds=ppg_seconds,
    )
    X, y, feature_names, groups, sessions = data_loader.split(
        ds, return_groups=True, return_sessions=True
    )

    allowed = set(config.basic_feature_keys(dataset))
    extra = [
        k for k in ('sex', 'age', 'height', 'weight', 'bmi')
        if k in X.columns and k not in allowed
    ]
    if extra:
        X = X.drop(columns=extra)
        feature_names = [name for name in feature_names if name not in extra]

    col = score_col(method)
    if col not in X.columns:
        raise SystemExit(
            f'Missing {col}; enable g7 and refresh feature cache if needed'
        )
    quality = X[[col]].copy()
    g7_cols = [c for c in X.columns if c.startswith('g7_')]
    X = X.drop(columns=g7_cols)
    feature_names = [name for name in feature_names if name not in g7_cols]

    config.PPG_FEATURE_GROUPS[dataset] = model_groups
    eval_groups, n_sessions = recording_eval_groups(groups, sessions, len(y))
    return X, y, feature_names, groups, quality, eval_groups, n_sessions, col


def apply_global_sqa(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    groups: Optional[np.ndarray],
    quality: pd.DataFrame,
    eval_groups: Optional[np.ndarray],
    sqa: float | None,
    score_column: str,
    drop_worst: float | None = None,
):
    """Subset rows by quality score; subject fallback when filtering is set."""
    if sqa is None and drop_worst is None:
        n_sessions = (
            int(len(np.unique(eval_groups))) if eval_groups is not None else len(y)
        )
        return X, y, feature_names, groups, eval_groups, n_sessions, 100.0, 0, None

    if groups is None:
        raise SystemExit('SQA with subject fallback requires subject groups')

    if drop_worst is not None:
        keep, n_fallback, threshold = sqa_drop_worst_mask(
            quality[score_column], np.asarray(groups), drop_worst
        )
    else:
        threshold = float(sqa)
        keep, n_fallback = sqa_keep_mask(
            quality[score_column], np.asarray(groups), threshold
        )

    kept_pct = 100.0 * float(keep.mean())
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)
    groups = np.asarray(groups)[keep]
    eval_groups = None if eval_groups is None else np.asarray(eval_groups)[keep]
    n_sessions = (
        int(len(np.unique(eval_groups))) if eval_groups is not None else len(y)
    )
    return X, y, feature_names, groups, eval_groups, n_sessions, kept_pct, n_fallback, threshold


def apply_consensus_top(
    X: pd.DataFrame,
    feature_names: list[str],
    consensus_top: int | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Keep fixed consensus top-N columns (same list as train_catboost --consensus-top)."""
    if consensus_top is None:
        return X, feature_names
    from consensus_top_features import RANKINGS, consensus

    wanted = [row['feature'] for row in consensus(RANKINGS, top=consensus_top)]
    keep = [name for name in wanted if name in X.columns]
    missing = [name for name in wanted if name not in X.columns]
    if missing:
        print(f'--consensus-top: missing {len(missing)} features (skipped): {missing}')
    if not keep:
        raise SystemExit('--consensus-top: none of the consensus features are in X')
    print(f'Using fixed consensus top {consensus_top}: {len(keep)} features')
    return X[keep], keep


def run_one(
    dataset: str,
    window_seconds: float,
    sqa: float | None,
    method: str,
    score_column: str,
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    groups: Optional[np.ndarray],
    quality: pd.DataFrame,
    eval_groups: Optional[np.ndarray],
    drop_worst: float | None = None,
    consensus_top: int | None = None,
) -> dict:
    label = method_label(window_seconds, sqa, method, drop_worst=drop_worst)
    if consensus_top is not None:
        label = f'{label} + consensus top{consensus_top}'
    print(f'\n===== {dataset}: {label} =====', flush=True)

    X, y, feature_names, groups, eval_groups, n_sessions, kept_pct, n_fallback, threshold = (
        apply_global_sqa(
            X,
            y,
            feature_names,
            groups,
            quality,
            eval_groups,
            sqa,
            score_column,
            drop_worst=drop_worst,
        )
    )
    X, feature_names = apply_consensus_top(X, feature_names, consensus_top)
    n_subj = len(np.unique(groups)) if groups is not None else len(y)
    use_eval_groups = eval_groups if window_seconds > 0 else None
    thr_msg = '' if threshold is None else f', effective_thr={threshold:.4g}'
    print(
        f'{len(y)} window rows ({kept_pct:.1f}% kept, {n_fallback} subject fallbacks'
        f'{thr_msg}), '
        f'{n_subj} subjects, {n_sessions} eval sessions, {X.shape[1]} features, '
        f'session_mean_eval={use_eval_groups is not None}',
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
        eval_groups=use_eval_groups,
        y_unit='mmol/L',
        plot_clarke=False,
    )
    return row_from_summary(
        label, summary_df, len(y), n_subj, n_sessions, kept_pct, n_fallback
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=('MUST', 'IPS', 'vitaldb', 'Hb_PPG'))
    p.add_argument(
        '--windows',
        default='1',
        help='Comma-separated window lengths in seconds; 0 = full signal. Default: 1',
    )
    p.add_argument(
        '--method',
        default='template',
        help='SQA score: template|ssqi|ksqi|skew_kurt|template_kurt',
    )
    p.add_argument(
        '--sqa',
        default='0',
        help='Comma-separated absolute score thresholds for train+eval drop; '
             '0 = no drop. Ignored if --drop-worst is set. Default: 0',
    )
    p.add_argument(
        '--drop-worst',
        default='',
        help='Comma-separated fractions of lowest-quality windows to drop '
             '(e.g. 0.1,0.25). Dataset-adaptive; preferred over absolute --sqa.',
    )
    p.add_argument(
        '--consensus-top',
        type=int,
        default=None,
        metavar='N',
        help='After SQA, keep fixed consensus top-N features '
             '(avg rank across IPS/MUST/VitalDB; see consensus_top_features.py).',
    )
    p.add_argument('--ppg-seconds', type=float, default=None)
    args = p.parse_args()

    dataset = config.resolve_config_dataset(args.dataset)
    method = normalize_method(args.method)
    windows = parse_floats(args.windows)
    drop_worst_values: list[float | None]
    if str(args.drop_worst).strip():
        drop_worst_values = parse_floats(args.drop_worst)
        sqa_values: list[float | None] = [None]
    else:
        drop_worst_values = [None]
        sqa_values = [None if v == 0 else v for v in parse_floats(args.sqa)]

    ppg_seconds = args.ppg_seconds
    if dataset == 'vitaldb' and ppg_seconds is None:
        ppg_seconds = config.DEFAULT_VITALDB_PPG_SECONDS

    results_path = Path(f'results/{dataset.lower()}_window_sqa.csv')
    results_path.parent.mkdir(parents=True, exist_ok=True)

    prev_sqa = config.PPG_SQA_THRESHOLD.get(dataset)
    prev_method = config.PPG_SQA_METHOD.get(dataset)
    prev_groups = config.PPG_FEATURE_GROUPS.get(dataset)
    rows = []
    try:
        for window_seconds in windows:
            X, y, feature_names, groups, quality, eval_groups, n_sessions, col = (
                load_windowed(dataset, window_seconds, ppg_seconds, method)
            )
            print(
                f'\nLoaded window={window_seconds}: {len(y)} rows, '
                f'{n_sessions} sessions for eval pooling, '
                f'{method} mean={quality[col].mean():.3f} '
                f'p25={quality[col].quantile(0.25):.3f} '
                f'p50={quality[col].median():.3f}',
                flush=True,
            )
            for drop_worst in drop_worst_values:
                for sqa in sqa_values:
                    rows.append(
                        run_one(
                            dataset, window_seconds, sqa, method, col,
                            X, y, feature_names, groups, quality, eval_groups,
                            drop_worst=drop_worst,
                            consensus_top=args.consensus_top,
                        )
                    )
    finally:
        config.PPG_SQA_THRESHOLD[dataset] = prev_sqa
        if prev_method is not None:
            config.PPG_SQA_METHOD[dataset] = prev_method
        if prev_groups is not None:
            config.PPG_FEATURE_GROUPS[dataset] = prev_groups

    display_cols = [
        'Method used',
        'n_rows',
        'n_subjects',
        'n_eval_sessions',
        'kept_%',
        'n_fallback_subj',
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
    out = pd.DataFrame(rows)
    out.to_csv(results_path, index=False)
    print('\n' + out[display_cols].to_string(index=False))
    print(f'\nWrote {results_path}')
    print(
        '\nNote: SQA drops bad windows globally (train+eval); '
        'subjects with zero good windows keep their best-score window. '
        'Use --drop-worst 0.1 to drop the lowest-scoring 10% without tuning a threshold.'
    )


if __name__ == '__main__':
    main()
