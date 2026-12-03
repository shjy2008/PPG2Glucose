"""Sweep MUST CatBoost demographic + PPG group combinations (load once, subset)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import config
import data_loader
import train_catboost
import utils

DATASET = 'MUST'
BASELINE_DEMO = ('age',)
BASELINE_GROUPS = ('g3', 'g4', 'g5', 'g6')
BASELINE_MAE = 0.7119

DEMO_CANDIDATES = [
    (),
    ('age',),
    ('bmi',),
    ('sex',),
    ('age', 'bmi'),
    ('age', 'sex'),
    ('bmi', 'sex'),
    ('age', 'height', 'weight'),
    ('age', 'bmi', 'sex'),
    ('age', 'height', 'weight', 'bmi'),
    ('sex', 'age', 'height', 'weight', 'bmi'),
]

# Around baseline: leave-one-out, add-one, drop-two, and a few curated sets.
GROUP_CANDIDATES = [
    ('g3', 'g4', 'g5', 'g6'),  # baseline
    ('g4', 'g5', 'g6'),
    ('g3', 'g5', 'g6'),
    ('g3', 'g4', 'g6'),
    ('g3', 'g4', 'g5'),
    ('g1', 'g3', 'g4', 'g5', 'g6'),
    ('g2', 'g3', 'g4', 'g5', 'g6'),
    ('g1', 'g2', 'g3', 'g4', 'g5', 'g6'),
    ('g3', 'g4', 'g5', 'g6', 'g7'),
    ('g1', 'g4', 'g5', 'g6'),
    ('g2', 'g4', 'g5', 'g6'),
    ('g1', 'g2', 'g4', 'g5', 'g6'),
    ('g4', 'g5'),
    ('g5', 'g6'),
    ('g3', 'g4'),
    ('g1', 'g3', 'g4', 'g5'),
    ('g1', 'g2', 'g3', 'g4', 'g5'),
    ('g2', 'g3', 'g4', 'g5'),
    ('g3', 'g4', 'g5', 'g7'),
    ('g4', 'g5', 'g6', 'g7'),
]


def _fmt(keys: Iterable[str]) -> str:
    keys = tuple(keys)
    return ','.join(keys) if keys else '(none)'


def _select_columns(all_cols: list[str], demos: tuple[str, ...], groups: tuple[str, ...]) -> list[str]:
    keep = set(demos)
    for g in groups:
        keep.update(c for c in all_cols if c.startswith(f'{g}_'))
    return [c for c in all_cols if c in keep]


def _metric_from_summary(summary_df: pd.DataFrame) -> dict:
    return {
        'mae': float(summary_df['mae_mean'].iloc[0]),
        'rmse': float(summary_df['rmse_mean'].iloc[0]),
        'r2': float(summary_df['r2_mean'].iloc[0]),
    }


def main():
    # Load full feature pool once.
    config.BASIC_FEATURE_KEYS[DATASET] = ('sex', 'age', 'height', 'weight', 'bmi')
    config.PPG_FEATURE_GROUPS[DATASET] = ('g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'g7')

    ds = data_loader.load_dataset(DATASET)
    X_full, y, feature_names, subject_groups = data_loader.split(ds, return_groups=True)
    params = train_catboost.load_params(DATASET)
    print(
        f'Loaded {len(y)} samples, {len(np.unique(subject_groups))} subjects, '
        f'{X_full.shape[1]} features. Sweeping combinations...\n'
    )

    # Priority grid: all demos x curated groups, plus demos x baseline groups,
    # plus age x all group candidates.
    combos: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    seen = set()

    def add(demos, ppg_groups):
        key = (demos, ppg_groups)
        if key not in seen:
            seen.add(key)
            combos.append(key)

    add(BASELINE_DEMO, BASELINE_GROUPS)
    for demos in DEMO_CANDIDATES:
        add(demos, BASELINE_GROUPS)
    for ppg_groups in GROUP_CANDIDATES:
        add(BASELINE_DEMO, ppg_groups)
    # Cross a few interesting demos with leave-one-out / add-one groups.
    for demos in [(), ('bmi',), ('age', 'bmi'), ('sex',), ('age', 'sex')]:
        for ppg_groups in [
            ('g4', 'g5', 'g6'),
            ('g3', 'g4', 'g5'),
            ('g1', 'g3', 'g4', 'g5', 'g6'),
            ('g2', 'g3', 'g4', 'g5', 'g6'),
            ('g1', 'g2', 'g3', 'g4', 'g5', 'g6'),
            ('g3', 'g4', 'g5', 'g6', 'g7'),
        ]:
            add(demos, ppg_groups)

    results = []
    for i, (demos, ppg_groups) in enumerate(combos, start=1):
        cols = _select_columns(feature_names, demos, ppg_groups)
        if not cols:
            print(f'[{i}/{len(combos)}] skip empty: demo={_fmt(demos)} groups={_fmt(ppg_groups)}')
            continue
        print(
            f'[{i}/{len(combos)}] demo={_fmt(demos):30s} groups={_fmt(ppg_groups):35s} '
            f'n={len(cols)} ...',
            flush=True,
        )
        summary_df, _ = utils.run_repeated_kfold_training(
            X_full[cols],
            y,
            lambda seed: train_catboost.build_model(seed, params),
            cols,
            model_name='catboost',
            n_splits=5,
            groups=subject_groups,
            verbose=False,
        )
        metrics = _metric_from_summary(summary_df)
        is_baseline = demos == BASELINE_DEMO and ppg_groups == BASELINE_GROUPS
        delta = metrics['mae'] - BASELINE_MAE
        mark = ' BASELINE' if is_baseline else (' *BETTER*' if metrics['mae'] < BASELINE_MAE else '')
        print(
            f'         MAE={metrics["mae"]:.4f}  R2={metrics["r2"]:+.4f}  '
            f'delta={delta:+.4f}{mark}',
            flush=True,
        )
        results.append({
            'demo': _fmt(demos),
            'groups': _fmt(ppg_groups),
            'n_features': len(cols),
            **metrics,
            'delta_mae': delta,
            'is_baseline': is_baseline,
        })

    df = pd.DataFrame(results).sort_values(['mae', 'r2'], ascending=[True, False]).reset_index(drop=True)
    print('\n=== Top 15 by MAE ===')
    print(df.head(15).to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    better = df[df['mae'] < BASELINE_MAE - 1e-6]
    print(f'\nBeat baseline MAE {BASELINE_MAE:.4f}: {len(better)} / {len(df)} combos')
    if len(better):
        best = better.iloc[0]
        print(
            f'Best: demo={best["demo"]} groups={best["groups"]} '
            f'MAE={best["mae"]:.4f} R2={best["r2"]:+.4f} (delta={best["delta_mae"]:+.4f})'
        )
    else:
        print('No combination beat the baseline.')

    out = 'results/must_feature_ablation.csv'
    Path('results').mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f'\nSaved full table to {out}')


if __name__ == '__main__':
    main()
