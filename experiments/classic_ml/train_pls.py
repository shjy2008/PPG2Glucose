import argparse

import numpy as np
from sklearn.cross_decomposition import PLSRegression

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import data_loader
import utils
from config import DEFAULT_WINDOW_SECONDS, basic_feature_keys


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='IPS', help='IPS, MUST, vitaldb, Hb_PPG, or a path')
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument(
        '--components',
        type=int,
        default=2,
        help='Number of PLS components. 2 was best on IPS and MUST; more overfits.',
    )
    p.add_argument(
        '--subject-wise',
        action='store_true',
        help='GroupKFold by subject_ID. Auto-enabled when a subject has multiple rows.',
    )
    p.add_argument(
        '--window-seconds',
        type=float,
        default=None,
        help='Non-overlapping PPG window length in seconds (default: config.DEFAULT_WINDOW_SECONDS; 0=full)',
    )
    return p


def build_model(n_components: int):
    def factory(_seed: int):
        return PLSRegression(n_components=n_components, scale=True)

    return factory


def main():
    args = build_parser().parse_args()
    window_seconds = (
        DEFAULT_WINDOW_SECONDS if args.window_seconds is None else args.window_seconds
    )
    ds = data_loader.load_dataset(args.dataset, window_seconds=window_seconds)
    multi_sample_subjects = (
        'subject_ID' in ds.columns and ds.groupby('subject_ID').size().max() > 1
    )
    subject_wise = args.subject_wise or multi_sample_subjects
    print(f'Using dataset: {args.dataset} (window_seconds={window_seconds})')
    if subject_wise:
        X, y, feature_names, groups = data_loader.split(ds, return_groups=True)
        if groups is None:
            raise RuntimeError('subject-wise CV requires subject_ID in the dataset')
        print(
            f'Subject-wise CV: {len(np.unique(groups))} unique subjects '
            f'across {len(y)} samples'
        )
    else:
        X, y, feature_names = data_loader.split(ds)
        groups = None
    allowed = set(basic_feature_keys(args.dataset))
    extra = [
        k for k in ('sex', 'age', 'height', 'weight', 'bmi')
        if k in X.columns and k not in allowed
    ]
    if extra:
        X = X.drop(columns=extra)
        feature_names = [name for name in feature_names if name not in extra]
        print(f'Glucose inputs: dropped non-BASIC demos {extra}')
    n_components = min(args.components, X.shape[1])
    if n_components < args.components:
        print(f'Capping PLS components at {n_components} (features={X.shape[1]})')
    print(
        f'Data for training - X.size: {X.shape[0]}, y.size: {y.shape[0]}, '
        f'features: {X.shape[1]}, components: {n_components}'
    )
    utils.run_repeated_kfold_training(
        X,
        y,
        build_model(n_components),
        feature_names=None,
        model_name='pls',
        n_splits=args.n_splits,
        groups=groups,
    )


if __name__ == '__main__':
    main()
