"""Shared CLI, data preparation, and CV runner for tabular experiment scripts.

Keeps TabICL, TabPFN, TabM (and future tabular models) strictly aligned with
the root ``train_catboost.py`` preprocessing, split protocols (RTTS / STTS /
PAS / LSPO), demographic filtering, and metric reporting.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import data_loader  # noqa: E402
import utils  # noqa: E402
from config import (  # noqa: E402
    DEFAULT_SEEDS,
    DEFAULT_VITALDB_PPG_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    USE_GPU,
    basic_feature_keys,
    ppg_best_segment_seconds,
    ppg_csv_column,
    ppg_feature_groups,
    ppg_filter,
    ppg_sqa_method,
    ppg_sqa_threshold,
    ppg_target_fs,
    resolve_config_dataset,
    resolve_ppg_center_window_seconds,
    use_interaction_features,
)
from data_loader import (  # noqa: E402
    add_prediction_label_argument,
    resolve_dataset_root,
    retarget_tabular_frame,
)


@dataclass
class PreparedTabularData:
    X: pd.DataFrame
    y: pd.Series
    feature_names: list[str]
    groups: Optional[np.ndarray]
    sessions: Optional[np.ndarray]
    label: str
    y_unit: str
    plot_clarke: bool
    split_protocol: str
    window_seconds: float
    ppg_seconds: Optional[float]


def enable_numpy_pickle_compat() -> None:
    """Allow NumPy 1.x envs (needed by torch 2.2 on macOS x86_64) to read NumPy 2 pickles."""
    import importlib.util

    if importlib.util.find_spec('numpy._core.numeric') is not None:
        return
    for sub in ('', '.numeric', '.multiarray', '.umath', '._multiarray_umath', '.fromnumeric', '.overrides'):
        target = 'numpy._core' + sub
        if target in sys.modules:
            continue
        try:
            sys.modules[target] = __import__('numpy.core' + sub, fromlist=['*'])
        except ImportError:
            pass


def require_torch_numpy(model_label: str) -> None:
    """Fail fast with an actionable message when torch/NumPy ABI mismatches."""
    import torch

    try:
        arr = np.zeros(2, dtype=np.float32)
        tensor = torch.from_numpy(arr)
        _ = tensor.numpy()
        out = torch.zeros(2)
        out[np.zeros(2, dtype=bool)] = 1.0
    except Exception as exc:
        raise SystemExit(
            f'{model_label} needs PyTorch and NumPy to share arrays cleanly. '
            f'Current env has torch {torch.__version__} and NumPy {np.__version__} '
            f'({exc}). If using torch 2.2.x (e.g. macOS x86_64), install numpy<2 '
            f'or use a separate conda/venv environment (e.g. conda activate AIML402).'
        )


def resolve_device(requested: str = 'auto') -> str:
    """Resolve ``auto`` -> ``cuda`` (when available and USE_GPU is not False) else ``cpu``."""
    value = (requested or 'auto').strip().lower()
    if value != 'auto':
        return value
    try:
        import torch
    except ImportError:
        return 'cpu'
    if USE_GPU is not False and torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def parse_seeds(raw: Optional[str]) -> Optional[tuple[int, ...]]:
    if raw is None or not str(raw).strip():
        return None
    parts = [part.strip() for part in str(raw).split(',') if part.strip()]
    if not parts:
        return None
    return tuple(int(part) for part in parts)


def add_common_tabular_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        '--dataset',
        default='IPS',
        help='IPS, MUST, vitaldb, Hb_PPG, or a path',
    )
    parser.add_argument(
        '--ppg-seconds',
        type=float,
        default=None,
        help='Center-crop PPG to this many seconds around mid-file. '
             'Default: 60 for vitaldb, full signal for other datasets. 0 = full signal.',
    )
    parser.add_argument(
        '--params',
        default=None,
        help='JSON file with model hyperparameters (flat dict or {"params": {...}})',
    )
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument(
        '--seeds',
        default=None,
        help='Comma-separated CV seeds (e.g. "42" for quick screening; '
             f'default: {",".join(map(str, DEFAULT_SEEDS))})',
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Use only the first N label files',
    )
    parser.add_argument(
        '--window-seconds',
        type=float,
        default=None,
        help='Non-overlapping PPG window length in seconds '
             '(default: config.DEFAULT_WINDOW_SECONDS; 0 = full)',
    )
    parser.add_argument(
        '--subject-wise',
        action='store_true',
        help='Use GroupKFold so the same subject_ID never appears in both train and val '
             '(auto-enabled when any subject has multiple samples, e.g. MUST or windowed PPG)',
    )
    parser.add_argument(
        '--sample-wise',
        action='store_true',
        help='Force random KFold over rows (ignore subject_ID). Useful to reproduce '
             'leaky segment-level splits (RTTS); overrides auto subject-wise CV.',
    )
    parser.add_argument(
        '--pas',
        action='store_true',
        help='Participant-aware split: hold out a session from subjects with 2+ '
             'recordings; single-session subjects stay in train. MUST and VitalDB only.',
    )
    parser.add_argument(
        '--consensus-top',
        type=int,
        default=None,
        metavar='N',
        help='Keep fixed consensus top-N features (avg rank across IPS/MUST/VitalDB; '
             'see consensus_top_features.py).',
    )
    parser.add_argument('--top', type=int, default=20, help='Number of top features to print')
    parser.add_argument(
        '--refresh-cache',
        action='store_true',
        default=False,
        help='Re-extract PPG features and overwrite the feature cache (default: reuse cache)',
    )
    parser.add_argument(
        '--only-basic',
        action='store_true',
        help='Drop PPG features; train on BASIC_FEATURE_KEYS only (demographics baseline)',
    )
    parser.add_argument(
        '--device',
        default='auto',
        help='Compute device: auto (cuda if available else cpu), cpu, cuda, or mps',
    )
    parser.add_argument(
        '--print-train-mae',
        action='store_true',
        help='Also fit on full X to report diagnostic Training MAE (off by default to save time)',
    )
    parser.add_argument(
        '--save-json',
        default=None,
        help='Optional path to save CV summary metrics and run metadata as JSON',
    )
    add_prediction_label_argument(parser, keep_flag='--only-basic')
    return parser


def load_json_params(
    dataset: str,
    default_params: dict,
    dataset_params: dict,
    path: Optional[str] = None,
) -> dict:
    base = {**default_params, **dataset_params.get(resolve_config_dataset(dataset), {})}
    if path is None:
        return base
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    override = dict(payload['params']) if 'params' in payload else dict(payload)
    return {**base, **override}


def _infer_protocol_name(mode: Optional[str], window_seconds: float, has_groups: bool) -> str:
    if mode == 'pas':
        return 'PAS'
    if mode == 'sample':
        return 'RTTS' if window_seconds > 0 else 'Sample-KFold'
    if window_seconds > 0:
        return 'STTS'
    return 'LSPO' if has_groups else 'LSPO'


def prepare_tabular_data(args: argparse.Namespace) -> PreparedTabularData:
    enable_numpy_pickle_compat()
    window_seconds = (
        DEFAULT_WINDOW_SECONDS if args.window_seconds is None else float(args.window_seconds)
    )
    ppg_seconds = args.ppg_seconds
    if resolve_config_dataset(args.dataset) == 'vitaldb' and ppg_seconds is None:
        ppg_seconds = DEFAULT_VITALDB_PPG_SECONDS
    center = resolve_ppg_center_window_seconds(ppg_seconds)
    root = resolve_dataset_root(args.dataset)
    if center is None:
        print(f'PPG: root={root}, using full on-disk signal')
    else:
        print(f'PPG: root={root}, center-crop {center:g} s')

    ds = data_loader.load_dataset(
        args.dataset,
        max_samples=args.max_samples,
        window_seconds=window_seconds,
        refresh_cache=args.refresh_cache,
        ppg_seconds=ppg_seconds,
    )
    ds, label, y_unit, plot_clarke = retarget_tabular_frame(ds, args.label)

    multi_sample_subjects = (
        'subject_ID' in ds.columns and ds.groupby('subject_ID').size().max() > 1
    )
    mode = utils.exclusive_split_mode(
        sample_wise=args.sample_wise,
        subject_wise=args.subject_wise,
        pas=args.pas,
    )
    print(
        f'Using dataset: {args.dataset} '
        f'(window_seconds={window_seconds}, ppg_filter={ppg_filter(args.dataset)}, '
        f'target_fs={ppg_target_fs(args.dataset)}, '
        f'best_segment_seconds={ppg_best_segment_seconds(args.dataset)}, '
        f'feature_groups={ppg_feature_groups(args.dataset)}, '
        f'ppg_csv_column={ppg_csv_column(args.dataset)}, '
        f'sqa_method={ppg_sqa_method(args.dataset)}, '
        f'sqa_threshold={ppg_sqa_threshold(args.dataset)})'
    )

    sessions = None
    if mode == 'pas':
        X, y, feature_names, groups, sessions = data_loader.split(
            ds, return_groups=True, return_sessions=True
        )
        if groups is None or sessions is None:
            raise SystemExit('PAS requires subject_ID and session_ID (MUST or vitaldb)')
        print(utils.pas_split_summary(groups, sessions))
    elif mode != 'sample' and (mode == 'subject' or multi_sample_subjects):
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
        if mode == 'sample':
            print(
                f'Sample-wise CV (KFold over rows; subject leakage allowed): '
                f'{len(y)} samples'
            )

    feature_names = list(feature_names)
    if label != 'glucose' and label in X.columns:
        X = X.drop(columns=[label])
        feature_names = [name for name in feature_names if name != label]
        print(f'Dropped {label} from X (would leak the prediction target)')

    if args.only_basic:
        keys = [k for k in basic_feature_keys(args.dataset) if k in X.columns]
        missing = [k for k in basic_feature_keys(args.dataset) if k not in X.columns]
        if missing:
            print(f'--only-basic: dropping missing demographic keys {missing}')
        if not keys:
            raise SystemExit(
                '--only-basic requires demographic columns from BASIC_FEATURE_KEYS; '
                f'none found in X ({list(X.columns)[:12]}…)'
            )
        X = X[keys]
        feature_names = keys
        print(f'PPG dropped; demographics only: {keys}')
    elif label != 'glucose':
        demo_keys = [k for k in ('sex', 'age', 'height', 'weight', 'bmi') if k in X.columns]
        if demo_keys:
            X = X.drop(columns=demo_keys)
            feature_names = [name for name in feature_names if name not in demo_keys]
            print(f'PPG-only {label}: dropped demographics {demo_keys}')
    else:
        allowed = set(basic_feature_keys(args.dataset))
        extra = [
            k for k in ('sex', 'age', 'height', 'weight', 'bmi')
            if k in X.columns and k not in allowed
        ]
        if extra:
            X = X.drop(columns=extra)
            feature_names = [name for name in feature_names if name not in extra]
            print(f'Glucose inputs: dropped non-BASIC demos {extra}')

    if use_interaction_features(args.dataset) and not args.only_basic:
        X, added = utils.add_interaction_features(X)
        if added:
            feature_names = list(feature_names) + added
            print(f'Added {len(added)} interaction features: {added}')

    if args.consensus_top is not None:
        from consensus_top_features import RANKINGS, consensus

        wanted = [row['feature'] for row in consensus(RANKINGS, top=args.consensus_top)]
        keep = [name for name in wanted if name in X.columns]
        missing = [name for name in wanted if name not in X.columns]
        if missing:
            print(f'--consensus-top: missing {len(missing)} features (skipped): {missing}')
        if not keep:
            raise SystemExit('--consensus-top: none of the consensus features are in X')
        X = X[keep]
        feature_names = keep
        print(f'Using fixed consensus top {args.consensus_top}: {len(keep)} features')

    protocol = _infer_protocol_name(mode, window_seconds, groups is not None)
    print(
        f'Data for training - X.size: {X.shape[0]}, y.size: {y.shape[0]}, '
        f'features: {X.shape[1]}, protocol: {protocol}'
    )
    return PreparedTabularData(
        X=X,
        y=y,
        feature_names=feature_names,
        groups=groups,
        sessions=sessions,
        label=label,
        y_unit=y_unit,
        plot_clarke=plot_clarke,
        split_protocol=protocol,
        window_seconds=window_seconds,
        ppg_seconds=ppg_seconds,
    )


@contextlib.contextmanager
def _override_default_seeds(seeds: Optional[Sequence[int]]):
    if seeds is None:
        yield tuple(DEFAULT_SEEDS)
        return
    prev = utils.DEFAULT_SEEDS
    chosen = tuple(int(s) for s in seeds)
    utils.DEFAULT_SEEDS = chosen
    try:
        yield chosen
    finally:
        utils.DEFAULT_SEEDS = prev


def run_tabular_cv(
    data: PreparedTabularData,
    model_factory: Callable[[int], object],
    *,
    model_name: str,
    args: argparse.Namespace,
    extra_meta: Optional[dict] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seeds_override = parse_seeds(getattr(args, 'seeds', None))
    with _override_default_seeds(seeds_override) as active_seeds:
        if getattr(args, 'print_train_mae', False):
            X_clean = data.X.replace([np.inf, -np.inf], np.nan)
            X_imp = SimpleImputer(strategy='median').fit_transform(X_clean)
            X_scaled = StandardScaler().fit_transform(X_imp)
            X_fit = pd.DataFrame(X_scaled, columns=data.X.columns, index=data.X.index)
            all_preds = []
            for seed in active_seeds:
                model = model_factory(seed)
                model.fit(X_fit, data.y)
                all_preds.append(np.asarray(model.predict(X_fit), dtype=float))
            training_pred = np.mean(np.column_stack(all_preds), axis=1)
            mae = float(np.mean(np.abs(training_pred - data.y.to_numpy(dtype=float))))
            print(f'Training MAE: {mae:.4f} {data.y_unit}')

        summary_df, fi = utils.run_repeated_kfold_training(
            data.X,
            data.y,
            model_factory,
            data.feature_names,
            model_name=model_name,
            n_splits=args.n_splits,
            groups=data.groups,
            sessions=data.sessions,
            y_unit=data.y_unit,
            plot_clarke=data.plot_clarke,
        )

    n_evaluations = int(summary_df['n_evaluations'].iloc[0])
    if fi.empty:
        print(f'\n{model_name} has no per-feature importances.')
    else:
        top = fi.head(args.top)[['feature']].copy()
        top['%'] = 100.0 * fi.head(args.top)['importance'].to_numpy()
        print(f'\nTop {args.top} features (mean % importance over {n_evaluations} fits):')
        print(top.to_string(index=False, formatters={'%': '{:.2f}'.format}))

    save_json = getattr(args, 'save_json', None)
    if save_json:
        out_path = Path(save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'model': model_name,
            'dataset': args.dataset,
            'resolved_dataset': resolve_config_dataset(args.dataset),
            'label': data.label,
            'y_unit': data.y_unit,
            'protocol': data.split_protocol,
            'window_seconds': data.window_seconds,
            'ppg_seconds': data.ppg_seconds,
            'only_basic': bool(args.only_basic),
            'n_samples': int(data.X.shape[0]),
            'n_features': int(data.X.shape[1]),
            'n_splits': int(args.n_splits),
            'seeds': list(seeds_override) if seeds_override is not None else list(DEFAULT_SEEDS),
            'extra': extra_meta or {},
            'summary': summary_df.to_dict(orient='records'),
        }
        out_path.write_text(json.dumps(payload, indent=2, default=str), encoding='utf-8')
        print(f'Saved summary JSON to {out_path}')

    return summary_df, fi
