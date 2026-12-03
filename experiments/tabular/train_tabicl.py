"""Train and evaluate TabICLRegressor under the unified PPG-BGL evaluation protocol.

Examples (run from code/):
  python experiments/tabular/train_tabicl.py --dataset IPS
  python experiments/tabular/train_tabicl.py --dataset MUST
  python experiments/tabular/train_tabicl.py --dataset vitaldb --device cuda
  python experiments/tabular/train_tabicl.py --dataset vitaldb --pas
  python experiments/tabular/train_tabicl.py --dataset IPS --window-seconds 10            # STTS
  python experiments/tabular/train_tabicl.py --dataset IPS --sample-wise --window-seconds 10  # RTTS
  python experiments/tabular/train_tabicl.py --dataset IPS --seeds 42                   # fast screen
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

if sys.platform == 'darwin':
    # Pre-import torch before sklearn/scipy so PyTorch initializes OpenMP cleanly
    # with full CPU threads instead of segfaulting against sklearn's libomp.
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    try:
        import torch as _torch  # noqa: F401
    except ImportError:
        pass

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.tabular import common  # noqa: E402

DEFAULT_PARAMS = {
    'n_estimators': 8,
    'batch_size': 8,
}

DATASET_PARAMS = {
    'IPS': {},
    'MUST': {},
    'vitaldb': {},
    'Hb_PPG': {},
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Evaluate TabICLRegressor on PPG tabular features (aligned with train_catboost.py).'
    )
    common.add_common_tabular_args(p)
    p.add_argument(
        '--estimators',
        type=int,
        default=None,
        help='TabICL ensemble size (overrides params/default; library default is 8)',
    )
    p.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Inference batch size for ensemble members (default: 8)',
    )
    p.add_argument(
        '--checkpoint-version',
        default=None,
        help='Optional TabICL checkpoint filename (default: library default v2 regressor)',
    )
    p.add_argument(
        '--verbose',
        action='store_true',
        help='Enable TabICL verbose logging',
    )
    return p


def load_params(dataset: str, path: Optional[str] = None) -> dict:
    return common.load_json_params(dataset, DEFAULT_PARAMS, DATASET_PARAMS, path)


def build_model(seed: int, params: Optional[dict] = None, *, device: str = 'auto'):
    common.require_torch_numpy('TabICL')
    try:
        from tabicl import TabICLRegressor
    except ImportError as exc:
        raise SystemExit(
            'tabicl is not installed in this environment. '
            'Install with: pip install -r experiments/tabular/requirements.txt'
        ) from exc

    model_params = dict(DEFAULT_PARAMS if params is None else params)
    resolved_device = common.resolve_device(model_params.pop('device', device))
    verbose = bool(model_params.pop('verbose', False))
    return TabICLRegressor(
        device=resolved_device,
        random_state=seed,
        verbose=verbose,
        **model_params,
    )


def main() -> None:
    args = build_parser().parse_args()
    data = common.prepare_tabular_data(args)
    params = load_params(args.dataset, args.params)
    if args.estimators is not None:
        params['n_estimators'] = args.estimators
    if args.batch_size is not None:
        params['batch_size'] = args.batch_size
    if args.checkpoint_version is not None:
        params['checkpoint_version'] = args.checkpoint_version
    if args.verbose:
        params['verbose'] = True

    resolved_device = common.resolve_device(args.device)
    print(f'TabICL config: device={resolved_device}, params={params}')

    common.run_tabular_cv(
        data,
        lambda seed: build_model(seed, params, device=resolved_device),
        model_name='tabicl',
        args=args,
        extra_meta={'device': resolved_device, 'params': params},
    )


if __name__ == '__main__':
    main()
