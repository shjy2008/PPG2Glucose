"""Train and evaluate TabPFNRegressor under the unified PPG-BGL evaluation protocol.

Examples (run from code/):
  python experiments/tabular/train_tabpfn.py --dataset IPS
  python experiments/tabular/train_tabpfn.py --dataset MUST
  python experiments/tabular/train_tabpfn.py --dataset vitaldb --device cuda
  python experiments/tabular/train_tabpfn.py --dataset vitaldb --pas
  python experiments/tabular/train_tabpfn.py --dataset IPS --window-seconds 10            # STTS
  python experiments/tabular/train_tabpfn.py --dataset IPS --sample-wise --window-seconds 10  # RTTS
  python experiments/tabular/train_tabpfn.py --dataset IPS --seeds 42                   # fast screen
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

_TABULAR_DIR = Path(__file__).resolve().parent
if str(_TABULAR_DIR) not in sys.path:
    sys.path.insert(0, str(_TABULAR_DIR))

import common  # noqa: E402

# n_estimators is the number of TabPFN forward passes with different feature
# permutations (library default is 8). Weights are pretrained; seeds only
# change those permutations and the CV splits.
DEFAULT_PARAMS = {
    'n_estimators': 8,
}

DATASET_PARAMS = {
    'IPS': {},
    'MUST': {},
    'vitaldb': {},
    'Hb_PPG': {},
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Evaluate TabPFNRegressor on PPG tabular features (aligned with train_catboost.py).'
    )
    common.add_common_tabular_args(p)
    p.add_argument(
        '--estimators',
        type=int,
        default=None,
        help='TabPFN ensemble size (overrides params/default; library default is 8)',
    )
    p.add_argument(
        '--ignore-pretraining-limits',
        action='store_true',
        help='Allow TabPFN to run on >10k rows (e.g. windowed VitalDB RTTS/STTS)',
    )
    return p


def load_params(dataset: str, path: Optional[str] = None) -> dict:
    return common.load_json_params(dataset, DEFAULT_PARAMS, DATASET_PARAMS, path)


def build_model(seed: int, params: Optional[dict] = None, *, device: str = 'auto'):
    common.require_torch_numpy('TabPFN')
    try:
        from tabpfn import TabPFNRegressor
    except ImportError as exc:
        raise SystemExit(
            'tabpfn is not installed in this environment. '
            'Install with: pip install -r experiments/tabular/requirements.txt'
        ) from exc

    model_params = dict(DEFAULT_PARAMS if params is None else params)
    resolved_device = common.resolve_device(model_params.pop('device', device))
    return TabPFNRegressor(
        device=resolved_device,
        random_state=seed,
        **model_params,
    )


def main() -> None:
    args = build_parser().parse_args()
    data = common.prepare_tabular_data(args)
    params = load_params(args.dataset, args.params)
    if args.estimators is not None:
        params['n_estimators'] = args.estimators
    if args.ignore_pretraining_limits:
        params['ignore_pretraining_limits'] = True

    resolved_device = common.resolve_device(args.device)
    print(f'TabPFN config: device={resolved_device}, params={params}')

    common.run_tabular_cv(
        data,
        lambda seed: build_model(seed, params, device=resolved_device),
        model_name='tabpfn',
        args=args,
        extra_meta={'device': resolved_device, 'params': params},
    )


if __name__ == '__main__':
    main()
