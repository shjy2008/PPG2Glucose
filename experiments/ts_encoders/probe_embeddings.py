"""Evaluate cached time-series / PPG embeddings under unified CV and OOD protocols.

Reads ``.npz`` files saved by ``extract_embeddings.py`` (or any custom encoder
script saving ``embeddings``, ``demographics``, ``targets``, ``groups``,
``sessions``, ``meta_json``) and trains Ridge / CatBoost / TabM / TabICL heads
under LSPO, STTS, PAS, RTTS, or cross-dataset OOD.

Examples (run from code/):
  # Within-dataset LSPO (embedding only vs embedding + demographics):
  python experiments/ts_encoders/probe_embeddings.py \
      --cache experiments/ts_encoders/cache/moment_IPS.npz --head ridge --features emb
  python experiments/ts_encoders/probe_embeddings.py \
      --cache experiments/ts_encoders/cache/moment_IPS.npz --head catboost --features emb+demo

  # Cross-dataset OOD:
  python experiments/ts_encoders/probe_embeddings.py \
      --cache experiments/ts_encoders/cache/moment_vitaldb.npz \
      --ood-test-cache experiments/ts_encoders/cache/moment_IPS.npz \
      --head ridge --features emb+demo
"""

from __future__ import annotations

import argparse
import json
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

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import evaluation  # noqa: E402
import utils  # noqa: E402
from config import DEFAULT_SEEDS  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Downstream regression probe on cached PPG encoder embeddings.'
    )
    p.add_argument('--cache', required=True, help='Path to .npz embedding cache')
    p.add_argument(
        '--ood-test-cache',
        default=None,
        help='Optional target-dataset .npz cache for cross-dataset OOD evaluation',
    )
    p.add_argument(
        '--head',
        choices=('ridge', 'catboost', 'tabicl', 'tabpfn', 'tabm'),
        default='ridge',
        help='Downstream regressor trained on embeddings (default: ridge)',
    )
    p.add_argument(
        '--features',
        choices=('emb', 'emb+demo', 'demo'),
        default='emb+demo',
        help='Feature subset to feed the downstream head (default: emb+demo)',
    )
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--seeds', default=None, help='Comma-separated seeds (default: config.DEFAULT_SEEDS)')
    p.add_argument('--subject-wise', action='store_true')
    p.add_argument('--sample-wise', action='store_true')
    p.add_argument('--pas', action='store_true')
    p.add_argument('--device', default='auto')
    p.add_argument('--save-json', default=None)
    return p


def _load_cache(path: str | Path, features_mode: str) -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray, dict]:
    npz = np.load(path, allow_pickle=False)
    meta = json.loads(str(npz['meta_json'].item()))
    embs = np.asarray(npz['embeddings'], dtype=np.float64)
    demos = np.asarray(npz['demographics'], dtype=np.float64)
    targets = pd.Series(np.asarray(npz['targets'], dtype=np.float64), name='glucose')
    groups = np.asarray(npz['groups'], dtype=str)
    sessions = np.asarray(npz['sessions'], dtype=str)

    emb_cols = [f'emb_{i}' for i in range(embs.shape[1])]
    demo_names = list(meta.get('demo_names') or [f'demo_{i}' for i in range(demos.shape[1])])
    if demos.ndim == 2 and demos.shape[1] != len(demo_names):
        demo_names = [f'demo_{i}' for i in range(demos.shape[1])]

    parts = []
    if features_mode in ('emb', 'emb+demo'):
        parts.append(pd.DataFrame(embs, columns=emb_cols))
    if features_mode in ('demo', 'emb+demo'):
        if demos.ndim == 2 and demos.shape[1] > 0:
            parts.append(pd.DataFrame(demos, columns=demo_names))
        elif features_mode == 'demo':
            raise SystemExit(f'{path} has no demographic columns stored.')

    X = pd.concat(parts, axis=1)
    return X, targets, groups, sessions, meta


def _build_head_factory(head: str, dataset_name: str, device: str):
    if head == 'ridge':
        alphas = np.logspace(-2, 5, 29)
        return lambda _seed: RidgeCV(alphas=alphas)

    if head == 'catboost':
        import train_catboost

        params = train_catboost.load_params(dataset_name)
        return lambda seed: train_catboost.build_model(seed, params)

    if head == 'tabicl':
        import train_tabicl

        params = train_tabicl.load_params(dataset_name)
        return lambda seed: train_tabicl.build_model(seed, params, device=device)

    if head == 'tabpfn':
        import train_tabpfn

        params = train_tabpfn.load_params(dataset_name)
        return lambda seed: train_tabpfn.build_model(seed, params, device=device)

    if head == 'tabm':
        import train_tabm

        params = train_tabm.load_params(dataset_name)
        # Embeddings are already dense continuous representations; skip PLE by default.
        params['num_embeddings'] = 'none'
        params['preprocess'] = 'standard'
        return lambda seed: train_tabm.build_model(seed, params, device=device)

    raise ValueError(f'Unknown head: {head}')


def main() -> None:
    args = build_parser().parse_args()
    device = common.resolve_device(args.device)
    X, y, groups, sessions, meta = _load_cache(args.cache, args.features)
    dataset_name = str(meta.get('resolved_dataset', meta.get('dataset', 'IPS')))
    encoder_name = str(meta.get('encoder', 'encoder'))
    model_label = f'{encoder_name}_{args.head}_{args.features}'

    if meta.get('pretraining_overlap_warning'):
        print('NOTE: Cache flagged unsupervised pretraining overlap on this dataset.')

    factory = _build_head_factory(args.head, dataset_name, device)

    if args.ood_test_cache:
        X_test, y_test, _, _, test_meta = _load_cache(args.ood_test_cache, args.features)
        cols = [c for c in X.columns if c in X_test.columns]
        if not cols:
            raise SystemExit('No shared embedding/demographic columns between train and test caches.')
        X_tr, y_tr = utils._prepare_xy(X[cols], y)
        X_te, y_te = utils._prepare_xy(X_test[cols], y_test)
        X_tr, X_te, _ = utils._impute_features(X_tr, X_te)

        seeds = common.parse_seeds(args.seeds) or tuple(DEFAULT_SEEDS)
        preds = []
        for seed in seeds:
            model = factory(seed)
            model.fit(X_tr, y_tr)
            preds.append(np.asarray(model.predict(X_te), dtype=float).reshape(-1))
        y_pred = np.mean(np.column_stack(preds), axis=1)
        mean_pred = np.full(len(y_te), float(y_tr.mean()), dtype=float)

        test_name = str(test_meta.get('resolved_dataset', args.ood_test_cache))
        evaluation.print_regression_report(
            f'{model_label} ({dataset_name} -> {test_name})', y_te, y_pred
        )
        evaluation.print_regression_report('Mean baseline (mean train y)', y_te, mean_pred)

        if args.save_json:
            out_path = Path(args.save_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {
                        'model': model_label,
                        'train_meta': meta,
                        'test_meta': test_meta,
                        'n_shared_features': len(cols),
                        'metrics': evaluation.evaluate_regression(y_te.to_numpy(float), y_pred),
                        'mean_baseline': evaluation.evaluate_regression(y_te.to_numpy(float), mean_pred),
                    },
                    indent=2,
                    default=str,
                ),
                encoding='utf-8',
            )
        return

    mode = utils.exclusive_split_mode(
        sample_wise=args.sample_wise,
        subject_wise=args.subject_wise,
        pas=args.pas,
    )
    multi_sample = len(np.unique(groups)) < len(groups)
    use_groups: Optional[np.ndarray] = None
    use_sessions: Optional[np.ndarray] = None
    if mode == 'pas':
        use_groups, use_sessions = groups, sessions
        print(utils.pas_split_summary(use_groups, use_sessions))
    elif mode != 'sample' and (mode == 'subject' or multi_sample):
        use_groups = groups
        print(f'Subject-wise CV: {len(np.unique(groups))} unique subjects across {len(y)} samples')
    else:
        print(f'KFold CV: {len(y)} samples')

    print(f'Probing {model_label}: X={X.shape}, dataset={dataset_name}')
    seeds_override = common.parse_seeds(args.seeds)
    with common._override_default_seeds(seeds_override):
        summary_df, _ = utils.run_repeated_kfold_training(
            X,
            y,
            factory,
            feature_names=list(X.columns),
            model_name=model_label,
            n_splits=args.n_splits,
            groups=use_groups,
            sessions=use_sessions,
            y_unit='mmol/L',
            plot_clarke=True,
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    'model': model_label,
                    'meta': meta,
                    'features_mode': args.features,
                    'summary': summary_df.to_dict(orient='records'),
                },
                indent=2,
                default=str,
            ),
            encoding='utf-8',
        )
        print(f'Saved probe JSON to {out_path}')


if __name__ == '__main__':
    main()
