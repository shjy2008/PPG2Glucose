"""Unified LSPO and cross-dataset OOD ablation runner for PhysioResGate.

Modes (run apples-to-apples on identical folds, preprocessing, and seeds):
  - demo_only           : Demographic prior y_demo(d) alone (no PPG)
  - catboost_concat     : Baseline CatBoost directly on [HC, Demo]
  - resgate_hc          : y_demo(d) + w_hc * r_hc(x_hc, d)   (decoupled HC residual, no gate)
  - resgate_fm          : y_demo(d) + w_fm * r_fm(e_fm, d)   (decoupled FM residual, no gate)
  - resgate_dual_nogate : y_demo(d) + w_hc * r_hc + w_fm * r_fm (dual residual, no OOD gate)
  - resgate_full        : y_demo(d) + w_hc * g_hc * r_hc + w_fm * g_fm * r_fm (Full PhysioResGate)

Examples (run from code/):
  python experiments/proposed/run_ablation.py \
      --cache experiments/ts_encoders/cache/papagei_vitaldb.npz \
      --ood-test-cache experiments/ts_encoders/cache/papagei_IPS.npz \
      --loss mae --fm-expert ridge_film --save-json results/proposed_ood_vitaldb_to_IPS.json

  python experiments/proposed/run_ablation.py \
      --cache experiments/ts_encoders/cache/papagei_IPS.npz \
      --loss mae --fm-expert ridge_film --save-json results/proposed_lspo_IPS.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

if sys.platform == 'darwin':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if 'film_net' in sys.argv[1:]:
        os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
        os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
        try:
            import torch as _torch  # noqa: F401
        except ImportError:
            pass

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
_TS_DIR = _REPO_ROOT / 'experiments' / 'ts_encoders'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR), str(_TS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import evaluation  # noqa: E402
import probe_embeddings  # noqa: E402
import train_catboost  # noqa: E402
import utils  # noqa: E402
from config import DEFAULT_SEEDS, catboost_kwargs  # noqa: E402
from experiments.proposed.resgate import PhysioResGateRegressor  # noqa: E402


ALL_MODES = (
    'demo_only',
    'catboost_concat',
    'resgate_hc',
    'resgate_fm',
    'resgate_dual_nogate',
    'resgate_full',
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Ablation benchmark for PhysioResGate.')
    p.add_argument('--cache', required=True, help='Training/CV .npz embedding cache')
    p.add_argument('--ood-test-cache', default=None, help='Optional target .npz cache for OOD')
    p.add_argument(
        '--modes',
        default=','.join(ALL_MODES),
        help=f'Comma-separated modes to run (default: {",".join(ALL_MODES)})',
    )
    p.add_argument(
        '--fm-expert',
        choices=('ridge', 'ridge_film', 'film_net'),
        default='ridge_film',
        help='Foundation-embedding residual expert (default: ridge_film)',
    )
    p.add_argument('--loss', choices=('mae', 'rmse'), default='mae')
    p.add_argument('--gate-tau', type=float, default=0.5)
    p.add_argument('--gate-quantile', type=float, default=0.99)
    p.add_argument('--no-gate-demo', action='store_true')
    p.add_argument('--unc-beta', type=float, default=0.0)
    p.add_argument('--weight-reg', type=float, default=1e-4)
    p.add_argument('--cb-iterations', type=int, default=500)
    p.add_argument('--inner-splits', type=int, default=5)
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--seeds', default=None, help='Comma-separated seeds (default: config.DEFAULT_SEEDS)')
    p.add_argument('--save-json', default=None)
    return p


class _ColumnSubsetModel:
    """Thin adapter so CatBoost baseline trains only on [HC, Demo] inside unified X."""

    def __init__(self, base_model, cols: list[str]) -> None:
        self.base_model = base_model
        self.cols = list(cols)

    def fit(self, X: pd.DataFrame, y):
        use = [c for c in self.cols if c in X.columns]
        self._use = use
        self.base_model.fit(X[use], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.base_model.predict(X[self._use]), dtype=float)


class _DiagnosticResGate(PhysioResGateRegressor):
    """Subclass that records fold-level (w_hc, w_fm, g_hc, g_fm) stats during CV/OOD."""

    def __init__(self, *args, diag_sink: Optional[list] = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.diag_sink = diag_sink

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        comps = self.predict_components(X)
        if self.diag_sink is not None:
            self.diag_sink.append(
                {
                    'pi_const': float(self.pi_const_),
                    'pi_demo': float(self.pi_demo_),
                    'w_hc': float(self.w_hc_),
                    'w_fm': float(self.w_fm_),
                    'g_demo_med': float(np.median(comps['g_demo'])),
                    'g_hc_mean': float(np.mean(comps['g_hc'])),
                    'g_hc_med': float(np.median(comps['g_hc'])),
                    'g_fm_mean': float(np.mean(comps['g_fm'])),
                    'g_fm_med': float(np.median(comps['g_fm'])),
                    'g_surv_med': float(np.median(comps['g_surv'])),
                }
            )
        return comps['y_hat']


def _load_full_modalities(cache_path: str | Path):
    X, y, groups, sessions, meta = probe_embeddings._load_cache(cache_path, 'emb+hc+demo')
    demo_names = set(meta.get('demo_names') or ()) | {'sex', 'age', 'height', 'weight', 'bmi'}
    emb_cols = [c for c in X.columns if str(c).startswith('emb_')]
    demo_cols = [c for c in X.columns if c in demo_names]
    hc_cols = [c for c in X.columns if c not in emb_cols and c not in demo_cols]
    return X, y, groups, sessions, meta, demo_cols, hc_cols, emb_cols


def _make_mode_factory(
    mode: str,
    *,
    dataset_name: str,
    demo_cols: list[str],
    hc_cols: list[str],
    emb_cols: list[str],
    args: argparse.Namespace,
    row_groups: Optional[pd.Series],
    diag_sink: list,
):
    from catboost import CatBoostRegressor

    cb_params = train_catboost.load_params(dataset_name)
    cb_depth = int(cb_params.get('depth', 3))
    cb_reg_lambda = float(cb_params.get('reg_lambda', 0.15))

    if mode == 'catboost_concat':
        loss_fn = 'RMSE' if args.loss == 'rmse' else 'MAE'
        hcd_cols = hc_cols + demo_cols

        def _cb_factory(seed: int):
            params = dict(cb_params)
            params['iterations'] = args.cb_iterations
            cb = CatBoostRegressor(
                loss_function=loss_fn,
                random_seed=seed,
                verbose=False,
                **params,
                **catboost_kwargs(),
            )
            return _ColumnSubsetModel(cb, hcd_cols)

        return _cb_factory

    mode_cfg = {
        'demo_only': dict(use_hc=False, use_fm=False, use_ood_gate=False),
        'resgate_hc': dict(use_hc=True, use_fm=False, use_ood_gate=False),
        'resgate_fm': dict(use_hc=False, use_fm=True, use_ood_gate=False),
        'resgate_dual_nogate': dict(use_hc=True, use_fm=True, use_ood_gate=False),
        'resgate_full': dict(use_hc=True, use_fm=True, use_ood_gate=True),
    }
    if mode not in mode_cfg:
        raise ValueError(f'Unknown mode: {mode}')

    cfg = mode_cfg[mode]

    def _rg_factory(seed: int):
        return _DiagnosticResGate(
            demo_cols=demo_cols,
            hc_cols=hc_cols,
            emb_cols=emb_cols,
            fm_expert=args.fm_expert,
            loss=args.loss,
            gate_demo=not args.no_gate_demo,
            gate_tau=args.gate_tau,
            gate_quantile=args.gate_quantile,
            unc_beta=args.unc_beta,
            cb_depth=cb_depth,
            cb_iterations=args.cb_iterations,
            cb_reg_lambda=cb_reg_lambda,
            inner_splits=args.inner_splits,
            weight_reg=args.weight_reg,
            row_groups=row_groups,
            random_state=seed,
            diag_sink=diag_sink,
            **cfg,
        )

    return _rg_factory


def _summarize_diag(diag_sink: list[dict]) -> dict[str, float]:
    if not diag_sink:
        return {}
    keys = (
        'pi_const', 'pi_demo', 'w_hc', 'w_fm',
        'g_demo_med', 'g_hc_mean', 'g_hc_med', 'g_fm_mean', 'g_fm_med', 'g_surv_med',
    )
    return {k: float(np.mean([d[k] for d in diag_sink if k in d])) for k in keys if any(k in d for d in diag_sink)}


def _print_ood_table(title: str, rows: list[dict]) -> None:
    print(f'\n==================== {title} ====================')
    hdr = (
        f'{"Mode":22s} | {"MAE":>6s} | {"RMSE":>6s} | {"R2":>7s} | {"r":>6s} | '
        f'{"ZoneA":>6s} | {"MARD":>6s} | {"w_hc":>5s} {"w_fm":>5s} | {"g_hc":>5s} {"g_fm":>5s}'
    )
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        m = r['metrics']
        d = r.get('diag', {})
        print(
            f'{r["mode"]:22s} | {m["mae"]:6.4f} | {m["rmse"]:6.4f} | {m["r2"]:+7.4f} | '
            f'{m["pearson_r"]:+6.4f} | {100.0 * m["zone_a"]:5.1f}% | {m["mard"]:5.1f}% | '
            f'{d.get("w_hc", float("nan")):5.2f} {d.get("w_fm", float("nan")):5.2f} | '
            f'{d.get("g_hc_med", float("nan")):5.2f} {d.get("g_fm_med", float("nan")):5.2f}'
        )


def _print_cv_table(title: str, rows: list[dict]) -> None:
    print(f'\n==================== {title} ====================')
    hdr = (
        f'{"Mode":22s} | {"MAE":>13s} | {"RMSE":>13s} | {"R2":>15s} | {"r":>6s} | '
        f'{"ZoneA":>6s} | {"MARD":>6s} | {"w_hc":>5s} {"w_fm":>5s} | {"g_hc":>5s} {"g_fm":>5s}'
    )
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        m = r['metrics']
        d = r.get('diag', {})
        print(
            f'{r["mode"]:22s} | {m["mae_mean"]:6.4f}±{m["mae_std"]:6.4f} | '
            f'{m["rmse_mean"]:6.4f}±{m["rmse_std"]:6.4f} | '
            f'{m["r2_mean"]:+7.4f}±{m["r2_std"]:6.4f} | '
            f'{m["pearson_oof_r"]:+6.4f} | {m["zone_a_mean"]:5.1f}% | {m["mard_mean"]:5.1f}% | '
            f'{d.get("w_hc", float("nan")):5.2f} {d.get("w_fm", float("nan")):5.2f} | '
            f'{d.get("g_hc_med", float("nan")):5.2f} {d.get("g_fm_med", float("nan")):5.2f}'
        )


def _extract_cv_metrics(summary_df: pd.DataFrame) -> dict[str, float]:
    row = summary_df.iloc[0]
    keys = (
        'mae_mean', 'mae_std', 'rmse_mean', 'rmse_std',
        'r2_mean', 'r2_std', 'pearson_r_mean', 'pearson_oof_r',
        'zone_a_mean', 'zone_a_std', 'zone_ab_mean', 'zone_ab_std',
        'mard_mean', 'mard_std', 'acc_mean', 'acc_std',
    )
    return {k: float(row[k]) for k in keys if k in row}


def main() -> None:
    args = build_parser().parse_args()
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    seeds = common.parse_seeds(args.seeds) or tuple(DEFAULT_SEEDS)

    X, y, groups, sessions, meta, demo_cols, hc_cols, emb_cols = _load_full_modalities(args.cache)
    dataset_name = str(meta.get('resolved_dataset', meta.get('dataset', 'IPS')))
    print(
        f'Loaded {dataset_name}: N={len(y)}, demo={len(demo_cols)} {demo_cols}, '
        f'hc={len(hc_cols)}, emb={len(emb_cols)}, fm_expert={args.fm_expert}, loss={args.loss}'
    )

    if args.ood_test_cache:
        X_te_raw, y_te_raw, _, _, test_meta, te_demo, te_hc, te_emb = _load_full_modalities(args.ood_test_cache)
        test_name = str(test_meta.get('resolved_dataset', args.ood_test_cache))
        shared_demo = [c for c in demo_cols if c in te_demo]
        shared_hc = [c for c in hc_cols if c in te_hc]
        shared_emb = [c for c in emb_cols if c in te_emb]
        cols = shared_demo + shared_hc + shared_emb
        print(
            f'OOD target {test_name}: N={len(y_te_raw)}, shared demo={len(shared_demo)}, '
            f'hc={len(shared_hc)}, emb={len(shared_emb)}, seeds={list(seeds)}'
        )

        train_mask = y.notna().to_numpy()
        X_tr, y_tr = utils._prepare_xy(X[cols], y)
        X_te, y_te = utils._prepare_xy(X_te_raw[cols], y_te_raw)
        X_tr, X_te, _ = utils._impute_features(X_tr, X_te)

        ood_row_groups = None
        cleaned_g = groups[train_mask]
        if len(np.unique(cleaned_g)) < len(cleaned_g):
            ood_row_groups = pd.Series(cleaned_g, index=X_tr.index)

        rows = []
        mean_pred = np.full(len(y_te), float(y_tr.mean()), dtype=float)
        rows.append(
            {
                'mode': 'mean_baseline',
                'metrics': evaluation.evaluate_regression(y_te.to_numpy(float), mean_pred),
                'diag': {},
            }
        )

        for mode in modes:
            t0 = time.time()
            diag_sink: list[dict] = []
            factory = _make_mode_factory(
                mode,
                dataset_name=dataset_name,
                demo_cols=shared_demo,
                hc_cols=shared_hc,
                emb_cols=shared_emb,
                args=args,
                row_groups=ood_row_groups,
                diag_sink=diag_sink,
            )
            preds = []
            for seed in seeds:
                model = factory(seed)
                model.fit(X_tr, y_tr)
                preds.append(np.asarray(model.predict(X_te), dtype=float).reshape(-1))
            y_pred = np.mean(np.column_stack(preds), axis=1)
            m = evaluation.evaluate_regression(y_te.to_numpy(float), y_pred)
            diag = _summarize_diag(diag_sink)
            rows.append({'mode': mode, 'metrics': m, 'diag': diag, 'elapsed_s': round(time.time() - t0, 2)})
            print(
                f'  [{mode}] done in {time.time() - t0:.1f}s -> '
                f'MAE={m["mae"]:.4f} RMSE={m["rmse"]:.4f} R2={m["r2"]:+.4f} '
                f'r={m["pearson_r"]:+.4f} ZoneA={100.0 * m["zone_a"]:.1f}% diag={diag}'
            )

        _print_ood_table(f'OOD {dataset_name} -> {test_name} ({args.fm_expert}, {args.loss})', rows)

        if args.save_json:
            out_path = Path(args.save_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {
                        'protocol': 'OOD',
                        'train_dataset': dataset_name,
                        'test_dataset': test_name,
                        'config': vars(args),
                        'seeds': list(seeds),
                        'results': rows,
                    },
                    indent=2,
                    default=str,
                ),
                encoding='utf-8',
            )
            print(f'Saved OOD ablation JSON to {out_path}')
        return

    # Within-dataset LSPO CV
    multi_sample = len(np.unique(groups)) < len(groups)
    use_groups = groups if multi_sample else None
    row_groups = pd.Series(groups, index=X.index) if multi_sample else None

    rows = []
    for mode in modes:
        t0 = time.time()
        diag_sink = []
        factory = _make_mode_factory(
            mode,
            dataset_name=dataset_name,
            demo_cols=demo_cols,
            hc_cols=hc_cols,
            emb_cols=emb_cols,
            args=args,
            row_groups=row_groups,
            diag_sink=diag_sink,
        )
        with common._override_default_seeds(seeds):
            summary_df, _ = utils.run_repeated_kfold_training(
                X,
                y,
                factory,
                feature_names=list(X.columns),
                model_name=f'proposed_{mode}',
                n_splits=args.n_splits,
                groups=use_groups,
                y_unit='mmol/L',
                plot_clarke=False,
            )
        m = _extract_cv_metrics(summary_df)
        diag = _summarize_diag(diag_sink)
        rows.append(
            {
                'mode': mode,
                'metrics': m,
                'diag': diag,
                'summary': summary_df.to_dict(orient='records'),
                'elapsed_s': round(time.time() - t0, 2),
            }
        )

    _print_cv_table(f'LSPO {dataset_name} ({args.fm_expert}, {args.loss})', rows)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    'protocol': 'LSPO',
                    'dataset': dataset_name,
                    'config': vars(args),
                    'seeds': list(seeds),
                    'results': rows,
                },
                indent=2,
                default=str,
            ),
            encoding='utf-8',
        )
        print(f'Saved LSPO ablation JSON to {out_path}')


if __name__ == '__main__':
    main()
