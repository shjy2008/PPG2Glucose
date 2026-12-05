"""Fast Test 1: In-Domain Dilution Fix + Cross-Cohort Foundation Prior Transfer.

Evaluates on identical 5x5 LSPO splits for IPS (N=252) and MUST (N=67, 23 subjects):
  1. demo_only              : Target demographics only
  2. catboost_target_only   : Paper baseline CatBoost on target [HC, Demo]
  3. catboost_naive_pool    : Negative control — pooling VitalDB (7506) + target [HC, Demo]
                              (balanced sample weights) directly into CatBoost
  4. resgate_id_fixed       : PhysioResGate with in-domain dilution bug fixed
                              (in-domain mixes ONLY [hc, fm], no demo/const dilution, no demo tail clip)
  5. transfer_fm_only       : Target Demo + Bayesian L2-SP Prior-Transfer FM
                              (VitalDB 7506 PaPaGei-SQI residual prior adapted to target fold)
  6. resgate_transfer       : Decoupled PhysioResGate fusing CatBoost(HC, Demo) +
                              Bayesian L2-SP Prior-Transfer FM (keeps full OOD gating!)
  7. resgate_transfer_joint : Target CatBoost([HC, Demo, r_src_vitaldb]) + Transfer FM fusion
                              (tests value of injecting 1D cross-device VitalDB PPG prior directly)

Zero leakage: VitalDB has zero subject overlap with IPS or MUST; all target scalers,
source-transfer strength ``s``, residual adaptation ``delta_r``, and fusion weights are
fitted strictly inside each target training fold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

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
import train_catboost  # noqa: E402
from config import DEFAULT_SEEDS, catboost_kwargs  # noqa: E402
from experiments.proposed.resgate import _FastEighRidgeCV, _OODConfidenceGate, _iter_inner_splits  # noqa: E402
from experiments.proposed.run_p0_adapt import _impute_and_scale, _load_bundle, _make_cb  # noqa: E402


def _fit_vitaldb_source_prior(vdb: dict, loss: str = 'mae', seed: int = 42) -> dict:
    """Fit domain-invariant SQI-PaPaGei residual model strictly on source cohort VitalDB (7506)."""
    y_v = vdb['y']
    D_v, _ = _impute_and_scale(vdb['demos'], vdb['demos'][:1])
    g_v = vdb['groups']

    # Subject-aware OOF demographic prior on VitalDB
    demo_oof = np.zeros(len(y_v))
    for itr, iva in _iter_inner_splits(len(y_v), 5, seed, g_v):
        md = _make_cb('vitaldb', loss, seed, depth=3, iterations=300).fit(D_v[itr], y_v[itr])
        demo_oof[iva] = md.predict(D_v[iva])
    r_v = y_v - demo_oof

    # Fit L1-centered Ridge on SQI-weighted PaPaGei embeddings (also store scaler params)
    E_raw = vdb['sqi_embs'].astype(np.float64)
    mu_e = E_raw.mean(axis=0)
    sd_e = np.where(E_raw.std(axis=0) > 1e-8, E_raw.std(axis=0), 1.0)
    E_v = (E_raw - mu_e) / sd_e

    ridge_src = _FastEighRidgeCV(loss=loss).fit(E_v, r_v)

    # Also fit raw-target PaPaGei Ridge on VitalDB (pure PPG glucose direction, zero demo dependency)
    ridge_raw = _FastEighRidgeCV(loss=loss).fit(E_v, y_v)
    return {
        'mu_e': mu_e,
        'sd_e': sd_e,
        'ridge_res': ridge_src,
        'ridge_raw': ridge_raw,
    }


def _predict_source_prior(src: dict, sqi_embs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    E = (sqi_embs.astype(np.float64) - src['mu_e']) / src['sd_e']
    r_res = src['ridge_res'].predict(E)
    r_raw = src['ridge_raw'].predict(E)
    return r_res, r_raw


def _fit_1d_blend(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray, loss: str) -> float:
    """Exact grid search for w in [0, 1] minimizing loss(y_true, (1-w)*p1 + w*p2)."""
    grid = np.linspace(0.0, 1.0, 101)
    if loss == 'rmse':
        scores = [float(np.mean((y_true - ((1.0 - w) * p1 + w * p2)) ** 2)) for w in grid]
    else:
        scores = [float(np.mean(np.abs(y_true - ((1.0 - w) * p1 + w * p2)))) for w in grid]
    return float(grid[int(np.argmin(scores))])


def _fit_2d_transfer_params(
    r_true: np.ndarray,
    r_src_oof: np.ndarray,
    delta_oof: np.ndarray,
    loss: str,
) -> tuple[float, float]:
    """Grid search (s in [0, 1.2], b in [0, 1.2]) for s * r_src + b * delta_r."""
    grid_s = np.linspace(0.0, 1.2, 25)
    grid_b = np.linspace(0.0, 1.2, 25)
    best_val = float('inf')
    best_sb = (0.0, 0.0)
    for s in grid_s:
        base = r_true - s * r_src_oof
        for b in grid_b:
            err = base - b * delta_oof
            val = float(np.mean(err ** 2)) if loss == 'rmse' else float(np.mean(np.abs(err)))
            if val < best_val:
                best_val = val
                best_sb = (float(s), float(b))
    return best_sb


def run_target_cv(
    tgt: dict,
    vdb: dict,
    src_prior: dict,
    *,
    loss: str = 'mae',
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    n_splits: int = 5,
) -> list[dict]:
    ds = tgt['dataset']
    n = len(tgt['y'])
    groups = tgt['groups']
    use_groups = groups if len(np.unique(groups)) < n else None

    # Precompute domain-invariant 1D VitalDB foundation predictions on target (depends ONLY on VitalDB!)
    r_src_all, raw_src_all = _predict_source_prior(src_prior, tgt['sqi_embs'])
    r_src_corr = float(np.corrcoef(r_src_all, tgt['y'])[0, 1])
    raw_src_corr = float(np.corrcoef(raw_src_all, tgt['y'])[0, 1])
    print(f'[{ds}] Zero-shot VitalDB PaPaGei-SQI correlation with target y: r_res={r_src_corr:+.4f}, r_raw={raw_src_corr:+.4f}')

    # Shared columns for naive CatBoost pooling negative control
    shared_demo = [c for c in tgt['demo_names'] if c in vdb['demo_names']]
    shared_hc = [c for c in tgt['hc_cols'] if c in vdb['hc_cols']]
    vdb_d_idx = [vdb['demo_names'].index(c) for c in shared_demo]
    tgt_d_idx = [tgt['demo_names'].index(c) for c in shared_demo]
    V_hcd_raw = np.hstack([vdb['hc_df'][shared_hc].to_numpy(float), vdb['demos'][:, vdb_d_idx]])
    y_vdb = vdb['y']

    model_names = [
        'demo_only',
        'catboost_target_only',
        'catboost_naive_pool',
        'resgate_id_fixed',
        'transfer_fm_only',
        'resgate_transfer',
        'catboost_plus_src_prior',
        'resgate_transfer_joint',
    ]
    fold_metrics: dict[str, list[dict]] = {m: [] for m in model_names}
    oof_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    diag_records: dict[str, list[dict]] = {m: [] for m in model_names}

    for seed in seeds:
        oof_seed = {m: np.zeros(n) for m in model_names}
        for f_i, (tr_idx, va_idx) in enumerate(_iter_inner_splits(n, n_splits, seed, use_groups)):
            y_tr, y_va = tgt['y'][tr_idx], tgt['y'][va_idx]
            g_tr = groups[tr_idx] if use_groups is not None else None

            D_tr, D_va = _impute_and_scale(tgt['demos'][tr_idx], tgt['demos'][va_idx])
            H_tr, H_va = _impute_and_scale(
                tgt['hc_df'].iloc[tr_idx].to_numpy(float),
                tgt['hc_df'].iloc[va_idx].to_numpy(float),
            )
            E_tr, E_va = _impute_and_scale(tgt['sqi_embs'][tr_idx], tgt['sqi_embs'][va_idx])
            X_hcd_tr = np.hstack([H_tr, D_tr])
            X_hcd_va = np.hstack([H_va, D_va])

            # Center source prior strictly on target training fold (removes cross-cohort offset!).
            rs_tr = r_src_all[tr_idx] - float(np.median(r_src_all[tr_idx]) if loss == 'mae' else np.mean(r_src_all[tr_idx]))
            rs_va = r_src_all[va_idx] - float(np.median(r_src_all[tr_idx]) if loss == 'mae' else np.mean(r_src_all[tr_idx]))

            # Inner 5-fold splits on target train fold (strictly subject-aware!)
            inner_splits = list(_iter_inner_splits(len(tr_idx), 5, seed + 17, g_tr))

            demo_oof = np.zeros(len(tr_idx))
            hc_oof = np.zeros(len(tr_idx))
            hc_src_oof = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                md = _make_cb(ds, loss, seed, depth=3, iterations=300).fit(D_tr[itr], y_tr[itr])
                demo_oof[iva] = md.predict(D_tr[iva])
                mhc = _make_cb(ds, loss, seed).fit(X_hcd_tr[itr], y_tr[itr])
                hc_oof[iva] = mhc.predict(X_hcd_tr[iva])
                mhc_s = _make_cb(ds, loss, seed).fit(
                    np.column_stack([X_hcd_tr[itr], rs_tr[itr]]), y_tr[itr]
                )
                hc_src_oof[iva] = mhc_s.predict(np.column_stack([X_hcd_tr[iva], rs_tr[iva]]))

            # Full-fold Demo prior & CatBoost target-only baseline
            demo_full = _make_cb(ds, loss, seed, depth=3, iterations=300).fit(D_tr, y_tr)
            y_demo_va = demo_full.predict(D_va)

            cb_full = _make_cb(ds, loss, seed).fit(X_hcd_tr, y_tr)
            y_cb_va = cb_full.predict(X_hcd_va)

            # Negative control: naive CatBoost pooling VitalDB + target train fold (equal total weight 50/50!)
            T_pool_tr = np.hstack([tgt['hc_df'].iloc[tr_idx][shared_hc].to_numpy(float), tgt['demos'][tr_idx][:, tgt_d_idx]])
            T_pool_va = np.hstack([tgt['hc_df'].iloc[va_idx][shared_hc].to_numpy(float), tgt['demos'][va_idx][:, tgt_d_idx]])
            X_pool_tr_raw = np.vstack([V_hcd_raw, T_pool_tr])
            y_pool_tr = np.concatenate([y_vdb, y_tr])
            X_pool_tr, X_pool_va = _impute_and_scale(X_pool_tr_raw, T_pool_va)
            sw = np.concatenate([
                np.ones(len(y_vdb), dtype=np.float64),
                np.full(len(y_tr), float(len(y_vdb)) / max(len(y_tr), 1), dtype=np.float64),
            ])
            cb_pool = _make_cb(ds, loss, seed).fit(X_pool_tr, y_pool_tr, sample_weight=sw)
            y_pool_va = cb_pool.predict(X_pool_va)

            # In-domain target FM residual (zero source prior)
            r_demo_oof = y_tr - demo_oof
            fm_res_oof = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                fm_res_oof[iva] = _FastEighRidgeCV(loss=loss).fit(E_tr[itr], r_demo_oof[itr]).predict(E_tr[iva])
            beta_id = _fit_1d_blend(r_demo_oof, np.zeros_like(r_demo_oof), fm_res_oof, loss)
            fm_id_oof = demo_oof + beta_id * fm_res_oof
            r_fm_id_va = _FastEighRidgeCV(loss=loss).fit(E_tr, r_demo_oof).predict(E_va)
            y_fm_id_va = y_demo_va + beta_id * r_fm_id_va

            # Fixed ResGate (NO demo/const in-domain dilution, NO demo tail clipping!)
            w_fm_id = _fit_1d_blend(y_tr, hc_oof, fm_id_oof, loss)
            # Only gate PPG hardware views at q99 (NOT demo!)
            g_hc = _OODConfidenceGate(tau=0.5, quantile=0.99).fit(H_tr).score(H_va)
            g_fm = _OODConfidenceGate(tau=0.5, quantile=0.99).fit(E_tr).score(E_va)
            p_hc = (1.0 - w_fm_id) * g_hc
            p_fm = w_fm_id * g_fm
            S_id = p_hc + p_fm
            y_resgate_fixed = np.where(S_id > 1e-12, (p_hc * y_cb_va + p_fm * y_fm_id_va) / np.maximum(S_id, 1e-12), y_demo_va)

            # Bayesian L2-SP Prior-Transfer FM: r_hat = s * r_src + b * delta_r_tgt
            # Step 1: fit optimal source weight s0 on target inner-OOF, then adapt delta_r = r_demo_oof - s0 * rs_tr
            s0_grid = np.linspace(0.0, 1.2, 25)
            s0_scores = [
                float(np.mean((r_demo_oof - s * rs_tr) ** 2)) if loss == 'rmse' else float(np.mean(np.abs(r_demo_oof - s * rs_tr)))
                for s in s0_grid
            ]
            s0 = float(s0_grid[int(np.argmin(s0_scores))])
            delta_target = r_demo_oof - s0 * rs_tr
            delta_oof = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                delta_oof[iva] = _FastEighRidgeCV(loss=loss).fit(E_tr[itr], delta_target[itr]).predict(E_tr[iva])
            s_opt, b_opt = _fit_2d_transfer_params(r_demo_oof, rs_tr, delta_oof, loss)
            fm_trf_oof = demo_oof + s_opt * rs_tr + b_opt * delta_oof
            delta_va = _FastEighRidgeCV(loss=loss).fit(E_tr, delta_target).predict(E_va)
            y_fm_trf_va = y_demo_va + s_opt * rs_va + b_opt * delta_va

            # Decoupled PhysioResGate with Transfer FM (OOD-safe!)
            w_fm_trf = _fit_1d_blend(y_tr, hc_oof, fm_trf_oof, loss)
            p_hc_t = (1.0 - w_fm_trf) * g_hc
            p_fm_t = w_fm_trf * g_fm
            S_t = p_hc_t + p_fm_t
            y_resgate_trf = np.where(S_t > 1e-12, (p_hc_t * y_cb_va + p_fm_t * y_fm_trf_va) / np.maximum(S_t, 1e-12), y_demo_va)

            # Target CatBoost with 1D VitalDB cross-device prior feature + Transfer FM fusion
            cb_src_full = _make_cb(ds, loss, seed).fit(np.column_stack([X_hcd_tr, rs_tr]), y_tr)
            y_cb_src_va = cb_src_full.predict(np.column_stack([X_hcd_va, rs_va]))

            w_joint = _fit_1d_blend(y_tr, hc_src_oof, fm_trf_oof, loss)
            y_resgate_joint = (1.0 - w_joint) * y_cb_src_va + w_joint * y_fm_trf_va

            preds_map = {
                'demo_only': (y_demo_va, {}),
                'catboost_target_only': (y_cb_va, {}),
                'catboost_naive_pool': (y_pool_va, {}),
                'resgate_id_fixed': (y_resgate_fixed, {'w_fm': w_fm_id, 'beta': beta_id}),
                'transfer_fm_only': (y_fm_trf_va, {'s_src': s_opt, 'b_tgt': b_opt}),
                'resgate_transfer': (y_resgate_trf, {'w_fm': w_fm_trf, 's_src': s_opt, 'b_tgt': b_opt}),
                'catboost_plus_src_prior': (y_cb_src_va, {}),
                'resgate_transfer_joint': (y_resgate_joint, {'w_fm': w_joint, 's_src': s_opt}),
            }
            for m_name, (yp, info) in preds_map.items():
                oof_seed[m_name][va_idx] = yp
                fold_metrics[m_name].append(evaluation.evaluate_regression(y_va, yp))
                if info:
                    diag_records[m_name].append(info)

        for m_name in model_names:
            oof_preds[m_name].append(oof_seed[m_name])

    rows = []
    for m_name in model_names:
        m_list = fold_metrics[m_name]
        oof_avg = np.mean(np.column_stack(oof_preds[m_name]), axis=1)
        oof_ev = evaluation.evaluate_regression(tgt['y'], oof_avg)
        agg = {
            'mae': float(np.mean([m['mae'] for m in m_list])),
            'mae_std': float(np.std([m['mae'] for m in m_list], ddof=1)),
            'rmse': float(np.mean([m['rmse'] for m in m_list])),
            'rmse_std': float(np.std([m['rmse'] for m in m_list], ddof=1)),
            'r2': float(np.mean([m['r2'] for m in m_list])),
            'r2_std': float(np.std([m['r2'] for m in m_list], ddof=1)),
            'pearson_r': float(oof_ev['pearson_r']),
            'zone_a': float(np.mean([m['zone_a'] for m in m_list])),
            'mard': float(np.mean([m['mard'] for m in m_list])),
        }
        d_list = diag_records[m_name]
        avg_d = {k: round(float(np.mean([d[k] for d in d_list])), 3) for k in d_list[0]} if d_list else {}
        rows.append({'name': m_name, 'metrics': agg, 'diag': avg_d})

    print(f'\n==================== FAST TEST 1: {ds} 5x5 LSPO ({loss}) ====================')
    hdr = f'{"Model":25s} | {"MAE":>13s} | {"RMSE":>13s} | {"R2":>15s} | {"r":>7s} | {"ZoneA":>6s} | {"MARD":>6s} | Diag'
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        m = r['metrics']
        print(
            f'{r["name"]:25s} | {m["mae"]:6.4f}±{m["mae_std"]:6.4f} | '
            f'{m["rmse"]:6.4f}±{m["rmse_std"]:6.4f} | '
            f'{m["r2"]:+7.4f}±{m["r2_std"]:6.4f} | '
            f'{m["pearson_r"]:+7.4f} | {100.0*m["zone_a"]:5.1f}% | {m["mard"]:5.1f}% | {r["diag"]}'
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--targets', default='IPS,MUST')
    p.add_argument('--loss', choices=('mae', 'rmse'), default='mae')
    p.add_argument('--seeds', default=None)
    p.add_argument('--save-json', default=None)
    args = p.parse_args()

    t0 = time.perf_counter()
    seeds = common.parse_seeds(args.seeds) or tuple(DEFAULT_SEEDS)
    vdb = _load_bundle('vitaldb')
    print(f'Fitting VitalDB (N={len(vdb["y"])}) domain-invariant SQI-PaPaGei source prior...')
    src_prior = _fit_vitaldb_source_prior(vdb, loss=args.loss, seed=42)

    all_out = {}
    for ds in [s.strip() for s in args.targets.split(',') if s.strip()]:
        tgt = _load_bundle(ds)
        all_out[ds] = run_target_cv(tgt, vdb, src_prior, loss=args.loss, seeds=seeds)

    if args.save_json:
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({'config': vars(args), 'results': all_out}, indent=2, default=str))
        print(f'\nSaved JSON to {out_p} in {time.perf_counter() - t0:.1f}s')


if __name__ == '__main__':
    main()
