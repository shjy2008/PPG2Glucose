"""Closure #1 & #2: Full 6-Direction Cross-Device OOD Matrix + Offline UDA Baselines.

Evaluates ALL 6 directed cross-dataset transfer pairs across {VitalDB, IPS, MUST}
(5 seeds each, identical preprocessing & splits):
  1. VitalDB -> IPS     (clinical 500Hz -> portable 200Hz 950nm, N_test=252)
  2. VitalDB -> MUST    (clinical 500Hz -> smartphone camera,    N_test=67)
  3. IPS     -> VitalDB (portable 200Hz -> clinical 500Hz,       N_test=7506)
  4. IPS     -> MUST    (portable 200Hz -> smartphone camera,    N_test=67)
  5. MUST    -> IPS     (smartphone     -> portable 200Hz,       N_test=252)
  6. MUST    -> VitalDB (smartphone     -> clinical 500Hz,       N_test=7506)

Compares strictly single-sample online PhysioResGate v3 (batch_size=1, zero target
batch stats) against:
  - mean_baseline          : Source y mean
  - demo_only              : Source CatBoost on shared demographics only
  - catboost_base          : Source CatBoost on [HC, Demo] (standard online)
  - uda_target_zscore      : Offline transductive UDA (re-standardizes target HC batch)
  - uda_coral              : Offline transductive CORAL (Sun et al., AAAI 2016)
  - uda_target_quantile    : Offline transductive marginal quantile alignment (CDF match)
  - v3_papagei_linear/log  : Single-sample online PhysioResGate v3 (PaPaGei-SQI)
  - v3_moment_linear/log   : Single-sample online PhysioResGate v3 (MOMENT-small, 0% VitalDB overlap)
  - v3_dual_linear/log     : Single-sample online PhysioResGate v3 (PaPaGei-SQI + MOMENT)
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
from scipy.stats import rankdata, norm, wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
_TS_DIR = _REPO_ROOT / 'experiments' / 'ts_encoders'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR), str(_TS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import evaluation  # noqa: E402
from config import DEFAULT_SEEDS  # noqa: E402
from experiments.proposed.resgate_v3 import PhysioResGateV3  # noqa: E402
from experiments.proposed.run_p0_adapt import _impute_and_scale, _load_bundle, _make_cb  # noqa: E402
from experiments.proposed.run_v3_benchmark import _load_backbone_embs  # noqa: E402


def _clean_impute(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_tr = np.where(np.isfinite(X_tr), X_tr, np.nan).astype(np.float64)
    X_te = np.where(np.isfinite(X_te), X_te, np.nan).astype(np.float64)
    med_tr = np.nanmedian(X_tr, axis=0)
    med_tr = np.where(np.isfinite(med_tr), med_tr, 0.0)
    med_te = np.nanmedian(X_te, axis=0)
    med_te = np.where(np.isfinite(med_te), med_te, med_tr)
    return np.where(np.isnan(X_tr), med_tr, X_tr), np.where(np.isnan(X_te), med_te, X_te)


def _uda_target_zscore(H_tr: np.ndarray, H_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Offline transductive UDA: standardize source & target HC independently to N(0, 1)."""
    A, B = _clean_impute(H_tr, H_te)
    mu_a, sd_a = A.mean(0), np.where(A.std(0) > 1e-8, A.std(0), 1.0)
    mu_b, sd_b = B.mean(0), np.where(B.std(0) > 1e-8, B.std(0), 1.0)
    return (A - mu_a) / sd_a, (B - mu_b) / sd_b


def _uda_coral(H_tr: np.ndarray, H_te: np.ndarray, reg: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Offline transductive CORAL (Sun et al., AAAI 2016) via crash-proof symmetric eigh."""
    Za, Zb = _uda_target_zscore(H_tr, H_te)
    d = Za.shape[1]
    cov_s = (Za.T @ Za) / max(len(Za) - 1, 1) + reg * np.eye(d)
    cov_t = (Zb.T @ Zb) / max(len(Zb) - 1, 1) + reg * np.eye(d)

    es, vs = np.linalg.eigh(cov_s)
    es = np.maximum(es, 1e-6)
    cs_half = (vs * np.sqrt(es)[None, :]) @ vs.T

    et, vt = np.linalg.eigh(cov_t)
    et = np.maximum(et, 1e-6)
    ct_inv_half = (vt * (1.0 / np.sqrt(et))[None, :]) @ vt.T

    Zb_aligned = Zb @ ct_inv_half @ cs_half
    return Za, Zb_aligned


def _uda_target_quantile(H_tr: np.ndarray, H_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Offline transductive rank/quantile Gaussianization applied separately to source & target HC."""
    A, B = _clean_impute(H_tr, H_te)

    def _to_gauss(M: np.ndarray) -> np.ndarray:
        n, d = M.shape
        out = np.zeros_like(M, dtype=np.float64)
        for j in range(d):
            col = M[:, j]
            if np.std(col) < 1e-12:
                out[:, j] = 0.0
            else:
                u = (rankdata(col, method='average') - 0.5) / n
                out[:, j] = norm.ppf(np.clip(u, 1e-4, 1.0 - 1e-4))
        return out

    return _to_gauss(A), _to_gauss(B)


def _wilcoxon_p(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    ea = np.abs(y_true - pred_a)
    eb = np.abs(y_true - pred_b)
    if np.allclose(ea - eb, 0.0):
        return 1.0
    try:
        _, p = wilcoxon(ea, eb)
        return float(p)
    except Exception:
        return 1.0


def eval_pair(
    src_b: dict,
    tgt_b: dict,
    *,
    loss: str = 'mae',
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> dict:
    src_name, tgt_name = src_b['dataset'], tgt_b['dataset']
    shared_demo = [c for c in src_b['demo_names'] if c in tgt_b['demo_names']]
    shared_hc = [c for c in src_b['hc_cols'] if c in tgt_b['hc_cols']]
    d_src_idx = [src_b['demo_names'].index(c) for c in shared_demo]
    d_tgt_idx = [tgt_b['demo_names'].index(c) for c in shared_demo]

    D_tr = src_b['demos'][:, d_src_idx]
    D_te = tgt_b['demos'][:, d_tgt_idx]
    H_tr = src_b['hc_df'][shared_hc].to_numpy(float)
    H_te = tgt_b['hc_df'][shared_hc].to_numpy(float)
    y_tr, y_te = src_b['y'], tgt_b['y']
    g_tr = src_b['groups'] if len(np.unique(src_b['groups'])) < len(y_tr) else None

    Ep_tr = _load_backbone_embs(src_b, 'papagei', use_sqi=True)
    Ep_te = _load_backbone_embs(tgt_b, 'papagei', use_sqi=True)
    Em_tr = _load_backbone_embs(src_b, 'moment', use_sqi=True)
    Em_te = _load_backbone_embs(tgt_b, 'moment', use_sqi=True)
    Ed_tr = _load_backbone_embs(src_b, 'dual', use_sqi=True)
    Ed_te = _load_backbone_embs(tgt_b, 'dual', use_sqi=True)

    # Quantify directional shift (RMS-Z median)
    _, Hz = _impute_and_scale(H_tr, H_te)
    _, Ez = _impute_and_scale(Ep_tr, Ep_te)
    _, Mz = _impute_and_scale(Em_tr, Em_te)
    shift_info = {
        'hc_rmsz_med': round(float(np.median(np.sqrt(np.mean(Hz ** 2, axis=1)))), 2),
        'fm_rmsz_med': round(float(np.median(np.sqrt(np.mean(Ez ** 2, axis=1)))), 2),
        'moment_rmsz_med': round(float(np.median(np.sqrt(np.mean(Mz ** 2, axis=1)))), 2),
        'n_train': len(y_tr),
        'n_test': len(y_te),
        'n_shared_hc': len(shared_hc),
        'n_shared_demo': len(shared_demo),
    }

    D_tr_sc, D_te_sc = _impute_and_scale(D_tr, D_te)
    H_tr_sc, H_te_sc = _impute_and_scale(H_tr, H_te)
    H_tr_zs, H_te_zs = _uda_target_zscore(H_tr, H_te)
    H_tr_co, H_te_co = _uda_coral(H_tr, H_te, reg=0.1)
    H_tr_qt, H_te_qt = _uda_target_quantile(H_tr, H_te)

    preds: dict[str, np.ndarray] = {}
    diags: dict[str, dict] = {}

    preds['mean_baseline'] = np.full(len(y_te), float(np.mean(y_tr)))
    diags['mean_baseline'] = {'mode': 'const'}

    # Standard tabular & offline UDA CatBoost models (5 seeds averaged)
    cb_variants = [
        ('demo_only', D_tr_sc, D_te_sc, dict(depth=3, iterations=300), 'online'),
        ('catboost_base', np.hstack([H_tr_sc, D_tr_sc]), np.hstack([H_te_sc, D_te_sc]), {}, 'online'),
        ('uda_target_zscore', np.hstack([H_tr_zs, D_tr_sc]), np.hstack([H_te_zs, D_te_sc]), {}, 'offline_batch'),
        ('uda_coral', np.hstack([H_tr_co, D_tr_sc]), np.hstack([H_te_co, D_te_sc]), {}, 'offline_batch'),
        ('uda_target_quantile', np.hstack([H_tr_qt, D_tr_sc]), np.hstack([H_te_qt, D_te_sc]), {}, 'offline_batch'),
    ]
    for name, Xtr_m, Xte_m, kw, deploy in cb_variants:
        sp = []
        for seed in seeds:
            cb = _make_cb(src_name, loss, seed, **kw).fit(Xtr_m, y_tr)
            sp.append(cb.predict(Xte_m))
        preds[name] = np.mean(np.column_stack(sp), axis=1)
        diags[name] = {'deploy': deploy}

    # Single-sample online PhysioResGate v3 models (PaPaGei, MOMENT 0%-overlap, & Dual; linear & log)
    v3_variants = [
        ('v3_papagei_linear', Ep_tr, Ep_te, 'linear'),
        ('v3_papagei_log', Ep_tr, Ep_te, 'log'),
        ('v3_moment_linear', Em_tr, Em_te, 'linear'),
        ('v3_moment_log', Em_tr, Em_te, 'log'),
        ('v3_dual_linear', Ed_tr, Ed_te, 'linear'),
        ('v3_dual_log', Ed_tr, Ed_te, 'log'),
    ]
    for name, E_tr_u, E_te_u, tspace in v3_variants:
        sp = []
        d_list = []
        for seed in seeds:
            m = PhysioResGateV3(
                dataset_name=src_name,
                loss=loss,
                target_space=tspace,
                use_hc=True,
                use_fm=True,
                use_ood_gate=True,
                use_source_transfer=False,
                seed=seed,
            )
            m.fit(D=D_tr, X_hc=H_tr, E_fm=E_tr_u, y=y_tr, groups=g_tr)
            c = m.predict_components(D=D_te, X_hc=H_te, E_fm=E_te_u)
            sp.append(c['y_hat'])
            d_list.append(
                {
                    'g_hc': float(np.median(c['g_hc'])),
                    'g_fm': float(np.median(c['g_fm'])),
                    'g_surv': float(np.median(c['g_surv'])),
                }
            )
        preds[name] = np.mean(np.column_stack(sp), axis=1)
        diags[name] = {
            'deploy': 'online_bs1',
            **{k: round(float(np.mean([d[k] for d in d_list])), 3) for k in d_list[0]},
        }

    rows = []
    cb_pred = preds['catboost_base']
    coral_pred = preds['uda_coral']
    for name, yp in preds.items():
        ev = evaluation.evaluate_regression(y_te, yp)
        rows.append(
            {
                'model': name,
                'metrics': ev,
                'p_vs_cb': _wilcoxon_p(y_te, yp, cb_pred) if name != 'catboost_base' else 1.0,
                'p_vs_coral': _wilcoxon_p(y_te, yp, coral_pred) if name != 'uda_coral' else 1.0,
                'diag': diags[name],
            }
        )

    print(
        f'\n==================== OOD {src_name} -> {tgt_name} '
        f'(N_tr={len(y_tr)}, N_te={len(y_te)}, HC_shift={shift_info["hc_rmsz_med"]}x, FM_shift={shift_info["fm_rmsz_med"]}x) ===================='
    )
    hdr = f'{"Model":21s} | {"MAE":>6s} | {"RMSE":>6s} | {"R2":>7s} | {"r":>7s} | {"ZoneA":>6s} | {"MARD":>6s} | {"p_vs_CB":>8s} | {"p_vs_COR":>8s} | Diag'
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        m = r['metrics']
        print(
            f'{r["model"]:21s} | {m["mae"]:6.4f} | {m["rmse"]:6.4f} | {m["r2"]:+7.4f} | '
            f'{m["pearson_r"]:+7.4f} | {100.0*m["zone_a"]:5.1f}% | {m["mard"]:5.1f}% | '
            f'{r["p_vs_cb"]:8.2e} | {r["p_vs_coral"]:8.2e} | {r["diag"]}'
        )
    return {'shift': shift_info, 'rows': rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--loss', choices=('mae', 'rmse'), default='mae')
    p.add_argument('--seeds', default=None)
    p.add_argument('--save-json', default='results/closure12_6pair_ood_and_uda.json')
    args = p.parse_args()

    t0 = time.perf_counter()
    seeds = common.parse_seeds(args.seeds) or tuple(DEFAULT_SEEDS)
    bundles = {
        'vitaldb': _load_bundle('vitaldb'),
        'IPS': _load_bundle('IPS'),
        'MUST': _load_bundle('MUST'),
    }

    pairs = [
        ('vitaldb', 'IPS'),
        ('vitaldb', 'MUST'),
        ('IPS', 'vitaldb'),
        ('IPS', 'MUST'),
        ('MUST', 'IPS'),
        ('MUST', 'vitaldb'),
    ]
    all_res = {}
    for s, t in pairs:
        all_res[f'{s}_to_{t}'] = eval_pair(bundles[s], bundles[t], loss=args.loss, seeds=seeds)

    out_p = Path(args.save_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({'config': vars(args), 'results': all_res}, indent=2, default=str))
    print(f'\nSaved full 6-pair OOD + UDA matrix to {out_p} in {time.perf_counter() - t0:.1f}s')


if __name__ == '__main__':
    main()
