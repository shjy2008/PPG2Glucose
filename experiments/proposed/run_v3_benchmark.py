"""Unified End-to-End Benchmark for PhysioResGate v3 (Table 1 & Table 2).

Runs ONE fixed PhysioResGate v3 configuration across:
  - Cross-dataset OOD: VitalDB -> IPS (5 seeds) and VitalDB -> MUST (5 seeds)
  - Within-dataset 5x5 LSPO: IPS, MUST, and VitalDB (MAE & RMSE)
  - Supports backbone ablation: --backbone papagei | moment | dual

Includes clean ablations + paired Wilcoxon signed-rank p-value vs CatBoost baseline.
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

import numpy as np
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
_TS_DIR = _REPO_ROOT / 'experiments' / 'ts_encoders'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR), str(_TS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import evaluation  # noqa: E402
from config import DEFAULT_SEEDS, resolve_config_dataset  # noqa: E402
from experiments.proposed.resgate import _iter_inner_splits  # noqa: E402
from experiments.proposed.resgate_v3 import PhysioResGateV3, SourceFoundationPrior  # noqa: E402
from experiments.proposed.run_p0_adapt import _impute_and_scale, _load_bundle, _make_cb  # noqa: E402

CACHE_DIR = _TS_DIR / 'cache'


def _load_backbone_embs(bundle: dict, backbone: str, *, use_sqi: bool = True) -> np.ndarray:
    ds = bundle['dataset']
    if backbone == 'papagei':
        return bundle['sqi_embs'] if use_sqi else bundle['mean_embs']
    if backbone == 'moment':
        p = CACHE_DIR / f'moment_{ds}.npz'
        if not p.is_file():
            raise SystemExit(f'Missing MOMENT cache {p}. Extract it first with extract_embeddings.py.')
        z = np.load(p, allow_pickle=False)
        embs = z['embeddings'].astype(np.float64)
        assert len(embs) == len(bundle['y']), f'Row mismatch between MOMENT ({len(embs)}) and {ds} ({len(bundle["y"])})'
        return embs
    if backbone == 'dual':
        e_p = bundle['sqi_embs'] if use_sqi else bundle['mean_embs']
        e_m = _load_backbone_embs(bundle, 'moment', use_sqi=use_sqi)
        return np.hstack([e_p, e_m])
    raise ValueError(f'Unknown backbone: {backbone}')


def _wilcoxon_abs_err(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Paired two-sided Wilcoxon p-value comparing |y - pred_a| vs |y - pred_b|."""
    ea = np.abs(y_true - pred_a)
    eb = np.abs(y_true - pred_b)
    diff = ea - eb
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        _, p = wilcoxon(ea, eb)
        return float(p)
    except Exception:
        return 1.0


def _run_ood(
    tr_b: dict,
    te_b: dict,
    *,
    backbone: str,
    loss: str,
    seeds: tuple[int, ...],
) -> list[dict]:
    shared_demo = [c for c in tr_b['demo_names'] if c in te_b['demo_names']]
    shared_hc = [c for c in tr_b['hc_cols'] if c in te_b['hc_cols']]
    d_tr_idx = [tr_b['demo_names'].index(c) for c in shared_demo]
    d_te_idx = [te_b['demo_names'].index(c) for c in shared_demo]

    D_tr = tr_b['demos'][:, d_tr_idx] if shared_demo else np.zeros((len(tr_b['y']), 0))
    D_te = te_b['demos'][:, d_te_idx] if shared_demo else np.zeros((len(te_b['y']), 0))
    H_tr = tr_b['hc_df'][shared_hc].to_numpy(float)
    H_te = te_b['hc_df'][shared_hc].to_numpy(float)
    E_tr_sqi = _load_backbone_embs(tr_b, backbone, use_sqi=True)
    E_te_sqi = _load_backbone_embs(te_b, backbone, use_sqi=True)
    E_tr_mean = _load_backbone_embs(tr_b, backbone, use_sqi=False)
    E_te_mean = _load_backbone_embs(te_b, backbone, use_sqi=False)

    y_tr, y_te = tr_b['y'], te_b['y']
    g_tr = tr_b['groups'] if len(np.unique(tr_b['groups'])) < len(y_tr) else None

    configs = [
        ('demo_only', dict(use_hc=False, use_fm=False, use_ood_gate=False, target_space='linear', sqi=True)),
        ('catboost_base', dict(use_hc=True, use_fm=False, use_ood_gate=False, target_space='linear', sqi=True)),
        ('v3_linear_nogate', dict(use_hc=True, use_fm=True, use_ood_gate=False, target_space='linear', sqi=True)),
        ('v3_linear_full', dict(use_hc=True, use_fm=True, use_ood_gate=True, target_space='linear', sqi=True)),
        ('v3_log_mean_full', dict(use_hc=True, use_fm=True, use_ood_gate=True, target_space='log', sqi=False)),
        ('v3_log_full', dict(use_hc=True, use_fm=True, use_ood_gate=True, target_space='log', sqi=True)),
    ]

    preds_by_name: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    mean_pred = np.full(len(y_te), float(np.mean(y_tr)))
    rows.append({'mode': 'mean_baseline', 'metrics': evaluation.evaluate_regression(y_te, mean_pred), 'diag': {}, 'p_vs_cb': 1.0})

    for name, cfg in configs:
        E_tr_use = E_tr_sqi if cfg['sqi'] else E_tr_mean
        E_te_use = E_te_sqi if cfg['sqi'] else E_te_mean
        seed_preds = []
        diags = []
        for seed in seeds:
            m = PhysioResGateV3(
                dataset_name=tr_b['dataset'],
                loss=loss,
                target_space=cfg['target_space'],
                use_hc=cfg['use_hc'],
                use_fm=cfg['use_fm'],
                use_ood_gate=cfg['use_ood_gate'],
                use_source_transfer=False,
                seed=seed,
            )
            m.fit(D=D_tr, X_hc=H_tr, E_fm=E_tr_use, y=y_tr, groups=g_tr)
            comps = m.predict_components(D=D_te, X_hc=H_te, E_fm=E_te_use)
            seed_preds.append(comps['y_hat'])
            diags.append(
                {
                    'g_hc': float(np.median(comps['g_hc'])),
                    'g_fm': float(np.median(comps['g_fm'])),
                    'beta': float(m.beta_fm_),
                    'id_w': float(m.id_weight_),
                }
            )
        yp = np.mean(np.column_stack(seed_preds), axis=1)
        preds_by_name[name] = yp
        ev = evaluation.evaluate_regression(y_te, yp)
        avg_d = {k: round(float(np.mean([d[k] for d in diags])), 3) for k in diags[0]}
        p_cb = _wilcoxon_abs_err(y_te, yp, preds_by_name['catboost_base']) if 'catboost_base' in preds_by_name and name != 'catboost_base' else 1.0
        rows.append({'mode': name, 'metrics': ev, 'diag': avg_d, 'p_vs_cb': p_cb})

    print(f'\n==================== V3 OOD: {tr_b["dataset"]} -> {te_b["dataset"]} ({backbone}, {loss}) ====================')
    hdr = f'{"Mode":20s} | {"MAE":>6s} | {"RMSE":>6s} | {"R2":>7s} | {"r":>7s} | {"ZoneA":>6s} | {"MARD":>6s} | {"p_vs_CB":>8s} | Diag'
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        m = r['metrics']
        print(
            f'{r["mode"]:20s} | {m["mae"]:6.4f} | {m["rmse"]:6.4f} | {m["r2"]:+7.4f} | '
            f'{m["pearson_r"]:+7.4f} | {100.0*m["zone_a"]:5.1f}% | {m["mard"]:5.1f}% | {r["p_vs_cb"]:8.2e} | {r["diag"]}'
        )
    return rows


def _run_lspo(
    tgt: dict,
    *,
    backbone: str,
    loss: str,
    seeds: tuple[int, ...],
    source_prior_lin: Optional[SourceFoundationPrior] = None,
    source_prior_log: Optional[SourceFoundationPrior] = None,
) -> list[dict]:
    ds = tgt['dataset']
    n = len(tgt['y'])
    groups = tgt['groups']
    use_g = groups if len(np.unique(groups)) < n else None
    D_all = tgt['demos']
    H_all = tgt['hc_df'].to_numpy(float)
    E_all = _load_backbone_embs(tgt, backbone, use_sqi=True)
    y_all = tgt['y']

    configs = [
        ('demo_only', dict(use_hc=False, use_fm=False, use_ood_gate=False, target_space='linear', trf=False)),
        ('catboost_base', dict(use_hc=True, use_fm=False, use_ood_gate=False, target_space='linear', trf=False)),
        ('v3_linear_notrf', dict(use_hc=True, use_fm=True, use_ood_gate=True, target_space='linear', trf=False)),
        ('v3_log_notrf', dict(use_hc=True, use_fm=True, use_ood_gate=True, target_space='log', trf=False)),
    ]
    if source_prior_lin is not None and source_prior_log is not None:
        configs.extend(
            [
                ('v3_linear_full', dict(use_hc=True, use_fm=True, use_ood_gate=True, target_space='linear', trf=True)),
                ('v3_log_full', dict(use_hc=True, use_fm=True, use_ood_gate=True, target_space='log', trf=True)),
            ]
        )

    fold_metrics = {name: [] for name, _ in configs}
    oof_all = {name: [] for name, _ in configs}
    diags_all = {name: [] for name, _ in configs}

    for seed in seeds:
        oof_s = {name: np.zeros(n) for name, _ in configs}
        for tr, va in _iter_inner_splits(n, 5, seed, use_g):
            g_tr = groups[tr] if use_g is not None else None
            for name, cfg in configs:
                sp = None
                if cfg['trf']:
                    sp = source_prior_log if cfg['target_space'] == 'log' else source_prior_lin
                m = PhysioResGateV3(
                    dataset_name=ds,
                    loss=loss,
                    target_space=cfg['target_space'],
                    use_hc=cfg['use_hc'],
                    use_fm=cfg['use_fm'],
                    use_ood_gate=cfg['use_ood_gate'],
                    use_source_transfer=cfg['trf'],
                    seed=seed,
                )
                m.fit(D=D_all[tr], X_hc=H_all[tr], E_fm=E_all[tr], y=y_all[tr], groups=g_tr, source_prior=sp)
                comps = m.predict_components(D=D_all[va], X_hc=H_all[va], E_fm=E_all[va])
                oof_s[name][va] = comps['y_hat']
                fold_metrics[name].append(evaluation.evaluate_regression(y_all[va], comps['y_hat']))
                diags_all[name].append(
                    {
                        'trf_on': float(m.transfer_active_),
                        'compat': float(m.src_compat_),
                        'id_w': float(m.id_weight_),
                        'g_hc': float(np.median(comps['g_hc'])),
                    }
                )
        for name, _ in configs:
            oof_all[name].append(oof_s[name])

    oof_mean = {name: np.mean(np.column_stack(oof_all[name]), axis=1) for name, _ in configs}
    rows = []
    for name, _ in configs:
        ml = fold_metrics[name]
        oe = evaluation.evaluate_regression(y_all, oof_mean[name])
        agg = {
            'mae': float(np.mean([m['mae'] for m in ml])),
            'mae_std': float(np.std([m['mae'] for m in ml], ddof=1)),
            'rmse': float(np.mean([m['rmse'] for m in ml])),
            'rmse_std': float(np.std([m['rmse'] for m in ml], ddof=1)),
            'r2': float(np.mean([m['r2'] for m in ml])),
            'r2_std': float(np.std([m['r2'] for m in ml], ddof=1)),
            'pearson_r': float(oe['pearson_r']),
            'zone_a': float(np.mean([m['zone_a'] for m in ml])),
            'mard': float(np.mean([m['mard'] for m in ml])),
        }
        avg_d = {k: round(float(np.mean([d[k] for d in diags_all[name]])), 3) for k in diags_all[name][0]}
        p_cb = _wilcoxon_abs_err(y_all, oof_mean[name], oof_mean['catboost_base']) if name != 'catboost_base' else 1.0
        rows.append({'mode': name, 'metrics': agg, 'diag': avg_d, 'p_vs_cb': p_cb})

    print(f'\n==================== V3 LSPO: {ds} ({backbone}, {loss}, {len(seeds)}x5) ====================')
    hdr = f'{"Mode":18s} | {"MAE":>13s} | {"RMSE":>13s} | {"R2":>15s} | {"r":>7s} | {"ZoneA":>6s} | {"MARD":>5s} | {"p_vs_CB":>8s} | Diag'
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        m = r['metrics']
        print(
            f'{r["mode"]:18s} | {m["mae"]:6.4f}±{m["mae_std"]:6.4f} | '
            f'{m["rmse"]:6.4f}±{m["rmse_std"]:6.4f} | '
            f'{m["r2"]:+7.4f}±{m["r2_std"]:6.4f} | '
            f'{m["pearson_r"]:+7.4f} | {100.0*m["zone_a"]:5.1f}% | {m["mard"]:4.1f}% | {r["p_vs_cb"]:8.2e} | {r["diag"]}'
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description='Unified PhysioResGate v3 benchmark across OOD and LSPO.')
    p.add_argument('--backbone', choices=('papagei', 'moment', 'dual'), default='papagei')
    p.add_argument('--tasks', default='ood_ips,ood_must,lspo_ips,lspo_must,lspo_vdb_mae,lspo_vdb_rmse')
    p.add_argument('--seeds', default=None)
    p.add_argument('--vdb-seeds', default='42,52,62,72,82')
    p.add_argument('--save-json', default=None)
    args = p.parse_args()

    t0 = time.perf_counter()
    seeds = common.parse_seeds(args.seeds) or tuple(DEFAULT_SEEDS)
    vdb_seeds = common.parse_seeds(args.vdb_seeds) or tuple(DEFAULT_SEEDS)
    tasks = [t.strip() for t in args.tasks.split(',') if t.strip()]

    vdb = _load_bundle('vitaldb')
    ips = _load_bundle('IPS')
    must = _load_bundle('MUST')

    # Pre-fit VitalDB domain-invariant source priors strictly on VitalDB (zero target data!)
    sp_lin = sp_log = None
    if any(t in tasks for t in ('lspo_ips', 'lspo_must')):
        E_vdb = _load_backbone_embs(vdb, args.backbone, use_sqi=True)
        cb_fac = lambda depth=3, iterations=300, seed=42: _make_cb('vitaldb', 'mae', seed, depth=depth, iterations=iterations)
        sp_lin = SourceFoundationPrior(loss='mae', target_space='linear', seed=42).fit(
            E_src=E_vdb, D_src=vdb['demos'], y_src=vdb['y'], groups_src=vdb['groups'], cb_factory=cb_fac
        )
        sp_log = SourceFoundationPrior(loss='mae', target_space='log', seed=42).fit(
            E_src=E_vdb, D_src=vdb['demos'], y_src=vdb['y'], groups_src=vdb['groups'], cb_factory=cb_fac
        )

    out = {}
    if 'ood_ips' in tasks:
        out['ood_vitaldb_to_IPS'] = _run_ood(vdb, ips, backbone=args.backbone, loss='mae', seeds=seeds)
    if 'ood_must' in tasks:
        out['ood_vitaldb_to_MUST'] = _run_ood(vdb, must, backbone=args.backbone, loss='mae', seeds=seeds)
    if 'lspo_ips' in tasks:
        out['lspo_IPS'] = _run_lspo(ips, backbone=args.backbone, loss='mae', seeds=seeds, source_prior_lin=sp_lin, source_prior_log=sp_log)
    if 'lspo_must' in tasks:
        out['lspo_MUST'] = _run_lspo(must, backbone=args.backbone, loss='mae', seeds=seeds, source_prior_lin=sp_lin, source_prior_log=sp_log)
    if 'lspo_vdb_mae' in tasks:
        out['lspo_vitaldb_mae'] = _run_lspo(vdb, backbone=args.backbone, loss='mae', seeds=vdb_seeds)
    if 'lspo_vdb_rmse' in tasks:
        out['lspo_vitaldb_rmse'] = _run_lspo(vdb, backbone=args.backbone, loss='rmse', seeds=vdb_seeds)

    if args.save_json:
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({'config': vars(args), 'results': out}, indent=2, default=str))
        print(f'\nSaved full PhysioResGate v3 benchmark JSON to {out_p} in {time.perf_counter() - t0:.1f}s')


if __name__ == '__main__':
    main()
