"""Final Pre-Freeze Checks: Unified Component Ablation, Clinical Safety (Clarke A-E), & Online bs=1 Latency.

Uses the locked canonical model configuration:
    PhysioResGate v3 (Dual: PaPaGei-SQI + MOMENT-small, Log-BGL, q=0.99, tau=0.5)

Produces a single self-contained JSON (results/final_ablation_safety_latency.json):
  1. Component Ablation Table (removing ONE component at a time from canonical Dual-Log):
       - VitalDB -> IPS OOD (5 seeds)
       - VitalDB -> MUST OOD (5 seeds)
       - IPS 5x5 LSPO (tests backward cross-cohort transfer ON vs OFF)
       - MUST 5x5 LSPO (tests backward OOD gate auto-OFF vs forced-ON negative transfer)
  2. Clinical Safety Audit (Full Clarke Error Grid Zones A/B/C/D/E & glycemic strata <7 vs >=7 mmol/L):
       - VitalDB -> IPS OOD, VitalDB -> MUST OOD, IPS 5x5, MUST 5x5, VitalDB 1x5 (MAE & RMSE)
  3. Single-Sample Online Inference Latency (batch_size=1 on CPU, 200 trials after warmup):
       - End-to-end PhysioResGateV3.predict() vs CatBoost baseline + component breakdown.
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
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
_TS_DIR = _REPO_ROOT / 'experiments' / 'ts_encoders'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR), str(_TS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import evaluation  # noqa: E402
from config import DEFAULT_SEEDS  # noqa: E402
from experiments.proposed.resgate import _iter_inner_splits  # noqa: E402
from experiments.proposed.resgate_v3 import PhysioResGateV3, SourceFoundationPrior  # noqa: E402
from experiments.proposed.run_ood_matrix_and_uda import _uda_coral  # noqa: E402
from experiments.proposed.run_p0_adapt import _impute_and_scale, _load_bundle, _make_cb  # noqa: E402
from experiments.proposed.run_v3_benchmark import _load_backbone_embs  # noqa: E402


def _build_source_prior(vdb: dict, backbone: str, use_sqi: bool, loss: str, target_space: str, seed: int = 42) -> SourceFoundationPrior:
    E_vdb = _load_backbone_embs(vdb, backbone, use_sqi=use_sqi)
    cb_fac = lambda depth=3, iterations=300, seed=42: _make_cb('vitaldb', loss, seed, depth=depth, iterations=iterations)
    return SourceFoundationPrior(loss=loss, target_space=target_space, seed=seed).fit(
        E_src=E_vdb, D_src=vdb['demos'], y_src=vdb['y'], groups_src=vdb['groups'], cb_factory=cb_fac
    )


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


def _clinical_safety_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    ev = evaluation.evaluate_regression(y_true, y_pred)
    zf = evaluation.clarke_zone_fractions(y_true, y_pred)
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    norm_mask = y_t < 7.0
    hyper_mask = y_t >= 7.0
    mae_norm = float(np.mean(np.abs(y_t[norm_mask] - y_p[norm_mask]))) if np.any(norm_mask) else float('nan')
    mae_hyper = float(np.mean(np.abs(y_t[hyper_mask] - y_p[hyper_mask]))) if np.any(hyper_mask) else float('nan')
    return {
        'mae': float(ev['mae']),
        'rmse': float(ev['rmse']),
        'r2': float(ev['r2']),
        'pearson_r': float(ev['pearson_r']),
        'mard': float(ev['mard']),
        'zone_a': 100.0 * float(zf['zone_a']),
        'zone_b': 100.0 * float(zf['zone_b']),
        'zone_ab': 100.0 * float(zf['zone_a'] + zf['zone_b']),
        'zone_c': 100.0 * float(zf['zone_c']),
        'zone_d': 100.0 * float(zf['zone_d']),
        'zone_e': 100.0 * float(zf['zone_e']),
        'zone_cde': 100.0 * float(zf['zone_c'] + zf['zone_d'] + zf['zone_e']),
        'mae_norm_lt7': mae_norm,
        'mae_hyper_ge7': mae_hyper,
        'n_norm': int(np.sum(norm_mask)),
        'n_hyper': int(np.sum(hyper_mask)),
    }


def _run_ood_ablation(
    vdb: dict,
    tgt: dict,
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    sh_d = [c for c in vdb['demo_names'] if c in tgt['demo_names']]
    sh_h = [c for c in vdb['hc_cols'] if c in tgt['hc_cols']]
    di_tr = [vdb['demo_names'].index(c) for c in sh_d]
    di_te = [tgt['demo_names'].index(c) for c in sh_d]

    D_tr, D_te = vdb['demos'][:, di_tr], tgt['demos'][:, di_te]
    H_tr = vdb['hc_df'][sh_h].to_numpy(float)
    H_te = tgt['hc_df'][sh_h].to_numpy(float)
    y_tr, y_te = vdb['y'], tgt['y']
    g_tr = vdb['groups']

    E_sqi_tr = _load_backbone_embs(vdb, 'dual', use_sqi=True)
    E_sqi_te = _load_backbone_embs(tgt, 'dual', use_sqi=True)
    E_mean_tr = _load_backbone_embs(vdb, 'dual', use_sqi=False)
    E_mean_te = _load_backbone_embs(tgt, 'dual', use_sqi=False)

    # Also compute CORAL offline UDA for the clinical safety comparison
    D_tr_sc, D_te_sc = _impute_and_scale(D_tr, D_te)
    H_tr_co, H_te_co = _uda_coral(H_tr, H_te, reg=0.1)
    co_sp = [_make_cb('vitaldb', 'mae', s).fit(np.hstack([H_tr_co, D_tr_sc]), y_tr).predict(np.hstack([H_te_co, D_te_sc])) for s in seeds]
    coral_pred = np.mean(np.column_stack(co_sp), axis=1)

    ablations = [
        ('full_v3_dual_log', E_sqi_tr, E_sqi_te, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, min_tstat=1.65)),
        ('wo_forward_ood_gate', E_sqi_tr, E_sqi_te, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=False, min_tstat=1.65)),
        ('wo_foundation_model', E_sqi_tr, E_sqi_te, dict(target_space='linear', use_hc=True, use_fm=False, use_ood_gate=False, min_tstat=1.65)),
        ('wo_sqi_pooling', E_mean_tr, E_mean_te, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, min_tstat=1.65)),
        ('wo_log_bgl', E_sqi_tr, E_sqi_te, dict(target_space='linear', use_hc=True, use_fm=True, use_ood_gate=True, min_tstat=1.65)),
        ('wo_ttest_noise_gate', E_sqi_tr, E_sqi_te, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, min_tstat=0.0)),
    ]

    preds: dict[str, np.ndarray] = {'uda_coral': coral_pred}
    rows: list[dict] = []
    for name, E_tr_u, E_te_u, kw in ablations:
        sp = []
        for s in seeds:
            m = PhysioResGateV3(dataset_name='vitaldb', loss='mae', use_source_transfer=False, seed=s, **kw)
            m.fit(D=D_tr, X_hc=H_tr, E_fm=E_tr_u, y=y_tr, groups=g_tr)
            sp.append(m.predict(D=D_te, X_hc=H_te, E_fm=E_te_u))
        yp = np.mean(np.column_stack(sp), axis=1)
        preds[name] = yp

    full_p = preds['full_v3_dual_log']
    for name, _, _, _ in ablations:
        yp = preds[name]
        rows.append({
            'ablation': name,
            'metrics': _clinical_safety_metrics(y_te, yp),
            'p_vs_full': _wilcoxon_p(y_te, yp, full_p) if name != 'full_v3_dual_log' else 1.0,
        })

    print(f'\n=== COMPONENT ABLATION OOD: vitaldb -> {tgt["dataset"]} ===')
    for r in rows:
        m = r['metrics']
        print(f"  {r['ablation']:26s} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} R2={m['r2']:+.4f} ZA={m['zone_a']:5.1f}% Z_CDE={m['zone_cde']:4.1f}% MARD={m['mard']:4.1f}% p_vs_full={r['p_vs_full']:.2e}")
    return rows, preds


def _run_lspo_ablation(
    b: dict,
    sp_sqi_log: SourceFoundationPrior,
    sp_sqi_lin: SourceFoundationPrior,
    sp_mean_log: SourceFoundationPrior,
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    D = b['demos']
    H = b['hc_df'].to_numpy(float)
    E_sqi = _load_backbone_embs(b, 'dual', use_sqi=True)
    E_mean = _load_backbone_embs(b, 'dual', use_sqi=False)
    y = b['y']
    groups = b['groups']
    use_g = groups if len(np.unique(groups)) < len(y) else None
    ds = b['dataset']

    ablations = [
        ('full_v3_dual_log', E_sqi, sp_sqi_log, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, use_source_transfer=True, transfer_compat_thresh=0.90, min_tstat=1.65)),
        ('wo_foundation_model', E_sqi, None, dict(target_space='linear', use_hc=True, use_fm=False, use_ood_gate=False, use_source_transfer=False, min_tstat=1.65)),
        ('wo_sqi_pooling', E_mean, sp_mean_log, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, use_source_transfer=True, transfer_compat_thresh=0.90, min_tstat=1.65)),
        ('wo_log_bgl', E_sqi, sp_sqi_lin, dict(target_space='linear', use_hc=True, use_fm=True, use_ood_gate=True, use_source_transfer=True, transfer_compat_thresh=0.90, min_tstat=1.65)),
        ('wo_backward_transfer', E_sqi, None, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, use_source_transfer=False, transfer_compat_thresh=0.90, min_tstat=1.65)),
        ('wo_backward_gate_force_on', E_sqi, sp_sqi_log, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, use_source_transfer=True, transfer_compat_thresh=0.0, min_tstat=1.65)),
        ('wo_ttest_noise_gate', E_sqi, sp_sqi_log, dict(target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, use_source_transfer=True, transfer_compat_thresh=0.90, min_tstat=0.0)),
    ]

    preds_all: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for name, E_u, sp_u, kw in ablations:
        fold_maes, fold_rmses, fold_r2s = [], [], []
        oof_seeds = []
        trf_flags, id_ws = [], []
        for s in seeds:
            oof = np.zeros(len(y), dtype=np.float64)
            for tr_idx, te_idx in _iter_inner_splits(len(y), 5, s, use_g):
                g_tr = groups[tr_idx] if use_g is not None else None
                m = PhysioResGateV3(dataset_name=ds, loss='mae', seed=s, **kw)
                m.fit(D=D[tr_idx], X_hc=H[tr_idx], E_fm=E_u[tr_idx], y=y[tr_idx], groups=g_tr, source_prior=sp_u)
                yp = m.predict(D=D[te_idx], X_hc=H[te_idx], E_fm=E_u[te_idx])
                oof[te_idx] = yp
                ev_f = evaluation.evaluate_regression(y[te_idx], yp)
                fold_maes.append(ev_f['mae'])
                fold_rmses.append(ev_f['rmse'])
                fold_r2s.append(ev_f['r2'])
                trf_flags.append(1.0 if m.transfer_active_ else 0.0)
                id_ws.append(float(m.id_weight_))
            oof_seeds.append(oof)
        # Pool all 5x5 OOF predictions for safety & Wilcoxon
        y_rep = np.tile(y, len(seeds))
        p_rep = np.concatenate(oof_seeds)
        preds_all[name] = p_rep
        sm = _clinical_safety_metrics(y_rep, p_rep)
        sm['mae_fold_mean'] = float(np.mean(fold_maes))
        sm['mae_fold_std'] = float(np.std(fold_maes, ddof=1))
        sm['rmse_fold_mean'] = float(np.mean(fold_rmses))
        sm['r2_fold_mean'] = float(np.mean(fold_r2s))
        sm['r2_fold_std'] = float(np.std(fold_r2s, ddof=1))
        rows.append({
            'ablation': name,
            'metrics': sm,
            'diag': {'trf_on': round(float(np.mean(trf_flags)), 2), 'id_w': round(float(np.mean(id_ws)), 3)},
        })

    y_rep = np.tile(y, len(seeds))
    full_p = preds_all['full_v3_dual_log']
    for r in rows:
        nm = r['ablation']
        r['p_vs_full'] = _wilcoxon_p(y_rep, preds_all[nm], full_p) if nm != 'full_v3_dual_log' else 1.0

    print(f'\n=== COMPONENT ABLATION LSPO 5x5: {ds} ===')
    for r in rows:
        m = r['metrics']
        print(f"  {r['ablation']:26s} MAE={m['mae_fold_mean']:.4f}±{m['mae_fold_std']:.4f} R2={m['r2_fold_mean']:+.4f}±{m['r2_fold_std']:.4f} ZA={m['zone_a']:5.1f}% Z_CDE={m['zone_cde']:4.1f}% MARD={m['mard']:4.1f}% diag={r['diag']}")
    return rows, preds_all


def _run_vitaldb_safety(vdb: dict) -> dict:
    """Compute exact Clarke Zone A/B/C/D/E + glycemic bin safety on VitalDB 1x5 LSPO (MAE & RMSE)."""
    D = vdb['demos']
    H = vdb['hc_df'][vdb['hc_cols']].to_numpy(float)
    E = _load_backbone_embs(vdb, 'dual', use_sqi=True)
    y = vdb['y']
    groups = vdb['groups']
    out = {}
    for loss in ('mae', 'rmse'):
        oof_cb = np.zeros(len(y), dtype=np.float64)
        oof_v3 = np.zeros(len(y), dtype=np.float64)
        for tr_idx, te_idx in _iter_inner_splits(len(y), 5, 42, groups):
            m_cb = PhysioResGateV3(dataset_name='vitaldb', loss=loss, target_space='linear', use_hc=True, use_fm=False, use_ood_gate=False, use_source_transfer=False, seed=42)
            m_cb.fit(D=D[tr_idx], X_hc=H[tr_idx], E_fm=E[tr_idx], y=y[tr_idx], groups=groups[tr_idx])
            oof_cb[te_idx] = m_cb.predict(D=D[te_idx], X_hc=H[te_idx], E_fm=E[te_idx])

            m_v3 = PhysioResGateV3(dataset_name='vitaldb', loss=loss, target_space='log', use_hc=True, use_fm=True, use_ood_gate=True, use_source_transfer=False, seed=42)
            m_v3.fit(D=D[tr_idx], X_hc=H[tr_idx], E_fm=E[tr_idx], y=y[tr_idx], groups=groups[tr_idx])
            oof_v3[te_idx] = m_v3.predict(D=D[te_idx], X_hc=H[te_idx], E_fm=E[te_idx])
        out[f'vitaldb_{loss}_s42'] = {
            'catboost_base': _clinical_safety_metrics(y, oof_cb),
            'v3_dual_log': _clinical_safety_metrics(y, oof_v3),
        }
    return out


def _benchmark_online_latency(vdb: dict, ips: dict, n_trials: int = 200) -> dict:
    """Measure single-sample online (batch_size=1) CPU inference latency in ms."""
    sh_d = [c for c in vdb['demo_names'] if c in ips['demo_names']]
    sh_h = [c for c in vdb['hc_cols'] if c in ips['hc_cols']]
    D_tr = vdb['demos'][:, [vdb['demo_names'].index(c) for c in sh_d]]
    D_te = ips['demos'][:, [ips['demo_names'].index(c) for c in sh_d]]
    H_tr = vdb['hc_df'][sh_h].to_numpy(float)
    H_te = ips['hc_df'][sh_h].to_numpy(float)
    E_tr = _load_backbone_embs(vdb, 'dual', use_sqi=True)
    E_te = _load_backbone_embs(ips, 'dual', use_sqi=True)
    y_tr = vdb['y']

    m_v3 = PhysioResGateV3(dataset_name='vitaldb', loss='mae', target_space='log', use_source_transfer=False, seed=42)
    m_v3.fit(D=D_tr, X_hc=H_tr, E_fm=E_tr, y=y_tr, groups=vdb['groups'])

    D_tr_sc, D_te_sc = _impute_and_scale(D_tr, D_te)
    H_tr_sc, H_te_sc = _impute_and_scale(H_tr, H_te)
    cb = _make_cb('vitaldb', 'mae', 42).fit(np.hstack([H_tr_sc, D_tr_sc]), y_tr)
    X_cb_te = np.hstack([H_te_sc, D_te_sc])

    # Pre-scale for gate-only microbenchmark
    _, E_te_sc = _impute_and_scale(E_tr, E_te)

    # Warmup
    for i in range(10):
        idx = i % len(D_te)
        _ = m_v3.predict(D=D_te[idx:idx+1], X_hc=H_te[idx:idx+1], E_fm=E_te[idx:idx+1])
        _ = cb.predict(X_cb_te[idx:idx+1])

    t_v3, t_cb, t_gate = [], [], []
    for i in range(n_trials):
        idx = i % len(D_te)
        d1, h1, e1 = D_te[idx:idx+1], H_te[idx:idx+1], E_te[idx:idx+1]
        h1_sc, e1_sc = H_te_sc[idx:idx+1], E_te_sc[idx:idx+1]
        x1 = X_cb_te[idx:idx+1]

        t0 = time.perf_counter()
        _ = m_v3.predict(D=d1, X_hc=h1, E_fm=e1)
        t_v3.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = cb.predict(x1)
        t_cb.append((time.perf_counter() - t0) * 1000.0)

        # Gate-only microbenchmark
        t0 = time.perf_counter()
        _ = m_v3._gate_hc.score(h1_sc)
        _ = m_v3._gate_fm.score(e1_sc)
        t_gate.append((time.perf_counter() - t0) * 1000.0)

    def _stats(arr):
        a = np.asarray(arr, dtype=float)
        return {
            'median_ms': round(float(np.median(a)), 3),
            'mean_ms': round(float(np.mean(a)), 3),
            'p95_ms': round(float(np.percentile(a, 95)), 3),
        }

    lat = {
        'n_trials': n_trials,
        'batch_size': 1,
        'device': 'CPU (macOS)',
        'catboost_bs1': _stats(t_cb),
        'ood_gates_only_bs1': _stats(t_gate),
        'physioresgate_v3_dual_bs1': _stats(t_v3),
    }
    print('\n=== SINGLE-SAMPLE ONLINE INFERENCE LATENCY (batch_size=1, CPU) ===')
    for k in ('catboost_bs1', 'ood_gates_only_bs1', 'physioresgate_v3_dual_bs1'):
        print(f"  {k:28s}: median={lat[k]['median_ms']:.3f} ms, mean={lat[k]['mean_ms']:.3f} ms, p95={lat[k]['p95_ms']:.3f} ms")
    return lat


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--save-json', default='results/final_ablation_safety_latency.json')
    args = p.parse_args()

    t0 = time.perf_counter()
    vdb = _load_bundle('vitaldb')
    ips = _load_bundle('IPS')
    must = _load_bundle('MUST')

    ood_ips_rows, ood_ips_preds = _run_ood_ablation(vdb, ips)
    ood_must_rows, ood_must_preds = _run_ood_ablation(vdb, must)

    sp_sqi_log = _build_source_prior(vdb, 'dual', True, 'mae', 'log', seed=42)
    sp_sqi_lin = _build_source_prior(vdb, 'dual', True, 'mae', 'linear', seed=42)
    sp_mean_log = _build_source_prior(vdb, 'dual', False, 'mae', 'log', seed=42)

    lspo_ips_rows, lspo_ips_preds = _run_lspo_ablation(ips, sp_sqi_log, sp_sqi_lin, sp_mean_log)
    lspo_must_rows, lspo_must_preds = _run_lspo_ablation(must, sp_sqi_log, sp_sqi_lin, sp_mean_log)
    vdb_safety = _run_vitaldb_safety(vdb)
    latency = _benchmark_online_latency(vdb, ips, n_trials=200)

    # Assemble consolidated Clinical Safety Audit (Zones A, B, C, D, E + glycemic strata)
    safety_summary = {
        'ood_vitaldb_to_IPS': {
            'catboost_base': _clinical_safety_metrics(ips['y'], ood_ips_preds['wo_foundation_model']),
            'uda_coral': _clinical_safety_metrics(ips['y'], ood_ips_preds['uda_coral']),
            'v3_dual_log': _clinical_safety_metrics(ips['y'], ood_ips_preds['full_v3_dual_log']),
        },
        'ood_vitaldb_to_MUST': {
            'catboost_base': _clinical_safety_metrics(must['y'], ood_must_preds['wo_foundation_model']),
            'uda_coral': _clinical_safety_metrics(must['y'], ood_must_preds['uda_coral']),
            'v3_dual_log': _clinical_safety_metrics(must['y'], ood_must_preds['full_v3_dual_log']),
        },
        'lspo_IPS_5x5': {
            'catboost_base': _clinical_safety_metrics(np.tile(ips['y'], len(DEFAULT_SEEDS)), lspo_ips_preds['wo_foundation_model']),
            'v3_dual_log': _clinical_safety_metrics(np.tile(ips['y'], len(DEFAULT_SEEDS)), lspo_ips_preds['full_v3_dual_log']),
        },
        'lspo_MUST_5x5': {
            'catboost_base': _clinical_safety_metrics(np.tile(must['y'], len(DEFAULT_SEEDS)), lspo_must_preds['wo_foundation_model']),
            'v3_dual_log': _clinical_safety_metrics(np.tile(must['y'], len(DEFAULT_SEEDS)), lspo_must_preds['full_v3_dual_log']),
        },
        **vdb_safety,
    }

    print('\n=== CLINICAL SAFETY AUDIT (CLARKE ZONES A / B / C / D / E & GLYCEMIC STRATA) ===')
    for bench, m_dict in safety_summary.items():
        print(f'[{bench}]')
        for mname, m in m_dict.items():
            print(
                f"  {mname:16s} A={m['zone_a']:5.1f}% B={m['zone_b']:5.1f}% A+B={m['zone_ab']:5.1f}% "
                f"C={m['zone_c']:4.1f}% D={m['zone_d']:4.1f}% E={m['zone_e']:4.1f}% (C+D+E={m['zone_cde']:4.1f}%) "
                f"| MAE(<7)={m['mae_norm_lt7']:.3f} MAE(>=7)={m['mae_hyper_ge7']:.3f}"
            )

    payload = {
        'ablations': {
            'ood_vitaldb_to_IPS': ood_ips_rows,
            'ood_vitaldb_to_MUST': ood_must_rows,
            'lspo_IPS_5x5': lspo_ips_rows,
            'lspo_MUST_5x5': lspo_must_rows,
        },
        'clinical_safety': safety_summary,
        'latency': latency,
        'elapsed_sec': round(time.perf_counter() - t0, 1),
    }
    out_p = Path(args.save_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, default=str))
    print(f'\nSaved final ablation, clinical safety, and latency JSON to {out_p} in {payload["elapsed_sec"]}s')


if __name__ == '__main__':
    main()
