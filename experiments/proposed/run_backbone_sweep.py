"""Overnight Backbone-Agnostic PhysioResGate v3 Regression Sweep & Few-Shot Calibration.

Evaluates PhysioResGate v3 across ALL cached foundation backbones (single encoders
and '+'-joined dual combinations) directly from ``experiments/ts_encoders/cache/<enc>_<ds>.npz``
without requiring ``papagei_chunks_*.npz``:

  Part A — Full 6-Direction Cross-Device OOD Matrix (5 seeds) vs CatBoost & 3 Offline UDA
           (Target Z-score, CORAL, Target Quantile) + RMS-Z shift diagnostics
  Part B — Within-Dataset 5x5 LSPO (VitalDB MAE/RMSE, IPS MAE, MUST MAE)
           with automatic backward transfer compatibility gate
  Part C — Few-Shot Target Intercept Calibration (K in {0, 1, 2, 3, 5, 10}, 50 draws)
           on IPS -> MUST (plus VitalDB -> IPS & VitalDB -> MUST)

Examples (run from code/):
  python experiments/proposed/run_backbone_sweep.py
  python experiments/proposed/run_backbone_sweep.py --backbones chronos2,chronos3,mantisv2,pulseppg,anyppg,pulseppg+moment
  python experiments/proposed/run_backbone_sweep.py --skip-vitaldb-lspo   # faster (~15 min)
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
_TS_DIR = _REPO_ROOT / 'experiments' / 'ts_encoders'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR), str(_TS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import data_loader  # noqa: E402
import evaluation  # noqa: E402
from config import (  # noqa: E402
    ATTACH_DEMO_KEYS,
    DEFAULT_SEEDS,
    DEFAULT_VITALDB_PPG_SECONDS,
    resolve_config_dataset,
)
from experiments.proposed.resgate import _iter_inner_splits  # noqa: E402
from experiments.proposed.resgate_v3 import PhysioResGateV3, SourceFoundationPrior  # noqa: E402
from experiments.proposed.run_ood_matrix_and_uda import (  # noqa: E402
    _uda_coral,
    _uda_target_quantile,
    _uda_target_zscore,
    _wilcoxon_p,
)
from experiments.proposed.run_p0_adapt import _impute_and_scale, _make_cb  # noqa: E402
from experiments.proposed.residual_adapt import compute_unsupervised_sqi_pooled_embs  # noqa: E402

CACHE_DIR = _TS_DIR / 'cache'
DATASETS = ('vitaldb', 'IPS', 'MUST')
OOD_PAIRS = (
    ('vitaldb', 'IPS'),
    ('vitaldb', 'MUST'),
    ('IPS', 'vitaldb'),
    ('IPS', 'MUST'),
    ('MUST', 'IPS'),
    ('MUST', 'vitaldb'),
)
DEFAULT_BACKBONES = (
    # Single backbones across all 4 families
    'papagei',
    'pulseppg',
    'anyppg',
    'moment',
    'mantis',
    'mantisv2',
    'chronos2',
    'chronos3',
    'timesfm3',
    'timestral',
    # High-value Dual combinations (including 0% VitalDB-overlap pairs)
    'pulseppg+moment',
    'pulseppg+chronos3',
    'pulseppg+mantisv2',
    'chronos3+moment',
    'anyppg+moment',
    'papagei+moment',
)


def _single_cache_path(name: str, ds: str) -> Path:
    return CACHE_DIR / f'{name}_{ds}.npz'


def _has_backbone_caches(backbone: str) -> bool:
    parts = [p.strip() for p in backbone.split('+') if p.strip()]
    for part in parts:
        for ds in DATASETS:
            if part == 'papagei' and (CACHE_DIR / f'papagei_chunks_{ds}.npz').is_file():
                continue
            if not _single_cache_path(part, ds).is_file():
                return False
    return True


def _load_single_embs(part: str, ds: str) -> tuple[np.ndarray, dict]:
    if part == 'papagei':
        chunk_p = CACHE_DIR / f'papagei_chunks_{ds}.npz'
        if chunk_p.is_file():
            z = np.load(chunk_p, allow_pickle=False)
            embs = compute_unsupervised_sqi_pooled_embs(z['chunk_embs'], z['chunk_sqi'], z['chunk_mask'])
            meta = json.loads(str(z['meta_json'].item()))
            return embs.astype(np.float64), meta
    p = _single_cache_path(part, ds)
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z['meta_json'].item()))
    return np.asarray(z['embeddings'], dtype=np.float64), meta


def _load_base_dataset(ds: str, ref_npz: Path) -> dict:
    """Load HC features, demographics, targets, and subject groups aligned 1-to-1 with caches."""
    common.enable_numpy_pickle_compat()
    z = np.load(ref_npz, allow_pickle=False)
    meta = json.loads(str(z['meta_json'].item()))
    demos = np.asarray(z['demographics'], dtype=np.float64)
    targets = np.asarray(z['targets'], dtype=np.float64)
    groups = np.asarray(z['groups'], dtype=str)
    demo_names = list(meta.get('demo_names') or [f'demo_{i}' for i in range(demos.shape[1])])
    if demos.ndim == 2 and demos.shape[1] != len(demo_names):
        if demos.shape[1] == len(ATTACH_DEMO_KEYS) and all(k in ATTACH_DEMO_KEYS for k in demo_names):
            idx = [list(ATTACH_DEMO_KEYS).index(k) for k in demo_names]
            demos = demos[:, idx]
        else:
            demo_names = [f'demo_{i}' for i in range(demos.shape[1])]

    ppg_seconds = DEFAULT_VITALDB_PPG_SECONDS if ds == 'vitaldb' else None
    raw_ds = data_loader.load_dataset(ds, window_seconds=0.0, ppg_seconds=ppg_seconds, refresh_cache=False)
    X_hc_all, y_hc, _, hc_groups = data_loader.split(raw_ds, return_groups=True)
    assert len(X_hc_all) == len(targets), f'Row mismatch for {ds}: {len(X_hc_all)} vs {len(targets)}'
    assert np.allclose(y_hc.to_numpy(float), targets, atol=1e-3), f'Target mismatch for {ds}'
    if hc_groups is not None:
        assert np.array_equal(np.asarray(hc_groups, dtype=str), groups), f'Group mismatch for {ds}'

    demo_set = {'sex', 'age', 'height', 'weight', 'bmi'}
    hc_cols = [c for c in X_hc_all.columns if c not in demo_set]
    hc_df = X_hc_all[hc_cols].reset_index(drop=True)
    valid = np.isfinite(targets)

    return {
        'dataset': ds,
        'valid_mask': valid,
        'demos': demos[valid],
        'demo_names': demo_names,
        'hc_df': hc_df.loc[valid].reset_index(drop=True),
        'hc_cols': hc_cols,
        'y': targets[valid],
        'groups': groups[valid],
    }


def _load_backbone_for_ds(backbone: str, ds: str, valid_mask: np.ndarray) -> np.ndarray:
    parts = [p.strip() for p in backbone.split('+') if p.strip()]
    mats = []
    for part in parts:
        emb, _ = _load_single_embs(part, ds)
        assert len(emb) == len(valid_mask), f'Row mismatch for {part}/{ds}: {len(emb)} vs {len(valid_mask)}'
        mats.append(emb[valid_mask])
    return np.hstack(mats) if len(mats) > 1 else mats[0]


def _shared_pair_inputs(src: dict, tgt: dict):
    shared_demo = [c for c in src['demo_names'] if c in tgt['demo_names']]
    shared_hc = [c for c in src['hc_cols'] if c in tgt['hc_cols']]
    d_src_idx = [src['demo_names'].index(c) for c in shared_demo]
    d_tgt_idx = [tgt['demo_names'].index(c) for c in shared_demo]
    D_tr = src['demos'][:, d_src_idx]
    D_te = tgt['demos'][:, d_tgt_idx]
    H_tr = src['hc_df'][shared_hc].to_numpy(float)
    H_te = tgt['hc_df'][shared_hc].to_numpy(float)
    return D_tr, D_te, H_tr, H_te, shared_hc, shared_demo


def _compute_ood_baselines(bundles: dict[str, dict], seeds: tuple[int, ...], loss: str) -> dict:
    """Compute CatBoost, Demo-only, and 3 offline UDA baselines once across all 6 OOD pairs."""
    out = {}
    for s, t in OOD_PAIRS:
        src, tgt = bundles[s], bundles[t]
        D_tr, D_te, H_tr, H_te, _, _ = _shared_pair_inputs(src, tgt)
        y_tr, y_te = src['y'], tgt['y']

        _, Hz = _impute_and_scale(H_tr, H_te)
        hc_shift = round(float(np.median(np.sqrt(np.mean(Hz ** 2, axis=1)))), 2)

        D_tr_sc, D_te_sc = _impute_and_scale(D_tr, D_te)
        H_tr_sc, H_te_sc = _impute_and_scale(H_tr, H_te)
        H_tr_zs, H_te_zs = _uda_target_zscore(H_tr, H_te)
        H_tr_co, H_te_co = _uda_coral(H_tr, H_te, reg=0.1)
        H_tr_qt, H_te_qt = _uda_target_quantile(H_tr, H_te)

        preds = {'mean_baseline': np.full(len(y_te), float(np.mean(y_tr)))}
        variants = [
            ('demo_only', D_tr_sc, D_te_sc, dict(depth=3, iterations=300)),
            ('catboost_base', np.hstack([H_tr_sc, D_tr_sc]), np.hstack([H_te_sc, D_te_sc]), {}),
            ('uda_target_zscore', np.hstack([H_tr_zs, D_tr_sc]), np.hstack([H_te_zs, D_te_sc]), {}),
            ('uda_coral', np.hstack([H_tr_co, D_tr_sc]), np.hstack([H_te_co, D_te_sc]), {}),
            ('uda_target_quantile', np.hstack([H_tr_qt, D_tr_sc]), np.hstack([H_te_qt, D_te_sc]), {}),
        ]
        for name, Xtr_m, Xte_m, kw in variants:
            sp = []
            for seed in seeds:
                cb = _make_cb(s, loss, seed, **kw).fit(Xtr_m, y_tr)
                sp.append(cb.predict(Xte_m))
            preds[name] = np.mean(np.column_stack(sp), axis=1)

        metrics = {name: evaluation.evaluate_regression(y_te, yp) for name, yp in preds.items()}
        out[f'{s}_to_{t}'] = {
            'hc_rmsz_med': hc_shift,
            'preds': preds,
            'metrics': metrics,
        }
    return out


def _eval_fewshot_intercept(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    ks: tuple[int, ...] = (0, 1, 2, 3, 5, 10),
    n_trials: int = 50,
    seed: int = 42,
) -> dict[str, dict]:
    """Subject-disjoint few-shot median log-intercept calibration on target domain."""
    rng = np.random.default_rng(seed)
    z_true = np.log(np.maximum(y_true, 1.0))
    z_pred = np.log(np.maximum(y_pred, 1.0))
    uniq_g = np.unique(groups)
    n_g = len(uniq_g)

    res = {}
    for k in ks:
        if k == 0:
            ev = evaluation.evaluate_regression(y_true, y_pred)
            res['0'] = {'mae': ev['mae'], 'mae_std': 0.0, 'rmse': ev['rmse'], 'r2': ev['r2'], 'zone_a': ev['zone_a']}
            continue
        if k >= n_g - 2:
            continue
        maes, rmses, r2s, zas = [], [], [], []
        for _ in range(n_trials):
            cal_g = rng.choice(uniq_g, size=k, replace=False)
            cal_mask = np.isin(groups, cal_g)
            eval_mask = ~cal_mask
            delta = float(np.median(z_true[cal_mask] - z_pred[cal_mask]))
            y_cal = np.exp(z_pred[eval_mask] + delta)
            ev = evaluation.evaluate_regression(y_true[eval_mask], y_cal)
            maes.append(ev['mae'])
            rmses.append(ev['rmse'])
            r2s.append(ev['r2'])
            zas.append(ev['zone_a'])
        res[str(k)] = {
            'mae': float(np.mean(maes)),
            'mae_std': float(np.std(maes, ddof=1)),
            'rmse': float(np.mean(rmses)),
            'r2': float(np.mean(r2s)),
            'zone_a': float(np.mean(zas)),
        }
    return res


def _run_lspo_for_backbone(
    tgt: dict,
    E_all: np.ndarray,
    *,
    loss: str,
    seeds: tuple[int, ...],
    source_prior_lin: Optional[SourceFoundationPrior],
    source_prior_log: Optional[SourceFoundationPrior],
    cb_oof_ref: Optional[np.ndarray],
) -> dict:
    ds = tgt['dataset']
    n = len(tgt['y'])
    groups = tgt['groups']
    use_g = groups if len(np.unique(groups)) < n else None
    D_all = tgt['demos']
    H_all = tgt['hc_df'].to_numpy(float)
    y_all = tgt['y']
    use_trf = source_prior_lin is not None and source_prior_log is not None

    out = {}
    for tspace in ('linear', 'log'):
        key = f'v3_{tspace}'
        sp_obj = (source_prior_log if tspace == 'log' else source_prior_lin) if use_trf else None
        fold_metrics, oof_all, diags = [], [], []
        for seed in seeds:
            oof_s = np.zeros(n)
            for tr, va in _iter_inner_splits(n, 5, seed, use_g):
                g_tr = groups[tr] if use_g is not None else None
                m = PhysioResGateV3(
                    dataset_name=ds,
                    loss=loss,
                    target_space=tspace,
                    use_hc=True,
                    use_fm=True,
                    use_ood_gate=True,
                    use_source_transfer=use_trf,
                    seed=seed,
                )
                m.fit(D=D_all[tr], X_hc=H_all[tr], E_fm=E_all[tr], y=y_all[tr], groups=g_tr, source_prior=sp_obj)
                comps = m.predict_components(D=D_all[va], X_hc=H_all[va], E_fm=E_all[va])
                oof_s[va] = comps['y_hat']
                fold_metrics.append(evaluation.evaluate_regression(y_all[va], comps['y_hat']))
                diags.append({'trf_on': float(m.transfer_active_), 'compat': float(m.src_compat_), 'id_w': float(m.id_weight_)})
            oof_all.append(oof_s)

        oof_mean = np.mean(np.column_stack(oof_all), axis=1)
        oe = evaluation.evaluate_regression(y_all, oof_mean)
        out[key] = {
            'mae': float(np.mean([m['mae'] for m in fold_metrics])),
            'mae_std': float(np.std([m['mae'] for m in fold_metrics], ddof=1)),
            'rmse': float(np.mean([m['rmse'] for m in fold_metrics])),
            'rmse_std': float(np.std([m['rmse'] for m in fold_metrics], ddof=1)),
            'r2': float(np.mean([m['r2'] for m in fold_metrics])),
            'r2_std': float(np.std([m['r2'] for m in fold_metrics], ddof=1)),
            'pearson_r': float(oe['pearson_r']),
            'zone_a': float(np.mean([m['zone_a'] for m in fold_metrics])),
            'mard': float(np.mean([m['mard'] for m in fold_metrics])),
            'p_vs_cb': _wilcoxon_p(y_all, oof_mean, cb_oof_ref) if cb_oof_ref is not None else 1.0,
            'diag': {k: round(float(np.mean([d[k] for d in diags])), 3) for k in diags[0]},
        }
    return out


def _compute_lspo_catboost_ref(tgt: dict, *, loss: str, seeds: tuple[int, ...]) -> tuple[dict, np.ndarray]:
    ds = tgt['dataset']
    n = len(tgt['y'])
    groups = tgt['groups']
    use_g = groups if len(np.unique(groups)) < n else None
    D_all = tgt['demos']
    H_all = tgt['hc_df'].to_numpy(float)
    y_all = tgt['y']
    dummy_e = np.zeros((n, 2), dtype=np.float64)

    fold_metrics, oof_all = [], []
    for seed in seeds:
        oof_s = np.zeros(n)
        for tr, va in _iter_inner_splits(n, 5, seed, use_g):
            g_tr = groups[tr] if use_g is not None else None
            m = PhysioResGateV3(
                dataset_name=ds,
                loss=loss,
                target_space='linear',
                use_hc=True,
                use_fm=False,
                use_ood_gate=False,
                use_source_transfer=False,
                seed=seed,
            )
            m.fit(D=D_all[tr], X_hc=H_all[tr], E_fm=dummy_e[tr], y=y_all[tr], groups=g_tr)
            yp = m.predict_components(D=D_all[va], X_hc=H_all[va], E_fm=dummy_e[va])['y_hat']
            oof_s[va] = yp
            fold_metrics.append(evaluation.evaluate_regression(y_all[va], yp))
        oof_all.append(oof_s)

    oof_mean = np.mean(np.column_stack(oof_all), axis=1)
    oe = evaluation.evaluate_regression(y_all, oof_mean)
    stats = {
        'mae': float(np.mean([m['mae'] for m in fold_metrics])),
        'mae_std': float(np.std([m['mae'] for m in fold_metrics], ddof=1)),
        'rmse': float(np.mean([m['rmse'] for m in fold_metrics])),
        'rmse_std': float(np.std([m['rmse'] for m in fold_metrics], ddof=1)),
        'r2': float(np.mean([m['r2'] for m in fold_metrics])),
        'r2_std': float(np.std([m['r2'] for m in fold_metrics], ddof=1)),
        'pearson_r': float(oe['pearson_r']),
        'zone_a': float(np.mean([m['zone_a'] for m in fold_metrics])),
        'mard': float(np.mean([m['mard'] for m in fold_metrics])),
    }
    return stats, oof_mean


def main() -> None:
    p = argparse.ArgumentParser(description='Backbone-agnostic PhysioResGate v3 regression sweep.')
    p.add_argument(
        '--backbones',
        default=','.join(DEFAULT_BACKBONES),
        help='Comma-separated backbones (supports "+" for dual concat); missing caches are auto-skipped.',
    )
    p.add_argument('--seeds', default=None)
    p.add_argument('--skip-lspo', action='store_true', default=False, help='Skip all 5x5 LSPO runs')
    p.add_argument('--skip-vitaldb-lspo', action='store_true', default=False, help='Skip VitalDB 5x5 LSPO only')
    p.add_argument('--save-json', default='results/overnight_backbone_sweep.json')
    args = p.parse_args()

    t0 = time.perf_counter()
    seeds = tuple(common.parse_seeds(args.seeds) or DEFAULT_SEEDS)
    requested = [b.strip() for b in args.backbones.split(',') if b.strip()]
    available = [b for b in requested if _has_backbone_caches(b)]
    skipped = [b for b in requested if b not in available]
    if skipped:
        print(f'Skipping backbones with incomplete caches: {skipped}')
    if not available:
        raise SystemExit('No backbones have complete {vitaldb, IPS, MUST} caches in experiments/ts_encoders/cache/.')
    print(f'Evaluating {len(available)} backbone(s): {available}')

    # Pick first available single-encoder npz to align demographics/targets/groups
    first_part = available[0].split('+')[0].strip()
    bundles = {}
    for ds in DATASETS:
        ref_p = _single_cache_path(first_part, ds)
        if not ref_p.is_file() and first_part == 'papagei':
            ref_p = CACHE_DIR / f'papagei_chunks_{ds}.npz'
        bundles[ds] = _load_base_dataset(ds, ref_p)

    # 1. Compute OOD baselines once (CatBoost, Demo-only, 3 offline UDA)
    print('\n>>> [Phase 1/3] Computing 6-direction OOD baselines (CatBoost + 3 offline UDA)...', flush=True)
    ood_base = _compute_ood_baselines(bundles, seeds=seeds, loss='mae')

    # Few-shot calibration baselines on IPS->MUST, VDB->IPS, VDB->MUST
    fewshot_pairs = (('IPS', 'MUST'), ('vitaldb', 'IPS'), ('vitaldb', 'MUST'))
    fewshot_results: dict[str, dict] = {f'{s}_to_{t}': {} for s, t in fewshot_pairs}
    for s, t in fewshot_pairs:
        pk = f'{s}_to_{t}'
        y_te, g_te = bundles[t]['y'], bundles[t]['groups']
        for bname in ('catboost_base', 'demo_only', 'uda_coral'):
            fewshot_results[pk][bname] = _eval_fewshot_intercept(y_te, ood_base[pk]['preds'][bname], g_te)

    # 2. Compute LSPO CatBoost references once
    lspo_refs: dict[str, dict] = {}
    lspo_cb_oofs: dict[str, np.ndarray] = {}
    if not args.skip_lspo:
        print('\n>>> [Phase 2/3] Computing in-domain 5x5 LSPO CatBoost references...', flush=True)
        lspo_jobs = [('IPS', 'mae'), ('MUST', 'mae')]
        if not args.skip_vitaldb_lspo:
            lspo_jobs.extend([('vitaldb', 'mae'), ('vitaldb', 'rmse')])
        for ds, loss_name in lspo_jobs:
            k = f'{ds}_{loss_name}'
            st, oof = _compute_lspo_catboost_ref(bundles[ds], loss=loss_name, seeds=seeds)
            lspo_refs[k] = st
            lspo_cb_oofs[k] = oof
            print(f'  CatBoost ref {k:13s}: MAE={st["mae"]:.4f} RMSE={st["rmse"]:.4f} R2={st["r2"]:+.4f} ZA={100*st["zone_a"]:.1f}%', flush=True)

    # 3. Sweep every backbone through PhysioResGate v3
    print('\n>>> [Phase 3/3] Sweeping PhysioResGate v3 across all backbones...', flush=True)
    backbone_results: dict[str, dict] = {}

    for bb in available:
        tb = time.perf_counter()
        embs = {ds: _load_backbone_for_ds(bb, ds, bundles[ds]['valid_mask']) for ds in DATASETS}
        dim = int(embs['vitaldb'].shape[1])
        print(f'\n==================== Backbone: {bb} (dim={dim}) ====================', flush=True)

        ood_bb = {}
        for s, t in OOD_PAIRS:
            pk = f'{s}_to_{t}'
            src, tgt = bundles[s], bundles[t]
            D_tr, D_te, H_tr, H_te, _, _ = _shared_pair_inputs(src, tgt)
            y_tr, y_te = src['y'], tgt['y']
            g_tr = src['groups'] if len(np.unique(src['groups'])) < len(y_tr) else None
            E_tr, E_te = embs[s], embs[t]

            _, Ez = _impute_and_scale(E_tr, E_te)
            fm_shift = round(float(np.median(np.sqrt(np.mean(Ez ** 2, axis=1)))), 2)

            pair_out = {'fm_rmsz_med': fm_shift, 'hc_rmsz_med': ood_base[pk]['hc_rmsz_med']}
            cb_pred = ood_base[pk]['preds']['catboost_base']
            cor_pred = ood_base[pk]['preds']['uda_coral']

            for tspace in ('linear', 'log'):
                sp, d_list = [], []
                for seed in seeds:
                    m = PhysioResGateV3(
                        dataset_name=s,
                        loss='mae',
                        target_space=tspace,
                        use_hc=True,
                        use_fm=True,
                        use_ood_gate=True,
                        use_source_transfer=False,
                        seed=seed,
                    )
                    m.fit(D=D_tr, X_hc=H_tr, E_fm=E_tr, y=y_tr, groups=g_tr)
                    c = m.predict_components(D=D_te, X_hc=H_te, E_fm=E_te)
                    sp.append(c['y_hat'])
                    d_list.append({
                        'g_hc': float(np.median(c['g_hc'])),
                        'g_fm': float(np.median(c['g_fm'])),
                        'g_surv': float(np.median(c['g_surv'])),
                    })
                yp = np.mean(np.column_stack(sp), axis=1)
                ev = evaluation.evaluate_regression(y_te, yp)
                pair_out[f'v3_{tspace}'] = {
                    'metrics': ev,
                    'p_vs_cb': _wilcoxon_p(y_te, yp, cb_pred),
                    'p_vs_coral': _wilcoxon_p(y_te, yp, cor_pred),
                    'diag': {k: round(float(np.mean([d[k] for d in d_list])), 3) for k in d_list[0]},
                }
                if pk in fewshot_results and tspace == 'log':
                    fewshot_results[pk][f'v3_{bb}_log'] = _eval_fewshot_intercept(y_te, yp, tgt['groups'])
            ood_bb[pk] = pair_out

        # Macro-average across all 6 OOD directions
        macro = {}
        for tspace in ('linear', 'log'):
            k = f'v3_{tspace}'
            maes = [ood_bb[f'{s}_to_{t}'][k]['metrics']['mae'] for s, t in OOD_PAIRS]
            rmses = [ood_bb[f'{s}_to_{t}'][k]['metrics']['rmse'] for s, t in OOD_PAIRS]
            zas = [ood_bb[f'{s}_to_{t}'][k]['metrics']['zone_a'] for s, t in OOD_PAIRS]
            mards = [ood_bb[f'{s}_to_{t}'][k]['metrics']['mard'] for s, t in OOD_PAIRS]
            wins_mae = sum(
                1 for s, t in OOD_PAIRS
                if ood_bb[f'{s}_to_{t}'][k]['metrics']['mae'] < ood_base[f'{s}_to_{t}']['metrics']['catboost_base']['mae']
            )
            wins_za = sum(
                1 for s, t in OOD_PAIRS
                if ood_bb[f'{s}_to_{t}'][k]['metrics']['zone_a'] >= ood_base[f'{s}_to_{t}']['metrics']['catboost_base']['zone_a']
            )
            macro[k] = {
                'mae_6pair': float(np.mean(maes)),
                'rmse_6pair': float(np.mean(rmses)),
                'zone_a_6pair': float(np.mean(zas)),
                'mard_6pair': float(np.mean(mards)),
                'wins_mae_vs_cb': int(wins_mae),
                'wins_za_vs_cb': int(wins_za),
            }

        # Within-dataset 5x5 LSPO
        lspo_bb = {}
        if not args.skip_lspo:
            vdb = bundles['vitaldb']
            cb_fac = lambda depth=3, iterations=300, seed=42: _make_cb(
                'vitaldb', 'mae', seed, depth=depth, iterations=iterations
            )
            sp_lin = SourceFoundationPrior(loss='mae', target_space='linear', seed=42).fit(
                E_src=embs['vitaldb'], D_src=vdb['demos'], y_src=vdb['y'], groups_src=vdb['groups'], cb_factory=cb_fac
            )
            sp_log = SourceFoundationPrior(loss='mae', target_space='log', seed=42).fit(
                E_src=embs['vitaldb'], D_src=vdb['demos'], y_src=vdb['y'], groups_src=vdb['groups'], cb_factory=cb_fac
            )
            lspo_bb['IPS_mae'] = _run_lspo_for_backbone(
                bundles['IPS'], embs['IPS'], loss='mae', seeds=seeds,
                source_prior_lin=sp_lin, source_prior_log=sp_log, cb_oof_ref=lspo_cb_oofs.get('IPS_mae'),
            )
            lspo_bb['MUST_mae'] = _run_lspo_for_backbone(
                bundles['MUST'], embs['MUST'], loss='mae', seeds=seeds,
                source_prior_lin=sp_lin, source_prior_log=sp_log, cb_oof_ref=lspo_cb_oofs.get('MUST_mae'),
            )
            if not args.skip_vitaldb_lspo:
                lspo_bb['vitaldb_mae'] = _run_lspo_for_backbone(
                    bundles['vitaldb'], embs['vitaldb'], loss='mae', seeds=seeds,
                    source_prior_lin=None, source_prior_log=None, cb_oof_ref=lspo_cb_oofs.get('vitaldb_mae'),
                )
                lspo_bb['vitaldb_rmse'] = _run_lspo_for_backbone(
                    bundles['vitaldb'], embs['vitaldb'], loss='rmse', seeds=seeds,
                    source_prior_lin=None, source_prior_log=None, cb_oof_ref=lspo_cb_oofs.get('vitaldb_rmse'),
                )

        backbone_results[bb] = {
            'dim': dim,
            'v2IPS_fm_shift': ood_bb['vitaldb_to_IPS']['fm_rmsz_med'],
            'v2MUST_fm_shift': ood_bb['vitaldb_to_MUST']['fm_rmsz_med'],
            'macro_6pair': macro,
            'ood': ood_bb,
            'lspo': lspo_bb,
            'elapsed_s': round(time.perf_counter() - tb, 1),
        }
        v_ips = ood_bb['vitaldb_to_IPS']['v3_log']['metrics']
        v_must = ood_bb['vitaldb_to_MUST']['v3_log']['metrics']
        print(
            f'  Done {bb} in {time.perf_counter() - tb:.1f}s | '
            f'FM shift V->IPS={ood_bb["vitaldb_to_IPS"]["fm_rmsz_med"]}x, V->MUST={ood_bb["vitaldb_to_MUST"]["fm_rmsz_med"]}x | '
            f'6-Pair Log: MAE={macro["v3_log"]["mae_6pair"]:.4f} RMSE={macro["v3_log"]["rmse_6pair"]:.4f} '
            f'ZA={100*macro["v3_log"]["zone_a_6pair"]:.2f}% ({macro["v3_log"]["wins_mae_vs_cb"]}/6 MAE) | '
            f'V->IPS={v_ips["mae"]:.4f}/{100*v_ips["zone_a"]:.1f}% | '
            f'V->MUST={v_must["mae"]:.4f}/{100*v_must["zone_a"]:.1f}%',
            flush=True,
        )

    # Print unified summary table
    print('\n' + '=' * 125)
    print('OVERNIGHT BACKBONE-AGNOSTIC PHYSIORESGATE V3 SUMMARY (6-PAIR OOD + SHIFT DIAGNOSTICS)')
    print('=' * 125)
    hdr = (
        f'{"Model":26s} | {"V->IPS Shift":>12s} | {"6-Pair MAE":>10s} | {"6-Pair RMSE":>11s} | '
        f'{"6-Pair ZA":>9s} | {"Wins":>5s} | {"V->IPS (MAE/ZA)":>16s} | {"V->MUST (MAE/ZA)":>16s}'
    )
    print(hdr)
    print('-' * len(hdr))
    for bname, label in (
        ('catboost_base', 'CatBoost (Online)'),
        ('demo_only', 'Demo-only (Online)'),
        ('uda_target_zscore', 'UDA Target Z-score'),
        ('uda_coral', 'UDA CORAL (Offline)'),
        ('uda_target_quantile', 'UDA Quantile (Offline)'),
    ):
        maes = [ood_base[f'{s}_to_{t}']['metrics'][bname]['mae'] for s, t in OOD_PAIRS]
        rmses = [ood_base[f'{s}_to_{t}']['metrics'][bname]['rmse'] for s, t in OOD_PAIRS]
        zas = [ood_base[f'{s}_to_{t}']['metrics'][bname]['zone_a'] for s, t in OOD_PAIRS]
        vi = ood_base['vitaldb_to_IPS']['metrics'][bname]
        vm = ood_base['vitaldb_to_MUST']['metrics'][bname]
        hc_s = ood_base['vitaldb_to_IPS']['hc_rmsz_med']
        print(
            f'{label:26s} | {f"{hc_s:.1f}x":>12s} | {np.mean(maes):10.4f} | {np.mean(rmses):11.4f} | '
            f'{100*np.mean(zas):8.2f}% | {"—":>5s} | '
            f'{vi["mae"]:6.4f} / {100*vi["zone_a"]:5.1f}% | {vm["mae"]:6.4f} / {100*vm["zone_a"]:5.1f}%'
        )
    print('-' * len(hdr))
    for bb in available:
        r = backbone_results[bb]
        for tspace in ('log', 'linear'):
            m6 = r['macro_6pair'][f'v3_{tspace}']
            vi = r['ood']['vitaldb_to_IPS'][f'v3_{tspace}']['metrics']
            vm = r['ood']['vitaldb_to_MUST'][f'v3_{tspace}']['metrics']
            label = f'v3[{bb}] ({tspace})'
            shift_str = f'{r["v2IPS_fm_shift"]:.2f}x'
            wins_str = f'{m6["wins_mae_vs_cb"]}/6'
            print(
                f'{label:26s} | {shift_str:>12s} | {m6["mae_6pair"]:10.4f} | {m6["rmse_6pair"]:11.4f} | '
                f'{100*m6["zone_a_6pair"]:8.2f}% | {wins_str:>5s} | '
                f'{vi["mae"]:6.4f} / {100*vi["zone_a"]:5.1f}% | {vm["mae"]:6.4f} / {100*vm["zone_a"]:5.1f}%'
            )

    print('\n==================== FEW-SHOT INTERCEPT CALIBRATION: IPS -> MUST ====================')
    for mname, kdict in fewshot_results['IPS_to_MUST'].items():
        parts = [f'K={k}:{v["mae"]:.3f}/{100*v["zone_a"]:.0f}%' for k, v in kdict.items()]
        print(f'  {mname:28s} | ' + '  '.join(parts))

    # Strip raw prediction arrays before JSON serialization
    ood_base_clean = {
        pk: {'hc_rmsz_med': v['hc_rmsz_med'], 'metrics': v['metrics']}
        for pk, v in ood_base.items()
    }
    payload = {
        'config': {
            'backbones': available,
            'skipped': skipped,
            'seeds': list(seeds),
            'skip_lspo': bool(args.skip_lspo),
            'skip_vitaldb_lspo': bool(args.skip_vitaldb_lspo),
        },
        'ood_baselines': ood_base_clean,
        'lspo_catboost_refs': lspo_refs,
        'backbones': backbone_results,
        'fewshot_calibration': fewshot_results,
        'total_elapsed_s': round(time.perf_counter() - t0, 1),
    }
    out_p = Path(args.save_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, default=str))
    print(f'\nSaved full overnight sweep to {out_p} in {time.perf_counter() - t0:.1f}s')


if __name__ == '__main__':
    main()
