"""P0 Benchmark: SQI-Attention Multi-Chunk Pooling & Frozen-Stem Top-2-Block L2-SP Fine-Tuning.

Evaluates 4 progressive PPG waveform representations on identical subject-wise CV folds
and cross-dataset OOD splits:
  1. mean_ridge     : Equal-weight mean pooling + frozen PaPaGei-S + L1-centered Ridge
  2. sqi_ridge      : Unsupervised physiological SQI-weighted pooling + frozen PaPaGei-S + Ridge
  3. attn_adapter   : Scheme 1 — Learned SQI-Attention pooling + residual adapter (frozen chunks)
  4. top2_l2sp_attn : Scheme 2 — Frozen stem (0-15) + L2-SP fine-tuned blocks 16-17 + SQI-Attention

For every method, reports:
  - Raw/Residual PPG branch (y_demo + beta_fm * r_fm)
  - Full PhysioResGate fusion with CatBoost(HC+Demo) + unsupervised OOD confidence gate (q99)
  - Side-by-side comparison against Demo-only and CatBoost(HC+Demo) baseline.

Examples (run from code/):
  python experiments/proposed/run_p0_adapt.py --dataset vitaldb --loss rmse --device mps \
      --save-json results/p0_lspo_vitaldb_rmse_s42.json
  python experiments/proposed/run_p0_adapt.py --dataset vitaldb --ood-target IPS --loss mae --device mps \
      --save-json results/p0_ood_vitaldb_to_IPS_mae.json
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
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
    import torch  # noqa: F401

import numpy as np
import pandas as pd
from scipy.optimize import minimize

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
_TS_DIR = _REPO_ROOT / 'experiments' / 'ts_encoders'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR), str(_TS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import data_loader  # noqa: E402
import evaluation  # noqa: E402
import train_catboost  # noqa: E402
import utils  # noqa: E402
from config import DEFAULT_VITALDB_PPG_SECONDS, catboost_kwargs, resolve_config_dataset  # noqa: E402
from experiments.proposed.resgate import (  # noqa: E402
    _FastEighRidgeCV,
    _OODConfidenceGate,
    _iter_inner_splits,
)
from experiments.proposed.residual_adapt import (  # noqa: E402
    ChunkPPGResidualExpert,
    compute_unsupervised_sqi_pooled_embs,
)

CACHE_DIR = _TS_DIR / 'cache'
ALL_METHODS = ('mean_ridge', 'sqi_ridge', 'attn_adapter', 'top2_l2sp_attn')


def _load_bundle(dataset: str) -> dict:
    common.enable_numpy_pickle_compat()
    ds = resolve_config_dataset(dataset)
    cache_path = CACHE_DIR / f'papagei_chunks_{ds}.npz'
    if not cache_path.is_file():
        raise SystemExit(
            f'Missing chunk cache {cache_path}. Run:\n'
            f'  python experiments/proposed/extract_chunk_cache.py --dataset {dataset} --device mps'
        )
    npz = np.load(cache_path, allow_pickle=False)
    meta = json.loads(str(npz['meta_json'].item()))

    h15 = npz['h15']                  # (N, K, 256, 5) float16
    chunk_embs = npz['chunk_embs']    # (N, K, 512) float16
    chunk_aux = npz['chunk_aux']      # (N, K, 2) float32
    chunk_sqi = npz['chunk_sqi']      # (N, K, 4) float32
    chunk_mask = npz['chunk_mask']    # (N, K) bool
    demos = npz['demographics'].astype(np.float64)
    targets = npz['targets'].astype(np.float64)
    groups = np.asarray(npz['groups'], dtype=str)
    demo_names = list(meta['demo_names'])

    # Load exact 1-to-1 aligned handcrafted PPG features (excluding demographics).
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

    # Filter out any rows with missing target.
    valid = np.isfinite(targets)
    mean_embs = (
        (chunk_embs.astype(np.float64) * chunk_mask[:, :, None]).sum(axis=1)
        / np.maximum(chunk_mask.sum(axis=1, keepdims=True), 1.0)
    )
    sqi_embs = compute_unsupervised_sqi_pooled_embs(chunk_embs, chunk_sqi, chunk_mask)
    chunk_q = np.concatenate([chunk_aux, chunk_sqi], axis=-1).astype(np.float32)  # (N, K, 6)

    return {
        'dataset': ds,
        'h15': h15[valid],
        'chunk_embs': chunk_embs[valid],
        'chunk_q': chunk_q[valid],
        'chunk_mask': chunk_mask[valid],
        'mean_embs': mean_embs[valid],
        'sqi_embs': sqi_embs[valid],
        'demos': demos[valid],
        'demo_names': demo_names,
        'hc_df': hc_df.loc[valid].reset_index(drop=True),
        'hc_cols': hc_cols,
        'y': targets[valid],
        'groups': groups[valid],
    }


def _make_cb(dataset: str, loss: str, seed: int, *, depth: Optional[int] = None, iterations: Optional[int] = None):
    from catboost import CatBoostRegressor

    params = dict(train_catboost.load_params(dataset))
    if depth is not None:
        params['depth'] = depth
    if iterations is not None:
        params['iterations'] = iterations
    return CatBoostRegressor(
        loss_function='RMSE' if loss == 'rmse' else 'MAE',
        random_seed=seed,
        verbose=False,
        **params,
        **catboost_kwargs(),
    )


def _impute_and_scale(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_tr = np.where(np.isfinite(X_tr), X_tr, np.nan).astype(np.float64)
    X_te = np.where(np.isfinite(X_te), X_te, np.nan).astype(np.float64)
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr = np.where(np.isnan(X_tr), med, X_tr)
    X_te = np.where(np.isnan(X_te), med, X_te)
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def _fit_simplex(y_true: np.ndarray, cols: list[np.ndarray], loss: str, reg: float = 1e-4) -> np.ndarray:
    k = len(cols)
    M = np.column_stack(cols)

    def softmax(z):
        zc = z - np.max(z)
        e = np.exp(zc)
        return e / np.sum(e)

    def obj(pi):
        err = y_true - M @ pi
        base = float(np.mean(err ** 2)) if loss == 'rmse' else float(np.mean(np.abs(err)))
        return base + reg * float(np.sum(pi ** 2))

    cands = [np.full(k, 1.0 / k)]
    for i in range(k):
        e = np.full(k, 0.02 / max(k - 1, 1))
        e[i] = 0.98
        cands.append(e)
        for j in range(i + 1, k):
            for f in (0.25, 0.5, 0.75):
                p = np.zeros(k)
                p[i], p[j] = f, 1.0 - f
                cands.append(p)
    best_pi = min(cands, key=obj)
    best_v = obj(best_pi)
    for start in (best_pi, np.full(k, 1.0 / k)):
        res = minimize(
            lambda z: obj(softmax(z)),
            x0=np.log(np.maximum(start, 1e-4)),
            method='Nelder-Mead',
            options={'xatol': 1e-4, 'fatol': 1e-6, 'maxiter': 800},
        )
        p = softmax(res.x)
        v = obj(p)
        if v < best_v:
            best_v, best_pi = v, p
    best_pi = np.where(best_pi < 1e-3, 0.0, best_pi)
    s = float(np.sum(best_pi))
    return best_pi / s if s > 0 else np.full(k, 1.0 / k)


def _fit_predict_fm_method(
    method: str,
    *,
    tr_b: dict,
    te_b: dict,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    r_tr: np.ndarray,
    D_tr: np.ndarray,
    D_te: np.ndarray,
    loss: str,
    device: str,
    args: argparse.Namespace,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Train one FM residual expert strictly on tr_idx and predict residuals on te_idx."""
    if method == 'mean_ridge':
        E_tr, E_te = _impute_and_scale(tr_b['mean_embs'][tr_idx], te_b['mean_embs'][te_idx])
        m = _FastEighRidgeCV(loss=loss).fit(E_tr, r_tr)
        return m.predict(E_te), {'alpha': float(m.alpha_)}

    if method == 'sqi_ridge':
        E_tr, E_te = _impute_and_scale(tr_b['sqi_embs'][tr_idx], te_b['sqi_embs'][te_idx])
        m = _FastEighRidgeCV(loss=loss).fit(E_tr, r_tr)
        return m.predict(E_te), {'alpha': float(m.alpha_)}

    if method in ('attn_adapter', 'top2_l2sp_attn'):
        x_key = 'h15' if method == 'top2_l2sp_attn' else 'chunk_embs'
        eff_dev = 'cpu' if method == 'attn_adapter' else device
        g_tr = tr_b['groups'][tr_idx]
        if len(np.unique(g_tr)) == len(g_tr):
            g_tr = None
        exp = ChunkPPGResidualExpert(
            mode=method,
            loss=loss,
            use_demo_film=args.use_demo_film,
            hidden_dim=args.hidden_dim,
            n_heads=args.n_heads,
            dropout=args.dropout,
            lr_head=args.lr_head,
            lr_backbone=args.lr_backbone,
            weight_decay=args.weight_decay,
            l2sp_lambda=args.l2sp_lambda,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            patience=args.patience,
            device=eff_dev,
            seed=seed,
        )
        exp.fit(
            x_chunks=tr_b[x_key][tr_idx],
            chunk_q=tr_b['chunk_q'][tr_idx],
            chunk_mask=tr_b['chunk_mask'][tr_idx],
            y_target=r_tr,
            demo=D_tr,
            groups=g_tr,
        )
        pred, attn = exp.predict(
            x_chunks=te_b[x_key][te_idx],
            chunk_q=te_b['chunk_q'][te_idx],
            chunk_mask=te_b['chunk_mask'][te_idx],
            demo=D_te,
            return_attn=True,
        )
        attn_entropy = float(-np.mean(np.sum(attn * np.log(np.maximum(attn, 1e-8)), axis=1)))
        return pred, {'best_ep': int(exp.best_epoch_), 'attn_entropy': round(attn_entropy, 3)}

    raise ValueError(f'Unknown method: {method}')


def _run_one_split(
    *,
    tr_b: dict,
    te_b: dict,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    shared_demo: list[str],
    shared_hc: list[str],
    methods: list[str],
    loss: str,
    device: str,
    args: argparse.Namespace,
    seed: int,
) -> dict[str, dict]:
    """Run all methods + baselines on a single (train, test) split with zero leakage."""
    ds_tr = tr_b['dataset']
    y_tr = tr_b['y'][tr_idx]
    g_tr = tr_b['groups'][tr_idx]
    if len(np.unique(g_tr)) == len(g_tr):
        g_tr = None

    d_idx_tr = [tr_b['demo_names'].index(c) for c in shared_demo]
    d_idx_te = [te_b['demo_names'].index(c) for c in shared_demo]
    D_tr_raw = tr_b['demos'][tr_idx][:, d_idx_tr] if shared_demo else np.zeros((len(tr_idx), 0))
    D_te_raw = te_b['demos'][te_idx][:, d_idx_te] if shared_demo else np.zeros((len(te_idx), 0))
    D_tr, D_te = _impute_and_scale(D_tr_raw, D_te_raw) if shared_demo else (D_tr_raw, D_te_raw)

    H_tr_raw = tr_b['hc_df'].iloc[tr_idx][shared_hc].to_numpy(dtype=np.float64)
    H_te_raw = te_b['hc_df'].iloc[te_idx][shared_hc].to_numpy(dtype=np.float64)
    H_tr, H_te = _impute_and_scale(H_tr_raw, H_te_raw)

    # Frozen mean_embs for unsupervised OOD gate (invariant manifold, unaffected by fine-tuning!).
    E_gate_tr, E_gate_te = _impute_and_scale(tr_b['mean_embs'][tr_idx], te_b['mean_embs'][te_idx])
    gate_demo = _OODConfidenceGate(tau=args.gate_tau, quantile=args.gate_quantile).fit(D_tr) if shared_demo else None
    gate_hc = _OODConfidenceGate(tau=args.gate_tau, quantile=args.gate_quantile).fit(H_tr)
    gate_fm = _OODConfidenceGate(tau=args.gate_tau, quantile=args.gate_quantile).fit(E_gate_tr)

    g_demo_te = gate_demo.score(D_te) if gate_demo is not None else np.ones(len(te_idx))
    g_hc_te = gate_hc.score(H_te) * g_demo_te
    g_fm_te = gate_fm.score(E_gate_te) * g_demo_te

    mu0 = float(np.median(y_tr) if loss == 'mae' else np.mean(y_tr))
    n_tr = len(y_tr)
    inner_splits = list(_iter_inner_splits(n_tr, args.inner_splits, seed, g_tr))

    # Stage 1: Nested subject-aware OOF for const, demo, and CatBoost(HC+Demo).
    const_oof = np.zeros(n_tr)
    demo_oof = np.zeros(n_tr)
    hc_oof = np.zeros(n_tr)
    X_hcd_tr = np.hstack([H_tr, D_tr]) if shared_demo else H_tr
    X_hcd_te = np.hstack([H_te, D_te]) if shared_demo else H_te

    for itr, iva in inner_splits:
        const_oof[iva] = float(np.median(y_tr[itr]) if loss == 'mae' else np.mean(y_tr[itr]))
        if shared_demo:
            md = _make_cb(ds_tr, loss, seed, depth=3, iterations=300)
            md.fit(D_tr[itr], y_tr[itr])
            demo_oof[iva] = md.predict(D_tr[iva])
        else:
            demo_oof[iva] = const_oof[iva]
        mhc = _make_cb(ds_tr, loss, seed)
        mhc.fit(X_hcd_tr[itr], y_tr[itr])
        hc_oof[iva] = mhc.predict(X_hcd_tr[iva])

    # Full-fold Demo prior and CatBoost(HC+Demo) baseline.
    if shared_demo:
        demo_full = _make_cb(ds_tr, loss, seed, depth=3, iterations=300).fit(D_tr, y_tr)
        y_demo_te = demo_full.predict(D_te)
    else:
        y_demo_te = np.full(len(te_idx), mu0)

    hc_full = _make_cb(ds_tr, loss, seed).fit(X_hcd_tr, y_tr)
    y_hc_te = hc_full.predict(X_hcd_te)

    r_demo_oof = y_tr - demo_oof

    out: dict[str, dict] = {
        'demo_only': {'pred': y_demo_te, 'info': {}},
        'catboost_concat': {'pred': y_hc_te, 'info': {}},
    }

    for method in methods:
        # Inner-OOF residual predictions for beta_fm calibration & simplex fusion weights.
        r_fm_oof = np.zeros(n_tr)
        for fold_k, (itr, iva) in enumerate(inner_splits):
            r_va, _ = _fit_predict_fm_method(
                method,
                tr_b=tr_b,
                te_b=tr_b,
                tr_idx=tr_idx[itr],
                te_idx=tr_idx[iva],
                r_tr=r_demo_oof[itr],
                D_tr=D_tr[itr],
                D_te=D_tr[iva],
                loss=loss,
                device=device,
                args=args,
                seed=seed + 100 + fold_k,
            )
            r_fm_oof[iva] = r_va

        # Exact 1D inner-OOF residual scale calibration beta_fm in [0, 1.2].
        grid_b = np.linspace(0.0, 1.2, 49)
        if loss == 'rmse':
            b_scores = [float(np.mean((r_demo_oof - b * r_fm_oof) ** 2)) for b in grid_b]
        else:
            b_scores = [float(np.mean(np.abs(r_demo_oof - b * r_fm_oof))) for b in grid_b]
        beta_fm = float(grid_b[int(np.argmin(b_scores))])
        fm_oof = demo_oof + beta_fm * r_fm_oof

        # Fit full-fold FM residual expert.
        r_fm_te_raw, fm_info = _fit_predict_fm_method(
            method,
            tr_b=tr_b,
            te_b=te_b,
            tr_idx=tr_idx,
            te_idx=te_idx,
            r_tr=r_demo_oof,
            D_tr=D_tr,
            D_te=D_te,
            loss=loss,
            device=device,
            args=args,
            seed=seed,
        )
        y_fm_te = y_demo_te + beta_fm * r_fm_te_raw

        # Simplex weights strictly on inner-OOF predictions.
        pi = _fit_simplex(y_tr, [const_oof, demo_oof, hc_oof, fm_oof], loss=loss, reg=1e-4)
        pi_const, pi_demo, pi_hc, pi_fm = [float(v) for v in pi]

        # Unified Bayesian OOD precision-gated routing.
        p_demo = pi_demo * g_demo_te
        p_hc = pi_hc * g_hc_te
        p_fm = pi_fm * g_fm_te
        S = p_demo + p_hc + p_fm
        surv = []
        if pi_demo > 0:
            surv.append(g_demo_te)
        if pi_hc > 0:
            surv.append(g_hc_te)
        if pi_fm > 0:
            surv.append(g_fm_te)
        g_surv = np.max(np.vstack(surv), axis=0) if surv else np.zeros(len(te_idx))
        w_exp = np.where(S > 1e-12, (1.0 - pi_const) * g_surv, 0.0)
        exp_blend = np.where(
            S > 1e-12,
            (p_demo * y_demo_te + p_hc * y_hc_te + p_fm * y_fm_te) / np.maximum(S, 1e-12),
            mu0,
        )
        y_fused = (1.0 - w_exp) * mu0 + w_exp * exp_blend

        # Also record pure PPG-only diagnostic (r_fm_te_raw alone vs y_true - y_demo_te).
        out[f'{method}_fm_only'] = {
            'pred': y_fm_te,
            'info': {'beta_fm': round(beta_fm, 3), **fm_info},
        }
        out[f'{method}_resgate'] = {
            'pred': y_fused,
            'info': {
                'beta_fm': round(beta_fm, 3),
                'w_hc': round(pi_hc, 3),
                'w_fm': round(pi_fm, 3),
                'g_hc': round(float(np.median(gate_hc.score(H_te))), 3),
                'g_fm': round(float(np.median(gate_fm.score(E_gate_te))), 3),
                **fm_info,
            },
        }
        print(f'    [{method}] beta={beta_fm:.2f} w=({pi_hc:.2f},{pi_fm:.2f}) {fm_info}', flush=True)
    return out


def _print_summary(title: str, rows: list[dict]) -> None:
    print(f'\n==================== {title} ====================')
    hdr = f'{"Model":28s} | {"MAE":>7s} | {"RMSE":>7s} | {"R2":>8s} | {"r":>7s} | {"ZoneA":>6s} | {"MARD":>6s} | Info'
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        m = r['metrics']
        print(
            f'{r["name"]:28s} | {m["mae"]:7.4f} | {m["rmse"]:7.4f} | {m["r2"]:+8.4f} | '
            f'{m["pearson_r"]:+7.4f} | {100.0*m["zone_a"]:5.1f}% | {m["mard"]:5.1f}% | {r.get("info", {})}'
        )


def main() -> None:
    p = argparse.ArgumentParser(description='P0 benchmark: SQI-Attention & Top-2-Block L2-SP Adaptation.')
    p.add_argument('--dataset', required=True, help='Training / CV dataset (vitaldb, IPS, MUST)')
    p.add_argument('--ood-target', default=None, help='Optional target dataset for cross-dataset OOD')
    p.add_argument('--methods', default=','.join(ALL_METHODS))
    p.add_argument('--loss', choices=('mae', 'rmse'), default='mae')
    p.add_argument('--device', default='auto')
    p.add_argument('--use-demo-film', action='store_true')
    p.add_argument('--hidden-dim', type=int, default=128)
    p.add_argument('--n-heads', type=int, default=4)
    p.add_argument('--dropout', type=float, default=0.35)
    p.add_argument('--lr-head', type=float, default=1e-3)
    p.add_argument('--lr-backbone', type=float, default=1.5e-4)
    p.add_argument('--weight-decay', type=float, default=2e-2)
    p.add_argument('--l2sp-lambda', type=float, default=5e-3)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--max-epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--gate-tau', type=float, default=0.5)
    p.add_argument('--gate-quantile', type=float, default=0.99)
    p.add_argument('--inner-splits', type=int, default=2)
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--seeds', default='42')
    p.add_argument('--save-json', default=None)
    args = p.parse_args()

    t0 = time.perf_counter()
    device = common.resolve_device(args.device)
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    seeds = list(common.parse_seeds(args.seeds) or (42,))

    tr_b = _load_bundle(args.dataset)
    print(
        f'Loaded {tr_b["dataset"]}: N={len(tr_b["y"])}, K={tr_b["chunk_embs"].shape[1]}, '
        f'demo={tr_b["demo_names"]}, hc={len(tr_b["hc_cols"])}, device={device}, loss={args.loss}'
    )

    if args.ood_target:
        te_b = _load_bundle(args.ood_target)
        shared_demo = [c for c in tr_b['demo_names'] if c in te_b['demo_names']]
        shared_hc = [c for c in tr_b['hc_cols'] if c in te_b['hc_cols']]
        print(
            f'OOD target {te_b["dataset"]}: N={len(te_b["y"])}, K={te_b["chunk_embs"].shape[1]}, '
            f'shared_demo={shared_demo}, shared_hc={len(shared_hc)}, seeds={seeds}'
        )
        tr_idx = np.arange(len(tr_b['y']))
        te_idx = np.arange(len(te_b['y']))

        accum: dict[str, list[np.ndarray]] = {}
        infos: dict[str, list[dict]] = {}
        for seed in seeds:
            ts = time.perf_counter()
            res = _run_one_split(
                tr_b=tr_b,
                te_b=te_b,
                tr_idx=tr_idx,
                te_idx=te_idx,
                shared_demo=shared_demo,
                shared_hc=shared_hc,
                methods=methods,
                loss=args.loss,
                device=device,
                args=args,
                seed=seed,
            )
            for name, payload in res.items():
                accum.setdefault(name, []).append(payload['pred'])
                infos.setdefault(name, []).append(payload['info'])
            print(f'  Seed {seed} finished in {time.perf_counter() - ts:.1f}s', flush=True)

        rows = []
        for name, preds in accum.items():
            yp = np.mean(np.column_stack(preds), axis=1)
            m = evaluation.evaluate_regression(te_b['y'], yp)
            avg_info = {
                k: round(float(np.mean([d[k] for d in infos[name] if k in d])), 3)
                for k in (infos[name][0].keys() if infos[name] else ())
            }
            rows.append({'name': name, 'metrics': m, 'info': avg_info})
        _print_summary(f'P0 OOD {tr_b["dataset"]} -> {te_b["dataset"]} ({args.loss})', rows)
        if args.save_json:
            out_p = Path(args.save_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps({'protocol': 'OOD', 'config': vars(args), 'results': rows}, indent=2, default=str))
            print(f'Saved JSON to {out_p} (total {time.perf_counter() - t0:.1f}s)')
        return

    # Within-dataset subject-wise LSPO CV.
    n = len(tr_b['y'])
    groups = tr_b['groups']
    use_groups = groups if len(np.unique(groups)) < n else None
    fold_metrics: dict[str, list[dict]] = {}
    oof_preds: dict[str, list[np.ndarray]] = {}
    infos_all: dict[str, list[dict]] = {}

    for seed in seeds:
        oof_seed: dict[str, np.ndarray] = {}
        for f_i, (tr_idx, va_idx) in enumerate(_iter_inner_splits(n, args.n_splits, seed, use_groups)):
            tf = time.perf_counter()
            res = _run_one_split(
                tr_b=tr_b,
                te_b=tr_b,
                tr_idx=tr_idx,
                te_idx=va_idx,
                shared_demo=tr_b['demo_names'],
                shared_hc=tr_b['hc_cols'],
                methods=methods,
                loss=args.loss,
                device=device,
                args=args,
                seed=seed + f_i * 10,
            )
            for name, payload in res.items():
                oof_seed.setdefault(name, np.zeros(n))[va_idx] = payload['pred']
                fold_metrics.setdefault(name, []).append(
                    evaluation.evaluate_regression(tr_b['y'][va_idx], payload['pred'])
                )
                infos_all.setdefault(name, []).append(payload['info'])
            print(f'  Seed {seed} Fold {f_i+1}/{args.n_splits} done in {time.perf_counter() - tf:.1f}s', flush=True)
        for name, arr in oof_seed.items():
            oof_preds.setdefault(name, []).append(arr)

    rows = []
    for name, m_list in fold_metrics.items():
        oof_avg = np.mean(np.column_stack(oof_preds[name]), axis=1)
        oof_ev = evaluation.evaluate_regression(tr_b['y'], oof_avg)
        agg = {
            'mae': float(np.mean([m['mae'] for m in m_list])),
            'mae_std': float(np.std([m['mae'] for m in m_list], ddof=1)) if len(m_list) > 1 else 0.0,
            'rmse': float(np.mean([m['rmse'] for m in m_list])),
            'rmse_std': float(np.std([m['rmse'] for m in m_list], ddof=1)) if len(m_list) > 1 else 0.0,
            'r2': float(np.mean([m['r2'] for m in m_list])),
            'r2_std': float(np.std([m['r2'] for m in m_list], ddof=1)) if len(m_list) > 1 else 0.0,
            'pearson_r': float(oof_ev['pearson_r']),
            'zone_a': float(np.mean([m['zone_a'] for m in m_list])),
            'mard': float(np.mean([m['mard'] for m in m_list])),
        }
        avg_info = {
            k: round(float(np.mean([d[k] for d in infos_all[name] if k in d])), 3)
            for k in (infos_all[name][0].keys() if infos_all[name] else ())
        }
        rows.append({'name': name, 'metrics': agg, 'info': avg_info})

    _print_summary(f'P0 LSPO {tr_b["dataset"]} ({args.loss}, seeds={seeds})', rows)
    if args.save_json:
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({'protocol': 'LSPO', 'config': vars(args), 'results': rows}, indent=2, default=str))
        print(f'Saved JSON to {out_p} (total {time.perf_counter() - t0:.1f}s)')


if __name__ == '__main__':
    main()
