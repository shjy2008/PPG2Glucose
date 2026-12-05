"""Closure #4: Hyperparameter Sensitivity Sweep (q x tau) + Publication Figures.

1. Sweeps OOD gate quantile q in {0.90, 0.95, 0.975, 0.99} x decay rate tau in
   {0.10, 0.25, 0.50, 1.00, 2.00} (20 combinations) on:
     - VitalDB -> IPS OOD (5 seeds)
     - VitalDB -> MUST OOD (5 seeds)
     - IPS 5x5 LSPO (in-domain stability check)
   Saves full JSON to ``results/closure4_sensitivity_q_tau.json``.

2. Generates 4 publication-grade 300-DPI figures (both .pdf and .png) under
   ``results/figures/``:
     - fig1_modality_shift_and_gates.{pdf,png}
     - fig2_clarke_ood_comparison.{pdf,png}
     - fig3_sensitivity_heatmap.{pdf,png}
     - fig4_6pair_ood_comparison.{pdf,png}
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
_TS_DIR = _REPO_ROOT / 'experiments' / 'ts_encoders'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR), str(_TS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluation  # noqa: E402
from config import DEFAULT_SEEDS  # noqa: E402
from experiments.proposed.resgate import _OODConfidenceGate, _iter_inner_splits  # noqa: E402
from experiments.proposed.resgate_v3 import PhysioResGateV3, _impute_scale_apply, _impute_scale_fit  # noqa: E402
from experiments.proposed.run_ood_matrix_and_uda import _uda_coral  # noqa: E402
from experiments.proposed.run_p0_adapt import _impute_and_scale, _load_bundle, _make_cb  # noqa: E402
from experiments.proposed.run_v3_benchmark import _load_backbone_embs  # noqa: E402

Q_GRID = (0.90, 0.95, 0.975, 0.99)
TAU_GRID = (0.10, 0.25, 0.50, 1.00, 2.00)


def _setup_pub_style() -> None:
    plt.rcParams.update(
        {
            'font.family': 'sans-serif',
            'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
            'font.size': 10,
            'axes.titlesize': 11,
            'axes.labelsize': 10,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 8.5,
            'figure.dpi': 150,
            'savefig.dpi': 300,
            'axes.spines.top': False,
            'axes.spines.right': False,
        }
    )


def _draw_clarke_panel(ax, y_true: np.ndarray, y_pred: np.ndarray, title: str, metrics: dict) -> None:
    """Plot Clarke Error Grid in mmol/L (exact conversion from mg/dL standard boundaries)."""
    # Convert mmol/L -> mg/dL for canonical Clarke boundary lines, display in mmol/L.
    lim = 14.0
    ax.set_xlim(2.0, lim)
    ax.set_ylim(2.0, lim)

    # Convert mg/dL coordinates to mmol/L (/18.0)
    def m(x):
        return x / 18.0

    # Diagonal reference & Clarke zone boundaries
    ax.plot([0, lim], [0, lim], '--', color='#555555', lw=0.9, alpha=0.7)
    # Zone A upper/lower (±20% above 70 mg/dL, ±14 mg/dL below 70 mg/dL)
    ax.plot([0, m(70)], [m(70), m(70)], '-', color='#2c3e50', lw=0.8)
    ax.plot([m(70), m(70)], [0, m(56)], '-', color='#2c3e50', lw=0.8)
    ax.plot([m(70), lim], [m(84), 1.2 * lim], '-', color='#2c3e50', lw=0.8)
    ax.plot([m(70), lim], [m(56), 0.8 * lim], '-', color='#2c3e50', lw=0.8)
    # Zone C/D/E major clinical boundaries
    ax.plot([m(70), m(290)], [m(180), m(400)], ':', color='#999999', lw=0.7)
    ax.plot([m(130), m(180)], [0, m(70)], ':', color='#999999', lw=0.7)
    ax.plot([m(180), m(180)], [0, m(70)], ':', color='#999999', lw=0.7)
    ax.plot([m(240), lim], [m(70), m(70)], ':', color='#999999', lw=0.7)
    ax.plot([m(240), lim], [m(180), m(180)], ':', color='#999999', lw=0.7)

    # Color points by Zone A vs B vs C/D/E
    rel_err = np.abs(y_pred - y_true) / np.maximum(y_true, 1e-6)
    in_a = (rel_err <= 0.20) | ((y_true <= m(70)) & (y_pred <= m(70)))
    ax.scatter(y_true[in_a], y_pred[in_a], s=18, alpha=0.72, color='#1f77b4', edgecolors='none', label='Zone A')
    ax.scatter(y_true[~in_a], y_pred[~in_a], s=22, alpha=0.82, color='#e67e22', marker='^', edgecolors='none', label='Zone B+')

    ax.set_title(title, fontweight='bold', pad=6)
    ax.set_xlabel('Reference BGL (mmol/L)')
    ax.set_ylabel('Predicted BGL (mmol/L)')
    box_txt = (
        f"MAE:  {metrics['mae']:.3f} mmol/L\n"
        f"RMSE: {metrics['rmse']:.3f} mmol/L\n"
        f"R²:   {metrics['r2']:+.3f}\n"
        f"Zone A: {100.0 * metrics['zone_a']:.1f}%\n"
        f"MARD: {metrics['mard']:.1f}%"
    )
    ax.text(
        0.04,
        0.96,
        box_txt,
        transform=ax.transAxes,
        va='top',
        ha='left',
        fontsize=8.5,
        family='monospace',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#cccccc', alpha=0.92),
    )
    ax.set_aspect('equal', adjustable='box')


def run_sensitivity_sweep(vdb: dict, ips: dict, must: dict, backbone: str = 'dual', tspace: str = 'log') -> dict:
    """Exact fast sweep of 20 (q, tau) pairs on OOD VitalDB->IPS, VitalDB->MUST, and IPS LSPO."""
    seeds = tuple(DEFAULT_SEEDS)
    results: dict = {'q_grid': list(Q_GRID), 'tau_grid': list(TAU_GRID), 'backbone': backbone, 'target_space': tspace}

    for tgt_name, tgt_b in (('IPS', ips), ('MUST', must)):
        shared_demo = [c for c in vdb['demo_names'] if c in tgt_b['demo_names']]
        shared_hc = [c for c in vdb['hc_cols'] if c in tgt_b['hc_cols']]
        d_tr_i = [vdb['demo_names'].index(c) for c in shared_demo]
        d_te_i = [tgt_b['demo_names'].index(c) for c in shared_demo]

        D_tr = vdb['demos'][:, d_tr_i]
        D_te = tgt_b['demos'][:, d_te_i]
        H_tr = vdb['hc_df'][shared_hc].to_numpy(float)
        H_te = tgt_b['hc_df'][shared_hc].to_numpy(float)
        E_tr = _load_backbone_embs(vdb, backbone, use_sqi=True)
        E_te = _load_backbone_embs(tgt_b, backbone, use_sqi=True)
        y_tr, y_te = vdb['y'], tgt_b['y']
        g_tr = vdb['groups']

        # Fit 5-seed base models ONCE (base experts are invariant to q and tau!).
        fitted = []
        for seed in seeds:
            m = PhysioResGateV3(
                dataset_name='vitaldb',
                loss='mae',
                target_space=tspace,
                use_hc=True,
                use_fm=True,
                use_ood_gate=True,
                use_source_transfer=False,
                seed=seed,
            )
            m.fit(D=D_tr, X_hc=H_tr, E_fm=E_tr, y=y_tr, groups=g_tr)
            fitted.append(m)

        H_tr_sc, h_med, h_mu, h_sd = _impute_scale_fit(H_tr)
        H_te_sc = _impute_scale_apply(H_te, h_med, h_mu, h_sd)
        E_tr_sc, e_med, e_mu, e_sd = _impute_scale_fit(E_tr)
        E_te_sc = _impute_scale_apply(E_te, e_med, e_mu, e_sd)

        grid_res = {}
        for q in Q_GRID:
            for tau in TAU_GRID:
                g_hc_mod = _OODConfidenceGate(tau=tau, quantile=q, enabled=True).fit(H_tr_sc)
                g_fm_mod = _OODConfidenceGate(tau=tau, quantile=q, enabled=True).fit(E_tr_sc)
                sp = []
                for m in fitted:
                    m._gate_hc = g_hc_mod
                    m._gate_fm = g_fm_mod
                    sp.append(m.predict(D=D_te, X_hc=H_te, E_fm=E_te))
                yp = np.mean(np.column_stack(sp), axis=1)
                ev = evaluation.evaluate_regression(y_te, yp)
                grid_res[f'q={q}_tau={tau}'] = {
                    'q': q,
                    'tau': tau,
                    'mae': round(ev['mae'], 4),
                    'rmse': round(ev['rmse'], 4),
                    'r2': round(ev['r2'], 4),
                    'zone_a': round(100.0 * ev['zone_a'], 2),
                    'mard': round(ev['mard'], 2),
                    'g_hc_med': round(float(np.median(g_hc_mod.score(H_te_sc))), 3),
                    'g_fm_med': round(float(np.median(g_fm_mod.score(E_te_sc))), 3),
                }
        results[f'ood_vitaldb_to_{tgt_name}'] = grid_res
        maes = [v['mae'] for v in grid_res.values()]
        zas = [v['zone_a'] for v in grid_res.values()]
        print(
            f'[Sensitivity vitaldb->{tgt_name}] 20-grid range: '
            f'MAE={min(maes):.4f}..{max(maes):.4f}, ZoneA={min(zas):.1f}%..{max(zas):.1f}%'
        )

    # Also check in-domain IPS 5-fold (seed 42) across all 20 (q, tau) pairs to prove ID zero-tax stability.
    D_i = ips['demos']
    H_i = ips['hc_df'].to_numpy(float)
    E_i = _load_backbone_embs(ips, backbone, use_sqi=True)
    y_i = ips['y']
    folds = list(_iter_inner_splits(len(y_i), 5, 42, None))
    fitted_folds = []
    for tr, va in folds:
        m = PhysioResGateV3(
            dataset_name='IPS',
            loss='mae',
            target_space=tspace,
            use_hc=True,
            use_fm=True,
            use_ood_gate=True,
            use_source_transfer=False,
            seed=42,
        )
        m.fit(D=D_i[tr], X_hc=H_i[tr], E_fm=E_i[tr], y=y_i[tr])
        H_tr_sc, h_med, h_mu, h_sd = _impute_scale_fit(H_i[tr])
        E_tr_sc, e_med, e_mu, e_sd = _impute_scale_fit(E_i[tr])
        fitted_folds.append((tr, va, m, H_tr_sc, E_tr_sc))

    ips_grid = {}
    for q in Q_GRID:
        for tau in TAU_GRID:
            oof = np.zeros(len(y_i))
            for tr, va, m, H_tr_sc, E_tr_sc in fitted_folds:
                m._gate_hc = _OODConfidenceGate(tau=tau, quantile=q, enabled=True).fit(H_tr_sc)
                m._gate_fm = _OODConfidenceGate(tau=tau, quantile=q, enabled=True).fit(E_tr_sc)
                oof[va] = m.predict(D=D_i[va], X_hc=H_i[va], E_fm=E_i[va])
            ev = evaluation.evaluate_regression(y_i, oof)
            ips_grid[f'q={q}_tau={tau}'] = {
                'q': q,
                'tau': tau,
                'mae': round(ev['mae'], 4),
                'r2': round(ev['r2'], 4),
                'zone_a': round(100.0 * ev['zone_a'], 2),
            }
    results['id_IPS_s42'] = ips_grid
    maes = [v['mae'] for v in ips_grid.values()]
    print(f'[Sensitivity IPS ID s42] 20-grid range: MAE={min(maes):.4f}..{max(maes):.4f}')
    return results


def build_figures(vdb: dict, ips: dict, must: dict, sens: dict, fig_dir: Path) -> None:
    _setup_pub_style()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Figure 1: Modality-Asymmetric Covariate Shift & Gate Activations
    # ------------------------------------------------------------------
    sh_hc_i = [c for c in vdb['hc_cols'] if c in ips['hc_cols']]
    sh_hc_m = [c for c in vdb['hc_cols'] if c in must['hc_cols']]
    sh_d_m = [c for c in vdb['demo_names'] if c in must['demo_names']]
    m_vdb = _load_backbone_embs(vdb, 'moment', use_sqi=True)
    m_ips = _load_backbone_embs(ips, 'moment', use_sqi=True)
    m_must = _load_backbone_embs(must, 'moment', use_sqi=True)

    def rmsz_med(A, B):
        Za, Zb = _impute_and_scale(A, B)
        return float(np.median(np.sqrt(np.mean(Za ** 2, axis=1)))), float(np.median(np.sqrt(np.mean(Zb ** 2, axis=1))))

    d_v_i = rmsz_med(vdb['demos'], ips['demos'])
    hc_v_i = rmsz_med(vdb['hc_df'][sh_hc_i].to_numpy(float), ips['hc_df'][sh_hc_i].to_numpy(float))
    pg_v_i = rmsz_med(vdb['sqi_embs'], ips['sqi_embs'])
    mm_v_i = rmsz_med(m_vdb, m_ips)

    d_v_m = rmsz_med(vdb['demos'][:, [vdb['demo_names'].index(c) for c in sh_d_m]], must['demos'])
    hc_v_m = rmsz_med(vdb['hc_df'][sh_hc_m].to_numpy(float), must['hc_df'][sh_hc_m].to_numpy(float))
    pg_v_m = rmsz_med(vdb['sqi_embs'], must['sqi_embs'])
    mm_v_m = rmsz_med(m_vdb, m_must)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    mods = ['Demographics', 'Handcrafted\nPPG', 'PaPaGei-S\n(SQI)', 'MOMENT\n(Small)']
    x = np.arange(len(mods))
    w = 0.25
    id_vals = [d_v_i[0], hc_v_i[0], pg_v_i[0], mm_v_i[0]]
    ips_vals = [d_v_i[1], hc_v_i[1], pg_v_i[1], mm_v_i[1]]
    must_vals = [d_v_m[1], hc_v_m[1], pg_v_m[1], mm_v_m[1]]

    b1 = ax1.bar(x - w, id_vals, w, label='VitalDB (In-Domain)', color='#4c78a8')
    b2 = ax1.bar(x, ips_vals, w, label='VitalDB → IPS (OOD)', color='#f58518')
    b3 = ax1.bar(x + w, must_vals, w, label='VitalDB → MUST (OOD)', color='#e45756')
    ax1.set_yscale('log')
    ax1.set_ylim(0.2, 12000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mods)
    ax1.set_ylabel('Median RMS-Z Distance (log scale)')
    ax1.set_title('(a) Modality-Asymmetric Cross-Device Shift', fontweight='bold')
    ax1.legend(frameon=False, loc='upper right')
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            lbl = f'{val:.0f}' if val >= 50 else f'{val:.2f}'
            ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.15, lbl, ha='center', va='bottom', fontsize=7.5)

    # Panel B: Actual unsupervised OOD gate values (g_hc, g_fm) across ID, IPS, MUST
    gate_hc_i = _OODConfidenceGate(tau=0.5, quantile=0.99).fit(_impute_scale_fit(vdb['hc_df'][sh_hc_i].to_numpy(float))[0])
    gate_hc_m = _OODConfidenceGate(tau=0.5, quantile=0.99).fit(_impute_scale_fit(vdb['hc_df'][sh_hc_m].to_numpy(float))[0])
    E_dual_v = _load_backbone_embs(vdb, 'dual', use_sqi=True)
    E_dual_i = _load_backbone_embs(ips, 'dual', use_sqi=True)
    E_dual_m = _load_backbone_embs(must, 'dual', use_sqi=True)
    Ev_sc, emed, emu, esd = _impute_scale_fit(E_dual_v)
    gate_fm = _OODConfidenceGate(tau=0.5, quantile=0.99).fit(Ev_sc)

    _, Hi_sc = _impute_and_scale(vdb['hc_df'][sh_hc_i].to_numpy(float), ips['hc_df'][sh_hc_i].to_numpy(float))
    _, Hm_sc = _impute_and_scale(vdb['hc_df'][sh_hc_m].to_numpy(float), must['hc_df'][sh_hc_m].to_numpy(float))
    Hv_sc, _ = _impute_and_scale(vdb['hc_df'][sh_hc_i].to_numpy(float), ips['hc_df'][sh_hc_i].to_numpy(float))

    Ei_sc = _impute_scale_apply(E_dual_i, emed, emu, esd)
    Em_sc = _impute_scale_apply(E_dual_m, emed, emu, esd)

    cohorts = ['VitalDB\n(In-Domain)', 'VitalDB → IPS\n(200Hz Finger)', 'VitalDB → MUST\n(Smartphone)']
    gh_means = [float(np.mean(gate_hc_i.score(Hv_sc))), float(np.mean(gate_hc_i.score(Hi_sc))), float(np.mean(gate_hc_m.score(Hm_sc)))]
    gf_means = [float(np.mean(gate_fm.score(Ev_sc))), float(np.mean(gate_fm.score(Ei_sc))), float(np.mean(gate_fm.score(Em_sc)))]
    xc = np.arange(len(cohorts))
    wc = 0.32
    bg1 = ax2.bar(xc - wc / 2, gh_means, wc, label='Handcrafted Gate $g_{hc}$', color='#e45756')
    bg2 = ax2.bar(xc + wc / 2, gf_means, wc, label='Foundation Gate $g_{fm}$', color='#54a24b')
    ax2.set_ylim(0, 1.18)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cohorts)
    ax2.set_ylabel('Mean Unsupervised Gate Confidence')
    ax2.set_title('(b) Label-Free OOD Gate Activation ($q=0.99, \\tau=0.5$)', fontweight='bold')
    ax2.legend(frameon=False, loc='upper right')
    for bars in (bg1, bg2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f'{val:.2f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(fig_dir / f'fig1_modality_shift_and_gates.{ext}', bbox_inches='tight')
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Side-by-side Clarke Error Grid on VitalDB -> IPS OOD
    # ------------------------------------------------------------------
    D_tr, D_te = vdb['demos'], ips['demos']
    H_tr = vdb['hc_df'][sh_hc_i].to_numpy(float)
    H_te = ips['hc_df'][sh_hc_i].to_numpy(float)
    D_tr_sc, D_te_sc = _impute_and_scale(D_tr, D_te)
    H_tr_sc, H_te_sc = _impute_and_scale(H_tr, H_te)
    H_tr_co, H_te_co = _uda_coral(H_tr, H_te, reg=0.1)
    y_tr, y_te = vdb['y'], ips['y']

    cb_p, co_p, v3_p = [], [], []
    for seed in DEFAULT_SEEDS:
        cb_p.append(_make_cb('vitaldb', 'mae', seed).fit(np.hstack([H_tr_sc, D_tr_sc]), y_tr).predict(np.hstack([H_te_sc, D_te_sc])))
        co_p.append(_make_cb('vitaldb', 'mae', seed).fit(np.hstack([H_tr_co, D_tr_sc]), y_tr).predict(np.hstack([H_te_co, D_te_sc])))
        m = PhysioResGateV3(dataset_name='vitaldb', loss='mae', target_space='log', use_source_transfer=False, seed=seed)
        m.fit(D=D_tr, X_hc=H_tr, E_fm=E_dual_v, y=y_tr, groups=vdb['groups'])
        v3_p.append(m.predict(D=D_te, X_hc=H_te, E_fm=E_dual_i))

    p_cb = np.mean(np.column_stack(cb_p), axis=1)
    p_co = np.mean(np.column_stack(co_p), axis=1)
    p_v3 = np.mean(np.column_stack(v3_p), axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    _draw_clarke_panel(axes[0], y_te, p_cb, '(a) CatBoost (Online Baseline)', evaluation.evaluate_regression(y_te, p_cb))
    _draw_clarke_panel(axes[1], y_te, p_co, '(b) CatBoost + CORAL (Offline UDA)', evaluation.evaluate_regression(y_te, p_co))
    _draw_clarke_panel(axes[2], y_te, p_v3, '(c) PhysioResGate v3 (Online bs=1)', evaluation.evaluate_regression(y_te, p_v3))
    axes[2].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(fig_dir / f'fig2_clarke_ood_comparison.{ext}', bbox_inches='tight')
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Hyperparameter Sensitivity Heatmaps (q x tau)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    specs = [
        ('ood_vitaldb_to_IPS', 'mae', '(a) VitalDB → IPS: MAE ↓', 'YlGnBu_r', '.3f'),
        ('ood_vitaldb_to_IPS', 'zone_a', '(b) VitalDB → IPS: Zone A (%) ↑', 'YlGn', '.1f'),
        ('ood_vitaldb_to_MUST', 'zone_a', '(c) VitalDB → MUST: Zone A (%) ↑', 'YlGn', '.1f'),
    ]
    for ax, (key, metric, title, cmap, fmt) in zip(axes, specs):
        mat = np.zeros((len(Q_GRID), len(TAU_GRID)))
        for i, q in enumerate(Q_GRID):
            for j, tau in enumerate(TAU_GRID):
                mat[i, j] = sens[key][f'q={q}_tau={tau}'][metric]
        im = ax.imshow(mat, cmap=cmap, aspect='auto')
        ax.set_xticks(range(len(TAU_GRID)))
        ax.set_xticklabels([str(t) for t in TAU_GRID])
        ax.set_yticks(range(len(Q_GRID)))
        ax.set_yticklabels([str(q) for q in Q_GRID])
        ax.set_xlabel('Decay rate $\\tau$')
        ax.set_ylabel('Calibration quantile $q$')
        ax.set_title(title, fontweight='bold')
        from matplotlib.patches import Rectangle
        for i in range(len(Q_GRID)):
            for j in range(len(TAU_GRID)):
                r, g, b, _ = im.to_rgba(mat[i, j])
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                txt_col = 'white' if lum < 0.48 else '#111111'
                ax.text(j, i, format(mat[i, j], fmt), ha='center', va='center', color=txt_col, fontsize=8.5, fontweight='bold')
        # Highlight locked default operating point (q=0.99, tau=0.5)
        if 0.99 in Q_GRID and 0.5 in TAU_GRID:
            i_def, j_def = Q_GRID.index(0.99), TAU_GRID.index(0.5)
            ax.add_patch(Rectangle((j_def - 0.5, i_def - 0.5), 1.0, 1.0, fill=False, edgecolor='#ffcc00', lw=2.2))
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(fig_dir / f'fig3_sensitivity_heatmap.{ext}', bbox_inches='tight')
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: 6-Direction Cross-Device OOD Matrix Bar Chart (Zone A & MAE)
    # ------------------------------------------------------------------
    c12_path = _REPO_ROOT / 'results' / 'closure12_6pair_ood_and_uda.json'
    if c12_path.is_file():
        c12 = json.loads(c12_path.read_text())['results']
        pair_keys = ['vitaldb_to_IPS', 'vitaldb_to_MUST', 'IPS_to_vitaldb', 'MUST_to_IPS', 'MUST_to_vitaldb', 'IPS_to_MUST']
        pair_labels = ['VDB→IPS', 'VDB→MUST', 'IPS→VDB', 'MUST→IPS', 'MUST→VDB', 'IPS→MUST']
        plot_models = [
            ('catboost_base', 'CatBoost (Online)', '#999999'),
            ('demo_only', 'Demo-only', '#72b7b2'),
            ('uda_coral', 'CORAL (Offline UDA)', '#f58518'),
            ('uda_target_quantile', 'Quantile (Offline UDA)', '#eeca3b'),
            ('v3_dual_log', 'PhysioResGate v3 (Online bs=1)', '#1f77b4'),
        ]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.3))
        xp = np.arange(len(pair_keys))
        bw = 0.16
        for idx, (m_key, m_lbl, col) in enumerate(plot_models):
            offset = (idx - 2) * bw
            za_vals = [100.0 * [r for r in c12[pk]['rows'] if r['model'] == m_key][0]['metrics']['zone_a'] for pk in pair_keys]
            mae_vals = [[r for r in c12[pk]['rows'] if r['model'] == m_key][0]['metrics']['mae'] for pk in pair_keys]
            ax1.bar(xp + offset, za_vals, bw, label=m_lbl, color=col)
            ax2.bar(xp + offset, mae_vals, bw, label=m_lbl, color=col)
        ax1.set_xticks(xp)
        ax1.set_xticklabels(pair_labels, rotation=15)
        ax1.set_ylabel('Clarke Zone A (%) ↑')
        ax1.set_title('(a) 6-Pair Cross-Device Clarke Zone A', fontweight='bold')
        ax1.set_ylim(0, 98)
        ax1.legend(frameon=False, ncol=2, fontsize=8, loc='upper right')

        ax2.set_xticks(xp)
        ax2.set_xticklabels(pair_labels, rotation=15)
        ax2.set_ylabel('MAE (mmol/L) ↓')
        ax2.set_title('(b) 6-Pair Cross-Device MAE', fontweight='bold')
        ax2.set_ylim(0, 1.75)
        plt.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(fig_dir / f'fig4_6pair_ood_comparison.{ext}', bbox_inches='tight')
        plt.close(fig)
    print(f'Saved publication-grade figures (PDF + PNG, 300 DPI) to {fig_dir}')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--backbone', choices=('papagei', 'dual'), default='dual')
    p.add_argument('--target-space', choices=('log', 'linear'), default='log')
    p.add_argument('--save-json', default='results/closure4_sensitivity_q_tau.json')
    p.add_argument('--load-json', default=None, help='Skip sweep and load existing sensitivity JSON to regenerate figures.')
    p.add_argument('--fig-dir', default='results/figures')
    args = p.parse_args()

    t0 = time.perf_counter()
    vdb = _load_bundle('vitaldb')
    ips = _load_bundle('IPS')
    must = _load_bundle('MUST')

    if args.load_json:
        sens = json.loads(Path(args.load_json).read_text())
        print(f'Loaded cached sensitivity JSON from {args.load_json}')
    else:
        sens = run_sensitivity_sweep(vdb, ips, must, backbone=args.backbone, tspace=args.target_space)
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(sens, indent=2, default=str))
        print(f'Saved sensitivity JSON to {out_p}')

    build_figures(vdb, ips, must, sens, Path(args.fig_dir))
    print(f'All Closure #4 tasks finished in {time.perf_counter() - t0:.1f}s')


if __name__ == '__main__':
    main()
