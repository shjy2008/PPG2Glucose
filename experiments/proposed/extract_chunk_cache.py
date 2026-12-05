"""Extract chunk-level PaPaGei-S embeddings, Block-15 feature maps, and unsupervised SQI.

Caches per-recording padded chunk tensors in ``experiments/ts_encoders/cache/`` (gitignored):
  - h15         : (N, K_max, 256, 5) float16  — frozen-stem feature map after block 15
  - chunk_embs  : (N, K_max, 512)    float16  — per-10s-chunk PaPaGei-S embedding
  - chunk_aux   : (N, K_max, 2)      float32  — PaPaGei-S MoE morphology/SQI heads
  - chunk_sqi   : (N, K_max, 4)      float32  — [skewness, kurtosis, cardiac_snr, autocorr_peak]
  - chunk_mask  : (N, K_max)         bool     — valid chunk indicator
  - demographics, targets, groups, sessions, meta_json

This enables fast (<1s/epoch) MacBook MPS training of:
  1. SQI-Attention Multi-Chunk Pooling + Residual Adapter (on chunk_embs + chunk_sqi)
  2. Frozen-Stem Top-2-Block Residual Fine-Tuning (fine-tuning blocks 16-17 + final_bn + dense
     + SQI-Attention pooling directly on h15 while keeping blocks 0-15 strictly frozen).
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
    try:
        import torch as _torch  # noqa: F401
    except ImportError:
        pass

import numpy as np
from scipy.stats import kurtosis, skew

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
_TS_DIR = _REPO_ROOT / 'experiments' / 'ts_encoders'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR), str(_TS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import data_loader  # noqa: E402
import extract_embeddings as ee  # noqa: E402
from config import (  # noqa: E402
    ATTACH_DEMO_KEYS,
    DEFAULT_VITALDB_PPG_SECONDS,
    basic_feature_keys,
    ppg_sampling_rate,
    resolve_config_dataset,
)
from waveform_train import as_nct  # noqa: E402


CACHE_DIR = _TS_DIR / 'cache'


def _compute_chunk_sqi(chunks_m1l: np.ndarray, fs: float = 125.0) -> np.ndarray:
    """Compute 4 unsupervised physiological signal quality metrics per 10s chunk."""
    x = chunks_m1l[:, 0, :].astype(np.float64)  # (M, L)
    m, length = x.shape
    out = np.zeros((m, 4), dtype=np.float32)

    # 1 & 2: Skewness (Elgendi gold-standard PPG SQI) and excess kurtosis (spike detector).
    sk = np.nan_to_num(skew(x, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    ku = np.nan_to_num(kurtosis(x, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    out[:, 0] = np.clip(sk, -10.0, 10.0)
    out[:, 1] = np.clip(ku, -10.0, 30.0)

    # 3: Cardiac band power ratio: [0.6, 4.0] Hz / [0.1, 15.0] Hz.
    freqs = np.fft.rfftfreq(length, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(x, axis=1)) ** 2
    cardiac_mask = (freqs >= 0.6) & (freqs <= 4.0)
    total_mask = (freqs >= 0.1) & (freqs <= 15.0)
    p_card = spec[:, cardiac_mask].sum(axis=1)
    p_tot = np.maximum(spec[:, total_mask].sum(axis=1), 1e-12)
    out[:, 2] = np.clip(p_card / p_tot, 0.0, 1.0)

    # 4: Beat-to-beat periodicity via FFT autocorrelation peak in [0.33s, 1.5s] (40-180 BPM).
    xc = x - x.mean(axis=1, keepdims=True)
    nfft = 1 << int(np.ceil(np.log2(2 * length)))
    F = np.fft.rfft(xc, n=nfft, axis=1)
    ac = np.fft.irfft(F * np.conj(F), n=nfft, axis=1)[:, :length]
    ac0 = np.maximum(ac[:, 0:1], 1e-12)
    ac_norm = ac / ac0
    lag_lo = max(1, int(round(0.33 * fs)))
    lag_hi = min(length - 1, int(round(1.50 * fs)))
    out[:, 3] = np.clip(np.max(ac_norm[:, lag_lo:lag_hi], axis=1), -1.0, 1.0)
    return out


def _extract_papagei_with_h15(
    chunks_mcl: np.ndarray,
    *,
    checkpoint: str,
    papagei_repo: str,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    if str(papagei_repo) not in sys.path:
        sys.path.insert(0, str(papagei_repo))
    from models.resnet import ResNet1DMoE

    model = ResNet1DMoE(
        in_channels=1,
        base_filters=32,
        kernel_size=3,
        stride=2,
        groups=1,
        n_block=18,
        n_classes=512,
        n_experts=3,
    )
    raw = torch.load(checkpoint, map_location='cpu')
    sd = raw['state_dict'] if isinstance(raw, dict) and 'state_dict' in raw else raw
    sd = {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()

    # Single-channel PPG (channel 0 for IPS/MUST/vitaldb).
    x_ch = chunks_mcl[:, 0:1, :]
    m = len(x_ch)
    h15_list = []
    emb_list = []
    aux_list = []

    with torch.inference_mode():
        for start in range(0, m, batch_size):
            batch = torch.from_numpy(x_ch[start : start + batch_size]).to(device)
            out = model.first_block_conv(batch)
            if model.use_bn:
                out = model.first_block_bn(out)
            out = model.first_block_relu(out)

            for i_block in range(16):
                out = model.basicblock_list[i_block](out)
            h15 = out  # (B, 256, 5)

            for i_block in range(16, model.n_block):
                out = model.basicblock_list[i_block](out)
            if model.use_bn:
                out = model.final_bn(out)
            out = model.final_relu(out)
            pooled = out.mean(-1)  # (B, 512)
            out_emb = model.projector(pooled) if model.use_projection else model.dense(pooled)

            e1 = torch.stack([exp(pooled) for exp in model.expert_layers_1], dim=1)
            g1 = model.gating_network_1(pooled)
            moe1 = torch.sum(g1.unsqueeze(2) * e1, dim=1)

            e2 = torch.stack([exp(pooled) for exp in model.expert_layers_2], dim=1)
            g2 = model.gating_network_2(pooled)
            moe2 = torch.sum(g2.unsqueeze(2) * e2, dim=1)

            h15_list.append(h15.detach().cpu().numpy().astype(np.float16))
            emb_list.append(out_emb.detach().cpu().numpy().astype(np.float16))
            aux_list.append(torch.cat([moe1, moe2], dim=-1).detach().cpu().numpy().astype(np.float32))

            if m >= 2000 and ((start // batch_size) % 50 == 0):
                print(f'  PaPaGei+h15 progress: {min(start + batch_size, m)}/{m} chunks', flush=True)

    return (
        np.concatenate(h15_list, axis=0),
        np.concatenate(emb_list, axis=0),
        np.concatenate(aux_list, axis=0),
    )


def _pack_padded(
    arr: np.ndarray,
    owner_idx: np.ndarray,
    n_samples: int,
    k_max: int,
    dtype,
) -> tuple[np.ndarray, np.ndarray]:
    tail_shape = arr.shape[1:]
    out = np.zeros((n_samples, k_max) + tail_shape, dtype=dtype)
    mask = np.zeros((n_samples, k_max), dtype=bool)
    counts = np.zeros(n_samples, dtype=np.int64)
    for row_i, rec_i in enumerate(owner_idx):
        k = counts[rec_i]
        if k < k_max:
            out[rec_i, k] = arr[row_i]
            mask[rec_i, k] = True
            counts[rec_i] = k + 1
    return out, mask


def main() -> None:
    p = argparse.ArgumentParser(description='Extract chunk-level PaPaGei-S embeddings + Block-15 maps + SQI.')
    p.add_argument('--dataset', required=True, help='IPS, MUST, vitaldb, Hb_PPG')
    p.add_argument('--device', default='auto', help='auto, mps, cuda, cpu')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--checkpoint', default=str(CACHE_DIR / 'weights' / 'papagei_s.pt'))
    p.add_argument('--papagei-repo', default=str(CACHE_DIR / 'papagei_repo'))
    p.add_argument('--out', default=None)
    args = p.parse_args()

    t0 = time.perf_counter()
    common.enable_numpy_pickle_compat()
    resolved_ds = resolve_config_dataset(args.dataset)
    ppg_seconds = DEFAULT_VITALDB_PPG_SECONDS if resolved_ds == 'vitaldb' else None
    device = common.resolve_device(args.device)
    native_fs = float(ppg_sampling_rate(args.dataset))

    signals, demos, targets, groups, sessions = data_loader.load_waveform_dataset(
        args.dataset,
        signal_length=0,
        include_basic=True,
        resample=False,
        return_groups=True,
        return_sessions=True,
        ppg_seconds=ppg_seconds,
        refresh_cache=False,
        window_seconds=0.0,
    )
    signals_nct = as_nct(signals)
    n_samples = signals_nct.shape[0]
    chunks_mcl, owner_idx = ee._prepare_chunked_segments(
        signals_nct,
        fs_orig=native_fs,
        fs_target=125.0,
        chunk_len=1250,
        apply_papagei_filter=True,
    )
    print(
        f'[{resolved_ds}] N={n_samples}, chunks={len(chunks_mcl)} '
        f'({len(chunks_mcl)/n_samples:.2f}/rec), device={device}'
    )

    chunk_sqi_flat = _compute_chunk_sqi(chunks_mcl[:, 0:1, :], fs=125.0)
    h15_flat, emb_flat, aux_flat = _extract_papagei_with_h15(
        chunks_mcl,
        checkpoint=args.checkpoint,
        papagei_repo=args.papagei_repo,
        batch_size=args.batch_size,
        device=device,
    )

    counts = np.bincount(owner_idx, minlength=n_samples)
    k_max = int(counts.max())
    h15_pad, mask = _pack_padded(h15_flat, owner_idx, n_samples, k_max, np.float16)
    emb_pad, _ = _pack_padded(emb_flat, owner_idx, n_samples, k_max, np.float16)
    aux_pad, _ = _pack_padded(aux_flat, owner_idx, n_samples, k_max, np.float32)
    sqi_pad, _ = _pack_padded(chunk_sqi_flat, owner_idx, n_samples, k_max, np.float32)

    # Sanity check against existing mean-pooled papagei_<ds>.npz if present.
    ref_path = CACHE_DIR / f'papagei_{resolved_ds}.npz'
    if ref_path.is_file():
        ref = np.load(ref_path, allow_pickle=False)
        mean_emb = (emb_pad.astype(np.float32) * mask[:, :, None]).sum(axis=1) / np.maximum(
            mask.sum(axis=1, keepdims=True), 1.0
        )
        max_diff = float(np.max(np.abs(mean_emb - ref['embeddings'].astype(np.float32))))
        print(f'  Alignment check vs {ref_path.name}: max_abs_diff={max_diff:.5f}')

    # Canonicalize demographics to dataset's BASIC_FEATURE_KEYS.
    demos_arr = np.asarray(demos, dtype=np.float32)
    demo_names = list(basic_feature_keys(args.dataset))
    if demos_arr.ndim == 2 and demos_arr.shape[1] == len(ATTACH_DEMO_KEYS) and all(k in ATTACH_DEMO_KEYS for k in demo_names):
        col_idx = [ATTACH_DEMO_KEYS.index(k) for k in demo_names]
        demos_arr = demos_arr[:, col_idx]

    meta = {
        'encoder': 'papagei_chunks',
        'checkpoint': args.checkpoint,
        'dataset': args.dataset,
        'resolved_dataset': resolved_ds,
        'ppg_seconds': ppg_seconds,
        'window_seconds': 0.0,
        'n_samples': n_samples,
        'k_max': k_max,
        'sqi_names': ['skewness', 'kurtosis', 'cardiac_band_ratio', 'autocorr_peak'],
        'demo_names': demo_names,
    }
    out_path = Path(args.out) if args.out else CACHE_DIR / f'papagei_chunks_{resolved_ds}.npz'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        h15=h15_pad,
        chunk_embs=emb_pad,
        chunk_aux=aux_pad,
        chunk_sqi=sqi_pad,
        chunk_mask=mask,
        demographics=demos_arr,
        targets=np.asarray(targets, dtype=np.float32),
        groups=np.asarray(groups, dtype=str),
        sessions=np.asarray(sessions, dtype=str),
        meta_json=np.asarray(json.dumps(meta)),
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f'Saved {out_path} ({size_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s')


if __name__ == '__main__':
    main()
