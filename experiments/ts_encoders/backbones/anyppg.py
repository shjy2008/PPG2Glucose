"""AnyPPG (KDD 2026 Oral, ECG-guided PPG FM, 10s @ 125 Hz, 512-dim) extractor.

Repo   : https://github.com/PKUDigitalHealth/AnyPPG
Weights: bundled directly in repo at ``load_anyppg/anyppg_ckpt.pth`` (~16.4 MB).

Pretraining overlap note:
  Pretrained on >100k hours of paired PPG/ECG including CFS, HSP, MC-MED, MESA,
  and PulseDB (PulseDB includes VitalDB & MIMIC subsets, without glucose labels).
  Treat VitalDB as potential unlabeled pretraining overlap; IPS-PPG and MUST
  are completely unseen cohorts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from signal_utils import (
    CACHE_DIR,
    butter_bandpass,
    pool_by_owner,
    prepare_chunked_segments,
)

NAME = 'anyppg'
DEFAULT_REPO = CACHE_DIR / 'anyppg_repo'
DEFAULT_CHECKPOINT = str(DEFAULT_REPO / 'load_anyppg' / 'anyppg_ckpt.pth')
NATIVE_FS = 125.0
CHUNK_LEN = 1250


def extract(
    signals_nct: np.ndarray,
    *,
    eff_fs: float,
    checkpoint: str,
    batch_size: int,
    device: str,
    args,
) -> tuple[np.ndarray, np.ndarray, dict]:
    import torch

    repo_path = Path(args.anyppg_repo)
    ckpt_path = Path(checkpoint)
    if not repo_path.is_dir():
        raise SystemExit(
            f'AnyPPG repo not found at {repo_path}. Clone it with:\n'
            f'  git clone --depth 1 https://github.com/PKUDigitalHealth/AnyPPG.git {repo_path}'
        )
    if not ckpt_path.is_file():
        fallback = repo_path / 'load_anyppg' / 'anyppg_ckpt.pth'
        if fallback.is_file():
            ckpt_path = fallback
        else:
            raise SystemExit(
                f'AnyPPG weights not found at {ckpt_path}. Re-clone PKUDigitalHealth/AnyPPG:\n'
                f'  git clone --depth 1 https://github.com/PKUDigitalHealth/AnyPPG.git {repo_path}'
            )

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    from load_anyppg.encoder import load_anyppg_encoder

    model = load_anyppg_encoder(checkpoint=ckpt_path, device=device)
    model.eval()

    filter_fn = (lambda x, fs: butter_bandpass(x, fs, low_hz=0.5, high_hz=8.0, order=4)) if args.anyppg_filter else None
    n_samples = signals_nct.shape[0]
    chunks_mcl, owner_idx = prepare_chunked_segments(
        signals_nct,
        fs_orig=eff_fs,
        fs_target=NATIVE_FS,
        chunk_len=CHUNK_LEN,
        filter_fn=filter_fn,
    )
    print(
        f'Running AnyPPG ({ckpt_path}) on {len(chunks_mcl)} x 10s@125Hz chunks '
        f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={device}'
    )

    n_channels = chunks_mcl.shape[1]
    per_ch_embs = []
    with torch.inference_mode():
        for ch in range(n_channels):
            x_ch = chunks_mcl[:, ch : ch + 1, :]  # (M, 1, 1250)
            embs_list = []
            total = len(x_ch)
            for start in range(0, total, batch_size):
                batch = torch.from_numpy(x_ch[start : start + batch_size]).to(device=device, dtype=torch.float32)
                out = model(batch)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                if out.ndim == 3:
                    out = out.mean(dim=-1)
                embs_list.append(out.float().detach().cpu().numpy().astype(np.float32))
                if total >= 2000 and ((start // batch_size) % 25 == 0):
                    print(f'  AnyPPG progress: {min(start + batch_size, total)}/{total} chunks', flush=True)
            per_ch_embs.append(np.concatenate(embs_list, axis=0))

    chunk_embs = np.concatenate(per_ch_embs, axis=1)
    embs = pool_by_owner(chunk_embs, owner_idx, n_samples)
    aux_pooled = np.zeros((n_samples, 0), dtype=np.float32)
    extra_meta = {
        'chunks_per_recording': float(len(chunks_mcl) / n_samples),
        'signal_length': CHUNK_LEN,
        'target_fs': float(NATIVE_FS),
        'anyppg_filter': bool(args.anyppg_filter),
    }
    return embs, aux_pooled, extra_meta
