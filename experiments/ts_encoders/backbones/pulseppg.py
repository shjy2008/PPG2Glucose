"""Pulse-PPG (IMWUT 2025, field-trained smartwatch PPG FM, 50 Hz, 512-dim) extractor.

Repo   : https://github.com/maxxu05/pulseppg
Weights: Zenodo DOI 10.5281/zenodo.17270930 (record 17345536, pulseppg_model_weights.zip)

Pretraining overlap note:
  Pretrained exclusively on in-the-wild smartwatch PPG (MOODS 100-day study).
  ZERO overlap with clinical VitalDB, IPS-PPG, or MUST!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from signal_utils import (
    CACHE_DIR,
    pool_by_owner,
    prepare_chunked_segments,
    prepare_resampled_full_segments,
)

NAME = 'pulseppg'
DEFAULT_REPO = CACHE_DIR / 'pulseppg_repo'
DEFAULT_CHECKPOINT = str(DEFAULT_REPO / 'pulseppg' / 'experiments' / 'out' / 'pulseppg' / 'checkpoint_best.pkl')
NATIVE_FS = 50.0


def _resolve_checkpoint(checkpoint: str, repo_path: Path) -> Path:
    """Locate Pulse-PPG checkpoint file cleanly even if unpacked under a subfolder."""
    p = Path(checkpoint)
    if p.is_file():
        return p

    search_roots = []
    if p.is_dir():
        search_roots.append(p)
    if repo_path.is_dir():
        search_roots.append(repo_path)
    weights_sub = CACHE_DIR / 'weights' / 'pulseppg'
    if weights_sub.is_dir():
        search_roots.append(weights_sub)

    for root in search_roots:
        for pattern in ('*pulseppg*/checkpoint_best.pkl', 'checkpoint_best.pkl', '*.pkl', '*.pt', '*.pth'):
            matches = sorted(root.rglob(pattern))
            # Avoid picking MotifDist checkpoint when Pulse-PPG checkpoint is also present.
            preferred = [m for m in matches if 'motif' not in str(m).lower()]
            if preferred:
                return preferred[0]
            if matches:
                return matches[0]

    raise SystemExit(
        f'Pulse-PPG weights not found (checked {p} and {repo_path}). Download & unpack from Zenodo:\n'
        f'  git clone --depth 1 https://github.com/maxxu05/pulseppg.git {repo_path}\n'
        f'  cd {repo_path} && bash download_model.sh'
    )


def _extract_state_dict(raw) -> dict:
    if isinstance(raw, dict):
        for key in ('net', 'state_dict', 'trained_net', 'model_state_dict', 'model'):
            if key in raw and isinstance(raw[key], dict):
                sd = raw[key]
                break
        else:
            sd = raw
    else:
        raise ValueError(f'Unexpected Pulse-PPG checkpoint object type: {type(raw)}')
    return {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in sd.items()}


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

    repo_path = Path(args.pulseppg_repo)
    if not repo_path.is_dir():
        raise SystemExit(
            f'Pulse-PPG repo not found at {repo_path}. Clone it with:\n'
            f'  git clone --depth 1 https://github.com/maxxu05/pulseppg.git {repo_path}'
        )
    ckpt_path = _resolve_checkpoint(checkpoint, repo_path)

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    from pulseppg.nets.ResNet1D.ResNet1D_Net import Net

    # Exact architecture parameters from pulseppg/experiments/configs/PulsePPG_expconfigs.py
    model = Net(
        in_channels=1,
        base_filters=128,
        kernel_size=11,
        stride=2,
        groups=1,
        n_block=12,
        finalpool='max',
    )
    raw = torch.load(ckpt_path, map_location='cpu')
    sd = _extract_state_dict(raw)
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()

    n_samples = signals_nct.shape[0]
    if args.chunk_seconds > 0:
        chunk_len = max(64, int(round(NATIVE_FS * float(args.chunk_seconds))))  # 500 for 10s @ 50Hz
        chunks_mcl, owner_idx = prepare_chunked_segments(
            signals_nct,
            fs_orig=eff_fs,
            fs_target=NATIVE_FS,
            chunk_len=chunk_len,
            filter_fn=None,
        )
    else:
        chunks_mcl, owner_idx = prepare_resampled_full_segments(
            signals_nct,
            fs_orig=eff_fs,
            fs_target=NATIVE_FS,
            filter_fn=None,
        )
        chunk_len = int(chunks_mcl.shape[-1])

    print(
        f'Running Pulse-PPG ({ckpt_path}) on {len(chunks_mcl)} x {chunk_len}-step@50Hz chunks '
        f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={device}'
    )

    n_channels = chunks_mcl.shape[1]
    per_ch_embs = []
    with torch.inference_mode():
        for ch in range(n_channels):
            x_ch = chunks_mcl[:, ch : ch + 1, :]  # (M, 1, L)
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
                    print(f'  Pulse-PPG progress: {min(start + batch_size, total)}/{total} chunks', flush=True)
            per_ch_embs.append(np.concatenate(embs_list, axis=0))

    chunk_embs = np.concatenate(per_ch_embs, axis=1)
    embs = pool_by_owner(chunk_embs, owner_idx, n_samples)
    aux_pooled = np.zeros((n_samples, 0), dtype=np.float32)
    extra_meta = {
        'resolved_checkpoint': str(ckpt_path),
        'chunks_per_recording': float(len(chunks_mcl) / n_samples),
        'signal_length': int(chunk_len),
        'target_fs': float(NATIVE_FS),
    }
    return embs, aux_pooled, extra_meta
