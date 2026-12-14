"""CMU MOMENT-1 bidirectional masked time-series foundation encoder (512 steps)."""

from __future__ import annotations

import numpy as np

from signal_utils import (
    pool_by_owner,
    prepare_chunked_segments,
    prepare_squashed_segments,
)

NAME = 'moment'
DEFAULT_CHECKPOINT = 'AutonLab/MOMENT-1-small'
CHUNK_LEN = 512


def extract(
    signals_nct: np.ndarray,
    *,
    eff_fs: float,
    checkpoint: str,
    batch_size: int,
    device: str,
    args,
) -> tuple[np.ndarray, np.ndarray, dict]:
    try:
        import torch
        from momentfm import MOMENTPipeline
    except ImportError as exc:
        raise SystemExit(
            f'Failed to import MOMENT ({exc}). Install without downgrading torch/transformers:\n'
            '  python -m pip install --no-deps momentfm'
        ) from exc

    n_samples = signals_nct.shape[0]
    if args.chunk_seconds > 0:
        target_fs = CHUNK_LEN / float(args.chunk_seconds)
        chunks_mcl, owner_idx = prepare_chunked_segments(
            signals_nct, fs_orig=eff_fs, fs_target=target_fs, chunk_len=CHUNK_LEN
        )
    else:
        chunks_mcl, owner_idx, target_fs = prepare_squashed_segments(
            signals_nct, chunk_len=CHUNK_LEN, fs_orig=eff_fs
        )

    print(
        f'Running MOMENT ({checkpoint}) on {len(chunks_mcl)} x {CHUNK_LEN}-step chunks '
        f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={device}'
    )

    model = MOMENTPipeline.from_pretrained(checkpoint, model_kwargs={'task_name': 'embedding'})
    model.init()
    model.to(device)
    model.eval()

    n_channels = chunks_mcl.shape[1]
    per_ch_embs = []
    with torch.inference_mode():
        for ch in range(n_channels):
            x_ch = chunks_mcl[:, ch : ch + 1, :]
            embs_list = []
            total = len(x_ch)
            for start in range(0, total, batch_size):
                batch = torch.from_numpy(x_ch[start : start + batch_size]).to(device)
                out = model(x_enc=batch)
                emb = out.embeddings
                if emb.ndim == 3:
                    emb = emb.mean(dim=1)
                embs_list.append(emb.detach().cpu().numpy().astype(np.float32))
                if total >= 500 and ((start // batch_size) % 20 == 0):
                    print(f'  MOMENT progress: {min(start + batch_size, total)}/{total} chunks', flush=True)
            per_ch_embs.append(np.concatenate(embs_list, axis=0))

    chunk_embs = np.concatenate(per_ch_embs, axis=1)
    embs = pool_by_owner(chunk_embs, owner_idx, n_samples)
    aux_pooled = np.zeros((n_samples, 0), dtype=np.float32)
    extra_meta = {
        'chunks_per_recording': float(len(chunks_mcl) / n_samples),
        'signal_length': CHUNK_LEN,
        'target_fs': float(target_fs),
    }
    return embs, aux_pooled, extra_meta
