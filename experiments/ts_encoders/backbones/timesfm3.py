"""Google TimesFM-3.0 multivariate patch TSFM (330M, 1280-dim)."""

from __future__ import annotations

import numpy as np

from signal_utils import (
    ensure_torch_rmsnorm_compat,
    pool_by_owner,
    prepare_chunked_segments,
    prepare_squashed_segments,
)

NAME = 'timesfm3'
DEFAULT_CHECKPOINT = 'google/timesfm-3.0-pytorch'


def extract(
    signals_nct: np.ndarray,
    *,
    eff_fs: float,
    checkpoint: str,
    batch_size: int,
    device: str,
    args,
) -> tuple[np.ndarray, np.ndarray, dict]:
    ensure_torch_rmsnorm_compat()
    try:
        import torch
        from timesfm3.torch.model import TimesFM3Torch
    except ImportError as exc:
        raise SystemExit(
            f'Failed to import TimesFM-3 ({exc}). Install with:\n'
            '  python -m pip install --no-deps "timesfm>=3.0"'
        ) from exc

    pool = str(args.tsfm_pool)
    if pool not in ('ctx_mean', 'last'):
        raise ValueError(f'TimesFM-3 supports --tsfm-pool ctx_mean or last, got {pool!r}')

    chunk_len = int(args.chronos_chunk_len)
    n_samples = signals_nct.shape[0]
    if args.chunk_seconds > 0:
        target_fs = chunk_len / float(args.chunk_seconds)
        chunks_mcl, owner_idx = prepare_chunked_segments(
            signals_nct, fs_orig=eff_fs, fs_target=target_fs, chunk_len=chunk_len
        )
    else:
        chunks_mcl, owner_idx, target_fs = prepare_squashed_segments(
            signals_nct, chunk_len=chunk_len, fs_orig=eff_fs
        )

    print(
        f'Running TimesFM-3 ({checkpoint}, pool={pool}) on {len(chunks_mcl)} x {chunk_len}-step chunks '
        f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={device}'
    )

    model = TimesFM3Torch.from_pretrained(checkpoint)
    model.to(device)
    model.eval()
    patch_len = int(model.input_patch_len)

    n_channels = chunks_mcl.shape[1]
    per_ch_embs = []
    with torch.inference_mode():
        for ch in range(n_channels):
            x_ch = chunks_mcl[:, ch, :]  # (M, L)
            seq_len = x_ch.shape[1]
            rem = seq_len % patch_len
            pad_left = (patch_len - rem) if rem else 0
            n_patches = (seq_len + pad_left) // patch_len

            embs_list = []
            total = len(x_ch)
            for start in range(0, total, batch_size):
                batch_np = x_ch[start : start + batch_size]
                batch = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32)
                bsz = batch.shape[0]
                if pad_left > 0:
                    pad_vals = torch.zeros((bsz, pad_left), device=device, dtype=torch.float32)
                    batch = torch.cat([pad_vals, batch], dim=1)
                    mask_1d = torch.cat(
                        [
                            torch.ones((bsz, pad_left), device=device, dtype=torch.bool),
                            torch.zeros((bsz, seq_len), device=device, dtype=torch.bool),
                        ],
                        dim=1,
                    )
                else:
                    mask_1d = torch.zeros((bsz, seq_len), device=device, dtype=torch.bool)

                values = batch.view(bsz, 1, n_patches, patch_len)
                masks = mask_1d.view(bsz, 1, n_patches, patch_len)
                patch_is_target = torch.ones((bsz, 1, n_patches), device=device, dtype=torch.bool)

                _, transformer_input, transformer_patch_mask, _, _ = model._preprocess(
                    values, masks, patch_is_target
                )
                effective_patch_mask = torch.cumprod(transformer_patch_mask.int(), dim=2).bool()
                transformer_output, _, _ = model.transformer_stack(
                    transformer_input, effective_patch_mask
                )
                h = transformer_output[:, 0, :, :]  # (B, n_patches, d_model)
                if pool == 'ctx_mean':
                    valid = (~effective_patch_mask[:, 0, :]).to(h.dtype).unsqueeze(-1)
                    emb = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
                else:
                    emb = h[:, -1, :]
                embs_list.append(emb.float().detach().cpu().numpy().astype(np.float32))
                if total >= 500 and ((start // batch_size) % 10 == 0):
                    print(f'  TimesFM-3 progress: {min(start + batch_size, total)}/{total} chunks', flush=True)
            per_ch_embs.append(np.concatenate(embs_list, axis=0))

    chunk_embs = np.concatenate(per_ch_embs, axis=1)
    embs = pool_by_owner(chunk_embs, owner_idx, n_samples)
    aux_pooled = np.zeros((n_samples, 0), dtype=np.float32)
    extra_meta = {
        'chunks_per_recording': float(len(chunks_mcl) / n_samples),
        'signal_length': chunk_len,
        'target_fs': float(target_fs),
        'tsfm_pool': pool,
    }
    return embs, aux_pooled, extra_meta
