"""Mistral AI Timestral patch TSFM (default: ``mistralai/Timestral-28M``, 384-dim)."""

from __future__ import annotations

import numpy as np

from signal_utils import (
    pool_by_owner,
    prepare_chunked_segments,
    prepare_squashed_segments,
)

NAME = 'timestral'
DEFAULT_CHECKPOINT = 'mistralai/Timestral-28M'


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
        from timestral.layers import TwoStreamMask
        from timestral.loading import load_model
        from timestral.masks import (
            build_forecast_positions,
            build_forecast_time_mask,
            build_two_stream_variate_mask,
            compute_enc_key_validity,
            group_first_observed_patch,
        )
    except ImportError as exc:
        raise SystemExit(
            f'Failed to import Timestral ({exc}). Install with:\n'
            '  python -m pip install --no-deps git+https://github.com/mistralai/timestral.git'
        ) from exc

    pool = str(args.tsfm_pool)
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
        f'Running Timestral ({checkpoint}, pool={pool}) on {len(chunks_mcl)} x {chunk_len}-step chunks '
        f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={device}'
    )

    model = load_model(checkpoint, device=device, dtype=torch.float32)
    model.eval()
    c = model.config
    ps = int(c.patch_size)

    n_channels = chunks_mcl.shape[1]
    per_ch_embs = []
    with torch.inference_mode():
        for ch in range(n_channels):
            x_ch = chunks_mcl[:, ch, :]  # (M, L)
            seq_len = x_ch.shape[1]
            rem = seq_len % ps
            pad_left = (ps - rem) if rem else 0
            ll = (seq_len + pad_left) // ps
            h_patches = 1

            embs_list = []
            total = len(x_ch)
            for start in range(0, total, batch_size):
                batch_np = x_ch[start : start + batch_size]
                batch = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32)
                rows = batch.shape[0]
                if pad_left > 0:
                    batch = torch.cat(
                        [torch.zeros((rows, pad_left), device=device, dtype=torch.float32), batch],
                        dim=1,
                    )
                    observed = torch.cat(
                        [
                            torch.zeros((rows, pad_left), device=device, dtype=torch.bool),
                            torch.ones((rows, seq_len), device=device, dtype=torch.bool),
                        ],
                        dim=1,
                    )
                else:
                    observed = torch.ones((rows, seq_len), device=device, dtype=torch.bool)

                group_ids = torch.arange(rows, device=device, dtype=torch.long)
                scaled, _, _ = model.scale(batch, observed)
                x_enc = model.representation(scaled, observed)
                x_dec = model.representation.forecast_tokens(rows, h_patches)

                obs_per_patch = observed.unflatten(-1, (ll, ps)).any(dim=-1)
                key_valid = compute_enc_key_validity(obs_per_patch, c.attend_missing_patches)
                time_mask = build_forecast_time_mask(ll, h_patches, key_valid, batch.device)
                variate_mask = build_two_stream_variate_mask(group_ids, key_valid, h_patches)
                unique_ids, inverse = torch.unique(group_ids, return_inverse=True)
                first_obs = group_first_observed_patch(obs_per_patch, inverse, unique_ids.numel())[inverse]
                positions = build_forecast_positions(ll, h_patches, first_obs)

                x_all = torch.cat([x_enc, x_dec], dim=1)
                mask = TwoStreamMask(mask=time_mask, enc_len=ll) if c.split_context_horizon_attn else time_mask
                hidden = model.transformer(x_all, mask, variate_mask, positions)  # (B, ll + 1, d_model)

                if pool == 'ctx_mean':
                    valid = obs_per_patch.to(hidden.dtype).unsqueeze(-1)
                    emb = (hidden[:, :ll, :] * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
                elif pool == 'last':
                    emb = hidden[:, ll - 1, :]
                elif pool == 'dec':
                    emb = hidden[:, ll, :]
                else:
                    raise ValueError(f'Unknown Timestral pool mode: {pool}')
                embs_list.append(emb.float().detach().cpu().numpy().astype(np.float32))
                if total >= 500 and ((start // batch_size) % 20 == 0):
                    print(f'  Timestral progress: {min(start + batch_size, total)}/{total} chunks', flush=True)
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
