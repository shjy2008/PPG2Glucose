"""Amazon Chronos-3 encoder-only patch TSFM (default: ``amazon/chronos-3-mini``, 46M)."""

from __future__ import annotations

import numpy as np

from signal_utils import (
    ensure_chronos_compat,
    pool_by_owner,
    prepare_chunked_segments,
    prepare_squashed_segments,
)

NAME = 'chronos3'
DEFAULT_CHECKPOINT = 'amazon/chronos-3-mini'


def extract(
    signals_nct: np.ndarray,
    *,
    eff_fs: float,
    checkpoint: str,
    batch_size: int,
    device: str,
    args,
) -> tuple[np.ndarray, np.ndarray, dict]:
    ensure_chronos_compat()
    try:
        import torch
        import transformers
        from packaging import version
        from chronos import Chronos3Pipeline
    except ImportError as exc:
        raise SystemExit(
            'chronos-forecasting>=3.0 is not installed. Install with:\n'
            '  python -m pip install --no-deps "chronos-forecasting>=3.0"'
        ) from exc

    chunk_len = int(args.chronos_chunk_len)
    pool = str(args.chronos_pool)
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
        f'Running Chronos-3 ({checkpoint}, pool={pool}) on {len(chunks_mcl)} x {chunk_len}-step chunks '
        f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={device}'
    )

    load_kwargs: dict = {'device_map': device}
    if version.parse(transformers.__version__) < version.parse('5.0.0'):
        load_kwargs['torch_dtype'] = torch.float32
    pipeline = Chronos3Pipeline.from_pretrained(checkpoint, **load_kwargs)
    model = pipeline.model
    model.eval()

    if pool == 'reg' and not model.chronos_config.use_reg_token:
        raise ValueError(f'Checkpoint {checkpoint} has use_reg_token=False; cannot use --chronos-pool reg.')

    n_channels = chunks_mcl.shape[1]
    per_ch_embs = []
    with torch.inference_mode():
        for ch in range(n_channels):
            x_ch = chunks_mcl[:, ch, :]  # (M, L)
            embs_list = []
            total = len(x_ch)
            for start in range(0, total, batch_size):
                batch = torch.from_numpy(x_ch[start : start + batch_size]).to(
                    device=model.device, dtype=torch.float32
                )
                # group_ids=None -> singleton_groups=True (zero cross-sample leakage & faster)
                hidden_states, embedding = model.encode(context=batch, group_ids=None)
                # Strip any prepended no-text/frame prefix tokens -> [context_patches, ([REG]), future_patch]
                series_h = hidden_states[:, -embedding.inputs_embeds.shape[1] :, :]
                n_ctx = embedding.patched_context_mask.shape[1]
                if pool == 'ctx_mean':
                    mask = embedding.patched_context_mask.to(series_h.dtype).unsqueeze(-1)
                    emb = (series_h[:, :n_ctx, :] * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                elif pool == 'reg':
                    emb = series_h[:, n_ctx, :]
                elif pool == 'all_mean':
                    emb = series_h.mean(dim=1)
                else:
                    raise ValueError(f'Unknown Chronos-3 pool mode: {pool}')
                embs_list.append(emb.float().detach().cpu().numpy().astype(np.float32))
                if total >= 500 and ((start // batch_size) % 20 == 0):
                    print(f'  Chronos-3 progress: {min(start + batch_size, total)}/{total} chunks', flush=True)
            per_ch_embs.append(np.concatenate(embs_list, axis=0))

    chunk_embs = np.concatenate(per_ch_embs, axis=1)
    embs = pool_by_owner(chunk_embs, owner_idx, n_samples)
    aux_pooled = np.zeros((n_samples, 0), dtype=np.float32)
    extra_meta = {
        'chunks_per_recording': float(len(chunks_mcl) / n_samples),
        'signal_length': chunk_len,
        'target_fs': float(target_fs),
        'chronos_pool': pool,
    }
    return embs, aux_pooled, extra_meta
