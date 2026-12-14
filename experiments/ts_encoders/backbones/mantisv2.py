"""MantisV2 (ICML 2026 / arXiv:2602.17868, 4.2M, synthetic-pretrained TS FM) extractor.

Recommended official zero-shot representation configuration:
  - checkpoint         : ``paris-noah/MantisV2``
  - return_transf_layer: ``2`` (3rd transformer layer, 0-indexed)
  - output_token       : ``combined`` (concat[cls_token, mean_token] -> 512-dim)

Pretrained on synthetic CauKer2M time series (0% overlap with medical PPG datasets).
Calls ``network(batch)`` directly to avoid ``MantisTrainer``'s optional ``datasets`` import.
"""

from __future__ import annotations

import numpy as np

from signal_utils import (
    pool_by_owner,
    prepare_chunked_segments,
    prepare_squashed_segments,
)

NAME = 'mantisv2'
DEFAULT_CHECKPOINT = 'paris-noah/MantisV2'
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
        from mantis.architecture import MantisV2
    except ImportError as exc:
        raise SystemExit(
            'mantis-tsfm>=1.1.0 (with MantisV2) is not installed. Install with:\n'
            '  python -m pip install --no-deps "mantis-tsfm>=1.1.0" einops'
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

    layer = args.mantis_layer
    output_token = args.mantis_output_token
    print(
        f'Running MantisV2 ({checkpoint}, layer={layer}, token={output_token}) on '
        f'{len(chunks_mcl)} x {CHUNK_LEN}-step chunks ({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={device}'
    )

    network = MantisV2(
        device=device,
        return_transf_layer=layer,
        output_token=output_token,
    )
    network = network.from_pretrained(checkpoint)
    network.to(device)
    network.eval()

    n_channels = chunks_mcl.shape[1]
    per_ch_embs = []
    with torch.inference_mode():
        for ch in range(n_channels):
            x_ch = chunks_mcl[:, ch : ch + 1, :]  # (M, 1, 512)
            embs_list = []
            total = len(x_ch)
            for start in range(0, total, batch_size):
                batch = torch.from_numpy(x_ch[start : start + batch_size]).to(device=device, dtype=torch.float32)
                emb = network(batch)
                embs_list.append(emb.float().detach().cpu().numpy().astype(np.float32))
                if total >= 2000 and ((start // batch_size) % 25 == 0):
                    print(f'  MantisV2 progress: {min(start + batch_size, total)}/{total} chunks', flush=True)
            per_ch_embs.append(np.concatenate(embs_list, axis=0))

    chunk_embs = np.concatenate(per_ch_embs, axis=1)
    embs = pool_by_owner(chunk_embs, owner_idx, n_samples)
    aux_pooled = np.zeros((n_samples, 0), dtype=np.float32)
    extra_meta = {
        'chunks_per_recording': float(len(chunks_mcl) / n_samples),
        'signal_length': CHUNK_LEN,
        'target_fs': float(target_fs),
        'mantis_layer': int(layer),
        'mantis_output_token': str(output_token),
    }
    return embs, aux_pooled, extra_meta
