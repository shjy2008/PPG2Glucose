"""Nokia Bell Labs PaPaGei-S (ResNet1DMoE, 10s @ 125 Hz, 512-dim) extractor.

Pretraining overlap note:
  Self-supervised pretrained on unlabeled VitalDB / MIMIC-III / MESA PPG
  (no glucose labels). Treat VitalDB as unlabeled pretraining overlap;
  IPS-PPG and MUST are completely unseen cohorts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from signal_utils import (
    CACHE_DIR,
    WEIGHTS_DIR,
    papagei_bandpass,
    pool_by_owner,
    prepare_chunked_segments,
)

NAME = 'papagei'
DEFAULT_REPO = CACHE_DIR / 'papagei_repo'
DEFAULT_CHECKPOINT = str(WEIGHTS_DIR / 'papagei_s.pt')
NATIVE_FS = 125.0
CHUNK_LEN = 1250


def prepare_chunks(signals_nct: np.ndarray, *, eff_fs: float, args) -> tuple[np.ndarray, np.ndarray, int, float]:
    filter_fn = papagei_bandpass if args.papagei_filter else None
    chunks_mcl, owner_idx = prepare_chunked_segments(
        signals_nct,
        fs_orig=eff_fs,
        fs_target=NATIVE_FS,
        chunk_len=CHUNK_LEN,
        filter_fn=filter_fn,
    )
    return chunks_mcl, owner_idx, CHUNK_LEN, NATIVE_FS


def extract_chunks(
    chunks_mcl: np.ndarray,
    *,
    checkpoint: str,
    batch_size: int,
    device: str,
    args,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    repo_path = Path(args.papagei_repo)
    ckpt_path = Path(checkpoint)
    if not repo_path.is_dir():
        raise SystemExit(
            f'PaPaGei repo not found at {repo_path}. Clone it with:\n'
            f'  git clone --depth 1 https://github.com/Nokia-Bell-Labs/papagei-foundation-model.git {repo_path}'
        )
    if not ckpt_path.is_file():
        raise SystemExit(
            f'PaPaGei weights not found at {ckpt_path}. Download papagei_s.pt from Zenodo 13983110:\n'
            f'  curl -fL "https://zenodo.org/records/13983110/files/papagei_s.pt?download=1" -o {ckpt_path}'
        )

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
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
    raw = torch.load(ckpt_path, map_location='cpu')
    sd = raw['state_dict'] if isinstance(raw, dict) and 'state_dict' in raw else raw
    sd = {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()

    n_channels = chunks_mcl.shape[1]
    per_ch_embs = []
    per_ch_aux = []
    with torch.inference_mode():
        for ch in range(n_channels):
            x_ch = chunks_mcl[:, ch : ch + 1, :]
            embs_list = []
            aux_list = []
            for start in range(0, len(x_ch), batch_size):
                batch = torch.from_numpy(x_ch[start : start + batch_size]).to(device)
                out_emb, out_moe1, out_moe2, _ = model(batch)
                embs_list.append(out_emb.detach().cpu().numpy().astype(np.float32))
                aux = torch.cat([out_moe1, out_moe2], dim=-1)
                aux_list.append(aux.detach().cpu().numpy().astype(np.float32))
                if len(x_ch) >= 2000 and ((start // batch_size) % 25 == 0):
                    print(
                        f'  PaPaGei progress: {min(start + batch_size, len(x_ch))}/{len(x_ch)} chunks',
                        flush=True,
                    )
            per_ch_embs.append(np.concatenate(embs_list, axis=0))
            per_ch_aux.append(np.concatenate(aux_list, axis=0))

    return np.concatenate(per_ch_embs, axis=1), np.concatenate(per_ch_aux, axis=1)


def extract(
    signals_nct: np.ndarray,
    *,
    eff_fs: float,
    checkpoint: str,
    batch_size: int,
    device: str,
    args,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n_samples = signals_nct.shape[0]
    chunks_mcl, owner_idx, chunk_len, target_fs = prepare_chunks(signals_nct, eff_fs=eff_fs, args=args)
    print(
        f'Running PaPaGei-S ({checkpoint}) on {len(chunks_mcl)} x 10s@125Hz chunks '
        f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={device}'
    )
    chunk_embs, chunk_aux = extract_chunks(
        chunks_mcl, checkpoint=checkpoint, batch_size=batch_size, device=device, args=args
    )
    embs = pool_by_owner(chunk_embs, owner_idx, n_samples)
    aux_pooled = pool_by_owner(chunk_aux, owner_idx, n_samples)
    extra_meta = {
        'chunks_per_recording': float(len(chunks_mcl) / n_samples),
        'signal_length': chunk_len,
        'target_fs': float(target_fs),
        'papagei_filter': bool(args.papagei_filter),
    }
    return embs, aux_pooled, extra_meta
