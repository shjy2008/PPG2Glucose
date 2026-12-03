"""Extract and cache frozen PPG embeddings from pretrained time-series / PPG encoders.

Decoupling embedding extraction from downstream regression lets you:
  1. Isolate heavy PyTorch / HuggingFace encoder dependencies from tabular models.
  2. Reuse cached ``.npz`` embeddings across Ridge, CatBoost, TabM, TabICL,
     and across LSPO / STTS / PAS / OOD without re-running the backbone.

Supported encoders:
  - ``moment``  : CMU MOMENT bidirectional masked transformer (512-step input)
  - ``mantis``  : Mantis-8M contrastive time-series encoder (512-step input)
  - ``papagei`` : PaPaGei PPG foundation encoder (10s @ 125 Hz = 1250 steps;
                  NOTE: pretrained on VitalDB/MIMIC/MESA -> clean OOD on IPS/MUST,
                  unsupervised in-domain overlap on VitalDB!)

Examples (run from code/):
  python experiments/ts_encoders/extract_embeddings.py --encoder moment --dataset IPS
  python experiments/ts_encoders/extract_embeddings.py --encoder moment --dataset MUST
  python experiments/ts_encoders/extract_embeddings.py --encoder moment --dataset vitaldb --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform == 'darwin':
    # Pre-import torch before sklearn/scipy so PyTorch initializes OpenMP cleanly
    # with full CPU threads instead of segfaulting against sklearn's libomp.
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    try:
        import torch as _torch  # noqa: F401
    except ImportError:
        pass

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
for _p in (str(_REPO_ROOT), str(_TABULAR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import data_loader  # noqa: E402
from config import (  # noqa: E402
    DEFAULT_VITALDB_PPG_SECONDS,
    basic_feature_keys,
    resolve_config_dataset,
)
from waveform_train import as_nct, normalize_signals_per_sample  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parent / 'cache'


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Extract frozen PPG embeddings from pretrained TS/PPG encoders.'
    )
    p.add_argument(
        '--encoder',
        choices=('moment', 'mantis', 'papagei'),
        required=True,
        help='Pretrained encoder backbone',
    )
    p.add_argument(
        '--checkpoint',
        default=None,
        help='Optional HuggingFace repo or local checkpoint path (defaults per encoder)',
    )
    p.add_argument('--dataset', default='IPS', help='IPS, MUST, vitaldb, Hb_PPG, or a path')
    p.add_argument('--ppg-seconds', type=float, default=None)
    p.add_argument('--window-seconds', type=float, default=0.0)
    p.add_argument('--max-samples', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--device', default='auto', help='auto, cpu, cuda, or mps')
    p.add_argument(
        '--out',
        default=None,
        help='Output .npz path (default: experiments/ts_encoders/cache/<encoder>_<dataset>.npz)',
    )
    p.add_argument('--refresh-waveform-cache', action='store_true', default=False)
    return p


def _extract_moment(signals_nct: np.ndarray, *, checkpoint: str, batch_size: int, device: str) -> np.ndarray:
    try:
        import torch
        from momentfm import MOMENTPipeline
    except ImportError as exc:
        raise SystemExit(
            'momentfm is not installed. Install in a dedicated TS env:\n'
            '  pip install momentfm'
        ) from exc

    model = MOMENTPipeline.from_pretrained(
        checkpoint,
        model_kwargs={'task_name': 'embedding'},
    )
    model.init()
    model.to(device)
    model.eval()

    embeddings = []
    with torch.no_grad():
        for start in range(0, len(signals_nct), batch_size):
            batch = torch.from_numpy(signals_nct[start : start + batch_size]).to(device)
            # MOMENT expects (B, C, 512) and returns output.embeddings of shape (B, D).
            out = model(x_enc=batch)
            emb = out.embeddings
            if emb.ndim == 3:
                emb = emb.mean(dim=1)
            embeddings.append(emb.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(embeddings, axis=0)


def _extract_mantis(signals_nct: np.ndarray, *, checkpoint: str, batch_size: int, device: str) -> np.ndarray:
    try:
        import torch
        from mantis.architecture import Mantis8M
        from mantis.trainer import MantisTrainer
    except ImportError as exc:
        raise SystemExit(
            'mantis-tsfm is not installed. Install in a dedicated TS env:\n'
            '  pip install git+https://github.com/vfeofanov/mantis.git'
        ) from exc

    network = Mantis8M(device=device).from_pretrained(checkpoint)
    trainer = MantisTrainer(device=device, network=network)
    # Single-channel or multi-channel: extract per channel then concatenate.
    channel_embs = []
    for ch in range(signals_nct.shape[1]):
        x_ch = signals_nct[:, ch : ch + 1, :]
        z = trainer.transform(x_ch, batch_size=batch_size)
        channel_embs.append(np.asarray(z, dtype=np.float32))
    return np.concatenate(channel_embs, axis=1)


def _extract_papagei(signals_nct: np.ndarray, *, checkpoint: str, batch_size: int, device: str) -> np.ndarray:
    raise SystemExit(
        'PaPaGei weights/backbone require cloning Nokia Bell Labs PaPaGei '
        '(https://github.com/Nokia-Bell-Labs/papagei-foundation-model) and pointing '
        '--checkpoint to its ResNet1DMoE .pth file. See experiments/ts_encoders/README.md '
        'for setup instructions (and note VitalDB unsupervised pretraining overlap).'
    )


def main() -> None:
    args = build_parser().parse_args()
    common.require_torch_numpy(f'Encoder ({args.encoder})')
    resolved_device = common.resolve_device(args.device)
    resolved_ds = resolve_config_dataset(args.dataset)
    ppg_seconds = args.ppg_seconds
    if resolved_ds == 'vitaldb' and ppg_seconds is None:
        ppg_seconds = DEFAULT_VITALDB_PPG_SECONDS

    default_ckpts = {
        'moment': 'AutonLab/MOMENT-1-small',
        'mantis': 'paris-noah/Mantis-8M',
        'papagei': 'papagei_s.pt',
    }
    checkpoint = args.checkpoint or default_ckpts[args.encoder]

    # MOMENT and Mantis expect 512-step inputs; PaPaGei expects 10s @ 125Hz = 1250.
    target_len = 1250 if args.encoder == 'papagei' else 512

    if args.encoder == 'papagei' and resolved_ds == 'vitaldb':
        print(
            'WARNING: PaPaGei was self-supervised pretrained on VitalDB (without glucose labels). '
            'Treat VitalDB results as in-domain unlabeled pretraining overlap; '
            'IPS and MUST are clean unseen cohorts.'
        )

    signals, demos, targets, groups, sessions = data_loader.load_waveform_dataset(
        args.dataset,
        signal_length=target_len,
        include_basic=True,
        resample=True,
        max_samples=args.max_samples,
        return_groups=True,
        return_sessions=True,
        ppg_seconds=ppg_seconds,
        refresh_cache=args.refresh_waveform_cache,
        window_seconds=args.window_seconds,
    )
    signals_nct = normalize_signals_per_sample(as_nct(signals))
    print(
        f'Extracting {args.encoder} ({checkpoint}) embeddings on {args.dataset}: '
        f'signals={signals_nct.shape}, device={resolved_device}'
    )

    if args.encoder == 'moment':
        embs = _extract_moment(
            signals_nct,
            checkpoint=checkpoint,
            batch_size=args.batch_size,
            device=resolved_device,
        )
    elif args.encoder == 'mantis':
        embs = _extract_mantis(
            signals_nct,
            checkpoint=checkpoint,
            batch_size=args.batch_size,
            device=resolved_device,
        )
    else:
        embs = _extract_papagei(
            signals_nct,
            checkpoint=checkpoint,
            batch_size=args.batch_size,
            device=resolved_device,
        )

    suffix = f'_w{args.window_seconds:g}' if args.window_seconds else ''
    out_path = Path(args.out) if args.out else CACHE_DIR / f'{args.encoder}_{resolved_ds}{suffix}.npz'
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        'encoder': args.encoder,
        'checkpoint': checkpoint,
        'dataset': args.dataset,
        'resolved_dataset': resolved_ds,
        'ppg_seconds': ppg_seconds,
        'window_seconds': args.window_seconds,
        'signal_length': target_len,
        'embedding_dim': int(embs.shape[1]),
        'n_samples': int(embs.shape[0]),
        'demo_names': list(basic_feature_keys(args.dataset)),
        'pretraining_overlap_warning': bool(args.encoder == 'papagei' and resolved_ds == 'vitaldb'),
    }
    np.savez_compressed(
        out_path,
        embeddings=embs.astype(np.float32),
        demographics=np.asarray(demos, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        groups=np.asarray(groups, dtype=str),
        sessions=np.asarray(sessions, dtype=str),
        meta_json=np.asarray(json.dumps(meta)),
    )
    print(f'Saved embeddings {embs.shape} to {out_path}')


if __name__ == '__main__':
    main()
