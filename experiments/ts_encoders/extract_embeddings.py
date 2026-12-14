"""Extract and cache frozen PPG embeddings from pretrained time-series / PPG encoders.

Modular layout (one file per model):
  - ``signal_utils.py``          : shared resampling, filtering, chunking, pooling & compat shims
  - ``backbones/papagei.py``     : Nokia Bell Labs PaPaGei-S (10s @ 125 Hz, 512-d)
  - ``backbones/pulseppg.py``    : Pulse-PPG field-trained smartwatch FM (50 Hz, 512-d, 0% VitalDB overlap)
  - ``backbones/anyppg.py``      : AnyPPG ECG-guided PPG FM (10s @ 125 Hz, 512-d)
  - ``backbones/moment.py``      : CMU MOMENT-1 bidirectional masked TS encoder (512 steps)
  - ``backbones/mantis.py``      : Mantis-8M contrastive TS encoder (512 steps)
  - ``backbones/mantisv2.py``    : MantisV2 synthetic-pretrained TS encoder (layer 2 + combined -> 512-d)
  - ``backbones/chronos2.py``    : Amazon Chronos-2 encoder-only patch TSFM (120M)
  - ``backbones/chronos3.py``    : Amazon Chronos-3 encoder-only patch TSFM (46M mini)
  - ``backbones/timesfm3.py``    : Google TimesFM-3.0 multivariate patch TSFM (330M, 1280-d)
  - ``backbones/timestral.py``   : Mistral Timestral patch TSFM (28M, 384-d)

Examples (run from ``code/``):
  python experiments/ts_encoders/extract_embeddings.py --encoder chronos2 --dataset IPS
  python experiments/ts_encoders/extract_embeddings.py --encoder mantisv2 --dataset IPS
  python experiments/ts_encoders/extract_embeddings.py --encoder pulseppg --dataset IPS
  python experiments/ts_encoders/extract_embeddings.py --encoder anyppg   --dataset IPS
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

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
_TABULAR_DIR = _REPO_ROOT / 'experiments' / 'tabular'
for _p in (str(_THIS_DIR), str(_REPO_ROOT), str(_TABULAR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import data_loader  # noqa: E402
from config import (  # noqa: E402
    DEFAULT_VITALDB_PPG_SECONDS,
    basic_feature_keys,
    ppg_sampling_rate,
    resolve_config_dataset,
)
from waveform_train import as_nct  # noqa: E402

import signal_utils as _su  # noqa: E402
from backbones import ENCODER_REGISTRY, SUPPORTED_ENCODERS  # noqa: E402
from backbones import anyppg as _anyppg_mod  # noqa: E402
from backbones import papagei as _papagei_mod  # noqa: E402
from backbones import pulseppg as _pulseppg_mod  # noqa: E402

# Backward-compatible re-exports used by ``experiments/proposed/extract_chunk_cache.py``
CACHE_DIR = _su.CACHE_DIR
DEFAULT_PAPAGEI_REPO = _papagei_mod.DEFAULT_REPO
DEFAULT_PAPAGEI_WEIGHTS = Path(_papagei_mod.DEFAULT_CHECKPOINT)
DEFAULT_PULSEPPG_REPO = _pulseppg_mod.DEFAULT_REPO
DEFAULT_ANYPPG_REPO = _anyppg_mod.DEFAULT_REPO

_zscore_1d = _su.zscore_1d
_papagei_bandpass = _su.papagei_bandpass
_resample_1d = _su.resample_1d
_chunk_signal = _su.chunk_signal
_prepare_chunked_segments = _su.prepare_chunked_segments
_pool_by_owner = _su.pool_by_owner
_ensure_chronos3_compat = _su.ensure_chronos_compat
_ensure_torch_rmsnorm_compat = _su.ensure_torch_rmsnorm_compat


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Extract frozen PPG embeddings from pretrained TS/PPG encoders.'
    )
    p.add_argument(
        '--encoder',
        choices=SUPPORTED_ENCODERS,
        required=True,
        help='Pretrained encoder backbone (one module per model under backbones/)',
    )
    p.add_argument(
        '--checkpoint',
        default=None,
        help='HuggingFace model id or local checkpoint path (defaults per encoder)',
    )
    p.add_argument('--dataset', default='IPS', help='IPS, MUST, vitaldb, Hb_PPG, or a path')
    p.add_argument('--ppg-seconds', type=float, default=None)
    p.add_argument('--window-seconds', type=float, default=0.0)
    p.add_argument('--max-samples', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--device', default='auto', help='auto, cpu, cuda, or mps')
    p.add_argument(
        '--chunk-seconds',
        type=float,
        default=10.0,
        help='Chunk length in seconds for pooling long recordings (default: 10.0; 0 = full recording)',
    )

    # PPG-FM repo & filter options
    p.add_argument(
        '--papagei-repo',
        default=str(DEFAULT_PAPAGEI_REPO),
        help='Path to cloned Nokia-Bell-Labs/papagei-foundation-model repo',
    )
    p.add_argument(
        '--papagei-filter',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Apply PaPaGei-S 0.5-12 Hz Chebyshev-II bandpass + 50ms smoothing (default: on)',
    )
    p.add_argument(
        '--pulseppg-repo',
        default=str(DEFAULT_PULSEPPG_REPO),
        help='Path to cloned maxxu05/pulseppg repo',
    )
    p.add_argument(
        '--anyppg-repo',
        default=str(DEFAULT_ANYPPG_REPO),
        help='Path to cloned PKUDigitalHealth/AnyPPG repo',
    )
    p.add_argument(
        '--anyppg-filter',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Apply AnyPPG 0.5-8 Hz Butterworth bandpass filter (default: on)',
    )

    # Mantis / MantisV2 options
    p.add_argument(
        '--mantis-layer',
        type=int,
        default=2,
        help='Intermediate transformer layer index for MantisV1/MantisV2 (0-indexed; default: 2 per paper)',
    )
    p.add_argument(
        '--mantis-output-token',
        choices=('cls_token', 'mean_token', 'combined'),
        default='combined',
        help='Token aggregation for MantisV1/MantisV2 (default: combined -> 512-d)',
    )

    # Chronos / TimesFM / Timestral options
    p.add_argument(
        '--chronos-pool',
        choices=('ctx_mean', 'all_mean', 'reg'),
        default='ctx_mean',
        help='Chronos-2/3 token pooling: ctx_mean (context patches), all_mean, or reg ([REG] token)',
    )
    p.add_argument(
        '--chronos-chunk-len',
        type=int,
        default=512,
        help='Samples per chunk for Chronos-2/3, TimesFM-3, Timestral (default: 512 = 51.2 Hz for 10s)',
    )
    p.add_argument(
        '--tsfm-pool',
        choices=('ctx_mean', 'last', 'dec'),
        default='ctx_mean',
        help='Hidden-state pooling for TimesFM-3 / Timestral: ctx_mean, last, or dec (Timestral only)',
    )

    p.add_argument(
        '--out',
        default=None,
        help='Output .npz path (default: experiments/ts_encoders/cache/<encoder>_<dataset>.npz)',
    )
    p.add_argument('--refresh-waveform-cache', action='store_true', default=False)
    return p


def main() -> None:
    t0 = time.perf_counter()
    args = build_parser().parse_args()
    spec = ENCODER_REGISTRY[args.encoder]

    common.require_torch_numpy(f'Encoder ({args.encoder})')
    resolved_device = common.resolve_device(args.device)
    resolved_ds = resolve_config_dataset(args.dataset)
    ppg_seconds = args.ppg_seconds
    if resolved_ds == 'vitaldb' and ppg_seconds is None:
        ppg_seconds = DEFAULT_VITALDB_PPG_SECONDS

    checkpoint = args.checkpoint or spec.default_checkpoint
    has_overlap = bool(spec.vitaldb_pretraining_overlap and resolved_ds == 'vitaldb')
    if has_overlap and spec.overlap_warning:
        print(spec.overlap_warning)

    native_fs = float(ppg_sampling_rate(args.dataset))
    signals, demos, targets, groups, sessions = data_loader.load_waveform_dataset(
        args.dataset,
        signal_length=0,
        include_basic=True,
        resample=False,
        max_samples=args.max_samples,
        return_groups=True,
        return_sessions=True,
        ppg_seconds=ppg_seconds,
        refresh_cache=args.refresh_waveform_cache,
        window_seconds=args.window_seconds,
    )
    signals_nct = as_nct(signals)
    print(
        f'Loaded {args.dataset} waveforms: shape={signals_nct.shape}, '
        f'eff_fs={native_fs:g} Hz (native={native_fs:g} Hz)'
    )

    embs, aux_pooled, extra_meta = spec.extract_fn(
        signals_nct,
        eff_fs=native_fs,
        checkpoint=checkpoint,
        batch_size=args.batch_size,
        device=resolved_device,
        args=args,
    )

    suffix = f'_w{args.window_seconds:g}' if args.window_seconds else ''
    out_path = Path(args.out) if args.out else CACHE_DIR / f'{args.encoder}_{resolved_ds}{suffix}.npz'
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        'encoder': args.encoder,
        'encoder_family': spec.family,
        'checkpoint': checkpoint,
        'dataset': args.dataset,
        'resolved_dataset': resolved_ds,
        'ppg_seconds': ppg_seconds,
        'window_seconds': args.window_seconds,
        'chunk_seconds': args.chunk_seconds,
        'embedding_dim': int(embs.shape[1]),
        'aux_dim': int(aux_pooled.shape[1]),
        'n_samples': int(embs.shape[0]),
        'demo_names': list(basic_feature_keys(args.dataset)),
        'pretraining_overlap_warning': has_overlap,
        **extra_meta,
    }
    np.savez_compressed(
        out_path,
        embeddings=embs.astype(np.float32),
        aux_morphology=aux_pooled.astype(np.float32),
        demographics=np.asarray(demos, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        groups=np.asarray(groups, dtype=str),
        sessions=np.asarray(sessions, dtype=str),
        meta_json=np.asarray(json.dumps(meta)),
    )
    print(f'Saved embeddings {embs.shape} to {out_path} in {time.perf_counter() - t0:.1f}s')


if __name__ == '__main__':
    main()
