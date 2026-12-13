"""Extract and cache frozen PPG embeddings from pretrained time-series / PPG encoders.

Decouples heavy backbone inference from downstream probing so cached ``.npz``
embeddings can be reused across Ridge, CatBoost, TabM, and TabICL under exact
LSPO / STTS / PAS / RTTS and cross-dataset OOD protocols.

Physiological windowing:
  Instead of squashing a 60-second recording into a single short context window
  (which distorts cardiac frequency), recordings longer than 10s are split into
  non-overlapping 10-second chunks at each encoder's native temporal resolution
  (125 Hz / 1250 steps for PaPaGei; 51.2 Hz / 512 steps for MOMENT/Mantis),
  encoded per chunk, and mean-pooled back to one embedding per recording.

Supported encoders:
  - ``papagei``  : Nokia Bell Labs PaPaGei-S (ResNet1DMoE, 512-dim, 10s @ 125 Hz;
                   NOTE: self-supervised pretrained on VitalDB/MIMIC/MESA ->
                   IPS & MUST are completely unseen cohorts; VitalDB has
                   unsupervised in-domain overlap without glucose labels!)
  - ``moment``   : CMU MOMENT-1 bidirectional masked transformer (512 steps)
  - ``mantis``   : Mantis-8M contrastive time-series encoder (512 steps)
  - ``chronos3`` : Amazon Chronos-3 encoder-only patch TSFM (default: chronos-3-mini,
                   512-dim; frozen context-patch pooling for linear/nonlinear probing)
  - ``timesfm3`` : Google TimesFM-3.0 multivariate patch TSFM (330M, 1280-dim;
                   pre-head StackedMixingTransformer hidden states)
  - ``timestral``: Mistral AI Timestral patch TSFM (default: Timestral-28M, 384-dim;
                   pre-head encoder/decoder transformer hidden states)

Examples (run from code/):
  python experiments/ts_encoders/extract_embeddings.py --encoder papagei --dataset IPS
  python experiments/ts_encoders/extract_embeddings.py --encoder papagei --dataset MUST
  python experiments/ts_encoders/extract_embeddings.py --encoder papagei --dataset vitaldb
  python experiments/ts_encoders/extract_embeddings.py --encoder moment  --dataset IPS
  python experiments/ts_encoders/extract_embeddings.py --encoder chronos3 --dataset IPS
  python experiments/ts_encoders/extract_embeddings.py --encoder timesfm3 --dataset IPS
  python experiments/ts_encoders/extract_embeddings.py --encoder timestral --dataset IPS
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction
from math import gcd
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    try:
        import torch as _torch  # noqa: F401
    except ImportError:
        pass

import numpy as np
from scipy.signal import cheby2, filtfilt, resample_poly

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
    ppg_sampling_rate,
    resolve_config_dataset,
)
from waveform_train import as_nct  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parent / 'cache'
DEFAULT_PAPAGEI_REPO = CACHE_DIR / 'papagei_repo'
DEFAULT_PAPAGEI_WEIGHTS = CACHE_DIR / 'weights' / 'papagei_s.pt'


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Extract frozen PPG embeddings from pretrained TS/PPG encoders.'
    )
    p.add_argument(
        '--encoder',
        choices=('papagei', 'moment', 'mantis', 'chronos3', 'timesfm3', 'timestral'),
        required=True,
        help='Pretrained encoder backbone',
    )
    p.add_argument(
        '--checkpoint',
        default=None,
        help='HuggingFace model id or local checkpoint path (defaults per encoder)',
    )
    p.add_argument(
        '--papagei-repo',
        default=str(DEFAULT_PAPAGEI_REPO),
        help='Path to cloned Nokia-Bell-Labs/papagei-foundation-model repo',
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
        help='Chunk length in seconds for pooling long recordings (default: 10.0; 0 = squash full)',
    )
    p.add_argument(
        '--papagei-filter',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Apply PaPaGei-S 0.5-12 Hz Chebyshev-II bandpass + 50ms smoothing (default: on)',
    )
    p.add_argument(
        '--chronos-pool',
        choices=('ctx_mean', 'all_mean', 'reg'),
        default='ctx_mean',
        help='Chronos-3 token pooling strategy: ctx_mean (context patches), all_mean, or reg ([REG] token)',
    )
    p.add_argument(
        '--chronos-chunk-len',
        type=int,
        default=512,
        help='Samples per chunk for Chronos-3 / TimesFM-3 / Timestral (default: 512 = 51.2 Hz for 10s chunks)',
    )
    p.add_argument(
        '--tsfm-pool',
        choices=('ctx_mean', 'last', 'dec'),
        default='ctx_mean',
        help='Hidden-state pooling for TimesFM-3 / Timestral: ctx_mean (default), last (final context patch), or dec (Timestral forecast token)',
    )
    p.add_argument(
        '--out',
        default=None,
        help='Output .npz path (default: experiments/ts_encoders/cache/<encoder>_<dataset>.npz)',
    )
    p.add_argument('--refresh-waveform-cache', action='store_true', default=False)
    return p


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mean = float(np.mean(x))
    std = float(np.std(x))
    if not np.isfinite(std) or std < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mean) / std).astype(np.float32)


def _papagei_bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    """Official PaPaGei-S filter: 4th-order Chebyshev-II 0.5-12 Hz + 50ms smoothing."""
    x = _zscore_1d(x).astype(np.float64)
    nyq = 0.5 * fs
    low = max(1e-4, 0.5 / nyq)
    high = min(0.99, 12.0 / nyq)
    if low < high and len(x) > 32:
        try:
            b, a = cheby2(4, 20, [low, high], btype='bandpass')
            x = filtfilt(b, a, x)
        except ValueError:
            pass
    win = max(1, int(round(0.05 * fs)))
    if win > 1 and len(x) >= win:
        kernel = np.ones(win, dtype=np.float64) / float(win)
        x = np.convolve(x, kernel, mode='same')
    return _zscore_1d(x)


def _resample_1d(x: np.ndarray, fs_orig: float, fs_target: float) -> np.ndarray:
    if abs(fs_orig - fs_target) < 1e-3:
        return np.asarray(x, dtype=np.float32)
    f_orig = Fraction(float(fs_orig)).limit_denominator(1000)
    f_targ = Fraction(float(fs_target)).limit_denominator(1000)
    lcm_den = np.lcm(f_orig.denominator, f_targ.denominator)
    n_orig = int(f_orig * lcm_den)
    n_targ = int(f_targ * lcm_den)
    g = gcd(n_orig, n_targ)
    up = n_targ // g
    down = n_orig // g
    return resample_poly(np.asarray(x, dtype=np.float64), up, down).astype(np.float32)


def _chunk_signal(x: np.ndarray, chunk_len: int) -> np.ndarray:
    """Split 1D signal into non-overlapping chunks of ``chunk_len``, center-padding if shorter."""
    n = len(x)
    if n < chunk_len:
        pad = chunk_len - n
        left = pad // 2
        right = pad - left
        return _zscore_1d(np.pad(x, (left, right), mode='constant'))[None, :]
    n_chunks = n // chunk_len
    trimmed = x[: n_chunks * chunk_len].reshape(n_chunks, chunk_len)
    return np.stack([_zscore_1d(row) for row in trimmed], axis=0)


def _prepare_chunked_segments(
    signals_nct: np.ndarray,
    *,
    fs_orig: float,
    fs_target: float,
    chunk_len: int,
    apply_papagei_filter: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert (N, C, T) recordings into flat (M, C, chunk_len) chunks + sample index map."""
    all_chunks = []
    owner_idx = []
    n_samples, n_channels, _ = signals_nct.shape

    for i in range(n_samples):
        per_ch_chunks = []
        for ch in range(n_channels):
            sig = signals_nct[i, ch]
            if apply_papagei_filter:
                sig = _papagei_bandpass(sig, fs_orig)
            sig_rs = _resample_1d(sig, fs_orig, fs_target)
            per_ch_chunks.append(_chunk_signal(sig_rs, chunk_len))
        min_chunks = min(c.shape[0] for c in per_ch_chunks)
        stacked = np.stack([c[:min_chunks] for c in per_ch_chunks], axis=1)  # (K, C, L)
        all_chunks.append(stacked)
        owner_idx.extend([i] * min_chunks)

    return np.concatenate(all_chunks, axis=0).astype(np.float32), np.asarray(owner_idx, dtype=np.int64)


def _pool_by_owner(chunk_embs: np.ndarray, owner_idx: np.ndarray, n_samples: int) -> np.ndarray:
    dim = chunk_embs.shape[1]
    out = np.zeros((n_samples, dim), dtype=np.float64)
    counts = np.zeros(n_samples, dtype=np.float64)
    np.add.at(out, owner_idx, chunk_embs)
    np.add.at(counts, owner_idx, 1.0)
    counts = np.maximum(counts, 1.0)[:, None]
    return (out / counts).astype(np.float32)


def _extract_papagei(
    chunks_mcl: np.ndarray,
    *,
    checkpoint: str,
    papagei_repo: str,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    repo_path = Path(papagei_repo)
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


def _extract_moment(
    chunks_mcl: np.ndarray,
    *,
    checkpoint: str,
    batch_size: int,
    device: str,
) -> np.ndarray:
    try:
        import torch
        from momentfm import MOMENTPipeline
    except ImportError as exc:
        raise SystemExit(
            'momentfm is not installed. Install without downgrading torch/transformers:\n'
            '  python -m pip install --no-deps momentfm'
        ) from exc

    model = MOMENTPipeline.from_pretrained(
        checkpoint,
        model_kwargs={'task_name': 'embedding'},
    )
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
    return np.concatenate(per_ch_embs, axis=1)


def _extract_mantis(
    chunks_mcl: np.ndarray,
    *,
    checkpoint: str,
    batch_size: int,
    device: str,
) -> np.ndarray:
    try:
        from mantis.architecture import Mantis8M
        from mantis.trainer import MantisTrainer
    except ImportError as exc:
        raise SystemExit(
            'mantis-tsfm is not installed. Install in a dedicated TS env:\n'
            '  pip install git+https://github.com/vfeofanov/mantis.git'
        ) from exc

    network = Mantis8M(device=device).from_pretrained(checkpoint)
    trainer = MantisTrainer(device=device, network=network)
    channel_embs = []
    for ch in range(chunks_mcl.shape[1]):
        x_ch = chunks_mcl[:, ch : ch + 1, :]
        z = trainer.transform(x_ch, batch_size=batch_size)
        channel_embs.append(np.asarray(z, dtype=np.float32))
    return np.concatenate(channel_embs, axis=1)


def _ensure_chronos3_compat() -> None:
    """Minimal compat shim so chronos-forecasting>=3.0 runs on torch 2.2 / transformers 4.x (e.g. macOS x86_64).

    Completely a no-op on modern Linux GPU stacks (torch>=2.7, transformers>=5.0).
    """
    import contextlib
    import types
    import torch
    import transformers
    import transformers.utils.generic as _tug

    if hasattr(torch, 'compiler') and not hasattr(torch.compiler, 'is_compiling'):
        torch.compiler.is_compiling = lambda: False  # type: ignore[attr-defined]
    if not hasattr(torch, 'OutOfMemoryError'):
        torch.OutOfMemoryError = getattr(torch.cuda, 'OutOfMemoryError', RuntimeError)  # type: ignore[attr-defined]
    if not hasattr(transformers, 'initialization'):
        _init = types.ModuleType('transformers.initialization')
        _init.normal_ = lambda t, mean=0.0, std=1.0: torch.nn.init.normal_(t, mean=mean, std=std)  # type: ignore[attr-defined]
        _init.zeros_ = lambda t: torch.nn.init.zeros_(t)  # type: ignore[attr-defined]
        _init.ones_ = lambda t: torch.nn.init.ones_(t)  # type: ignore[attr-defined]
        _init.copy_ = lambda t, v: t.copy_(v.to(device=t.device, dtype=t.dtype))  # type: ignore[attr-defined]
        transformers.initialization = _init  # type: ignore[attr-defined]
        sys.modules['transformers.initialization'] = _init
    if not hasattr(_tug, 'maybe_autocast'):
        @contextlib.contextmanager
        def _maybe_autocast(device_type='cuda', dtype=None, enabled=True, cache_enabled=None):
            if not enabled or device_type == 'mps':
                yield
            else:
                with torch.autocast(
                    device_type=device_type,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                ):
                    yield

        _tug.maybe_autocast = _maybe_autocast  # type: ignore[attr-defined]


def _extract_chronos3(
    chunks_mcl: np.ndarray,
    *,
    checkpoint: str,
    batch_size: int,
    device: str,
    pool: str = 'ctx_mean',
) -> np.ndarray:
    _ensure_chronos3_compat()
    try:
        import torch
        import transformers
        from packaging import version
        from chronos import Chronos3Pipeline
    except ImportError as exc:
        raise SystemExit(
            'chronos-forecasting>=3.0 is not installed. Install with:\n'
            '  pip install "chronos-forecasting>=3.0"  # or --no-deps on macOS x86_64'
        ) from exc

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
    return np.concatenate(per_ch_embs, axis=1)


def _ensure_torch_rmsnorm_compat() -> None:
    """Provide PyTorch 2.4+ nn.RMSNorm on older torch (e.g. macOS x86_64 torch 2.2.2)."""
    import torch
    from torch import nn

    if hasattr(nn, 'RMSNorm'):
        return

    class _CompatRMSNorm(nn.Module):
        def __init__(
            self,
            normalized_shape,
            eps: float | None = None,
            elementwise_affine: bool = True,
            device=None,
            dtype=None,
        ) -> None:
            super().__init__()
            if isinstance(normalized_shape, int):
                normalized_shape = (normalized_shape,)
            self.normalized_shape = tuple(normalized_shape)
            self.eps = eps
            self.elementwise_affine = elementwise_affine
            if elementwise_affine:
                self.weight = nn.Parameter(
                    torch.ones(self.normalized_shape, device=device, dtype=dtype)
                )
            else:
                self.register_parameter('weight', None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            eps = torch.finfo(x.dtype).eps if self.eps is None else self.eps
            dims = tuple(range(-len(self.normalized_shape), 0))
            xf = x.float()
            out = (xf * torch.rsqrt(xf.pow(2).mean(dims, keepdim=True) + eps)).to(x.dtype)
            return out * self.weight if self.weight is not None else out

    nn.RMSNorm = _CompatRMSNorm  # type: ignore[attr-defined]


def _extract_timesfm3(
    chunks_mcl: np.ndarray,
    *,
    checkpoint: str,
    batch_size: int,
    device: str,
    pool: str = 'ctx_mean',
) -> np.ndarray:
    _ensure_torch_rmsnorm_compat()
    try:
        import torch
        from timesfm3.torch.model import TimesFM3Torch
    except ImportError as exc:
        raise SystemExit(
            'timesfm>=3.0 is not installed. Install with:\n'
            '  pip install "timesfm>=3.0"  # or --no-deps on macOS x86_64'
        ) from exc

    if pool not in ('ctx_mean', 'last'):
        raise ValueError(f'TimesFM-3 supports --tsfm-pool ctx_mean or last, got {pool!r}')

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
    return np.concatenate(per_ch_embs, axis=1)


def _extract_timestral(
    chunks_mcl: np.ndarray,
    *,
    checkpoint: str,
    batch_size: int,
    device: str,
    pool: str = 'ctx_mean',
) -> np.ndarray:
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
            'timestral is not installed. Install with:\n'
            '  pip install git+https://github.com/mistralai/timestral.git  # or --no-deps on macOS x86_64'
        ) from exc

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
    return np.concatenate(per_ch_embs, axis=1)


def main() -> None:
    t0 = time.perf_counter()
    args = build_parser().parse_args()
    common.require_torch_numpy(f'Encoder ({args.encoder})')
    resolved_device = common.resolve_device(args.device)
    resolved_ds = resolve_config_dataset(args.dataset)
    ppg_seconds = args.ppg_seconds
    if resolved_ds == 'vitaldb' and ppg_seconds is None:
        ppg_seconds = DEFAULT_VITALDB_PPG_SECONDS

    default_ckpts = {
        'papagei': str(DEFAULT_PAPAGEI_WEIGHTS),
        'moment': 'AutonLab/MOMENT-1-small',
        'mantis': 'paris-noah/Mantis-8M',
        'chronos3': 'amazon/chronos-3-mini',
        'timesfm3': 'google/timesfm-3.0-pytorch',
        'timestral': 'mistralai/Timestral-28M',
    }
    checkpoint = args.checkpoint or default_ckpts[args.encoder]

    if args.encoder == 'papagei' and resolved_ds == 'vitaldb':
        print(
            'WARNING: PaPaGei was self-supervised pretrained on VitalDB (without glucose labels). '
            'Treat VitalDB as unlabeled in-domain pretraining overlap; '
            'IPS and MUST are completely unseen cohorts.'
        )

    native_fs = float(ppg_sampling_rate(args.dataset))
    load_len = 0
    load_resample = False
    eff_fs = native_fs

    signals, demos, targets, groups, sessions = data_loader.load_waveform_dataset(
        args.dataset,
        signal_length=load_len,
        include_basic=True,
        resample=load_resample,
        max_samples=args.max_samples,
        return_groups=True,
        return_sessions=True,
        ppg_seconds=ppg_seconds,
        refresh_cache=args.refresh_waveform_cache,
        window_seconds=args.window_seconds,
    )
    signals_nct = as_nct(signals)
    n_samples = signals_nct.shape[0]
    print(
        f'Loaded {args.dataset} waveforms: shape={signals_nct.shape}, '
        f'eff_fs={eff_fs:g} Hz (native={native_fs:g} Hz)'
    )

    if args.encoder == 'papagei':
        chunk_len = 1250
        target_fs = 125.0
        chunks_mcl, owner_idx = _prepare_chunked_segments(
            signals_nct,
            fs_orig=eff_fs,
            fs_target=target_fs,
            chunk_len=chunk_len,
            apply_papagei_filter=args.papagei_filter,
        )
        print(
            f'Running PaPaGei-S ({checkpoint}) on {len(chunks_mcl)} x 10s@125Hz chunks '
            f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={resolved_device}'
        )
        chunk_embs, chunk_aux = _extract_papagei(
            chunks_mcl,
            checkpoint=checkpoint,
            papagei_repo=args.papagei_repo,
            batch_size=args.batch_size,
            device=resolved_device,
        )
        embs = _pool_by_owner(chunk_embs, owner_idx, n_samples)
        aux_pooled = _pool_by_owner(chunk_aux, owner_idx, n_samples)
    else:
        # MOMENT / Mantis native sequence length = 512; TSFMs configurable (default 512).
        chunk_len = (
            int(args.chronos_chunk_len)
            if args.encoder in ('chronos3', 'timesfm3', 'timestral')
            else 512
        )
        if args.chunk_seconds > 0:
            target_fs = chunk_len / float(args.chunk_seconds)  # 51.2 Hz for 10s chunks @ 512
            chunks_mcl, owner_idx = _prepare_chunked_segments(
                signals_nct,
                fs_orig=eff_fs,
                fs_target=target_fs,
                chunk_len=chunk_len,
                apply_papagei_filter=False,
            )
        else:
            # Squash entire recording to chunk_len points.
            target_fs = chunk_len / (signals_nct.shape[-1] / eff_fs)
            res = np.zeros((n_samples, signals_nct.shape[1], chunk_len), dtype=np.float32)
            for i in range(n_samples):
                for ch in range(signals_nct.shape[1]):
                    x = signals_nct[i, ch]
                    idx = np.linspace(0, len(x) - 1, chunk_len)
                    res[i, ch] = _zscore_1d(np.interp(idx, np.arange(len(x)), x))
            chunks_mcl = res
            owner_idx = np.arange(n_samples, dtype=np.int64)

        print(
            f'Running {args.encoder} ({checkpoint}) on {len(chunks_mcl)} x {chunk_len}-step chunks '
            f'({len(chunks_mcl) / n_samples:.1f} chunks/rec), device={resolved_device}'
        )
        if args.encoder == 'moment':
            chunk_embs = _extract_moment(
                chunks_mcl,
                checkpoint=checkpoint,
                batch_size=args.batch_size,
                device=resolved_device,
            )
        elif args.encoder == 'chronos3':
            chunk_embs = _extract_chronos3(
                chunks_mcl,
                checkpoint=checkpoint,
                batch_size=args.batch_size,
                device=resolved_device,
                pool=args.chronos_pool,
            )
        elif args.encoder == 'timesfm3':
            chunk_embs = _extract_timesfm3(
                chunks_mcl,
                checkpoint=checkpoint,
                batch_size=args.batch_size,
                device=resolved_device,
                pool=args.tsfm_pool,
            )
        elif args.encoder == 'timestral':
            chunk_embs = _extract_timestral(
                chunks_mcl,
                checkpoint=checkpoint,
                batch_size=args.batch_size,
                device=resolved_device,
                pool=args.tsfm_pool,
            )
        else:
            chunk_embs = _extract_mantis(
                chunks_mcl,
                checkpoint=checkpoint,
                batch_size=args.batch_size,
                device=resolved_device,
            )
        embs = _pool_by_owner(chunk_embs, owner_idx, n_samples)
        aux_pooled = np.zeros((n_samples, 0), dtype=np.float32)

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
        'chunk_seconds': args.chunk_seconds,
        'chunks_per_recording': float(len(chunks_mcl) / n_samples),
        'signal_length': chunk_len,
        'target_fs': float(target_fs),
        'embedding_dim': int(embs.shape[1]),
        'aux_dim': int(aux_pooled.shape[1]),
        'n_samples': int(embs.shape[0]),
        'demo_names': list(basic_feature_keys(args.dataset)),
        'pretraining_overlap_warning': bool(args.encoder == 'papagei' and resolved_ds == 'vitaldb'),
    }
    if args.encoder == 'chronos3':
        meta['chronos_pool'] = args.chronos_pool
    elif args.encoder in ('timesfm3', 'timestral'):
        meta['tsfm_pool'] = args.tsfm_pool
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
