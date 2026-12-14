"""Shared signal preprocessing, chunking, pooling, and runtime compatibility utilities.

Used by all per-model extractors under ``experiments/ts_encoders/backbones/`` and
by the thin CLI entry point ``experiments/ts_encoders/extract_embeddings.py``.
"""

from __future__ import annotations

import contextlib
import sys
import types
from fractions import Fraction
from math import gcd
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy.signal import butter, cheby2, filtfilt, resample_poly

TS_ENCODERS_DIR = Path(__file__).resolve().parent
CACHE_DIR = TS_ENCODERS_DIR / 'cache'
WEIGHTS_DIR = CACHE_DIR / 'weights'


def zscore_1d(x: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance normalization for a 1D waveform."""
    x = np.asarray(x, dtype=np.float64)
    mean = float(np.mean(x))
    std = float(np.std(x))
    if not np.isfinite(std) or std < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mean) / std).astype(np.float32)


def papagei_bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    """Official PaPaGei-S filter: 4th-order Chebyshev-II 0.5-12 Hz + 50ms smoothing."""
    x = zscore_1d(x).astype(np.float64)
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
    return zscore_1d(x)


def butter_bandpass(x: np.ndarray, fs: float, low_hz: float = 0.5, high_hz: float = 8.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter + z-score (e.g. AnyPPG 0.5-8 Hz)."""
    x = zscore_1d(x).astype(np.float64)
    nyq = 0.5 * fs
    low = max(1e-4, low_hz / nyq)
    high = min(0.99, high_hz / nyq)
    if low < high and len(x) > 32:
        try:
            b, a = butter(order, [low, high], btype='bandpass')
            x = filtfilt(b, a, x)
        except ValueError:
            pass
    return zscore_1d(x)


def resample_1d(x: np.ndarray, fs_orig: float, fs_target: float) -> np.ndarray:
    """Polyphase rational resampling from ``fs_orig`` to ``fs_target``."""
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


def chunk_signal(x: np.ndarray, chunk_len: int) -> np.ndarray:
    """Split 1D signal into non-overlapping chunks of ``chunk_len``, center-padding if shorter."""
    n = len(x)
    if n < chunk_len:
        pad = chunk_len - n
        left = pad // 2
        right = pad - left
        return zscore_1d(np.pad(x, (left, right), mode='constant'))[None, :]
    n_chunks = n // chunk_len
    trimmed = x[: n_chunks * chunk_len].reshape(n_chunks, chunk_len)
    return np.stack([zscore_1d(row) for row in trimmed], axis=0)


def prepare_chunked_segments(
    signals_nct: np.ndarray,
    *,
    fs_orig: float,
    fs_target: float,
    chunk_len: int,
    apply_papagei_filter: bool = False,
    filter_fn: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert (N, C, T) recordings into flat (M, C, chunk_len) chunks + owner index map."""
    if filter_fn is None and apply_papagei_filter:
        filter_fn = papagei_bandpass

    all_chunks = []
    owner_idx = []
    n_samples, n_channels, _ = signals_nct.shape

    for i in range(n_samples):
        per_ch_chunks = []
        for ch in range(n_channels):
            sig = signals_nct[i, ch]
            if filter_fn is not None:
                sig = filter_fn(sig, fs_orig)
            sig_rs = resample_1d(sig, fs_orig, fs_target)
            per_ch_chunks.append(chunk_signal(sig_rs, chunk_len))
        min_chunks = min(c.shape[0] for c in per_ch_chunks)
        stacked = np.stack([c[:min_chunks] for c in per_ch_chunks], axis=1)  # (K, C, L)
        all_chunks.append(stacked)
        owner_idx.extend([i] * min_chunks)

    return np.concatenate(all_chunks, axis=0).astype(np.float32), np.asarray(owner_idx, dtype=np.int64)


def prepare_squashed_segments(
    signals_nct: np.ndarray,
    *,
    chunk_len: int,
    fs_orig: float,
    filter_fn: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Linearly interpolate each entire recording into a single ``chunk_len`` vector."""
    n_samples, n_channels, n_steps = signals_nct.shape
    target_fs = chunk_len / (n_steps / fs_orig)
    res = np.zeros((n_samples, n_channels, chunk_len), dtype=np.float32)
    for i in range(n_samples):
        for ch in range(n_channels):
            x = signals_nct[i, ch]
            if filter_fn is not None:
                x = filter_fn(x, fs_orig)
            idx = np.linspace(0, len(x) - 1, chunk_len)
            res[i, ch] = zscore_1d(np.interp(idx, np.arange(len(x)), x))
    owner_idx = np.arange(n_samples, dtype=np.int64)
    return res, owner_idx, float(target_fs)


def prepare_resampled_full_segments(
    signals_nct: np.ndarray,
    *,
    fs_orig: float,
    fs_target: float,
    filter_fn: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample full recordings to ``fs_target`` without chunking (assumes equal duration)."""
    n_samples, n_channels, _ = signals_nct.shape
    rows = []
    min_len = None
    for i in range(n_samples):
        ch_list = []
        for ch in range(n_channels):
            sig = signals_nct[i, ch]
            if filter_fn is not None:
                sig = filter_fn(sig, fs_orig)
            sig_rs = zscore_1d(resample_1d(sig, fs_orig, fs_target))
            ch_list.append(sig_rs)
            min_len = len(sig_rs) if min_len is None else min(min_len, len(sig_rs))
        rows.append(ch_list)
    assert min_len is not None
    out = np.zeros((n_samples, n_channels, min_len), dtype=np.float32)
    for i, ch_list in enumerate(rows):
        for ch, arr in enumerate(ch_list):
            out[i, ch] = arr[:min_len]
    return out, np.arange(n_samples, dtype=np.int64)


def pool_by_owner(chunk_embs: np.ndarray, owner_idx: np.ndarray, n_samples: int) -> np.ndarray:
    """Mean-pool chunk-level embeddings back to one embedding per recording."""
    dim = chunk_embs.shape[1]
    out = np.zeros((n_samples, dim), dtype=np.float64)
    counts = np.zeros(n_samples, dtype=np.float64)
    np.add.at(out, owner_idx, chunk_embs)
    np.add.at(counts, owner_idx, 1.0)
    counts = np.maximum(counts, 1.0)[:, None]
    return (out / counts).astype(np.float32)


def ensure_chronos_compat() -> None:
    """Minimal compat shim so chronos-forecasting>=3.0 runs on torch 2.2 / transformers 4.x.

    Strictly a no-op on modern Linux GPU stacks (torch>=2.7, transformers>=5.0) so we
    never shadow real submodules such as ``transformers.initialization`` under lazy loading.
    """
    import importlib
    import torch
    import transformers
    from packaging import version

    if version.parse(transformers.__version__) >= version.parse('5.0.0'):
        return

    import transformers.utils.generic as _tug

    if hasattr(torch, 'compiler') and not hasattr(torch.compiler, 'is_compiling'):
        torch.compiler.is_compiling = lambda: False  # type: ignore[attr-defined]
    if not hasattr(torch, 'OutOfMemoryError'):
        torch.OutOfMemoryError = getattr(torch.cuda, 'OutOfMemoryError', RuntimeError)  # type: ignore[attr-defined]
    try:
        importlib.import_module('transformers.initialization')
    except ImportError:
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


def ensure_torch_rmsnorm_compat() -> None:
    """Provide PyTorch 2.4+ ``nn.RMSNorm`` on older torch (e.g. macOS x86_64 torch 2.2.2)."""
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
