"""P0: SQI-Attention Multi-Chunk Pooling & Frozen-Stem Top-2-Block L2-SP Adaptation.

Trains domain-preserving PPG residual experts directly on cached chunk-level PaPaGei-S
representations (``papagei_chunks_<ds>.npz``):

  1. ``mean_ridge``     : Control — equal-weight chunk mean pooling + L1-centered Ridge.
  2. ``sqi_ridge``      : Unsupervised physiological SQI-weighted chunk pooling + Ridge.
  3. ``attn_adapter``   : Scheme 1 — learned SQI-Attention chunk pooling + multi-head
                          residual adapter on frozen 512-dim chunk embeddings.
  4. ``top2_l2sp_attn`` : Scheme 2 — frozen stem (blocks 0-15) + L2-SP regularized
                          fine-tuning of top ResNet blocks (16-17) + final_bn (eval) +
                          dense + learned SQI-Attention chunk pooling + multi-head readout.

Supports standalone residual evaluation (``y_demo + r_fm``), pure raw-PPG evaluation,
and full integration into PhysioResGate (blending with CatBoost HC+Demo in-domain and
gating via unsupervised OOD precision routing cross-dataset).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TS_CACHE = _REPO_ROOT / 'experiments' / 'ts_encoders' / 'cache'
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


_TOP2_CACHE: dict[tuple[str, str], tuple] = {}


def _load_papagei_top2_modules(checkpoint: str | Path, papagei_repo: str | Path):
    """Instantiate and load pretrained blocks 16-17, final_bn, final_relu, dense from PaPaGei-S."""
    key = (str(Path(checkpoint).resolve()), str(Path(papagei_repo).resolve()))
    if key not in _TOP2_CACHE:
        if str(papagei_repo) not in sys.path:
            sys.path.insert(0, str(papagei_repo))
        from models.resnet import ResNet1DMoE

        full = ResNet1DMoE(
            in_channels=1,
            base_filters=32,
            kernel_size=3,
            stride=2,
            groups=1,
            n_block=18,
            n_classes=512,
            n_experts=3,
        )
        raw = torch.load(checkpoint, map_location='cpu')
        sd = raw['state_dict'] if isinstance(raw, dict) and 'state_dict' in raw else raw
        sd = {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in sd.items()}
        full.load_state_dict(sd, strict=True)
        _TOP2_CACHE[key] = (
            copy.deepcopy(full.basicblock_list[16]),
            copy.deepcopy(full.basicblock_list[17]),
            copy.deepcopy(full.final_bn),
            copy.deepcopy(full.final_relu),
            copy.deepcopy(full.dense),
        )

    b16, b17, fbn, frelu, dense = _TOP2_CACHE[key]
    return (
        copy.deepcopy(b16),
        copy.deepcopy(b17),
        copy.deepcopy(fbn),
        copy.deepcopy(frelu),
        copy.deepcopy(dense),
    )


class SQIAttentionPool(nn.Module):
    """Quality-guided multi-chunk attention pooling over K 10s PPG chunks."""

    def __init__(self, emb_dim: int = 512, sqi_dim: int = 6, attn_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.proj_z = nn.Linear(emb_dim, attn_dim)
        self.proj_q = nn.Linear(sqi_dim, attn_dim)
        self.drop = nn.Dropout(dropout)
        self.score = nn.Linear(attn_dim, 1, bias=False)
        # Zero-init score vector -> starts at exact uniform mean pooling at epoch 0!
        nn.init.zeros_(self.score.weight)

    def forward(
        self,
        z: torch.Tensor,         # (B, K, D)
        q: torch.Tensor,         # (B, K, Q)
        mask: torch.Tensor,      # (B, K) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.proj_z(z) + self.proj_q(q))
        logits = self.score(self.drop(h)).squeeze(-1)  # (B, K)
        logits = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(logits, dim=-1) * mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = torch.sum(z * weights.unsqueeze(-1), dim=1)  # (B, D)
        return pooled, weights


class ChunkAttentionAdapterNet(nn.Module):
    """Scheme 1: SQI-Attention chunk pooling + residual multi-head adapter on frozen chunk embeddings."""

    def __init__(
        self,
        emb_dim: int = 512,
        sqi_dim: int = 6,
        demo_dim: int = 0,
        hidden_dim: int = 128,
        n_heads: int = 4,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.pool = SQIAttentionPool(emb_dim=emb_dim, sqi_dim=sqi_dim, attn_dim=64, dropout=0.2)
        self.norm_z = nn.LayerNorm(emb_dim)
        self.use_film = demo_dim > 0

        # Direct regularized linear skip path (matches strong linear probe baseline)
        self.linear_skip = nn.Linear(emb_dim, n_heads)
        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)

        # Nonlinear residual adapter path
        self.mlp_in = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        if self.use_film:
            self.film = nn.Sequential(
                nn.Linear(demo_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 2 * hidden_dim),
            )
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        self.mlp_out = nn.Linear(hidden_dim, n_heads)
        nn.init.zeros_(self.mlp_out.weight)
        nn.init.zeros_(self.mlp_out.bias)

    def forward(
        self,
        chunk_embs: torch.Tensor,  # (B, K, 512)
        chunk_q: torch.Tensor,     # (B, K, Q)
        chunk_mask: torch.Tensor,  # (B, K) bool
        demo: torch.Tensor,        # (B, D_demo)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, attn_w = self.pool(chunk_embs, chunk_q, chunk_mask)
        z = self.norm_z(pooled)
        h = self.mlp_in(z)
        if self.use_film and demo.shape[1] > 0:
            gb = self.film(demo)
            gamma, beta = gb.chunk(2, dim=-1)
            h = (1.0 + 0.5 * torch.tanh(gamma)) * h + 0.5 * beta
        preds_k = self.linear_skip(z) + self.mlp_out(h)
        return preds_k, attn_w


class Top2BlockL2SPNet(nn.Module):
    """Scheme 2: Frozen-stem (blocks 0-15) + L2-SP fine-tuned blocks 16-17 + SQI-Attention."""

    def __init__(
        self,
        checkpoint: str | Path,
        papagei_repo: str | Path,
        *,
        sqi_dim: int = 6,
        demo_dim: int = 0,
        hidden_dim: int = 128,
        n_heads: int = 4,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        b16, b17, fbn, frelu, dense = _load_papagei_top2_modules(checkpoint, papagei_repo)
        self.block16 = b16
        self.block17 = b17
        self.final_bn = fbn
        self.final_relu = frelu
        self.dense = dense

        # Freeze all BatchNorm affine + running stats in pretrained tail so cross-device calibration
        # never drifts on small batches or cohort-specific batch statistics.
        for mod in (self.block16, self.block17, self.final_bn):
            for sub in mod.modules():
                if isinstance(sub, nn.BatchNorm1d):
                    sub.eval()
                    for p in sub.parameters():
                        p.requires_grad = False

        # Snapshot initial pretrained parameters as registered buffers so .to(device) moves them ONCE.
        self._l2sp_buf_map: list[tuple[str, str]] = []
        for idx, (name, param) in enumerate(self.backbone_named_params()):
            buf_name = f'_l2sp_ref_{idx}'
            self.register_buffer(buf_name, param.detach().clone(), persistent=False)
            self._l2sp_buf_map.append((name, buf_name))

        self.head = ChunkAttentionAdapterNet(
            emb_dim=512,
            sqi_dim=sqi_dim,
            demo_dim=demo_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dropout=dropout,
        )

    def backbone_named_params(self):
        for prefix, mod in (
            ('block16', self.block16),
            ('block17', self.block17),
            ('dense', self.dense),
        ):
            for name, param in mod.named_parameters():
                if param.requires_grad:
                    yield f'{prefix}.{name}', param

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep pretrained BatchNorm layers permanently in eval mode!
        for mod in (self.block16, self.block17, self.final_bn):
            for sub in mod.modules():
                if isinstance(sub, nn.BatchNorm1d):
                    sub.eval()
        return self

    def l2sp_penalty(self, device: torch.device) -> torch.Tensor:
        reg = torch.zeros((), device=device)
        p_dict = dict(self.backbone_named_params())
        for name, buf_name in self._l2sp_buf_map:
            ref = getattr(self, buf_name)
            reg = reg + torch.sum((p_dict[name] - ref) ** 2)
        return reg

    def encode_chunks(self, h15: torch.Tensor) -> torch.Tensor:
        # h15: (B, K, 256, 5) -> (B, K, 512)
        b, k, c, length = h15.shape
        x = h15.reshape(b * k, c, length)
        x = self.block16(x)
        x = self.block17(x)
        x = self.final_bn(x)
        x = self.final_relu(x)
        pooled = x.mean(-1)
        emb = self.dense(pooled)
        return emb.reshape(b, k, -1)

    def forward(
        self,
        h15: torch.Tensor,
        chunk_q: torch.Tensor,
        chunk_mask: torch.Tensor,
        demo: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embs = self.encode_chunks(h15)
        return self.head(embs, chunk_q, chunk_mask, demo)


def compute_unsupervised_sqi_pooled_embs(
    chunk_embs: np.ndarray,  # (N, K, 512)
    chunk_sqi: np.ndarray,   # (N, K, 4): [skew, kurt, cardiac_band_ratio, autocorr_peak]
    chunk_mask: np.ndarray,  # (N, K) bool
    temp: float = 0.25,
) -> np.ndarray:
    """Zero-parameter physiological SQI-weighted chunk pooling using cardiac SNR + periodicity."""
    # Higher cardiac_band_ratio (idx 2) and higher autocorr_peak (idx 3) = cleaner PPG segment;
    # extreme kurtosis (idx 1) indicates motion spike artifact.
    quality = (
        chunk_sqi[:, :, 2].astype(np.float64)
        + chunk_sqi[:, :, 3].astype(np.float64)
        - 0.05 * np.maximum(0.0, chunk_sqi[:, :, 1].astype(np.float64) - 3.0)
    )
    logits = np.where(chunk_mask, quality / max(temp, 1e-3), -1e9)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    w = np.exp(logits) * chunk_mask.astype(np.float64)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return np.sum(chunk_embs.astype(np.float64) * w[:, :, None], axis=1)


class ChunkPPGResidualExpert:
    """Trainable Scheme 1 (attn_adapter) or Scheme 2 (top2_l2sp_attn) PPG residual regressor."""

    def __init__(
        self,
        *,
        mode: str = 'attn_adapter',  # 'attn_adapter' or 'top2_l2sp_attn'
        loss: str = 'mae',           # 'mae', 'rmse', or 'huber'
        use_demo_film: bool = False,
        hidden_dim: int = 128,
        n_heads: int = 4,
        dropout: float = 0.35,
        lr_head: float = 1e-3,
        lr_backbone: float = 1.5e-4,
        weight_decay: float = 2e-2,
        l2sp_lambda: float = 5e-3,
        batch_size: int = 128,
        max_epochs: int = 80,
        patience: int = 12,
        device: str = 'mps',
        checkpoint: Optional[str | Path] = None,
        papagei_repo: Optional[str | Path] = None,
        seed: int = 42,
    ) -> None:
        self.mode = mode
        self.loss = loss.lower()
        self.use_demo_film = bool(use_demo_film)
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.dropout = dropout
        self.lr_head = lr_head
        self.lr_backbone = lr_backbone
        self.weight_decay = weight_decay
        self.l2sp_lambda = l2sp_lambda
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = device
        self.checkpoint = Path(checkpoint) if checkpoint else (_TS_CACHE / 'weights' / 'papagei_s.pt')
        self.papagei_repo = Path(papagei_repo) if papagei_repo else (_TS_CACHE / 'papagei_repo')
        self.seed = int(seed)

    def _standardize_q(self, q: np.ndarray, mask: np.ndarray, *, fit: bool) -> np.ndarray:
        q64 = np.where(np.isfinite(q), q, 0.0).astype(np.float64)
        if fit:
            valid = q64[mask]
            self._q_mean = valid.mean(axis=0) if len(valid) else np.zeros(q64.shape[-1])
            self._q_std = np.maximum(valid.std(axis=0), 1e-4) if len(valid) else np.ones(q64.shape[-1])
        return np.clip((q64 - self._q_mean) / self._q_std, -6.0, 6.0).astype(np.float32)

    def _standardize_demo(self, d: Optional[np.ndarray], n: int, *, fit: bool) -> np.ndarray:
        if not self.use_demo_film or d is None or d.shape[1] == 0:
            return np.zeros((n, 0), dtype=np.float32)
        d64 = np.where(np.isfinite(d), d, 0.0).astype(np.float64)
        if fit:
            self._d_mean = d64.mean(axis=0)
            self._d_std = np.maximum(d64.std(axis=0), 1e-4)
        return np.clip((d64 - self._d_mean) / self._d_std, -6.0, 6.0).astype(np.float32)

    def _loss_fn(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss == 'mae':
            return F.l1_loss(pred, target)
        if self.loss == 'rmse':
            return F.mse_loss(pred, target)
        return F.huber_loss(pred, target, delta=1.0)

    def fit(
        self,
        *,
        x_chunks: np.ndarray,     # chunk_embs (N,K,512) for attn_adapter OR h15 (N,K,256,5) for top2_l2sp_attn
        chunk_q: np.ndarray,      # (N, K, Q)
        chunk_mask: np.ndarray,   # (N, K) bool
        y_target: np.ndarray,     # (N,) residual or raw target
        demo: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
    ) -> 'ChunkPPGResidualExpert':
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        dev = torch.device(self.device)

        n = len(y_target)
        y_np = np.asarray(y_target, dtype=np.float32).reshape(-1)
        mask_np = np.asarray(chunk_mask, dtype=bool)
        q_np = self._standardize_q(chunk_q, mask_np, fit=True)
        d_np = self._standardize_demo(demo, n, fit=True)
        x_np = np.asarray(x_chunks, dtype=np.float32)

        # Strictly subject-aware inner validation split when subjects repeat.
        tr_idx = va_idx = None
        if groups is not None and len(np.unique(groups)) >= 4 and len(np.unique(groups)) < len(groups):
            gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed)
            tr_idx, va_idx = next(gss.split(np.arange(n), y_np, groups=groups))
        if tr_idx is None:
            rng = np.random.RandomState(self.seed)
            perm = rng.permutation(n)
            n_val = min(max(8, int(round(0.15 * n))), max(1, n // 3))
            va_idx, tr_idx = perm[:n_val], perm[n_val:]

        # Center & scale target strictly on tr_idx (L1-median for MAE, mean for RMSE).
        self._y_loc = float(np.median(y_np[tr_idx]) if self.loss == 'mae' else np.mean(y_np[tr_idx]))
        self._y_scale = float(np.std(y_np[tr_idx])) or 1.0
        y_tr = ((y_np[tr_idx] - self._y_loc) / self._y_scale).astype(np.float32)
        y_va = ((y_np[va_idx] - self._y_loc) / self._y_scale).astype(np.float32)

        if self.mode == 'top2_l2sp_attn':
            self._model = Top2BlockL2SPNet(
                self.checkpoint,
                self.papagei_repo,
                sqi_dim=q_np.shape[-1],
                demo_dim=d_np.shape[1],
                hidden_dim=self.hidden_dim,
                n_heads=self.n_heads,
                dropout=self.dropout,
            ).to(dev)
            bb_params = [p for _, p in self._model.backbone_named_params()]
            head_params = list(self._model.head.parameters())
            opt = torch.optim.AdamW(
                [
                    {'params': bb_params, 'lr': self.lr_backbone, 'weight_decay': 0.0},
                    {'params': head_params, 'lr': self.lr_head, 'weight_decay': self.weight_decay},
                ]
            )
        else:
            self._model = ChunkAttentionAdapterNet(
                emb_dim=x_np.shape[-1],
                sqi_dim=q_np.shape[-1],
                demo_dim=d_np.shape[1],
                hidden_dim=self.hidden_dim,
                n_heads=self.n_heads,
                dropout=self.dropout,
            ).to(dev)
            opt = torch.optim.AdamW(
                self._model.parameters(),
                lr=self.lr_head,
                weight_decay=self.weight_decay,
            )

        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs, eta_min=1e-5)

        eff_bs = min(self.batch_size, max(16, len(tr_idx) // 4))
        # Preload train/val tensors onto target device ONCE to avoid per-batch CPU<->MPS syncs.
        X_tr_t = torch.from_numpy(x_np[tr_idx]).to(dev)
        Q_tr_t = torch.from_numpy(q_np[tr_idx]).to(dev)
        M_tr_t = torch.from_numpy(mask_np[tr_idx]).to(dev)
        D_tr_t = torch.from_numpy(d_np[tr_idx]).to(dev)
        y_tr_t = torch.from_numpy(y_tr).to(dev)

        X_va_t = torch.from_numpy(x_np[va_idx]).to(dev)
        Q_va_t = torch.from_numpy(q_np[va_idx]).to(dev)
        M_va_t = torch.from_numpy(mask_np[va_idx]).to(dev)
        D_va_t = torch.from_numpy(d_np[va_idx]).to(dev)
        y_va_cpu = torch.from_numpy(y_va)

        n_tr_sub = len(tr_idx)
        rng_ep = np.random.RandomState(self.seed)

        best_val = float('inf')
        best_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
        best_ep = 0
        stale = 0

        for ep in range(1, self.max_epochs + 1):
            self._model.train()
            perm = torch.from_numpy(rng_ep.permutation(n_tr_sub)).to(dev)
            for s in range(0, n_tr_sub, eff_bs):
                idx = perm[s : s + eff_bs]
                xb = X_tr_t[idx]
                qb = Q_tr_t[idx]
                mb = M_tr_t[idx]
                db = D_tr_t[idx]
                yb = y_tr_t[idx]

                opt.zero_grad(set_to_none=True)
                preds_k, _ = self._model(xb, qb, mb, db)
                loss = self._loss_fn(preds_k, yb.unsqueeze(1).expand_as(preds_k))
                if self.mode == 'top2_l2sp_attn' and self.l2sp_lambda > 0.0:
                    loss = loss + (self.l2sp_lambda / max(n_tr_sub, 1)) * self._model.l2sp_penalty(dev)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                opt.step()
            sched.step()

            self._model.eval()
            va_preds = []
            with torch.no_grad():
                for s in range(0, len(va_idx), 512):
                    pk, _ = self._model(
                        X_va_t[s : s + 512], Q_va_t[s : s + 512], M_va_t[s : s + 512], D_va_t[s : s + 512]
                    )
                    va_preds.append(pk.mean(dim=1).cpu())
            v_pred = torch.cat(va_preds, dim=0)
            v_loss = float(self._loss_fn(v_pred, y_va_cpu).item())

            if v_loss < best_val - 1e-5:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
                best_ep = ep
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        self._model.load_state_dict(best_state)
        self._model.to(dev)
        self._model.eval()
        self.best_epoch_ = best_ep

        # Free GPU tensors cleanly before computing median bias shift.
        del X_tr_t, Q_tr_t, M_tr_t, D_tr_t, y_tr_t, X_va_t, Q_va_t, M_va_t, D_va_t
        tr_pred, _ = self._raw_predict(x_np[tr_idx], q_np[tr_idx], mask_np[tr_idx], d_np[tr_idx])
        res_tr = y_np[tr_idx].astype(np.float64) - tr_pred
        self._bias_shift = float(np.median(res_tr) if self.loss == 'mae' else np.mean(res_tr))
        return self

    def _raw_predict(
        self,
        x_np: np.ndarray,
        q_np: np.ndarray,
        mask_np: np.ndarray,
        d_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        dev = torch.device(self.device)
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_np),
                torch.from_numpy(q_np),
                torch.from_numpy(mask_np),
                torch.from_numpy(d_np),
            ),
            batch_size=256,
            shuffle=False,
        )
        preds = []
        attns = []
        self._model.eval()
        with torch.no_grad():
            for xb, qb, mb, db in loader:
                pk, aw = self._model(xb.to(dev), qb.to(dev), mb.to(dev), db.to(dev))
                preds.append(pk.mean(dim=1).cpu().numpy())
                attns.append(aw.cpu().numpy())
        y_raw = np.concatenate(preds, axis=0).astype(np.float64) * self._y_scale + self._y_loc
        return y_raw, np.concatenate(attns, axis=0).astype(np.float64)

    def predict(
        self,
        *,
        x_chunks: np.ndarray,
        chunk_q: np.ndarray,
        chunk_mask: np.ndarray,
        demo: Optional[np.ndarray] = None,
        return_attn: bool = False,
    ):
        n = len(x_chunks)
        mask_np = np.asarray(chunk_mask, dtype=bool)
        q_np = self._standardize_q(chunk_q, mask_np, fit=False)
        d_np = self._standardize_demo(demo, n, fit=False)
        x_np = np.asarray(x_chunks, dtype=np.float32)
        y_raw, attn = self._raw_predict(x_np, q_np, mask_np, d_np)
        y_hat = y_raw + self._bias_shift
        if return_attn:
            return y_hat, attn
        return y_hat
