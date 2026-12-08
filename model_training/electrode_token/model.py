"""Electrode-token ViT-ESI: one token per electrode, 994 learned region queries read the encoder.

Input : eeg (B, N, T) one row per electrode (zero-padded), pos (B, N, 3) electrode positions in units of 100 mm (head frame), mask (B, N) True = real electrode.
Output: sources (B, 994, T).
The number of parameters does not depend on N.  The encoder is the one of the current ViT-ESI (6 layers, 256, 8 heads, 512, GELU, pre-norm).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import pytorch_lightning as pl
from scipy.io import loadmat

REPO = Path(__file__).resolve().parents[2]


class FourierPosition(nn.Module):
    """x, y, z -> sin / cos features at several frequencies -> small MLP -> embed_dim."""

    def __init__(self, embed_dim: int, n_freq: int = 8):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(3 + 6 * n_freq, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        a = pos.unsqueeze(-1) * self.freqs                                   # (..., 3, F)
        f = torch.cat([pos, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], dim=-1)
        return self.mlp(f)


class CrossBlock(nn.Module):
    """Queries read the electrode tokens (pre-norm cross-attention + feed-forward); no self-attention among the 994 queries."""

    def __init__(self, d: int, heads: int, mlp: int, dropout: float):
        super().__init__()
        self.nq, self.nm, self.nf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, mem, pad):
        m = self.nm(mem)
        q = q + self.drop(self.attn(self.nq(q), m, m, key_padding_mask=pad, need_weights=False)[0])
        return q + self.drop(self.ff(self.nf(q)))


def region_positions() -> np.ndarray:
    """(994, 3) region centres (mean of the region's vertices on the fsaverage cortex, MNI-like mm) in units of 100 mm.  Only a smooth code of where the region is."""
    ctx = loadmat(str(REPO / "anatomy" / "fs_cortex_20k.mat"), simplify_cells=True)
    V = np.asarray(ctx["pos"], float)
    rm = loadmat(str(REPO / "anatomy" / "fs_cortex_20k_region_mapping.mat"), simplify_cells=True)["rm"].astype(int)
    return np.array([V[rm == r].mean(0) for r in range(994)]) / 100.0


class ElectrodeTokenViT(nn.Module):
    def __init__(self, n_times: int = 500, n_regions: int = 994, embed_dim: int = 256, depth: int = 6, num_heads: int = 8, mlp_dim: int = 512, dropout: float = 0.1,
                 n_cross: int = 2, region_pos: np.ndarray | None = None):
        super().__init__()
        self.n_times, self.n_regions = n_times, n_regions
        self.in_proj = nn.Linear(n_times, embed_dim)
        self.pos_embed = FourierPosition(embed_dim)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=mlp_dim, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.zeros(1, n_regions, embed_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.region_pos = FourierPosition(embed_dim)
        self.register_buffer("region_xyz", torch.as_tensor(region_pos if region_pos is not None else np.zeros((n_regions, 3)), dtype=torch.float32), persistent=True)
        self.cross = nn.ModuleList([CrossBlock(embed_dim, num_heads, mlp_dim, dropout) for _ in range(n_cross)])
        self.norm = nn.LayerNorm(embed_dim)
        self.out = nn.Linear(embed_dim, n_times)

    def forward(self, eeg: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if eeg.shape[-1] != self.n_times:
            raise ValueError(f"expected T={self.n_times}, got {eeg.shape[-1]}")
        pad = ~mask
        x = self.drop(self.in_proj(eeg) + self.pos_embed(pos))              # (B, N, D)
        x = self.encoder(x, src_key_padding_mask=pad)
        q = (self.queries + self.region_pos(self.region_xyz)).expand(eeg.shape[0], -1, -1)
        for blk in self.cross:
            q = blk(q, x, pad)
        return self.out(self.norm(q))                                      # (B, 994, T)


class CosineLoss(nn.Module):
    """Same as utils.utl.CosineSimilarityLoss: minus the mean cosine similarity over the time axis (nn.CosineSimilarity(dim=1))."""

    def forward(self, x, x_hat):
        return -nn.functional.cosine_similarity(x, x_hat, dim=1).mean()


class ElectrodeTokenPL(pl.LightningModule):
    def __init__(self, lr: float = 1e-3, region_pos=None, **kw):
        super().__init__()
        self.save_hyperparameters(ignore=["region_pos"])
        self.model = ElectrodeTokenViT(region_pos=region_pos, **kw)
        self.crit, self.lr = CosineLoss(), lr
        self.D = None

    def forward(self, eeg, pos, mask):
        return self.model(eeg, pos, mask)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def _loss(self, b):
        pred = self(b["eeg"].float(), b["pos"].float(), b["mask"])
        return self.crit(b["src"].float(), pred), pred

    def training_step(self, b, i):
        loss, _ = self._loss(b)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=b["eeg"].shape[0])
        return loss

    def validation_step(self, b, i):
        loss, _ = self._loss(b)
        self.log("validation_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=b["eeg"].shape[0])
        return loss
