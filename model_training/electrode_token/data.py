"""On-the-fly dataset of the electrode-token model.

A sample = stored source activity S (994 x 500) + a layout drawn from the pool + noise.  The EEG is G_layout @ S (average reference over the layout), then the
steps of the team's EsiDatasetds_new: white noise at a given SNR (Frobenius norms of the whole matrix), range re-scaling to the clean range, and the 'linear'
normalisation (EEG and sources divided by the largest absolute value of the noisy EEG).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .layouts import LayoutSampler, Pool
from .sources import SourceStore


def make_eeg(S: np.ndarray, G: np.ndarray, snr_db: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Returns (eeg (n, T), src (994, T)) after noise, range re-scaling and linear normalisation."""
    X = (G.astype(np.float32) @ S.astype(np.float32)).astype(np.float64)       # float32 product (4x faster, relative error ~1e-7)
    noise = rng.standard_normal(X.shape)
    x = X + noise / np.linalg.norm(noise) * (np.linalg.norm(X) / np.sqrt(10 ** (snr_db / 10)))
    inf, sup = X.min(), X.max()
    x = (x - x.min()) * ((sup - inf) / (x.max() - x.min())) + x.min()
    f = np.abs(x).max()
    return (x / f).astype(np.float32), (S / f).astype(np.float32)


class ElectrodeTokenDataset(Dataset):
    """mode 'train': a new layout and SNR at every call.  mode 'fixed': layout and SNR are a function of (seed, index) only (validation / test).
    `layout` (array of pool indices) and `snr_db` override the random draw (evaluation on one given layout / level)."""

    def __init__(self, store: SourceStore, pool: Pool, sampler: LayoutSampler | None = None, indices=None, snr_range=(5.0, 15.0), mode="train", seed=0, layout=None, snr_db=None):
        self.store, self.pool, self.sampler = store, pool, sampler
        self.indices = np.arange(len(store)) if indices is None else np.asarray(indices)
        self.snr_range, self.mode, self.seed, self.layout, self.snr_db = snr_range, mode, seed, layout, snr_db

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        rng = np.random.default_rng([self.seed, i]) if self.mode == "fixed" else np.random.default_rng()
        if self.layout is not None:                                  # one layout, or a list of layouts used in turn (sample k -> layout k % len)
            lay = self.layout[k % len(self.layout)] if isinstance(self.layout, (list, tuple)) else self.layout
            idx, kind = np.asarray(lay), "given"
        else:
            idx, kind = self.sampler.sample(rng)
        snr = float(self.snr_db) if self.snr_db is not None else float(rng.uniform(*self.snr_range))
        eeg, src = make_eeg(self.store.dense(i), self.pool.leadfield(idx), snr, rng)
        return dict(eeg=torch.from_numpy(eeg), pos=torch.from_numpy(self.pool.positions(idx).astype(np.float32)), src=torch.from_numpy(src), layout=torch.from_numpy(idx.astype(np.int64)), snr=snr, sample=i)


def collate(batch):
    """Pads the electrodes of a batch to the largest N: eeg (B, N, T), pos (B, N, 3), mask (B, N) True = real electrode, layout (B, N) pool index or -1, src (B, 994, T)."""
    B, N, T = len(batch), max(b["eeg"].shape[0] for b in batch), batch[0]["eeg"].shape[1]
    eeg, pos, mask = torch.zeros(B, N, T), torch.zeros(B, N, 3), torch.zeros(B, N, dtype=torch.bool); lay = torch.full((B, N), -1, dtype=torch.long)
    for j, b in enumerate(batch):
        n = b["eeg"].shape[0]; eeg[j, :n], pos[j, :n], mask[j, :n], lay[j, :n] = b["eeg"], b["pos"], True, b["layout"]
    return dict(eeg=eeg, pos=pos, mask=mask, layout=lay, src=torch.stack([b["src"] for b in batch]), snr=torch.tensor([b["snr"] for b in batch]), sample=torch.tensor([b["sample"] for b in batch]))
