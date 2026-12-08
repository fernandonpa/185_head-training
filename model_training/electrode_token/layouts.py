"""Electrode pool and random electrode layouts for the electrode-token model.

The pool is the 256-net (anatomy/pool_256.npz): positions in the MNE head frame (mm) and the raw leadfield rows (256 x 994, no re-reference).  A layout is a
set of pool rows; its leadfield is the rows re-referenced to their own average (exactly the average-referenced G of the layout).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

REPO = Path(__file__).resolve().parents[2]
N_MIN, N_MAX = 19, 256
POS_SCALE_MM = 100.0                       # positions given to the model are in units of 100 mm
REAL_LAYOUT_FILES = {"185": "leadfield_185_20k.mat", "75sub": "leadfield_75sub_20k.mat", "60sub": "leadfield_60sub_20k.mat"}


class Pool:
    def __init__(self, path: str | Path | None = None):
        z = np.load(path or REPO / "anatomy" / "pool_256.npz")
        self.names = [str(x) for x in z["names"]]
        self.pos_mm = np.asarray(z["pos_mm"], float)
        self.raw = np.asarray(z["raw"], float)                       # (256, 994)
        self.n = len(self.names)

    def leadfield(self, idx) -> np.ndarray:
        """(n, 994) leadfield of the layout, average-referenced over its own electrodes."""
        r = self.raw[np.asarray(idx)]
        return r - r.mean(axis=0, keepdims=True)

    def positions(self, idx) -> np.ndarray:
        return self.pos_mm[np.asarray(idx)] / POS_SCALE_MM

    @classmethod
    def extended(cls, testnets: str | Path | None = None) -> "Pool":
        """Pool + the rows of the unseen nets 32 / 64 / 128 (anatomy/pool_testnets.npz) appended; `.nets[name]` = their indices.  For evaluation only."""
        p = cls(); z = np.load(testnets or REPO / "anatomy" / "pool_testnets.npz"); p.nets = {}
        for k in ("32", "64", "128"):
            n0 = p.n; p.names += [f"net{k}:{x}" for x in z[f"names_{k}"]]; p.pos_mm = np.vstack([p.pos_mm, z[f"pos_mm_{k}"]]); p.raw = np.vstack([p.raw, z[f"raw_{k}"]])
            p.n = len(p.names); p.nets[f"net{k}"] = np.arange(n0, p.n)
        return p

    def real_layouts(self) -> dict[str, np.ndarray]:
        out = {}
        for k, fn in REAL_LAYOUT_FILES.items():
            nm = [str(x).strip() for x in loadmat(str(REPO / "anatomy" / fn), simplify_cells=True)["ch_names"]]
            out[k] = np.array([self.names.index(n) for n in nm])
        return out


def _log_uniform_int(rng, lo: int, hi: int) -> int:
    return int(np.clip(round(float(np.exp(rng.uniform(np.log(lo), np.log(hi))))), lo, hi))


def farthest_point_subset(pos: np.ndarray, n: int, rng) -> np.ndarray:
    """n electrodes spread evenly over the scalp (farthest-point sampling from a random start)."""
    idx = [int(rng.integers(len(pos)))]
    d = np.linalg.norm(pos - pos[idx[0]], axis=1)
    for _ in range(n - 1):
        j = int(np.argmax(d)); idx.append(j); d = np.minimum(d, np.linalg.norm(pos - pos[j], axis=1))
    return np.array(idx)


class LayoutSampler:
    """Draws an electrode layout (array of pool indices, random order) and its type.

    random  : random subset, size log-uniform in [n_min, n_max]
    real    : one of the real layouts (185, 75sub, 60sub), restricted to `train_real`
    patch   : a scalp patch (15-90 nearest electrodes round a random electrode) is removed, then a random subset of the rest
    even    : spatially even subset (farthest-point sampling), size log-uniform
    """

    def __init__(self, pool: Pool, probs=None, train_real=("185", "75sub", "60sub"), n_min=N_MIN, n_max=N_MAX):
        self.pool, self.n_min, self.n_max = pool, n_min, n_max
        self.probs = probs or dict(random=0.35, real=0.25, patch=0.20, even=0.20)
        s = sum(self.probs.values()); self.kinds = list(self.probs); self.p = np.array([self.probs[k] / s for k in self.kinds])
        allr = pool.real_layouts(); self.real = {k: allr[k] for k in train_real}

    def sample(self, rng) -> tuple[np.ndarray, str]:
        kind = self.kinds[int(rng.choice(len(self.kinds), p=self.p))]
        P = self.pool
        if kind == "random":
            idx = rng.choice(P.n, _log_uniform_int(rng, self.n_min, self.n_max), replace=False)
        elif kind == "real" and self.real:
            idx = rng.permutation(self.real[list(self.real)[int(rng.integers(len(self.real)))]])
        elif kind == "patch":
            c = int(rng.integers(P.n)); order = np.argsort(np.linalg.norm(P.pos_mm - P.pos_mm[c], axis=1)); rest = order[int(rng.integers(15, 91)):]
            idx = rng.choice(rest, _log_uniform_int(rng, self.n_min, len(rest)), replace=False)
        else:
            kind = "even"; idx = rng.permutation(farthest_point_subset(P.pos_mm, _log_uniform_int(rng, self.n_min, self.n_max), rng))
        return np.asarray(idx, int), kind
