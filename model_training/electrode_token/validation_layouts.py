"""Fixed layout sets for validation and testing of the electrode-token model (fixed seeds, identical in every run).

Seen types   : the real layouts 185 / 75sub / 60sub, random subsets, patch removed, evenly spread subsets (same kinds as in training, new random draws).
Unseen       : the standard nets 32 / 64 / 128 (electrode positions that are NOT in the 256 training pool) and dropout of channels from the 185 layout.
Each entry is a list of layouts (arrays of indices of the extended pool); sample k of a test set uses layout k % len.
"""
from __future__ import annotations

import numpy as np

from .layouts import LayoutSampler, Pool, farthest_point_subset

N_PER_SET = 5


def heldout_layouts(pool: Pool | None = None) -> tuple[Pool, dict[str, list[np.ndarray]]]:
    pool = pool or Pool.extended()
    real = pool.real_layouts(); sets: dict[str, list[np.ndarray]] = {}
    for k, v in real.items():
        sets[f"real_{k}"] = [v]
    rng = np.random.default_rng(2024)
    for n in (19, 32, 64, 128):
        sets[f"random_{n}"] = [rng.choice(256, n, replace=False) for _ in range(N_PER_SET)]
    for n in (32, 64):
        sets[f"even_{n}"] = [farthest_point_subset(pool.pos_mm[:256], n, rng) for _ in range(N_PER_SET)]
    plain = Pool(); smp = LayoutSampler(plain, probs=dict(patch=1.0))
    sets["patch_removed"] = [smp.sample(rng)[0] for _ in range(N_PER_SET)]
    for k, v in pool.nets.items():
        sets[k] = [v]
    r185 = real["185"]
    sets["drop5_of_185"] = [rng.choice(r185, 180, replace=False) for _ in range(N_PER_SET)]
    sets["drop20pct_of_185"] = [rng.choice(r185, 148, replace=False) for _ in range(N_PER_SET)]
    sets["drop50pct_of_185"] = [rng.choice(r185, 92, replace=False) for _ in range(N_PER_SET)]
    return pool, sets
