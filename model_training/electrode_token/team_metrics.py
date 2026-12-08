"""The metrics of the team's eval.py (localisation error, time error, nMSE, AUC, PSNR) for one sample, so that the electrode-token results can be compared with the 185 / 75 / 60-electrode models.

Definitions copied from model_training/eval.py (lines ~1000-1090), per sample:
  * j_hat is scaled per time step so that G @ j_hat has the standard deviation (over electrodes) of the measured EEG (utl.gfp_scaling);
  * for every patch: seed s, time of its largest amplitude t_gt; the estimated seed s_hat = the region of the order-2 neighbourhood of s with the largest |j_hat| at t_gt;
    LE = distance between region centres of s and s_hat; time error = |t_gt - t_pred| where t_pred = time of the largest |j_hat[s_hat]|;
    AUC = met.auc_t at t_gt (activity threshold 0); nMSE at t_gt between the max-normalised maps;
  * if the first two patches overlap, only the seed with the larger amplitude is kept;
  * results are averaged over the patches; PSNR is computed on the max-normalised whole matrices with the team's data_range expression.
Units: LE in mm, time error in ms, nMSE, AUC, PSNR in dB.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.io import loadmat
from skimage.metrics import peak_signal_noise_ratio as psnr

from utils import utl
from utils import utl_metrics as met

from .layouts import REPO


def load_neighbors() -> np.ndarray:
    """(994, m) 0-based neighbour indices padded with -1 - 1 = -2 (same reshaping as eval.py)."""
    nbs = loadmat(str(REPO / "anatomy" / "fs_cortex_20k_region_mapping.mat"), simplify_cells=True)["nbs"]
    m = max(len(np.atleast_1d(n)) for n in nbs); ref = np.ones((len(nbs), m), dtype=int) * (-1)
    for r, n in enumerate(nbs):
        n = np.atleast_1d(n).astype(int); ref[r, :len(n)] = n
    return ref - 1


def load_positions() -> torch.Tensor:
    """(994, 3) region positions in metres of the team's source space (anatomy/sources_fsav_994.mat), as used by eval.py."""
    return torch.from_numpy(np.asarray(loadmat(str(REPO / "anatomy" / "sources_fsav_994.mat"), simplify_cells=True)["positions"], float))


def sample_metrics(j_hat: torch.Tensor, j: torch.Tensor, eeg: torch.Tensor, G: torch.Tensor, seeds: list[int], patches: list[np.ndarray], spos: torch.Tensor, neighbors: np.ndarray,
                   t_ms: np.ndarray | None = None) -> dict[str, float]:
    """j_hat: model output (994, T); j: ground-truth sources (994, T); eeg: the measured (noisy) EEG (n, T); G: leadfield of the layout (n, 994).  All on the CPU, float32/64."""
    j_hat = utl.gfp_scaling(eeg, j_hat, G)
    t_ms = np.arange(j.shape[1]) * 1.0 if t_ms is None else t_ms                      # 1000 Hz: one sample = 1 ms
    seeds, patches = list(seeds), [np.asarray(p) for p in patches]
    if len(patches) >= 2 and len(set(patches[0]).intersection(patches[1])) > 0:       # overlapping patches: keep the stronger seed
        keep = int(torch.argmax(torch.Tensor([j[seeds[0]].abs().max(), j[seeds[1]].abs().max()])))
        seeds, patches = [seeds[keep]], [patches[keep]]
    act_src = [s for p in patches for s in p]
    le = te = nmse = auc = 0.0
    for s, p in zip(seeds, patches):
        t_gt = int(torch.argmax(j[s].abs()))
        zone = utl.get_patch(order=2, idx=s, neighbors=neighbors)
        s_hat = int(zone[int(torch.argmax(j_hat[zone, t_gt].abs()))]); t_pred = int(torch.argmax(j_hat[s_hat].abs()))
        le += float(torch.sqrt(((spos[s] - spos[s_hat]) ** 2).sum())) * 1e3
        te += abs(t_ms[t_gt] - t_ms[t_pred])
        auc += float(met.auc_t(j, j_hat, t_gt, thresh=True, act_thresh=0.0))
        nmse += float(((j[:, t_gt] / j[:, t_gt].abs().max() - j_hat[:, t_gt] / j_hat[:, t_gt].abs().max()) ** 2).mean())
    k = len(seeds); a = (j / j.abs().max()).numpy(); b = (j_hat / j_hat.abs().max()).numpy()
    return dict(loc_error_mm=le / k, time_error_ms=te / k, nmse=nmse / k, auc=auc / k, psnr_db=float(psnr(a, b, data_range=(a.min() - b.max()))))
