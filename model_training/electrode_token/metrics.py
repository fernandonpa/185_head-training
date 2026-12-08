"""Simulation metrics (same definitions as kaggle_185/callbacks_185.py): peak hit rate, localisation error of the strongest region, error to the nearest active region."""
from __future__ import annotations

import numpy as np
import torch

from .model import region_positions


def region_distance_matrix() -> torch.Tensor:
    c = region_positions() * 100.0
    return torch.as_tensor(np.linalg.norm(c[:, None] - c[None], axis=2), dtype=torch.float32)       # mm


@torch.no_grad()
def peak_metrics(pred: torch.Tensor, src: torch.Tensor, D: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-sample tensors for a batch: pred, src (B, 994, T)."""
    pred_peak = pred.abs().amax(dim=2).argmax(dim=1); gt_amp = src.abs().amax(dim=2); gt_peak = gt_amp.argmax(dim=1); active = gt_amp > 0
    ar = torch.arange(pred.shape[0], device=pred.device)
    return dict(hit=active[ar, pred_peak].float(), le_peak=D[pred_peak, gt_peak], le_nearest=D[pred_peak].masked_fill(~active, float("inf")).amin(dim=1),
                cos=torch.nn.functional.cosine_similarity(src, pred, dim=1).mean(dim=1))
