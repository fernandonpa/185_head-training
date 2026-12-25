"""Hybrid H1 of the design document (ViTESI_new_combination_architectures_v2.docx): C3 residual stem + ViT-ESI encoder + low-rank head, plus a gated linear inverse initialised with sLORETA.

  EEG x (B, 75, 500)
    |-- C3 path : Conv1d k3 (75 -> 256) + residual Conv1d k3, LayerNorm, ReLU -> positional embedding + 6-layer pre-norm Transformer (ViT-ESI settings) -> Linear 256 -> 64 (no bias) -> Linear 64 -> 994
    |-- physics path : g * (W x),  W (994 x 75) initialised with the sLORETA operator of the leadfield the model is trained with, g = sigmoid(one learned logit per region)
  sources = C3 path + physics path                                                                                                                (3,702,394 parameters, checked in __main__)

Training (H1PL, same constructor arguments as models.vit.EEGViTpl so that main_train.py can build it unchanged):
  loss          L = L_cos + a * L_ms + b * L_fwd
     L_cos      the criterion of main_train.py (cosine similarity loss over the 994 regions, as for every other model)
     L_ms       mean of the same loss after mean pooling of prediction and target over 256 and over 64 groups of neighbouring regions (k-means of the region centres, fixed seed)
     L_fwd      1 - cos^2(EEG, leadfield @ prediction) per sample: the part of the EEG that the predicted sources cannot explain (scale-free). Computed on the SIMULATED training EEG only
  optimiser     Adam, lr 1e-3; the physics matrix W uses 0.1 x lr (it should stay close to its sLORETA start)
  EMA           exponential moving average of the weights (decay 0.999, with warm-up). The EMA weights are used for validation and are the weights that are saved (state_dict), so that
                `validation_loss`, early stopping and best_val_model.pt of the notebook all refer to the same weights
  logged        train_loss = L_cos (the objective of every other model), validation_loss = L_cos on the EMA weights (identical definition for all models), plus train_total, train_ms, train_fwd
  precision     the network runs under the Trainer's precision (16-mixed or 32-true); the physics path and every loss term are computed in float32 (autocast disabled there)
No real recording, no test sample and no label other than the simulated source activity is used. The leadfield is used for the sLORETA start of W, for L_fwd, and nothing else.

Settings from environment variables (set by the notebook): ESI_H1_LEADFIELD (path of the .mat leadfield that main_train.py also receives), ESI185_SOURCES_MAT (region positions, anatomy/sources_fsav_994.mat),
ESI_H1_MS_W (a, default 0.5), ESI_H1_FWD_W (b, default 0.1), ESI_H1_EMA (decay, default 0.999; 0 = off).
"""
import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl
from scipy.io import loadmat
from scipy.cluster.vq import kmeans2

try:
    from combo_models import Encoder, same_conv
except ImportError:                                                                  # imported as a module of another package
    from .combo_models import Encoder, same_conv

PARAMS_H1 = 3_702_394
NAME = "H1 hybrid (C3 + gated sLORETA skip)"


def load_leadfield(path):
    m = loadmat(str(path))
    G = m["G"] if "G" in m else m["fwd"] if "fwd" in m else next(v for k, v in m.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 2)
    return np.asarray(G, np.float64)


def sloreta_operator(G, lambda2=1.0 / 9.0):
    """sLORETA for fixed (constrained) orientations, identity noise covariance and no depth weighting: K = G^T (G G^T + lambda I)^-1, each row divided by sqrt of its resolution value,
    lambda = lambda2 * trace(G G^T) / n_electrodes (the MNE convention, lambda2 = 1/9 as in the sLORETA reference of the project).  G (n_electrodes, n_regions) -> W (n_regions, n_electrodes)"""
    n = G.shape[0]; C = G @ G.T; lam = lambda2 * np.trace(C) / n
    K = G.T @ np.linalg.inv(C + lam * np.eye(n)); R = np.einsum("ij,ji->i", K, G)          # diag(K G)
    assert np.all(R > 0), "resolution matrix has a non-positive diagonal"
    return K / np.sqrt(R)[:, None]


def pooling_matrices(positions, sizes=(256, 64), seed=0):
    """mean-pooling matrices (n_groups, n_regions) from k-means of the region positions (fixed seed: identical in every DDP process); empty clusters are dropped"""
    P = []
    for k in sizes:
        _, lab = kmeans2(np.asarray(positions, np.float64), k, minit="++", seed=seed, missing="warn")
        ids = np.unique(lab); M = np.zeros((len(ids), len(lab)), np.float32)
        for i, g in enumerate(ids): M[i, lab == g] = 1.0 / (lab == g).sum()
        P.append(M)
    return P


class H1Net(nn.Module):
    def __init__(self, n_in=75, n_out=994, n_times=500, dim=256, depth=6, heads=8, mlp=512, dropout=0.1, rank=64, W0=None):
        super().__init__()
        self.stem = same_conv(n_in, dim, 3); self.res = same_conv(dim, dim, 3); self.norm = nn.LayerNorm(dim)
        self.enc = Encoder(n_times=n_times, dim=dim, depth=depth, heads=heads, mlp=mlp, dropout=dropout)
        self.head_a = nn.Linear(dim, rank, bias=False); self.head_b = nn.Linear(rank, n_out)
        self.W = nn.Parameter(torch.zeros(n_out, n_in) if W0 is None else torch.as_tensor(W0, dtype=torch.float32).clone())
        self.gate = nn.Parameter(torch.zeros(n_out, 1))                                          # sigmoid(0) = 0.5 at the start

    def forward(self, x):                                                                         # (B, 75, T) -> (B, 994, T), float32
        h = self.stem(x); h = h + self.res(F.relu(h))
        z = self.enc(F.relu(self.norm(h.permute(0, 2, 1))))
        vit = self.head_b(self.head_a(z)).permute(0, 2, 1)
        with torch.autocast(device_type=x.device.type, enabled=False):                            # physics path in float32 also under 16-mixed
            phys = torch.sigmoid(self.gate.float()) * torch.einsum("rs,bst->brt", self.W.float(), x.float())
        return vit.float() + phys


class H1PL(pl.LightningModule):
    def __init__(self, combo_id=None, num_sensor=75, num_source=994, n_times=500, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.1,
                 optimizer=torch.optim.Adam, lr=1e-3, criterion=None, leadfield=None, positions=None, ms_weight=None, fwd_weight=None, ema_decay=None, w_lr_factor=0.1, rank=64):
        super().__init__()
        self.save_hyperparameters(ignore=["criterion", "optimizer", "leadfield", "positions"])
        self.optimizer, self.lr, self.criterion, self.w_lr_factor = optimizer, lr, criterion, w_lr_factor
        env = os.environ.get
        self.ms_w = float(env("ESI_H1_MS_W", 0.5) if ms_weight is None else ms_weight); self.fwd_w = float(env("ESI_H1_FWD_W", 0.1) if fwd_weight is None else fwd_weight)
        self.ema_decay = float(env("ESI_H1_EMA", 0.999) if ema_decay is None else ema_decay); self._ema = {}
        lf = leadfield if leadfield is not None else env("ESI_H1_LEADFIELD")
        G = None
        if lf is not None:                                           # training: leadfield known -> sLORETA start of W, forward-consistency loss, pooling groups
            G = load_leadfield(lf) if isinstance(lf, (str, os.PathLike)) else np.asarray(lf, np.float64)
            assert G.shape == (num_sensor, num_source), (G.shape, num_sensor, num_source)
        self.model = H1Net(num_sensor, num_source, n_times, embed_dim, depth, num_heads, mlp_dim, dropout, rank, None if G is None else self._scaled(sloreta_operator(G)))
        if G is not None:
            self.register_buffer("G", torch.tensor(G, dtype=torch.float32), persistent=False)
            pos = positions
            if pos is None and env("ESI185_SOURCES_MAT"): pos = loadmat(env("ESI185_SOURCES_MAT"))["positions"]
            if self.ms_w > 0:
                assert pos is not None and len(pos) == num_source, "region positions are needed for the multi-scale loss (ESI185_SOURCES_MAT or positions=)"
                for i, P in enumerate(pooling_matrices(pos)): self.register_buffer(f"P{i}", torch.tensor(P), persistent=False)

    @staticmethod
    def _scaled(W):                                                  # unit mean row norm: the physics path starts on the scale of the (max-normalised) EEG
        return W / np.linalg.norm(W, axis=1).mean()

    def forward(self, x): return self.model(x)

    def configure_optimizers(self):
        w = [self.model.W]; rest = [p for n, p in self.model.named_parameters() if n != "W"]
        return self.optimizer([dict(params=rest, lr=self.lr), dict(params=w, lr=self.lr * self.w_lr_factor)], lr=self.lr)

    # ---------------------------------------------------------------- losses
    def _losses(self, eeg, src, pred):
        with torch.autocast(device_type=eeg.device.type, enabled=False):
            eeg, src, pred = eeg.float(), src.float(), pred.float()
            l_cos = self.criterion(pred, src); total = l_cos; l_ms = l_fwd = pred.new_zeros(())
            if self.ms_w > 0 and hasattr(self, "P0"):
                pool = lambda P, z: torch.einsum("gr,brt->bgt", P, z)
                l_ms = 0.5 * (self.criterion(pool(self.P0, pred), pool(self.P0, src)) + self.criterion(pool(self.P1, pred), pool(self.P1, src))); total = total + self.ms_w * l_ms
            if self.fwd_w > 0 and hasattr(self, "G"):
                y = torch.einsum("er,brt->bet", self.G, pred); num = (eeg * y).sum((1, 2)); den = eeg.flatten(1).norm(dim=1) * y.flatten(1).norm(dim=1)
                l_fwd = (1.0 - (num / den.clamp_min(1e-12)) ** 2).mean(); total = total + self.fwd_w * l_fwd
        return total, l_cos, l_ms, l_fwd

    def training_step(self, batch, batch_idx):
        eeg, src = batch; eeg = eeg.float(); src = src.float()
        total, l_cos, l_ms, l_fwd = self._losses(eeg, src, self.forward(eeg))
        self.log("train_loss", l_cos, prog_bar=True, on_step=False, on_epoch=True)                  # the objective that every model reports
        self.log_dict({"train_total": total, "train_ms": l_ms, "train_fwd": l_fwd}, on_step=False, on_epoch=True)
        return total

    def validation_step(self, batch, batch_idx):
        eeg, src = batch; loss = self.criterion(self.forward(eeg.float()).float(), src.float())      # L_cos only, on the EMA weights (see on_validation_start)
        self.log("validation_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    # ---------------------------------------------------------------- EMA
    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.ema_decay <= 0: return
        d = min(self.ema_decay, (1.0 + self.global_step) / (10.0 + self.global_step))
        for n, p in self.model.named_parameters():
            e = self._ema.get(n)
            if e is None or e.device != p.device: self._ema[n] = p.detach().clone()
            else: e.mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def _swap_in_ema(self):
        self._live = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        for n, p in self.model.named_parameters(): p.copy_(self._ema[n])

    @torch.no_grad()
    def _restore_live(self):
        for n, p in self.model.named_parameters(): p.copy_(self._live[n])
        self._live = None

    def on_validation_start(self):
        self._swapped = bool(self._ema) and all(n in self._ema for n, _ in self.model.named_parameters())
        if self._swapped: self._swap_in_ema()

    def on_validation_end(self):
        if getattr(self, "_swapped", False): self._restore_live(); self._swapped = False

    def state_dict(self, *args, **kwargs):                           # the saved weights are the EMA weights (the ones that were validated)
        sd = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", "")
        for n, e in self._ema.items():
            k = f"{prefix}model.{n}"
            if k in sd: sd[k] = e.detach().clone()
        return sd


def _selftest():
    import sys, tempfile, copy
    torch.manual_seed(0); np.random.seed(0)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for lf_name in [f for f in ("leadfield_75_20k.mat", "leadfield_75map_20k.mat") if os.path.isfile(os.path.join(repo, "anatomy", f))]:
        G = load_leadfield(os.path.join(repo, "anatomy", lf_name)); assert G.shape == (75, 994)
        W = sloreta_operator(G); print(f"{lf_name}: sLORETA operator {W.shape}, mean row norm {np.linalg.norm(W, axis=1).mean():.3g}")
    pos = loadmat(os.path.join(repo, "anatomy", "sources_fsav_994.mat"))["positions"]
    P = pooling_matrices(pos); print("pooling groups:", [p.shape[0] for p in P], "| rows sum to 1:", all(np.allclose(p.sum(1), 1) for p in P), "| every region in exactly one group:", all(np.allclose(p.astype(bool).sum(0), 1) for p in P))
    sys.path.insert(0, os.path.join(repo, "model_training")); from utils.utl import CosineSimilarityLoss
    m = H1PL(criterion=CosineSimilarityLoss(), leadfield=os.path.join(repo, "anatomy", "leadfield_75_20k.mat"), positions=pos)
    n = sum(p.numel() for p in m.parameters()); assert n == PARAMS_H1, (n, PARAMS_H1); print("parameters", f"{n:,}", "(= prototype of the design document)")
    # the physics path alone reproduces a normalised sLORETA map; the C3 path adds on top
    x = torch.randn(4, 75, 500) * 0.3; s = torch.randn(4, 994, 500)
    y = m(x); assert y.shape == (4, 994, 500) and y.dtype == torch.float32
    # all parameters receive gradient (needed for DDP without find_unused_parameters)
    total, l_cos, l_ms, l_fwd = m._losses(x, s, y); total.backward()
    missing = [k for k, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]; assert not missing, missing
    print("losses", [round(float(v), 4) for v in (total, l_cos, l_ms, l_fwd)], "| all parameters have finite gradients")
    # L_fwd is 0 for a prediction that explains the EEG exactly, and scale free
    Gt = m.G; s0 = torch.randn(2, 994, 50); e0 = torch.einsum("er,brt->bet", Gt, s0); _, _, _, lf0 = m._losses(e0, s0, s0 * 3.0); assert float(lf0) < 1e-5, float(lf0)
    # L_ms is 0 for a perfect prediction
    _, lc, lm, _ = m._losses(e0, s0, s0.clone()); assert abs(float(lc) + 1.0) < 1e-4 and abs(float(lm) + 1.0) < 1e-4, (float(lc), float(lm))
    print("L_fwd(exact, scaled) =", float(lf0), "| L_cos/L_ms(perfect) =", round(float(lc), 4), round(float(lm), 4))
    # EMA: state_dict returns the EMA weights, validation swaps them in and restores the live weights
    m2 = H1PL(criterion=CosineSimilarityLoss(), leadfield=os.path.join(repo, "anatomy", "leadfield_75_20k.mat"), positions=pos, ema_decay=0.9)
    opt = torch.optim.Adam(m2.parameters(), 1e-2)
    for step in range(5):
        opt.zero_grad(); m2._losses(x, s, m2(x))[0].backward(); opt.step(); m2.global_step = step; m2.on_train_batch_end(None, None, step)
    live = {k: v.clone() for k, v in m2.model.state_dict().items()}; sd = m2.state_dict()
    assert any(not torch.equal(sd[f"model.{k}"], live[k]) for k in live), "EMA weights must differ from the live weights"
    m2.on_validation_start(); inside = {k: v.clone() for k, v in m2.model.state_dict().items()}; m2.on_validation_end()
    assert all(torch.equal(inside[k], sd[f"model.{k}"]) for k in live), "validation must run on the saved (EMA) weights"
    assert all(torch.equal(m2.model.state_dict()[k], live[k]) for k in live), "live weights must be restored after validation"
    # the saved weights load into an evaluation model that was built without a leadfield (no extra / missing keys)
    ev = H1PL(criterion=None); r = ev.load_state_dict(sd, strict=True); y1 = ev.eval()(x)
    assert y1.shape == (4, 994, 500); print("EMA swap / restore, strict reload into the evaluation model: ok")
    print("self-test passed")


if __name__ == "__main__":
    _selftest()
