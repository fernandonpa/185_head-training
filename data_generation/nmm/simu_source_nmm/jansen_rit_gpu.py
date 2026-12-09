"""Batched, GPU-capable reimplementation of the Jansen-Rit NMM simulation used by generate_tvb_data.py.

generate_tvb_data.py simulates ONE region_id at a time on CPU (via TVB/numpy): a 998-node Jansen-Rit
network with delayed sigmoidal coupling (TVB's `SigmoidalJansenRit`), Heun-stochastic integration, and
additive noise on the y4 state only. Across region_ids, the only thing that changes is which single
node has an elevated excitability `A`; the network topology, delays and noise statistics are identical.

That makes the ~994 region_id runs embarrassingly batchable: this module runs them together as one extra
tensor dimension ("batch") on GPU, using the exact TVB equations (see jansen_rit.py, coupling.py,
integrators.py, noise.py under this repo's venv for the reference source), instead of looping per region
in separate OS processes on CPU.

Not bit-identical to TVB's numpy RNG (each run would need a fresh, differently-seeded CPU-side
RandomState to match the original's `RandomState(0)` per call anyway, so bit-exactness was never on the
table). What is preserved: the dynamical equations, the delayed sparse coupling, the Heun-stochastic
scheme, the noise statistics, the per-chunk simulated duration, and the output file format
(`a<region_id>/mean_iter_<m>_a_iter_<region_id>_<chunk>.mat`), so downstream MATLAB code
(process_raw_nmm.m etc.) needs no change.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


# ----------------------------------------------------------------------------------------- connectivity
@dataclass
class Connectivity:
    n_regions: int
    weights: np.ndarray        # (n, n) directed connection strength, as in weights.txt
    tract_lengths: np.ndarray  # (n, n) mm, as in tract_lengths.txt


def load_connectivity_998(zip_path: str | Path) -> Connectivity:
    """Same file layout TVB's `connectivity.Connectivity.from_file` reads from connectivity_998.zip."""
    with zipfile.ZipFile(zip_path) as z:
        weights = np.loadtxt(io.TextIOWrapper(z.open("weights.txt")))
        tract_lengths = np.loadtxt(io.TextIOWrapper(z.open("tract_lengths.txt")))
    n = weights.shape[0]
    assert weights.shape == (n, n) and tract_lengths.shape == (n, n)
    return Connectivity(n_regions=n, weights=weights.astype(np.float64), tract_lengths=tract_lengths.astype(np.float64))


# ----------------------------------------------------------------------------------------- model constants
# JansenRit defaults (see tvb/simulator/models/jansen_rit.py), with generate_tvb_data.py's overrides applied:
# v0=6.0, p_max=0.15, p_min=0.03, mu=0.087 (mean_and_std[0][0]); A is per-region (baseline 3.25, one elevated to 3.6).
B_ = 22.0
a_ = 0.1
b_ = 0.05
v0_ = 6.0
nu_max_ = 0.0025
r_ = 0.56
J_ = 135.0
a1_ = 1.0
a2_ = 0.8
a3_ = 0.25
a4_ = 0.25
MU_ = 0.087
P_MAX_ = 0.15
P_MIN_ = 0.03
A_BASELINE = 3.25
A_ACTIVE = 3.6

# SigmoidalJansenRit coupling defaults (coupling.py): cmin=0, cmax=2*nu_max, midpoint=6.0 (==v0_ above), r=0.56, a=1.0
C_CMIN = 0.0
C_CMAX = 2.0 * nu_max_
C_MIDPOINT = 6.0
C_R = 0.56
C_A = 1.0

DT_MS = 0.5          # integrator.HeunStochastic dt = 2**-1
SPEED = 3.0          # Connectivity.speed default, mm/ms


def _phi_n_scaling(std: float = 1.0) -> float:
    """Additive-noise dispersion on the y4 equation, as computed in generate_tvb_data.py."""
    return (a_ * 3.25 * (P_MAX_ - P_MIN_) * 0.5 * std) ** 2 / 2.0


NSIG_Y4 = _phi_n_scaling(1.0)


# ----------------------------------------------------------------------------------------- batched network
class JansenRitNetworkGPU:
    """Batched Jansen-Rit + delayed sigmoidal coupling + Heun-stochastic integration.

    State layout: (6 state vars, n_regions, batch). `batch` indexes independent simulations that share
    the same connectivity/delays but can each elevate a different region's `A` (one elevated region per
    batch element, matching generate_tvb_data.py's `region_id` loop).
    """

    def __init__(self, conn: Connectivity, elevated_regions: list[int], device: str = "cuda", dt: float = DT_MS,
                 speed: float = SPEED, seed: int | None = None):
        wants_cuda = device == "cuda" or device.startswith("cuda:")
        self.device = torch.device(device if (not wants_cuda or torch.cuda.is_available()) else "cpu")
        self.dt = dt
        self.n = conn.n_regions
        self.batch = len(elevated_regions)
        self.gen = torch.Generator(device=self.device)
        if seed is not None:
            self.gen.manual_seed(seed)

        delays_ms = conn.tract_lengths / speed
        idelays = np.rint(delays_ms / dt).astype(np.int64)
        self.horizon = int(idelays.max()) + 1

        src, dst = np.nonzero(conn.weights)
        self.edge_src = torch.as_tensor(src, dtype=torch.long, device=self.device)
        self.edge_dst = torch.as_tensor(dst, dtype=torch.long, device=self.device)
        self.edge_delay = torch.as_tensor(idelays[dst, src], dtype=torch.long, device=self.device)
        self.edge_weight = torch.as_tensor(conn.weights[dst, src], dtype=torch.float32, device=self.device)
        self.nnz = self.edge_src.numel()

        # A: (n_regions, batch) -- baseline everywhere, A_ACTIVE at this batch element's elevated region.
        A = torch.full((self.n, self.batch), A_BASELINE, dtype=torch.float32, device=self.device)
        batch_idx = torch.arange(self.batch, device=self.device)
        region_idx = torch.as_tensor(elevated_regions, dtype=torch.long, device=self.device)
        A[region_idx, batch_idx] = A_ACTIVE
        self.A = A

        # state: y0..y5, shape (6, n_regions, batch); history ring buffer holds only y1,y2 (coupling vars).
        self.X = torch.zeros(6, self.n, self.batch, dtype=torch.float32, device=self.device)
        self.buffer = torch.zeros(self.horizon, 2, self.n, self.batch, dtype=torch.float32, device=self.device)
        self.step = 0

        self._sqrt_dt = float(np.sqrt(dt))
        self._gfun = torch.zeros(6, 1, 1, device=self.device)
        self._gfun[4, 0, 0] = float(np.sqrt(2.0 * NSIG_Y4))

    def _coupling(self) -> torch.Tensor:
        """Delayed sigmoidal coupling input ("lrc"), shape (n_regions, batch)."""
        t = self.step
        src_time_idx = (t - 1 - self.edge_delay) % self.horizon
        y1_src = self.buffer[src_time_idx, 0, self.edge_src, :]   # (nnz, batch)
        y2_src = self.buffer[src_time_idx, 1, self.edge_src, :]
        diff = y1_src - y2_src
        sig = C_CMIN + (C_CMAX - C_CMIN) / (1.0 + torch.exp(C_R * (C_MIDPOINT - diff)))
        contrib = self.edge_weight.unsqueeze(1) * sig            # (nnz, batch)
        coupling_in = torch.zeros(self.n, self.batch, device=self.device, dtype=torch.float32)
        coupling_in.index_add_(0, self.edge_dst, contrib)
        return coupling_in * C_A

    def _dfun(self, X: torch.Tensor, lrc: torch.Tensor) -> torch.Tensor:
        y0, y1, y2, y3, y4, y5 = X[0], X[1], X[2], X[3], X[4], X[5]
        sigm_y1_y2 = 2.0 * nu_max_ / (1.0 + torch.exp(r_ * (v0_ - (y1 - y2))))
        sigm_y0_1 = 2.0 * nu_max_ / (1.0 + torch.exp(r_ * (v0_ - (a1_ * J_ * y0))))
        sigm_y0_3 = 2.0 * nu_max_ / (1.0 + torch.exp(r_ * (v0_ - (a3_ * J_ * y0))))
        dy0 = y3
        dy1 = y4
        dy2 = y5
        dy3 = self.A * a_ * sigm_y1_y2 - 2.0 * a_ * y3 - a_ ** 2 * y0
        dy4 = self.A * a_ * (MU_ + a2_ * J_ * sigm_y0_1 + lrc) - 2.0 * a_ * y4 - a_ ** 2 * y1
        dy5 = B_ * b_ * (a4_ * J_ * sigm_y0_3) - 2.0 * b_ * y5 - b_ ** 2 * y2
        return torch.stack([dy0, dy1, dy2, dy3, dy4, dy5], dim=0)

    @torch.no_grad()
    def step_heun(self) -> torch.Tensor:
        """One Heun-stochastic step. Returns y1-y2 of the new state, shape (n_regions, batch)."""
        lrc = self._coupling()                     # computed once, reused for predictor and corrector
        noise = self._sqrt_dt * torch.randn(self.X.shape, generator=self.gen, device=self.device) * self._gfun
        m_dx = self._dfun(self.X, lrc)
        inter = self.X + self.dt * m_dx + noise
        dX = (m_dx + self._dfun(inter, lrc)) * self.dt / 2.0
        X_next = self.X + dX + noise
        self.buffer[self.step % self.horizon, 0] = X_next[1]
        self.buffer[self.step % self.horizon, 1] = X_next[2]
        self.X = X_next
        self.step += 1
        return X_next[1] - X_next[2]

    @torch.no_grad()
    def run_ms(self, duration_ms: float, out_device: str | None = "cpu", discard: bool = False) -> torch.Tensor | None:
        """Run for `duration_ms`, returning y1-y2 at every integration step: (n_steps, n_regions, batch).

        The full trace is `n_steps * n_regions * batch * 4` bytes -- at batch=994 and a few seconds this
        is tens of GB, far past a T4's ~15 GB, so it is NOT accumulated on `self.device` (GPU): each
        step's result is written straight into a tensor on `out_device` (CPU by default) as it's
        produced, keeping GPU memory bounded by the model's own state/buffer/transients regardless of
        n_steps or batch size. Pass `discard=True` for pure timing (returns None, nothing is stored).
        """
        n_steps = int(round(duration_ms / self.dt))
        if discard:
            for _ in range(n_steps):
                self.step_heun()
            return None
        out_device = out_device or self.device
        out = torch.empty(n_steps, self.n, self.batch, dtype=torch.float32, device=out_device)
        same_device = torch.device(out_device) == self.device
        for i in range(n_steps):
            step_out = self.step_heun()
            out[i] = step_out if same_device else step_out.to(out_device, non_blocking=True)
        return out
