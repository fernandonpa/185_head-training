"""Architectures A and B of the design document (ViTESI_new_combination_architectures_v2.docx), as trainable models for the notebooks of this folder.

  A  region-query decoder.  The 75 electrodes become tokens (shared temporal convolution + embedding of the electrode position).  Each of the 994 regions is a query built from its centroid position and its
     leadfield column.  At every (coarse) time step the 994 queries read the 75 electrode tokens by cross-attention, then two layers of attention restricted to the 16 nearest regions exchange information
     between neighbouring regions, then two temporal blocks (depthwise convolution k9 + feed-forward) with weights shared by all regions, and a linear read-out.
     Deviations from the prototype of the design document that are NECESSARY to train the model (the prototype only checked shapes on 8 time steps):
       * the decoder runs on a coarser time grid (stride ESI_A_STRIDE, default 10: 500 samples -> 50 steps).  The electrode convolution has kernel 2 x stride, so every output step sees its whole stride interval, and
         the read-out is a linear layer that gives `stride` values per region and step (1D pixel shuffle), so the output has again 500 samples.  Dense attention over 994 queries at 500 steps does not fit in memory.
       * the neighbour attention is sparse (16 nearest regions by centroid distance, including the region itself), evaluated in chunks with gradient checkpointing.
       * a LayerNorm is added before each feed-forward layer and one after the electrode tokens (stability).
  B  sharp and broad experts.  Shared C3 stem -> ViT-ESI encoder (6 layers) -> linear head 256 -> 994 (sharp expert); wide Conv1d (75 -> 2048, k5, no bias) on the raw EEG + ReLU + linear 2048 -> 994 (broad expert);
     a grouped 1x1 convolution (one gate per region, 2 inputs) gives g in (0, 1);  output = g * sharp + (1 - g) * broad.   6,608,008 parameters (as in the design document).

  B2 (ViTESI_improved_architectures_v3.docx) B with: learnable temporal smoothing (depthwise Conv1d k31, Hann start) in front of the broad expert, a narrower broad expert (1024 channels, low-rank output 1024 -> 128 -> 994),
     a gate that also receives a per-sample global summary of the encoder tokens (mean over time, Linear 256 -> 16 -> 994), and auxiliary cosine losses (weight ESI_B2_AUX, default 0.3) on each expert alone.  4,469,919 parameters.
  B4  B2 with the ORIGINAL ViT-ESI input (Linear 75 -> 256 per time step) and encoder as the sharp expert instead of the C3 stem + residual + LayerNorm; smoothed low-rank broad expert, gate with global term and auxiliary losses as in B2.
  B3 (same document) B with the ORIGINAL ViT-ESI input and encoder as the sharp expert (Linear 75 -> 256 per time step, positional embedding, 6 layers, Linear 256 -> 994) instead of the C3 stem; broad expert and gate as in B.  6,372,232 parameters.

Both are trained exactly like H1 (h1_model.H1PL): L = L_cos + 0.5 L_ms + 0.1 L_fwd, EMA of the weights (the EMA weights are validated and saved), everything outside the network in float32.  The leadfield is used for the query
inputs of A (fixed buffers saved in the weights file), for L_fwd and for nothing else; no real recording is used.

Settings from environment variables (set by the notebook): ESI_H1_LEADFIELD, ESI185_SOURCES_MAT, ESI_A_ELECTRODES (anatomy/electrode_75.mat or electrode_75map.mat), ESI_H1_MS_W, ESI_H1_FWD_W, ESI_H1_EMA (see h1_model.py),
ESI_A_DIM (64), ESI_A_STRIDE (10), ESI_A_KNB (16), ESI_A_CHUNK (200 sequences per checkpointed chunk).
"""
import os
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from scipy.io import loadmat

try:
    from combo_models import Encoder, same_conv
    from h1_model import H1PL, load_leadfield
except ImportError:
    from .combo_models import Encoder, same_conv
    from .h1_model import H1PL, load_leadfield

PARAMS = {"A": 134_154, "B": 6_608_008, "B2": 4_469_919, "B3": 6_372_232, "B4": 4_234_143}       # A: width 64, stride 10, 16 neighbours (the prototype of the design document has 132,225 without the stride convolution, read-out, extra LayerNorms)
NAMES = {"A": "A region-query decoder", "B": "B sharp + broad experts", "B2": "B2 noise-aware gated experts", "B3": "B3 ViT-ESI input + broad expert", "B4": "B4 noise-aware experts, ViT-ESI input"}


def load_electrodes(path):
    m = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    e = np.atleast_1d(next(v for k, v in m.items() if not k.startswith("__")))
    return np.array([[float(x.X), float(x.Y), float(x.Z)] for x in e], np.float64)            # mm, head frame


def geometry(G, pos, elec, k_nb):
    """fixed inputs of A: electrode positions (n_e, 3), query inputs (n_r, 3 + n_e), neighbour table (n_r, k_nb)"""
    xyz_e = (elec - elec.mean(0)) / 100.0                                                       # mm -> about +-1
    p = (pos - pos.mean(0)) / 0.1                                                                # m -> about +-1
    cols = G.T / np.linalg.norm(G, axis=0).mean()                                                # leadfield column of every region, relative sensitivities kept
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    nbr = np.argsort(d, axis=1, kind="stable")[:, :k_nb]                                         # nearest regions, the region itself first (distance 0)
    return xyz_e.astype(np.float32), np.concatenate([p, cols], 1).astype(np.float32), nbr.astype(np.int64)


class NbAttention(nn.Module):
    """attention of every region over its k nearest regions; pre-norm, residual, feed-forward (the design 'neighbour attention' layer)"""
    def __init__(self, d, heads):
        super().__init__(); self.h, self.dh = heads, d // heads
        self.ln = nn.LayerNorm(d); self.qp, self.kp, self.vp, self.op = (nn.Linear(d, d) for _ in range(4))
        self.ln2 = nn.LayerNorm(d); self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h, nbr):                                                                   # h (n, R, d), nbr (R, K) -> (n, R, d)
        n, R, d = h.shape; K = nbr.shape[1]; g = self.ln(h)
        q = self.qp(g).view(n, R, self.h, self.dh); k = self.kp(g)[:, nbr].view(n, R, K, self.h, self.dh); v = self.vp(g)[:, nbr].view(n, R, K, self.h, self.dh)
        a = torch.softmax(torch.einsum("nrhd,nrkhd->nrhk", q, k) / math.sqrt(self.dh), dim=-1)
        h = h + self.op(torch.einsum("nrhk,nrkhd->nrhd", a, v).reshape(n, R, d))
        return h + self.ffn(self.ln2(h))


class ArchA(nn.Module):
    def __init__(self, n_in=75, n_out=994, d=64, heads=4, k_nb=16, stride=10, chunk=200, n_nb=2, n_tblk=2, geom=None):
        super().__init__(); self.d, self.heads, self.stride, self.chunk, self.n_out = d, heads, stride, chunk, n_out
        assert stride % 2 == 0 and d % heads == 0
        self.tconv = nn.Conv1d(1, d, 2 * stride, stride=stride, padding=stride // 2)             # shared by all electrodes; every step sees its whole stride interval
        self.xyz = nn.Sequential(nn.Linear(3, d), nn.ReLU(), nn.Linear(d, d)); self.ln_tok = nn.LayerNorm(d)
        self.q = nn.Sequential(nn.Linear(3 + n_in, d), nn.ReLU(), nn.Linear(d, d)); self.ln_q = nn.LayerNorm(d)
        self.cq, self.ck, self.cv, self.co = (nn.Linear(d, d) for _ in range(4))
        self.nb = nn.ModuleList([NbAttention(d, heads) for _ in range(n_nb)])
        self.tblk = nn.ModuleList([nn.ModuleDict(dict(dw=nn.Conv1d(d, d, 9, padding=4, groups=d), ln=nn.LayerNorm(d), pw=nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)))) for _ in range(n_tblk)])
        self.out = nn.Linear(d, stride)                                                             # `stride` output samples per region and coarse step
        xyz_e, qin, nbr = geom if geom is not None else (np.zeros((n_in, 3), np.float32), np.zeros((n_out, 3 + n_in), np.float32), np.zeros((n_out, k_nb), np.int64))
        self.register_buffer("xyz_e", torch.tensor(xyz_e)); self.register_buffer("qin", torch.tensor(qin)); self.register_buffer("nbr", torch.tensor(nbr))     # saved with the weights

    def spatial(self, tok):                                                                      # (n, 75, d) electrode tokens of n (sample, step) pairs -> (n, R, d)
        n, E, d = tok.shape; H, dh = self.heads, d // self.heads
        qe = self.ln_q(self.q(self.qin))                                                         # (R, d) region queries, identical for all pairs
        q = self.cq(qe).view(1, -1, H, dh).transpose(1, 2).expand(n, -1, -1, -1)                  # (n, H, R, dh)
        k = self.ck(tok).view(n, E, H, dh).transpose(1, 2); v = self.cv(tok).view(n, E, H, dh).transpose(1, 2)
        h = qe.unsqueeze(0) + self.co(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, -1, d))
        for layer in self.nb: h = layer(h, self.nbr)
        return h

    def forward(self, x):                                                                         # (B, E, T) -> (B, R, T)
        B, E, T = x.shape; s = self.stride; d = self.d; R = self.n_out
        tok = self.tconv(x.reshape(B * E, 1, T)); Tp = tok.shape[-1]
        assert Tp * s == T, (T, s, Tp)
        tok = self.ln_tok(tok.reshape(B, E, d, Tp).permute(0, 3, 1, 2) + self.xyz(self.xyz_e)[None, None]).reshape(B * Tp, E, d)         # (B*T', E, d)
        parts = []
        for c in tok.split(self.chunk, 0):
            parts.append(checkpoint(self.spatial, c, use_reentrant=False) if (self.training and torch.is_grad_enabled()) else self.spatial(c))
        h = torch.cat(parts, 0).reshape(B, Tp, R, d).permute(0, 2, 3, 1).reshape(B * R, d, Tp)       # (B*R, d, T')
        for m in self.tblk: h = h + m["pw"](m["ln"](m["dw"](h).transpose(1, 2))).transpose(1, 2)
        return self.out(h.transpose(1, 2)).reshape(B, R, Tp * s).float()                           # (B*R, T', s) -> (B, R, T)


class ArchB(nn.Module):
    def __init__(self, n_in=75, n_out=994, n_times=500, dim=256, depth=6, heads=8, mlp=512, dropout=0.1, wide=2048):
        super().__init__()
        self.stem = same_conv(n_in, dim, 3); self.res = same_conv(dim, dim, 3); self.norm = nn.LayerNorm(dim)
        self.enc = Encoder(n_times=n_times, dim=dim, depth=depth, heads=heads, mlp=mlp, dropout=dropout); self.out = nn.Linear(dim, n_out)          # sharp expert
        self.b1 = nn.Conv1d(n_in, wide, 5, padding=2, bias=False); self.b2 = nn.Linear(wide, n_out, bias=False)                                   # broad expert
        self.gate = nn.Conv1d(2 * n_out, n_out, 1, groups=n_out); nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)               # g = 0.5 at the start

    def forward(self, x):                                                                         # (B, 75, T) -> (B, 994, T)
        h = self.stem(x); h = h + self.res(F.relu(h))
        s = self.out(self.enc(F.relu(self.norm(h.permute(0, 2, 1))))).permute(0, 2, 1)
        b = self.b2(F.relu(self.b1(x)).permute(0, 2, 1)).permute(0, 2, 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            s, b = s.float(), b.float(); g = torch.sigmoid(self.gate(torch.stack([s, b], 2).reshape(x.shape[0], -1, x.shape[2])))
            return g * s + (1.0 - g) * b


class ArchB2(nn.Module):
    """B2: sharp expert (C3 stem + ViT-ESI encoder + linear head) and a smoothed, low-rank broad expert, mixed by a gate that sees a global summary of the encoder tokens"""
    def __init__(self, n_in=75, n_out=994, n_times=500, dim=256, depth=6, heads=8, mlp=512, dropout=0.1, wide=1024, rank=128, smooth_k=31, gate_rank=16, vit_input=False):
        super().__init__(); self.vit_input = vit_input
        if vit_input: self.in_proj = nn.Linear(n_in, dim)                                                                                              # B4: the input layer of ViT-ESI
        else: self.stem = same_conv(n_in, dim, 3); self.res = same_conv(dim, dim, 3); self.norm = nn.LayerNorm(dim)
        self.enc = Encoder(n_times=n_times, dim=dim, depth=depth, heads=heads, mlp=mlp, dropout=dropout); self.out = nn.Linear(dim, n_out)                 # sharp expert
        self.smooth = nn.Conv1d(n_in, n_in, smooth_k, padding=smooth_k // 2, groups=n_in, bias=False)                                                       # learnable temporal smoothing per electrode, Hann start
        with torch.no_grad(): w = torch.hann_window(smooth_k, periodic=False); self.smooth.weight.copy_((w / w.sum()).expand(n_in, 1, smooth_k))
        self.b1 = nn.Conv1d(n_in, wide, 5, padding=2, bias=False); self.b2a = nn.Linear(wide, rank, bias=False); self.b2b = nn.Linear(rank, n_out, bias=False)   # broad expert, low-rank read-out
        self.gate_loc = nn.Conv1d(2 * n_out, n_out, 1, groups=n_out); nn.init.zeros_(self.gate_loc.weight); nn.init.zeros_(self.gate_loc.bias)
        self.gate_a = nn.Linear(dim, gate_rank, bias=False); self.gate_b = nn.Linear(gate_rank, n_out); nn.init.zeros_(self.gate_b.weight); nn.init.zeros_(self.gate_b.bias)   # global, per-sample term

    def forward(self, x, return_experts=False):                                                   # (B, 75, T) -> (B, 994, T)
        if self.vit_input: z = self.enc(self.in_proj(x.permute(0, 2, 1)))                                                                                    # (B, T, dim)
        else: h = self.stem(x); h = h + self.res(F.relu(h)); z = self.enc(F.relu(self.norm(h.permute(0, 2, 1))))                                         # (B, T, dim)
        s = self.out(z).permute(0, 2, 1)
        b = self.b2b(self.b2a(F.relu(self.b1(self.smooth(x))).permute(0, 2, 1))).permute(0, 2, 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            s, b = s.float(), b.float()
            logit = self.gate_loc(torch.stack([s, b], 2).reshape(x.shape[0], -1, x.shape[2])) + self.gate_b(self.gate_a(z.float().mean(1))).unsqueeze(-1)
            g = torch.sigmoid(logit); y = g * s + (1.0 - g) * b
        return (y, s, b) if return_experts else y


class ArchB3(nn.Module):
    """B3: B with the original ViT-ESI input and encoder as the sharp expert (no C3 stem); broad expert and gate as in B"""
    def __init__(self, n_in=75, n_out=994, n_times=500, dim=256, depth=6, heads=8, mlp=512, dropout=0.1, wide=2048):
        super().__init__()
        self.in_proj = nn.Linear(n_in, dim); self.enc = Encoder(n_times=n_times, dim=dim, depth=depth, heads=heads, mlp=mlp, dropout=dropout); self.out = nn.Linear(dim, n_out)
        self.b1 = nn.Conv1d(n_in, wide, 5, padding=2, bias=False); self.b2 = nn.Linear(wide, n_out, bias=False)
        self.gate = nn.Conv1d(2 * n_out, n_out, 1, groups=n_out); nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        s = self.out(self.enc(self.in_proj(x.permute(0, 2, 1)))).permute(0, 2, 1); b = self.b2(F.relu(self.b1(x)).permute(0, 2, 1)).permute(0, 2, 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            s, b = s.float(), b.float(); g = torch.sigmoid(self.gate(torch.stack([s, b], 2).reshape(x.shape[0], -1, x.shape[2]))); return g * s + (1.0 - g) * b


class ArchPL(H1PL):
    """same training as H1PL (losses, EMA, saved EMA weights); only the network differs.  ARCH = "A" or "B" (subclasses)"""
    ARCH = None

    def __init__(self, **kw):                                                                    # keywords of main_train.py: num_sensor, num_source, n_times, embed_dim, depth, num_heads, mlp_dim, dropout, optimizer, lr, criterion
        electrodes = kw.pop("electrodes", None)
        super().__init__(**kw)
        env = os.environ.get; nS, nR, T = kw.get("num_sensor", 75), kw.get("num_source", 994), kw.get("n_times", 500)
        if self.ARCH in ("B2", "B4"):
            self.model = ArchB2(nS, nR, T, kw.get("embed_dim", 256), kw.get("depth", 6), kw.get("num_heads", 8), kw.get("mlp_dim", 512), kw.get("dropout", 0.1), vit_input=self.ARCH == "B4"); self.aux_w = float(env("ESI_B2_AUX", 0.3))
        elif self.ARCH == "B3":
            self.model = ArchB3(nS, nR, T, kw.get("embed_dim", 256), kw.get("depth", 6), kw.get("num_heads", 8), kw.get("mlp_dim", 512), kw.get("dropout", 0.1))
        elif self.ARCH == "B":
            self.model = ArchB(nS, nR, T, kw.get("embed_dim", 256), kw.get("depth", 6), kw.get("num_heads", 8), kw.get("mlp_dim", 512), kw.get("dropout", 0.1))
        else:
            kn = int(env("ESI_A_KNB", 16)); geom = None; lf = kw.get("leadfield") if kw.get("leadfield") is not None else env("ESI_H1_LEADFIELD")
            if lf is not None:                                                                     # training: fixed geometry of this electrode set
                G = load_leadfield(lf) if isinstance(lf, (str, os.PathLike)) else np.asarray(lf, np.float64)
                pos = kw.get("positions") if kw.get("positions") is not None else loadmat(env("ESI185_SOURCES_MAT"))["positions"]
                ep = electrodes if electrodes is not None else env("ESI_A_ELECTRODES"); assert ep is not None, "ESI_A_ELECTRODES (electrode_75.mat or electrode_75map.mat) is needed for A"
                elec = np.asarray(ep, np.float64) if not isinstance(ep, (str, os.PathLike)) else load_electrodes(ep)
                assert elec.shape == (nS, 3) and G.shape == (nS, nR) and pos.shape == (nR, 3), (elec.shape, G.shape, pos.shape)
                geom = geometry(G, np.asarray(pos, np.float64), elec, kn)
            self.model = ArchA(nS, nR, int(env("ESI_A_DIM", 64)), 4, kn, int(env("ESI_A_STRIDE", 10)), int(env("ESI_A_CHUNK", 200)), geom=geom)

    def configure_optimizers(self):                                                              # one learning rate for all parameters (no physics matrix)
        return self.optimizer(self.parameters(), lr=self.lr)


    def training_step(self, batch, batch_idx):
        if self.ARCH not in ("B2", "B4"): return super().training_step(batch, batch_idx)
        eeg, src = batch; eeg = eeg.float(); src = src.float()
        y, s, b = self.model(eeg, True); total, l_cos, l_ms, l_fwd = self._losses(eeg, src, y)
        with torch.autocast(device_type=eeg.device.type, enabled=False): l_aux = 0.5 * (self.criterion(s.float(), src) + self.criterion(b.float(), src))     # each expert alone must be a valid solution
        total = total + self.aux_w * l_aux
        self.log("train_loss", l_cos, prog_bar=True, on_step=False, on_epoch=True)
        self.log_dict({"train_total": total, "train_ms": l_ms, "train_fwd": l_fwd, "train_aux": l_aux}, on_step=False, on_epoch=True)
        return total


class ArchAPL(ArchPL): ARCH = "A"
class ArchBPL(ArchPL): ARCH = "B"
class ArchB2PL(ArchPL): ARCH = "B2"
class ArchB3PL(ArchPL): ARCH = "B3"
class ArchB4PL(ArchPL): ARCH = "B4"
CLS = {"A": ArchAPL, "B": ArchBPL, "B2": ArchB2PL, "B3": ArchB3PL, "B4": ArchB4PL}


def count(m): return sum(p.numel() for p in m.parameters())


def _selftest(arch="A", quick=False):
    import sys
    torch.manual_seed(0); np.random.seed(0)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); anat = os.path.join(repo, "anatomy")
    sys.path.insert(0, os.path.join(repo, "model_training")); from utils.utl import CosineSimilarityLoss
    lf = os.environ.get("ESI_H1_LEADFIELD") or os.path.join(anat, "leadfield_75_20k.mat")
    el = os.environ.get("ESI_A_ELECTRODES") or os.path.join(anat, "electrode_75.mat")
    pos = loadmat(os.path.join(anat, "sources_fsav_994.mat"))["positions"]; os.environ.setdefault("ESI185_SOURCES_MAT", os.path.join(anat, "sources_fsav_994.mat"))
    cls = CLS[arch]
    m = cls(criterion=CosineSimilarityLoss(), leadfield=lf, positions=pos, electrodes=el if arch == "A" else None); net = m.model
    n = count(net); print(f"{NAMES[arch]}: parameters {n:,}")
    assert n == PARAMS[arch], (n, PARAMS[arch])
    x = torch.randn(2, 75, 500) * 0.3; s = torch.randn(2, 994, 500)
    net.train(); y = m(x); assert y.shape == (2, 994, 500) and y.dtype == torch.float32 and torch.isfinite(y).all()
    total, l_cos, l_ms, l_fwd = m._losses(x, s, y); total.backward()
    bad = [k for k, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]; assert not bad, bad
    print("losses", [round(float(v.detach()), 4) for v in (total, l_cos, l_ms, l_fwd)], "| all parameters have finite gradients")
    if arch in ("B2", "B4"):
        net.zero_grad(); out = m.training_step((x, s), 0); assert torch.isfinite(out); out.backward()
        bad = [k for k, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]; assert not bad, bad
        net.eval(); y_, s_, b_ = net(x, True); assert torch.allclose(y_, net(x)) and s_.shape == b_.shape == y_.shape
        with torch.no_grad(): g0 = torch.sigmoid(net.gate_loc(torch.stack([s_, b_], 2).reshape(2, -1, 500)) + net.gate_b(net.gate_a(torch.zeros(2, 256))).unsqueeze(-1))
        assert float((g0 - 0.5).abs().max()) < 1e-6, "the gate must start at 0.5"
        w = net.smooth.weight; assert torch.allclose(w.sum(-1), torch.ones(75, 1), atol=1e-5), "the smoothing filters start as normalised Hann windows"
        print(f"{arch}: training step with the auxiliary expert losses has finite gradients for every parameter; gate starts at 0.5; smoothing starts as a Hann window: ok")
    if arch == "A":
        # (1) the sparse neighbour attention equals dense attention restricted to the same neighbours; (2) checkpointing does not change output or gradients; (3) the output depends on the electrode signals of every time step
        torch.manual_seed(1); R, K, d, H = 40, 6, 16, 4; layer = NbAttention(d, H).eval(); h = torch.randn(3, R, d); nbr = torch.stack([torch.randperm(R)[:K] for _ in range(R)])
        out = layer(h, nbr); g = layer.ln(h); q, k, v = (f(g).view(3, R, H, d // H) for f in (layer.qp, layer.kp, layer.vp)); mask = torch.zeros(R, R, dtype=torch.bool); mask[torch.arange(R)[:, None], nbr] = True
        sc = torch.einsum("nrhd,nshd->nhrs", q, k) / math.sqrt(d // H); sc = sc.masked_fill(~mask[None, None], float("-inf")); ref = h + layer.op(torch.einsum("nhrs,nshd->nrhd", torch.softmax(sc, -1), v).reshape(3, R, d)); ref = ref + layer.ffn(layer.ln2(ref))
        assert torch.allclose(out, ref, atol=1e-5), float((out - ref).abs().max()); print("sparse neighbour attention == dense masked attention: ok")
        net.zero_grad(); net.train(); net.chunk = 7; y1 = net(x); y1.square().mean().backward(); g1 = torch.cat([p.grad.flatten() for p in net.parameters()]); net.zero_grad()
        net.eval(); net.chunk = 10**6; y2 = net(x); y2.square().mean().backward(); g2 = torch.cat([p.grad.flatten() for p in net.parameters()]); net.zero_grad(); net.chunk = 200      # eval mode: no checkpointing
        assert torch.allclose(y1, y2, atol=1e-5) and torch.allclose(g1, g2, atol=1e-4, rtol=1e-3), (float((y1 - y2).abs().max()), float((g1 - g2).abs().max())); print("chunked + checkpointed == single pass (output and gradients): ok")
        net.eval(); x2 = x.clone(); x2[:, :, 123] += 1.0
        with torch.no_grad(): dy = (net(x2) - net(x)).abs().sum((0, 1))
        assert dy[120:130].min() > 0, "the output of the stride interval of the perturbed sample must change"
        print("perturbation of the EEG at sample 123 changes the output in", int((dy > 0).sum()), "of 500 samples")
    # EMA swap / restore and a strict reload (also of the fixed buffers) into a model that is built WITHOUT data, as the evaluation does
    m2 = cls(criterion=CosineSimilarityLoss(), leadfield=lf, positions=pos, electrodes=el if arch == "A" else None, ema_decay=0.9); opt = torch.optim.Adam(m2.parameters(), 1e-3)
    for step in range(3):
        opt.zero_grad(); m2._losses(x, s, m2(x))[0].backward(); opt.step(); m2.on_train_batch_end(None, None, step)
    live = {k: v.clone() for k, v in m2.model.state_dict().items()}; sd = m2.state_dict()
    assert any(not torch.equal(sd[f"model.{k}"], live[k]) for k in live if live[k].is_floating_point() and k in m2._ema), "EMA weights must differ from the live weights"
    m2.on_validation_start(); inside = {k: v.clone() for k, v in m2.model.state_dict().items()}; m2.on_validation_end()
    assert all(torch.equal(inside[k], sd[f"model.{k}"]) for k in live), "validation must run on the saved (EMA) weights"; assert all(torch.equal(m2.model.state_dict()[k], live[k]) for k in live), "live weights must be restored"
    env_bak = {k: os.environ.pop(k) for k in ("ESI_H1_LEADFIELD", "ESI_A_ELECTRODES") if k in os.environ}
    ev = cls(criterion=None); ev.load_state_dict(sd, strict=True); ev.eval(); m2.eval()
    m2.on_validation_start()                                                                       # EMA weights in
    with torch.no_grad(): d_ = float((ev(x) - m2(x)).abs().max())
    m2.on_validation_end(); assert d_ < 1e-5, d_
    os.environ.update(env_bak); print("EMA swap / restore; strict reload into the evaluation model (no data) gives identical maps: ok")
    print("self-test passed")


def _benchmark(arch="A", batch=32):
    """one training step at the real batch size on the GPU (memory and time); prints an estimate of the time per epoch (6400 training samples / global batch 64 = 100 steps).  Without a GPU only the code path is run (bfloat16, no estimate)"""
    import time, sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"; gpu = dev == "cuda"
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(repo, "model_training")); from utils.utl import CosineSimilarityLoss
    pos = loadmat(os.environ["ESI185_SOURCES_MAT"])["positions"]; cls = CLS[arch]
    m = cls(criterion=CosineSimilarityLoss(), leadfield=os.environ["ESI_H1_LEADFIELD"], positions=pos, electrodes=os.environ.get("ESI_A_ELECTRODES")).to(dev).train()
    opt = torch.optim.Adam(m.parameters(), 1e-3); scaler = torch.amp.GradScaler("cuda", enabled=gpu); x = torch.randn(batch, 75, 500, device=dev) * 0.3; s = torch.randn(batch, 994, 500, device=dev)
    for i in range(5):
        if i == 2:
            if gpu: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
        opt.zero_grad()
        with torch.autocast(dev, dtype=torch.float16 if gpu else torch.bfloat16): loss = m._losses(x, s, m(x))[0]
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); m.on_train_batch_end(None, None, i)
    if gpu: torch.cuda.synchronize()
    dt = (time.time() - t0) / 3
    if gpu: print(f"[benchmark] {NAMES[arch]}, batch {batch}, 16-mixed: {dt:.2f} s per step, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; about {dt * 100 / 60:.1f} min per epoch, {dt * 100 * 100 / 3600:.1f} h for 100 epochs (validation not included)")
    else: print(f"[benchmark] no GPU: code path ok ({dt:.1f} s per step on the CPU, batch {batch})")


if __name__ == "__main__":
    import sys
    a = sys.argv[1] if len(sys.argv) > 1 else "A"; _selftest(a)
