"""Ten combinations of the 1D-CNN and ViT-ESI (figure cnn_vit_esi_combinations.svg), as PyTorch Lightning modules with the same interface as models/vit.py:EEGViTpl.

Input  (B, 75, 500)  EEG,   output (B, 994, 500)  source activity.  All combinations use the ViT-ESI settings of the final runs (embed 256, depth 6, 8 heads, FFN 512, dropout 0.1,
pre-norm encoder, learned positional embedding) and the 1D-CNN settings of the final runs (Conv1d 75 -> 4096, kernel 5, no bias; Linear 4096 -> 994, no bias).
The total parameter count of every combination equals the number in the figure (checked in `python combo_models.py`).

 1 conv tokenizer      Conv1d k5 (75 -> 256) replaces the Linear input projection
 2 multi-scale stem    Conv k3 / k5 / k9 (75 -> 256 each), concat (768), Conv1d k1 (768 -> 256)
 3 residual stem       Conv1d k3 (75 -> 256), residual conv k3 (256 -> 256), add, LayerNorm, ReLU (TH-DeepSIF style embedding)
 4 ViT then conv head  encoder, Conv1d k5 (256 -> 512) + ReLU, Conv1d k1 (512 -> 994)
 5 conv sandwich       Conv1d k5 (75 -> 256) in, encoder, Conv1d k5 (256 -> 256) + ReLU, Conv1d k1 (256 -> 994) out
 6 conformer layers    every encoder layer = attention, depthwise Conv k5 (with LayerNorm and residual), FFN
 7 parallel concat     A: the 1D-CNN (4096 hidden, ReLU), B: ViT-ESI; concat the two (500, 994) outputs, Linear 1988 -> 994
 8 CNN skip + ViT      Conv1d k5 (75 -> 994, bias) + ViT-ESI output (the ViT learns a correction of a conv baseline)
 9 cascade refine      full 1D-CNN gives S0 (994, 500); concat EEG and S0 (1069), Linear 1069 -> 256, encoder, Linear 256 -> 994, add S0
10 dilated stem        Conv1d k5 d1 / d2 / d4 (75 -> 256 -> 256 -> 256), ReLU after each

Training: `ComboPL` is used through kaggle_combos/train_combo.py (it replaces models.vit.EEGViTpl in the team's main_train.py, selected by the environment variable ESI_COMBO).
"""
import os
import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl

NAMES = {1: "Conv tokenizer", 2: "Multi-scale stem", 3: "Residual stem", 4: "ViT then conv head", 5: "Conv sandwich", 6: "Conformer layers", 7: "Parallel concat", 8: "CNN skip + ViT", 9: "Cascade refine", 10: "Dilated stem"}
PARAMS = {1: 3_642_338, 2: 4_070_114, 3: 3_801_314, 4: 4_475_874, 5: 3_970_274, 6: 3_577_826, 7: 11_150_028, 8: 3_939_282, 9: 9_427_426, 10: 4_298_210}     # the "Total" of the figure
PARAMS_VIT, PARAMS_CNN = 3_565_538, 5_607_424


def same_conv(cin, cout, k, dilation=1, bias=True):
    return nn.Conv1d(cin, cout, k, padding=dilation * (k - 1) // 2, dilation=dilation, bias=bias)       # 'same' length for odd k


class Encoder(nn.Module):
    """positional embedding + dropout + the pre-norm Transformer encoder of ViT-ESI; (B, T, D) -> (B, T, D)"""
    def __init__(self, n_times=500, dim=256, depth=6, heads=8, mlp=512, dropout=0.1, layer=None):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, n_times, dim)); self.pos_drop = nn.Dropout(dropout)
        if layer is None:
            layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        else:
            self.encoder = nn.Sequential(*[layer() for _ in range(depth)])
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        return self.encoder(self.pos_drop(x + self.pos_embed))


class ConformerLayer(nn.Module):
    """pre-norm: x + Attn(LN x);  x + DWConv_k5(LN x);  x + FFN(LN x)   (per layer: the 527,104 parameters of the ViT layer + 2,048)"""
    def __init__(self, dim=256, heads=8, mlp=512, dropout=0.1, k=5):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim); self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln_c = nn.LayerNorm(dim); self.dw = nn.Conv1d(dim, dim, k, padding=(k - 1) // 2, groups=dim, bias=True)
        self.ln2 = nn.LayerNorm(dim); self.ff1 = nn.Linear(dim, mlp); self.ff2 = nn.Linear(mlp, dim); self.drop = nn.Dropout(dropout)

    def forward(self, x):                                   # (B, T, D)
        h = self.ln1(x); x = x + self.drop(self.attn(h, h, h, need_weights=False)[0])
        x = x + self.drop(self.dw(self.ln_c(x).transpose(1, 2)).transpose(1, 2))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.ln2(x))))))


class CNN1D(nn.Module):
    """the team's 1D-CNN: Conv1d 75 -> 4096 (kernel 5, no bias), ReLU, Linear 4096 -> 994 (no bias), per time step; (B, 75, T) -> (B, T, 994)"""
    def __init__(self, n_in=75, hidden=4096, n_out=994, k=5):
        super().__init__()
        self.conv1 = nn.Conv1d(n_in, hidden, k, padding="same", bias=False); self.fc = nn.Linear(hidden, n_out, bias=False)

    def forward(self, x):
        return self.fc(F.relu(self.conv1(x).permute(0, 2, 1)))


class Combo(nn.Module):
    def __init__(self, cid, n_in=75, n_out=994, n_times=500, dim=256, depth=6, heads=8, mlp=512, dropout=0.1):
        super().__init__()
        self.cid = cid; D = dim
        kw = dict(n_times=n_times, dim=D, depth=depth, heads=heads, mlp=mlp, dropout=dropout)
        if cid == 1:
            self.stem = same_conv(n_in, D, 5); self.enc = Encoder(**kw); self.out = nn.Linear(D, n_out)
        elif cid == 2:
            self.stem = nn.ModuleList([same_conv(n_in, D, k) for k in (3, 5, 9)]); self.mix = nn.Conv1d(3 * D, D, 1); self.enc = Encoder(**kw); self.out = nn.Linear(D, n_out)
        elif cid == 3:
            self.stem = same_conv(n_in, D, 3); self.res = same_conv(D, D, 3); self.norm = nn.LayerNorm(D); self.enc = Encoder(**kw); self.out = nn.Linear(D, n_out)
        elif cid == 4:
            self.inp = nn.Linear(n_in, D); self.enc = Encoder(**kw); self.head1 = same_conv(D, 512, 5); self.head2 = nn.Conv1d(512, n_out, 1)
        elif cid == 5:
            self.stem = same_conv(n_in, D, 5); self.enc = Encoder(**kw); self.head1 = same_conv(D, D, 5); self.head2 = nn.Conv1d(D, n_out, 1)
        elif cid == 6:
            self.inp = nn.Linear(n_in, D); self.enc = Encoder(**kw, layer=lambda: ConformerLayer(D, heads, mlp, dropout)); self.out = nn.Linear(D, n_out)
        elif cid == 7:
            self.cnn = CNN1D(n_in, 4096, n_out); self.inp = nn.Linear(n_in, D); self.enc = Encoder(**kw); self.out = nn.Linear(D, n_out); self.fuse = nn.Linear(2 * n_out, n_out)
        elif cid == 8:
            self.skip = same_conv(n_in, n_out, 5); self.inp = nn.Linear(n_in, D); self.enc = Encoder(**kw); self.out = nn.Linear(D, n_out)
        elif cid == 9:
            self.cnn = CNN1D(n_in, 4096, n_out); self.inp = nn.Linear(n_in + n_out, D); self.enc = Encoder(**kw); self.out = nn.Linear(D, n_out)
        elif cid == 10:
            self.stem = nn.ModuleList([same_conv(n_in, D, 5, 1), same_conv(D, D, 5, 2), same_conv(D, D, 5, 4)]); self.enc = Encoder(**kw); self.out = nn.Linear(D, n_out)
        else:
            raise ValueError(f"combination {cid} (1 to 10)")

    def forward(self, x):                                   # x (B, E, T) -> (B, S, T)
        c = self.cid; T = lambda z: z.permute(0, 2, 1)
        if c == 1: return T(self.out(self.enc(T(self.stem(x)))))
        if c == 2: return T(self.out(self.enc(T(self.mix(torch.cat([s(x) for s in self.stem], 1))))))
        if c == 3:
            h = self.stem(x); h = h + self.res(F.relu(h)); return T(self.out(self.enc(F.relu(self.norm(T(h))))))
        if c in (4, 5):
            h = self.enc(self.inp(T(x)) if c == 4 else T(self.stem(x)))
            return self.head2(F.relu(self.head1(T(h))))
        if c == 6: return T(self.out(self.enc(self.inp(T(x)))))
        if c == 7: return T(self.fuse(torch.cat([self.cnn(x), self.out(self.enc(self.inp(T(x))))], -1)))
        if c == 8: return self.skip(x) + T(self.out(self.enc(self.inp(T(x)))))
        if c == 9:
            s0 = self.cnn(x); return T(s0 + self.out(self.enc(self.inp(torch.cat([T(x), s0], -1)))))
        h = x
        for s in self.stem: h = F.relu(s(h))                # c == 10
        return T(self.out(self.enc(T(h))))


class ComboPL(pl.LightningModule):
    """Same constructor arguments as models.vit.EEGViTpl (so that main_train.py can build it unchanged) plus combo_id (default: environment variable ESI_COMBO)."""
    def __init__(self, combo_id=None, num_sensor=75, num_source=994, n_times=500, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.1, optimizer=torch.optim.Adam, lr=1e-3, criterion=None):
        super().__init__()
        combo_id = int(combo_id if combo_id is not None else os.environ["ESI_COMBO"])
        self.save_hyperparameters(ignore=["criterion", "optimizer"]); self.hparams.combo_id = combo_id
        self.optimizer, self.lr, self.criterion = optimizer, lr, criterion
        self.model = Combo(combo_id, num_sensor, num_source, n_times, embed_dim, depth, num_heads, mlp_dim, dropout)

    def forward(self, x): return self.model(x)
    def configure_optimizers(self): return self.optimizer(self.model.parameters(), lr=self.lr)

    def _step(self, batch, name):
        eeg, src = batch; loss = self.criterion(self.forward(eeg.float()), src.float())
        self.log(name, loss, prog_bar=True, on_step=False, on_epoch=True); return loss

    def training_step(self, batch, batch_idx): return self._step(batch, "train_loss")
    def validation_step(self, batch, batch_idx): return self._step(batch, "validation_loss")


if __name__ == "__main__":          # self-test: parameter counts of the figure and output shapes
    torch.manual_seed(0); x = torch.randn(2, 75, 500)
    for cid in range(1, 11):
        m = Combo(cid).eval(); n = sum(p.numel() for p in m.parameters())
        with torch.no_grad(): y = m(x)
        assert y.shape == (2, 994, 500), (cid, y.shape); assert n == PARAMS[cid], (cid, n, PARAMS[cid])
        print(f"combination {cid:2d} {NAMES[cid]:20s} parameters {n:>11,d} (figure {PARAMS[cid]:,d})  output {tuple(y.shape)}")
