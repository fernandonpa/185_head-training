"""TH-DeepSIF (Rong et al. 2026, Brain Communications; code: TH-DeepSIF/network.py and main.py, Carnegie Mellon University, Clear BSD License).

`EnhancedEEGToBrainRegionTransformer` is copied from TH-DeepSIF/network.py without changes (Conv1d embedding + residual Conv1d + LayerNorm + learnable positional
encoding + 6-layer Transformer encoder (d_model 512, 8 heads, feed-forward 4096) + linear layer to the 994 regions; its original quirk, a dropout on the OUTPUT, is kept).

`THDeepSIFpl` puts it into the interface of the other models of this repository (input (B, 75, T) -> output (B, 994, T)) and reproduces the training recipe of
TH-DeepSIF's main.py: loss nn.MSELoss(reduction='sum'), Adam(lr 3e-4, weight_decay 1e-6), CosineAnnealingLR stepped once per epoch (T_max = number of epochs; 50 in the paper).
Band-pass: the published model is trained on EEG high-passed at 80 Hz (`--highpassed_eeg 80`) and on high-passed source targets (`--is_highpassed 1`), because it localises
high-frequency oscillations.  `highpass_hz` > 0 does the same here: the EEG is high-passed inside forward() (so it is applied identically in training, testing and on any other
data), the targets are high-passed by `HighpassTargets` (training / validation only).  The filter is TH-DeepSIF's utils.highpass: zero-phase Butterworth (5 poles, sosfiltfilt) at 500 Hz.
The cut-off is stored as a buffer in the state_dict, so a saved model always applies the filter it was trained with.
"""
import numpy as np
import pytorch_lightning as pl
import torch
from scipy import signal
from torch import nn
from torch.utils.data import Dataset

FS = 500.0


class EnhancedEEGToBrainRegionTransformer(nn.Module):
    def __init__(self, input_channels=75, output_channels=994, d_model=512, nhead=8, num_layers=6,
                 dim_feedforward=4096, dropout=0.2, max_seq_len=500):
        super(EnhancedEEGToBrainRegionTransformer, self).__init__()

        # Convolutional embedding for local feature extraction
        self.conv1d = nn.Conv1d(in_channels=input_channels, out_channels=d_model, kernel_size=3, stride=1, padding=1)
        self.residual_conv = nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, stride=1, padding=1)

        # Learnable positional encoding
        self.positional_encoding = nn.Parameter(torch.randn(max_seq_len, d_model))

        # Transformer encoder
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout
            ),
            num_layers=num_layers
        )

        # Fully connected layer for mapping to output brain regions
        self.output_projection = nn.Linear(d_model, output_channels)

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # Activation and normalization layers
        self.activation = nn.ReLU()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, src_key_padding_mask=None):
        """src: (seq_len, batch_size, input_channels) -> (batch_size, seq_len, output_channels)"""
        seq_len, batch_size, _ = src.shape

        # Apply convolutional embedding
        src = src.permute(1, 2, 0)  # Change shape to (batch_size, input_channels, seq_len)
        src = self.conv1d(src)  # (batch_size, d_model, seq_len)
        residual = self.residual_conv(src)  # Residual connection
        src = self.activation(self.norm((src + residual).permute(0, 2, 1)))  # Add residual and normalize
        src = src.permute(1, 0, 2)  # Change shape to (seq_len, batch_size, d_model)

        # Add positional encoding
        src = src + self.positional_encoding[:seq_len, :].unsqueeze(1)

        # Pass through transformer encoder
        encoded = self.transformer_encoder(src, src_key_padding_mask=src_key_padding_mask)  # (seq_len, batch_size, d_model)

        # Project to output space
        output = self.output_projection(encoded)  # (seq_len, batch_size, output_channels)
        output = self.dropout(output)

        # Transpose to (batch_size, seq_len, output_channels) for consistency
        output = output.permute(1, 0, 2)

        return output

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def highpass_np(data, cutoff, sample_rate=FS, poles=5, axis=-1):
    """TH-DeepSIF utils.highpass"""
    sos = signal.butter(poles, cutoff, "highpass", fs=sample_rate, output="sos")
    return signal.sosfiltfilt(sos, data, axis=axis)


class HighpassTargets(Dataset):
    """Wraps a dataset that returns (eeg, src) (src: (994, T)): the sources are high-passed and divided by their maximum absolute value, as in TH-DeepSIF's loader
    (empty_nmm = highpass(empty_nmm, 80, 500); empty_nmm / max).  The EEG is NOT touched here (the model high-passes it in forward())."""

    def __init__(self, ds, cutoff):
        self.ds, self.cutoff = ds, float(cutoff)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        eeg, src = self.ds[i]
        s = highpass_np(src.numpy().astype(np.float64), self.cutoff, axis=-1)
        m = np.abs(s).max()
        s = s / m if m > 0 else s
        return eeg, torch.from_numpy(s.astype(np.float32))


class THDeepSIFpl(pl.LightningModule):
    def __init__(self, num_sensor=75, num_source=994, n_times=500, d_model=512, nhead=8, num_layers=6, dim_feedforward=4096, dropout=0.3,
                 highpass_hz=0.0, lr=3e-4, weight_decay=1e-6, t_max=50, optimizer=None, criterion=None):
        super().__init__()
        self.save_hyperparameters(ignore=["criterion", "optimizer"])
        self.lr, self.weight_decay, self.t_max = lr, weight_decay, t_max
        self.criterion = criterion if criterion is not None else nn.MSELoss(reduction="sum")        # TH-DeepSIF: MSELoss(reduction='sum')
        self.register_buffer("hp_hz", torch.tensor(float(highpass_hz)))                              # saved with the weights
        self.model = EnhancedEEGToBrainRegionTransformer(input_channels=num_sensor, output_channels=num_source, d_model=d_model, nhead=nhead,
                                                         num_layers=num_layers, dim_feedforward=dim_feedforward, dropout=dropout, max_seq_len=n_times)

    def _prep(self, x):
        hz = float(self.hp_hz)
        if hz > 0:
            y = highpass_np(x.detach().float().cpu().numpy().astype(np.float64), hz, axis=-1)
            x = torch.from_numpy(y.astype(np.float32)).to(x.device)
        return x

    def forward(self, x):
        """x: (B, 75, T) -> (B, 994, T)"""
        x = self._prep(x)
        out = self.model(x.permute(2, 0, 1))        # TH-DeepSIF input: (seq_len, batch, channels); output (batch, seq_len, regions)
        return out.permute(0, 2, 1)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)            # TH-DeepSIF main.py
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.t_max)                              # stepped once per epoch
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}

    def training_step(self, batch, batch_idx):
        eeg, src = batch
        loss = self.criterion(self.forward(eeg.float()), src.float())
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        eeg, src = batch
        loss = self.criterion(self.forward(eeg.float()), src.float())
        self.log("validation_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss
