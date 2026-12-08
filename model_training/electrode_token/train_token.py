"""Train the electrode-token ViT-ESI on stored sources with layouts and noise drawn on the fly.

    python -m electrode_token.train_token --store_train train_store.npz --out results_token [--epochs 100 --bs 32 --workers 4 --precision 16-mixed]

Same recipe as the 185-electrode ViT-ESI (Adam 1e-3, cosine loss, 100 epochs, batch 32 per GPU, early stopping patience 20, best model by validation loss);
validation = 1000 held-out sources with fixed layouts / noise (same layout and noise distribution as training).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):          # one BLAS thread per data-loading worker (otherwise the workers fight for the cores: 23 ms -> 7 ms per sample)
    os.environ.setdefault(_v, "1")
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from .data import ElectrodeTokenDataset, collate
from .layouts import LayoutSampler, Pool
from .metrics import peak_metrics, region_distance_matrix
from .model import ElectrodeTokenPL, region_positions
from .sources import SourceStore


class ValPeak(pl.Callback):
    """Peak hit rate and peak localisation error on the validation set (logged every epoch)."""

    def on_fit_start(self, trainer, m):
        self.D = region_distance_matrix().to(m.device)

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, m, outputs, b, i, dataloader_idx=0):
        if trainer.sanity_checking:
            return
        pred = m(b["eeg"].float(), b["pos"].float(), b["mask"]); r = peak_metrics(pred.float(), b["src"].float(), self.D.to(pred.device))
        for k, name in (("hit", "val_peak_hit_rate"), ("le_peak", "val_le_peak_mm"), ("le_nearest", "val_le_nearest_mm")):
            m.log(name, r[k].mean(), on_step=False, on_epoch=True, sync_dist=True, batch_size=pred.shape[0])


class PrintEpoch(Callback):
    """One line per epoch (the tqdm bar is not shown when the output goes through a pipe, e.g. in a notebook subprocess)."""

    def on_train_epoch_end(self, trainer, m):                 # runs after the validation of the epoch: train and validation numbers of the same epoch
        if not trainer.is_global_zero:
            return
        c = trainer.callback_metrics; g = lambda k: float(c[k]) if k in c else float("nan")
        print(f"epoch {trainer.current_epoch + 1:3d}/{trainer.max_epochs} | train_loss {g('train_loss'):.4f} | val_loss {g('validation_loss'):.4f} | val_peak_hit {g('val_peak_hit_rate'):.3f} | "
              f"val_LE_peak {g('val_le_peak_mm'):.1f} mm | epoch_time {time.time() - self.t_ep:.0f} s | elapsed {(time.time() - self.t0) / 60:.1f} min", flush=True); self.t_ep = time.time()

    def on_fit_start(self, trainer, m): self.t0 = self.t_ep = time.time()



class EpochTime(Callback):
    def on_train_epoch_start(self, trainer, m): self.t = time.time()
    def on_train_epoch_end(self, trainer, m): m.log("epoch_time_s", time.time() - self.t, sync_dist=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store_train", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_val", type=int, default=1000); ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--precision", default="16-mixed"); ap.add_argument("--snr_lo", type=float, default=5.0); ap.add_argument("--snr_hi", type=float, default=15.0)
    ap.add_argument("--train_real", nargs="+", default=["185", "75sub", "60sub"]); ap.add_argument("--max_train", type=int, default=0, help="smoke test: use only this many sources")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--patience", type=int, default=20)
    a = ap.parse_args()
    pl.seed_everything(a.seed)
    out = Path(a.out); (out / "models").mkdir(parents=True, exist_ok=True)
    store = SourceStore(a.store_train); pool = Pool(); sampler = LayoutSampler(pool, train_real=tuple(a.train_real))
    perm = np.random.default_rng(a.seed).permutation(len(store)); val_idx, tr_idx = perm[:a.n_val], perm[a.n_val:]
    if a.max_train: tr_idx = tr_idx[:a.max_train]; val_idx = val_idx[:max(8, a.max_train // 7)]
    tr = ElectrodeTokenDataset(store, pool, sampler, tr_idx, (a.snr_lo, a.snr_hi), mode="train")
    va = ElectrodeTokenDataset(store, pool, sampler, val_idx, (a.snr_lo, a.snr_hi), mode="fixed", seed=123)
    kw = dict(batch_size=a.bs, collate_fn=collate, num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=torch.cuda.is_available())
    model = ElectrodeTokenPL(lr=1e-3, region_pos=region_positions())
    ck = ModelCheckpoint(dirpath=out / "models", filename="best", monitor="validation_loss", mode="min", save_last=True, save_top_k=1)
    gpus = torch.cuda.device_count()
    trainer = pl.Trainer(max_epochs=a.epochs, accelerator="gpu" if gpus else "cpu", devices=gpus if gpus else 1, strategy="ddp_find_unused_parameters_false" if gpus > 1 else "auto",
                         precision=a.precision if gpus else "32-true", callbacks=[ck, EarlyStopping("validation_loss", patience=a.patience), ValPeak(), EpochTime(), PrintEpoch()], logger=CSVLogger(str(out), name="logs"),
                         enable_progress_bar=False, log_every_n_steps=50)
    t0 = time.time(); trainer.fit(model, DataLoader(tr, shuffle=True, drop_last=True, **kw), DataLoader(va, shuffle=False, **kw))
    if trainer.is_global_zero:
        best = ElectrodeTokenPL.load_from_checkpoint(ck.best_model_path, region_pos=region_positions())
        torch.save(best.state_dict(), out / "models" / "best_val_model.pt")
        json.dump(dict(total_time_s=time.time() - t0, epochs_completed=trainer.current_epoch, best_val_loss=float(ck.best_model_score), best_path=ck.best_model_path, args=vars(a), n_train=len(tr), n_val=len(va), gpus=gpus,
                       n_params=sum(p.numel() for p in model.parameters())), open(out / "run_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
