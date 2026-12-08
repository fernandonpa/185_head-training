"""Simulated-data evaluation of a trained electrode-token model on the fixed layout sets (validation_layouts.py).

    python -m electrode_token.evaluate_sim --ckpt best_val_model.pt --store test_store.npz --out DIR [--n 500] [--snrs 10 5 15 0 20]

One row per (layout set, SNR): mean cosine similarity, peak hit rate, localisation error of the peak (mm), error to the nearest active region (mm).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

from .data import ElectrodeTokenDataset, collate
from .metrics import peak_metrics, region_distance_matrix
from .model import ElectrodeTokenPL, region_positions
from .sources import SourceStore
from .validation_layouts import heldout_layouts


def load_model(ckpt: str, device: str):
    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("state_dict", sd)                                  # best_val_model.pt (state dict) or a Lightning checkpoint
    m = ElectrodeTokenPL(region_pos=region_positions()); m.load_state_dict(sd); return m.eval().to(device)


@torch.no_grad()
def evaluate(model, store, pool, sets, snrs, n, device, batch=16, seed=777, workers=0):
    D = region_distance_matrix().to(device); rows = []
    for name, lays in sets.items():
        for snr in snrs:
            ds = ElectrodeTokenDataset(store, pool, None, indices=np.arange(min(n, len(store))), mode="fixed", seed=seed, layout=lays, snr_db=snr)
            acc = {k: [] for k in ("hit", "le_peak", "le_nearest", "cos")}
            for b in DataLoader(ds, batch_size=batch, collate_fn=collate, num_workers=workers):
                b = {k: v.to(device) for k, v in b.items()}
                pred = model(b["eeg"], b["pos"], b["mask"])
                for k, v in peak_metrics(pred.float(), b["src"], D).items(): acc[k].append(v.cpu())
            r = {k: float(torch.cat(v).mean()) for k, v in acc.items()}
            rows.append(dict(layout_set=name, n_layouts=len(lays), electrodes=int(np.mean([len(l) for l in lays])), snr_db=snr, n_samples=len(ds), cos_sim=r["cos"], peak_hit=r["hit"], le_peak_mm=r["le_peak"], le_nearest_mm=r["le_nearest"]))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--store", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--snrs", type=float, nargs="+", default=[10, 5, 15, 0, 20]); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = ap.parse_args()
    pool, sets = heldout_layouts(); store = SourceStore(a.store); model = load_model(a.ckpt, a.device)
    df = evaluate(model, store, pool, sets, a.snrs, a.n, a.device, workers=a.workers)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "sim_eval_heldout_layouts.csv", index=False)
    print(df.pivot(index="layout_set", columns="snr_db", values="le_peak_mm").round(1).to_string())
