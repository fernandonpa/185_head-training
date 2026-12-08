"""Simulated-data evaluation of a trained electrode-token model on the fixed layout sets (validation_layouts.py).

    python -m electrode_token.evaluate_sim --ckpt best_val_model.pt --store test_store.npz --out DIR [--n 500] [--snrs 10 5 15 0 20]

One row per (layout set, SNR): mean cosine similarity, peak hit rate, localisation error of the peak (mm), error to the nearest active region (mm).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):          # one BLAS thread per data-loading worker
    os.environ.setdefault(_v, "1")
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

from .data import ElectrodeTokenDataset, collate
from .metrics import peak_metrics, region_distance_matrix
from .model import ElectrodeTokenPL, region_positions
from .sources import SourceStore
from .team_metrics import load_neighbors, load_positions, sample_metrics
from .validation_layouts import heldout_layouts


def load_model(ckpt: str, device: str):
    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("state_dict", sd)                                  # best_val_model.pt (state dict) or a Lightning checkpoint
    m = ElectrodeTokenPL(region_pos=region_positions()); m.load_state_dict(sd); return m.eval().to(device)


@torch.no_grad()
def evaluate(model, store, pool, sets, snrs, n, device, batch=32, seed=777, workers=0, n_full=200):
    """Peak metrics on n sources per (layout set, SNR); the team's metrics (LE, time error, nMSE, AUC, PSNR; slower) on the first n_full of them."""
    D = region_distance_matrix().to(device); rows = []; t0 = time.time()
    full = n_full > 0 and store.has_meta
    if n_full > 0 and not store.has_meta: print("WARNING: the store has no seeds / patches, the team's metrics are skipped", flush=True)
    if full: nb, spos = load_neighbors(), load_positions()
    for name, lays in sets.items():
        for snr in snrs:
            ds = ElectrodeTokenDataset(store, pool, None, indices=np.arange(min(n, len(store))), mode="fixed", seed=seed, layout=lays, snr_db=snr)
            acc = {k: [] for k in ("hit", "le_peak", "le_nearest", "cos")}; fm = []
            for b in DataLoader(ds, batch_size=batch, collate_fn=collate, num_workers=workers, pin_memory=torch.cuda.is_available()):
                b = {k: v.to(device) for k, v in b.items()}
                pred = model(b["eeg"], b["pos"], b["mask"])
                for k, v in peak_metrics(pred.float(), b["src"], D).items(): acc[k].append(v.cpu())
                if full:
                    for j in range(pred.shape[0]):
                        if len(fm) >= n_full: break
                        msk = b["mask"][j]; G = torch.from_numpy(pool.leadfield(b["layout"][j][msk].cpu().numpy())).float()
                        sd, pt = store.seeds_patches(int(b["sample"][j]))
                        fm.append(sample_metrics(pred[j].float().cpu(), b["src"][j].float().cpu(), b["eeg"][j][msk].float().cpu(), G, sd, pt, spos, nb))
            r = {k: float(torch.cat(v).mean()) for k, v in acc.items()}
            rows.append(dict(layout_set=name, n_layouts=len(lays), electrodes=int(np.mean([len(l) for l in lays])), snr_db=snr, n_samples=len(ds), cos_sim=r["cos"], peak_hit=r["hit"], le_peak_mm=r["le_peak"], le_nearest_mm=r["le_nearest"]))
            if fm: rows[-1].update(n_full=len(fm), **{k: float(np.mean([f[k] for f in fm])) for k in fm[0]})
            print(rows[-1], f"| {(time.time() - t0) / 60:.1f} min", flush=True)
    return pd.DataFrame(rows)


def shard_sets(sets: dict, k: int, i: int) -> dict:
    """Split the layout sets into k groups of about equal cost (cost ~ electrodes x layouts) and return group i."""
    cost = {n: float(np.mean([len(l) for l in v])) for n, v in sets.items()}; load = [0.0] * k; groups = [[] for _ in range(k)]
    for n in sorted(sets, key=lambda n: -cost[n]):
        j = int(np.argmin(load)); groups[j].append(n); load[j] += cost[n]
    return {n: sets[n] for n in sets if n in groups[i]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--store", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--snrs", type=float, nargs="+", default=[10, 5, 15, 0, 20]); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--n_full", type=int, default=200, help="sources per (layout set, SNR) for the team's metrics (LE, time error, nMSE, AUC, PSNR); 0 = skip"); ap.add_argument("--n_shards", type=int, default=1, help="number of layout-set groups (one process / GPU each)"); ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--all_gpus", action="store_true", help="start one process per visible GPU and merge the results"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.all_gpus and torch.cuda.device_count() > 1:                  # one worker process per GPU, each with its own data-loading workers
        k = torch.cuda.device_count(); procs = []
        for i in range(k):
            cmd = [sys.executable, "-m", "electrode_token.evaluate_sim", "--ckpt", a.ckpt, "--store", a.store, "--out", str(out), "--n", str(a.n), "--snrs", *map(str, a.snrs), "--workers", str(a.workers),
                   "--batch", str(a.batch), "--n_full", str(a.n_full), "--n_shards", str(k), "--shard", str(i), "--device", f"cuda:{i}"]
            procs.append(subprocess.Popen(cmd, env=dict(os.environ, PYTHONUNBUFFERED="1")))
        if any(p.wait() for p in procs): raise SystemExit("an evaluation process failed")
        df = pd.concat([pd.read_csv(out / f"sim_eval_shard{i}.csv") for i in range(k)], ignore_index=True)
    else:
        pool, sets = heldout_layouts(); store = SourceStore(a.store); model = load_model(a.ckpt, a.device)
        if a.n_shards > 1: sets = shard_sets(sets, a.n_shards, a.shard)
        df = evaluate(model, store, pool, sets, a.snrs, a.n, a.device, batch=a.batch, workers=a.workers, n_full=a.n_full)
        if a.n_shards > 1: df.to_csv(out / f"sim_eval_shard{a.shard}.csv", index=False); raise SystemExit(0)
    df.to_csv(out / "sim_eval_heldout_layouts.csv", index=False)
    for col in ("le_peak_mm", "peak_hit", "loc_error_mm", "time_error_ms", "nmse", "auc", "psnr_db"):
        if col in df: print(f"\n{col}"); print(df.pivot(index="layout_set", columns="snr_db", values=col).round(2).to_string())
