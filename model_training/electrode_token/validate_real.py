"""Real-data validation (ccepcoreg, window 36-60 ms) of the electrode-token model on several electrode layouts, with the pre-processing of the 185 / 60-electrode validations.

    python -m electrode_token.validate_real --ckpt best_val_model.pt --out DIR [--level L2] [--limit 0]

Layouts: 185 (all released channels), 75sub, 60sub (subsets of the 185) and random dropout of channels from the 185 (5, 20 %, 50 %; new random set for every run).
Per run: channels -> re-reference to their own average -> trial average -> 1-20 Hz Butterworth -> crop -100..+399 ms -> max|x| = 1 -> model (+ GFP scaling with the layout's leadfield)
-> strongest region in 36-60 ms -> distance (mm) to the stimulated MNI point.  The package `real_data_validation` of the Synapse clone is used read-only (preprocessing, geometry, chance level).
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("CCEPCOREG_DIR", str(REPO / "experiments/data_experiments/wsgzp-osfstorage-data-archive/ccepcoreg-bids/ccepcoreg"))
os.environ.setdefault("VALIDATION_READY_DIR", str(REPO / "experiments/data_experiments/validation_ready/ccepcoreg_185ch"))
os.environ.setdefault("LEADFIELD_185", str(REPO / "anatomy/leadfield_185_20k.mat"))
SYN = Path(os.environ.get("RDV_PACKAGE_DIR", REPO.parent / "ViT-ESI-synapse"))
sys.path.insert(0, str(SYN))
from real_data_validation.ccepcoreg.preprocessing import preprocess  # noqa: E402
from real_data_validation.core import Geometry, shuffled_gt_null  # noqa: E402
from real_data_validation.evaluation import ground_truth, load_epochs, load_runs  # noqa: E402
from utils import utl  # noqa: E402  (model_training/utils of the package)

from .evaluate_sim import load_model  # noqa: E402
from .layouts import Pool  # noqa: E402

WINDOW = (36.0, 60.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--level", default="L1"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--n-perm", type=int, default=300); a = ap.parse_args()
    pool = Pool(); real = pool.real_layouts(); model = load_model(a.ckpt, a.device); geo = Geometry()
    names185 = pd.read_csv(Path(os.environ["VALIDATION_READY_DIR"]) / "electrodes_185.csv").name.tolist()
    pool_of_185 = np.array([pool.names.index(n) for n in names185])                         # pool index of every channel of the released epochs
    assert (pool_of_185 == real["185"]).all() or set(pool_of_185) == set(real["185"])
    ch_of_pool = {int(p): i for i, p in enumerate(pool_of_185)}
    runs = load_runs(a.level, a.limit); gts = np.array([ground_truth(r) for _, r in runs.iterrows()])
    cfgs = ["185", "75sub", "60sub", "drop5", "drop20pct", "drop50pct"]; pred = {c: [] for c in cfgs}; t = None
    for i, r in runs.iterrows():
        ep = load_epochs(r); rng = np.random.default_rng(i)
        for c in cfgs:
            if c in ("185", "75sub", "60sub"): lay = real[c]
            else: lay = rng.choice(pool_of_185, {"drop5": 180, "drop20pct": 148, "drop50pct": 92}[c], replace=False)
            e = ep[:, [ch_of_pool[int(p)] for p in lay], :]; e = e - e.mean(axis=1, keepdims=True)
            x, t = preprocess(e)
            G = pool.leadfield(lay)
            with torch.no_grad():
                J = model(torch.from_numpy(x[None]).float().to(a.device), torch.from_numpy(pool.positions(lay)[None]).float().to(a.device), torch.ones(1, len(lay), dtype=torch.bool, device=a.device))[0].cpu()
            J = utl.gfp_scaling(torch.from_numpy(x).float(), J, torch.from_numpy(G).float()).abs().numpy()
            m = (t >= WINDOW[0]) & (t < WINDOW[1]); pred[c].append(int(np.argmax(J[:, m].mean(axis=1))))
        if (i + 1) % 20 == 0: print(f"{i + 1}/{len(runs)} runs", flush=True)
    subj = runs.subj.to_numpy(); l2 = runs.L2_good.to_numpy(bool); rows = []
    for c in cfgs:
        p = np.array(pred[c]); err = np.linalg.norm(geo.centroid[p] - gts, axis=1)
        for lv, msk in (("L1", np.ones(len(err), bool)), ("L2", l2)):
            e = err[msk]; rows.append(dict(layout=c, level=lv, runs=int(msk.sum()), mean_run_mm=e.mean(), median_mm=np.median(e), within20=(e <= 20).mean(), mean_patient_mm=pd.Series(e).groupby(subj[msk]).mean().mean(),
                                          chance_mm=shuffled_gt_null(geo.centroid[p][msk], gts[msk], subj[msk], n_perm=a.n_perm)["null_mean_run"]))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); df = pd.DataFrame(rows); df.to_csv(out / "real_validation_36_60.csv", index=False)
    pd.DataFrame({c: np.linalg.norm(geo.centroid[np.array(pred[c])] - gts, axis=1) for c in cfgs} | dict(subj=subj, run=runs.run.to_numpy(), L2=l2)).to_csv(out / "real_validation_errors_per_run.csv", index=False)
    print(df.round(2).to_string(index=False))
    print("\nreference, window 36-60 ms, L2 (mean per run, mm): 185-electrode ViT-ESI 10 dB seed 0 = 30.4, 60-electrode ViT-ESI = 32.2, sLORETA = 33.2 / 33.7, chance about 77")


if __name__ == "__main__":
    main()
