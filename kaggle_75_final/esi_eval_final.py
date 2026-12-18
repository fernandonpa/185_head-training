"""FINAL evaluation of the simulated broadband test set (seed 1): ViT-ESI 75 (new model) and sLORETA 75.
Per sample: ONE map = the WHOLE time window (rule W6a): max over all 500 samples of |J| per region (994 values); truth = the union of all true patches.
Metrics: Otsu symmetric location error (TH-DeepSIF: mean of active->nearest true and true->nearest active distance, mm), Otsu precision / recall, AUC, AUPRC, Wasserstein-1 distance (mm, graph metric) and its skill (1 - W1/W1_uniform),
peak distance (strongest region to the truth, 0 if inside; mm), energy fraction (share of sum m^2 inside the truth).
python esi_eval_final.py --store S.npz --model NAME=W.pt --esi ESI_DIR --out OUT --snr 10 --shard 0 --nshards 4 --device cuda:0"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
from scipy.io import loadmat
HERE = os.path.dirname(os.path.abspath(__file__))
_pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False); _pre.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, "..")))
_pa, _ = _pre.parse_known_args(); R = _pa.repo
sys.path.insert(0, R + "/model_training")
from models.vit import EEGViTpl
from electrode_token.sources import SourceStore
from electrode_token.data import make_eeg
from utils import utl
ap = argparse.ArgumentParser(parents=[_pre], allow_abbrev=False)
ap.add_argument("--store", required=True); ap.add_argument("--model", action="append", required=True, help="NAME=PATH of ViT-ESI 75 weights (repeat)"); ap.add_argument("--esi", default=HERE); ap.add_argument("--out", default=HERE)
ap.add_argument("--n", type=int, default=2000); ap.add_argument("--snr", type=float, default=10.0); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--noise_seed", type=int, default=1000); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--sloreta", default="th", choices=["th", "region"], help="sLORETA reference: th = TH-DeepSIF's (MNE) implementation, region = region-level closed form"); ap.add_argument("--tag", default="final"); ap.add_argument("--arch", default="vit", choices=["vit", "deepsif", "cnn1d", "lstm", "thdeepsif"], help="architecture of the --model weights")
a = ap.parse_args(); torch.set_num_threads(a.threads); dev = torch.device(a.device)
sys.path.insert(0, a.esi); sys.path.insert(0, HERE); import esi_metrics as EM
from esi_final_metrics import final_metrics


def load_vit(path):
    if a.arch == "deepsif":
        from models.deepsif import DeepSIFpl
        m_ = DeepSIFpl(num_sensor=75, num_source=994, temporal_input_size=500, optimizer=None, lr=1e-3, criterion=None)          # the model of the team's DeepSIF training (input (B, 75, 500) -> (B, 994, 500))
    elif a.arch == "cnn1d":
        from models.cnn_1d import CNN1Dpl
        m_ = CNN1Dpl(channels=[75, 4096, 994], kernel_size=5, bias=False, optimizer=None, lr=1e-3, criterion=None)               # the team's 1D-CNN (main_train.py -inter_layer 4096 -kernel_size 5)
    elif a.arch == "lstm":
        from models.lstm import HeckerLSTMpl
        m_ = HeckerLSTMpl(n_electrodes=75, hidden_size=85, n_sources=994, bias=False, optimizer=None, lr=1e-3, criterion=None)   # the team's LSTM (Hecker et al.; main_train.py: hidden 85)
    elif a.arch == "thdeepsif":
        from models.thdeepsif import THDeepSIFpl
        m_ = THDeepSIFpl(num_sensor=75, num_source=994, n_times=500, optimizer=None, criterion=None)       # TH-DeepSIF transformer; the high-pass cut-off it was trained with is a buffer of the weights
    else:
        m_ = EEGViTpl(num_sensor=75, num_source=994, n_times=500, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.1, optimizer=None, lr=1e-3, criterion=None)
    sd = torch.load(path, map_location="cpu", weights_only=True); sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    r = m_.load_state_dict(sd, strict=False); assert not r.missing_keys and not r.unexpected_keys, r; return m_.eval().to(dev)


if __name__ == "__main__":
    VITS = {}
    for mp in a.model:
        n_, p_ = mp.split("=", 1); VITS[n_] = load_vit(p_)
    G = loadmat(R + "/anatomy/" + os.environ.get("ESI_LF_FILE", "leadfield_75_20k.mat"))["fwd"].astype(np.float64); Gt = torch.from_numpy(G).float()
    dis = loadmat(R + "/anatomy/dis_matrix_fs_20k.mat")["raw_dis_matrix"]
    store = SourceStore(a.store); assert store.has_meta and len(store) >= a.n
    if a.sloreta == "th":       # sLORETA of TH-DeepSIF (MNE: vertex level, free leadfield + cortex normals, depth 0.9, average reference, lambda2 = 1/9, identity noise covariance, first vertex of each region), as one 994 x 75 operator
        import sloreta_th; SLW = sloreta_th.sloreta_operator(os.path.join(R, "anatomy")); SL_NAME = "sLORETA (TH-DeepSIF)"
    else:                       # region-level sLORETA (identity prior, no depth weighting, no average reference), MNE-default regularisation (SNR 3)
        alpha = float(np.trace(G @ G.T) / 75) / 3.0 ** 2; K = G.T @ np.linalg.inv(G @ G.T + alpha * np.eye(75)); SLW = K / np.sqrt(np.einsum("sn,ns->s", K, G))[:, None]; SL_NAME = "sLORETA 75"      # sLORETA, MNE default regularisation (SNR 3)
    rows = []; ids = list(range(a.n))[a.shard::a.nshards]; t0 = time.time()
    for b0 in range(0, len(ids), a.batch):
        idx = ids[b0:b0 + a.batch]; E = []
        for i in idx:
            eeg, src = make_eeg(store.dense(i), G, a.snr, np.random.default_rng(a.noise_seed + i)); E.append(eeg)
        X = torch.from_numpy(np.stack(E)).float(); OUTS = {}
        with torch.no_grad():
            for nm, mdl in VITS.items(): OUTS[nm] = mdl(X.to(dev)).cpu()
            EEGM = {nm: (mdl._prep(X.to(dev)).cpu() if a.arch == "thdeepsif" else X) for nm, mdl in VITS.items()}
        for k, i in enumerate(idx):
            seeds, patches = store.seeds_patches(i); eeg = X[k]
            allp = np.unique(np.concatenate([np.unique(p) for p in patches]))
            # TH-DeepSIF: its output explains the high-passed EEG it was given, so the GFP scaling uses that EEG
            maps = {nm: utl.gfp_scaling((EEGM[nm][k] if a.arch == "thdeepsif" else eeg), OUTS[nm][k].float().clone(), Gt).numpy().astype(float) for nm in VITS}; maps[SL_NAME] = SLW @ eeg.numpy().astype(float)
            for nm, J in maps.items():
                rows.append(dict(sample=i, unit=i, snr_db=a.snr, model=nm, n_patches=len(seeds), n_true_regions=len(allp), **final_metrics(J, allp, dis)))
        if (b0 // a.batch) % 5 == 0: print(f"shard {a.shard}: {b0 + len(idx)}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    assert SL_NAME in {r["model"] for r in rows}, "the sLORETA reference is missing from the results"
    os.makedirs(a.out, exist_ok=True); pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{a.tag}_{int(a.snr)}dB_shard{a.shard}.csv"), index=False); print("done", len(rows))
