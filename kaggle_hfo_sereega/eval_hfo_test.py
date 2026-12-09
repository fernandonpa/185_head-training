"""TH-DeepSIF, ViT-ESI (ours, previous team) and DeepSIF on a SEREEGA HFO test set (75 electrodes, 1000 Hz, 500 samples; sources = oscillation bursts of 80-200 Hz).

The test set is made by kaggle_hfo_sereega/make_hfo_generator.py (patched COPY of the team's generator; the main files are unchanged), stored as a compact source
store (electrode_token.sources.compact).  Per sample and per SNR the noisy EEG is built exactly as in the team's training (make_eeg: leadfield @ sources,
white noise at the given SNR, range re-scaling, linear normalisation).  Every model gets exactly the same noisy EEG.

Input versions (--inputs): "wide" = the noisy EEG as it is; "band" = zero-phase Butterworth band-pass (--band, default 80-240 Hz, order 4) of the noisy EEG
(TH-DeepSIF's own setting for the real data), re-normalised by its largest absolute value.
Models: ViT-ESI / DeepSIF 75 (trained on SEREEGA ERP bumps, 6000 samples), ViT-ESI of the previous team, TH-DeepSIF (released weights, 500 Hz, trained on NMM HFOs).
TH-DeepSIF reads 500 Hz: the 1000 Hz sample is low-pass filtered and decimated to 250 samples, its output is interpolated back to 500 time points.
Metrics: (a) the team's eval.py metrics (localisation error mm, time error ms, nMSE, AUC, PSNR; electrode_token.team_metrics; time error / nMSE / AUC depend on the oscillation
phase, so read them with care); (b) TH-DeepSIF's Otsu metrics per source (window +-100 ms around the true peak, Otsu threshold, precision, sensitivity, symmetric nearest-region LE).
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.io import loadmat
from scipy.signal import resample_poly, butter, sosfiltfilt
from skimage.filters import threshold_otsu

HERE = os.path.dirname(os.path.abspath(__file__))
_pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False); _pre.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, "..")))
_pre.add_argument("--net_dir", default=HERE); _pre.add_argument("--vit", default=""); _pre.add_argument("--deepsif", default="")
_pa, _ = _pre.parse_known_args(); R = _pa.repo
sys.path.insert(0, R + "/model_training"); sys.path.insert(0, _pa.net_dir)
from models.vit import EEGViTpl
from models.deepsif import DeepSIFpl
from electrode_token.sources import SourceStore
from electrode_token.data import make_eeg
from electrode_token.team_metrics import sample_metrics, load_neighbors, load_positions
import importlib.util
_sp = importlib.util.spec_from_file_location('thdeepsif_network', os.path.join(_pa.net_dir, 'thdeepsif_network.py')); THN = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(THN)

ap = argparse.ArgumentParser(parents=[_pre], allow_abbrev=False)
ap.add_argument("--store", required=True); ap.add_argument("--th_weights", required=True); ap.add_argument("--out", default=HERE)
ap.add_argument("--n", type=int, default=1000); ap.add_argument("--snrs", default="5,15"); ap.add_argument("--inputs", default="wide,band"); ap.add_argument("--band", default="80,240"); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--noise_seed", type=int, default=1000); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--prev_vit", default="", help="state dict of the previous team's original 75-electrode ViT-ESI (VIT_model.pt)")
a = ap.parse_args()
torch.set_num_threads(a.threads); dev = torch.device(a.device)
SNRS = [float(x) for x in a.snrs.split(",")]; INPUTS = a.inputs.split(","); LO, HI = [float(x) for x in a.band.split(",")]; assert set(INPUTS) <= {"wide", "band"}
SOS = butter(4, [LO, HI], btype="bandpass", fs=1000, output="sos")

def load_team(kind, p):
    if kind == "vit": m = EEGViTpl(num_sensor=75, num_source=994, n_times=500, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.1, optimizer=None, lr=1e-3, criterion=None)
    else: m = DeepSIFpl(num_sensor=75, num_source=994, temporal_input_size=500, optimizer=None, lr=1e-3, criterion=None)
    sd = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    if not isinstance(sd, dict): sd = sd.state_dict()
    r = m.load_state_dict(sd, strict=False); assert not r.missing_keys and not r.unexpected_keys, r
    return m.eval().to(dev)

def load_th(p):
    net = THN.EnhancedEEGToBrainRegionTransformer(input_channels=75, num_layers=6)
    ck = torch.load(p, map_location="cpu", weights_only=False); sd = ck["state_dict"] if "state_dict" in ck else ck
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    r = net.load_state_dict(sd, strict=True); print("TH-DeepSIF weights:", r, "| checkpoint keys:", [k for k in ck if k != "state_dict"][:8]); return net.eval().to(dev)

team = {}                                          # only the models whose weights are given are evaluated
if a.vit: team["ViT-ESI 75 (6000 train)"] = load_team("vit", a.vit)
if a.deepsif: team["DeepSIF 75 (6000 train)"] = load_team("deepsif", a.deepsif)
if a.prev_vit: team["ViT-ESI 75 (previous team original)"] = load_team("vit", a.prev_vit)
th = load_th(a.th_weights)

def run_th(x):                                   # x (B, 75, 500) at 1000 Hz -> (B, 994, 500)
    y = resample_poly(x.numpy().astype(np.float64), 1, 2, axis=2)                 # 500 Hz, 250 samples (anti-alias)
    y = y - y.mean(axis=2, keepdims=True)                                           # TH-DeepSIF loader: remove the time mean of every channel,
    y = y - y.mean(axis=1, keepdims=True)                                           # then the channel mean at every time (average reference),
    y = y / np.abs(y).reshape(len(y), -1).max(1)[:, None, None]                    # then divide by the largest absolute value
    out = th(torch.from_numpy(y).float().permute(2, 0, 1).to(dev)).cpu()                         # (T, B, 75) -> (B, T, 994)
    return F.interpolate(out.permute(0, 2, 1), size=500, mode="linear", align_corners=False)

models = dict(team); models["TH-DeepSIF (released weights)"] = None

G = loadmat(R + "/anatomy/leadfield_75_20k.mat")["fwd"].astype(np.float64); Gt = torch.from_numpy(G).float()
dis = loadmat(R + "/anatomy/dis_matrix_fs_20k.mat")["raw_dis_matrix"]
store = SourceStore(a.store); assert store.has_meta and len(store) >= a.n
neighbors, spos = load_neighbors(), load_positions()

def otsu_metrics(jh, S, seeds, patches):          # TH-DeepSIF utils.get_otsu_regions (hfo=1) + metrics, per source then averaged
    pr, re, le = [], [], []
    for s, p in zip(seeds, patches):
        pk = int(np.argmax(np.abs(S[s]))); t0, t1 = max(0, pk - 100), min(jh.shape[1], pk + 101)      # +-100 ms (TH-DeepSIF: +-50 samples at 500 Hz)
        e = np.abs(jh[:, t0:t1]).sum(1)
        if e.max() <= 0: continue
        e = e / e.max(); det = np.where(e > threshold_otsu(e))[0]
        if len(det) == 0: continue
        gt = np.unique(p); ov = len(np.intersect1d(gt, det)); d = dis[np.ix_(det, gt)]
        pr.append(ov / len(det)); re.append(ov / len(gt)); le.append((d.min(0).mean() + d.min(1).mean()) / 2)
    return (np.mean(pr), np.mean(re), np.mean(le)) if pr else (np.nan, np.nan, np.nan)

rows = []; t0 = time.time(); ids = list(range(a.n))[a.shard::a.nshards]; tm_ = dict(data=0., infer=0., score=0.); n_all = len(ids)
for b0 in range(0, n_all, a.batch):
    idx = ids[b0:b0 + a.batch]
    for snr in SNRS:
        _t = time.time(); E, SRC = [], []
        for i in idx:
            eeg, src = make_eeg(store.dense(i), G, snr, np.random.default_rng(a.noise_seed + i)); E.append(eeg); SRC.append(src)
        Xw = np.stack(E)
        for inp in INPUTS:
            if inp == "wide": Xi = Xw
            else:
                Xi = np.ascontiguousarray(sosfiltfilt(SOS, Xw.astype(np.float64), axis=2)); Xi = (Xi / np.abs(Xi).reshape(len(Xi), -1).max(1)[:, None, None]).astype(np.float32)
            X = torch.from_numpy(Xi).float(); tm_["data"] += time.time() - _t; _t = time.time()
            with torch.no_grad():
                outs = {n: (m(X.to(dev)).cpu() if m is not None else run_th(X)) for n, m in models.items()}
            if dev.type == "cuda": torch.cuda.synchronize()
            tm_["infer"] += time.time() - _t; _t = time.time()
            for k, i in enumerate(idx):
                seeds, patches = store.seeds_patches(i); j = torch.from_numpy(SRC[k]).float(); eeg = X[k]
                for n, O in outs.items():
                    jh = O[k].float()
                    try: tm = sample_metrics(jh.clone(), j, eeg, Gt, seeds, patches, spos, neighbors)
                    except Exception as ex: tm = dict(loc_error_mm=np.nan, time_error_ms=np.nan, nmse=np.nan, auc=np.nan, psnr_db=np.nan); print("metric error", n, i, ex)
                    pr, re, le = otsu_metrics(jh.numpy(), SRC[k], seeds, patches)
                    rows.append(dict(sample=i, n_patches=len(seeds), snr=snr, input=inp, model=n, **tm, otsu_precision=pr, otsu_sensitivity=re, otsu_le_mm=le))
            tm_["score"] += time.time() - _t; _t = time.time()
    if (b0 // a.batch) % 5 == 0: print(f"shard {a.shard}: {b0 + len(idx)}/{n_all}  {time.time() - t0:.0f}s  (s so far: data {tm_['data']:.0f}, inference {tm_['infer']:.0f}, scoring {tm_['score']:.0f})", flush=True)
df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); sh = f"_shard{a.shard}" if a.nshards > 1 else ""
df.to_csv(os.path.join(a.out, f"hfo_test75_per_sample{sh}.csv"), index=False)
cols = ["loc_error_mm", "time_error_ms", "nmse", "auc", "psnr_db", "otsu_le_mm", "otsu_precision", "otsu_sensitivity"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(df.groupby(["snr", "input", "model"])[cols].mean().round(3).to_string())
