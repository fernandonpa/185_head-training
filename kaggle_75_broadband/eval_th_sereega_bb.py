"""TH-DeepSIF (released weights) on the SEREEGA test set of the 75-electrode ViT-ESI (data seed 1, broadband 1-300 Hz sources), WITHOUT band filter and WITH a band-pass (default 80-200 Hz).

The test set is regenerated with the broadband generator (the same code and seed as the ViT-ESI test) and kept as a compact source store; the EEG of every sample is
leadfield @ sources + white noise at --snr dB (electrode_token.data.make_eeg, as the team's dataset), then
  input "no band filter": unchanged;   input "band lo-hi Hz": zero-phase Butterworth band-pass (order 5, at 1000 Hz) of the noisy EEG.
TH-DeepSIF reads 500 Hz: the 1000 Hz sample (500 samples) is low-pass filtered and decimated to 250 samples (anti-alias at 250 Hz, so content above 250 Hz is lost), then its own loader
preprocessing (time-mean and channel-mean removal, divide by the maximum); its output is interpolated back to 500 time points.
Metrics: (a) the team's eval.py metrics (localisation error mm, time error ms, nMSE, AUC, PSNR; electrode_token.team_metrics); (b) TH-DeepSIF's Otsu metrics (precision, sensitivity, symmetric LE).

  python eval_th_sereega_bb.py --store test75_seed1_store.npz --th_weights model_weights.pt --out OUT --snr 10 --shard 0 --nshards 2 --device cuda:0    (the Kaggle notebook runs one process per GPU)
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.io import loadmat
from scipy.signal import resample_poly
from skimage.filters import threshold_otsu

HERE = os.path.dirname(os.path.abspath(__file__))
_pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False); _pre.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, "..")))
_pre.add_argument("--net_dir", default=HERE)
_pa, _ = _pre.parse_known_args(); R = _pa.repo
sys.path.insert(0, R + "/model_training"); sys.path.insert(0, _pa.net_dir)
from scipy.signal import butter, sosfiltfilt
from electrode_token.sources import SourceStore
from electrode_token.data import make_eeg
from electrode_token.team_metrics import sample_metrics, load_neighbors, load_positions
import importlib.util
_sp = importlib.util.spec_from_file_location('thdeepsif_network', os.path.join(_pa.net_dir, 'thdeepsif_network.py')); THN = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(THN)

ap = argparse.ArgumentParser(parents=[_pre], allow_abbrev=False)
ap.add_argument("--store", required=True); ap.add_argument("--th_weights", required=True); ap.add_argument("--out", default=HERE)
ap.add_argument("--n", type=int, default=2000); ap.add_argument("--snr", type=float, default=5.0); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--noise_seed", type=int, default=1000); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--band", default="80,200", help="band-pass of the input version 'band' [Hz]"); ap.add_argument("--inputs", default="wide,band", help="wide = no band filter, band = --band")
a = ap.parse_args()
torch.set_num_threads(a.threads); dev = torch.device(a.device)

def load_th(p):
    net = THN.EnhancedEEGToBrainRegionTransformer(input_channels=75, num_layers=6)
    ck = torch.load(p, map_location="cpu", weights_only=False); sd = ck["state_dict"] if "state_dict" in ck else ck
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    r = net.load_state_dict(sd, strict=True); print("TH-DeepSIF weights:", r, "| checkpoint keys:", [k for k in ck if k != "state_dict"][:8]); return net.eval().to(dev)

th = load_th(a.th_weights)
BAND = tuple(float(x) for x in a.band.split(",")); assert 0 < BAND[0] < BAND[1] < 250, BAND
INPUTS = [s.strip() for s in a.inputs.split(",") if s.strip()]; assert set(INPUTS) <= {"wide", "band"}, INPUTS
LABEL = {"wide": "no band filter", "band": f"band {BAND[0]:g}-{BAND[1]:g} Hz"}
SOS = butter(5, BAND, "bandpass", fs=1000, output="sos")

def run_th(x):                                   # x (B, 75, 500) at 1000 Hz -> (B, 994, 500)
    y = resample_poly(x.numpy().astype(np.float64), 1, 2, axis=2)                 # 500 Hz, 250 samples (anti-alias)
    y = y - y.mean(axis=2, keepdims=True)                                           # TH-DeepSIF loader: remove the time mean of every channel,
    y = y - y.mean(axis=1, keepdims=True)                                           # then the channel mean at every time (average reference),
    y = y / np.abs(y).reshape(len(y), -1).max(1)[:, None, None]                    # then divide by the largest absolute value
    out = th(torch.from_numpy(y).float().permute(2, 0, 1).to(dev)).cpu()                         # (T, B, 75) -> (B, T, 994)
    return F.interpolate(out.permute(0, 2, 1), size=500, mode="linear", align_corners=False)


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
    _t = time.time(); idx = ids[b0:b0 + a.batch]; E, SRC = [], []
    for i in idx:
        eeg, src = make_eeg(store.dense(i), G, a.snr, np.random.default_rng(a.noise_seed + i)); E.append(eeg); SRC.append(src)
    X0 = torch.from_numpy(np.stack(E)).float(); tm_["data"] += time.time() - _t
    for variant in INPUTS:
        _t = time.time()
        X = X0 if variant == "wide" else torch.from_numpy(np.ascontiguousarray(sosfiltfilt(SOS, X0.numpy().astype(np.float64), axis=2))).float()
        tm_["data"] += time.time() - _t; _t = time.time()
        with torch.no_grad(): O = run_th(X)
        if dev.type == "cuda": torch.cuda.synchronize()
        tm_["infer"] += time.time() - _t; _t = time.time()
        for k, i in enumerate(idx):
            seeds, patches = store.seeds_patches(i); j = torch.from_numpy(SRC[k]).float(); eeg = X[k]; jh = O[k].float()
            try: tm = sample_metrics(jh.clone(), j, eeg, Gt, seeds, patches, spos, neighbors)
            except Exception as ex: tm = dict(loc_error_mm=np.nan, time_error_ms=np.nan, nmse=np.nan, auc=np.nan, psnr_db=np.nan); print("metric error", variant, i, ex)
            pr, re, le = otsu_metrics(jh.numpy(), SRC[k], seeds, patches)
            rows.append(dict(sample=i, n_patches=len(seeds), snr_db=a.snr, model="TH-DeepSIF (released weights)", input=LABEL[variant], **tm, otsu_precision=pr, otsu_sensitivity=re, otsu_le_mm=le))
        tm_["score"] += time.time() - _t
    if (b0 // a.batch) % 10 == 0: print(f"shard {a.shard}: {b0 + len(idx)}/{n_all}  {time.time() - t0:.0f}s  (s so far: data {tm_['data']:.0f}, inference {tm_['infer']:.0f}, scoring {tm_['score']:.0f})", flush=True)
df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True)
df.to_csv(os.path.join(a.out, f"th_sereega_test75_seed1_{int(a.snr)}dB_per_sample" + (f"_shard{a.shard}" if a.nshards > 1 else "") + ".csv"), index=False)
cols = ["loc_error_mm", "time_error_ms", "nmse", "auc", "psnr_db", "otsu_le_mm", "otsu_precision", "otsu_sensitivity"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(df.groupby("input")[cols].mean().round(3).to_string()); print(df.groupby("input")[cols].median().round(3).to_string())
