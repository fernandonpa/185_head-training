"""ViT-ESI (75 electrodes) and TH-DeepSIF on the simulated test trials of TH-DeepSIF (Rong et al. 2026, figshare 10.6084/m9.figshare.33496762), WITHOUT band filter and WITH a band-pass (default 80-200 Hz).

Same data pipeline as kaggle_thdeepsif_test/eval_thdeepsif_data.py (rebuilt scalp EEG = leadfield @ Jansen-Rit sources + per-channel 1/f noise at the trial SNR, average reference, max normalisation, 450 samples at 500 Hz).
Differences: (1) the two input versions are "no band filter" and "band lo-hi Hz" (--band, default 80,200; the authors' own input is 80-240 Hz); the 1-20 Hz version is not run;
(2) EVERY model (the ViT-ESI weights given with --model NAME=PATH, and TH-DeepSIF given with --th_weights) is run on both inputs; (3) the ground-truth source activity used by the
time-dependent metrics is band-passed 80-240 Hz as in the authors' evaluation (--gt_band), whatever the input band is.
The ViT-ESI models need 500 samples at 1000 Hz: the EEG is up-sampled x2 and a 500-sample window centred on the source peak is cut out (as in the previous evaluation).
"""
import argparse, glob, importlib.util, os, sys, time
import numpy as np, pandas as pd, torch
from scipy import signal as sg
from scipy.io import loadmat
from skimage.filters import threshold_otsu

HERE = os.path.dirname(os.path.abspath(__file__))
_pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_pre.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, ".."))); _pre.add_argument("--net_dir", default=HERE)
_pa, _ = _pre.parse_known_args(); R = _pa.repo
sys.path.insert(0, R + "/model_training")
from models.vit import EEGViTpl
from electrode_token.team_metrics import sample_metrics, load_neighbors, load_positions
_sp = importlib.util.spec_from_file_location("thdeepsif_network", os.path.join(_pa.net_dir, "thdeepsif_network.py")); THN = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(THN)

ap = argparse.ArgumentParser(parents=[_pre], allow_abbrev=False)
ap.add_argument("--data_root", required=True, help="folder that contains the two dataset folders single_source and two_source (searched recursively)")
ap.add_argument("--out", required=True); ap.add_argument("--model", action="append", default=[], help="ViT-ESI 75 weights as NAME=PATH (state dict); can be given several times")
ap.add_argument("--th_weights", default="", help="TH-DeepSIF weights (reference run); empty = skip")
ap.add_argument("--n", type=int, default=1000, help="trials per condition"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--inputs", default="wide,band", help="comma-separated input versions to run: wide (no band filter), band (--band)")
ap.add_argument("--band", default="80,200", help="band-pass of the input version 'band' [Hz], zero-phase Butterworth order 5 at 500 Hz"); ap.add_argument("--gt_band", default="80,240", help="band of the ground-truth sources (the authors' 80-240 Hz)")
ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--noise_seed", type=int, default=2000)
a = ap.parse_args()
INPUTS = [s.strip() for s in a.inputs.split(",") if s.strip()]; assert set(INPUTS) <= {"wide", "band"}, INPUTS
BAND = tuple(float(x) for x in a.band.split(",")); GT_BAND = tuple(float(x) for x in a.gt_band.split(",")); assert 0 < BAND[0] < BAND[1] < 250 and 0 < GT_BAND[0] < GT_BAND[1] < 250
LABEL = {"wide": "no band filter", "band": f"band {BAND[0]:g}-{BAND[1]:g} Hz"}
torch.set_num_threads(a.threads); dev = torch.device(a.device); os.makedirs(a.out, exist_ok=True)

# ----------------------------------------------------------------------------------------------- models
def load_vit(p):
    m = EEGViTpl(num_sensor=75, num_source=994, n_times=500, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.1, optimizer=None, lr=1e-3, criterion=None)
    sd = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    r = m.load_state_dict(sd, strict=False); assert not r.missing_keys and not r.unexpected_keys, r
    return m.eval().to(dev)

team = {}                                                  # name -> model; each is run with every input version
for s in a.model:
    n, _, p_ = s.partition("="); assert n and p_, s; team[n] = load_vit(p_)
th = None
if a.th_weights:
    th = THN.EnhancedEEGToBrainRegionTransformer(input_channels=75, num_layers=6)
    ck = torch.load(a.th_weights, map_location="cpu", weights_only=False); sd = ck["state_dict"] if "state_dict" in ck else ck
    th.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()}, strict=True); th = th.eval().to(dev)
assert team or th is not None, "no model given (--model NAME=PATH and/or --th_weights)"

# ----------------------------------------------------------------------------------------------- anatomy
G = loadmat(R + "/anatomy/leadfield_75_20k.mat")["fwd"].astype(np.float64); Gt = torch.from_numpy(G).float()
dis = loadmat(R + "/anatomy/dis_matrix_fs_20k.mat")["raw_dis_matrix"]
neighbors, spos = load_neighbors(), load_positions()

# ----------------------------------------------------------------------------------------------- the authors' signal processing (bfinl/TH-DeepSIF utils.py, BSD-3-Clause-Clear)
def generate_pink_noise(n, alpha=1):
    f = np.fft.rfftfreq(n); f[0] = 1
    spec = (1 / f ** (alpha / 2)) * np.exp(1j * np.random.uniform(0, 2 * np.pi, len(f)))
    s = np.fft.irfft(spec); return s / np.std(s)

def add_pink_noise_to_channels(x, snr_db):                 # x (channels, samples); independent noise per channel, SNR per channel
    out = np.zeros_like(x)
    for c in range(x.shape[0]):
        s = x[c]; noise = generate_pink_noise(len(s)); noise = noise * np.sqrt((np.mean(s ** 2) / 10 ** (snr_db / 10)) / np.mean(noise ** 2)); out[c] = s + noise
    return out

def bandpass(d, lo, hi, fs, poles=5, axis=0):
    return np.ascontiguousarray(sg.sosfiltfilt(sg.butter(poles, [lo, hi], "bandpass", fs=fs, output="sos"), d, axis=axis))

# ----------------------------------------------------------------------------------------------- data
def find_condition(name):
    metas = [m for m in glob.glob(os.path.join(a.data_root, "**", "trial_metadata.mat"), recursive=True) if name in m.replace("\\", "/").split("/")]
    assert metas, f"no {name}/trial_metadata.mat under {a.data_root}"
    d = os.path.dirname(sorted(metas, key=len)[0]); return d, loadmat(os.path.join(d, "trial_metadata.mat"))

def load_trial(cond_dir, meta, i):                         # i: 1-based file number
    nmm = np.asarray(loadmat(os.path.join(cond_dir, "trials", f"{i:04d}.mat"))["nmm"], np.float64)       # (500, 994)
    idx = int(np.asarray(meta["subset_indices_0based"]).ravel()[i - 1]); snr = float(np.asarray(meta["current_snr"]).ravel()[idx])
    rows = np.atleast_2d(np.asarray(meta["selected_region"][idx], np.float64)); seeds, patches = [], []
    for r in rows:
        r = r[(r >= 0) & (r < 994)].astype(int)            # drops the padding value 15213 (and NaN)
        if len(r): seeds.append(int(r[0])); patches.append(np.unique(r))
    return nmm, snr, seeds, patches

def build(nmm, snr, patches, seed):
    np.random.seed(seed)
    eeg = add_pink_noise_to_channels(G @ nmm.T, snr).T                      # (500, 75)
    eeg = eeg - eeg.mean(0, keepdims=True); eeg = eeg - eeg.mean(1, keepdims=True); eeg = eeg / np.abs(eeg).max()
    wide, band = np.ascontiguousarray(eeg[25:-25]), np.ascontiguousarray(bandpass(eeg, BAND[0], BAND[1], 500)[25:-25])     # "band": filtered over the whole 500 samples, then 25 dropped at both ends
    g = np.zeros_like(nmm); lb = np.unique(np.concatenate(patches)); g[:, lb] = nmm[:, lb]
    g = np.ascontiguousarray(bandpass(g, GT_BAND[0], GT_BAND[1], 500)[25:-25]); g = g / np.abs(g).max()
    return wide, band, g                                                      # (450, 75) x2, (450, 994)

# ----------------------------------------------------------------------------------------------- metrics
def otsu_metrics(jh, pks, half, patches):                  # jh (994, T); pks: peak sample of every source in the time axis of jh; half: window half-width
    pr, re, le = [], [], []
    for pk, p in zip(pks, patches):
        e = np.abs(jh[:, max(0, pk - half):min(jh.shape[1], pk + half + 1)]).sum(1)
        if e.max() <= 0: continue
        e = e / e.max(); det = np.where(e > threshold_otsu(e))[0]
        if len(det) == 0: continue
        ov = len(np.intersect1d(p, det)); d = dis[np.ix_(det, p)]
        pr.append(ov / len(det)); re.append(ov / len(p)); le.append((d.min(0).mean() + d.min(1).mean()) / 2)
    return (np.mean(pr), np.mean(re), np.mean(le)) if pr else (np.nan, np.nan, np.nan)

def score(jh, j, eeg, seeds, patches, pks, half, t_ms):    # jh, j (994, T) float; eeg (75, T)
    try: tm = sample_metrics(torch.from_numpy(jh).float(), torch.from_numpy(j).float(), torch.from_numpy(eeg).float(), Gt, seeds, patches, spos, neighbors, t_ms=t_ms)
    except Exception as ex: print("team metric error:", ex); tm = dict(loc_error_mm=np.nan, time_error_ms=np.nan, nmse=np.nan, auc=np.nan, psnr_db=np.nan)
    pr, re, le = otsu_metrics(jh, pks, half, patches)
    return dict(**tm, otsu_precision=pr, otsu_sensitivity=re, otsu_le_mm=le)

# ----------------------------------------------------------------------------------------------- run
conds = {c: find_condition(c) for c in ("single_source", "two_source")}
jobs = [(c, i) for c in conds for i in range(1, a.n + 1)][a.shard::a.nshards]; rows = []; t0 = time.time(); tt = dict(data=0., infer=0., score=0.)
for k, (c, i) in enumerate(jobs):
    _t = time.time(); cdir, meta = conds[c]; nmm, snr, seeds, patches = load_trial(cdir, meta, i)
    wide, band, g = build(nmm, snr, patches, a.noise_seed + (0 if c == "single_source" else 100000) + i)
    pks = [int(np.argmax(np.abs(g[:, s]))) for s in seeds]; tt["data"] += time.time() - _t
    base = dict(condition=c, trial=i, snr_db=snr, n_sources=len(seeds))
    if th is not None:                                     # TH-DeepSIF at 500 Hz, 450 samples (its own sampling rate), every input version
        for variant, X in (("wide", wide), ("band", band)):
            if variant not in INPUTS: continue
            _t = time.time()
            with torch.no_grad(): jh = th(torch.from_numpy(X).float().unsqueeze(1).to(dev))[0].cpu().numpy().T.astype(np.float64)    # input (T, batch=1, 75) -> output (1, T, 994) -> (994, 450)
            tt["infer"] += time.time() - _t; _t = time.time()
            rows.append(dict(**base, model="TH-DeepSIF (released weights)", input=LABEL[variant], **score(jh, g.T, X.T, seeds, patches, pks, 50, np.arange(450) * 2.0))); tt["score"] += time.time() - _t
    if team:
        c0 = 2 * int(round(np.mean(pks))); start = int(np.clip(c0 - 250, 0, 900 - 500)); jg = sg.resample_poly(g.T, 2, 1, axis=1)[:, start:start + 500]
        pk_up = [2 * p - start for p in pks]
        for variant, X in (("wide", wide), ("band", band)):
            if variant not in INPUTS: continue
            x = sg.resample_poly(X.T, 2, 1, axis=1)[:, start:start + 500]; x = x / np.abs(x).max()           # (75, 500) at 1000 Hz, linear normalisation of the team
            for name, m in team.items():
                _t = time.time()
                with torch.no_grad(): jh = m(torch.from_numpy(np.ascontiguousarray(x)).float()[None].to(dev))[0].cpu().numpy().astype(np.float64)
                tt["infer"] += time.time() - _t; _t = time.time()
                rows.append(dict(**base, model=name, input=LABEL[variant], **score(jh, jg, x, seeds, patches, pk_up, 100, None))); tt["score"] += time.time() - _t
    if k % 20 == 0: print(f"shard {a.shard}: {k + 1}/{len(jobs)}  {time.time() - t0:.0f}s  (s so far: data {tt['data']:.0f}, inference {tt['infer']:.0f}, scoring {tt['score']:.0f})", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(a.out, f"thdata_results_shard{a.shard}.csv"), index=False); print("done", len(rows), "rows,", f"{time.time() - t0:.0f}s")
