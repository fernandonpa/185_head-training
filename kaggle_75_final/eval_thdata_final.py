"""FINAL validation on the simulated trials of TH-DeepSIF (Rong et al. 2026, figshare 10.6084/m9.figshare.33496762; single_source and two_source, 1000 trials each, SNR 5-20 dB):
ViT-ESI 75 (new model) and sLORETA 75, with the SAME evaluation as the simulated test set: whole time window (max over the 500 samples of |J| per region), truth = union of the true source regions,
metrics: Otsu symmetric LE (TH-DeepSIF), Otsu precision / recall, AUC, AUPRC, Wasserstein-1 and skill, peak distance, energy fraction  (see esi_eval_final.final_metrics).
Scalp EEG as in the authors' evaluation loader (leadfield x Jansen-Rit sources + per-channel 1/f noise at the trial SNR, average reference, max normalisation, 450 samples at 500 Hz).  The ViT-ESI needs 500 samples at 1000 Hz:
the EEG is up-sampled x2 and a 500-sample window centred on the source peak is cut out (as in the earlier evaluation).  Inputs: 'wide' (no band filter) and 'band' (zero-phase Butterworth band-pass, default 80-200 Hz).
python eval_thdata_final.py --repo REPO --data_root DIR --model NAME=W.pt --esi ESI_DIR --out OUT --n 1000 --shard 0 --nshards 2 --device cuda:0"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd, torch
from scipy import signal as sg
from scipy.io import loadmat
HERE = os.path.dirname(os.path.abspath(__file__))
_pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False); _pre.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, "..")))
_pa, _ = _pre.parse_known_args(); R = _pa.repo
sys.path.insert(0, R + "/model_training")
from models.vit import EEGViTpl
ap = argparse.ArgumentParser(parents=[_pre], allow_abbrev=False)
ap.add_argument("--sloreta", default="th", choices=["th", "region"], help="sLORETA reference: th = TH-DeepSIF's (MNE) implementation, region = region-level closed form"); ap.add_argument("--arch", default="vit", choices=["vit", "deepsif", "cnn1d", "lstm", "thdeepsif"], help="architecture of the --model weights"); ap.add_argument("--data_root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--model", action="append", default=[], help="NAME=PATH ViT-ESI 75 weights (state dict)")
ap.add_argument("--esi", default=HERE); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--inputs", default="wide,band"); ap.add_argument("--band", default="80,200"); ap.add_argument("--gt_band", default="80,240"); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--noise_seed", type=int, default=2000)
a = ap.parse_args(); torch.set_num_threads(a.threads); dev = torch.device(a.device); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.esi); sys.path.insert(0, HERE)
INPUTS = [s.strip() for s in a.inputs.split(",") if s.strip()]; assert set(INPUTS) <= {"wide", "band"}, INPUTS
BAND = tuple(float(x) for x in a.band.split(",")); GT_BAND = tuple(float(x) for x in a.gt_band.split(",")); assert 0 < BAND[0] < BAND[1] < 250 and 0 < GT_BAND[0] < GT_BAND[1] < 250
LABEL = {"wide": "no band filter", "band": f"band {BAND[0]:g}-{BAND[1]:g} Hz"}
from esi_final_metrics import final_metrics            # the same metrics code as the simulated test set
G = loadmat(R + "/anatomy/" + os.environ.get("ESI_LF_FILE", "leadfield_75_20k.mat"))["fwd"].astype(np.float64)
dis = loadmat(R + "/anatomy/dis_matrix_fs_20k.mat")["raw_dis_matrix"]


def load_vit(p):
    if a.arch == "deepsif":
        from models.deepsif import DeepSIFpl
        m = DeepSIFpl(num_sensor=75, num_source=994, temporal_input_size=500, optimizer=None, lr=1e-3, criterion=None)
    elif a.arch == "cnn1d":
        from models.cnn_1d import CNN1Dpl
        m = CNN1Dpl(channels=[75, 4096, 994], kernel_size=5, bias=False, optimizer=None, lr=1e-3, criterion=None)
    elif a.arch == "lstm":
        from models.lstm import HeckerLSTMpl
        m = HeckerLSTMpl(n_electrodes=75, hidden_size=85, n_sources=994, bias=False, optimizer=None, lr=1e-3, criterion=None)
    elif a.arch == "thdeepsif":
        from models.thdeepsif import THDeepSIFpl
        m = THDeepSIFpl(num_sensor=75, num_source=994, n_times=500, optimizer=None, criterion=None)       # TH-DeepSIF transformer; the high-pass cut-off it was trained with is a buffer of the weights
    else:
        m = EEGViTpl(num_sensor=75, num_source=994, n_times=500, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.1, optimizer=None, lr=1e-3, criterion=None)
    sd = torch.load(p, map_location="cpu", weights_only=True); sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
    r = m.load_state_dict(sd, strict=False); assert not r.missing_keys and not r.unexpected_keys, r
    return m.eval().to(dev)


team = {}
for s in a.model:
    n, _, p_ = s.partition("="); assert n and p_, s; team[n] = load_vit(p_)
assert team, "no --model given"
if a.sloreta == "th":       # sLORETA of TH-DeepSIF (MNE: vertex level, free leadfield + cortex normals, depth 0.9, average reference, lambda2 = 1/9, identity noise covariance, first vertex of each region), as one 994 x 75 operator
    import sloreta_th; SLW = sloreta_th.sloreta_operator(os.path.join(R, "anatomy")); SL_NAME = "sLORETA (TH-DeepSIF)"
else:                       # region-level sLORETA (identity prior, no depth weighting, no average reference), MNE-default regularisation (SNR 3)
    alpha = float(np.trace(G @ G.T) / 75) / 3.0 ** 2; K = G.T @ np.linalg.inv(G @ G.T + alpha * np.eye(75)); SLW = K / np.sqrt(np.einsum("sn,ns->s", K, G))[:, None]; SL_NAME = "sLORETA 75"


def generate_pink_noise(n, alpha=1):
    f = np.fft.rfftfreq(n); f[0] = 1
    spec = (1 / f ** (alpha / 2)) * np.exp(1j * np.random.uniform(0, 2 * np.pi, len(f)))
    s = np.fft.irfft(spec); return s / np.std(s)


def add_pink_noise_to_channels(x, snr_db):
    out = np.zeros_like(x)
    for c in range(x.shape[0]):
        s = x[c]; noise = generate_pink_noise(len(s)); noise = noise * np.sqrt((np.mean(s ** 2) / 10 ** (snr_db / 10)) / np.mean(noise ** 2)); out[c] = s + noise
    return out


def bandpass(d, lo, hi, fs, poles=5, axis=0):
    return np.ascontiguousarray(sg.sosfiltfilt(sg.butter(poles, [lo, hi], "bandpass", fs=fs, output="sos"), d, axis=axis))


def find_condition(name):
    metas = [m for m in glob.glob(os.path.join(a.data_root, "**", "trial_metadata.mat"), recursive=True) if name in m.replace("\\", "/").split("/")]
    assert metas, f"no {name}/trial_metadata.mat under {a.data_root}"
    d = os.path.dirname(sorted(metas, key=len)[0]); return d, loadmat(os.path.join(d, "trial_metadata.mat"))


def load_trial(cond_dir, meta, i):
    nmm = np.asarray(loadmat(os.path.join(cond_dir, "trials", f"{i:04d}.mat"))["nmm"], np.float64)       # (500, 994)
    idx = int(np.asarray(meta["subset_indices_0based"]).ravel()[i - 1]); snr = float(np.asarray(meta["current_snr"]).ravel()[idx])
    rows = np.atleast_2d(np.asarray(meta["selected_region"][idx], np.float64)); seeds, patches = [], []
    for r in rows:
        r = r[(r >= 0) & (r < 994)].astype(int)
        if len(r): seeds.append(int(r[0])); patches.append(np.unique(r))
    return nmm, snr, seeds, patches


def build(nmm, snr, seed):
    np.random.seed(seed)
    eeg = add_pink_noise_to_channels(G @ nmm.T, snr).T                      # (500, 75)
    eeg = eeg - eeg.mean(0, keepdims=True); eeg = eeg - eeg.mean(1, keepdims=True); eeg = eeg / np.abs(eeg).max()
    return np.ascontiguousarray(eeg[25:-25]), np.ascontiguousarray(bandpass(eeg, BAND[0], BAND[1], 500)[25:-25])      # (450, 75) x2


conds = {c: find_condition(c) for c in ("single_source", "two_source")}
jobs = [(c, i) for c in conds for i in range(1, a.n + 1)][a.shard::a.nshards]; rows = []; t0 = time.time()
for k, (c, i) in enumerate(jobs):
    cdir, meta = conds[c]; nmm, snr, seeds, patches = load_trial(cdir, meta, i)
    wide, band = build(nmm, snr, a.noise_seed + (0 if c == "single_source" else 100000) + i)
    truth = np.unique(np.concatenate(patches)); g = np.zeros_like(nmm); g[:, truth] = nmm[:, truth]
    g = np.ascontiguousarray(bandpass(g, GT_BAND[0], GT_BAND[1], 500)[25:-25]); pks = [int(np.argmax(np.abs(g[:, s]))) for s in seeds]      # peak sample (500 Hz, 450-sample axis) of every source, from the 80-240 Hz ground truth as in the authors' evaluation
    c0 = 2 * int(round(np.mean(pks))); start = int(np.clip(c0 - 250, 0, 900 - 500))      # 500-sample window (1000 Hz) centred on the source peak
    base = dict(condition=c, trial=i, unit=f"{c}_{i}", snr_db=snr, n_sources=len(seeds), n_true_regions=len(truth))
    for variant, X in (("wide", wide), ("band", band)):
        if variant not in INPUTS: continue
        if a.arch == "thdeepsif":       # TH-DeepSIF handles any length up to 500 samples at its own 500 Hz (the high-pass inside the model is then at the right frequency): the 450 samples of the trial as they are, like the authors' evaluation loader
            x = np.ascontiguousarray(X.T); x = x / np.abs(x).max()           # (75, 450) at 500 Hz
        else:
            x = sg.resample_poly(X.T, 2, 1, axis=1)[:, start:start + 500]; x = x / np.abs(x).max()           # (75, 500) at 1000 Hz
        for name, m in team.items():
            with torch.no_grad(): jh = m(torch.from_numpy(np.ascontiguousarray(x)).float()[None].to(dev))[0].cpu().numpy().astype(np.float64)
            rows.append(dict(**base, model=name, input=LABEL[variant], **final_metrics(jh, truth, dis)))
        rows.append(dict(**base, model=SL_NAME, input=LABEL[variant], **final_metrics(SLW @ x, truth, dis)))
    if k % 20 == 0: print(f"shard {a.shard}: {k + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(a.out, f"thdata_final_shard{a.shard}.csv"), index=False); print("done", len(rows), "rows,", f"{time.time() - t0:.0f}s")
