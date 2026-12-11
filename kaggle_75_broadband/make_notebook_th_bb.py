"""Builds TH_DeepSIF_75_validation_bb_kaggle.ipynb: TH-DeepSIF (released weights, downloaded from the authors' GitHub release) on
 (1) the test set of the new 75-electrode ViT-ESI (SEREEGA, broadband 1-300 Hz sources, seed 1, 2000 samples, 5 / 10 / 15 dB), and
 (2) its own simulated trials (Kaggle dataset praneethanjana/th-deepsif-validation-data),
each without band filter and with an 80-200 Hz band-pass, on both T4 GPUs (one process per GPU).   python make_notebook_th_bb.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
C = []
def md(t): C.append(dict(cell_type="markdown", metadata={}, source=t.strip("\n").splitlines(True)))
def code(t): C.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t.strip("\n").splitlines(True)))

files = {"make_broadband_generator.py": (HERE.parent / "kaggle_185_broadband" / "make_broadband_generator.py").read_text(encoding="utf-8"),
         "eval_th_sereega_bb.py": (HERE / "eval_th_sereega_bb.py").read_text(encoding="utf-8"),
         "eval_thdata_bb.py": (HERE / "eval_thdata_bb.py").read_text(encoding="utf-8")}

md("""
# TH-DeepSIF (released weights) validated on two test sets, without band filter and with an 80-200 Hz band-pass -- Kaggle, 2 x T4

**Before running**: Settings -> **Accelerator: GPU T4 x2**, **Internet: On**, **Add Input -> the dataset `praneethanjana/th-deepsif-validation-data`** (part 2). Then **Run All**. Nothing else has to be edited.

The TH-DeepSIF weights (`model_weights.pt`, 126.6 MB, official release v1.0.0 of `bfinl/TH-DeepSIF`) are downloaded from GitHub by the notebook (size is checked); the network code is the authors' (`kaggle_thdeepsif_test/thdeepsif_network.py`, BSD-3-Clause-Clear).

| Part | Data | What is run |
|---|---|---|
| 1 | **the test set of the new 75-electrode ViT-ESI**: SEREEGA, 75 electrodes (TH-DeepSIF's own set), 1-4 patches, 500 samples at 1000 Hz, **broadband 1-300 Hz sources**, the same generator, settings and seed (1) as the ViT-ESI test, 2000 samples; the EEG = leadfield @ sources + white noise at **5, 10 and 15 dB** (the SNRs of the ViT-ESI test) | TH-DeepSIF on the **unfiltered** EEG and on the EEG **band-passed 80-200 Hz** (zero-phase Butterworth order 5) |
| 2 | **TH-DeepSIF's own simulated trials** (2 x 1000 Jansen-Rit trials, single / two sources, SNR 5-20 dB; Kaggle dataset above); the scalp EEG is rebuilt like the authors' loader (leadfield x sources, per-channel 1/f noise at the trial SNR, average reference, max normalisation, 450 samples at 500 Hz) | TH-DeepSIF on the **unfiltered** EEG and on the EEG **band-passed 80-200 Hz** |

Both parts run on **both GPUs**: two processes, one per T4, each takes every second sample / trial.
Notes: TH-DeepSIF reads 500 Hz, so in part 1 the 1000 Hz sample is low-pass filtered at 250 Hz and decimated (the broadband source content above 250 Hz is lost for TH-DeepSIF); its own authors' band is 80-240 Hz and its training band is 80-200 Hz as given here; the interictal spike added by the authors in half of their trials is not reproduced (their source bank is not published). Metrics: the team's (localisation error, time error, nMSE, AUC, PSNR) and the authors' Otsu metrics (precision, sensitivity, symmetric localisation error). The 2000 test samples have the same sources (same seed and generator) as the ViT-ESI test; the noise draw is a new one, so the noisy EEG is not identical to the one the ViT-ESI saw.

`QUICK_TEST = True` runs a 64-sample / 20-trial dry run (~10 minutes).
""")

code('''
import os, sys, glob, json, time, shutil, subprocess, urllib.request
from pathlib import Path

REPO_URL, BRANCH = "https://github.com/fernandonpa/185_head-training.git", "main"
QUICK_TEST = False                       # True: tiny dry run
N_TEST, SEED_TEST = (64 if QUICK_TEST else 2000), 1       # the ViT-ESI test set: seed 1, 2000 samples
SNRS = [5, 10, 15]                       # dB, as in the ViT-ESI test
BAND_HZ = (80, 200)                      # band-pass of the 'band' input
N_PER_COND = 20 if QUICK_TEST else 1000  # trials per condition of the TH-DeepSIF data
BATCH = 32                               # samples per GPU batch (part 1)
BB_RATIO, BB_LOW_HZ, BB_HIGH_HZ, BB_ORDER = 1.0, 1.0, 300.0, 4      # the broadband generator settings of the ViT-ESI run
TH_URL = "https://github.com/bfinl/TH-DeepSIF/releases/download/v1.0.0/model_weights.pt"; TH_SIZE = 132746532

os.environ["ESI_PIPELINE"] = "75"        # the original 75-electrode configuration (TH-DeepSIF's)
WORK = Path("/kaggle/working"); TEMP = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else WORK
REPO = WORK / "185_head-training"; OUT = WORK / "thdeepsif_bb_results"; DATA = TEMP / "data_75_bb_test"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time(); STEP = {}

import torch
n_gpus = torch.cuda.device_count(); print("GPUs:", n_gpus, [torch.cuda.get_device_name(i) for i in range(n_gpus)])
if n_gpus == 0: raise RuntimeError("Set Accelerator -> GPU T4 x2 and restart.")
if n_gpus < 2: print("WARNING: only one GPU is visible; the evaluation still works but is slower.")

if not REPO.is_dir(): subprocess.run(["git", "clone", "-q", "--branch", BRANCH, REPO_URL, str(REPO)], check=True)
else: subprocess.run(["git", "-C", str(REPO), "reset", "-q", "--hard", f"origin/{BRANCH}"], check=True)
print("repo commit", subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytorch-lightning", "mne", "colorednoise", "scikit-image"], check=True)

CODE = REPO / "kaggle_thdeepsif_test"; assert (CODE / "thdeepsif_network.py").is_file(), "kaggle_thdeepsif_test/ is missing in the repo"
HELP = REPO / "kaggle_75_broadband"; HELP.mkdir(exist_ok=True)
EMBEDDED = {
''' + "".join(f"    {n!r}: {json.dumps(t)},\n" for n, t in files.items()) + '''}
for n, t in EMBEDDED.items(): (HELP / n).write_text(t, encoding="utf-8")
TH = WORK / "th_weights" / "model_weights.pt"; TH.parent.mkdir(exist_ok=True)
if not TH.is_file(): urllib.request.urlretrieve(TH_URL, TH)
assert TH.stat().st_size == TH_SIZE, TH.stat().st_size
print("TH-DeepSIF weights:", TH, TH.stat().st_size, "bytes")
STEP["1 setup"] = time.time() - T0
''')

md("## 2. Part 1: the ViT-ESI test set (broadband SEREEGA, 75 electrodes, seed 1): generate and compact")
code('''
t = time.time()
GEN_DIR = REPO / "data_generation" / "sereega_broadband"
subprocess.run([sys.executable, str(HELP / "make_broadband_generator.py"), str(REPO), str(GEN_DIR)], check=True)     # stops if the team's generator differs from what the patch expects
GEN_ENV = {"ESI_GENERATOR": str(GEN_DIR / "simu_extended_source_bb.py"), "ESI_BB_RATIO": str(BB_RATIO), "ESI_BB_LOW": str(BB_LOW_HZ), "ESI_BB_HIGH": str(BB_HIGH_HZ), "ESI_BB_ORDER": str(BB_ORDER)}
sys.path.insert(0, str(REPO / "kaggle_185")); sys.path.insert(0, str(REPO / "model_training"))
import generate_data_185 as G
cmd = G.generation_cmd(f"test_{N_TEST}", N_TEST, SEED_TEST, DATA)
print(" ".join(map(str, cmd)))
r = subprocess.run(cmd, cwd=str(REPO), env=dict(os.environ, **GEN_ENV), capture_output=True, text=True); print(r.stdout[-600:], r.stderr[-600:])
assert r.returncode == 0
SIMU = DATA / "simulation/fsaverage/constrained/standard_1020/fsav_994/simu" / f"test_{N_TEST}"
print(open(SIMU / "broadband_params.json").read())
import numpy as np
from scipy.io import loadmat
from electrode_token import sources as SS
STORE = TEMP / "test75_bb_seed1_store.npz"; SS.compact(SIMU, N_TEST, STORE)
st = SS.SourceStore(STORE); assert len(st) == N_TEST and st.has_meta
Gm = loadmat(REPO / "anatomy/leadfield_75_20k.mat")["fwd"]
e = loadmat(next((SIMU / "eeg").rglob(f"{N_TEST}_eeg.mat")))["eeg_data"]
while isinstance(e, np.ndarray) and e.dtype == object: e = e.flat[0]
e = np.asarray(e if not getattr(e, "dtype", None) or not e.dtype.names else e[e.dtype.names[0]].flat[0], float); X = Gm @ st.dense(N_TEST - 1)
err = np.abs(e - X).max() / np.abs(X).max(); print("stored EEG vs leadfield @ sources, max relative difference:", err); assert err < 1e-2, err      # float16 store
# the sources are broadband: share of the source power above 34 Hz (ERP-only data: ~1 %)
f = np.fft.rfftfreq(500, 1e-3); share = []
for i in range(0, N_TEST, max(1, N_TEST // 100)):
    P = (np.abs(np.fft.rfft(st.dense(i), axis=1)) ** 2).sum(0); share.append(P[f > 34].sum() / P.sum())
print(f"source power above 34 Hz: {np.mean(share):.2f} (ERP-only data: about 0.01)"); assert np.mean(share) > 0.2
npatch = np.diff(st.np_off); print("patches per sample:", {int(k): int((npatch == k).sum()) for k in np.unique(npatch)})
shutil.rmtree(DATA, ignore_errors=True)
STEP["2 generate+compact"] = time.time() - t; print(f"{STEP['2 generate+compact']:.0f} s")
''')

md("## 3. Part 1: TH-DeepSIF on the test set at 5, 10, 15 dB, unfiltered and 80-200 Hz band-passed (one process per GPU)")
code('''
t = time.time(); P1 = OUT / "part1_vit_test_set"; P1.mkdir(exist_ok=True)
for snr in SNRS:
    procs = []
    for k in range(n_gpus):
        cmd = [sys.executable, "-I", str(HELP / "eval_th_sereega_bb.py"), "--repo", str(REPO), "--net_dir", str(CODE), "--store", str(STORE), "--th_weights", str(TH), "--out", str(P1),
               "--n", str(N_TEST), "--snr", str(snr), "--batch", str(BATCH), "--shard", str(k), "--nshards", str(n_gpus), "--device", f"cuda:{k}", "--threads", "2",
               "--inputs", "wide,band", "--band", f"{BAND_HZ[0]},{BAND_HZ[1]}"]
        logf = open(P1 / f"eval_snr{snr}_shard{k}.log", "w"); procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True), logf))
    while any(p.poll() is None for p, _ in procs):
        time.sleep(30)
        print(f"{snr} dB:", " | ".join(([l for l in open(P1 / f"eval_snr{snr}_shard{k}.log").read().splitlines() if l.startswith("shard")][-1:] or ["starting"])[0] for k in range(n_gpus)), flush=True)
    for k, (p, f) in enumerate(procs):
        f.close(); assert p.returncode == 0, open(P1 / f"eval_snr{snr}_shard{k}.log").read()[-3000:]
STEP["3 part 1 evaluation"] = time.time() - t; print(f"part 1 evaluation: {STEP['3 part 1 evaluation']:.0f} s")
''')

md("## 4. Part 1: results")
code('''
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
df = pd.concat([pd.read_csv(f) for f in sorted(P1.glob("th_sereega_test75_seed1_*dB_per_sample_shard*.csv"))], ignore_index=True)
df.to_csv(P1 / "per_sample_all.csv", index=False); print(len(df) // (df.input.nunique() * df.snr_db.nunique()), "samples x", df.input.nunique(), "inputs x", df.snr_db.nunique(), "SNRs")
cols = ["loc_error_mm", "time_error_ms", "nmse", "auc", "psnr_db", "otsu_le_mm", "otsu_precision", "otsu_sensitivity"]
names = {"loc_error_mm": "LE (mm)", "time_error_ms": "time err (ms)", "nmse": "nMSE", "auc": "AUC", "psnr_db": "PSNR (dB)", "otsu_le_mm": "Otsu LE (mm)", "otsu_precision": "Otsu precision", "otsu_sensitivity": "Otsu sensitivity"}
allt = []
for snr in sorted(df.snr_db.unique()):
    d = df[df.snr_db == snr]; print(f"\\n==================== TH-DeepSIF on the ViT-ESI test set, SNR {int(snr)} dB, {d['sample'].nunique()} samples ====================")
    for stat in ("mean", "median"):
        t_ = getattr(d.groupby("input")[cols], stat)().rename(columns=names).round(3); print(stat.upper()); print(t_.to_string())
        allt.append(t_.assign(snr_db=int(snr), statistic=stat, n_patches="all").reset_index())
    for npat in sorted(d.n_patches.unique()):
        e = d[d.n_patches == npat]; t_ = pd.concat({"mean": e.groupby("input")[cols].mean(), "median": e.groupby("input")[cols].median()}, axis=1).round(3)
        t_.columns = [f"{names[c]} {a}" for a, c in t_.columns]; t_.insert(0, "n_samples", int((e.input == e.input.iloc[0]).sum())); allt.append(t_.assign(snr_db=int(snr), n_patches=int(npat)).reset_index())
pd.concat(allt).to_csv(P1 / "results_by_snr_and_patches.csv", index=False)
print("\\nlocalisation error (mm), mean / median, by number of patches (rows: SNR and input)")
print(df.pivot_table(index=["snr_db", "input"], columns="n_patches", values="loc_error_mm", aggfunc=["mean", "median"]).round(2).to_string())
''')

md("## 5. Part 2: TH-DeepSIF's own simulated trials, unfiltered and 80-200 Hz band-passed (one process per GPU)")
code('''
t = time.time(); P2 = OUT / "part2_thdeepsif_data"; P2.mkdir(exist_ok=True)
metas = sorted(glob.glob("/kaggle/input/**/trial_metadata.mat", recursive=True)); print("trial_metadata.mat found:", metas)
TH_ROOT = None
for m in metas:
    parts = Path(m).parts
    if "single_source" in parts: TH_ROOT = Path(*parts[:parts.index("single_source")])
assert TH_ROOT is not None and any("two_source" in Path(m).parts for m in metas), "add the dataset praneethanjana/th-deepsif-validation-data as an input of this notebook (Add Input)"
print("dataset root:", TH_ROOT)
procs = []
for k in range(n_gpus):
    cmd = [sys.executable, "-I", str(HELP / "eval_thdata_bb.py"), "--repo", str(REPO), "--net_dir", str(CODE), "--data_root", str(TH_ROOT), "--out", str(P2), "--n", str(N_PER_COND),
           "--shard", str(k), "--nshards", str(n_gpus), "--device", f"cuda:{k}", "--threads", "2", "--inputs", "wide,band", "--band", f"{BAND_HZ[0]},{BAND_HZ[1]}", "--th_weights", str(TH)]
    logf = open(P2 / f"eval_shard{k}.log", "w"); procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True), logf))
while any(p.poll() is None for p, _ in procs):
    time.sleep(30)
    print(" | ".join(([l for l in open(P2 / f"eval_shard{k}.log").read().splitlines() if l.startswith("shard")][-1:] or ["starting"])[0] for k in range(n_gpus)), flush=True)
for k, (p, f) in enumerate(procs):
    f.close(); assert p.returncode == 0, open(P2 / f"eval_shard{k}.log").read()[-3000:]
STEP["5 part 2 evaluation"] = time.time() - t; print(f"part 2 evaluation: {STEP['5 part 2 evaluation']:.0f} s")
''')

md("## 6. Part 2: results")
code('''
d2 = pd.concat([pd.read_csv(f) for f in sorted(P2.glob("thdata_results_shard*.csv"))], ignore_index=True); d2.to_csv(P2 / "per_trial_all.csv", index=False)
cols2 = ["otsu_le_mm", "otsu_precision", "otsu_sensitivity", "loc_error_mm", "time_error_ms", "auc", "nmse", "psnr_db"]
names2 = {"otsu_le_mm": "Otsu LE (mm)", "otsu_precision": "Otsu precision", "otsu_sensitivity": "Otsu sensitivity", "loc_error_mm": "team LE (mm)", "time_error_ms": "time err (ms)", "auc": "AUC", "nmse": "nMSE", "psnr_db": "PSNR (dB)"}
print("trials per condition:", d2.groupby("condition").trial.nunique().to_dict(), "| rows:", len(d2)); allt2 = []
for cond in ("single_source", "two_source"):
    d = d2[d2.condition == cond]; print(f"\\n==================== TH-DeepSIF, {cond}: {d.trial.nunique()} trials, all SNR ====================")
    for stat in ("mean", "median"):
        t_ = getattr(d.groupby("input")[cols2], stat)().rename(columns=names2).round(3); print(stat.upper()); print(t_.to_string())
        allt2.append(t_.assign(condition=cond, statistic=stat, snr="all").reset_index())
    print(f"\\n---- {cond}: by SNR ----")
    for snr in sorted(d.snr_db.unique()):
        e = d[d.snr_db == snr]; t_ = e.groupby("input")[cols2].mean().rename(columns=names2).round(3); print(f"SNR {int(snr)} dB ({e.trial.nunique()} trials), mean"); print(t_.to_string())
        allt2.append(t_.assign(condition=cond, statistic="mean", snr=int(snr)).reset_index())
        allt2.append(e.groupby("input")[cols2].median().rename(columns=names2).round(3).assign(condition=cond, statistic="median", snr=int(snr)).reset_index())
pd.concat(allt2).to_csv(P2 / "results_by_condition_and_snr.csv", index=False)
print("\\nPaper (TH-DeepSIF, spikes added in half of the trials, its own 80-240 Hz input), for orientation: single source LE 4.96 mm, two source LE 9.23 mm.")
''')

md("## 7. Summary and zip")
code('''
print("time (s):", {k: round(v) for k, v in STEP.items()}, "| total", round(time.time() - T0))
(OUT / "run_info.json").write_text(json.dumps(dict(settings=dict(N_TEST=N_TEST, SEED_TEST=SEED_TEST, SNRS=SNRS, BAND_HZ=BAND_HZ, N_PER_COND=N_PER_COND, BB=[BB_RATIO, BB_LOW_HZ, BB_HIGH_HZ, BB_ORDER]),
    th_weights_bytes=TH.stat().st_size, gpus=[torch.cuda.get_device_name(i) for i in range(n_gpus)], times_s={k: round(v) for k, v in STEP.items()}), indent=1))
shutil.make_archive(str(WORK / "thdeepsif_bb_results"), "zip", OUT); print("zip:", WORK / "thdeepsif_bb_results.zip", round((WORK / "thdeepsif_bb_results.zip").stat().st_size / 2**20, 1), "MB")
''')

nb = dict(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
out = HERE / "TH_DeepSIF_75_validation_bb_kaggle.ipynb"
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1); print("written", out, len(C), "cells")
