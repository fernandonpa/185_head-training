"""Builds TH_DeepSIF_vs_ViTESI_75_kaggle.ipynb (run: python make_notebook.py)."""
import json
C = []
def md(t): C.append(dict(cell_type="markdown", metadata={}, source=t.strip("\n").splitlines(True)))
def code(t): C.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t.strip("\n").splitlines(True)))

md("""
# TH-DeepSIF vs ViT-ESI (ours and the previous team's) on the SEREEGA test set (75 electrodes, seed 1) -- Kaggle, 2 x T4

**Before running**: Settings -> **Accelerator: GPU T4 x2**, **Internet: On**, No dataset has to be attached: the code and our and the previous team's ViT-ESI weights (`weights/`, 14 MB each) are cloned from the repo, and the TH-DeepSIF weights are downloaded from the authors' release. Then **Run All**.

| Step | What happens |
|---|---|
| 1 | check the GPUs, clone the repo, install packages, download the TH-DeepSIF weights (official release v1.0.0, 126.6 MB) |
| 2 | generate the **2000-sample SEREEGA test set** (seed 1, 75 electrodes, 1-4 patches, 500 samples at 1000 Hz) with the team's generator and keep only the sources (raw files are deleted) |
| 3 | run the evaluation in **two processes, one per T4** (every second sample each); 5 dB white noise, same noisy EEG for all models |
| 4 | merge, tables for all samples and **for each number of patches (1, 2, 3, 4)**: every metric, mean and median, number of samples (also saved as `results_by_number_of_patches.csv`), timing, zip |

Models: TH-DeepSIF (released weights), ViT-ESI 75 (ours, 6000 training samples, `weights/ours_VIT_model.zip`) and ViT-ESI 75 (previous team original, `weights/previous_team_VIT_model.pt`). Our DeepSIF was already evaluated and is not run again.
""")

code('''
import os, sys, glob, json, time, shutil, subprocess, urllib.request
from pathlib import Path

REPO_URL, BRANCH = "https://github.com/fernandonpa/185_head-training.git", "main"
N_TEST, SEED_TEST, SNR = 2000, 1, 5.0
QUICK_TEST = False                       # True: 64 samples only (checks that everything runs)
N_EVAL = 64 if QUICK_TEST else N_TEST
BATCH = 32                               # samples per GPU batch
TH_URL = "https://github.com/bfinl/TH-DeepSIF/releases/download/v1.0.0/model_weights.pt"
TH_SIZE = 132746532

WORK = Path("/kaggle/working"); TEMP = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else WORK
REPO = WORK / "185_head-training"; OUT = WORK / "thdeepsif_test_results"; DATA = TEMP / "data_75_test"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["ESI_PIPELINE"] = "75"
T0 = time.time(); STEP = {}

import torch
n_gpus = torch.cuda.device_count(); print("GPUs:", n_gpus, [torch.cuda.get_device_name(i) for i in range(n_gpus)])
if n_gpus == 0: raise RuntimeError("Set Accelerator -> GPU T4 x2 and restart.")

if not REPO.is_dir(): subprocess.run(["git", "clone", "-q", "--branch", BRANCH, REPO_URL, str(REPO)], check=True)
else: subprocess.run(["git", "-C", str(REPO), "reset", "-q", "--hard", f"origin/{BRANCH}"], check=True)
print("repo commit", subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytorch-lightning", "mne", "colorednoise", "scikit-image"], check=True)

W = REPO / "kaggle_thdeepsif_test" / "weights"; assert W.is_dir(), "push kaggle_thdeepsif_test/ (with weights/) to the repo first"
print("weights:", W, sorted(p.name for p in W.iterdir()))
for n in ("ours_VIT_model.zip", "previous_team_VIT_model.pt"): assert (W / n).is_file(), n
CODE = REPO / "kaggle_thdeepsif_test"; assert (CODE / "eval_sereega_test.py").is_file(), "push kaggle_thdeepsif_test/ to the repo first"
TH = WORK / "th_weights" / "model_weights.pt"; TH.parent.mkdir(exist_ok=True)
if not TH.is_file(): urllib.request.urlretrieve(TH_URL, TH)
assert TH.stat().st_size == TH_SIZE, TH.stat().st_size
print("TH-DeepSIF weights:", TH, TH.stat().st_size, "bytes")
STEP["1 setup"] = time.time() - T0
''')

md("## 2. Generate the SEREEGA test set (seed 1) and compact it")
code('''
t = time.time()
sys.path.insert(0, str(REPO / "kaggle_185")); sys.path.insert(0, str(REPO / "model_training"))
import generate_data_185 as G
cmd = G.generation_cmd(f"test_{N_TEST}", N_TEST, SEED_TEST, DATA)
print(" ".join(map(str, cmd)))
r = subprocess.run(cmd, cwd=str(REPO), env=dict(os.environ), capture_output=True, text=True); print(r.stdout[-600:], r.stderr[-600:])
assert r.returncode == 0
SIMU = DATA / "simulation/fsaverage/constrained/standard_1020/fsav_994/simu" / f"test_{N_TEST}"
import numpy as np
from scipy.io import loadmat
from electrode_token import sources as SS
STORE = TEMP / "test75_seed1_store.npz"; SS.compact(SIMU, N_TEST, STORE)
st = SS.SourceStore(STORE); assert len(st) == N_TEST and st.has_meta
Gm = loadmat(REPO / "anatomy/leadfield_75_20k.mat")["fwd"]
e = loadmat(next((SIMU / "eeg").rglob(f"{N_TEST}_eeg.mat")))["eeg_data"]
while isinstance(e, np.ndarray) and e.dtype == object: e = e.flat[0]
e = np.asarray(e if not getattr(e, "dtype", None) or not e.dtype.names else e[e.dtype.names[0]].flat[0], float); X = Gm @ st.dense(N_TEST - 1)
print("stored EEG vs leadfield @ sources, max relative difference:", np.abs(e - X).max() / np.abs(X).max())
npatch = np.diff(st.np_off); print("patches per sample:", {int(k): int((npatch == k).sum()) for k in np.unique(npatch)})
shutil.rmtree(DATA, ignore_errors=True)
STEP["2 generate+compact"] = time.time() - t; print(f"{STEP['2 generate+compact']:.0f} s")
''')

md("## 3. Evaluate on both T4 GPUs (one process per GPU, every second sample each)")
code('''
t = time.time()
procs = []
for k in range(n_gpus):
    cmd = [sys.executable, str(CODE / "eval_sereega_test.py"), "--repo", str(REPO), "--net_dir", str(CODE), "--store", str(STORE), "--th_weights", str(TH),
           "--vit", str(W / "ours_VIT_model.zip"), "--prev_vit", str(W / "previous_team_VIT_model.pt"),
           "--out", str(OUT), "--n", str(N_EVAL), "--snr", str(SNR), "--batch", str(BATCH), "--shard", str(k), "--nshards", str(n_gpus), "--device", f"cuda:{k}", "--threads", "2"]
    logf = open(OUT / f"eval_shard{k}.log", "w")
    procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True), logf))
while any(p.poll() is None for p, _ in procs):
    time.sleep(30)
    print(" | ".join([l for l in open(OUT / f"eval_shard{k}.log").read().splitlines() if l.startswith("shard")][-1:] or ["starting"]) for k in range(n_gpus))
for k, (p, f) in enumerate(procs):
    f.close(); assert p.returncode == 0, open(OUT / f"eval_shard{k}.log").read()[-3000:]
STEP["3 evaluation"] = time.time() - t; print(f"evaluation: {STEP['3 evaluation']:.0f} s")
''')

md("## 4. Results")
code('''
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("sereega_test75_seed1_*_per_sample_shard*.csv"))], ignore_index=True)
df.to_csv(OUT / "per_sample_all.csv", index=False); print(len(df) // df.model.nunique(), "samples x", df.model.nunique(), "models")
cols = ["loc_error_mm", "time_error_ms", "nmse", "auc", "psnr_db", "otsu_le_mm", "otsu_precision", "otsu_sensitivity"]
mean, med = df.groupby("model")[cols].mean().round(3), df.groupby("model")[cols].median().round(3)
print("MEAN, all samples"); print(mean.to_string()); print("\\nMEDIAN, all samples"); print(med.to_string())
mean.to_csv(OUT / "summary_mean.csv"); med.to_csv(OUT / "summary_median.csv")
names = {"loc_error_mm": "LE (mm)", "time_error_ms": "time err (ms)", "nmse": "nMSE", "auc": "AUC", "psnr_db": "PSNR (dB)", "otsu_le_mm": "Otsu LE (mm)", "otsu_precision": "Otsu precision", "otsu_sensitivity": "Otsu sensitivity"}
first = df.model.iloc[0]; allp = []
for npat in sorted(df.n_patches.unique()):
    d = df[df.n_patches == npat]; n = int((d.model == first).sum())
    print(f"\\n===== {npat} patch{'es' if npat > 1 else ''}: {n} samples =====")
    print("MEAN"); print(d.groupby("model")[cols].mean().rename(columns=names).round(3).to_string())
    print("MEDIAN"); print(d.groupby("model")[cols].median().rename(columns=names).round(3).to_string())
    t = pd.concat({"mean": d.groupby("model")[cols].mean(), "median": d.groupby("model")[cols].median()}, axis=1).round(3)
    t.columns = [f"{names[c]} {a}" for a, c in t.columns]; t.insert(0, "n_samples", n); t.insert(0, "n_patches", npat); allp.append(t.reset_index())
pd.concat(allp).to_csv(OUT / "results_by_number_of_patches.csv", index=False); print("\\nsaved:", OUT / "results_by_number_of_patches.csv")
print("\\ntime (s):", {k: round(v) for k, v in STEP.items()}, "| total", round(time.time() - T0))
for k in range(n_gpus): print([l for l in open(OUT / f"eval_shard{k}.log").read().splitlines() if l.startswith("shard")][-1])
shutil.make_archive(str(WORK / "thdeepsif_test_results"), "zip", OUT); print("zip:", WORK / "thdeepsif_test_results.zip")
''')

nb = dict(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
json.dump(nb, open("TH_DeepSIF_vs_ViTESI_75_kaggle.ipynb", "w", encoding="utf-8"), indent=1)
print("written")
