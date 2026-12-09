"""Builds TH_DeepSIF_ViTESI_HFO_SEREEGA_kaggle.ipynb (run: python make_notebook_hfo.py).  The notebook embeds make_hfo_generator.py and eval_hfo_test.py, so it is
self-contained: it needs from the repo only the weights, anatomy, TH-DeepSIF network code and the data-generation code (already pushed), no new push."""
import json
C = []
def md(t): C.append(dict(cell_type="markdown", metadata={}, source=t.strip("\n").splitlines(True)))
def code(t): C.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t.strip("\n").splitlines(True)))
GEN, EVAL = open("make_hfo_generator.py", encoding="utf-8").read(), open("eval_hfo_test.py", encoding="utf-8").read()

md("""
# SEREEGA **HFO** test set (80-200 Hz sources): TH-DeepSIF and ViT-ESI (ours, previous team) -- Kaggle, 2 x T4

**Before running**: Settings -> **Accelerator: GPU T4 x2**, **Internet: On**. No dataset has to be attached.

| Step | What happens |
|---|---|
| 1 | check the GPUs, clone the repo (weights, anatomy, network code), install packages, download the TH-DeepSIF weights (official release v1.0.0) |
| 2 | build a **patched copy** of the team's SEREEGA generator (the main generator files are not changed): every source is an **oscillation burst** `ampl * gauss_envelope * sin(2 pi f t + phase)`, `f` uniform in **80-200 Hz** per patch, instead of the smooth ERP bump; generate the test set (seed 1, 75 electrodes, 1-4 patches, 1000 Hz, 500 samples), check its spectrum, keep only the sources |
| 3 | evaluate on both T4 GPUs: TH-DeepSIF (released weights), ViT-ESI ours (6000 training samples, ERP training data), ViT-ESI previous team; input versions **wide** (no filter) and **band** (80-240 Hz band-pass, TH-DeepSIF's setting); white noise at **5 dB and 15 dB** |
| 4 | tables (mean and median of every metric) for all samples, per input / SNR / number of patches (1-4); zip |

Question answered: *how well do the models localise sources when the SEREEGA signal is in the HFO band?*  Our ViT-ESI was trained on slow ERP bumps (99 % of the power below 34 Hz), TH-DeepSIF on 80-240 Hz neural-mass HFOs, so this is the test set that suits TH-DeepSIF.
Not a retraining: all weights are the ones already trained.
""")

code('EVAL_SCRIPT = ' + repr(EVAL) + '\nGEN_MAKER = ' + repr(GEN) + '\n')

code('''
import os, sys, glob, json, time, shutil, subprocess, urllib.request
from pathlib import Path

REPO_URL, BRANCH = "https://github.com/fernandonpa/185_head-training.git", "main"
N_TEST, SEED_TEST = 1000, 1
SNRS = "5,15"                            # dB, white noise
FMIN, FMAX, WIDTH = 80, 200, 100         # burst frequency range (Hz) and envelope width (ms, sigma = width / 6 = 16.7 ms)
BAND = "80,240"                          # band-pass of the 'band' input (Hz)
QUICK_TEST = False                       # True: 64 samples only (checks that everything runs)
N_EVAL = 64 if QUICK_TEST else N_TEST
BATCH = 16
TH_URL = "https://github.com/bfinl/TH-DeepSIF/releases/download/v1.0.0/model_weights.pt"
TH_SIZE = 132746532

WORK = Path("/kaggle/working"); TEMP = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else WORK
REPO = WORK / "185_head-training"; OUT = WORK / "hfo_results"; DATA = TEMP / "data_75_hfo"; HCODE = WORK / "hfo_code"
OUT.mkdir(parents=True, exist_ok=True); HCODE.mkdir(parents=True, exist_ok=True)
os.environ["ESI_PIPELINE"] = "75"
T0 = time.time(); STEP = {}
(HCODE / "eval_hfo_test.py").write_text(EVAL_SCRIPT, encoding="utf8"); (HCODE / "make_hfo_generator.py").write_text(GEN_MAKER, encoding="utf8")

import torch
n_gpus = torch.cuda.device_count(); print("GPUs:", n_gpus, [torch.cuda.get_device_name(i) for i in range(n_gpus)])
if n_gpus == 0: raise RuntimeError("Set Accelerator -> GPU T4 x2 and restart.")

if not REPO.is_dir(): subprocess.run(["git", "clone", "-q", "--branch", BRANCH, REPO_URL, str(REPO)], check=True)
else: subprocess.run(["git", "-C", str(REPO), "reset", "-q", "--hard", f"origin/{BRANCH}"], check=True)
print("repo commit", subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytorch-lightning", "mne", "colorednoise", "scikit-image"], check=True)

CODE = REPO / "kaggle_thdeepsif_test"; W = CODE / "weights"
for f in (CODE / "thdeepsif_network.py", W / "ours_VIT_model.zip", W / "previous_team_VIT_model.pt", REPO / "data_generation/sereega/simu_extended_source.py"): assert f.is_file(), f"missing in the repo: {f}"
TH = WORK / "th_weights" / "model_weights.pt"; TH.parent.mkdir(exist_ok=True)
if not TH.is_file(): urllib.request.urlretrieve(TH_URL, TH)
assert TH.stat().st_size == TH_SIZE, TH.stat().st_size
print("TH-DeepSIF weights:", TH, TH.stat().st_size, "bytes")
STEP["1 setup"] = time.time() - T0
''')

md("## 2. Generate the HFO test set (patched copy of the generator) and compact it")
code('''
t = time.time()
sys.path.insert(0, str(HCODE)); sys.path.insert(0, str(REPO / "kaggle_185")); sys.path.insert(0, str(REPO / "model_training"))
import make_hfo_generator as MH
GEN = HCODE / "simu_extended_source_hfo.py"; GEN.write_text(MH.build(REPO), encoding="utf8")            # the original generator files are only read
import generate_data_185 as G
cmd = G.generation_cmd(f"hfo_{N_TEST}", N_TEST, SEED_TEST, DATA)
cmd[1] = str(GEN)                                                                      # patched copy instead of the original script
cmd[cmd.index("-s_type") + 1] = "hfo"; cmd[cmd.index("-w") + 1] = str(WIDTH)
print(" ".join(map(str, cmd)))
env = dict(os.environ, PYTHONPATH=str(REPO / "data_generation" / "sereega"), ESI_HFO_FMIN=str(FMIN), ESI_HFO_FMAX=str(FMAX))
r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True); print(r.stdout[-500:], r.stderr[-800:])
assert r.returncode == 0
SIMU = DATA / "simulation/fsaverage/constrained/standard_1020/fsav_994/simu" / f"hfo_{N_TEST}"
import numpy as np
from scipy.io import loadmat
from scipy.signal import welch
from electrode_token import sources as SS
STORE = TEMP / "test75_hfo_store.npz"; SS.compact(SIMU, N_TEST, STORE)
st = SS.SourceStore(STORE); assert len(st) == N_TEST and st.has_meta
Gm = loadmat(REPO / "anatomy/leadfield_75_20k.mat")["fwd"]
acc = 0; peaks = []
for i in range(0, N_TEST, max(1, N_TEST // 100)):                                       # spectrum of ~100 samples
    S = st.dense(i); f, p = welch(Gm @ S, fs=1000, nperseg=500, axis=1, detrend="constant"); p = p.mean(0); acc = acc + p / p.sum()
    a = st.active(i); peaks.append(np.fft.rfftfreq(500, 1e-3)[np.argmax(np.abs(np.fft.rfft(S[a[0]])))])
acc = acc / acc.sum() * 100
print("share of the noise-free EEG power per band (%):", {f"{lo}-{hi} Hz": round(float(acc[(f >= lo) & (f < hi)].sum()), 2) for lo, hi in [(0.5, 40), (40, 80), (80, 200), (200, 500)]})
print("peak frequency of the first source of each sample: min %.0f max %.0f Hz" % (min(peaks), max(peaks)))
npatch = np.diff(st.np_off); print("patches per sample:", {int(k): int((npatch == k).sum()) for k in np.unique(npatch)})
shutil.rmtree(DATA, ignore_errors=True)
STEP["2 generate+compact"] = time.time() - t; print(f"{STEP['2 generate+compact']:.0f} s")
''')

md("## 3. Evaluate on both T4 GPUs (one process per GPU, every second sample each)")
code('''
t = time.time()
procs = []
for k in range(n_gpus):
    cmd = [sys.executable, str(HCODE / "eval_hfo_test.py"), "--repo", str(REPO), "--net_dir", str(CODE), "--store", str(STORE), "--th_weights", str(TH),
           "--vit", str(W / "ours_VIT_model.zip"), "--prev_vit", str(W / "previous_team_VIT_model.pt"),
           "--out", str(OUT), "--n", str(N_EVAL), "--snrs", SNRS, "--inputs", "wide,band", "--band", BAND, "--batch", str(BATCH),
           "--shard", str(k), "--nshards", str(n_gpus), "--device", f"cuda:{k}", "--threads", "2"]
    logf = open(OUT / f"eval_shard{k}.log", "w")
    procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True), logf))
while any(p.poll() is None for p, _ in procs):
    time.sleep(30)
    print(" | ".join(([l for l in open(OUT / f"eval_shard{k}.log").read().splitlines() if l.startswith("shard")][-1:] or ["starting"])[0] for k in range(n_gpus)))
for k, (p, f) in enumerate(procs):
    f.close(); assert p.returncode == 0, open(OUT / f"eval_shard{k}.log").read()[-3000:]
STEP["3 evaluation"] = time.time() - t; print(f"evaluation: {STEP['3 evaluation']:.0f} s")
''')

md("## 4. Results")
code('''
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("hfo_test75_per_sample_shard*.csv"))], ignore_index=True)
df.to_csv(OUT / "per_sample_all.csv", index=False); print(len(df) // df.groupby(["snr", "input", "model"]).ngroups * 1, "rows per condition (samples)")
cols = ["loc_error_mm", "otsu_le_mm", "otsu_precision", "otsu_sensitivity", "time_error_ms", "nmse", "auc", "psnr_db"]
names = {"loc_error_mm": "team LE (mm)", "otsu_le_mm": "Otsu LE (mm)", "otsu_precision": "Otsu precision", "otsu_sensitivity": "Otsu sensitivity", "time_error_ms": "time err (ms)", "nmse": "nMSE", "auc": "AUC", "psnr_db": "PSNR (dB)"}
g = df.groupby(["snr", "input", "model"])
print("MEAN, all samples"); print(g[cols].mean().rename(columns=names).round(3).to_string())
print("\\nMEDIAN, all samples"); print(g[cols].median().rename(columns=names).round(3).to_string())
g[cols].mean().round(4).to_csv(OUT / "summary_mean.csv"); g[cols].median().round(4).to_csv(OUT / "summary_median.csv")
allp = []
for npat in sorted(df.n_patches.unique()):
    d = df[df.n_patches == npat]; n = int(d[(d.snr == d.snr.iloc[0]) & (d.input == d.input.iloc[0]) & (d.model == d.model.iloc[0])].shape[0])
    print(f"\\n===== {npat} patch{'es' if npat > 1 else ''}: {n} samples ===== (MEAN)"); print(d.groupby(["snr", "input", "model"])[cols].mean().rename(columns=names).round(3).to_string())
    t = pd.concat({"mean": d.groupby(["snr", "input", "model"])[cols].mean(), "median": d.groupby(["snr", "input", "model"])[cols].median()}, axis=1).round(3)
    t.columns = [f"{names[c]} {a}" for a, c in t.columns]; t.insert(0, "n_samples", n); t.insert(0, "n_patches", npat); allp.append(t.reset_index())
pd.concat(allp).to_csv(OUT / "results_by_number_of_patches.csv", index=False); print("\\nsaved:", OUT / "results_by_number_of_patches.csv")
print("\\ntime (s):", {k: round(v) for k, v in STEP.items()}, "| total", round(time.time() - T0))
for k in range(n_gpus): print([l for l in open(OUT / f"eval_shard{k}.log").read().splitlines() if l.startswith("shard")][-1])
shutil.make_archive(str(WORK / "hfo_results"), "zip", OUT); print("zip:", WORK / "hfo_results.zip")
''')

nb = dict(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
json.dump(nb, open("TH_DeepSIF_ViTESI_HFO_SEREEGA_kaggle.ipynb", "w", encoding="utf-8"), indent=1); print("written")
