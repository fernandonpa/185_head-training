"""Builds TH_DeepSIF_data_validation_kaggle.ipynb (run: python make_notebook_data.py)."""
import json
C = []
def md(t): C.append(dict(cell_type="markdown", metadata={}, source=t.strip("\n").splitlines(True)))
def code(t): C.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t.strip("\n").splitlines(True)))

md("""
# ViT-ESI (previous team and ours) on the TH-DeepSIF simulated test trials -- Kaggle, 2 x T4

Data: the 2 x 1000 simulated trials published with TH-DeepSIF (Rong et al. 2026, figshare 10.6084/m9.figshare.33496762; Jansen-Rit neural-mass source activity, **not** SEREEGA), saved as the Kaggle dataset `praneethanjana/th-deepsif-validation-data`.

**Before running**: Settings -> **Accelerator: GPU T4 x2**, **Internet: On**, and **Add Input** -> the dataset `th-deepsif-validation-data`. Then **Run All**.

| Step | What happens |
|---|---|
| 1 | check the GPUs, clone the repo (code + both ViT-ESI weights), install packages, find the dataset, download the TH-DeepSIF weights (official release, only for the reference run) |
| 2 | evaluate in **two processes, one per T4** (every second trial each) |
| 3 | merge; tables per condition (single / two source), per model and input, and per SNR (5, 10, 15, 20 dB); zip |

How the trials are used (the scalp EEG is not stored in the dataset, it is rebuilt like the authors' evaluation loader): EEG = leadfield (75 electrodes) x source activity, per-channel 1/f noise at the trial SNR, average reference, max normalisation, three input versions: **wide** (no filter), **band** (80-240 Hz band-pass, the authors' HFO setting) and **low** (1-20 Hz band-pass, the band our models were trained on), 450 samples at 500 Hz. The ViT-ESI models need 500 samples at 1000 Hz: the EEG is up-sampled x2 and a 500-sample window centred on the source peak is cut out. Metrics: the authors' (Otsu region, precision, sensitivity, localisation error) and the team's (localisation error, time error, nMSE, AUC, PSNR). TH-DeepSIF itself is run once as a **reference** (it must reproduce about 5 mm single source / 9 mm two source of the paper with its own **band** input; it is also run on **low** for comparison); not reproduced: the interictal spike the authors add to half of the trials (their source bank is not published).
""")

code('''
import os, sys, glob, json, time, shutil, subprocess, urllib.request
from pathlib import Path

REPO_URL, BRANCH = "https://github.com/fernandonpa/185_head-training.git", "main"
QUICK_TEST = False                       # True: 20 trials per condition (checks that everything runs)
N_PER_COND = 20 if QUICK_TEST else 1000
REFERENCE_TH = True                      # also run TH-DeepSIF itself as a reference (needs Internet for its weights)
TH_URL = "https://github.com/bfinl/TH-DeepSIF/releases/download/v1.0.0/model_weights.pt"; TH_SIZE = 132746532

WORK = Path("/kaggle/working"); REPO = WORK / "185_head-training"; OUT = WORK / "thdata_results"; OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time(); STEP = {}

import torch
n_gpus = torch.cuda.device_count(); print("GPUs:", n_gpus, [torch.cuda.get_device_name(i) for i in range(n_gpus)])
if n_gpus == 0: raise RuntimeError("Set Accelerator -> GPU T4 x2 and restart.")
if not REPO.is_dir(): subprocess.run(["git", "clone", "-q", "--branch", BRANCH, REPO_URL, str(REPO)], check=True)
else: subprocess.run(["git", "-C", str(REPO), "reset", "-q", "--hard", f"origin/{BRANCH}"], check=True)
print("repo commit", subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytorch-lightning", "mne", "colorednoise", "scikit-image"], check=True)

CODE = REPO / "kaggle_thdeepsif_test"; W = CODE / "weights"
for f in (CODE / "eval_thdeepsif_data.py", W / "ours_VIT_model.zip", W / "previous_team_VIT_model.pt"): assert f.is_file(), f"missing in the repo: {f}"

metas = sorted(glob.glob("/kaggle/input/**/trial_metadata.mat", recursive=True)); print("trial_metadata.mat found:", metas)
assert len(metas) >= 2, "add the dataset praneethanjana/th-deepsif-validation-data as an input of this notebook"
ROOT = None
for m in metas:                                       # the common parent folder of the single_source and two_source folders
    parts = Path(m).parts
    if "single_source" in parts: ROOT = Path(*parts[:parts.index("single_source")])
print("dataset root:", ROOT)
for c in ("single_source", "two_source"):
    tdirs = [Path(m).parent / "trials" for m in metas if c in Path(m).parts]
    print(c, "->", tdirs[0], len(list(tdirs[0].glob("*.mat"))), "trial files")

TH = ""
if REFERENCE_TH:
    p = WORK / "th_weights" / "model_weights.pt"; p.parent.mkdir(exist_ok=True)
    if not p.is_file(): urllib.request.urlretrieve(TH_URL, p)
    assert p.stat().st_size == TH_SIZE, p.stat().st_size; TH = str(p); print("TH-DeepSIF weights:", p)
STEP["1 setup"] = time.time() - T0
''')

md("## 2. Evaluate on both T4 GPUs (one process per GPU)")
code('''
t = time.time(); procs = []
for k in range(n_gpus):
    cmd = [sys.executable, str(CODE / "eval_thdeepsif_data.py"), "--repo", str(REPO), "--net_dir", str(CODE), "--data_root", str(ROOT),
           "--vit", str(W / "ours_VIT_model.zip"), "--prev_vit", str(W / "previous_team_VIT_model.pt"), "--out", str(OUT), "--n", str(N_PER_COND),
           "--shard", str(k), "--nshards", str(n_gpus), "--device", f"cuda:{k}", "--threads", "2"] + (["--th_weights", TH] if TH else [])
    logf = open(OUT / f"eval_shard{k}.log", "w"); procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True), logf))
while any(p.poll() is None for p, _ in procs):
    time.sleep(30)
    print(" | ".join(([l for l in open(OUT / f"eval_shard{k}.log").read().splitlines() if l.startswith("shard")][-1:] or ["starting"])[0] for k in range(n_gpus)), flush=True)
for k, (p, f) in enumerate(procs):
    f.close(); assert p.returncode == 0, open(OUT / f"eval_shard{k}.log").read()[-3000:]
STEP["2 evaluation"] = time.time() - t; print(f"evaluation: {STEP['2 evaluation']:.0f} s")
''')

md("## 3. Results")
code('''
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("thdata_results_shard*.csv"))], ignore_index=True); df.to_csv(OUT / "per_trial_all.csv", index=False)
df["system"] = df.model + " | input " + df.input
cols = ["otsu_le_mm", "otsu_precision", "otsu_sensitivity", "loc_error_mm", "time_error_ms", "auc", "nmse", "psnr_db"]
names = {"otsu_le_mm": "Otsu LE (mm)", "otsu_precision": "Otsu precision", "otsu_sensitivity": "Otsu sensitivity", "loc_error_mm": "team LE (mm)", "time_error_ms": "time err (ms)", "auc": "AUC", "nmse": "nMSE", "psnr_db": "PSNR (dB)"}
print("trials per condition:", df.groupby("condition").trial.nunique().to_dict(), "| rows:", len(df))
allt = []
for cond in ("single_source", "two_source"):
    d = df[df.condition == cond]; print(f"\\n==================== {cond}: {d.trial.nunique()} trials, all SNR ====================")
    for stat in ("mean", "median"):
        t = getattr(d.groupby("system")[cols], stat)().rename(columns=names).round(3); print(stat.upper()); print(t.to_string())
        allt.append(t.assign(condition=cond, statistic=stat, snr="all").reset_index())
    print(f"\\n---- {cond}: by SNR (mean) ----")
    for snr in sorted(d.snr_db.unique()):
        e = d[d.snr_db == snr]; t = e.groupby("system")[cols].mean().rename(columns=names).round(3); print(f"SNR {int(snr)} dB ({e.trial.nunique()} trials)"); print(t.to_string())
        allt.append(t.assign(condition=cond, statistic="mean", snr=int(snr)).reset_index())
        allt.append(e.groupby("system")[cols].median().rename(columns=names).round(3).assign(condition=cond, statistic="median", snr=int(snr)).reset_index())
pd.concat(allt).to_csv(OUT / "results_by_condition_and_snr.csv", index=False)
print("\\nPaper (TH-DeepSIF, with spikes added in half of the trials), for orientation: single source LE 4.96 +- 8.59 mm, precision 0.603, sensitivity 0.833; two source LE 9.23 +- 9.98 mm, precision 0.618; median LE 8.5 -> 2.1 mm (single) and 23.4 -> 6.6 mm (two source) from 5 to 20 dB.")
print("\\ntime (s):", {k: round(v) for k, v in STEP.items()}, "| total", round(time.time() - T0))
for k in range(n_gpus): print([l for l in open(OUT / f"eval_shard{k}.log").read().splitlines() if l.startswith("shard")][-1])
shutil.make_archive(str(WORK / "thdata_results"), "zip", OUT); print("zip:", WORK / "thdata_results.zip")
''')

nb = dict(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
json.dump(nb, open("TH_DeepSIF_data_validation_kaggle.ipynb", "w", encoding="utf-8"), indent=1); print("written")
