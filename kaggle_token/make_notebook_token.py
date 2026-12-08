"""Writes kaggle_token/ViTESI_electrode_token_pipeline_kaggle.ipynb   (python kaggle_token/make_notebook_token.py)"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True)))
code = lambda s: cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True)))

md("""
# Electrode-token ViT-ESI on Kaggle: generate sources -> train on random electrode layouts -> test on held-out layouts

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**. No dataset has to be attached. Then **Run All**.

The repository cloned below must contain the electrode-token files: `anatomy/pool_256.npz`, `anatomy/pool_testnets.npz`, `model_training/electrode_token/`, `headmodel_pool/` and the 185-electrode files of `kaggle_185/`.

**What it does**
1. Generates 8000 training + 2000 test SEREEGA source sets (seeds 0 and 1, the same generator and settings as the 185-electrode runs) and keeps only the source activity in a compact file (about 0.13 MB per sample). The generated EEG files are deleted afterwards.
2. Trains the electrode-token ViT-ESI. For every sample the layout (19 to 256 electrodes of the 256-electrode pool) and the white-noise level (5 to 15 dB) are drawn again, and the EEG is built on the fly from the leadfield rows.
3. Tests the best-validation model on fixed held-out layouts (real layouts, random, patch removed, evenly spread, channel dropout, and the unseen 32 / 64 / 128 nets) at 10, 5, 15, 0 and 20 dB.
4. Writes figures and a zip file to download. The real-data check (ccepcoreg, window 36-60 ms) is run on your computer with `python -m electrode_token.validate_real` (the dataset is not on Kaggle).

**Estimated run time on T4 x2** (estimate, not a measurement on a GPU: it comes from the measured data-loading speed, 7 ms per sample on one CPU thread, the counted model cost, 2.6 GFLOP per sample forward, and the 100 epochs of 7000 samples)

| Step | Estimate |
|---|---|
| Set-up (clone, packages, checks) | 3 - 5 min |
| Generate 8000 + 2000 SEREEGA samples | 5 - 10 min |
| Convert to the compact source file, delete the EEG files | 2 - 4 min |
| Loader tests | about 1 min |
| **Training, 100 epochs** | **0.7 - 1.5 h (about 1 h expected)** |
| Test on 16 layout sets x 5 noise levels x 500 samples | 6 - 12 min |
| Figures and zip | 2 - 3 min |
| **Total** | **about 1.3 - 2.3 h (about 1.8 h expected)** |

For comparison, the 185-electrode ViT-ESI needed 5.8 h (206 s per epoch, limited by file loading). If the data loading is slower than measured (only 1 effective worker), training can take up to about 3 - 5 h. The per-epoch time is printed in section 4 after the first epoch; multiply by 100.
""")
code('''
# ============================ settings ============================
REPO_URL = "https://github.com/fernandonpa/185_head-training.git"
BRANCH = "main"

QUICK_TEST = False          # True: tiny dry run of the whole pipeline (a few minutes)

N_TRAIN = 8000              # source sets for training + validation (seed 0; 8000 = the 185-electrode runs)
N_TEST = 2000               # source sets for testing (seed 1)
SEED_TRAIN, SEED_TEST = 0, 1
N_VAL = 1000                # held-out sources for validation (split by source); the other N_TRAIN - N_VAL train
if QUICK_TEST:
    N_TRAIN, N_TEST, N_VAL = 80, 40, 16
N_EPOCHS = 2 if QUICK_TEST else 100
BATCH_PER_GPU = 8 if QUICK_TEST else 32
NUM_WORKERS = 2 if QUICK_TEST else 4            # data-loading workers per GPU process (one BLAS thread each)
PRECISION = "16-mixed"
SNR_LO, SNR_HI = 5.0, 15.0                      # white-noise level (dB) drawn uniformly for every sample
TRAIN_REAL = ["185", "75sub", "60sub"]          # real layouts that may appear in training (remove "60sub" to hold the 64-net-matched layout out)
N_TEST_EVAL = 40 if QUICK_TEST else 500         # test sources used per (layout set, noise level)
EVAL_SNRS = [10] if QUICK_TEST else [10, 5, 15, 0, 20]
PATIENCE = 20                                   # early stopping (as in the 185-electrode runs)
''')
code('''
import os, sys, json, glob, time, shutil, subprocess, platform
from pathlib import Path

os.environ["ESI_PIPELINE"] = "185"          # the SEREEGA generator needs a leadfield; the sources do not depend on it (the EEG files are deleted)

WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else WORK
REPO_DIR = WORK / "185_head-training"
DATA_ROOT = TEMP / "data_token"
RESULTS = WORK / "results_token"
LOGS = RESULTS / "logs"
for d in (RESULTS, LOGS):
    d.mkdir(parents=True, exist_ok=True)
TRAIN_NAME, TEST_NAME = f"train_{N_TRAIN}", f"test_{N_TEST}"
STORE_TRAIN, STORE_TEST = TEMP / "train_store.npz", TEMP / "test_store.npz"
T_START, STEP_TIMES = time.time(), {}

def run(cmd, log_name, env=None, cwd=None):
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    e = dict(os.environ, PYTHONUNBUFFERED="1", **(env or {}))
    t0 = time.time()
    with open(LOGS / log_name, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\\n")
        p = subprocess.Popen(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); log.write(line)
        p.wait()
    STEP_TIMES[log_name] = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}); see {LOGS / log_name}")
''')
md("## 1. Check the GPUs, get the code")
code('''
import torch
n_gpus = torch.cuda.device_count()
print("CUDA:", torch.cuda.is_available(), "| GPUs:", n_gpus, [torch.cuda.get_device_name(i) for i in range(n_gpus)])
if n_gpus == 0:
    raise RuntimeError("No GPU: set Accelerator -> GPU T4 x2 in the Settings panel and restart.")

if not REPO_DIR.is_dir():
    subprocess.run(["git", "clone", "-q", "--branch", BRANCH, REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "-q", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "reset", "-q", "--hard", f"origin/{BRANCH}"], check=True)
COMMIT = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()
print("repo", REPO_DIR, "| commit", COMMIT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytorch-lightning", "mne", "colorednoise", "scikit-image"], check=True)
for f in ["anatomy/pool_256.npz", "anatomy/pool_testnets.npz", "anatomy/leadfield_185_20k.mat", "model_training/electrode_token/train_token.py", "kaggle_185/generate_data_185.py"]:
    assert (REPO_DIR / f).is_file(), f"missing in the repository: {f}"
run([sys.executable, REPO_DIR / "kaggle_185" / "check_config_185.py"], "config_check.log", cwd=REPO_DIR)
(RESULTS / "run_manifest.json").write_text(json.dumps(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), git_commit=COMMIT, python=platform.python_version(), torch=torch.__version__, gpus=[torch.cuda.get_device_name(i) for i in range(n_gpus)],
    settings=dict(N_TRAIN=N_TRAIN, N_TEST=N_TEST, N_VAL=N_VAL, N_EPOCHS=N_EPOCHS, BATCH_PER_GPU=BATCH_PER_GPU, NUM_WORKERS=NUM_WORKERS, PRECISION=PRECISION, SNR=[SNR_LO, SNR_HI], TRAIN_REAL=TRAIN_REAL)), indent=2))
''')
md("## 2. Generate the SEREEGA sources, keep only the source activity, delete the EEG files")
code('''
run([sys.executable, REPO_DIR / "kaggle_185" / "generate_data_185.py", "--root", DATA_ROOT, "--logs_dir", LOGS, "--n_train", N_TRAIN, "--n_test", N_TEST,
     "--train_name", TRAIN_NAME, "--test_name", TEST_NAME, "--seed_train", SEED_TRAIN, "--seed_test", SEED_TEST], "data_generation.log", cwd=REPO_DIR)
SIMU = DATA_ROOT / "simulation" / "fsaverage" / "constrained" / "standard_1020" / "fsav_994" / "simu"
MT = REPO_DIR / "model_training"
# the loader tests need the generated files: run them on the first 40 samples before they are deleted
run([sys.executable, "-m", "electrode_token.test_loader", DATA_ROOT, TRAIN_NAME, 40], "loader_tests.log", cwd=MT, env=dict(PYTHONPATH=str(MT)))
run([sys.executable, "-m", "electrode_token.sources", SIMU / TRAIN_NAME, N_TRAIN, STORE_TRAIN], "compact_train.log", cwd=MT, env=dict(PYTHONPATH=str(MT)))
run([sys.executable, "-m", "electrode_token.sources", SIMU / TEST_NAME, N_TEST, STORE_TEST], "compact_test.log", cwd=MT, env=dict(PYTHONPATH=str(MT)))
for p in (STORE_TRAIN, STORE_TEST):
    print(p.name, f"{p.stat().st_size / 2**20:.0f} MB")
shutil.copy(DATA_ROOT / "data_manifest.json", RESULTS / "data_manifest.json") if (DATA_ROOT / "data_manifest.json").exists() else None
shutil.rmtree(DATA_ROOT)                                                 # the EEG files are not needed any more
print("generated SEREEGA files deleted; free disk (GB):", round(shutil.disk_usage(str(TEMP)).free / 2**30, 1))
''')
md("## 3. Train on random layouts (a new layout and noise level every time a source is used)")
code('''
train_cmd = [sys.executable, "-m", "electrode_token.train_token", "--store_train", STORE_TRAIN, "--out", RESULTS / "training", "--n_val", N_VAL, "--epochs", N_EPOCHS,
             "--bs", BATCH_PER_GPU, "--workers", NUM_WORKERS, "--precision", PRECISION, "--snr_lo", SNR_LO, "--snr_hi", SNR_HI, "--patience", PATIENCE, "--train_real", *TRAIN_REAL]
run(train_cmd, "training.log", cwd=MT, env=dict(PYTHONPATH=str(MT)))
print(f"training time: {STEP_TIMES['training.log'] / 60:.1f} min")
''')
code('''
import pandas as pd, glob
m = pd.read_csv(sorted(glob.glob(str(RESULTS / "training" / "logs" / "version_*" / "metrics.csv")))[-1])
ep = m.groupby("epoch").first().reset_index()
ep.to_csv(RESULTS / "training" / "training_epochs.csv", index=False)
print("epochs:", len(ep), "| median epoch time (s):", ep.epoch_time_s.median() if "epoch_time_s" in ep else "n/a")
display(ep.tail(5))
print(json.load(open(RESULTS / "training" / "run_summary.json")))
''')
md("## 4. Test on the held-out layouts")
code('''
BEST = RESULTS / "training" / "models" / "best_val_model.pt"
run([sys.executable, "-m", "electrode_token.evaluate_sim", "--ckpt", BEST, "--store", STORE_TEST, "--out", RESULTS / "test", "--n", N_TEST_EVAL, "--snrs", *EVAL_SNRS, "--workers", 2, "--batch", 32, "--all_gpus"], "test_eval.log", cwd=MT, env=dict(PYTHONPATH=str(MT)))
df = pd.read_csv(RESULTS / "test" / "sim_eval_heldout_layouts.csv")
METRICS = [("loc_error_mm", "localisation error (mm), team definition (eval.py)"), ("time_error_ms", "time error (ms)"), ("nmse", "nMSE"), ("auc", "AUC"), ("psnr_db", "PSNR (dB)"),
           ("le_peak_mm", "peak localisation error (mm): region with the largest amplitude"), ("le_nearest_mm", "error to the nearest active region (mm)"), ("peak_hit", "peak hit rate"), ("cos_sim", "cosine similarity")]
for col, title in METRICS:
    if col in df:
        print("\\n" + title); display(df.pivot(index="layout_set", columns="snr_db", values=col).round(3 if col in ("nmse", "auc", "peak_hit", "cos_sim") else 1))
''')
md("## 5. Figures")
code('''
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIGS = RESULTS / "figures"; FIGS.mkdir(exist_ok=True)
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(ep.epoch, ep.train_loss, label="train"); ax[0].plot(ep.epoch, ep.validation_loss, label="validation"); ax[0].set_title("cosine loss"); ax[0].legend()
ax[1].plot(ep.epoch, ep.val_le_peak_mm); ax[1].set_title("validation: peak localisation error (mm)")
if "epoch_time_s" in ep: ax[2].plot(ep.epoch, ep.epoch_time_s); ax[2].set_title("epoch time (s)")
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIGS / "training_curves.png", dpi=130); plt.show()
d10 = df[df.snr_db == df.snr_db.iloc[0]].sort_values("electrodes")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].barh(d10.layout_set, d10.le_peak_mm, color="#555"); ax[0].set_xlabel(f"peak localisation error (mm), {d10.snr_db.iloc[0]:g} dB"); ax[0].invert_yaxis()
for s, g in df.groupby("layout_set"): ax[1].plot(g.snr_db, g.le_peak_mm, marker="o", label=s)
ax[1].set_xlabel("noise level (dB)"); ax[1].set_ylabel("peak localisation error (mm)"); ax[1].legend(fontsize=6, ncol=2); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIGS / "heldout_layouts.png", dpi=130); plt.show()
''')
md("## 6. Zip the results (download this file)")
code('''
for f in ("last.ckpt", "best.ckpt"):
    p = RESULTS / "training" / "models" / f
    if p.exists(): p.unlink()                         # the state dict best_val_model.pt is enough for testing
STEP = {k: round(v, 1) for k, v in STEP_TIMES.items()}
man = json.load(open(RESULTS / "run_manifest.json")); man["timings_s"] = STEP | {"total_s": round(time.time() - T_START, 1)}
(RESULTS / "run_manifest.json").write_text(json.dumps(man, indent=2))
ZIP = WORK / "results_token"
shutil.make_archive(str(ZIP), "zip", RESULTS)
print("zip:", ZIP.with_suffix(".zip"), f"{ZIP.with_suffix('.zip').stat().st_size / 2**20:.0f} MB", "| total time (min):", round((time.time() - T_START) / 60, 1))
''')
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = HERE / "ViTESI_electrode_token_pipeline_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf8"); print("written", out)
import ast
for i, c in enumerate(cells):
    if c["cell_type"] == "code": ast.parse("".join(c["source"]))
print("all code cells compile")
