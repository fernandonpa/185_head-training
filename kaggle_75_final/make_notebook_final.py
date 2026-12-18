"""Builds ViTESI_75_final_bb250_bell_kaggle.ipynb: a notebook with settings and one call per step; all code is in pipeline.py and the scripts of this folder (cloned from the repository by the notebook)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
code = lambda t: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}
md = lambda t: {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}

INTRO = """
# ViT-ESI, **75 electrodes (the original DeepSIF / TH-DeepSIF set)** -- FINAL data generation: broadband **1-250 Hz** sources, training SNR **N(10, 4.5) dB truncated to 5-15 dB** -- generate -> train -> test (whole window) -> validate on the TH-DeepSIF trials

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**, and **Add Input -> the dataset `praneethanjana/th-deepsif-validation-data`** (only the validation step needs it; if it is missing that step is skipped with a warning). Then **Run All**.
All code is in the repository (`kaggle_75_final/`: `pipeline.py` and the scripts it calls); this notebook only sets the parameters and calls one function per step.

Same recipe as the previous broadband runs (`kaggle_75_broadband/`): SEREEGA sources with 1-4 patches, **8000 generated samples with seed 0** (80 % training / 20 % validation), **2000 test samples with seed 1**, ViT 256-6-8-512 dropout 0.1, Adam lr 1e-3, cosine loss, linear scaler,
32 samples per GPU x 2 GPUs, 16-bit mixed precision, 100 epochs, weights of the lowest validation loss; the previous team's original 75-electrode leadfield. Changes: source band upper limit **250 Hz** (was 300 Hz), training SNR **N(10, 4.5) truncated to 5-15 dB by redrawing** (was U(5, 15)).

**Evaluation.** One map per sample = the **whole time window** (W6a: maximum of |J| over all 500 samples, per region), truth = the union of all true patches. Metrics: **Otsu symmetric location error** (TH-DeepSIF), **Otsu precision and recall**, **AUC**, **AUPRC**, **Wasserstein-1 distance** (mm) and **Wasserstein skill**, **peak distance** (0 inside the truth), **energy fraction**; median with 95 % bootstrap interval; sLORETA as reference.
Test: the 2000 test samples at 5, 10, 15 dB (table by number of patches at 10 dB). Validation: the simulated trials of TH-DeepSIF (single and two sources, SNR 5-20 dB, 1000 trials each), without band filter and with an 80-200 Hz band-pass, same whole-window evaluation.

Outputs in `results_75_final/` (zipped to `/kaggle/working/results_75_final.zip`): `models/best_val_model.pt`, `training/`, `test_*.csv`, `thdata_validation/`, `broadband_checks/`, `logs/`, `figures/`, `SUMMARY.md`, `run_manifest.json`. The generated data go to `/tmp` and are not saved.
`QUICK_TEST = True` is a ~5-minute dry run (60 train / 20 test samples, 2 epochs, 20 trials per condition).
"""
SETTINGS = '''
REPO_URL = "https://github.com/fernandonpa/185_head-training.git"
BRANCH = "main"

SETTINGS = dict(
    QUICK_TEST=False,                              # True: tiny dry run of the whole pipeline
    N_TRAIN=8000, N_TEST=2000,                     # 8000 training samples (seed 0; 20 % of them are the validation set), 2000 test samples (seed 1)
    SEED_TRAIN=0, SEED_TEST=1,
    N_EPOCHS=100, BATCH_PER_GPU=32, NUM_WORKERS=4, PRECISION="16-mixed", PER_VALID=0.2,
    BB_RATIO=1.0, BB_LOW_HZ=1.0, BB_HIGH_HZ=250.0, BB_ORDER=4,        # broadband sources 1-250 Hz
    SNR_LO=5.0, SNR_HI=15.0, SNR_DIST="normal,10,4.5",                 # training SNR: normal(10, 4.5) dB truncated to [5, 15]; 'uniform' = the previous U(5, 15)
    EEG_SNR_ARG=10,                                                    # required by main_train.py, ignored (replaced by the random draw)
    EVAL_SNRS=[5, 10, 15],                                             # test SNRs (dB)
    THDATA_N_PER_COND=1000, BAND_HZ=(80, 200),                         # TH-DeepSIF validation: trials per condition, band-pass of the second input version (Hz)
    N_EVAL_SHARDS=4,                                                   # evaluation processes (2 per GPU)
    RUN_NAME="75_final",                                               # names of the results folder / zip
)
'''
CLONE = '''
import subprocess, sys
from pathlib import Path
REPO_DIR = Path("/kaggle/working/185_head-training")
if not REPO_DIR.is_dir():
    subprocess.run(["git", "clone", "-q", "--branch", BRANCH, REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "-q", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "reset", "-q", "--hard", f"origin/{BRANCH}"], check=True)
sys.path.insert(0, str(REPO_DIR / "kaggle_75_final"))
import pipeline as P
P.setup(REPO_DIR, **SETTINGS)
'''
def build(intro, settings, fname):
  cells = [md(intro), code(settings), md("## 1. Get the code, check the GPUs and the environment"), code(CLONE), code("P.check_environment()\nP.config_check()"),
           md("## 2. Generate the broadband data (1-250 Hz) and check it (stops if a check fails)"), code("P.generate_data()"), code("P.verify_data()"),
           md("## 3. Train ViT-ESI on both GPUs (training SNR N(10, 4.5) dB truncated to 5-15 dB)"), code("P.train()"),
           md("## 4. Test at 5, 10 and 15 dB: whole time window, all metrics (ViT-ESI and sLORETA)"), code("P.evaluate_test()"),
           md("## 5. Validation on the TH-DeepSIF simulated trials: the same whole-window evaluation"), code("P.validate_thdata()"),
           md("## 6. Figures, summary and zip (download the zip)"), code("P.figures_and_summary()\nP.package()")]
  nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
  out = HERE / fname; json.dump(nb, open(out, "w", encoding="utf8"), indent=1); print("written", out.name, len(cells), "cells")


build(INTRO, SETTINGS, "ViTESI_75_final_bb250_bell_kaggle.ipynb")                                   # training SNR N(10, 4.5) truncated to 5-15 dB
INTRO_U = (INTRO.replace("training SNR **N(10, 4.5) dB truncated to 5-15 dB**", "training SNR **uniform 5-15 dB (the previous broadband noise method)**")
           .replace("Changes: source band upper limit **250 Hz** (was 300 Hz), training SNR **N(10, 4.5) truncated to 5-15 dB by redrawing** (was U(5, 15)).",
                    "Only change: source band upper limit **250 Hz** (was 300 Hz). The training SNR is the previous broadband method: for every sample, every time it is loaded, one SNR drawn **uniformly from 5-15 dB**."))
assert INTRO_U != INTRO and "uniform 5-15" in INTRO_U and "Only change" in INTRO_U
SETTINGS_U = SETTINGS.replace('SNR_DIST="normal,10,4.5",                 # training SNR: normal(10, 4.5) dB truncated to [5, 15]; \'uniform\' = the previous U(5, 15)', 'SNR_DIST="uniform",                        # training SNR: uniform in [5, 15] dB (the previous broadband method); \'normal,10,4.5\' = bell-shaped')
SETTINGS_U = SETTINGS_U.replace('RUN_NAME="75_final",', 'RUN_NAME="75_final_uniform",')
assert 'SNR_DIST="uniform"' in SETTINGS_U and "75_final_uniform" in SETTINGS_U
build(INTRO_U, SETTINGS_U, "ViTESI_75_final_bb250_uniform_kaggle.ipynb")                            # training SNR uniform 5-15 dB

# uniform variant: fix the remaining mentions in the markdown cells (results folder, step heading)
_f = HERE / "ViTESI_75_final_bb250_uniform_kaggle.ipynb"; _nb = json.load(open(_f, encoding="utf8"))
for _c in _nb["cells"]:
    if _c["cell_type"] == "markdown":
        _t = "".join(_c["source"]).replace("results_75_final", "results_75_final_uniform").replace("(training SNR N(10, 4.5) dB truncated to 5-15 dB)", "(training SNR uniform 5-15 dB)")
        _c["source"] = _t.splitlines(True)
json.dump(_nb, open(_f, "w", encoding="utf8"), indent=1)
assert "N(10, 4.5)" not in "".join("".join(c["source"]) for c in _nb["cells"] if c["cell_type"] == "markdown"), "bell text left in the uniform notebook"
