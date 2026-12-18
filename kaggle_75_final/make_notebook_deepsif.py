"""Builds ViTESI-architecture notebook for DeepSIF: DeepSIF_75_broadband_newmetrics_kaggle.ipynb, derived from the FINAL ViT-ESI notebook ViTESI_75_broadband_newmetrics_kaggle.ipynb
(same data generation, same training noise, same evaluation: whole window, Otsu symmetric error, AUC, AUPRC, Wasserstein-1 and skill, peak distance, energy fraction, precision, recall,
test set and TH-DeepSIF trials).  Only the model changes: the team's DeepSIF (MLP spatial filter + 3-layer LSTM) trained with main_train.py -model DEEPSIF.
python -P make_notebook_deepsif.py   (after make_notebook_orig_newmetrics.py)"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = json.load(open(HERE / "ViTESI_75_broadband_newmetrics_kaggle.ipynb", encoding="utf8"))
C = nb["cells"]
src = lambda c: "".join(c["source"])
def put(c, t): c["source"] = t.splitlines(True)
def sub(i, a, b, n=1):
    t = src(C[i]); assert t.count(a) == n, (i, a[:70], t.count(a)); put(C[i], t.replace(a, b))

INTRO = """
# DeepSIF, **75 electrodes (the original DeepSIF / TH-DeepSIF set)**, broadband sources (1 ... `BB_HIGH_HZ` Hz, default 300), random training SNR 5-15 dB -- generate -> train -> test -> validate on the TH-DeepSIF data (final evaluation metrics)

Trains the **DeepSIF** baseline (Sun et al., PNAS 2022; the team's `models/deepsif.py`: MLP spatial filter + 3-layer LSTM, `temporal_input_size` 500, 22 M parameters, Adam lr 1e-3, cosine loss) on **exactly the data of the final ViT-ESI notebook** (`ViTESI_75_broadband_newmetrics_kaggle.ipynb`) and evaluates it with **exactly the same code and metrics**, so the two models can be compared directly. Everything except the model is identical: same generator and band (`BB_HIGH_HZ`), 8000 training samples with seed 0 (20 % validation), 2000 test samples with seed 1, training SNR drawn uniformly from 5-15 dB for every sample every time it is loaded, the previous team's original 75-electrode leadfield (`anatomy/leadfield_75_20k.mat`).

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**, **Add Input -> the dataset `praneethanjana/th-deepsif-validation-data`** (only step 5 needs it; if it is missing, step 5 is skipped with a warning). Then **Run All**.

Training setup: global batch 64 (32 per GPU x 2 GPUs), **32-bit precision** (the setup of the previous DeepSIF run; the ViT-ESI uses 16-bit mixed), 100 epochs, weights of the lowest validation loss are tested. Set `PRECISION = "16-mixed"` in the settings cell to use the ViT-ESI's precision instead.

**Evaluation (final metrics).** One map per sample = the **whole time window** (maximum of |J| over the 500 samples, per region), truth = the union of all true patches. Metrics: **Otsu symmetric location error** (as in TH-DeepSIF), **AUC**, **AUPRC**, **Wasserstein-1 distance** (mm) and **Wasserstein skill**, **peak distance**, **energy fraction**, Otsu **precision** and **recall**; median over samples with a 95 % bootstrap interval; DeepSIF and sLORETA. Test: the 2000 test samples at 5, 10 and 15 dB (table by number of patches at 10 dB).
Step 5: the simulated test trials of TH-DeepSIF (2 x 1000 Jansen-Rit trials, single and two sources, SNR 5-20 dB): the scalp EEG is rebuilt like the authors' evaluation loader (leadfield x source activity, per-channel 1/f noise at the trial SNR, average reference, max normalisation, 450 samples at 500 Hz), without band filter and with an 80-200 Hz band-pass; DeepSIF needs 500 samples at 1000 Hz, so the EEG is up-sampled x2 and a 500-sample window centred on the source peak is used. The interictal spike that the authors add to half of their trials is not reproduced (their source bank is not published).

Files in `results_75_bb<BB_HIGH_HZ>_deepsif/` (zipped to `/kaggle/working/results_75_bb<BB_HIGH_HZ>_deepsif.zip`): `training/`, `per_sample/`, `test_per_sample.csv`, `test_summary_by_snr_model.csv`, `test_summary_10dB_by_patches_model.csv`, `thdata_validation/`, `broadband_checks/`, `logs/`, `figures/`, `SUMMARY.md`, `models/best_val_model.pt` (input `(batch, 75, 500)`, channel order `reference/electrode_75.mat`). The generated data go to `/tmp` and are not saved.
Set `QUICK_TEST = True` for a ~5-minute dry run (60 train / 20 test samples, 2 epochs, 20 trials per condition).
"""
put(C[0], INTRO.strip("\n"))
sub(1, '# ============================ settings (the same as the 185-electrode broadband run; only the electrode set differs) ============================', '# ============================ settings (identical to the final ViT-ESI notebook except the training precision; the model is DeepSIF) ============================')
sub(1, 'PRECISION = "16-mixed"', 'PRECISION = "32-true"                       # DeepSIF: full precision as in the previous DeepSIF run (the ViT-ESI notebook uses "16-mixed")')
sub(1, "BATCH_PER_GPU = 4 if QUICK_TEST else 32     # 32 per GPU x 2 GPUs = 64", "BATCH_PER_GPU = 4 if QUICK_TEST else 32     # 32 per GPU x 2 GPUs = 64 (the global batch of the previous DeepSIF run)")
sub(2, 'RUN_NAME = f"75_bb{BB_HIGH_HZ:g}"', 'RUN_NAME = f"75_bb{BB_HIGH_HZ:g}_deepsif"')
sub(12, "## 3. Train ViT-ESI on both GPUs", "## 3. Train DeepSIF on both GPUs")
sub(13, '''    "-model", "VIT", "-to_load"''', '''    "-model", "DEEPSIF", "-to_load"''')
sub(13, '''    "-leadfield_mat", LEADFIELD, "-vit_embed_dim", 256, "-vit_depth", 6, "-vit_heads", 8, "-vit_mlp_dim", 512, "-vit_dropout", 0.1,''', '''    "-deepsif_temporal_input_size", 500, "-leadfield_mat", LEADFIELD,''')
sub(15, "(whole window, final metrics, ViT-ESI and sLORETA)", "(whole window, final metrics, DeepSIF and sLORETA)")
sub(16, 'MODEL = f"ViT-ESI 75 (1-{BB_HIGH_HZ:g} Hz, SNR U({SNR_LO:g},{SNR_HI:g}))"', 'MODEL = f"DeepSIF 75 (1-{BB_HIGH_HZ:g} Hz, SNR U({SNR_LO:g},{SNR_HI:g}))"')
sub(17, '"--model", f"{MODEL}={WEIGHTS}"] for k in range(4)]', '"--arch", "deepsif", "--model", f"{MODEL}={WEIGHTS}"] for k in range(4)]')
sub(19, '"--model", f"{MODEL}={WEIGHTS}"] for g in range(n_gpus)]', '"--arch", "deepsif", "--model", f"{MODEL}={WEIGHTS}"] for g in range(n_gpus)]')
z = src(C[24]); assert 'package_results_185.py", "--results", RESULTS, "--zip", ZIP]' in z
put(C[24], z.replace('"--results", RESULTS, "--zip", ZIP]', '"--results", RESULTS, "--zip", ZIP, "--model", "deepsif", "--no_last_ckpt"]'))
for c in C:
    if c["cell_type"] == "code": c["outputs"] = []; c["execution_count"] = None
left = [i for i, c in enumerate(C) if "VIT_model" in src(c) or '"VIT"' in src(c)]
print("cells still mentioning the ViT model name (should be none):", left)
o = HERE / "DeepSIF_75_broadband_newmetrics_kaggle.ipynb"; json.dump(nb, open(o, "w", encoding="utf8"), indent=1); print("written", o.name, len(C), "cells")
