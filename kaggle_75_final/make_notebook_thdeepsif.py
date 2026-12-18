"""Builds TH-DeepSIF_75_broadband_newmetrics_kaggle.ipynb from the DeepSIF notebook (which comes from the FINAL ViT-ESI notebook): same data generation, same training noise,
same evaluation (whole window, final metrics, test set + TH-DeepSIF trials); only the model changes: the transformer of TH-DeepSIF (Rong et al. 2026) with ITS training recipe
(models/thdeepsif.py, main_train.py -model THDEEPSIF).
python -P make_notebook_orig_newmetrics.py; python -P make_notebook_deepsif.py; python -P make_notebook_thdeepsif.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = json.load(open(HERE / "DeepSIF_75_broadband_newmetrics_kaggle.ipynb", encoding="utf8"))
C = nb["cells"]
src = lambda c: "".join(c["source"])
def put(c, t): c["source"] = t.splitlines(True)
def sub(i, a, b, n=1):
    t = src(C[i]); assert t.count(a) == n, (i, a[:70], t.count(a)); put(C[i], t.replace(a, b))

INTRO = """
# TH-DeepSIF, **75 electrodes (the original DeepSIF / TH-DeepSIF set)**, broadband sources (1 ... `BB_HIGH_HZ` Hz, default 300), random training SNR 5-15 dB -- generate -> train -> test -> validate on the TH-DeepSIF data (final evaluation metrics)

Trains the **TH-DeepSIF** transformer (Rong et al., Brain Communications 2026; `TH-DeepSIF/network.py`, class `EnhancedEEGToBrainRegionTransformer`, copied unchanged into `model_training/models/thdeepsif.py`) on **exactly the data of the final ViT-ESI / DeepSIF / 1D-CNN / LSTM notebooks** (same generator and band `BB_HIGH_HZ`, 8000 training samples with seed 0, 20 % validation with the same split, 2000 test samples with seed 1, training SNR uniform 5-15 dB drawn for every sample every time it is loaded, original 75-electrode leadfield) and evaluates it with **exactly the same code and metrics**, so the models can be compared directly.

**Configuration of the original TH-DeepSIF that is used here** (published model `model_id 44`, README of TH-DeepSIF; `main.py`, `network.py`; everything not listed under "changed" is as in the original):

| item | value |
|---|---|
| network | `EnhancedEEGToBrainRegionTransformer`: Conv1d 75 -> 512 (kernel 3) + residual Conv1d + LayerNorm + ReLU, learnable positional encoding (500 x 512), **6** Transformer-encoder layers (d_model **512**, **8** heads, feed-forward **4096**, dropout **0.3**), linear layer 512 -> 994, dropout on the output (an original quirk, kept); **33.2 M parameters** |
| loss | `MSELoss(reduction='sum')` (the notebook's cosine loss is not used for this model) |
| optimizer | Adam, **lr 3e-4**, weight decay 1e-6 |
| schedule | `CosineAnnealingLR`, stepped once per epoch, `T_max` = number of epochs (50 in the original) |
| epochs | **50** (changeable: `N_EPOCHS`; the original loop actually runs 49) |
| batch size | **32 per GPU** x 2 GPUs = 64 (the original: 64 on one GPU); **4 data-loading workers** per GPU |
| precision, clipping | 32-bit, no gradient clipping |
| band-pass | EEG **high-passed at 80 Hz** (`--highpassed_eeg 80`) and the source targets high-passed at 80 Hz and divided by their maximum (`--is_highpassed 1`), zero-phase Butterworth with 5 poles at 500 Hz (`utils.highpass`). The EEG is filtered inside the model (`forward`), so the same filter is applied in training, in the test and on the TH-DeepSIF data; the cut-off is saved in the weights. `HIGHPASS_HZ = 0` switches the filter off |
| EEG preprocessing | average reference, normalisation by the maximum (done by the loader of the shared pipeline) |
| target normalisation | each sample's sources divided by their maximum (`-scaler max-max`; the other notebooks use the "linear" scaling that goes with their cosine loss) |

**Not reproduced** (they belong to the authors' own HFO data set, which this notebook replaces by the common broadband data set): the interictal-spike addition (`--prob_add_spike 0.5`), the variable-length crops with padding mask (`--variable_length 1`), their pink-noise levels and the 25-sample edge crop of the filtered window. Windows here are the 500 samples of the shared data set.

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**, **Add Input -> the dataset `praneethanjana/th-deepsif-validation-data`** (only step 5 needs it; if it is missing, step 5 is skipped with a warning). Then **Run All**.

**Evaluation (final metrics).** One map per sample = the **whole time window** (maximum of |J| over the time samples, per region), truth = the union of all true patches. Metrics: **Otsu symmetric location error** (as in TH-DeepSIF), **AUC**, **AUPRC**, **Wasserstein-1 distance** (mm) and **Wasserstein skill**, **peak distance**, **energy fraction**, Otsu **precision** and **recall**; median over samples with a 95 % bootstrap interval; TH-DeepSIF and sLORETA (the TH-DeepSIF implementation). Test: the 2000 test samples at 5, 10 and 15 dB (table by number of patches at 10 dB); the model's GFP scaling uses the high-passed EEG it was given.
Step 5: the simulated test trials of TH-DeepSIF (2 x 1000 Jansen-Rit trials, single and two sources, SNR 5-20 dB): the scalp EEG is rebuilt like the authors' evaluation loader (leadfield x source activity, per-channel 1/f noise at the trial SNR, average reference, max normalisation, 450 samples at 500 Hz), without band filter and with an 80-200 Hz band-pass. **TH-DeepSIF takes the 450 samples as they are (500 Hz, any length up to 500 is allowed)**; the 500-sample models of the other notebooks need the up-sampled window instead. In both inputs the model applies its 80 Hz high-pass on top. The interictal spike that the authors add to half of their trials is not reproduced (their source bank is not published).

Files in `results_75_bb<BB_HIGH_HZ>_thdeepsif/` (zipped to `/kaggle/working/results_75_bb<BB_HIGH_HZ>_thdeepsif.zip`): `training/`, `per_sample/`, `test_per_sample.csv`, `test_summary_by_snr_model.csv`, `test_summary_10dB_by_patches_model.csv`, `thdata_validation/`, `broadband_checks/`, `logs/`, `figures/`, `SUMMARY.md`, `models/best_val_model.pt` (input `(batch, 75, 500)`, channel order `reference/electrode_75.mat`). The generated data go to `/tmp` and are not saved. (The recorder's columns called `train_cos_sim` are minus the training loss; for this model that is minus the summed squared error.)
Set `QUICK_TEST = True` for a ~5-minute dry run (60 train / 20 test samples, 2 epochs, 20 trials per condition).
"""
put(C[0], INTRO.strip("\n"))
sub(1, "(identical to the final ViT-ESI notebook except the training precision; the model is DeepSIF)", "(identical to the final ViT-ESI notebook except the model and its training settings: TH-DeepSIF, see the first cell)")
sub(1, "N_EPOCHS = 2 if QUICK_TEST else 100", "N_EPOCHS = 2 if QUICK_TEST else 50           # TH-DeepSIF: 50 epochs (can be changed)")
sub(1, "(the global batch of the previous DeepSIF run)", "(global batch 64; TH-DeepSIF original: 64 on one GPU)")
sub(1, 'PRECISION = "32-true"                       # DeepSIF: full precision as in the previous DeepSIF run (the ViT-ESI notebook uses "16-mixed")', 'PRECISION = "32-true"                       # TH-DeepSIF trains in full precision')
sub(1, "PER_VALID = 0.2\n", '''PER_VALID = 0.2

# ---- TH-DeepSIF model and training recipe (published model_id 44 of TH-DeepSIF; see the first cell)
HIGHPASS_HZ = 80.0                          # EEG and targets high-passed at this frequency (TH-DeepSIF: 80 Hz, for high-frequency oscillations); 0 = no filter
TH_LAYERS, TH_DROPOUT, TH_LR = 6, 0.3, 3e-4 # Transformer-encoder layers, dropout, Adam learning rate (weight decay 1e-6, cosine annealing T_max = N_EPOCHS, MSE-sum loss: fixed in models/thdeepsif.py)
''')
sub(2, 'RUN_NAME = f"75_bb{BB_HIGH_HZ:g}_deepsif"', 'RUN_NAME = f"75_bb{BB_HIGH_HZ:g}_thdeepsif"')
sub(12, "## 3. Train DeepSIF on both GPUs", "## 3. Train TH-DeepSIF on both GPUs")
sub(13, '"-model", "DEEPSIF", "-to_load"', '"-model", "THDEEPSIF", "-to_load"')
sub(13, '"-loss", "cosine", "-scaler", "linear",', '"-loss", "cosine", "-scaler", "max-max",          # -loss is ignored by THDEEPSIF (MSE sum); max-max: the targets are divided by their maximum as in TH-DeepSIF\n    ')
sub(13, '"-deepsif_temporal_input_size", 500, "-leadfield_mat", LEADFIELD,', '"-th_layers", TH_LAYERS, "-th_dropout", TH_DROPOUT, "-th_lr", TH_LR, "-highpass_hz", HIGHPASS_HZ, "-leadfield_mat", LEADFIELD,')
sub(15, "(whole window, final metrics, DeepSIF and sLORETA)", "(whole window, final metrics, TH-DeepSIF and sLORETA)")
sub(16, 'MODEL = f"DeepSIF 75 (1-{BB_HIGH_HZ:g} Hz, SNR U({SNR_LO:g},{SNR_HI:g}))"', 'MODEL = f"TH-DeepSIF 75 (1-{BB_HIGH_HZ:g} Hz, SNR U({SNR_LO:g},{SNR_HI:g}), HP {HIGHPASS_HZ:g} Hz)"')
sub(17, '"--arch", "deepsif"', '"--arch", "thdeepsif"'); sub(19, '"--arch", "deepsif"', '"--arch", "thdeepsif"')
sub(22, 'manifest["weights_tested"] = str(WEIGHTS.name)\n', 'manifest["weights_tested"] = str(WEIGHTS.name)\nmanifest["th_deepsif_config"] = dict(HIGHPASS_HZ=HIGHPASS_HZ, TH_LAYERS=TH_LAYERS, TH_DROPOUT=TH_DROPOUT, TH_LR=TH_LR, weight_decay=1e-6, loss="MSELoss(sum)", scheduler="CosineAnnealingLR(T_max=N_EPOCHS)", scaler="max-max")\n')
z = src(C[24]); assert '"--model", "deepsif", "--no_last_ckpt"]' in z
put(C[24], z.replace('"--model", "deepsif", "--no_last_ckpt"]', '"--model", "thdeepsif", "--no_last_ckpt"]'))
left = [(i, [l.strip()[:100] for l in src(c).splitlines() if "deepsif" in l.lower().replace("th-deepsif", "").replace("thdeepsif", "").replace("deepsif_net", "")][:2]) for i, c in enumerate(C)
        if "deepsif" in src(c).lower().replace("th-deepsif", "").replace("thdeepsif", "").replace("deepsif_net", "") and i not in (7, 16, 18, 19, 20)]
print("cells with remaining 'deepsif' text (check):", left)
for c in C:
    if c["cell_type"] == "code": c["outputs"] = []; c["execution_count"] = None
o = HERE / "TH-DeepSIF_75_broadband_newmetrics_kaggle.ipynb"; json.dump(nb, open(o, "w", encoding="utf8"), indent=1); print("written", o.name, len(C), "cells")
