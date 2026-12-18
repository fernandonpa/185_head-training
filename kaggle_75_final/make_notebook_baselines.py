"""Builds the 1D-CNN and LSTM notebooks (CNN1D_75_broadband_newmetrics_kaggle.ipynb, LSTM_75_broadband_newmetrics_kaggle.ipynb) from the DeepSIF notebook, which comes from the FINAL ViT-ESI notebook:
same data generation, same training noise (uniform 5-15 dB), same evaluation (whole window, final metrics, test set + TH-DeepSIF trials); only the model changes (the team's models/cnn_1d.py and models/lstm.py).
python -P make_notebook_orig_newmetrics.py; python -P make_notebook_deepsif.py; python -P make_notebook_baselines.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = {
    "cnn1d": dict(file="CNN1D_75_broadband_newmetrics_kaggle.ipynb", model="1DCNN", label="1D-CNN", name="1D-CNN",
                  desc="the team's **1D-CNN** (`models/cnn_1d.py`: Conv1d 75 -> 4096 with kernel 5, then a linear layer 4096 -> 994; 5.6 M parameters)", extra='train_cmd += ["-inter_layer", 4096, "-kernel_size", 5]          # the 1D-CNN of the team: 4096 channels, kernel 5\n'),
    "lstm": dict(file="LSTM_75_broadband_newmetrics_kaggle.ipynb", model="LSTM", label="LSTM", name="LSTM",
                 desc="the **LSTM** of Hecker et al. 2022 (`models/lstm.py`: 2 bidirectional layers, hidden size 85, linear layer to 994 regions; 0.45 M parameters; needs 32-bit precision)", extra=""),
}
INTRO = """
# {name}, **75 electrodes (the original DeepSIF / TH-DeepSIF set)**, broadband sources (1 ... `BB_HIGH_HZ` Hz, default 300), random training SNR 5-15 dB -- generate -> train -> test -> validate on the TH-DeepSIF data (final evaluation metrics)

Trains {desc} on **exactly the data of the final ViT-ESI and DeepSIF notebooks** and evaluates it with **exactly the same code and metrics**, so the models can be compared directly. Everything except the model is identical: same generator and band (`BB_HIGH_HZ`), 8000 training samples with seed 0 (20 % validation), 2000 test samples with seed 1, training SNR drawn uniformly from 5-15 dB for every sample every time it is loaded, the previous team's original 75-electrode leadfield (`anatomy/leadfield_75_20k.mat`).

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**, **Add Input -> the dataset `praneethanjana/th-deepsif-validation-data`** (only step 5 needs it; if it is missing, step 5 is skipped with a warning). Then **Run All**.

Training setup: Adam lr 1e-3, cosine loss, 100 epochs, global batch 64 (32 per GPU x 2 GPUs), **32-bit precision**, weights of the lowest validation loss are tested (the training of this model is limited by the CPU data loading, about 6 h on T4 x2).

**Evaluation (final metrics).** One map per sample = the **whole time window** (maximum of |J| over the 500 samples, per region), truth = the union of all true patches. Metrics: **Otsu symmetric location error** (as in TH-DeepSIF), **AUC**, **AUPRC**, **Wasserstein-1 distance** (mm) and **Wasserstein skill**, **peak distance**, **energy fraction**, Otsu **precision** and **recall**; median over samples with a 95 % bootstrap interval; {name} and sLORETA. Test: the 2000 test samples at 5, 10 and 15 dB (table by number of patches at 10 dB).
Step 5: the simulated test trials of TH-DeepSIF (2 x 1000 Jansen-Rit trials, single and two sources, SNR 5-20 dB): the scalp EEG is rebuilt like the authors' evaluation loader (leadfield x source activity, per-channel 1/f noise at the trial SNR, average reference, max normalisation, 450 samples at 500 Hz), without band filter and with an 80-200 Hz band-pass; the models need 500 samples at 1000 Hz, so the EEG is up-sampled x2 and a 500-sample window centred on the source peak is used. The interictal spike that the authors add to half of their trials is not reproduced (their source bank is not published).

Files in `results_75_bb<BB_HIGH_HZ>_{arch}/` (zipped to `/kaggle/working/results_75_bb<BB_HIGH_HZ>_{arch}.zip`): `training/`, `per_sample/`, `test_per_sample.csv`, `test_summary_by_snr_model.csv`, `test_summary_10dB_by_patches_model.csv`, `thdata_validation/`, `broadband_checks/`, `logs/`, `figures/`, `SUMMARY.md`, `models/best_val_model.pt` (input `(batch, 75, 500)`, channel order `reference/electrode_75.mat`). The generated data go to `/tmp` and are not saved.
Set `QUICK_TEST = True` for a ~5-minute dry run (60 train / 20 test samples, 2 epochs, 20 trials per condition).
"""
base = json.load(open(HERE / "DeepSIF_75_broadband_newmetrics_kaggle.ipynb", encoding="utf8"))
for arch, sp in SPEC.items():
    nb = json.loads(json.dumps(base)); C = nb["cells"]
    src = lambda c: "".join(c["source"])
    def put(c, t): c["source"] = t.splitlines(True)
    def sub(i, a, b, n=1):
        t = src(C[i]); assert t.count(a) == n, (arch, i, a[:70], t.count(a)); put(C[i], t.replace(a, b))
    put(C[0], INTRO.format(name=sp["name"], desc=sp["desc"], arch=arch).strip("\n"))
    sub(1, "(identical to the final ViT-ESI notebook except the training precision; the model is DeepSIF)", f"(identical to the final ViT-ESI notebook except the training precision; the model is the {sp['name']})")
    sub(1, 'PRECISION = "32-true"                       # DeepSIF: full precision as in the previous DeepSIF run (the ViT-ESI notebook uses "16-mixed")', 'PRECISION = "32-true"                       # full precision (the LSTM needs it; the ViT-ESI notebook uses "16-mixed")')
    sub(1, "(the global batch of the previous DeepSIF run)", "(the global batch of the DeepSIF run)")
    sub(2, '_deepsif"', f'_{arch}"')
    sub(12, "## 3. Train DeepSIF on both GPUs", f"## 3. Train the {sp['name']} on both GPUs")
    sub(13, '"-model", "DEEPSIF"', f'"-model", "{sp["model"]}"')
    sub(13, '"-deepsif_temporal_input_size", 500, "-leadfield_mat", LEADFIELD,', '"-leadfield_mat", LEADFIELD,')
    sub(13, '"-simu_folder", train_simu_folder, "-n_epochs", N_EPOCHS]\n', '"-simu_folder", train_simu_folder, "-n_epochs", N_EPOCHS]\n' + sp["extra"])
    sub(15, "DeepSIF and sLORETA", f"{sp['name']} and sLORETA")
    sub(16, 'MODEL = f"DeepSIF 75 (', f'MODEL = f"{sp["label"]} 75 (')
    sub(17, '"--arch", "deepsif"', f'"--arch", "{arch}"'); sub(19, '"--arch", "deepsif"', f'"--arch", "{arch}"')
    sub(24, '"--model", "deepsif"', f'"--model", "{arch}"')
    left = [i for i, c in enumerate(C) if "deepsif" in src(c).lower().replace("th-deepsif", "").replace("thdeepsif", "").replace("deepsif_net", "") and i not in (0, 7, 16, 18, 19, 20)]
    print(arch, "cells with remaining 'deepsif' text (check):", [(i, [l.strip()[:90] for l in src(C[i]).splitlines() if 'deepsif' in l.lower() and 'th-deepsif' not in l.lower() and 'thdeepsif' not in l.lower()][:2]) for i in left])
    json.dump(nb, open(HERE / sp["file"], "w", encoding="utf8"), indent=1); print("written", sp["file"])
