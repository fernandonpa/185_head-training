"""Builds the *_75map_broadband_newmetrics_kaggle.ipynb notebooks (ViTESI, DeepSIF, CNN1D, LSTM, TH-DeepSIF) from the matching *_75_broadband_newmetrics_kaggle.ipynb.
Run first (in this order, so that the embedded evaluation files are current): make_notebook_orig_newmetrics.py, make_notebook_deepsif.py, make_notebook_baselines.py, make_notebook_thdeepsif.py.

Only the electrode set differs: the 75 sensors of the 257-sensor EGI HydroCel net selected by the arc-length mapping of the original 75 electrodes (headmodel_75map/), with its own fsaverage
leadfield (anatomy/leadfield_75map_20k.mat, average-referenced over the 75) and its own free-orientation leadfield for the sLORETA of TH-DeepSIF (anatomy/leadfield_75map_20k_free.npz).
Everything else (broadband 1-300 Hz sources, SNR U(5,15) dB, 8000/2000 samples, epochs, model settings, test metrics, TH-DeepSIF trials) is unchanged.
python -P make_notebook_map75.py"""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = lambda c: "".join(c["source"])
def put(c, t): c["source"] = t.splitlines(True)
def sub(t, a, b, n=1):
    assert t.count(a) == n, (a[:70], t.count(a)); return t.replace(a, b)

NEW_SET = ("every electrode of the original 75-electrode 10-10 montage was mapped to the nearest sensor of the 257-sensor EGI HydroCel net (arc length on the fsaverage scalp, rules of the EGI technical note: "
           "midline electrodes -> midline sensors, Cz = the vertex sensor E257; `headmodel_75map/mapping_75map_nearest.csv`). The leadfield was rebuilt for these 75 sensors with the same fsaverage head model as before "
           "(MNE `GSN-HydroCel-257` positions, ico5 pial source space, 3-layer BEM 0.33 / 0.004125 / 0.33 S/m, constrained orientation, 994 regions = sum of the region's vertices, **average-referenced over the 75 sensors**): "
           "`anatomy/leadfield_75map_20k.mat`, `anatomy/electrode_75map.mat`, and the free-orientation vertex leadfield `anatomy/leadfield_75map_20k_free.npz` for the sLORETA of TH-DeepSIF. "
           "The EEG is `leadfield @ sources`; channel order = the original montage (Fp1, F7, T7, ...), channel names = sensor names (E37, E54, E69, ..., Cz = E257).")

# (source notebook, output notebook, model label in MODEL = f"<label> 75 (")
JOBS = [("ViTESI_75_broadband_newmetrics_kaggle.ipynb", "ViTESI_75map_broadband_newmetrics_kaggle.ipynb", "ViT-ESI"),
        ("DeepSIF_75_broadband_newmetrics_kaggle.ipynb", "DeepSIF_75map_broadband_newmetrics_kaggle.ipynb", "DeepSIF"),
        ("CNN1D_75_broadband_newmetrics_kaggle.ipynb", "CNN1D_75map_broadband_newmetrics_kaggle.ipynb", "1D-CNN"),
        ("LSTM_75_broadband_newmetrics_kaggle.ipynb", "LSTM_75map_broadband_newmetrics_kaggle.ipynb", "LSTM"),
        ("TH-DeepSIF_75_broadband_newmetrics_kaggle.ipynb", "TH-DeepSIF_75map_broadband_newmetrics_kaggle.ipynb", "TH-DeepSIF")]

def convert(src_name, out_name, label):
    nb = json.load(open(HERE / src_name, encoding="utf8")); cells = nb["cells"]
    # ---- cell 0: title and description
    t = src(cells[0])
    t, n = re.subn(r"\*\*75 electrodes \([^)]*\)\*\*", "**75 electrodes = the mapped subset of the 257-sensor HydroCel net (fsaverage, own leadfield)**", t, count=1); assert n == 1
    if label == "ViT-ESI":
        t = sub(t, "**Only the electrodes change**: the previous team's original 75-electrode configuration (`anatomy/leadfield_75_20k.mat`, `anatomy/electrode_75.mat`; the leadfield is not average-referenced and the EEG is `leadfield @ sources`, as in the team's 75-electrode training, which is also the head model of TH-DeepSIF).",
                "**Only the electrodes change**: " + NEW_SET)
    elif label == "TH-DeepSIF":
        t = sub(t, "original 75-electrode leadfield)", "leadfield of the 75 mapped sensors of the 257-sensor net)")
        t = t.rstrip("\n") + "\n\n**Electrodes:** " + NEW_SET + "\n"
    else:
        t = sub(t, "the previous team's original 75-electrode leadfield (`anatomy/leadfield_75_20k.mat`).", "the leadfield of the 75 mapped sensors of the 257-sensor net.")
        t = t.rstrip("\n") + "\n\n**Electrodes:** " + NEW_SET + "\n"
    t = sub(t, "channel order `reference/electrode_75.mat`", "channel order `reference/electrode_75map.mat`")
    t = t.replace("Step 5: the scalp EEG is rebuilt", "Step 5 (here with the leadfield of the mapped sensors; the trials are simulated, so the electrode set does not change the sources): the scalp EEG is rebuilt")
    t = t.replace("results_75_bb<BB_HIGH_HZ>", "results_75map_bb<BB_HIGH_HZ>")
    put(cells[0], t)
    # ---- cell 2: electrode configuration, run name
    t = src(cells[2])
    a = t.index('os.environ["ESI_PIPELINE"] = "75"'); b = t.index("\n", a)
    t = t[:a] + ('os.environ["ESI_PIPELINE"] = "75map"        # electrode configuration of the shared helper scripts (kaggle_185/config_185.py): the 75 mapped sensors of the 257-sensor net (headmodel_75map/)\n'
                 'os.environ["ESI_LF_FILE"] = "leadfield_75map_20k.mat"            # leadfield used by the evaluation scripts (EEG of the TH-DeepSIF trials, sLORETA)\n'
                 'os.environ["ESI_LF_FREE"] = "leadfield_75map_20k_free.npz"       # free-orientation vertex leadfield for the sLORETA of TH-DeepSIF') + t[b:]
    t, n = re.subn(r'RUN_NAME = f"75_bb', 'RUN_NAME = f"75map_bb', t); assert n == 1
    put(cells[2], t)
    # ---- cell 4: leadfield and required files
    t = src(cells[4])
    t = sub(t, 'LEADFIELD = REPO_DIR / "anatomy" / "leadfield_75_20k.mat"\nassert LEADFIELD.is_file(), f"missing {LEADFIELD}"',
            'LEADFIELD = REPO_DIR / "anatomy" / "leadfield_75map_20k.mat"\nfor f in ("leadfield_75map_20k.mat", "electrode_75map.mat", "leadfield_75map_20k_free.npz"):\n    assert (REPO_DIR / "anatomy" / f).is_file(), f"missing anatomy/{f}: push the new anatomy files of headmodel_75map/ to the repository"')
    put(cells[4], t)
    # ---- model name and figure title
    k = 0
    for c in cells:
        if c["cell_type"] != "code": continue
        t = src(c); t0 = t
        t = t.replace(f'MODEL = f"{label} 75 (', f'MODEL = f"{label} 75map ('); t = t.replace("(75 electrodes, 500 samples", "(75 mapped sensors, 500 samples")
        if t != t0: put(c, t); k += 1
    assert k >= 2, (out_name, k)
    json.dump(nb, open(HERE / out_name, "w", encoding="utf8"), indent=1); print("written", out_name, len(cells), "cells")

for s, o, l in JOBS:
    convert(s, o, l)
