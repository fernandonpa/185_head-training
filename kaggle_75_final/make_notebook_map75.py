"""Builds ViTESI_75map_broadband_newmetrics_kaggle.ipynb from ViTESI_75_broadband_newmetrics_kaggle.ipynb (run make_notebook_orig_newmetrics.py first so that the embedded files are current).

Only the electrode set differs: the 75 sensors of the 257-sensor EGI HydroCel net selected by the arc-length mapping of the original 75 electrodes (headmodel_75map/), with its own fsaverage leadfield
(anatomy/leadfield_75map_20k.mat, average-referenced over the 75) and its own free-orientation leadfield for the sLORETA of TH-DeepSIF (anatomy/leadfield_75map_20k_free.npz).
Everything else (broadband 1-300 Hz sources, SNR U(5,15) dB, 8000/2000 samples, 100 epochs, ViT 256-6-8-512, test metrics, TH-DeepSIF trials) is unchanged.
python -P make_notebook_map75.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = json.load(open(HERE / "ViTESI_75_broadband_newmetrics_kaggle.ipynb", encoding="utf8"))
src = lambda c: "".join(c["source"])
def put(c, t): c["source"] = t.splitlines(True)
def sub(t, a, b, n=1):
    assert t.count(a) == n, (a[:70], t.count(a)); return t.replace(a, b)
cells = nb["cells"]

t = src(cells[0])
t = sub(t, "# ViT-ESI, **75 electrodes (TH-DeepSIF's original set)**", "# ViT-ESI, **75 electrodes = the mapped subset of the 257-sensor HydroCel net (fsaverage, own leadfield)**")
t = sub(t, "**Only the electrodes change**: the previous team's original 75-electrode configuration (`anatomy/leadfield_75_20k.mat`, `anatomy/electrode_75.mat`; the leadfield is not average-referenced and the EEG is `leadfield @ sources`, as in the team's 75-electrode training, which is also the head model of TH-DeepSIF).",
        "**Only the electrodes change**: every electrode of the original 75-electrode 10-10 montage was mapped to the nearest sensor of the 257-sensor EGI HydroCel net (arc length on the fsaverage scalp, rules of the EGI technical note: midline electrodes -> midline sensors, Cz = the vertex sensor E257; `headmodel_75map/mapping_75map_nearest.csv`). The leadfield was rebuilt for these 75 sensors with the same fsaverage head model as before (MNE `GSN-HydroCel-257` positions, ico5 pial source space, 3-layer BEM 0.33 / 0.004125 / 0.33 S/m, constrained orientation, 994 regions = sum of the region's vertices, **average-referenced over the 75 sensors**): `anatomy/leadfield_75map_20k.mat`, `anatomy/electrode_75map.mat`, and the free-orientation vertex leadfield `anatomy/leadfield_75map_20k_free.npz` for the sLORETA of TH-DeepSIF. The EEG is `leadfield @ sources`. The channel order is the order of the original montage (Fp1, F7, T7, ...), the channel names are the sensor names (E37, E54, E69, ..., Cz = E257).")
t = sub(t, "`models/best_val_model.pt` (input `(batch, 75, 500)`, channel order `reference/electrode_75.mat`)", "`models/best_val_model.pt` (input `(batch, 75, 500)`, channel order `reference/electrode_75map.mat`)")
t = sub(t, "Step 5: the scalp EEG is rebuilt", "Step 5 (here with the leadfield of the mapped sensors; the trials are simulated, so the electrode set does not matter for the sources): the scalp EEG is rebuilt")
t = t.replace("results_75_bb<BB_HIGH_HZ>", "results_75map_bb<BB_HIGH_HZ>")
put(cells[0], t)

t = src(cells[2])
a = t.index('os.environ["ESI_PIPELINE"] = "75"'); b = t.index("\n", a)
t = t[:a] + ('os.environ["ESI_PIPELINE"] = "75map"        # electrode configuration of the shared helper scripts (kaggle_185/config_185.py): the 75 mapped sensors of the 257-sensor net (headmodel_75map/)\n'
             'os.environ["ESI_LF_FILE"] = "leadfield_75map_20k.mat"            # leadfield used by the evaluation scripts (EEG of the TH-DeepSIF trials, sLORETA)\n'
             'os.environ["ESI_LF_FREE"] = "leadfield_75map_20k_free.npz"       # free-orientation vertex leadfield for the sLORETA of TH-DeepSIF') + t[b:]
t = sub(t, 'RUN_NAME = f"75_bb{BB_HIGH_HZ:g}"', 'RUN_NAME = f"75map_bb{BB_HIGH_HZ:g}"')
put(cells[2], t)

t = src(cells[4])
t = sub(t, 'LEADFIELD = REPO_DIR / "anatomy" / "leadfield_75_20k.mat"\nassert LEADFIELD.is_file(), f"missing {LEADFIELD}"',
        'LEADFIELD = REPO_DIR / "anatomy" / "leadfield_75map_20k.mat"\nfor f in ("leadfield_75map_20k.mat", "electrode_75map.mat", "leadfield_75map_20k_free.npz"):\n    assert (REPO_DIR / "anatomy" / f).is_file(), f"missing anatomy/{f}: push the new anatomy files of headmodel_75map/ to the repository"')
put(cells[4], t)

for i, c in enumerate(cells):
    if c["cell_type"] != "code": continue
    t = src(c)
    if 'MODEL = f"ViT-ESI 75 (' in t: t = sub(t, 'MODEL = f"ViT-ESI 75 (', 'MODEL = f"ViT-ESI 75map ('); put(c, t)
    t = src(c)
    if "(75 electrodes, 500 samples at 1000 Hz, before noise)" in t: t = sub(t, "(75 electrodes, 500 samples", "(75 mapped sensors, 500 samples"); put(c, t)

o = HERE / "ViTESI_75map_broadband_newmetrics_kaggle.ipynb"; json.dump(nb, open(o, "w", encoding="utf8"), indent=1); print("written", o.name, len(cells), "cells")
