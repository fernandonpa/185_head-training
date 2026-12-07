"""Build the leadfield (60 x 994) of the 60 electrodes selected from the ccepcoreg 185 to reproduce the standard 64-electrode net (see select_electrodes_60sub.py).

    python -I headmodel_60sub/build_headmodel_60sub.py

Same recipe as headmodel_185 (fsaverage ico5 pial, 3-layer BEM 0.33/0.004125/0.33 S/m, constrained orientation, region = sum of its vertices); the electrodes are the
selected GSN-HydroCel-256 template positions, in the order of the standard 64 net (E-numbers ascending, E61-E64 dropped).
Writes: anatomy/leadfield_60sub_20k.mat (fwd, G = average-referenced over the 60 channels; fwd_raw), headmodel_60sub/outputs/build_metadata_60sub.json,
        outputs/sanity_checks_60sub.json and figures/fig_single_source_topographies_60sub.png.   (anatomy/electrode_60sub.mat is written by select_electrodes_60sub.py.)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
from scipy.io import loadmat, savemat  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "headmodel_185"))
import headmodel_185 as H  # noqa: E402

mne.set_log_level("ERROR")
out = HERE / "outputs"
(out / "figures").mkdir(parents=True, exist_ok=True)
t0 = time.time()

e60 = loadmat(str(REPO / "anatomy" / "electrode_60sub.mat"), simplify_cells=True)["eloc60sub"]
names = [str(e["labels"]) for e in e60]
orig = [str(e["original_label"]) for e in e60]   # E-number of the standard 64 net each selected electrode stands for
idx185 = np.array([int(e["idx185"]) for e in e60])
assert len(names) == 60 and len(set(names)) == 60
info = H.make_info(names, "GSN-HydroCel-256")
assert info.ch_names == names
src, bem, trans = H.make_bem_and_src()
Lv = H.vertex_leadfield(info, src, bem, trans)
assert Lv.shape == (60, 20484) and np.isfinite(Lv).all()
rm = H.region_mapping(REPO)
raw = H.sum_by_region(Lv, rm)
avg = H.average_reference_matrix(60) @ raw
savemat(REPO / "anatomy" / "leadfield_60sub_20k.mat", dict(
    fwd=avg, G=avg, fwd_raw=raw, ch_names=np.array(names, dtype=object), original_labels=np.array(orig, dtype=object), conductivity=np.array(H.CONDUCTIVITY),
    note="fwd/G: average-referenced over the 60 channels; fwd_raw: as returned by MNE. Units V/(A*m). Region = sum over the region's vertices. Rows follow the order of the standard 64-electrode net (E61-E64 dropped)."))

# ---- checks -------------------------------------------------------------------------------------------------------------------------------
chk = {}
chk["shape"] = list(avg.shape)
chk["avg_ref_max_column_mean"] = float(np.abs(avg.mean(axis=0)).max())
chk["numerical_rank"] = int((np.linalg.svd(avg, compute_uv=False) > 1e-10 * np.linalg.svd(avg, compute_uv=False)[0]).sum())
cache185 = REPO / "headmodel_185" / "outputs" / "vertex_leadfield_185ch.npy"
if cache185.exists():                       # the forward of an electrode does not depend on the other electrodes: rows of the 185 forward must be identical
    L185 = np.load(cache185).astype(float)[idx185]
    chk["max_rel_diff_vs_rows_of_185_forward"] = float(np.abs(Lv - L185).max() / np.abs(Lv).max())
fs_dir, _ = H.fsaverage_dirs()
tr = mne.read_trans(str(fs_dir / "bem" / "fsaverage-trans.fif"))
pos_head = np.array([c["loc"][:3] for c in info["chs"]])
scalp = [s for s in mne.read_bem_surfaces(str(fs_dir / "bem" / "fsaverage-5120-5120-5120-bem.fif")) if s["id"] == 4][0]
from scipy.spatial import cKDTree  # noqa: E402

d, _ = cKDTree(scalp["rr"]).query(mne.transforms.apply_trans(tr, pos_head))
chk["electrode_to_scalp_vertex_mm"] = dict(median=float(np.median(d) * 1e3), max=float(d.max() * 1e3))
(out / "sanity_checks_60sub.json").write_text(json.dumps(chk, indent=2))
(out / "build_metadata_60sub.json").write_text(json.dumps(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1), mne=mne.__version__, n_electrodes=60,
                                                              conductivity=H.CONDUCTIVITY, leadfield_shape=list(avg.shape), abs_median_raw=float(np.median(np.abs(raw))),
                                                              electrodes=names, original_labels=orig), indent=2))
fig, axs = plt.subplots(1, 4, figsize=(16, 4))
for ax, r in zip(axs, [644, 243, 405, 640]):
    mne.viz.plot_topomap(avg[:, r], info, axes=ax, show=False, sphere=None, cmap="RdBu_r"); ax.set_title(f"region {r}: single source")
fig.tight_layout(); fig.savefig(out / "figures" / "fig73_single_source_topographies_60sub.png", dpi=130)
print(json.dumps(chk, indent=2))
