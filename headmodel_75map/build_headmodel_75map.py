"""Build the leadfield of the MAPPED 75-electrode subset of the 257-sensor EGI HydroCel net (fsaverage head model, MNE 'GSN-HydroCel-257' positions).

    python -I headmodel_75map/build_headmodel_75map.py [--mapping nearest|report_v5]

Mapping (headmodel_75map/mapping_75map_*.csv; from mapping_75_256_fsaverage/): every electrode of the original 75-electrode 10-10 montage -> one sensor of the 257 net,
  nearest : nearest sensor by arc length on the fsaverage scalp with the rules of the EGI note (midline electrodes -> midline sensors; Cz = vertex sensor E257)   [default]
  report_v5 : sensors of the EGI note table for 70 electrodes + nearest for the others (Mapping_75_to_256_electrodes_fsaverage_v5.docx)
Sensor positions: MNE standard montage 'GSN-HydroCel-257' (the vertex sensor is called 'Cz' there and is renamed E257 here).
Head model = headmodel_185/headmodel_185.py (imported, unchanged): fsaverage ico5 pial source space (20484 vertices), 3-layer BEM (ico 4, 0.33/0.004125/0.33 S/m), fsaverage-trans.fif,
constrained orientation, region leadfield = sum of the region's vertices, average reference over the 75.  Channel order = the order of the original 75-electrode montage (anatomy/electrode_75.mat).
Writes (new files only):
    anatomy/leadfield_75map_20k.mat        fwd, G (average-referenced over the 75), fwd_raw, ch_names, ten_ten
    anatomy/electrode_75map.mat            eloc75map: labels (sensor name), ten_ten, X, Y, Z (mm, MNE head frame)
    anatomy/leadfield_75map_20k_free.npz   lfd_free (75 x 61452, float32): free-orientation vertex leadfield + ori (20484 x 3 source normals of the same forward), for the sLORETA of TH-DeepSIF (sloreta_th.py)
    headmodel_75map/outputs/               build_metadata.json, checks.json
"""
from __future__ import annotations

import argparse, json, sys, time

sys.modules.setdefault("sklearn", None)      # a broken scikit-learn / numpy pair must not stop MNE: its nearest-neighbour search falls back to scipy (same result)
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "headmodel_185"))
import headmodel_185 as H  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--mapping", default="nearest", choices=["nearest", "report_v5"]); a = ap.parse_args()
out = HERE / "outputs"; out.mkdir(exist_ok=True)
t0 = time.time()
mp = pd.read_csv(HERE / f"mapping_75map_{a.mapping}.csv")
orig = [str(x["labels"]) for x in loadmat(str(REPO / "anatomy" / "electrode_75.mat"), simplify_cells=True)["eloc75"]]
assert list(mp.electrode_10_10) == orig and len(mp) == 75 and mp.sensor.nunique() == 75, "mapping must follow the original 75-electrode order with 75 different sensors"
names = list(mp.sensor); ten = list(mp.electrode_10_10)

mont = mne.channels.make_standard_montage("GSN-HydroCel-257")
mont.rename_channels({"Cz": "E257"}) if "E257" not in mont.ch_names else None
assert all(n in mont.ch_names for n in names), [n for n in names if n not in mont.ch_names]
info = mne.create_info(names, 1000.0, ch_types=["eeg"] * 75); info.set_montage(mont, on_missing="raise")
pos_mm = np.array([c["loc"][:3] for c in info["chs"]]) * 1000.0

src, bem, trans = H.make_bem_and_src()
print(f"source space {src[0]['nuse']}+{src[1]['nuse']} vertices ({time.time() - t0:.0f}s)", flush=True)
mne.set_log_level("ERROR")
fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True, n_jobs=1, verbose=0)
fwd_c = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=0)
Lv = np.asarray(fwd_c["sol"]["data"], float); assert Lv.shape == (75, 20484) and np.isfinite(Lv).all()
fwd_f = mne.convert_forward_solution(fwd, surf_ori=False, force_fixed=False, verbose=0)
Lf = np.asarray(fwd_f["sol"]["data"], float); assert Lf.shape == (75, 3 * 20484)
rm = H.region_mapping(REPO); raw = H.sum_by_region(Lv, rm); avg = H.average_reference_matrix(75) @ raw
assert np.abs(avg.mean(0)).max() < 1e-9 * np.abs(avg).max() + 1e-9

# checks: free leadfield projected on the cortex normals = constrained leadfield (normals of the source space / fs_cortex_20k.mat)
nn = np.vstack([s["nn"][s["vertno"]] for s in fwd_c["src"]])
proj = np.einsum("ncj,cj->nc", Lf.reshape(75, 20484, 3), nn)
cortex = loadmat(str(REPO / "anatomy" / "fs_cortex_20k.mat"), simplify_cells=True)
chk = dict(free_projected_on_normals_vs_constrained_max_rel=float(np.abs(proj - Lv).max() / np.abs(Lv).max()),
           normals_vs_fs_cortex_20k_ori_max_abs=float(np.abs(nn - np.asarray(cortex["ori"], float)).max()),
           source_positions_vs_fs_cortex_20k_max_mm=float(np.abs(np.vstack([s["rr"][s["vertno"]] for s in fwd_c["src"]]) * 1000 - np.asarray(cortex["pos"], float) * (1 if np.abs(cortex["pos"]).max() > 1.5 else 1000)).max()),
           average_reference_col_mean_rel=float(np.abs(avg.mean(0)).max() / np.abs(avg).max()),
           rank=int((np.linalg.svd(avg, compute_uv=False) > np.linalg.svd(avg, compute_uv=False)[0] * 1e-9).sum()))
# same rows as the 256-net leadfield already in the project (sensors E1..E256 identical montage positions) -> consistency
L256 = loadmat(str(REPO / "anatomy" / "leadfield_256_20k.mat"))["fwd_raw"]
idx = [int(n[1:]) - 1 for n in names if n != "E257"]; rows = [k for k, n in enumerate(names) if n != "E257"]
chk["raw_rows_vs_existing_256_leadfield_max_rel"] = float(np.abs(raw[rows] - L256[idx]).max() / np.abs(L256[idx]).max())
print(json.dumps(chk, indent=1), flush=True)

savemat(REPO / "anatomy" / "leadfield_75map_20k.mat", dict(fwd=avg, G=avg, fwd_raw=raw, ch_names=np.array(names, dtype=object), ten_ten=np.array(ten, dtype=object), conductivity=np.array(H.CONDUCTIVITY),
        note=f"75 sensors of the 257-sensor HydroCel net chosen by the mapping '{a.mapping}'; fwd/G average-referenced over the 75; fwd_raw as returned by MNE. V/(A*m). Region = sum over the region's vertices."))
eloc = [dict(labels=n, ten_ten=t, X=float(p[0]), Y=float(p[1]), Z=float(p[2])) for n, t, p in zip(names, ten, pos_mm)]
savemat(REPO / "anatomy" / "electrode_75map.mat", dict(eloc75map=np.array(eloc, dtype=object)))
np.savez_compressed(REPO / "anatomy" / "leadfield_75map_20k_free.npz", lfd_free=Lf.astype(np.float32), ori=nn.astype(np.float32))      # ori: source normals of the SAME MNE forward (the free columns are in this frame); fs_cortex_20k.mat is a slightly different mesh (vertices ~1 mm off, other normals)
meta = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1), mne=mne.__version__, montage="GSN-HydroCel-257", mapping=a.mapping, sensors=names, ten_ten=ten,
            source_space=f"{H.SUBJECT} {H.SRC_SPACING} {H.SRC_SURFACE}", n_vertices=20484, n_regions=994, bem_ico=H.BEM_ICO, conductivity=H.CONDUCTIVITY, checks=chk)
(out / "build_metadata.json").write_text(json.dumps(meta, indent=2)); print("done", round(time.time() - t0), "s")
