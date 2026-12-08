"""Electrode pool for the electrode-token model.

    python -I headmodel_pool/build_pool.py

Writes (new files only):
  anatomy/pool_256.npz        names (256), pos_mm (256, 3; MNE head frame), raw (256, 994; fwd_raw rows of leadfield_256_20k.mat, no re-reference)
  anatomy/pool_testnets.npz   for the nets 32 / 64 / 128 of the EGI HydroCel family: names_<k>, pos_mm_<k>, raw_<k> (rows computed here with the recipe of headmodel_185/;
                              positions = MNE standard montages in the head frame).  Used for TESTING only (positions not in the training pool).
  headmodel_pool/outputs/pool_checks.json
Checks: the 185 / 75sub / 60sub leadfields are row subsets of the pool (raw rows identical), and re-referencing the pool rows over a subset reproduces their average-referenced G.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO / "headmodel_185"))
import headmodel_185 as H  # noqa: E402

out = HERE / "outputs"; out.mkdir(exist_ok=True)
t0 = time.time()
lf = lambda n: loadmat(str(REPO / "anatomy" / n), simplify_cells=True)
b = lf("leadfield_256_20k.mat")
names = [str(x).strip() for x in b["ch_names"]]
raw = np.asarray(b["fwd_raw"], float)
info = H.make_info(names, "GSN-HydroCel-256")
pos = np.array([c["loc"][:3] for c in info["chs"]]) * 1000.0
assert raw.shape == (256, 994) and pos.shape == (256, 3) and np.isfinite(pos).all()
np.savez(REPO / "anatomy" / "pool_256.npz", names=np.array(names), pos_mm=pos, raw=raw.astype(np.float64))

checks = {}
for tag, fn in (("185", "leadfield_185_20k.mat"), ("75sub", "leadfield_75sub_20k.mat"), ("60sub", "leadfield_60sub_20k.mat")):
    a = lf(fn); na = [str(x).strip() for x in a["ch_names"]]; ix = [names.index(n) for n in na]
    G = raw[ix] - raw[ix].mean(axis=0, keepdims=True)
    checks[tag] = dict(n=len(ix), raw_rows_rel_diff=float(np.linalg.norm(np.asarray(a["fwd_raw"]) - raw[ix]) / np.linalg.norm(raw[ix])), rereference_rel_diff=float(np.linalg.norm(G - np.asarray(a["G"])) / np.linalg.norm(a["G"])))
print(json.dumps(checks, indent=1), flush=True)

# unseen nets ---------------------------------------------------------------------------------------
src, bem, trans = H.make_bem_and_src()
rm = H.region_mapping(REPO)
nets = {"32": "GSN-HydroCel-32", "64": "GSN-HydroCel-64_1.0", "128": "GSN-HydroCel-128"}
arrs = {}
for k, mont in nets.items():
    m = mne.channels.make_standard_montage(mont)
    nm = [c for c in m.ch_names if c.startswith("E") and c[1:].isdigit()]
    inf = H.make_info(nm, mont)
    p = np.array([c["loc"][:3] for c in inf["chs"]]) * 1000.0
    L = H.sum_by_region(H.vertex_leadfield(inf, src, bem, trans), rm)
    assert L.shape == (len(nm), 994) and np.isfinite(L).all()
    arrs[f"names_{k}"] = np.array(nm); arrs[f"pos_mm_{k}"] = p; arrs[f"raw_{k}"] = L
    d = np.linalg.norm(p[:, None] - pos[None], axis=2).min(axis=1)                       # distance of each net electrode to the nearest pool electrode
    checks[f"net{k}"] = dict(n=len(nm), nearest_pool_mm=dict(median=float(np.median(d)), p90=float(np.percentile(d, 90)), max=float(d.max())), exact_pool_positions=int((d < 0.5).sum()))
    print(k, checks[f"net{k}"], f"({time.time() - t0:.0f}s)", flush=True)
np.savez(REPO / "anatomy" / "pool_testnets.npz", **arrs)
(out / "pool_checks.json").write_text(json.dumps(checks, indent=2))
print("done", f"{time.time() - t0:.0f}s")
