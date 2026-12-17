"""Distances for the evaluation protocol (all in mm), built once and saved to esi_geo.npz.
 D_euc : straight-line distance between the 994 region positions (anatomy/sources_fsav_994.mat).
 D_geo : shortest-path distance along the cortical surface: graph whose nodes are the regions, edges = neighbouring regions (anatomy/fs_cortex_20k_region_mapping.mat 'nbs'), edge length = straight-line distance of the two region
         positions.  The two hemispheres are not connected on the surface; they are linked by each region's 3 nearest regions of the other hemisphere (straight-line length) as a stand-in for the corpus callosum.
         D_geo >= D_euc always (a path cannot be shorter than the straight line).  Used for the Wasserstein distance and the dispersion; the plain peak distance is reported with D_euc.
 step    : mean distance between neighbouring regions (mm) = one region step; tolerance radii are multiples of it.
 spacing : median distance from a region to its nearest neighbouring region (mm) = the resolution of the 994-region source space; the detection tolerance is derived from it.
 area    : share of the 20484 cortical vertices that belong to each region (to turn 'regions inside the truth' into 'share of the cortex').
python esi_geo.py"""
import numpy as np
from pathlib import Path
from scipy.io import loadmat
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import os
REPO = Path(os.environ.get("ESI_REPO", str(Path(__file__).resolve().parents[1])))
P = np.asarray(loadmat(str(REPO / "anatomy/sources_fsav_994.mat"), simplify_cells=True)["positions"], float); P = P * 1e3 if np.abs(P).max() < 1.5 else P
a = loadmat(str(REPO / "anatomy/fs_cortex_20k_region_mapping.mat"), simplify_cells=True); nbs, rm = a["nbs"], a["rm"].astype(int)
Deuc = np.linalg.norm(P[:, None] - P[None], axis=2)
I, J = [], []
for r, n in enumerate(nbs):
    for q in np.atleast_1d(n).astype(int) - 1:
        if 0 <= q < 994 and q != r: I.append(r); J.append(q)
A = coo_matrix((Deuc[I, J], (I, J)), shape=(994, 994)).tocsr(); A = A.maximum(A.T).tolil()
left = P[:, 0] < 0
for r in range(994):                                              # hemispheres: 3 nearest regions of the other side
    other = np.where(left != left[r])[0]
    for q in other[np.argsort(Deuc[r, other])[:3]]: A[r, q] = A[q, r] = Deuc[r, q]
A = A.tocsr(); Dgeo = dijkstra(A, directed=False); assert np.isfinite(Dgeo).all(), "graph not connected"
assert (Dgeo >= Deuc - 1e-6).all()
edges = np.array(A.nonzero()).T; edges = edges[edges[:, 0] < edges[:, 1]]
nn = np.sort(Deuc + np.eye(994) * 1e9, axis=1)[:, 0]; spacing = float(np.median(nn))
area = np.bincount(rm - 1 if rm.min() == 1 else rm, minlength=994).astype(float); area /= area.sum()
dis_team = np.asarray(loadmat(str(REPO / "anatomy/dis_matrix_fs_20k.mat"))["raw_dis_matrix"], float)
np.savez_compressed(Path(__file__).with_name("esi_geo.npz"), Dgeo=Dgeo.astype(np.float32), Deuc=Deuc.astype(np.float32), edges=edges, edge_len=Deuc[edges[:, 0], edges[:, 1]], spacing=spacing, step=float(Deuc[I, J].mean()), area=area, pos=P)
print("regions", 994, "| edges", len(edges), "| spacing (median nearest-neighbour distance) %.2f mm" % spacing, "| neighbour distance mean %.2f max %.2f" % (Deuc[I, J].mean(), Deuc[I, J].max()))
print("D_geo / D_euc: median ratio %.2f, 95th pct %.2f, max D_geo %.1f mm, max D_euc %.1f mm" % (np.median((Dgeo / (Deuc + 1e-9))[Deuc > 0]), np.percentile((Dgeo / (Deuc + 1e-9))[Deuc > 0], 95), Dgeo.max(), Deuc.max()))
print("team DIS vs D_euc: max abs diff %.2f mm, corr %.4f" % (np.abs(dis_team - Deuc).max(), np.corrcoef(dis_team.ravel(), Deuc.ravel())[0, 1]))
print("area share: min %.5f max %.5f" % (area.min(), area.max()))
