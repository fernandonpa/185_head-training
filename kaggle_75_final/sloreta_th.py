"""sLORETA exactly as TH-DeepSIF computes it (TH-DeepSIF/misc_scripts/sloreta_sim.py / sloreta_real.py), as one fixed linear operator.

TH-DeepSIF procedure (per sample, MNE-Python):
  * forward: the vertex-level FREE-orientation leadfield `lfd_free` (75 x 61452) of the 20484 fsaverage vertices, wrapped into an MNE Forward object (source normals of the cortex given as src['nn'])
  * data: EEG with the average reference as a projector (set_eeg_reference(projection=True) + apply_proj)
  * noise covariance: identity (no whitening)
  * make_inverse_operator(info, forward, noise_cov, depth=0.9, fixed=True, use_cps=True)  -> fixed (cortex-normal) orientation, depth weighting 0.9
  * apply_inverse(evoked, inverse_operator, lambda2=1/9, method='sLORETA')  -> (20484 vertices x time)
  * 20484 vertices -> 994 regions: the first vertex of every region (np.unique(rm, return_index=True))
Because every step is linear in the data (the noise covariance is the identity and does not depend on the sample), the whole procedure is one matrix W (994 x 75):  J_regions = W @ eeg.
`sloreta_operator()` builds W with MNE once (about 1 s); the check against MNE's per-sample output is in `check_against_apply_inverse()`.
The forward object is built by hand (TH-DeepSIF reads a template forward from MNE's sample dataset and overwrites its fields; nothing of the template is used).
Data: anatomy/leadfield_75_20k_free.npz (lfd_free of TH-DeepSIF's anatomy/leadfield_75_20k.mat, float32; TH-DeepSIF, Carnegie Mellon University, Clear BSD License), anatomy/fs_cortex_20k.mat, anatomy/fs_cortex_20k_region_mapping.mat.
"""
import os
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat

NCH = 75


def _forward(lfd_free, cortex, nch=NCH):
    import mne
    from mne.forward import Forward
    from mne.io.constants import FIFF
    from mne.transforms import Transform
    ch_names = [f"MEG{i}" for i in range(nch)]
    info = mne.create_info(ch_names, 500, ["eeg"] * nch)
    pos, ori, tri = np.asarray(cortex["pos"], float), np.asarray(cortex["ori"], float), np.asarray(cortex["tri"], int)
    nl = pos.shape[0] // 2; nsrc = pos.shape[0]
    left_tri = tri[:tri.shape[0] // 2] - 1; right_tri = tri[tri.shape[0] // 2:] - 1 - nl            # 1-based, right hemisphere indices counted from its own first vertex
    src_list = [dict(rr=pos[:nl], tris=left_tri, nn=ori[:nl], vertno=np.arange(nl), type="surf", nuse=nl), dict(rr=pos[nl:], tris=right_tri, nn=ori[nl:], vertno=np.arange(nsrc - nl), type="surf", nuse=nsrc - nl)]
    src = mne.SourceSpaces(src_list)
    G = np.asarray(lfd_free, float)                                                                  # (nch, 3 * nsrc), vertex-major, 3 orientations per vertex
    fwd = Forward(source_ori=FIFF.FIFFV_MNE_FREE_ORI, coord_frame=FIFF.FIFFV_COORD_HEAD, nsource=nsrc, nchan=nch,
                  sol=dict(data=G, nrow=nch, ncol=3 * nsrc, row_names=ch_names, col_names=[f"s{i}" for i in range(3 * nsrc)]),
                  sol_grad=None, mri_head_t=Transform("mri", "head"), info=info, src=src, source_rr=pos, source_nn=np.tile(np.eye(3), (nsrc, 1)), surf_ori=False,
                  _orig_source_ori=FIFF.FIFFV_MNE_FREE_ORI, _orig_sol=G, _orig_sol_grad=None)
    return fwd, info, ch_names


def vertex_operator(anatomy_dir, lambda2=1.0 / 9.0, depth=0.9, free_file=None):
    """W_vertex (20484 x 75): MNE sLORETA of TH-DeepSIF at vertex level; also returns the inverse operator pieces needed for checks"""
    import mne
    from mne.minimum_norm import apply_inverse, make_inverse_operator
    mne.set_log_level("ERROR")
    anatomy_dir = Path(anatomy_dir)
    free_file = free_file or os.environ.get("ESI_LF_FREE", "leadfield_75_20k_free.npz")     # profile 75map: leadfield_75map_20k_free.npz
    z = np.load(anatomy_dir / free_file, allow_pickle=False); lfd = z["lfd_free"]
    cortex = loadmat(str(anatomy_dir / "fs_cortex_20k.mat"), simplify_cells=True)
    if "ori" in z.files:        # leadfields built here (75map): use the normals of the same MNE forward (consistent with the free columns); TH-DeepSIF's own file has none and uses fs_cortex_20k.mat
        cortex = dict(cortex, ori=z["ori"].astype(float))
    fwd, info, ch_names = _forward(lfd, cortex)
    cov = mne.Covariance(np.eye(NCH), ch_names, [], [], nfree=1000)                                  # identity: "do not whiten" as in TH-DeepSIF
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ep = mne.EpochsArray(np.random.default_rng(0).standard_normal((1, NCH, 50)), info, tmin=0).set_eeg_reference(ref_channels="average", projection=True)
        ep.apply_proj(); ev = ep.average()
        inv = make_inverse_operator(ev.info, fwd, cov, depth=depth, fixed=True, use_cps=True)
        W = apply_inverse(mne.EvokedArray(np.eye(NCH), ev.info), inv, lambda2=lambda2, method="sLORETA").data          # (20484, 75) = operator on the 75 channels
    return W, (fwd, inv, ev.info, cov)


def sloreta_operator(anatomy_dir):
    """W (994 x 75): sLORETA of TH-DeepSIF, first vertex of each region"""
    W, _ = vertex_operator(anatomy_dir)
    rm = loadmat(str(Path(anatomy_dir) / "fs_cortex_20k_region_mapping.mat"))["rm"].ravel()
    _, first = np.unique(rm, return_index=True)
    assert len(first) == 994
    return W[first]


def check_against_apply_inverse(anatomy_dir, n=5, seed=1):
    """max abs difference between W @ eeg and MNE's own apply_inverse on random data (average-referenced by the projector, as TH-DeepSIF)"""
    import mne
    from mne.minimum_norm import apply_inverse
    W, (fwd, inv, info, cov) = vertex_operator(anatomy_dir)
    y = np.random.default_rng(seed).standard_normal((NCH, n))
    ep = mne.EpochsArray(y[None], mne.create_info([f"MEG{i}" for i in range(NCH)], 500, ["eeg"] * NCH), tmin=0).set_eeg_reference(ref_channels="average", projection=True)
    ep.apply_proj(); ev = ep.average()
    stc = apply_inverse(ev, inv, lambda2=1.0 / 9.0, method="sLORETA")
    return float(np.abs(W @ ev.data - stc.data).max()), float(np.abs(stc.data).max())


if __name__ == "__main__":
    import sys
    a = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "anatomy"
    print("check vs MNE apply_inverse (max abs diff, max abs value):", check_against_apply_inverse(a))
    S = sloreta_operator(a); print("W", S.shape, "finite", bool(np.isfinite(S).all()))
