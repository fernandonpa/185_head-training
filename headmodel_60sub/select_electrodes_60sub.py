"""Select the subset of the 185 ccepcoreg electrodes that reproduces the standard 64-electrode EGI net (GSN-HydroCel-64 1.0).

    python -I headmodel_60sub/select_electrodes_60sub.py [--tau 20]

Method (same standard techniques as headmodel_75sub/, no tuning on any model result):
* target electrodes : E1..E64 of MNE's `GSN-HydroCel-64_1.0` template (the Cz/vertex reference is not a recorded channel), MNE head frame.
* candidates        : the 185 released ccepcoreg electrodes = positions of MNE's `GSN-HydroCel-256` template, same head frame, so no alignment between the two sets is needed.
* both sets are projected onto the fsaverage scalp surface (what MNE does for EEG electrodes in the forward solution); distances are between the projected points.
* rule fixed in advance: a target electrode is kept if it can be matched ONE-TO-ONE to a candidate within TAU mm (default 20 mm; see the gap analysis in the summary),
  using the maximum number of such pairs and, among those, the minimum sum of squared distances (Hungarian algorithm on a penalised cost matrix). Targets without a candidate within TAU are dropped
  (they lie in the neck / face rows that the 185-electrode set does not contain), never replaced by a far-away or repeated electrode.
* checks: (a) lower bound = every target's own nearest candidate; (b) the other standard assignments (sum, bottleneck, greedy, nearest neighbour without the one-to-one condition) and a random one-to-one control;
  (c) forward-model fidelity: region topography correlation between the forward model of the retained target electrodes (MNE recipe on the template) and the forward model of the selected 185 electrodes;
  (d) sensitivity to the target definition: the same selection with the AdultAverageNet64 positions (EGI average-head file), if available.

Writes: anatomy/electrode_60sub.mat (eloc60sub), headmodel_60sub/outputs/{electrode_selection_60sub.csv, electrode_selection_summary.json, figures/*.png, vertex_leadfield_64target.npy}.
Channel order of the subset = the order of the standard 64 net (E-numbers ascending, dropped ones removed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.io import savemat  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "headmodel_185"))
sys.path.insert(0, str(REPO / "headmodel_75sub"))
import electrode_selection_75sub as S75  # noqa: E402  (projection onto the scalp, assignment helpers, fidelity: reused, not copied)
import headmodel_185 as H  # noqa: E402

mne.set_log_level("ERROR")
NET64_MONTAGE = "GSN-HydroCel-64_1.0"
ADULT_NET64_SFP = Path.home() / "Downloads" / "AdultAverageNet64_v1.sfp" / "AdultAverageNet64_v1.sfp"   # optional sensitivity check


def target_positions():
    """E1..E64 of the standard 64 net: names, head-frame positions (m)."""
    m = mne.channels.make_standard_montage(NET64_MONTAGE)
    names = [n for n in m.ch_names if n.startswith("E")]
    assert names == [f"E{i}" for i in range(1, 65)]
    info = H.make_info(names, NET64_MONTAGE)                      # head frame (defined by the montage fiducials), the frame of the 185 candidates and of the forward model
    assert info.ch_names == names
    return names, np.array([c["loc"][:3] for c in info["chs"]])


def constrained_assignment(D: np.ndarray, tau: float):
    """One-to-one matching of targets (rows) to candidates (columns): maximum number of pairs with D <= tau, then minimum sum of squared distances.
    Returns array of length n_targets with the candidate index, or -1 for unmatched targets."""
    BIG = 1e6                                                   # larger than any possible sum of squared distances -> maximises the number of feasible pairs first
    cost = np.where(D <= tau, D ** 2, BIG)
    r, c = linear_sum_assignment(cost)
    out = -np.ones(D.shape[0], int)
    for i, j in zip(r, c):
        if D[i, j] <= tau:
            out[i] = j
    return out


def fidelity(L_target_rows: np.ndarray, L_sub_rows: np.ndarray) -> dict:
    s, corr, rel = S75.region_topography_fidelity(L_target_rows, L_sub_rows)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=20.0, help="largest accepted distance (mm) between a target electrode and its selected electrode")
    ap.add_argument("--n_random", type=int, default=100)
    a = ap.parse_args()
    out = HERE / "outputs"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    # ---- positions, projection, distances ----------------------------------------------------------------------------------------------------
    t_names, t_pos = target_positions()
    el185 = pd.read_csv(REPO / "experiments/data_experiments/validation_ready/ccepcoreg_185ch/electrodes_185.csv")
    c_names = list(el185.name)
    c_pos = S75.candidate_montage(c_names)
    surf, trans = S75.scalp_surface()
    t_proj, c_proj = S75.project_to_scalp(t_pos, surf, trans), S75.project_to_scalp(c_pos, surf, trans)
    D = cdist(t_proj, c_proj) * 1000.0                                                       # mm, (64, 185)
    nn_d, nn_j = D.min(1), D.argmin(1)
    srt = np.sort(nn_d)
    print(f"nearest-candidate distance of the 64 targets (mm): median {np.median(nn_d):.1f}, sorted tail {np.round(srt[-8:], 1).tolist()}")
    gaps = np.diff(srt)
    big = int(np.argmax(gaps))
    print(f"largest gap between consecutive sorted nearest distances: {srt[big]:.1f} -> {srt[big + 1]:.1f} mm (after {big + 1} electrodes)")

    # ---- the selection (rule fixed in advance) ---------------------------------------------------------------------------------------------
    sel = constrained_assignment(D, a.tau)
    keep = np.where(sel >= 0)[0]
    drop = np.where(sel < 0)[0]
    cand = sel[keep]
    d_sel = D[keep, cand]
    assert len(set(cand.tolist())) == len(cand), "candidates must be used at most once"
    print(f"tau = {a.tau:g} mm: kept {len(keep)} of 64, dropped {len(drop)}: {[t_names[i] for i in drop]}")
    print(f"selected-to-target distance (mm): mean {d_sel.mean():.2f}, median {np.median(d_sel):.2f}, max {d_sel.max():.2f}")

    # ---- optimality checks -------------------------------------------------------------------------------------------------------------------
    chk = {}
    chk["lower_bound_sum_nearest_candidate_mm"] = float(nn_d[keep].sum())
    chk["assignment_sum_mm"] = float(d_sel.sum())
    chk["assignment_equals_lower_bound"] = bool(abs(chk["assignment_sum_mm"] - chk["lower_bound_sum_nearest_candidate_mm"]) < 1e-9)
    chk["nearest_neighbour_conflict_free_for_kept"] = bool(len(set(nn_j[keep].tolist())) == len(keep))
    chk["tau_sensitivity"] = {f"{t:g}": int((constrained_assignment(D, t) >= 0).sum()) for t in (10, 15, 16.5, 20, 25, 30, 35, 40, 60)}
    meth = {"constrained_tau_sq (selected)": sel,
            "hungarian_sq, all 64 forced": S75.hungarian(D ** 2), "hungarian_sum, all 64 forced": S75.hungarian(D), "greedy, all 64 forced": S75.greedy(D), "bottleneck, all 64 forced": S75.bottleneck(D)[0]}
    for name, m in meth.items():
        mk = np.where(m >= 0)[0] if "constrained" in name else keep                          # compare on the same kept targets
        chk.setdefault("methods", {})[name] = dict(n_pairs=int(len(mk)), unique=int(len(set(m[mk].tolist()))), mean_mm=float(D[mk, m[mk]].mean()), max_mm=float(D[mk, m[mk]].max()),
                                                 identical_pairs_to_selected=int((m[keep] == sel[keep]).sum()))
    chk["methods"]["nearest neighbour (no one-to-one condition)"] = dict(n_pairs=len(keep), unique=int(len(set(nn_j[keep].tolist()))), mean_mm=float(nn_d[keep].mean()), max_mm=float(nn_d[keep].max()),
                                                                        identical_pairs_to_selected=int((nn_j[keep] == sel[keep]).sum()))

    # ---- forward-model fidelity ------------------------------------------------------------------------------------------------------------
    rm = H.region_mapping(REPO)
    cache = out / "vertex_leadfield_64target.npy"
    if cache.exists():
        Lv_t = np.load(cache).astype(float)
    else:
        info64 = H.make_info(t_names, NET64_MONTAGE)
        src, bem, tr = H.make_bem_and_src()
        Lv_t = H.vertex_leadfield(info64, src, bem, tr)
        np.save(cache, Lv_t.astype(np.float32))
    Lt = H.sum_by_region(Lv_t, rm)                                                           # (64, 994) target electrodes, template forward model
    L185 = H.sum_by_region(np.load(REPO / "headmodel_185" / "outputs" / "vertex_leadfield_185ch.npy").astype(float), rm)
    fid = {"selected (constrained, one-to-one)": fidelity(Lt[keep], L185[cand]),
           "nearest neighbour (duplicates allowed)": fidelity(Lt[keep], L185[nn_j[keep]]),
           "hungarian_sum": fidelity(Lt[keep], L185[meth["hungarian_sum, all 64 forced"][keep]]),
           "greedy": fidelity(Lt[keep], L185[meth["greedy, all 64 forced"][keep]])}
    rng = np.random.default_rng(0)
    rc = [fidelity(Lt[keep], L185[rng.choice(185, len(keep), replace=False)])["corr_median"] for _ in range(a.n_random)]
    fid[f"random one-to-one (mean of {a.n_random})"] = dict(corr_median=float(np.mean(rc)))
    # what is lost by dropping: the retained 60 target electrodes vs the full 64 (field topographies are compared on the retained rows only; reported for completeness)
    chk["forward_fidelity"] = fid
    print("forward-model fidelity (median region-topography correlation):", {k: round(v["corr_median"], 4) for k, v in fid.items()})

    # ---- sensitivity to the target definition (EGI average-head file) ----------------------------------------------------------------------------
    if ADULT_NET64_SFP.exists():
        rows = [l.split() for l in open(ADULT_NET64_SFP) if len(l.split()) == 4 and l.split()[0].startswith("E")]
        A = np.array([[float(v) for v in r[1:]] for r in rows])
        s_, R_, t_ = S75.umeyama(A, t_pos * 1000.0)                                          # similarity fit onto the template frame (same electrode numbers)
        A_head = ((s_ * (R_ @ A.T)).T + t_) / 1000.0
        Da = cdist(S75.project_to_scalp(A_head, surf, trans), c_proj) * 1000.0
        sa = constrained_assignment(Da, a.tau)
        both = np.where((sa >= 0) & (sel >= 0))[0]
        chk["sensitivity_adult_average_net64"] = dict(n_kept=int((sa >= 0).sum()), dropped=[t_names[i] for i in np.where(sa < 0)[0]], same_electrode_selected_for=int((sa[both] == sel[both]).sum()),
                                                      of_common_kept=int(len(both)), fit_residual_vs_template_mm_mean=float(np.linalg.norm(((s_ * (R_ @ A.T)).T + t_) - t_pos * 1000.0, axis=1).mean()))
        print("sensitivity (AdultAverageNet64 as target):", chk["sensitivity_adult_average_net64"])

    # ---- write results ---------------------------------------------------------------------------------------------------------------------------
    sel_names = [c_names[j] for j in cand]
    df = pd.DataFrame(dict(index=range(len(keep)), selected_electrode=sel_names, net64_electrode=[t_names[i] for i in keep], idx185=cand, distance_mm=d_sel.round(2),
                           position_source=f"MNE {NET64_MONTAGE}"))
    df.to_csv(out / "electrode_selection_60sub.csv", index=False)
    pd.DataFrame(dict(net64_electrode=[t_names[i] for i in drop], nearest_candidate=[c_names[nn_j[i]] for i in drop], nearest_distance_mm=nn_d[drop].round(1), z_mm=(t_pos[drop, 2] * 1000).round(0))).to_csv(out / "dropped_net64_electrodes.csv", index=False)
    eloc = [dict(labels=c_names[j], original_label=t_names[i], idx185=int(j), X=float(el185.x_mm[j]), Y=float(el185.y_mm[j]), Z=float(el185.z_mm[j]), distance_mm=float(D[i, j]))
            for i, j in zip(keep, cand)]
    savemat(REPO / "anatomy" / "electrode_60sub.mat", dict(eloc60sub=np.array(eloc, dtype=object)))
    summary = dict(method=f"constrained one-to-one assignment, tau {a.tau:g} mm, min sum of squared distances", target=NET64_MONTAGE, n_target=64, n_candidates=185, n_selected=int(len(keep)), unique=int(len(set(cand.tolist()))),
                   dropped=[t_names[i] for i in drop], distance_mm=dict(mean=float(d_sel.mean()), median=float(np.median(d_sel)), p90=float(np.percentile(d_sel, 90)), max=float(d_sel.max())),
                   dropped_nearest_candidate_mm={t_names[i]: float(nn_d[i]) for i in drop}, checks=chk)
    (out / "electrode_selection_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- figures -----------------------------------------------------------------------------------------------------------------------------------
    Tm, Cm = t_proj * 1000, c_proj * 1000
    fig, axs = plt.subplots(1, 4, figsize=(20, 5.2))
    for ax, (t, p, q, xl, yl) in zip(axs[:3], [("Top view (nose up)", 0, 1, "x", "y"), ("Side view (nose right)", 1, 2, "y", "z"), ("Front view", 0, 2, "x", "z")]):
        ax.scatter(Cm[:, p], Cm[:, q], s=16, c="0.82", label="our 185 (not selected)")
        for i, j in zip(keep, cand):
            ax.plot([Tm[i, p], Cm[j, p]], [Tm[i, q], Cm[j, q]], c="#c0392b", lw=.9, zorder=2)
        ax.scatter(Cm[cand, p], Cm[cand, q], s=36, c="#1f4e79", zorder=3, label=f"selected ({len(keep)})")
        ax.scatter(Tm[keep, p], Tm[keep, q], s=30, c="#e69f00", marker="s", edgecolor="k", linewidth=.3, zorder=4, label="64-net electrode (kept)")
        ax.scatter(Tm[drop, p], Tm[drop, q], s=60, c="k", marker="x", zorder=5, label=f"64-net electrode dropped ({len(drop)})")
        ax.set_aspect("equal"); ax.set_title(t); ax.grid(alpha=.25); ax.set_xlabel(xl + " (mm)"); ax.set_ylabel(yl + " (mm)")
    axs[0].legend(fontsize=7, loc="lower left")
    o = np.argsort(nn_d)
    axs[3].bar(range(64), nn_d[o], color=["#1f4e79" if sel[i] >= 0 else "k" for i in o]); axs[3].axhline(a.tau, ls="--", c="#c0392b")
    axs[3].set_xticks(range(64)); axs[3].set_xticklabels([t_names[i] for i in o], rotation=90, fontsize=5); axs[3].set_ylabel("distance to nearest of the 185 (mm)"); axs[3].set_title(f"Clear gap; tau = {a.tau:g} mm")
    fig.suptitle(f"Standard 64-electrode net -> {len(keep)} of our 185 electrodes (one-to-one, within {a.tau:g} mm)", fontsize=13); fig.tight_layout(); fig.savefig(out / "figures" / "fig_selection_60sub.png", dpi=110); plt.close(fig)
    print(json.dumps({k: summary[k] for k in ("n_selected", "unique", "dropped", "distance_mm")}, indent=1))


if __name__ == "__main__":
    main()
