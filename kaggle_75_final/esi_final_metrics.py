"""Whole-window (W6a) evaluation of ONE estimate J (994 regions x T samples) against a truth set of regions: used by esi_eval_final.py (simulated test set) and eval_thdata_final.py (TH-DeepSIF trials).
map m = max over time of |J| per region; Otsu on the min-max scaled map -> active regions; metrics: Otsu symmetric location error (TH-DeepSIF), Otsu precision / recall, AUC, AUPRC, Wasserstein-1 (mm) and skill,
peak distance (strongest region to the truth, 0 if inside, mm), energy fraction.  esi_metrics must be importable (sys.path)."""
import numpy as np
from skimage.filters import threshold_otsu
import esi_metrics as EM


def final_metrics(J, truth, dis):
    m = np.abs(J).max(1); m01 = (m - m.min()) / (m.max() - m.min() + 1e-12); act = np.where(m01 > threshold_otsu(m01))[0]
    if len(act):
        dd = dis[np.ix_(act, truth)]; ov = np.isin(act, truth).sum()
        ot = dict(otsu_le_sym=float((dd.min(1).mean() + dd.min(0).mean()) / 2), otsu_le_pred=float(dd.min(1).mean()), otsu_le_truth=float(dd.min(0).mean()), otsu_precision=ov / len(act), otsu_recall=ov / len(truth), otsu_n_active=len(act))
    else:
        ot = dict(otsu_le_sym=np.nan, otsu_le_pred=np.nan, otsu_le_truth=np.nan, otsu_precision=np.nan, otsu_recall=np.nan, otsu_n_active=0)
    r = EM.all_metrics(m, truth, B=0, rng=np.random.default_rng(0), with_w1=True)
    keep = {k: float(r[k]) for k in ("auc", "auprc", "w1", "w1_uniform", "w1_skill", "peak_euc", "peak_geo", "peak_in_truth", "energy_frac", "energy_chance", "energy_gain", "dispersion")}
    return dict(**ot, **keep)
