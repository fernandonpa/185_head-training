"""Evaluation protocol metrics for a source map m (994 non-negative values, e.g. mean |J| over a window) against a truth set of regions.  Every choice is documented here.
Distances (esi_geo.npz): Dgeo = along-the-cortex graph distance, Deuc = straight line, both in mm.
 auc, auprc     threshold-free rank metrics of the map against the truth mask (Mann-Whitney AUC with ties; average precision = area under the precision-recall curve, step version)
 w1             Wasserstein-1 (earth mover's) distance in mm between the normalised map p = m/sum(m) and the truth distribution q (uniform over the truth regions), cost = Dgeo.  Computed EXACTLY as a minimum-cost flow on the
                region graph (flow on the graph edges, edge length = edge cost; the shortest-path metric of this graph is Dgeo), so no 994x994 plan is needed.  w1_uniform = same for the uninformative map (all regions equal) and
                w1_skill = 1 - w1/w1_uniform (1 = perfect, 0 = as bad as no information).
 energy_frac    sum of m^2 inside the truth / sum of m^2 over the brain; energy_chance = share of the cortical surface (vertices) of the truth regions; energy_gain = energy_frac / energy_chance.
 dispersion     sqrt(sum_i m_i^2 d_i^2 / sum_i m_i^2), d_i = Dgeo distance from region i to the nearest truth region (0 inside): how far the energy lies from the truth (mm).
 peak           strongest region: distance to the nearest truth region (0 inside) with Deuc (peak_euc) and Dgeo (peak_geo), in_truth flag.
 rank           best (lowest) rank of any truth region among all regions, as a percentile (0 = the strongest region is in the truth), and hit@k for k in (1, 5, 10, 25, 50).
 null_*         permutation null: B random truths with the same number of regions (a random centre region + its nearest regions by Dgeo): mean of the metric over them, and the p-value (share of nulls at least as good).
"""
import numpy as np
from pathlib import Path
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.stats import rankdata

GEO = np.load(Path(__file__).with_name("esi_geo.npz"))
DGEO, DEUC = GEO["Dgeo"].astype(float), GEO["Deuc"].astype(float); EDGES, ELEN = GEO["edges"], GEO["edge_len"].astype(float); AREA = GEO["area"]; STEP = float(GEO["step"]); SPACING = float(GEO["spacing"]); N = 994
_ne = len(EDGES)
_B = coo_matrix((np.r_[np.ones(_ne), -np.ones(_ne), -np.ones(_ne), np.ones(_ne)], (np.r_[EDGES[:, 0], EDGES[:, 1], EDGES[:, 0], EDGES[:, 1]], np.r_[np.arange(_ne), np.arange(_ne), _ne + np.arange(_ne), _ne + np.arange(_ne)])), shape=(N, 2 * _ne)).tocsr()
_COST = np.r_[ELEN, ELEN]


def norm_map(m):
    m = np.abs(np.asarray(m, float)); s = m.sum(); return m / s if s > 0 else np.full(N, 1.0 / N)


def auc(m, mask):
    r = rankdata(m); n1 = mask.sum(); n0 = N - n1
    return float((r[mask].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if 0 < n1 < N else np.nan


def auprc(m, mask):
    o = np.argsort(-m, kind="stable"); y = mask[o].astype(float); tp = np.cumsum(y); prec = tp / np.arange(1, N + 1)
    return float((prec * y).sum() / y.sum()) if y.sum() > 0 else np.nan


def w1(p, q):
    """Wasserstein-1 (mm) between distributions p and q on the 994 regions with the graph metric (min-cost flow on the edges)."""
    b = p - q
    res = linprog(_COST, A_eq=_B, b_eq=b, bounds=(0, None), method="highs")
    return float(res.fun) if res.status == 0 else np.nan


_W1U = {}


def w1_uniform(truth):
    k = tuple(int(t) for t in np.unique(truth))
    if k not in _W1U:
        q = np.zeros(N); q[list(k)] = 1.0 / len(k); _W1U[k] = w1(np.full(N, 1.0 / N), q)
    return _W1U[k]


def truth_dist(truth, D=DGEO):
    return D[:, truth].min(1)


def random_truths(n_truth, B, rng):
    out = []
    for c in rng.integers(0, N, B): out.append(np.argsort(DGEO[c])[:n_truth])
    return out


def all_metrics(m, truth, B=200, rng=None, with_w1=True, w1_uni=None, ks=(1, 5, 10, 25, 50)):
    """m: (994,) map (non-negative).  truth: array of truth region indices.  Returns a dict of scalars."""
    m = np.abs(np.asarray(m, float)); truth = np.unique(np.asarray(truth, int)); mask = np.zeros(N, bool); mask[truth] = True
    e = m ** 2; ef = float(e[mask].sum() / e.sum()) if e.sum() > 0 else np.nan; ec = float(AREA[mask].sum())
    d_geo = truth_dist(truth); d_euc = truth_dist(truth, DEUC); top = int(m.argmax())
    r = rankdata(-m, method="min"); best = int(r[mask].min())
    out = dict(n_truth=len(truth), auc=auc(m, mask), auprc=auprc(m, mask), auprc_chance=float(mask.mean()), energy_frac=ef, energy_chance=ec, energy_gain=ef / ec if ec > 0 else np.nan,
               dispersion=float(np.sqrt((e * d_geo ** 2).sum() / e.sum())) if e.sum() > 0 else np.nan, peak_euc=float(d_euc[top]), peak_geo=float(d_geo[top]), peak_in_truth=bool(mask[top]),
               best_rank=best, rank_percentile=100.0 * (best - 1) / (N - 1), **{f"hit@{k}": bool(best <= k) for k in ks})
    if with_w1:
        p = norm_map(m); q = np.zeros(N); q[truth] = 1.0 / len(truth); wv = w1(p, q); wu = w1_uni if w1_uni is not None else w1_uniform(truth)
        out.update(w1=wv, w1_uniform=wu, w1_skill=1 - wv / wu if wu > 0 else np.nan)
    if B and rng is not None:
        nt = random_truths(len(truth), B, rng); a_, ef_, pk_, ds_ = [], [], [], []
        for t in nt:
            mk = np.zeros(N, bool); mk[t] = True; a_.append(auc(m, mk)); ef_.append(float(e[mk].sum() / e.sum())); pk_.append(float(truth_dist(t, DEUC)[top]))
            dg = truth_dist(t); ds_.append(float(np.sqrt((e * dg ** 2).sum() / e.sum())))
        a_, ef_, pk_, ds_ = map(np.array, (a_, ef_, pk_, ds_))
        out.update(null_auc=float(a_.mean()), p_auc=float((a_ >= out["auc"]).mean()), null_energy_frac=float(ef_.mean()), p_energy=float((ef_ >= ef).mean()), null_peak_euc=float(pk_.mean()), p_peak=float((pk_ <= out["peak_euc"]).mean()),
                   null_dispersion=float(ds_.mean()), p_dispersion=float((ds_ <= out["dispersion"]).mean()))
    return out


def detection(m, patches, tol, suppress, rng=None):
    """Several truths: pick K = number of patches predicted peaks by greedy peak picking (strongest region, then suppress every region within `suppress` mm (Dgeo) and repeat), then match peaks to patches
    one-to-one with the Hungarian algorithm on the distance peak -> nearest region of the patch (Deuc).  Returns the detection rate (matched pairs within tol mm) and the mean matched distance."""
    from scipy.optimize import linear_sum_assignment
    m = np.abs(np.asarray(m, float)).copy(); K = len(patches); peaks = []
    for _ in range(K):
        t = int(m.argmax()); peaks.append(t); m[DGEO[t] <= suppress] = -1
    C = np.array([[DEUC[pk, np.unique(p)].min() for p in patches] for pk in peaks]); ri, ci = linear_sum_assignment(C)
    return dict(det_rate=float((C[ri, ci] <= tol).mean()), det_mean_dist=float(C[ri, ci].mean()))
