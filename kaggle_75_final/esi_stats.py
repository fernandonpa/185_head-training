"""Statistics of the evaluation protocol.  The unit of analysis is the independent unit (stimulation: subject; epilepsy: patient; simulation: sample; ictal events: event), never the run/segment:
rows of one unit inside a group are averaged first.  Intervals: 95 % percentile bootstrap over units (resampling units with replacement, 5000 draws) of the median across units.
Model comparisons: paired by unit against a reference model; Wilcoxon signed-rank p-value (two-sided, exact zeros dropped), median paired difference with its bootstrap interval, and the share of units where the model is better."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

HIGHER = {"auc", "auprc", "w1_skill", "energy_gain", "energy_frac", "det_rate", "seed_tc_corr", "hit@1", "hit@5", "hit@10", "hit@25", "hit@50", "peak_in_truth"}
LOWER = {"w1", "dispersion", "peak_euc", "peak_geo", "rank_percentile", "best_rank", "det_mean_dist", "peak_point_mm", "peak_cavity_point_mm", "peak_time_gap_ms"}


def _boot_median(v, n_boot, rng):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0: return np.nan, np.nan, np.nan, 0
    idx = rng.integers(0, len(v), (n_boot, len(v))); med = np.median(v[idx], axis=1)
    return float(np.median(v)), float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5)), len(v)


def summarize(df, group, metrics, unit="unit", n_boot=5000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for key, g in df.groupby(group, sort=False):
        key = key if isinstance(key, tuple) else (key,); per = g.groupby(unit)[metrics].mean(numeric_only=True)
        for m in metrics:
            med, lo, hi, n = _boot_median(per[m].values, n_boot, rng); out.append(dict(zip(group, key), metric=m, n_units=n, median=med, ci_low=lo, ci_high=hi, mean=float(np.nanmean(per[m].values)) if n else np.nan))
    return pd.DataFrame(out)


def paired(df, group, ref_model, metrics, model_col="model", unit="unit", n_boot=5000, seed=0):
    """group: columns that define a comparison (without the model column)."""
    rng = np.random.default_rng(seed); out = []
    for key, g in df.groupby(group, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for m in metrics:
            P = g.groupby([unit, model_col])[m].mean().unstack(model_col)
            if ref_model not in P: continue
            for mod in P.columns:
                if mod == ref_model: continue
                d = (P[mod] - P[ref_model]).dropna()
                if len(d) < 3: continue
                nz = d[d != 0]; p = float(wilcoxon(nz.values).pvalue) if len(nz) >= 3 else np.nan
                med, lo, hi, n = _boot_median(d.values, n_boot, rng); better = (d > 0).mean() if m in HIGHER else (d < 0).mean() if m in LOWER else np.nan
                out.append(dict(zip(group, key), metric=m, model=mod, reference=ref_model, n_units=n, median_diff=med, ci_low=lo, ci_high=hi, wilcoxon_p=p, share_better=float(better)))
    return pd.DataFrame(out)
