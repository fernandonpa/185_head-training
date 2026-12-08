"""Unit checks of team_metrics.sample_metrics with synthetic sources.   python -m electrode_token.test_team_metrics   (from model_training/)"""
import numpy as np, torch
from utils import utl
from electrode_token.team_metrics import load_neighbors, load_positions, sample_metrics

nb, spos = load_neighbors(), load_positions(); rng = np.random.default_rng(0); T = 500; t = np.arange(T)
G = torch.from_numpy(rng.standard_normal((30, 994))).float(); ok = []
def check(name, cond, info=""): print(("PASS " if cond else "FAIL ") + name, info); ok.append(bool(cond))
seed = 100; patch = utl.get_patch(order=2, idx=seed, neighbors=nb)
def source(t0, amp=None):
    j = torch.zeros(994, T); a = torch.from_numpy(rng.uniform(0.3, 0.8, len(patch))).float(); a[int(np.where(patch == seed)[0][0])] = 1.0       # the seed has the largest amplitude
    j[patch] = a[:, None] * torch.from_numpy(np.exp(-0.5 * ((t - t0) / 20.0) ** 2)).float()[None]; return j
j = source(250); eeg = G @ j
noise = torch.from_numpy(rng.standard_normal(j.shape)).float() * 1e-3
r = sample_metrics(j + noise, j, eeg, G, [seed], [patch], spos, nb)
check("almost perfect estimate: LE 0, time error <= 5 ms (flat Gaussian peak plus noise), nMSE ~ 0, AUC ~ 1", r["loc_error_mm"] < 1e-6 and r["time_error_ms"] <= 5 and r["nmse"] < 1e-3 and r["auc"] > 0.99, r)
# the estimate peaks in another region of the order-2 zone: LE = distance seed - that region
other = int(patch[5]); jo = torch.zeros(994, T); jo[other] = 1.0 * torch.from_numpy(np.exp(-0.5 * ((t - 250) / 20.0) ** 2)).float(); jo = jo + noise
r2 = sample_metrics(jo, j, eeg, G, [seed], [patch], spos, nb); d = 1e3 * float(torch.sqrt(((spos[seed] - spos[other]) ** 2).sum()))
check("estimate in another zone region: LE equals the distance between the two region centres", abs(r2["loc_error_mm"] - d) < 1e-6, f"{r2['loc_error_mm']:.2f} vs {d:.2f} mm")
# distant estimate (outside the zone): the estimated seed is searched inside the zone, so LE is at most the zone radius
jf = torch.zeros(994, T); jf[700] = torch.from_numpy(np.exp(-0.5 * ((t - 250) / 20.0) ** 2)).float(); r3 = sample_metrics(jf + noise, j, eeg, G, [seed], [patch], spos, nb)
zone = utl.get_patch(order=2, idx=seed, neighbors=nb); check("distant estimate: LE bounded by the zone radius", r3["loc_error_mm"] <= 1e3 * float(torch.sqrt(((spos[seed] - spos[zone]) ** 2).sum(1)).max()) + 1e-6, r3)
# estimate with a different time course: j_hat of the zone peaks at 300 ms while the EEG (and so the GFP scaling) peaks at 250 -> time error is the region's own timing
jt = j.clone(); jt[patch] = torch.from_numpy(np.exp(-0.5 * ((t - 300) / 20.0) ** 2)).float()[None] * j[patch].abs().amax(1, keepdim=True)
r4 = sample_metrics(jt + noise, j, eeg, G, [seed], [patch], spos, nb); check("time error is non-negative and below the epoch length", 0 <= r4["time_error_ms"] < T, r4)
check("metrics are finite", all(np.isfinite(list(r.values()) + list(r2.values()) + list(r3.values()) + list(r4.values()))))
print("ALL PASS" if all(ok) else "SOME FAILED")
