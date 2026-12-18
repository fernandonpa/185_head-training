"""Checks of the generated broadband data and of the per-sample training SNR.   (all checks raise on failure; results go to <out>/broadband_checks.json + figures)

  python verify_broadband.py --repo <repo_dir> --root <data_root> --split train_8000 [--reference_root <root of a --bb_ratio 0 run> --reference_split ref_erp_only] --out <dir> --snr_lo 5 --snr_hi 15

1. data   : file counts, shape, finite values, EEG == leadfield[:, active regions] @ source waveforms to 1e-9 (relative), average-reference residual,
            active regions, source power spectrum: share of power below 1 Hz, in 1-<band high> Hz (the upper limit of the generated band), above it, above 1.17 x it, above 34 Hz, in 80-200 Hz, frequency below which 99 % of the power lies,
            the same numbers for the reference ERP-only data (the team's waveform) so that the change is visible.
2. SNR    : the patched training noise (ESI_SNR_DIST = 'uniform' or 'normal,mu,sd' truncated to [lo, hi]): 400 draws on 20 real samples; measured SNR = 10 log10(|s|^2 / |x - s|^2) must lie in [lo, hi], have the mean and std of that distribution,
            and differ at every call; and the team's unpatched function must still give the fixed SNR it is asked for.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--root", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--reference_root"); ap.add_argument("--reference_split")
ap.add_argument("--out", required=True); ap.add_argument("--snr_lo", type=float, default=5.0); ap.add_argument("--snr_hi", type=float, default=15.0)
ap.add_argument("--n_check", type=int, default=100); ap.add_argument("--leadfield", required=True); ap.add_argument("--fs", type=float, default=1000.0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
lf = loadmat(a.leadfield); G = lf["G"] if "G" in lf else lf["fwd"]


def split_dir(root, name):
    return Path(root) / "simulation" / "fsaverage" / "constrained" / "standard_1020" / "fsav_994" / "simu" / name


def analyse(root, name, n_check):
    d = split_dir(root, name)
    H = float(json.load(open(d / "broadband_params.json"))["bb_high_hz"]) if (d / "broadband_params.json").exists() else 300.0          # upper limit of the band that was generated
    n_files = len(list((d / "eeg" / "infdb").glob("*_eeg.mat")))
    ids = np.unique(np.linspace(1, n_files, min(n_check, n_files)).astype(int))
    res = dict(n_files=n_files, n_checked=len(ids)); psd, errs, avgref, nact, cum = [], [], [], [], []
    for i in ids:
        eeg = loadmat(d / "eeg" / "infdb" / f"{i}_eeg.mat", simplify_cells=True)["eeg_data"]["EEG"]
        J = np.atleast_2d(loadmat(d / "sources" / "Jact" / f"{i}_src_act.mat", simplify_cells=True)["Jact"]["Jact"])
        md = json.load(open(d / "md" / f"{i}_md_json_flie.json"))
        idx = [r for k in sorted(md["act_src"], key=lambda s: int(s.split("_")[1])) for r in md["act_src"][k]]
        assert eeg.shape == (G.shape[0], 500) and np.isfinite(eeg).all() and np.isfinite(J).all(), f"sample {i}: shape/finite"
        assert J.shape == (len(idx), 500), (J.shape, len(idx))
        errs.append(np.abs(eeg - G[:, idx] @ J).max() / np.abs(eeg).max()); avgref.append(np.abs(eeg.mean(0)).max() / np.abs(eeg).max()); nact.append(len(idx))
        P = (np.abs(np.fft.rfft(J, axis=1)) ** 2).sum(0); psd.append(P / P.sum()); 
    f = np.fft.rfftfreq(500, 1 / a.fs); psd = np.array(psd); share = lambda lo, hi: float(psd[:, (f >= lo) & (f < hi)].sum(1).mean())
    c = np.cumsum(psd, 1); f99 = f[(c < 0.99).sum(1).clip(max=len(f) - 1)]
    res.update(eeg_equals_leadfield_times_sources_max_rel_error=float(max(errs)), avg_reference_residual_rel=float(max(avgref)), active_regions=[int(min(nact)), int(max(nact))],
               band_high_hz=H, power_share=dict(below_1Hz=share(0, 1), in_band_1_to_high=share(1, H), above_band_high=share(H, 1e9), above_1p17x_band_high=share(1.17 * H, 1e9), above_34Hz=share(34, 1e9), hz_80_to_200=share(80, 200)),
               freq_below_which_99pct_of_power_Hz=dict(median=float(np.median(f99)), p10=float(np.percentile(f99, 10)), p90=float(np.percentile(f99, 90))))
    return res, f, psd.mean(0), (eeg, J)


R = {}
res, f, mpsd, ex = analyse(a.root, a.split, a.n_check); R["data"] = res
assert res["eeg_equals_leadfield_times_sources_max_rel_error"] < 1e-9, "EEG is not leadfield @ sources"
assert res["power_share"]["above_1p17x_band_high"] < 0.02, "too much power above the band"
ref = None
if a.reference_root:
    ref, f_, mpsd_ref, ex_ref = analyse(a.reference_root, a.reference_split, a.n_check); R["reference_erp_only"] = ref
    assert ref["power_share"]["above_34Hz"] < res["power_share"]["above_34Hz"], "broadband data do not have more power above 34 Hz than the ERP-only data"
assert res["power_share"]["in_band_1_to_high"] > 0.9, res["power_share"]
print(json.dumps(R, indent=1))

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
t = np.arange(500)
ax[0].plot(t, ex[1].T, lw=0.6); ax[0].set_title("source waveforms of one broadband sample"); ax[0].set_xlabel("ms")
ax[1].semilogy(f, mpsd, label="broadband (new)")
if ref: ax[1].semilogy(f, mpsd_ref, label="ERP only (team's waveform)")
ax[1].axvline(34, c="gray", ls=":"); ax[1].axvspan(1, res["band_high_hz"], color="0.9", zorder=0); ax[1].set_title("mean source power spectrum (normalised)"); ax[1].set_xlabel("Hz"); ax[1].legend()
ax[2].plot(f, np.cumsum(mpsd), label="broadband (new)")
if ref: ax[2].plot(f, np.cumsum(mpsd_ref), label="ERP only")
ax[2].axvline(34, c="gray", ls=":"); ax[2].set_title("cumulative power share"); ax[2].set_xlabel("Hz"); ax[2].legend(); ax[2].set_xlim(0, 500)
fig.tight_layout(); fig.savefig(out / "fig_broadband_spectrum.png", dpi=120); plt.close(fig)

# ------------------------------------------------------------------ SNR
sys.path.insert(0, str(Path(a.repo) / "model_training")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import utl_data
import snr_range_patch
d = split_dir(a.root, a.split); eegs = [loadmat(d / "eeg" / "infdb" / f"{i}_eeg.mat", simplify_cells=True)["eeg_data"]["EEG"] for i in range(1, 21)]
meas = lambda s, x: 10 * np.log10((s ** 2).sum() / ((x - s) ** 2).sum())
np.random.seed(123)
fixed = [meas(e, utl_data.add_noise_snr(snr_db=5, signal=e, noise_type={"white": 1.0, "pink": 0.0})) for e in eegs]
assert np.allclose(fixed, 5.0, atol=1e-6), "the team's function does not give the requested fixed SNR"
snr_range_patch.install(a.snr_lo, a.snr_hi)
draws = np.array([[meas(e, utl_data.add_noise_snr(snr_db=10, signal=e, noise_type={"white": 1.0, "pink": 0.0})) for _ in range(400)] for e in eegs])
lo, hi = a.snr_lo, a.snr_hi
assert draws.min() >= lo - 1e-6 and draws.max() <= hi + 1e-6, (draws.min(), draws.max())
import os as _os
_spec = _os.environ.get("ESI_SNR_DIST", "uniform")
if _spec == "uniform":
    exp_mean, exp_std = (lo + hi) / 2, (hi - lo) / np.sqrt(12)
else:
    from scipy.stats import truncnorm
    _k, _mu, _sd = _spec.split(","); _mu, _sd = float(_mu), float(_sd)
    _m, _v = truncnorm((lo - _mu) / _sd, (hi - _mu) / _sd, loc=_mu, scale=_sd).stats(moments="mv"); exp_mean, exp_std = float(_m), float(np.sqrt(_v))
assert abs(draws.mean() - exp_mean) < 0.15 and abs(draws.std() - exp_std) < 0.15, (draws.mean(), draws.std(), exp_mean, exp_std)
assert all(len(np.unique(np.round(r, 6))) == 400 for r in draws), "SNR repeats between calls"
R["snr"] = dict(requested_range_db=[lo, hi], measured_min=float(draws.min()), measured_max=float(draws.max()), measured_mean=float(draws.mean()), measured_std=float(draws.std()), expected_std=float(exp_std), expected_mean=float(exp_mean), distribution=_spec,
                n_draws=int(draws.size), unpatched_function_fixed_snr_db=5.0)
fig, ax = plt.subplots(figsize=(5, 3)); ax.hist(draws.ravel(), bins=40); ax.set_xlabel("measured SNR of the noisy training sample [dB]"); ax.set_title(f"per-sample training SNR: {_spec} dB, [{lo}, {hi}]"); fig.tight_layout(); fig.savefig(out / "fig_training_snr.png", dpi=120)
(out / "broadband_checks.json").write_text(json.dumps(R, indent=1)); print("SNR:", json.dumps(R["snr"])); print("ALL CHECKS PASSED")
