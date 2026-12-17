"""Training noise with a different SNR for every sample and every time it is loaded.  Distribution (env ESI_SNR_DIST): 'uniform' = U(lo, hi), 'normal,mu,sd' = normal(mu, sd) TRUNCATED to [lo, hi] by redrawing
(no clipping, so no pile-up at the limits).
The team's EsiDatasetds_new.__getitem__ calls utl_data.add_noise_snr(snr_db=<fixed int>, signal=eeg, ...) once per loaded sample (once per sample per epoch); install(lo, hi) replaces it by a wrapper that ignores the fixed value,
draws snr from the distribution (float, dB; numpy global RNG, seeded differently in every DataLoader worker) and calls the team's function unchanged (white Gaussian noise, norm-based SNR of the whole 75 x 500 matrix).
Nothing is changed for testing: eval.py does not call install().
"""
import os
import numpy as np

_STATE = {}


def _sampler(lo, hi):
    spec = os.environ.get("ESI_SNR_DIST", "uniform")
    if spec == "uniform":
        return (lambda: float(np.random.uniform(lo, hi))), f"U({lo}, {hi})"
    kind, mu, sd = spec.split(",")
    assert kind == "normal"
    mu, sd = float(mu), float(sd)

    def draw():
        while True:                          # truncated normal by rejection
            x = float(np.random.normal(mu, sd))
            if lo <= x <= hi:
                return x
    return draw, f"N({mu}, {sd}) truncated to [{lo}, {hi}]"


def install(lo: float, hi: float):
    from load_data import utl_data
    if "orig" in _STATE:
        return
    assert lo < hi
    orig = utl_data.add_noise_snr
    draw, desc = _sampler(lo, hi)
    _STATE.update(orig=orig, lo=lo, hi=hi)

    def add_noise_snr(snr_db, signal, noise_type={"white": 1.0}, return_noise=False):
        snr = draw()
        _STATE["last"] = snr
        return orig(snr_db=snr, signal=signal, noise_type=noise_type, return_noise=return_noise)

    utl_data.add_noise_snr = add_noise_snr
    print(f"[snr_range_patch] training SNR ~ {desc} dB, new draw for every sample every time it is loaded", flush=True)
