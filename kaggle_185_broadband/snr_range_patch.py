"""Training noise with a different SNR for every sample and every time it is loaded (uniform in [lo, hi] dB).

The team's EsiDatasetds_new.__getitem__ calls  utl_data.add_noise_snr(snr_db=<fixed int>, signal=eeg, noise_type=...)  once per loaded sample, i.e. once per sample per epoch.
install(lo, hi) replaces utl_data.add_noise_snr by a wrapper that ignores the fixed value, draws snr ~ U(lo, hi) (float, dB; numpy global RNG, which PyTorch
seeds differently in every DataLoader worker) and calls the team's function unchanged with it.  The noise model itself (white Gaussian, norm-based SNR =
10 log10(|signal|^2 / |noise|^2) of the whole 185 x 500 matrix) is the team's.  Nothing is changed for testing: eval.py does not call install().
"""
import numpy as np

_STATE = {}


def install(lo: float, hi: float):
    from load_data import utl_data
    if "orig" in _STATE:
        return
    assert lo < hi
    orig = utl_data.add_noise_snr
    _STATE.update(orig=orig, lo=lo, hi=hi)

    def add_noise_snr(snr_db, signal, noise_type={"white": 1.0}, return_noise=False):
        snr = float(np.random.uniform(lo, hi))
        _STATE["last"] = snr
        return orig(snr_db=snr, signal=signal, noise_type=noise_type, return_noise=return_noise)

    utl_data.add_noise_snr = add_noise_snr
    print(f"[snr_range_patch] training SNR ~ U({lo}, {hi}) dB, new draw for every sample every time it is loaded", flush=True)
