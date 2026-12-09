"""Python port of find_spike_time.m + the spike-selection/SNR-scaling logic from process_raw_nmm.m
(find_alpha.m, rescale_nmm_channel.m), so a region's spike samples can be extracted directly from the
GPU-simulated array in memory -- no MATLAB, no intermediate raw .mat files on disk.

Kept deliberately index-equivalent to the MATLAB originals (same thresholds, same window sizes), not
reformulated, so results are the same algorithm just running in Python. See generate_nmm_samples_gpu.py
for how this is used.
"""
from __future__ import annotations

import numpy as np

SPIKE_THRESHOLD = 8.0
MIN_SPIKE_GAP = 100
SAMPLE_WINDOW = 500          # samples per extracted spike (same grid used for training samples)
SNR_WINDOW_HALF = 100        # find_alpha.m's "spike_ind" half-window (-99..+100 -> 200 samples)
RESCALE_HALF = 250           # rescale_nmm_channel.m's "-249..+250" window (500 samples)


def find_spike_time(nmm: np.ndarray, threshold: float = SPIKE_THRESHOLD, min_gap: int = MIN_SPIKE_GAP) -> tuple[np.ndarray, np.ndarray]:
    """Port of find_spike_time.m. nmm: (time, channel). Returns (spike_time, spike_chan), both 0-indexed."""
    spikes_nmm = nmm.copy()
    spikes_nmm[nmm < threshold] = 0
    is_max = np.zeros_like(spikes_nmm, dtype=bool)
    is_max[1:-1] = (spikes_nmm[1:-1] > spikes_nmm[:-2]) & (spikes_nmm[1:-1] > spikes_nmm[2:]) & (spikes_nmm[1:-1] > 0)
    spike_time, spike_chan = np.nonzero(is_max)
    order = np.argsort(spike_time)
    spike_time, spike_chan = spike_time[order], spike_chan[order]
    keep = (spike_time - 249 > 0) & (spike_time + 500 < nmm.shape[0])
    gap_ok = np.ones_like(spike_time, dtype=bool)
    gap_ok[1:] = np.diff(spike_time) > min_gap
    keep &= gap_ok
    return spike_time[keep], spike_chan[keep]


def _retained_spike_times(nmm: np.ndarray, region_id: int) -> np.ndarray:
    """rule1 (spike is in `region_id`) + rule2 (no other region's spike falls in this spike's extraction
    window), as in process_raw_nmm.m."""
    spike_time, spike_chan = find_spike_time(nmm)
    own = spike_time[spike_chan == region_id]
    other = spike_time[spike_chan != region_id]
    if own.size == 0:
        return own
    starts = (own // SAMPLE_WINDOW) * SAMPLE_WINDOW
    other_set = set(other.tolist())
    keep = np.array([not any((s - 200 + k) in other_set for k in range(900)) for s in starts])
    return own[keep]


def _snr_scale_factor(nmm: np.ndarray, region_id: int, spike_times: np.ndarray, fwd: np.ndarray, target_snr_db: float) -> float:
    """Port of find_alpha.m: the factor that scales region_id's channel to `target_snr_db` against the
    rest of the brain projected through the leadfield `fwd` (n_sensor, n_regions)."""
    idx = np.clip(
        (spike_times[:, None] + np.arange(-(SNR_WINDOW_HALF - 1), SNR_WINDOW_HALF + 1)[None, :]).ravel(),
        0, nmm.shape[0] - 1,
    )
    sig_eeg = (fwd[:, [region_id]] @ nmm[:, [region_id]].T).T          # (time, n_sensor)
    sig_eeg_rm = sig_eeg - sig_eeg.mean(axis=0)
    others = [c for c in range(nmm.shape[1]) if c != region_id]
    noise_eeg = (fwd[:, others] @ nmm[:, others].T).T
    noise_eeg_rm = noise_eeg - noise_eeg.mean(axis=0)

    Ps = np.sum(sig_eeg_rm[idx] ** 2) / len(idx)
    Pn = np.sum(noise_eeg_rm[idx] ** 2) / len(idx)
    return float(np.sqrt((10 ** (target_snr_db / 10.0)) * Pn / Ps))


def _rescale_region_channel(nmm: np.ndarray, region_id: int, spike_times: np.ndarray, alpha: float) -> np.ndarray:
    """Port of rescale_nmm_channel.m: scale only the 'active' part of each spike waveform (between the
    quiet periods before and after it) in `region_id`'s own channel, by `alpha`."""
    col_mean = nmm.mean(axis=0)
    out = nmm - col_mean
    for s in spike_times:
        lo, hi = s - RESCALE_HALF + 1, s + RESCALE_HALF + 1   # 500 samples, matches MATLAB's -249..+250
        if lo < 0 or hi > out.shape[0]:
            continue
        sig = out[lo:hi, region_id].copy()

        thre = 0.1
        for _ in range(200):   # safety cap; MATLAB's while loop grows thre until it finds a boundary
            small = np.nonzero(np.abs(sig) < thre)[0]
            small = small[(small <= 450) & (small >= 50)]
            start_candidates = small[small < 250]
            if start_candidates.size:
                start_sig = int(start_candidates[-1])
                break
            thre += 0.05
        else:
            start_sig = 0

        min_ind = int(np.argmin(sig[300:400])) + 300
        thre2 = thre
        for _ in range(200):
            small = np.nonzero(np.abs(sig) < thre2)[0]
            small = small[(small <= 450) & (small >= 50)]
            end_candidates = small[small > min_ind]
            if end_candidates.size:
                end_sig = int(end_candidates[0])
                break
            thre2 += 0.05
        else:
            end_sig = len(sig) - 1

        sig[start_sig:end_sig + 1] *= alpha
        out[lo:hi, region_id] = sig
    return out + col_mean


def extract_region_spikes(nmm: np.ndarray, region_id: int, fwd: np.ndarray, target_snr_db: float = 15.0) -> list[np.ndarray]:
    """nmm: (time, 994) one region's downsampled chunk (or several chunks concatenated), with `region_id`
    elevated. Returns a list of (500, 994) float32 arrays, one per usable, SNR-rescaled spike -- the exact
    data save_spikes_.m writes, computed without MATLAB or an intermediate raw .mat file.
    """
    spike_times = _retained_spike_times(nmm, region_id)
    if spike_times.size == 0:
        return []
    alpha = _snr_scale_factor(nmm, region_id, spike_times, fwd, target_snr_db)
    scaled = _rescale_region_channel(nmm, region_id, spike_times, alpha)

    out = []
    for s in spike_times:
        start = (s // SAMPLE_WINDOW) * SAMPLE_WINDOW
        if start + SAMPLE_WINDOW > scaled.shape[0]:
            continue
        out.append(scaled[start:start + SAMPLE_WINDOW, :].astype(np.float32))
    return out
