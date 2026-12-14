"""Builds NMM_Spike_Dataset_Analysis_kaggle.ipynb (run: python make_notebook_nmm_spike_analysis.py).

Analyzes a subset of the previous team's pregenerated NMM spike library (not anything generated in
this repo): frequency-band analysis, spectral analysis, activation-pulse (spike waveform) analysis,
and noise analysis, all with plots, on Kaggle CPU.

Datasets (attach both as notebook input on Kaggle):
  https://www.kaggle.com/datasets/deshitha210173t/synthetic-nmm-spike-dataset
  https://www.kaggle.com/datasets/deshitha210173t/nmm-spike-metadata
"""
import json
C = []
def md(t): C.append(dict(cell_type="markdown", metadata={}, source=t.strip("\n").splitlines(True)))
def code(t): C.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t.strip("\n").splitlines(True)))

md("""
# NMM spike dataset: frequency band, spectral, activation-pulse & noise analysis (Kaggle, CPU)

Analyzes a **subset** of the previous team's pregenerated NMM spike library (not anything generated in
this session): `nmm_spikes/a<region_id>/nmm_<k>.mat`, the same raw-spike format
`save_spikes_.m`/`process_raw_nmm.m` produce -- each file is a `(500, 994)` array (1s @ 500 Hz, one
region elevated to spiking amplitude, the other 993 are quiet background).

**Before running**: Add both datasets as notebook input (no GPU needed, CPU is enough):
- `deshitha210173t/synthetic-nmm-spike-dataset` (51.6 GB, 964 region folders, ~33k spike files)
- `deshitha210173t/nmm-spike-metadata` (9.9 MB, `train_sample_source.mat` / `test_sample_source.mat`)

Then **Run All**.

| Step | What happens |
|---|---|
| 1 | locate the datasets under `/kaggle/input`, inspect the metadata files' contents |
| 2 | select `N_SAMPLES` spike files spread across as many distinct regions as possible |
| 3 | frequency-band analysis: delta/theta/alpha/beta/gamma/HFO power, elevated region vs background |
| 4 | spectral analysis: averaged PSD, a spectrogram, dominant-frequency distribution |
| 5 | activation-pulse analysis: peak amplitude / latency / width, aligned average waveform |
| 6 | noise analysis: background statistics, per-sample SNR vs the pipeline's 15 dB target, background whiteness |
| 7 | auto-generated interpretation summary, computed from this run's own numbers |

Only reads `N_SAMPLES` files out of the ~33k available -- the point is a representative subset, not
the whole 51 GB.
""")

code('''
import os, random, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import welch, spectrogram

N_SAMPLES = 200          # <-- the one number to change for a bigger/smaller subset
SEED = 0
FS_HZ = 500.0             # save_spikes_.m's 500-sample / 1s window, downsampled x4 from the 2000 Hz sim
random.seed(SEED); np.random.seed(SEED)

INPUT = Path("/kaggle/input")
SPIKE_ROOTS = list(INPUT.glob("*synthetic-nmm-spike-dataset*/nmm_spikes")) or list(INPUT.glob("*/nmm_spikes"))
META_ROOTS = list(INPUT.glob("*nmm-spike-metadata*")) or [p.parent for p in INPUT.glob("*/train_sample_source.mat")]
assert SPIKE_ROOTS, f"nmm_spikes/ not found under {INPUT} -- attach the synthetic-nmm-spike-dataset input"
assert META_ROOTS, f"metadata not found under {INPUT} -- attach the nmm-spike-metadata input"
SPIKES_DIR, META_DIR = SPIKE_ROOTS[0], META_ROOTS[0]
print("spikes:", SPIKES_DIR)
print("metadata:", META_DIR)

region_dirs = sorted([p for p in SPIKES_DIR.iterdir() if p.is_dir()], key=lambda p: int(p.name[1:]))
print(f"{len(region_dirs)} region folders present")
''')

md("## 1. Inspect the metadata files (schema unknown ahead of time -- print what's actually inside)")
code('''
for name in ("train_sample_source.mat", "test_sample_source.mat"):
    path = META_DIR / name
    if not path.is_file():
        print(name, "not found, skipping"); continue
    d = loadmat(str(path))
    print(name, "keys:")
    for k, v in d.items():
        if k.startswith("__"):
            continue
        print(f"   {k}: shape={getattr(v, 'shape', type(v))} dtype={getattr(v, 'dtype', '')}")
''')

md("## 2. Select a subset of spike samples, spread across distinct regions")
code('''
chosen_regions = random.sample(region_dirs, k=min(N_SAMPLES, len(region_dirs)))

samples = []   # list of dicts: region_id, data (500,994), elevated (500,), background (500,993)
for region_dir in chosen_regions:
    if len(samples) >= N_SAMPLES:
        break
    region_id = int(region_dir.name[1:])
    files = sorted(region_dir.glob("nmm_*.mat"))
    if not files:
        continue
    f = random.choice(files)
    try:
        d = loadmat(str(f))["data"].astype(np.float64)
    except Exception as e:
        warnings.warn(f"skipping {f}: {e}"); continue
    if region_id >= d.shape[1]:
        continue
    elevated = d[:, region_id]
    background = np.delete(d, region_id, axis=1)
    samples.append(dict(region_id=region_id, file=f.name, data=d, elevated=elevated, background=background))

print(f"loaded {len(samples)} / {N_SAMPLES} requested samples, spanning "
      f"{len(set(s['region_id'] for s in samples))} distinct regions")
print("sample data shape:", samples[0]["data"].shape, samples[0]["data"].dtype)
''')

md("""## 3. Frequency-band analysis

Standard EEG-style bands plus a high-frequency/"HFO" band (80-200 Hz), computed as each band's share
of total Welch PSD power -- separately for each sample's elevated (spiking) region and its background
regions (averaged over all 993 background channels per sample).""")
code('''
BANDS = [("delta", 0.5, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30),
         ("gamma", 30, 80), ("hfo (80-200 Hz)", 80, 200)]

def band_powers(sig, fs=FS_HZ):
    f, pxx = welch(sig, fs=fs, nperseg=min(256, len(sig)))
    total = pxx.sum()
    return {name: (pxx[(f >= lo) & (f <= hi)].sum() / total if total > 0 else np.nan) for name, lo, hi in BANDS}, f, pxx

elevated_band_fracs = defaultdict(list)
background_band_fracs = defaultdict(list)
for s in samples:
    bp, _, _ = band_powers(s["elevated"])
    for k, v in bp.items():
        elevated_band_fracs[k].append(v)
    bg_mean_sig = s["background"].mean(axis=1)
    bp_bg, _, _ = band_powers(bg_mean_sig)
    for k, v in bp_bg.items():
        background_band_fracs[k].append(v)

names = [b[0] for b in BANDS]
elev_means = [np.nanmean(elevated_band_fracs[n]) * 100 for n in names]
elev_stds = [np.nanstd(elevated_band_fracs[n]) * 100 for n in names]
bg_means = [np.nanmean(background_band_fracs[n]) * 100 for n in names]
bg_stds = [np.nanstd(background_band_fracs[n]) * 100 for n in names]

x = np.arange(len(names)); w = 0.35
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w/2, elev_means, w, yerr=elev_stds, capsize=3, label="elevated (spiking) region")
ax.bar(x + w/2, bg_means, w, yerr=bg_stds, capsize=3, label="background regions")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20)
ax.set_ylabel("% of total PSD power"); ax.set_title(f"Band-power distribution (mean +/- std over {len(samples)} samples)")
ax.legend(); plt.tight_layout(); plt.show()

for n, em, bm in zip(names, elev_means, bg_means):
    print(f"  {n:16s}  elevated={em:6.2f}%   background={bm:6.2f}%")
''')

md("""## 4. Spectral analysis

Averaged Welch PSD (elevated vs background) across the subset, one example spectrogram, and the
distribution of each sample's dominant frequency.""")
code('''
f_ref, _ = welch(samples[0]["elevated"], fs=FS_HZ, nperseg=min(256, len(samples[0]["elevated"])))
elev_psd_stack, bg_psd_stack, peak_freqs = [], [], []
for s in samples:
    _, pxx_e = welch(s["elevated"], fs=FS_HZ, nperseg=min(256, len(s["elevated"])))
    _, pxx_b = welch(s["background"].mean(axis=1), fs=FS_HZ, nperseg=min(256, len(s["elevated"])))
    elev_psd_stack.append(pxx_e); bg_psd_stack.append(pxx_b)
    peak_freqs.append(f_ref[np.argmax(pxx_e)])
elev_psd_stack, bg_psd_stack = np.array(elev_psd_stack), np.array(bg_psd_stack)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].semilogy(f_ref, elev_psd_stack.mean(0), label="elevated")
axes[0].fill_between(f_ref, elev_psd_stack.mean(0) - elev_psd_stack.std(0),
                      elev_psd_stack.mean(0) + elev_psd_stack.std(0), alpha=0.2)
axes[0].semilogy(f_ref, bg_psd_stack.mean(0), label="background")
axes[0].fill_between(f_ref, bg_psd_stack.mean(0) - bg_psd_stack.std(0),
                      bg_psd_stack.mean(0) + bg_psd_stack.std(0), alpha=0.2)
axes[0].set_xlabel("Hz"); axes[0].set_ylabel("PSD"); axes[0].set_title("Averaged PSD +/- std"); axes[0].legend()

fsp, tsp, Sxx = spectrogram(samples[0]["elevated"], fs=FS_HZ, nperseg=64, noverlap=48)
im = axes[1].pcolormesh(tsp, fsp, 10 * np.log10(Sxx + 1e-20), shading="gouraud")
axes[1].set_xlabel("s"); axes[1].set_ylabel("Hz"); axes[1].set_title(f"Spectrogram, example sample (region {samples[0]['region_id']})")
fig.colorbar(im, ax=axes[1], label="dB")

axes[2].hist(peak_freqs, bins=20)
axes[2].set_xlabel("dominant frequency (Hz)"); axes[2].set_ylabel("count"); axes[2].set_title("Dominant frequency per sample")
plt.tight_layout(); plt.show()

print(f"dominant frequency: mean={np.mean(peak_freqs):.2f} Hz  median={np.median(peak_freqs):.2f} Hz  "
      f"std={np.std(peak_freqs):.2f} Hz")
''')

md("""## 5. Activation-pulse (spike waveform) analysis

Per sample: peak amplitude above baseline, latency (when the peak occurs within the 1s window), and
pulse width (duration above half the peak's amplitude) -- plus all spikes aligned to their own peak
and averaged, to see the "canonical" waveform shape.""")
code('''
def pulse_stats(sig, fs=FS_HZ):
    baseline = np.median(sig)
    peak_idx = int(np.argmax(np.abs(sig - baseline)))
    amplitude = sig[peak_idx] - baseline
    half = baseline + 0.5 * amplitude
    above = (sig - baseline) * np.sign(amplitude) >= 0.5 * abs(amplitude)
    # longest run of `above` containing peak_idx
    i = peak_idx
    while i > 0 and above[i - 1]:
        i -= 1
    j = peak_idx
    while j < len(sig) - 1 and above[j + 1]:
        j += 1
    width_ms = (j - i + 1) / fs * 1000
    return dict(amplitude=amplitude, latency_ms=peak_idx / fs * 1000, width_ms=width_ms, peak_idx=peak_idx)

pulses = [pulse_stats(s["elevated"]) for s in samples]
amplitudes = [p["amplitude"] for p in pulses]
latencies = [p["latency_ms"] for p in pulses]
widths = [p["width_ms"] for p in pulses]

half_win = 150   # samples either side of the peak, for alignment (300 samples = 600ms)
aligned = []
for s, p in zip(samples, pulses):
    pk = p["peak_idx"]
    if pk - half_win < 0 or pk + half_win >= len(s["elevated"]):
        continue
    seg = s["elevated"][pk - half_win: pk + half_win]
    aligned.append(seg - np.median(seg))
aligned = np.array(aligned)
t_ms = (np.arange(-half_win, half_win) / FS_HZ) * 1000

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
axes[0].hist(amplitudes, bins=20); axes[0].set_title("Peak amplitude"); axes[0].set_xlabel("amplitude (model units)")
axes[1].hist(latencies, bins=20); axes[1].set_title("Latency within 1s window"); axes[1].set_xlabel("ms")
axes[2].hist(widths, bins=20); axes[2].set_title("Pulse width (half-max)"); axes[2].set_xlabel("ms")
axes[3].plot(t_ms, aligned.mean(0), lw=2, label="mean")
axes[3].fill_between(t_ms, aligned.mean(0) - aligned.std(0), aligned.mean(0) + aligned.std(0), alpha=0.2, label="+/- std")
axes[3].set_title(f"Aligned average waveform (n={len(aligned)})"); axes[3].set_xlabel("ms from peak"); axes[3].legend()
plt.tight_layout(); plt.show()

print(f"amplitude: mean={np.mean(amplitudes):.2f} std={np.std(amplitudes):.2f}")
print(f"latency:   mean={np.mean(latencies):.1f}ms std={np.std(latencies):.1f}ms (window is 0-1000ms)")
print(f"width:     mean={np.mean(widths):.1f}ms std={np.std(widths):.1f}ms")
''')

md("""## 6. Noise analysis

Background-region statistics, each sample's empirical SNR (elevated vs background power) against the
pipeline's 15 dB target, and a background autocorrelation check (is it close to white noise, or does it
carry its own structure from the network coupling?).""")
code('''
bg_means_amp = [s["background"].mean() for s in samples]
bg_stds_amp = [s["background"].std() for s in samples]

def snr_db(elevated, background):
    ps = np.mean((elevated - elevated.mean()) ** 2)
    pn = np.mean((background - background.mean()) ** 2)
    return 10 * np.log10(ps / pn) if pn > 0 else np.nan

snrs = [snr_db(s["elevated"], s["background"]) for s in samples]

ref = samples[0]["background"][:, 0]
ref = ref - ref.mean()
acf = np.correlate(ref, ref, mode="full")[len(ref) - 1:]
acf /= acf[0]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].hist(bg_stds_amp, bins=20); axes[0].set_title("Background std per sample"); axes[0].set_xlabel("amplitude (model units)")
axes[1].hist(snrs, bins=20); axes[1].axvline(15, color="red", linestyle="--", label="pipeline target (15 dB)")
axes[1].set_title("Empirical SNR (elevated vs background)"); axes[1].set_xlabel("dB"); axes[1].legend()
axes[2].plot(np.arange(len(acf)) / FS_HZ * 1000, acf)
axes[2].axhline(0, color="gray", lw=0.5); axes[2].set_title("Background autocorrelation, example sample")
axes[2].set_xlabel("lag (ms)"); axes[2].set_ylabel("normalized ACF")
plt.tight_layout(); plt.show()

print(f"background amplitude std: mean={np.mean(bg_stds_amp):.3f} std={np.std(bg_stds_amp):.3f}")
print(f"empirical SNR: mean={np.nanmean(snrs):.2f} dB  median={np.nanmedian(snrs):.2f} dB  "
      f"(pipeline's target_SNR passed to find_alpha.m/rescale_nmm_channel.m is 15 dB)")
''')

md("## 7. Summary (auto-generated from this run's own numbers)")
code('''
dominant_band_elev = names[int(np.argmax(elev_means))]
dominant_band_bg = names[int(np.argmax(bg_means))]

print(f"""
Subset analyzed: {len(samples)} spike samples across {len(set(s['region_id'] for s in samples))} distinct regions.

FREQUENCY / SPECTRAL
  - Elevated (spiking) region's power is dominated by the "{dominant_band_elev}" band
    ({elev_means[names.index(dominant_band_elev)]:.1f}% of its PSD); background regions are dominated by
    "{dominant_band_bg}" ({bg_means[names.index(dominant_band_bg)]:.1f}%).
  - Mean dominant frequency across samples: {np.mean(peak_freqs):.1f} Hz.
  - HFO band (80-200 Hz) share: elevated={elev_means[names.index("hfo (80-200 Hz)")]:.3f}%,
    background={bg_means[names.index("hfo (80-200 Hz)")]:.3f}% -- this NMM method has no mechanism that
    produces real 80-200 Hz ripples, so both should be near the noise floor regardless of sample count.

ACTIVATION PULSE
  - Peak amplitude: {np.mean(amplitudes):.1f} +/- {np.std(amplitudes):.1f} (model units).
  - Latency within the 1s window: {np.mean(latencies):.0f} +/- {np.std(latencies):.0f} ms.
  - Pulse half-max width: {np.mean(widths):.0f} +/- {np.std(widths):.0f} ms.

NOISE
  - Background amplitude std: {np.mean(bg_stds_amp):.3f} +/- {np.std(bg_stds_amp):.3f}.
  - Empirical SNR: {np.nanmean(snrs):.1f} dB (pipeline's target is 15 dB) --
    {"close to" if abs(np.nanmean(snrs) - 15) < 3 else "notably different from"} the intended target.
""")
''')

nb = dict(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
json.dump(nb, open("NMM_Spike_Dataset_Analysis_kaggle.ipynb", "w", encoding="utf-8"), indent=1); print("written")
