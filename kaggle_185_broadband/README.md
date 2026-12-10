# kaggle_185_broadband — ViT-ESI (185 electrodes) with broadband (1–300 Hz) sources and random training SNR 5–15 dB

Open `ViTESI_185_broadband_snr5_15_kaggle.ipynb` on Kaggle (Accelerator **GPU T4 x2**, Internet **On**) and **Run All**. Everything is embedded in the notebook (the helper files below are written by it), nothing has to be pushed to GitHub.

| File | Role |
|------|------|
| `make_broadband_generator.py` | builds the broadband generator from the team's `simu_extended_source.py` / `utils.py` by exact-match replacements (stops if the team's file differs); the team's files are not edited |
| `snr_range_patch.py` | training noise: SNR ~ U(5, 15) dB, new draw for every sample every time it is loaded (the team's noise function is called unchanged with the drawn value) |
| `train_bb.py` | wrapper of `kaggle_185/train_185.py` that installs the SNR patch (also in the second DDP process) |
| `verify_broadband.py` | checks of the data (EEG = leadfield @ sources, spectrum before/after) and of the SNR draws |
| `make_notebook_bb.py` | builds the notebook from `kaggle_185/ViTESI_185_pipeline_kaggle.ipynb` |

Source waveform: `s(t) = A * env(t) * (1 + q(t))`; `env` = the team's Gaussian ERP (unchanged); `q` = unit-variance white noise, zero-phase Butterworth band-pass 1–300 Hz (order 4, `sosfiltfilt`, padded by 500 samples and cropped), one `q` per patch.
Everything else (sizes 8000/2000, seeds 0/1, 100 epochs, batch 32 per GPU x 2, 16-mixed, 4 workers, cosine loss, ViT 256-6-8-512, best-validation weights) is the previous 185-electrode run. Test: the same 2000 samples at 5, 10 and 15 dB.
