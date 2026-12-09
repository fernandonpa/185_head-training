# SEREEGA HFO test set (80-200 Hz sources): TH-DeepSIF vs ViT-ESI

Question: how do the models behave when the SEREEGA source signal is in the HFO band (80-200 Hz) instead of the slow ERP bump used for our training?

- `make_hfo_generator.py` builds a patched COPY of `data_generation/sereega/simu_extended_source.py` (the original files are not modified). Only the temporal signal changes:
  `s(t) = ampl * exp(-0.5((t-c)/sigma)^2) * sin(2 pi f (t-c) + phase)`, sigma = width/6 (width 100 ms), `f` uniform in 80-200 Hz and phase uniform once per patch.
  Patch geometry, orders, number of patches (1-4), amplitude falloff inside the patch, leadfield (75 electrodes), 1000 Hz, 500 samples: as in the original.
- `eval_hfo_test.py`: evaluates TH-DeepSIF (released weights), ViT-ESI ours, ViT-ESI previous team (and DeepSIF if given) on this set, inputs "wide" and "band" (80-240 Hz), white noise at 5 and 15 dB.
- `TH_DeepSIF_ViTESI_HFO_SEREEGA_kaggle.ipynb` (built by `make_notebook_hfo.py`): self-contained Kaggle notebook for 2 x T4 (no new push needed: it embeds the two scripts above; it clones the repo for weights, anatomy and the TH-DeepSIF network code).
No model is trained or changed. Not pushed to the repo.
