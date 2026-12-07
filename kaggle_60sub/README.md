# Kaggle notebooks, 60-electrode configuration

Four notebooks, same settings as the final 185-electrode runs (only the leadfield, electrodes and noise model change):
- `ViTESI_60sub_pipeline_kaggle.ipynb`: 8000 train / 2000 test, SNR 10 dB, 100 epochs, Adam 1e-3, cosine loss, ViT 256-6-8-512, 16-mixed, batch 32/GPU x 2.
- `DeepSIF_60sub_pipeline_kaggle.ipynb`, `CNN1D_60sub_pipeline_kaggle.ipynb`, `LSTM_60sub_pipeline_kaggle.ipynb`: global batch 64, 32-true.

They call the shared `kaggle_185/*.py` scripts with `ESI_PIPELINE = "60sub"`.
Regenerate with `python kaggle_60sub/make_notebooks_60sub.py`.

Requirement: the repo cloned by the notebook must contain `anatomy/leadfield_60sub_20k.mat`, `anatomy/electrode_60sub.mat`,
`anatomy/noise_model_60sub.mat`, the updated `kaggle_185/` (60sub profile) and `headmodel_60sub/`.
