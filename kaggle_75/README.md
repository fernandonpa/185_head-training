# ViT-ESI with the original 75 electrodes on Kaggle (data generated inside the notebook)

`ViTESI_75_pipeline_kaggle.ipynb` = the fully automatic pipeline of `kaggle_185/` (clone repo -> generate SEREEGA data -> train ViT-ESI on 2 x T4 -> test with the team's `eval.py` -> figures -> zip) with the **previous team's original 75-electrode configuration** (profile `75` of `kaggle_185/config_185.py`):

| item | value |
|---|---|
| leadfield | `anatomy/leadfield_75_20k.mat` (75 x 994, key `fwd`; unchanged, md5 6d1cabf4d68f, the file used for all the team's training) |
| electrodes | `anatomy/electrode_75.mat` (10-10 montage: Fp1, F7, T7, T9, P7, O1, ...) |
| data | SEREEGA, 500 samples at 1000 Hz, 1-4 patches of order 1-4, generated as `leadfield @ sources` (not re-referenced, as in the team's training) |
| training | ViT-ESI 256 / 6 layers / 8 heads / MLP 512, cosine loss, linear scaler, 5 dB white noise, 100 epochs, validation share 0.2 |

**Changing the sizes**: edit `N_TRAIN` and `N_TEST` in the settings cell (defaults 6000 and 2000); nothing else has to be touched. `QUICK_TEST = True` runs the whole pipeline on 60 / 20 samples for 2 epochs.
Needs on Kaggle: Accelerator GPU T4 x2, Internet On, no dataset attached. The repository on GitHub must contain this folder and the `75` profile of `kaggle_185/config_185.py`.
The results zip (`results_75.zip`) holds the weights `models/best_val_model.pt` (input `(batch, 75, 500)`, channel order = `reference/electrode_75.mat`) for the real-data validation (`model_training/predict/eval_real_vit.py`).
`make_notebook_75.py` regenerates the notebook from the 185 one.
