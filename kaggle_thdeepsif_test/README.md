# TH-DeepSIF vs ViT-ESI (ours and the previous team's) on the SEREEGA test set (75 electrodes, seed 1), Kaggle 2 x T4

`TH_DeepSIF_vs_ViTESI_75_kaggle.ipynb` generates the 2000-sample SEREEGA test set (the team's generator, seed 1, 75-electrode leadfield, 1-4 patches, 500 samples at 1000 Hz, 5 dB white noise) and tests the models on exactly the same noisy EEG:

| model | weights |
|---|---|
| TH-DeepSIF (Rong et al. 2026) | official release v1.0.0 (`model_weights.pt`, 126.6 MB, too large for this repo: downloaded by the notebook) |
| ViT-ESI 75 (ours, 6000 training samples) | `weights/ours_VIT_model.zip` (14 MB, in this repo) |
| ViT-ESI 75 (previous team, original) | `weights/previous_team_VIT_model.pt` (14 MB, in this repo) |

Our DeepSIF 75 was evaluated before and is not run again (`eval_sereega_test.py --deepsif` evaluates it if its weights are given). No dataset has to be attached. Settings: Accelerator GPU T4 x2, Internet On. Then Run All (`QUICK_TEST = True` in the first cell = 64 samples).

* `eval_sereega_test.py` runs in two processes, one per GPU (every second sample each) and writes per-sample metrics: the team's `eval.py` metrics (localisation error, time error, nMSE, AUC, PSNR) and TH-DeepSIF's Otsu metrics (precision, sensitivity, symmetric localisation error).
* `thdeepsif_network.py` is the authors' network (`bfinl/TH-DeepSIF`, BSD-3-Clause-Clear, licence in `THDEEPSIF_LICENSE.txt`).
* The results are printed for all samples and separately for 1, 2, 3 and 4 patches (every metric, mean and median, number of samples) and saved in `results_by_number_of_patches.csv`.
* `make_notebook.py` regenerates the notebook.

Notes for reading the results
* TH-DeepSIF was trained on 1 or 2 sources (NMM-simulated high-frequency oscillations, 500 Hz); the 1- and 2-patch rows are the fair comparison for it, the 3- and 4-patch samples are outside its training range.
* TH-DeepSIF input: the 1000 Hz sample is low-pass filtered and decimated to 500 Hz (250 samples), then the preprocessing of its own loader (time-mean and channel-mean removal, divide by the maximum); its output is interpolated back to 500 time points.
* The 75-electrode leadfield of this repo equals TH-DeepSIF's `fwd_small` with the `--inv_lfd 1` sign convention of its README (21 regions flipped), so both use the same head model.

## Second notebook: ViT-ESI on the TH-DeepSIF simulated trials

`TH_DeepSIF_data_validation_kaggle.ipynb` evaluates our ViT-ESI and the previous team's ViT-ESI on the 2 x 1000 simulated trials published with TH-DeepSIF (figshare 10.6084/m9.figshare.33496762; Jansen-Rit neural-mass sources, not SEREEGA), stored as the Kaggle dataset `praneethanjana/th-deepsif-validation-data` (add it as an input; GPU T4 x2, Internet On). Code: `eval_thdeepsif_data.py` (one process per GPU).

* The deposit has only the source activity; the scalp EEG is rebuilt like the authors' loader (`HFOEEGBuildEvalJR`): leadfield x sources, per-channel 1/f noise at the trial SNR, average reference, max normalisation, three input versions: "wide" (unfiltered), "band" (80-240 Hz) and "low" (1-20 Hz, the band our models were trained on), 450 samples at 500 Hz. The interictal spike the authors add to half of the trials is not reproduced (their source bank is not published).
* The ViT-ESI models need 500 samples at 1000 Hz: the EEG is up-sampled x2 and a 500-sample window centred on the source peak is used.
* Metrics: the authors' (Otsu region, precision, sensitivity, localisation error) and the team's (localisation error, time error, nMSE, AUC, PSNR), per condition (single / two source) and per SNR (5, 10, 15, 20 dB), mean and median.
* TH-DeepSIF is also run once as a reference to check the rebuilt pipeline (paper: about 5 mm single source, 9 mm two source).
