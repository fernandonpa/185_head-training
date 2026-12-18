**Baselines:** `CNN1D_75_broadband_newmetrics_kaggle.ipynb` and `LSTM_75_broadband_newmetrics_kaggle.ipynb` = the DeepSIF notebook with the team's 1D-CNN / LSTM (same data, noise, whole-window metrics, TH-DeepSIF trials); built by `make_notebook_baselines.py`; the evaluation scripts take `--arch vit|deepsif|cnn1d|lstm`.

**DeepSIF:** `DeepSIF_75_broadband_newmetrics_kaggle.ipynb` = the final ViT-ESI notebook with the model replaced by the team's DeepSIF (same data, same noise, same whole-window metrics, same TH-DeepSIF trials); built by `make_notebook_deepsif.py`; the evaluation scripts take `--arch vit|deepsif`.

**Final architecture:** `ViTESI_75_broadband_newmetrics_kaggle.ipynb` = the original broadband notebook (embedded helper files, one cell per step) with the evaluation replaced by the final whole-window metrics (built by `make_notebook_orig_newmetrics.py`; upper source frequency = `BB_HIGH_HZ`, uniform 5-15 dB training noise).

# kaggle_75_final: final ViT-ESI (75 electrodes) data generation, training and evaluation

Notebook with ONE variable (the upper source frequency): `ViTESI_75_bb_variable_kaggle.ipynb` (`BB_HIGH_HZ`, default 350; built by `make_notebook_variable.py`; shows the commands of every step like the original broadband notebook; uniform 5-15 dB noise; everything else from `pipeline.DEFAULTS`; results in `results_75_bb<BB_HIGH_HZ>_uniform/`).

Older notebooks (settings + one call per step; built by `make_notebook_final.py`): `ViTESI_75_final_bb250_bell_kaggle.ipynb` (training SNR N(10, 4.5) dB truncated to 5-15 dB) and `ViTESI_75_final_bb250_uniform_kaggle.ipynb` (training SNR uniform 5-15 dB, the previous broadband noise method; results in `results_75_final_uniform/`). All code is in this folder:

| file | what it does |
|---|---|
| `pipeline.py` | the steps called by the notebook: environment, configuration check, data generation, checks, training, test evaluation, TH-DeepSIF validation, figures, zip |
| `snr_range_patch.py` | per-sample training SNR (new draw at every load): `ESI_SNR_DIST` = `uniform` or `normal,mu,sd` truncated to [lo, hi] by redrawing (final: `normal,10,4.5`, 5-15 dB) |
| `train_bb.py` | the team's `main_train.py` through a wrapper that installs the SNR sampler (also in the second DDP process) |
| `verify_broadband.py` | checks of the broadband data and of the training-SNR distribution (mean and std of the chosen distribution) |
| `esi_final_metrics.py` | whole-window evaluation of one estimate: Otsu symmetric LE (TH-DeepSIF), Otsu precision / recall, AUC, AUPRC, Wasserstein-1 and skill, peak distance, energy fraction |
| `esi_eval_final.py` | simulated test set (seed 1): ViT-ESI and sLORETA at one test SNR (sharded) |
| `eval_thdata_final.py` | simulated trials of TH-DeepSIF (single / two sources), same metrics, without band filter and with a band-pass |
| `esi_metrics.py`, `esi_geo.py`, `esi_stats.py` | evaluation-protocol metrics, cortical graph distances (built from `anatomy/`), bootstrap statistics |

Final data generation = the previous broadband generator (`kaggle_185_broadband/make_broadband_generator.py`) with two changes: upper source frequency 250 Hz (was 300) and training SNR normal(10, 4.5) dB truncated to 5-15 dB (was uniform 5-15).
Evaluation: one map per sample = whole time window (max |J| over the 500 samples per region), truth = union of the true patches.
