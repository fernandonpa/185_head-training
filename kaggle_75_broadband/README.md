# kaggle_75_broadband — ViT-ESI with the original 75 electrodes (TH-DeepSIF's set), broadband sources, random SNR; validation on the TH-DeepSIF data; TH-DeepSIF validation

Both notebooks run on Kaggle (Accelerator **GPU T4 x2**, Internet **On**) and embed their helper files, so nothing has to be pushed to GitHub (the repository `fernandonpa/185_head-training`, branch `main`, is cloned for the team's code, the anatomy files and the weights of the older ViT-ESI models).

| File | Role |
|---|---|
| `ViTESI_75_broadband_snr5_15_kaggle.ipynb` | **Notebook 1.** Generate (SEREEGA, 75 electrodes, broadband 1-300 Hz sources, seeds 0 / 1, 8000 / 2000) -> train (random SNR 5-15 dB per sample, 100 epochs, 2 x T4) -> test at 5 / 10 / 15 dB -> **validation on the TH-DeepSIF simulated trials without band filter and with an 80-200 Hz band-pass (both GPUs)** -> figures -> zip. Attach the Kaggle dataset `praneethanjana/th-deepsif-validation-data` (step 5; if it is missing the step is skipped with a warning). |
| `TH_DeepSIF_75_validation_bb_kaggle.ipynb` | **Notebook 2.** TH-DeepSIF (released weights, downloaded from the authors' GitHub release) on (1) the test set of the new ViT-ESI (same generator and seed 1, 5 / 10 / 15 dB) and (2) its own simulated trials, each unfiltered and 80-200 Hz band-passed, on both GPUs. Needs the same Kaggle dataset. |
| `eval_thdata_bb.py` | evaluation on the TH-DeepSIF trials (EEG rebuilt like the authors' loader; inputs "no band filter" / "band 80-200 Hz"; any number of ViT-ESI weights `--model NAME=PATH` and TH-DeepSIF `--th_weights`; one process per GPU = `--shard k --nshards 2`) |
| `eval_th_sereega_bb.py` | TH-DeepSIF on the compact source store of the SEREEGA test set (white noise at `--snr`, unfiltered / band-passed 80-200 Hz at 1000 Hz, then the TH-DeepSIF loader) |
| `make_notebook_75_bb.py`, `make_notebook_th_bb.py` | regenerate the notebooks (notebook 1 is derived from `kaggle_185_broadband/`) |

Same settings as the 185-electrode broadband run (`kaggle_185_broadband/`): 8000 training samples (seed 0), 2000 test samples (seed 1), 100 epochs, Adam lr 1e-3, cosine loss, ViT 256-6-8-512 dropout 0.1, 32 samples per GPU x 2, 16-bit mixed precision, 4 workers per GPU, 20 % validation, best-validation weights. Only the electrode set differs: `anatomy/leadfield_75_20k.mat` (not average-referenced, EEG = leadfield @ sources) and `anatomy/electrode_75.mat` (profile `75` of `kaggle_185/config_185.py`).

Local checks (CPU, the repository as Kaggle clones it): 75-electrode broadband generation and the data checks (EEG = leadfield @ sources, median 99 %-power frequency 295 Hz, >34 Hz share 0.45), 1 epoch of training with the SNR patch, test with `eval_185.py`; both evaluation scripts with random weights and a synthetic TH-DeepSIF-style data set (only the code paths: no real result).
