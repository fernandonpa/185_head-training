# electrode_token: pool, layouts, source store, on-the-fly dataset

- `layouts.py`: `Pool` (256 rows) and `LayoutSampler` (random 35 %, real layouts 25 %, patch removed 20 %, spatially even 20 %; size log-uniform 19-256).
- `sources.py`: compact store of the SEREEGA sources (float16, about 0.13 MB per sample); `python -m electrode_token.sources <simu folder> <n> <out.npz>`.
- `data.py`: `ElectrodeTokenDataset` (new layout and SNR 5-15 dB at every call; EEG = G(layout) @ S, then the noise / range / linear normalisation of EsiDatasetds_new) and `collate` (padding + mask).
- `test_loader.py`: `python -m electrode_token.test_loader <SEREEGA root> <split name> <n>` (run from `model_training/`).
- `team_metrics.py`: the metrics of the team's `eval.py` for one sample (localisation error mm, time error ms, nMSE, AUC, PSNR dB; GFP scaling, order-2 evaluation zone, overlap rule); `test_team_metrics.py` checks them on synthetic sources. `evaluate_sim.py` writes them next to the peak metrics for the first `--n_full` (default 200) sources of every (layout set, SNR); the store made by `sources.py` now also keeps the seeds and patches they need (regenerate old stores).
