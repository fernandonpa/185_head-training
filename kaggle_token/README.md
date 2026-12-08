# Kaggle notebook: electrode-token ViT-ESI

`ViTESI_electrode_token_pipeline_kaggle.ipynb` (regenerate with `python kaggle_token/make_notebook_token.py`): generate 8000 + 2000 SEREEGA sources -> compact source file (EEG deleted) -> train on random layouts (19-256 of the 256-electrode pool, 5-15 dB) -> test on held-out layouts -> figures and zip.
The cloned repository must contain `anatomy/pool_256.npz`, `anatomy/pool_testnets.npz`, `model_training/electrode_token/`, `headmodel_pool/` and `kaggle_185/`. Estimated run time on T4 x2: about 1.3-2.3 h (see the notebook's first cell).
Real-data check (local): `python -m electrode_token.validate_real --ckpt results_token/training/models/best_val_model.pt --out DIR` from `model_training/`.

Large training sets: step 2 of the notebook generates the sources in chunks of 2000 (`kaggle_token/generate_store_chunk.py`: generate, keep the compact source store, delete the chunk), each chunk with its own seed (`SEED_TRAIN + 1000 k`, never the test seed), then merges the stores (`python -m electrode_token.sources merge`). At most two chunks (about 3 GB each) are on the disk at the same time.
