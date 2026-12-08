# Electrode pool (electrode-token ViT-ESI)

`python -I headmodel_pool/build_pool.py` writes
- `anatomy/pool_256.npz`: 256 electrode names, head-frame positions (mm) and the raw leadfield rows (256 x 994, no re-reference) of `leadfield_256_20k.mat`.
- `anatomy/pool_testnets.npz`: rows and positions of the 32 / 64 / 128 EGI nets, computed with the recipe of `headmodel_185/`. Positions are NOT in the pool (median 8 mm, max 20 mm from the nearest pool electrode). Testing only.
- `outputs/pool_checks.json`: the 185, 75sub and 60sub leadfields are row subsets of the pool (raw rows identical); re-referencing the pool rows over a subset reproduces their G (3e-16).

A layout's leadfield = its pool rows minus their mean over the electrodes. Code: `model_training/electrode_token/` (layouts.py, sources.py, data.py, test_loader.py).
