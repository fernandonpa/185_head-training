# 60-electrode subset of the 185-electrode head model (64-net matched)

Purpose: test whether the models work for another electrode configuration.
The standard 64-electrode EGI net (E1-E64, Cz excluded) is mapped onto our 185 electrodes.

## Method (fixed rule, set before looking at results)
1. Both electrode sets are projected onto the fsaverage scalp (head-frame positions from `headmodel_185.make_info`).
2. Distance matrix D (64 x 185, mm). One-to-one assignment: maximise the number of pairs with D <= 20 mm, then minimise the sum of squared distances.
3. Net-64 electrodes without a counterpart are dropped (E61-E64: nearest candidates 27.8, 66.1, 64.9, 27.9 mm). No far electrode is duplicated.
4. Result: 60 unique electrodes, distance mean 8.05 mm, median 8.12 mm, max 15.54 mm.

## Checks
- Cost equals the per-target lower bound (assignment is optimal).
- Forward-model fidelity (region topography correlation, 64-target vs selected): median 0.993, min 0.968; random control 0.012.
- Stable for tau 16.5-25 mm (60 pairs); AdultAverageNet64 sensitivity checked.
- Leadfield rows are identical to the 185 forward model rows (relative difference 0.0); shape (60, 994), average reference, rank 59.

## Files
- `select_electrodes_60sub.py`: selection, checks, figure -> `anatomy/electrode_60sub.mat`, `outputs/`
- `build_headmodel_60sub.py`: `anatomy/leadfield_60sub_20k.mat`
- `noise_60sub.py`: `anatomy/noise_model_60sub.mat`, `anatomy/realistic_noise_60sub.mat`
- Validation data: `validation_preprocessing/build_validation_60sub.py` -> `ccepcoreg_60sub`
- Pipeline profile: `ESI_PIPELINE = "60sub"` in `kaggle_185/config_185.py`

## Reproduce
```
python headmodel_60sub/select_electrodes_60sub.py
python headmodel_60sub/build_headmodel_60sub.py
python headmodel_60sub/noise_60sub.py
python validation_preprocessing/build_validation_60sub.py
```
Name for reports: "64-net-matched 60-electrode subset of the 185 net".
