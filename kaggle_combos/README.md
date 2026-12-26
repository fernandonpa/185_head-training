# kaggle_combos: ViT-ESI, 1D-CNN and 10 combinations of the two

Small-budget comparison on the 75 mapped sensors of the 257-sensor HydroCel net: 2000 training samples (seed 0, 1600 train / 400 validation), 500 test samples (seed 1), 10 epochs,
broadband 1-300 Hz sources and random training SNR 5-15 dB (the data and the final evaluation of the earlier notebooks).

| File | Content |
|---|---|
| `combo_models.py` | The 10 combinations as PyTorch Lightning modules (`ComboPL`, same constructor arguments as `models/vit.py:EEGViTpl`). `python combo_models.py` checks the parameter count and output shape of every combination. |
| `train_combo.py` | Training wrapper. With the environment variable `ESI_COMBO=<1..10>` it makes the team's `main_train.py` (`-model VIT`) train that combination instead of the ViT-ESI; without it, ViT-ESI or the 1D-CNN (`-model 1DCNN`) is trained as before. Sets the initialisation seed (`ESI_TRAIN_SEED`). |
| `eval_combo.py` | Evaluation wrapper of `esi_eval_final.py` (exact-string patch of the model loader): `--model NAME=KIND\|weights.pt` with KIND = `vit`, `cnn1d` or `combo1`..`combo10`, so that all models and sLORETA are scored on the same noisy EEG. |

The notebook `Combos_75map_broadband_kaggle.ipynb` (settings, 12 training runs, evaluation, report) clones this repository and uses these files; the broadband generator, the training-SNR patch and the evaluation helpers are
embedded in the notebook, as in the earlier notebooks.

| # | Combination | Parameters |
|---|---|---|
| 1 | Conv tokenizer | 3,642,338 |
| 2 | Multi-scale stem | 4,070,114 |
| 3 | Residual stem | 3,801,314 |
| 4 | ViT then conv head | 4,475,874 |
| 5 | Conv sandwich | 3,970,274 |
| 6 | Conformer layers | 3,577,826 |
| 7 | Parallel concat | 11,150,028 |
| 8 | CNN skip + ViT | 3,939,282 |
| 9 | Cascade refine | 9,427,426 |
| 10 | Dilated stem | 4,298,210 |

(ViT-ESI 3,565,538, 1D-CNN 5,607,424.)

H1 hybrid (h1_model.py, 3,702,394 parameters): C3 + low-rank head + gated sLORETA skip, trained with L_cos + 0.5 L_ms + 0.1 L_fwd and an EMA of the weights (`ESI_COMBO=H1`, evaluation kind `h1`). Notebooks: `H1_hybrid_orig75_broadband_kaggle.ipynb` (original 75) and `H1_hybrid_sub75_broadband_kaggle.ipynb` (selected 75 subset); 8000/2000 samples, 100 epochs, 16-mixed.

Architectures A (region-query decoder, 134,154 parameters) and B (sharp + broad experts, 6,608,008 parameters) of the design document: `arch_models.py` (`ESI_COMBO=A` or `B`, evaluation kinds `archa`, `archb`), notebooks `A_region_query_orig75_broadband_kaggle.ipynb` and `B_sharp_broad_experts_orig75_broadband_kaggle.ipynb` (same data, training and evaluation as the H1 notebooks).

B2 (noise-aware gated experts, 4,469,919 parameters) and B3 (B with the original ViT-ESI input as the sharp expert, 6,372,232 parameters), also in `arch_models.py` (`ESI_COMBO=B2` or `B3`, evaluation kinds `archb2`, `archb3`); notebooks `B2_noise_aware_experts_orig75_broadband_kaggle.ipynb` and `B3_vit_input_experts_orig75_broadband_kaggle.ipynb`, same data and settings as B. B2 adds an auxiliary cosine loss on each expert (weight 0.3).

B4 (B2 with the original ViT-ESI input as the sharp expert instead of the C3 stem, 4,234,143 parameters): `ESI_COMBO=B4`, evaluation kind `archb4`, notebook `B4_noise_aware_vit_input_orig75_broadband_kaggle.ipynb`, same data and settings as B2.
