"""Builds the four 60-electrode Kaggle notebooks from the final 185-electrode notebooks in kaggle_185/ (same code cells, same settings of the final 185-electrode runs).

    python kaggle_60sub/make_notebooks_60sub.py

Output (kaggle_60sub/): ViTESI_60sub_pipeline_kaggle.ipynb, DeepSIF_60sub_pipeline_kaggle.ipynb, CNN1D_60sub_pipeline_kaggle.ipynb, LSTM_60sub_pipeline_kaggle.ipynb.

What changes with respect to the 185-electrode notebooks (and nothing else):
* the electrode configuration: `ESI_PIPELINE = "60sub"` (60 of the 185 electrodes, selected to reproduce the standard 64-electrode EGI net; headmodel_60sub/) -> leadfield
  `anatomy/leadfield_60sub_20k.mat`, 60 sensors in every model, output names `results_60sub*` / `data_60sub*`;
* the settings of the final 185-electrode runs, written into the settings cell: 8000 training + 2000 test samples (seeds 0 / 1), white noise 10 dB, 100 epochs, Adam 1e-3, cosine loss,
  `-per_valid 0.2`, 4 data workers per GPU; ViT-ESI batch 32 per GPU (global 64) with 16-bit mixed precision; DeepSIF / 1D-CNN / LSTM batch 32 per GPU (global 64) with 32-bit precision;
* the 1D-CNN and the LSTM have their own notebook (the 185 notebook selects the model with `MODEL`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "kaggle_185"
S = lambda c: "".join(c["source"])  # noqa: E731


def load(name):
    return json.load(open(SRC / name, encoding="utf8"))


def set_src(cell, text):
    cell["source"] = text.splitlines(True)


def sub1(text, old, new):
    assert old in text, f"not found: {old[:80]!r}"
    return text.replace(old, new, 1)


def resub1(text, pattern, new):
    assert re.search(pattern, text, flags=re.M), f"pattern not found: {pattern}"
    return re.sub(pattern, lambda m: new, text, count=1, flags=re.M)


PROFILE_LINE = 'os.environ["ESI_PIPELINE"] = "60sub"        # electrode configuration of the shared helper scripts (kaggle_185/config_185.py): the 60 electrodes selected from the 185 to reproduce the standard 64-electrode net'

CONFIG_PARAGRAPH = """**Configuration of this notebook (checked automatically in step 1 by `check_config_185.py` with the profile `60sub`)**: the **60 electrodes** selected from the 185 ccepcoreg electrodes to reproduce the standard
64-electrode EGI net (GSN-HydroCel-64 1.0; the 4 lowest electrodes E61-E64 have no counterpart in the 185 and are dropped), in the order of the standard net (`anatomy/electrode_60sub.mat`);
leadfield `anatomy/leadfield_60sub_20k.mat` (**60 x 994**: fsaverage ico5 pial source space, 3-layer BEM 0.33 / 0.004125 / 0.33 S/m, constrained orientation, region = sum of its vertices,
**average-referenced**, identical to the corresponding rows of the 185-electrode forward model); 994 regions of `fs_cortex_20k_region_mapping.mat`; SEREEGA data of the previous team's parameters
(500 samples at 1000 Hz, 1-4 patches of order 1-4, ERP centre 250 ms / width 50 ms). Every model takes **60 sensors** as input; nothing else differs from the 185-electrode run.
**Sizes and seeds**: `N_TRAIN`, `N_TEST`, `SEED_TRAIN`, `SEED_TEST` in the settings cell (defaults: the final 185-electrode runs, 8000 / 2000, seeds 0 / 1, so every model sees the same data)."""


def common(nb, tag_results):
    """Replacements shared by all notebooks (code cells and markdown)."""
    for c in nb["cells"]:
        t = S(c)
        t = re.sub(r'^os\.environ\["ESI_PIPELINE"\] = "185".*$', lambda m: PROFILE_LINE, t, flags=re.M)
        t = re.sub(r"(?<![A-Za-z_])data_185", "data_60sub", t)              # folder names only: not generate_data_185.py
        t = re.sub(r"(?<![A-Za-z_])results_185", "results_60sub", t)        # folder / zip names only: not package_results_185.py
        t = t.replace("leadfield_185_20k.mat", "leadfield_60sub_20k.mat")
        t = t.replace("(185 electrodes, 500 samples", "(60 electrodes, 500 samples").replace("SEREEGA data (185 electrodes)", "SEREEGA data (60 electrodes)")
        t = t.replace("the previous team's setup with 185 electrodes", "the final 185-electrode runs, here with 60 electrodes")
        set_src(c, t)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None


def intro(model_title, files_dir, zip_name, extra):
    return f"""# {model_title} with 60 electrodes (the standard 64-electrode net matched to our 185) on Kaggle -- generate data (SEREEGA) -> train -> test -> package, fully automatic

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**. No dataset has to be attached. Then **Run All** (for the full run use *Save Version -> Save & Run All (Commit)*).
The cloned repository (`REPO_URL` / `BRANCH` in the settings cell) must contain this configuration: `anatomy/leadfield_60sub_20k.mat`, `anatomy/electrode_60sub.mat`, `anatomy/noise_model_60sub.mat`, `kaggle_185/` with the `60sub` profile and `headmodel_60sub/`
(step 1 stops with a clear message if something is missing).

| Step | What happens | Files written (in `{files_dir}/`) |
|------|--------------|-----------------------------------|
| 1 | clone the repo, install packages, check the configuration, record the environment | `run_manifest.json`, `logs/` |
| 2 | generate **N_TRAIN training + N_TEST test** samples with SEREEGA (60-electrode leadfield, the previous team's parameters, seeds 0 / 1) and verify them | `logs/data_manifest.json` (with fingerprints) |
| 3 | train on **both T4 GPUs**, 100 epochs; every step/epoch is logged; the model is saved after every epoch (the same file is overwritten) | `training/` |
| 4 | test on the generated test set with the team's `eval.py` (LE, AUC, nMSE, PSNR, time error) | `test/` |
| 5 | figures + summary report | `figures/`, `SUMMARY.md` |
| 6 | zip everything (never the data) | **`/kaggle/working/{zip_name}`** |

{extra}

{CONFIG_PARAGRAPH}
"""


# ------------------------------------------------------------------------------------------------ ViT-ESI
def build_vit():
    nb = load("ViTESI_185_pipeline_kaggle.ipynb")
    common(nb, "results_60sub")
    c = nb["cells"]
    set_src(c[0], intro("ViT-ESI", "results_60sub", "results_60sub.zip",
                        "Settings = the final 185-electrode ViT-ESI run: ViT-ESI 256-6-8-512 (dropout 0.1), 8000 training + 2000 test samples, white noise 10 dB, Adam lr 1e-3, cosine loss, 100 epochs, 80 % / 20 % train / validation split,\n"
                        "batch 32 per GPU (global 64), 16-bit mixed precision, 4 data workers per GPU, test with the best-validation weights. `QUICK_TEST = True` gives a ~10-minute dry run."))
    t = S(c[1])
    t = resub1(t, r"^N_TRAIN = 6000.*$", "N_TRAIN = 8000                              # <<< CHANGE HERE: number of training samples to generate (SEREEGA; 8000 = the final 185-electrode models)")
    t = resub1(t, r"^NUM_WORKERS = 2 .*$", "NUM_WORKERS = 4                             # data-loading workers per GPU process (the final 185-electrode runs)")
    t = resub1(t, r"^EEG_SNR = 5 .*$", "EEG_SNR = 10                                # dB, white noise added during training/testing (final 185-electrode models: 10; the previous team used 5)")
    set_src(c[1], t)
    return nb


# ------------------------------------------------------------------------------------------------ DeepSIF
def build_deepsif():
    nb = load("DeepSIF_185_pipeline_kaggle.ipynb")
    common(nb, "results_60sub_deepsif")
    c = nb["cells"]
    set_src(c[0], intro("DeepSIF", "results_60sub_deepsif", "results_60sub_deepsif.zip",
                        "Model: `DeepSIFpl` (MLP spatial filter + 3-layer LSTM, `temporal_input_size = 500`; the input size is the number of sensors of the leadfield, 60). Settings = the final 185-electrode DeepSIF run: 8000 + 2000 samples,\n"
                        "white noise 10 dB, Adam lr 1e-3, cosine loss, 100 epochs, 80 % / 20 % split, batch 32 per GPU (global 64), **32-bit precision**, 4 data workers per GPU. The ViT-ESI, 1D-CNN and LSTM notebooks of `kaggle_60sub/` generate the SAME data\n"
                        "(deterministic; the notebook prints a dataset fingerprint to compare with the other runs' `logs/data_manifest.json`). `QUICK_TEST = True` gives a short dry run."))
    t = S(c[1])
    t = resub1(t, r"^N_TRAIN = 6000.*$", "N_TRAIN = 8000                              # <<< CHANGE HERE: number of training samples to generate (SEREEGA; 8000 = the final 185-electrode models)")
    t = t.replace("must be identical to the ViT-ESI-185 run", "must be identical to the other 60-electrode runs")
    t = sub1(t, '# training: "team_deepsif" = the previous team\'s DeepSIF notebook (global batch 8, 32-bit)\n',
             '# training: "final_185" = the final 185-electrode DeepSIF run (global batch 64 = 32 per GPU x 2, 32-bit)  <- default, same for the 1D-CNN and LSTM notebooks\n#           "team_deepsif" = the previous team\'s DeepSIF notebook (global batch 8, 32-bit)\n')
    t = t.replace('"match_vit185" = identical to ViTESI_185_pipeline_kaggle.ipynb', '"match_vit60sub" = identical to ViTESI_60sub_pipeline_kaggle.ipynb')
    t = sub1(t, 'SETTINGS = "team_deepsif"', 'SETTINGS = "final_185"')
    t = sub1(t, 'if SETTINGS == "team_deepsif":', 'if SETTINGS == "final_185":\n    GLOBAL_BATCH_SIZE, PRECISION = 64, "32-true"\nelif SETTINGS == "team_deepsif":')
    t = t.replace('elif SETTINGS == "match_vit185":', 'elif SETTINGS == "match_vit60sub":')
    t = resub1(t, r"^NUM_WORKERS = 2 .*$", "NUM_WORKERS = 4             # data-loading workers per GPU process (the final 185-electrode runs)")
    t = resub1(t, r"^EEG_SNR = 5 .*$", "EEG_SNR = 10               # dB, white noise added during training/testing (final 185-electrode models: 10; the previous team used 5)")
    set_src(c[1], t)
    return nb


# ------------------------------------------------------------------------------------------------ 1D-CNN and LSTM
def build_baseline(model: str):
    nb = load("Baselines_1DCNN_LSTM_185_pipeline_kaggle.ipynb")
    common(nb, f"results_60sub_{model.lower()}")
    c = nb["cells"]
    if model == "1DCNN":
        title, arch, files = "1D-CNN", "the **1D-CNN** (`models/cnn_1d.py`, 2 layers: Conv1d 60 -> 4096, kernel 5, + linear 4096 -> 994; `-inter_layer 4096 -kernel_size 5`)", "results_60sub_1dcnn"
    else:
        title, arch, files = "LSTM", "the **LSTM** of Hecker et al. 2022 (`models/lstm.py`, 2 layers, bidirectional, hidden 85, input 60 sensors, gradient clipping 1 set automatically by `main_train.py`)", "results_60sub_lstm"
    set_src(c[0], intro(title, files, f"{files}.zip",
                        f"Model: {arch}, trained with the previous team's `main_train.py`. Settings = the final 185-electrode run of this model: 8000 + 2000 samples, white noise 10 dB, Adam lr 1e-3, cosine loss, 100 epochs, 80 % / 20 % split,\n"
                        "batch 32 per GPU (global 64), **32-bit precision**, 4 data workers per GPU (the training speed is limited by the data loading; about 6 h on T4 x2). The data are the same as in the ViT-ESI, DeepSIF and the other baseline notebook of `kaggle_60sub/`.\n"
                        "`QUICK_TEST = True` gives a short dry run."))
    t = S(c[1])
    t = resub1(t, r'^MODEL = "1DCNN".*$', f'MODEL = "{model}"{" " * (14 - len(model))}# fixed for this notebook (the 185-electrode notebook selects the model here; kaggle_60sub has one notebook per model)')
    t = t.replace("must be identical to the ViT-ESI / DeepSIF 185 runs you compare with", "must be identical to the other 60-electrode runs you compare with")
    t = t.replace("as in the latest DeepSIF-185 runs", "as in the final 185-electrode runs")
    set_src(c[1], t)
    return nb


def main() -> None:
    books = {"ViTESI_60sub_pipeline_kaggle.ipynb": build_vit(), "DeepSIF_60sub_pipeline_kaggle.ipynb": build_deepsif(),
             "CNN1D_60sub_pipeline_kaggle.ipynb": build_baseline("1DCNN"), "LSTM_60sub_pipeline_kaggle.ipynb": build_baseline("LSTM")}
    allowed = re.compile(r"kaggle_185|_185\.py|ESI185_|185_head-training|check_config_185|train_185|eval_185|analyze_185|generate_data_185|package_results_185|config_185|callbacks_185|185-electrode|185 ccepcoreg|of the 185|from the 185|our 185|the 185")
    for name, nb in books.items():
        json.dump(nb, open(HERE / name, "w", encoding="utf8", newline="\n"), indent=1, ensure_ascii=False)
        left = sorted({ln.strip()[:150] for c in nb["cells"] for ln in S(c).splitlines() if "185" in allowed.sub("", ln)})
        print(f"{name}: {len(nb['cells'])} cells; remaining '185' mentions: {left or 'none'}")


if __name__ == "__main__":
    main()
