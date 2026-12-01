"""Derives kaggle_75/DeepSIF_75_pipeline_kaggle.ipynb from the 185-electrode DeepSIF notebook: same automatic pipeline (generate SEREEGA data -> train DeepSIF -> test -> package) with the previous team's
ORIGINAL 75-electrode configuration (profile "75" of kaggle_185/config_185.py: anatomy/leadfield_75_20k.mat, electrode_75.mat, the 10-10 montage, unchanged files)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
nb = json.load(open(R / "kaggle_185" / "DeepSIF_185_pipeline_kaggle.ipynb", encoding="utf8"))

COMMON = [
    ("DeepSIF_185_pipeline_kaggle.ipynb", "DeepSIF_75_pipeline_kaggle.ipynb"),
    ("ViTESI_185_pipeline_kaggle.ipynb", "ViTESI_75_pipeline_kaggle.ipynb"),
    ("results_185_deepsif", "results_75_deepsif"), ("data_185_deepsif", "data_75_deepsif"),
    ("leadfield_185_20k.mat", "leadfield_75_20k.mat"),
    ("DeepSIF with 185 electrodes on Kaggle", "DeepSIF with the ORIGINAL 75 electrodes (the previous team's configuration) on Kaggle"),
    ("same simulated 185-electrode dataset", "same simulated original 75-electrode dataset"),
    ("(185-electrode leadfield, the previous team's parameters, seeds 0 / 1)", "(the previous team's original 75-electrode leadfield and parameters; default seeds 0 / 1)"),
    ("generate **6000 training + 2000 test** samples", "generate **N_TRAIN training + N_TEST test** samples"),
    ("test on the 2000-sample test set", "test on the generated test set"),
    ("185-electrode", "original 75-electrode"), ("185 electrodes", "75 electrodes"), ("(185 electrodes", "(75 electrodes"),
    ("match_vit185", "match_vit75"), ("ViT-ESI-185", "ViT-ESI-75"), ("ViT-185", "ViT-75"), ("vit185", "vit75"),
    # shared helper scripts and the repository keep their 185 names
    ("generate_data_75.py", "generate_data_185.py"), ("package_results_75.py", "package_results_185.py"),
]
SIZES_OLD = "N_TRAIN, N_TEST = (60, 20) if QUICK_TEST else (6000, 2000)\nSEED_TRAIN, SEED_TEST = 0, 1\n"
SIZES_NEW = ("N_TRAIN = 6000                              # <<< CHANGE HERE: number of training samples to generate (SEREEGA, 6000 = the previous team's size)\n"
             "N_TEST = 2000                               # <<< CHANGE HERE: number of test samples to generate (a separate draw, 2000 = the previous team's size)\n"
             "SEED_TRAIN, SEED_TEST = 0, 1                # <<< CHANGE HERE if needed: seeds of the two draws (to train on exactly the data of a ViT-ESI run use its sizes and seeds, e.g. 8000, 12 / 2000, 11)\n"
             "if QUICK_TEST:\n    N_TRAIN, N_TEST = 60, 20\n")
ENV_OLD = 'from pathlib import Path\n\nWORK = Path("/kaggle/working")'
ENV_NEW = ('from pathlib import Path\n\nos.environ["ESI_PIPELINE"] = "75"         # selects the ORIGINAL 75-electrode profile of the shared helper scripts (kaggle_185/config_185.py)\n\nWORK = Path("/kaggle/working")')

for i, c in enumerate(nb["cells"]):
    t = "".join(c["source"])
    for a, b in COMMON:
        t = t.replace(a, b)
    if c["cell_type"] == "code":
        if SIZES_OLD in t:
            t = t.replace(SIZES_OLD, SIZES_NEW, 1)
        if ENV_OLD in t:
            t = t.replace(ENV_OLD, ENV_NEW, 1)
    if i == 0:
        t += ("\n\n**Configuration = the previous team's original 75 electrodes**: `anatomy/leadfield_75_20k.mat` (75 x 994, the file used for all their training, unchanged, md5 6d1cabf4d68f), `anatomy/electrode_75.mat` (10-10 montage: Fp1, F7, T7, ...). "
              "As in their training the EEG is generated as `leadfield @ sources` and is **not** re-referenced.\n\n"
              "**Sizes and seeds**: change `N_TRAIN`, `N_TEST`, `SEED_TRAIN`, `SEED_TEST` in the next cell; the data are generated inside this notebook, no dataset has to be attached.")
    c["source"] = t.splitlines(True)
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
out = R / "kaggle_75" / "DeepSIF_75_pipeline_kaggle.ipynb"
json.dump(nb, open(out, "w", encoding="utf8"), indent=1)
txt = "\n".join("".join(c["source"]) for c in nb["cells"])
print("remaining '185':")
for l in txt.splitlines():
    if "185" in l:
        print("   ", l.strip()[:170])
