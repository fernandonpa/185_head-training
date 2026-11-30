"""Derives kaggle_75/ViTESI_75_pipeline_kaggle.ipynb from the 185-electrode notebook: same fully automatic pipeline (generate SEREEGA data -> train -> test -> package) with the previous team's
ORIGINAL 75-electrode configuration (profile "75" of kaggle_185/config_185.py: anatomy/leadfield_75_20k.mat, electrode_75.mat, the 10-10 montage, unchanged files)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
nb = json.load(open(R / "kaggle_185" / "ViTESI_185_pipeline_kaggle.ipynb", encoding="utf8"))

COMMON = [
    ("ViTESI_185_pipeline_kaggle.ipynb", "ViTESI_75_pipeline_kaggle.ipynb"),
    ("results_185", "results_75"), ("data_185", "data_75"),
    ("leadfield_185_20k.mat", "leadfield_75_20k.mat"),
    ("with 185 electrodes on Kaggle", "with the ORIGINAL 75 electrodes (the previous team's configuration) on Kaggle"),
    ("(185-electrode leadfield, the previous team's parameters)", "(the previous team's original 75-electrode leadfield and parameters)"),
    ("185-electrode", "original 75-electrode"), ("185 electrodes", "75 electrodes"), ("(185 electrodes", "(75 electrodes"),
    ("with 185 electrodes", "with the original 75 electrodes"),
    ("ViT-ESI-185", "ViT-ESI-75"), ("ViTESI-185", "ViTESI-75"), ("ViT-185", "ViT-75"), ("vit185", "vit75"),
    ("generate **6000 training + 2000 test** samples", "generate **N_TRAIN training + N_TEST test** samples (default 6000 + 2000, set in the next cell)"),
    ("test on the generated 2000-sample test set", "test on the generated test set"),
    # shared helper scripts and the repository keep their 185 names
    ("generate_data_75.py", "generate_data_185.py"), ("package_results_75.py", "package_results_185.py"),
]
SIZES_OLD = "N_TRAIN, N_TEST = (60, 20) if QUICK_TEST else (6000, 2000)      # samples generated with SEREEGA\n"
SIZES_NEW = ("N_TRAIN = 6000                              # <<< CHANGE HERE: number of training samples to generate (SEREEGA, 6000 = the previous team's size)\n"
             "N_TEST = 2000                               # <<< CHANGE HERE: number of test samples to generate (a separate draw, 2000 = the previous team's size)\n"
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
        t += ("\n\n**Configuration = the previous team's original 75 electrodes**: `anatomy/leadfield_75_20k.mat` (75 x 994, the file used for all their training, unchanged), `anatomy/electrode_75.mat` (10-10 montage: Fp1, F7, T7, ...), "
              "SEREEGA settings and ViT-ESI hyper-parameters of their Kaggle notebook (500 samples at 1000 Hz, 1-4 patches, 5 dB white noise, cosine loss, 100 epochs). As in their training the EEG is generated as `leadfield @ sources` and is **not** re-referenced.\n\n"
              "**Sizes**: change `N_TRAIN` and `N_TEST` in the next cell (nothing else has to be touched); the data are generated inside this notebook, no dataset has to be attached.")
    c["source"] = t.splitlines(True)
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
out = R / "kaggle_75" / "ViTESI_75_pipeline_kaggle.ipynb"
json.dump(nb, open(out, "w", encoding="utf8"), indent=1)
txt = "\n".join("".join(c["source"]) for c in nb["cells"])
print("remaining '185':")
for l in txt.splitlines():
    if "185" in l:
        print("   ", l.strip()[:170])
