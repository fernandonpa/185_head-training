"""Builds ViTESI_185_broadband_snr5_15_kaggle.ipynb from the team's 185-electrode notebook (kaggle_185/ViTESI_185_pipeline_kaggle.ipynb).
The helper files of this folder are embedded in the notebook, so nothing has to be pushed to GitHub: the notebook clones the repository (team code, anatomy),
writes the helper files, builds the broadband generator from the team's generator (exact-match patch) and runs everything."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
base = json.load(open(HERE.parent / "kaggle_185" / "ViTESI_185_pipeline_kaggle.ipynb", encoding="utf8"))
C = base["cells"]
S = lambda c: "".join(c["source"])
code = lambda t: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}
md = lambda t: {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def rep(t, old, new, n=1):
    assert t.count(old) == n, (old, t.count(old))
    return t.replace(old, new)


cells = []
cells.append(md("""
# ViT-ESI, 185 electrodes, **broadband (1-300 Hz) sources** and **random training SNR 5-15 dB** -- generate -> train -> test -> package

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**. No dataset has to be attached. Then **Run All** (nothing else to edit).

Same pipeline, model, leadfield (185 electrodes), sizes, seeds and hyper-parameters as the previous 185-electrode ViT-ESI run (8000 training samples with seed 0, 2000 test samples with seed 1, 100 epochs, Adam lr 1e-3, cosine loss, ViT 256-6-8-512 dropout 0.1, 32 samples per GPU x 2 GPUs, 16-bit mixed precision, 4 workers per GPU, 20 % validation, test with the weights of the lowest validation loss). **Two things change:**

| | previous run | this run |
|---|---|---|
| source waveform | Gaussian ERP only: 99 % of its power is below ~34 Hz | ERP **x (1 + band-limited carrier 1-300 Hz)**: zero-phase Butterworth band-pass, one carrier per patch (shared by the regions of the patch, independent between patches), unit variance; the ERP envelope (centre, width, amplitude, spatial profile) is unchanged |
| training noise | white noise, **fixed** SNR (10 dB) | white noise, SNR drawn **uniformly from 5-15 dB, a new value for every sample every time it is loaded** (so every epoch sees different SNRs) |
| test noise | fixed SNR | the same 2000 test samples are evaluated at **5, 10 and 15 dB** (three separate evaluations; 10 dB is the one in `test/`) |

What is checked automatically (step 2, the notebook stops if a check fails): the patch of the generator matches the team's file exactly once per change; EEG = leadfield x sources to 1e-9; no power above the band (>350 Hz < 2 %); the power spectra of the new data against the old ERP-only data (picture); fs/Nyquist: the band stays below 0.9 x Nyquist so nothing aliases; the measured SNR of 8000 training draws lies in [5, 15] dB, is uniform and differs at every call; the team's own noise function is unchanged and still gives the SNR it is asked for.

Files in `results_185_bb/` (zipped to `/kaggle/working/results_185_bb.zip`): `training/` (per-step and per-epoch records, models), `test/` (10 dB), `test_snr5/`, `test_snr15/`, `test_by_snr.csv`, `broadband_checks/` (json + figures), `logs/`, `figures/`, `SUMMARY.md`, `run_manifest.json`. The generated data (~12 GB) go to `/kaggle/temp` and are not saved.

Set `QUICK_TEST = True` for a ~10-minute dry run (60 train / 20 test samples, 2 epochs).
"""))
cells.append(code("""
# ============================ settings (everything except the two changes is the previous 185-electrode ViT-ESI run) ============================
REPO_URL = "https://github.com/fernandonpa/185_head-training.git"
BRANCH = "main"

QUICK_TEST = False          # True: tiny dry run of the full pipeline

N_TRAIN, N_TEST = 8000, 2000                # same sizes as the previous run
SEED_TRAIN, SEED_TEST = 0, 1                # seed 0 for the training data, seed 1 for the test data (different seeds -> independent draws)
if QUICK_TEST:
    N_TRAIN, N_TEST = 60, 20
N_EPOCHS = 2 if QUICK_TEST else 100
BATCH_PER_GPU = 4 if QUICK_TEST else 32     # 32 per GPU x 2 GPUs = 64
NUM_WORKERS = 4                             # data-loading workers per GPU process (previous run: 4)
PRECISION = "16-mixed"
PER_VALID = 0.2
EVAL_WEIGHTS = "best_val"                   # weights of the lowest validation loss
RESUME = False

# ---- change 1: broadband sources
BB_RATIO = 1.0                              # std of the carrier relative to the ERP peak (0 = the old ERP-only data)
BB_LOW_HZ, BB_HIGH_HZ, BB_ORDER = 1.0, 300.0, 4

# ---- change 2: training SNR drawn per sample from U(SNR_LO, SNR_HI) dB, new draw at every load
SNR_LO, SNR_HI = 5.0, 15.0
EEG_SNR_ARG = 10                            # main_train.py needs an integer -eeg_snr; it is ignored (replaced by the random draw) during training
EVAL_SNRS = [5, 10, 15]                     # fixed test SNRs (dB); PRIMARY_SNR goes to results/test/
PRIMARY_SNR = 10
# ===========================================================================================================================================
"""))
# 2 setup
t = S(C[2])
t = rep(t, '"data_185"', '"data_185_bb"'); t = rep(t, 'RESULTS = WORK / "results_185"', 'RESULTS = WORK / "results_185_bb"')
t = rep(t, 'for d in (RESULTS, LOGS, TRAIN_REC, TEST_REC, FIGS):', 'BB_DIR = RESULTS / "broadband_checks"\nREF_ROOT = TEMP / "data_185_reference_erp_only"\nfor d in (RESULTS, LOGS, TRAIN_REC, TEST_REC, FIGS, BB_DIR):')
cells.append(code(t))
cells += [C[3]]
t = S(C[4])
t = rep(t, "EEG_SNR=EEG_SNR, PER_VALID=PER_VALID, EVAL_WEIGHTS=EVAL_WEIGHTS),",
        "PER_VALID=PER_VALID, EVAL_WEIGHTS=EVAL_WEIGHTS,\n                  BB_RATIO=BB_RATIO, BB_LOW_HZ=BB_LOW_HZ, BB_HIGH_HZ=BB_HIGH_HZ, BB_ORDER=BB_ORDER, SNR_LO=SNR_LO, SNR_HI=SNR_HI, EEG_SNR_ARG_ignored=EEG_SNR_ARG, EVAL_SNRS=EVAL_SNRS, PRIMARY_SNR=PRIMARY_SNR),")
cells.append(code(t))
cells.append(C[5])
# helper files + generator
files = {n: (HERE / n).read_text(encoding="utf-8") for n in ("make_broadband_generator.py", "snr_range_patch.py", "train_bb.py", "verify_broadband.py")}
cells.append(md("## 2. Broadband generator (built from the team's generator by an exact-match patch), data generation and checks"))
cells.append(code(
    "# the helper files of kaggle_185_broadband/ (embedded here: nothing has to be pushed to GitHub)\n"
    "BBH = REPO_DIR / 'kaggle_185_broadband'; BBH.mkdir(exist_ok=True)\n"
    "EMBEDDED = {\n" + "".join(f"    {n!r}: {json.dumps(t)},\n" for n, t in files.items()) + "}\n"
    "for n, t in EMBEDDED.items():\n    (BBH / n).write_text(t, encoding='utf-8')\n"
    "GEN_DIR = REPO_DIR / 'data_generation' / 'sereega_broadband'\n"
    "run([sys.executable, BBH / 'make_broadband_generator.py', REPO_DIR, GEN_DIR], 'make_broadband_generator.log')   # stops if the team's file differs from what the patch expects\n"
    "GEN_ENV = {'ESI_GENERATOR': str(GEN_DIR / 'simu_extended_source_bb.py'), 'ESI_BB_RATIO': str(BB_RATIO), 'ESI_BB_LOW': str(BB_LOW_HZ), 'ESI_BB_HIGH': str(BB_HIGH_HZ), 'ESI_BB_ORDER': str(BB_ORDER)}\n"
    "print(GEN_ENV)"))
cells.append(code(
    "t0 = time.time()\n"
    "run([sys.executable, REPO_DIR / 'kaggle_185' / 'generate_data_185.py', '--root', DATA_ROOT, '--logs_dir', LOGS,\n"
    "     '--n_train', N_TRAIN, '--n_test', N_TEST, '--train_name', TRAIN_NAME, '--test_name', TEST_NAME,\n"
    "     '--seed_train', SEED_TRAIN, '--seed_test', SEED_TEST], 'data_generation.log', env=GEN_ENV, cwd=REPO_DIR)\n"
    "STEP_TIMES['data_generation_s'] = time.time() - t0\n"
    "dm = json.load(open(DATA_ROOT / 'data_manifest.json'))\n"
    "for k, v in dm['splits'].items():\n"
    "    print(k, '| samples', v['n_eeg_files'], '| patches', v['n_patch_hist'], '| orders', v['order_hist'], '| problems', v['problems'] or 'none')\n"
    "simu = DATA_ROOT / 'simulation' / 'fsaverage' / 'constrained' / 'standard_1020' / 'fsav_994' / 'simu'\n"
    "print(open(simu / TRAIN_NAME / 'broadband_params.json').read())"))
cells.append(code(
    "# reference: 100 samples of the team's ORIGINAL (ERP-only) generator, only to compare the spectra in the next cell\n"
    "run([sys.executable, REPO_DIR / 'kaggle_185' / 'generate_data_185.py', '--root', REF_ROOT, '--logs_dir', LOGS / 'reference',\n"
    "     '--n_train', 100, '--n_test', 20, '--train_name', 'ref_erp_only', '--test_name', 'ref_test', '--seed_train', SEED_TRAIN, '--seed_test', SEED_TEST], 'data_generation_reference.log', cwd=REPO_DIR)"))
cells.append(code(
    "# checks of the broadband data and of the random training SNR (stops if anything fails)\n"
    "run([sys.executable, '-I', BBH / 'verify_broadband.py', '--repo', REPO_DIR, '--root', DATA_ROOT, '--split', TRAIN_NAME, '--reference_root', REF_ROOT, '--reference_split', 'ref_erp_only',\n"
    "     '--out', BB_DIR, '--snr_lo', SNR_LO, '--snr_hi', SNR_HI, '--n_check', 100, '--leadfield', LEADFIELD], 'verify_broadband.log')\n"
    "from IPython.display import Image, display\n"
    "for f in ('fig_broadband_spectrum.png', 'fig_training_snr.png'):\n    display(Image(str(BB_DIR / f)))\n"
    "shutil.rmtree(REF_ROOT, ignore_errors=True)"))
# 8 sample figure (keep)
cells.append(C[8])
# training
cells.append(C[9])
t = S(C[10])
t = rep(t, '"kaggle_185" / "train_185.py"', '"kaggle_185_broadband" / "train_bb.py"')
t = rep(t, '"-eeg_snr", EEG_SNR,', '"-eeg_snr", EEG_SNR_ARG,')
t = rep(t, 'env={"ESI185_RECORDS_DIR": str(TRAIN_REC)}', 'env={"ESI185_RECORDS_DIR": str(TRAIN_REC), "ESI_SNR_RANGE": f"{SNR_LO},{SNR_HI}"}')
cells.append(code(t))
cells.append(C[11])
cells.append(md("## 4. Test on the 2000 test samples at 5, 10 and 15 dB"))
cells.append(code(
    "t0 = time.time()\n"
    "cands = sorted((RESULTS / 'main_train_output').glob('**/trained_models/VIT_model.pt'))\n"
    "assert cands, \"the team's trained_models/VIT_model.pt was not found: did training finish?\"\n"
    "TRAIN_RUN_DIR = cands[-1].parent.parent\n"
    "print('training run dir:', TRAIN_RUN_DIR)\n"
    "WEIGHTS = TRAIN_REC / ('best_val_model.pt' if EVAL_WEIGHTS == 'best_val' else 'last_model.pt')\n"
    "assert WEIGHTS.exists(), WEIGHTS\n"
    "assert PRIMARY_SNR in EVAL_SNRS\n"
    "rows = []\n"
    "for snr in EVAL_SNRS:\n"
    "    rec = TEST_REC if snr == PRIMARY_SNR else RESULTS / f'test_snr{snr}'\n"
    "    eval_cmd = [sys.executable, REPO_DIR / 'kaggle_185' / 'eval_185.py', TEST_NAME,\n"
    "        '-root_simu', DATA_ROOT / 'simulation' / 'fsaverage', '-results_path', RESULTS / f'eval_output_snr{snr}',\n"
    "        '-eval_simu_type', 'sereega', '-source_space', 'fsav_994', '-electrode_montage', 'standard_1020', '-orientation', 'constrained',\n"
    "        '-leadfield_mat', LEADFIELD, '-to_load', N_TEST, '-per_valid', 1.0, '-n_times', 500, '-eeg_snr', snr, '-scaler', 'linear',\n"
    "        '-train_run_dir', TRAIN_RUN_DIR, '-ckpt_path', f'eeg_vit:{WEIGHTS}', '-mets', 'eeg_vit']\n"
    "    run(eval_cmd, f'test_eval_snr{snr}.log', env={'ESI185_TEST_RECORDS_DIR': str(rec)}, cwd=REPO_DIR / 'model_training')\n"
    "    s = json.load(open(rec / 'test_summary.json'))['eeg_vit']\n"
    "    rows.append(dict(test_snr_db=snr, n=json.load(open(rec / 'test_summary.json'))['n_samples'], **{f'{k}_{q}': v for k, d in s.items() for q, v in d.items() if q in ('mean', 'std', '50%')}))\n"
    "STEP_TIMES['test_s'] = time.time() - t0\n"
    "import pandas as pd\n"
    "by_snr = pd.DataFrame(rows); by_snr.to_csv(RESULTS / 'test_by_snr.csv', index=False)\n"
    "display(by_snr[[c for c in by_snr.columns if c in ('test_snr_db', 'n') or c.startswith(('eeg_vit_loc_error_mm_mean', 'eeg_vit_loc_error_mm_50', 'eeg_vit_auc_mean', 'eeg_vit_nmse_mean', 'eeg_vit_time_error_ms_mean'))]])"))
cells += C[14:]
nb = dict(base); nb["cells"] = cells
# final cells: package name
for c in nb["cells"]:
    if c["cell_type"] == "code":
        t = S(c)
        if 'WORK / "results_185.zip"' in t:
            t = rep(t, 'WORK / "results_185.zip"', 'WORK / "results_185_bb.zip"')
            t = t.replace("download {ZIP}", "download {ZIP}")
            c["source"] = t.splitlines(True)
out = HERE / "ViTESI_185_broadband_snr5_15_kaggle.ipynb"
json.dump(nb, open(out, "w", encoding="utf8"), indent=1)
print("written", out, len(nb["cells"]), "cells")
