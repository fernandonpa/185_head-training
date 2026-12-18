"""Builds ViTESI_75_bb_variable_kaggle.ipynb: the structure of the original broadband notebook (settings, environment, generator, data, checks, training, test, TH-DeepSIF validation, figures, zip);
every step shows its commands, the plumbing (running / logging, tables, figures) is imported from pipeline.py.  The upper source frequency is the variable BB_HIGH_HZ in the first code cell."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
code = lambda t: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}
md = lambda t: {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}

INTRO = """
# ViT-ESI, **75 electrodes (the original DeepSIF / TH-DeepSIF set)**, broadband sources with a **chosen upper frequency `BB_HIGH_HZ`**, uniform 5-15 dB training noise

**Settings panel (right):** Accelerator **GPU T4 x2**, Internet **On**, Add Input **`praneethanjana/th-deepsif-validation-data`** (only step 5 needs it; without it that step is skipped). Then **Run All**.

The only value to change is **`BB_HIGH_HZ`** (first code cell): the sources are band-limited broadband noise x ERP in 1 ... `BB_HIGH_HZ` Hz (must be below 450 Hz = 0.9 x Nyquist). Data generation, checks, training, evaluation, the model name, the results folder (`results_75_bb<BB_HIGH_HZ>_uniform/`) and the zip all follow it.

Same recipe as the previous broadband notebook: SEREEGA sources with 1-4 patches, **8000 samples seed 0** (80 % training / 20 % validation), **2000 test samples seed 1**, ViT 256-6-8-512, Adam, cosine loss, 32 samples per GPU x 2 GPUs, 16-bit, 100 epochs, weights of the lowest validation loss, the previous team's original 75-electrode leadfield, training SNR drawn **uniformly from 5-15 dB for every sample every time it is loaded**.
**Evaluation** = whole time window (max |J| over 500 samples per region, truth = union of the true patches): Otsu symmetric error (TH-DeepSIF), Otsu precision / recall, AUC, AUPRC, Wasserstein-1 and skill, peak distance, energy fraction; ViT-ESI and sLORETA on the test set at 5 / 10 / 15 dB and on the TH-DeepSIF simulated trials.
The commands of every step are shown below; running / logging, tables and figures come from `pipeline.py` and the scripts in `kaggle_75_final/` of the repository. `QUICK_TEST = True` is a ~5-minute dry run.
"""
SETTINGS = '''
# ============================ settings
BB_HIGH_HZ = 350.0          # <<< upper limit of the broadband sources (Hz), the value to change (below 450)
QUICK_TEST = False          # True: tiny dry run of the whole pipeline (60 train / 20 test samples, 2 epochs)

REPO_URL, BRANCH = "https://github.com/fernandonpa/185_head-training.git", "main"
N_TRAIN, N_TEST = 8000, 2000            # training samples (20 % become the validation set), test samples
SEED_TRAIN, SEED_TEST = 0, 1
N_EPOCHS, BATCH_PER_GPU, NUM_WORKERS, PRECISION, PER_VALID = 100, 32, 4, "16-mixed", 0.2
BB_RATIO, BB_LOW_HZ, BB_ORDER = 1.0, 1.0, 4                  # broadband carrier: amplitude ratio, lower edge (Hz), Butterworth order
SNR_LO, SNR_HI, SNR_DIST = 5.0, 15.0, "uniform"              # training SNR: U(5, 15) dB per sample per load (the original broadband method)
EEG_SNR_ARG = 10                                             # required by main_train.py, ignored (replaced by the random draw)
EVAL_SNRS = [5, 10, 15]                                      # test SNRs (dB)
THDATA_N_PER_COND, BAND_HZ = 1000, (80, 200)                 # TH-DeepSIF validation: trials per condition, band-pass of the second input version
N_EVAL_SHARDS = 4                                            # evaluation processes (2 per GPU)
'''
ENV = '''
import os, sys, time, subprocess
from pathlib import Path
REPO_DIR = Path("/kaggle/working/185_head-training")
subprocess.run(f"rm -rf {REPO_DIR} && git clone -q --depth 1 --branch {BRANCH} {REPO_URL} {REPO_DIR}", shell=True, check=True)
sys.path.insert(0, str(REPO_DIR / "kaggle_75_final"))
import pipeline as P                                           # run / log helpers, tables, figures (the commands of each step are below)
P.setup(REPO_DIR, **{k: v for k, v in globals().items() if k in P.DEFAULTS})
C = P.C
N_TRAIN, N_TEST, N_EPOCHS, BATCH_PER_GPU, THDATA_N_PER_COND, BB_HIGH_HZ = (C[k] for k in ("N_TRAIN", "N_TEST", "N_EPOCHS", "BATCH_PER_GPU", "THDATA_N_PER_COND", "BB_HIGH_HZ"))          # QUICK_TEST shrinks these
RESULTS, DATA_ROOT, REF_ROOT, SIMU, LOGS, BB_DIR, TRAIN_REC = (C[k] for k in ("RESULTS", "DATA_ROOT", "REF_ROOT", "SIMU", "LOGS", "BB_DIR", "TRAIN_REC"))
TRAIN_NAME, TEST_NAME, LEADFIELD, SCRIPTS, MODEL = C["TRAIN_NAME"], C["TEST_NAME"], C["LEADFIELD"], C["SCRIPTS"], C["MODEL"]
print("upper source frequency:", C["BB_HIGH_HZ"], "Hz | run:", C["RUN_NAME"], "| results:", RESULTS)
'''
GEN1 = '''
# the team's SEREEGA generator, patched (exact match) into a broadband version; the band is taken from ESI_BB_* below
BBH = REPO_DIR / "kaggle_185_broadband"; GEN_DIR = REPO_DIR / "data_generation" / "sereega_broadband"
P.run([sys.executable, BBH / "make_broadband_generator.py", REPO_DIR, GEN_DIR], "make_broadband_generator.log")
GEN_ENV = {"ESI_GENERATOR": str(GEN_DIR / "simu_extended_source_bb.py"), "ESI_BB_RATIO": str(BB_RATIO), "ESI_BB_LOW": str(BB_LOW_HZ), "ESI_BB_HIGH": str(BB_HIGH_HZ), "ESI_BB_ORDER": str(BB_ORDER)}
print(GEN_ENV)
'''
GEN2 = '''
# reference: 100 samples of the team's ORIGINAL (ERP-only) generator, only to compare the spectra in the next check (deleted afterwards)
P.run([sys.executable, REPO_DIR / "kaggle_185" / "generate_data_185.py", "--root", REF_ROOT, "--logs_dir", LOGS / "reference", "--n_train", 100, "--n_test", 20, "--train_name", "ref_erp_only",
       "--test_name", "ref_test", "--seed_train", SEED_TRAIN, "--seed_test", SEED_TEST], "data_generation_reference.log", cwd=REPO_DIR)
'''
GEN3 = '''
t0 = time.time()
P.run([sys.executable, REPO_DIR / "kaggle_185" / "generate_data_185.py", "--root", DATA_ROOT, "--logs_dir", LOGS, "--n_train", N_TRAIN, "--n_test", N_TEST, "--train_name", TRAIN_NAME,
       "--test_name", TEST_NAME, "--seed_train", SEED_TRAIN, "--seed_test", SEED_TEST], "data_generation.log", env=GEN_ENV, cwd=REPO_DIR)       # sources of the band 1 ... BB_HIGH_HZ
C["STEP_TIMES"]["data_generation_s"] = time.time() - t0
P.print_data_manifest()
'''
VER = '''
# checks of the broadband data and of the random training SNR (stops if anything fails): band, EEG = leadfield x sources, spectrum vs the ERP-only reference, SNR distribution
P.run([sys.executable, "-I", SCRIPTS / "verify_broadband.py", "--repo", REPO_DIR, "--root", DATA_ROOT, "--split", TRAIN_NAME, "--reference_root", REF_ROOT, "--reference_split", "ref_erp_only",
       "--out", BB_DIR, "--snr_lo", SNR_LO, "--snr_hi", SNR_HI, "--n_check", 100, "--leadfield", LEADFIELD], "verify_broadband.log")
P.show_check_figures()
'''
TRAIN = '''
t0 = time.time()
cmd = [sys.executable, SCRIPTS / "train_bb.py", TRAIN_NAME, "-results_path", RESULTS / "main_train_output",
       "-simu_type", "sereega", "-source_space", "fsav_994", "-electrode_montage", "standard_1020", "-orientation", "constrained",
       "-model", "VIT", "-to_load", N_TRAIN, "-per_valid", PER_VALID, "-n_times", 500, "-eeg_snr", EEG_SNR_ARG,
       "-loss", "cosine", "-scaler", "linear", "-batch_size", BATCH_PER_GPU, "-num_workers", NUM_WORKERS, "-precision", PRECISION,
       "-leadfield_mat", LEADFIELD, "-vit_embed_dim", 256, "-vit_depth", 6, "-vit_heads", 8, "-vit_mlp_dim", 512, "-vit_dropout", 0.1,
       "-simu_folder", SIMU / TRAIN_NAME, "-n_epochs", N_EPOCHS]
P.run(cmd, "training.log", env={"ESI185_RECORDS_DIR": str(TRAIN_REC), "ESI_SNR_RANGE": f"{SNR_LO},{SNR_HI}", "ESI_SNR_DIST": SNR_DIST}, cwd=REPO_DIR / "model_training")
C["STEP_TIMES"]["training_s"] = time.time() - t0
P.training_report()
'''
TEST = '''
t0 = time.time()
weights, store = P.prepare_test()                      # cortical distances, best weights -> results/models, compact test sources
PER_SAMPLE = RESULTS / "per_sample"; PER_SAMPLE.mkdir(exist_ok=True)
for snr in EVAL_SNRS:                                  # N_EVAL_SHARDS processes, spread over the GPUs
    P.parallel([[sys.executable, SCRIPTS / "esi_eval_final.py", "--repo", REPO_DIR, "--store", store, "--esi", SCRIPTS, "--out", PER_SAMPLE, "--n", N_TEST, "--snr", snr,
                 "--shard", k, "--nshards", N_EVAL_SHARDS, "--device", f"cuda:{k % C['n_gpus']}", "--batch", 32, "--threads", 1, "--tag", "test",
                 "--model", f"{MODEL}={weights}"] for k in range(N_EVAL_SHARDS)], f"eval_test_{snr}dB")
    print(snr, "dB done", f"({time.time() - t0:.0f} s so far)")
C["STEP_TIMES"]["test_s"] = time.time() - t0
P.summarize_test()                                     # tables: median [95 % CI] per test SNR and per number of patches
'''
TH = '''
t0 = time.time(); TH_DIR = RESULTS / "thdata_validation"; TH_DIR.mkdir(exist_ok=True)
TH_ROOT = P.find_thdata_root()                         # None (step skipped) if the dataset is not attached
if TH_ROOT is not None:
    P.parallel([[sys.executable, "-I", SCRIPTS / "eval_thdata_final.py", "--repo", REPO_DIR, "--data_root", TH_ROOT, "--esi", SCRIPTS, "--out", TH_DIR, "--n", THDATA_N_PER_COND,
                 "--shard", g, "--nshards", C["n_gpus"], "--device", f"cuda:{g}", "--threads", 2, "--inputs", "wide,band", "--band", f"{BAND_HZ[0]},{BAND_HZ[1]}",
                 "--model", f"{MODEL}={weights}"] for g in range(C["n_gpus"])], "thdata_eval")
    C["STEP_TIMES"]["thdata_validation_s"] = time.time() - t0
    P.summarize_thdata()
'''
cells = [md(INTRO), code(SETTINGS), code(ENV), md("## 1. Check the GPUs, get the code, record the environment"), code("P.check_environment()"),
         code("# configuration check: leadfield, electrode list / order, region map and source positions are verified (md5, shapes, names) before anything is generated or trained\nP.run([sys.executable, REPO_DIR / \"kaggle_185\" / \"check_config_185.py\"], \"config_check.log\", cwd=REPO_DIR)"),
         md("## 2. Broadband generator, data generation and checks"), code(GEN1), code(GEN2), code(GEN3), code(VER), code("# look at one generated sample and keep the picture\nP.sample_figure()"),
         md("## 3. Train ViT-ESI on both GPUs"), code(TRAIN),
         md("## 4. Test on the test samples at 5, 10 and 15 dB (whole window, all metrics, ViT-ESI and sLORETA)"), code(TEST),
         md("## 5. Validation on the TH-DeepSIF simulated trials (without band filter and with an 80-200 Hz band-pass)"), code(TH),
         md("## 6. Figures and summary report"), code("P.figures_and_summary()"),
         md("## 7. Zip the results folder (download this file)"), code("P.package()")]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = HERE / "ViTESI_75_bb_variable_kaggle.ipynb"; json.dump(nb, open(out, "w", encoding="utf8"), indent=1); print("written", out.name, len(cells), "cells")
