"""Steps of the FINAL ViT-ESI 75 pipeline, imported by the notebooks (nothing else is needed in them).

Data generation: the previous team's SEREEGA generator made broadband (kaggle_185_broadband/make_broadband_generator.py: ERP x (1 + band-limited carrier)), upper limit 250 Hz; the team's 75 electrodes (leadfield_75_20k).
Training: the team's main_train.py (ViT 256-6-8-512) through train_bb.py; the training SNR of every sample (new draw at every load) comes from snr_range_patch.py: normal(10, 4.5) dB truncated to 5-15 dB by redrawing.
Evaluation (esi_eval_final.py, eval_thdata_final.py, esi_final_metrics.py): whole time window (W6a: max |J| over time per region), truth = union of the true patches; Otsu symmetric LE (TH-DeepSIF), Otsu precision / recall,
AUC, AUPRC, Wasserstein-1 and skill, peak distance, energy fraction; ViT-ESI and sLORETA on the simulated test set (5/10/15 dB) and on the TH-DeepSIF simulated trials.

Usage (notebook):  import pipeline as P;  P.setup(BB_HIGH_HZ=350);  P.check_environment();  P.config_check();  P.generate_data();  P.verify_data();  P.train();  P.evaluate_test();  P.validate_thdata();  P.figures_and_summary();  P.package()
"""
import glob, json, os, platform, shutil, subprocess, sys, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
C = {}                                           # configuration, paths and timings (filled by setup)
MET = ["otsu_le_sym", "auc", "auprc", "w1", "w1_skill", "peak_euc", "energy_frac", "otsu_precision", "otsu_recall"]
NAMES = {"otsu_le_sym": "Otsu symmetric LE (mm)", "auc": "AUC", "auprc": "AUPRC", "w1": "Wasserstein-1 (mm)", "w1_skill": "Wasserstein skill", "peak_euc": "peak distance (mm)",
         "energy_frac": "energy fraction", "otsu_precision": "Otsu precision", "otsu_recall": "Otsu recall"}


def run(cmd, log_name, env=None, cwd=None):
    """Run a command, show its output live, keep a copy in <results>/logs/<log_name>; raise if it fails."""
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    e = dict(os.environ, PYTHONUNBUFFERED="1", **(env or {}))
    t0 = time.time()
    with open(C["LOGS"] / log_name, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        p = subprocess.Popen(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); log.write(line)
        p.wait()
    print(f"[{log_name}] exit code {p.returncode}, {time.time() - t0:.0f}s", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{log_name} failed (exit {p.returncode}); see {C['LOGS'] / log_name}")


def _gpu_snapshot(tag):
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        (C["LOGS"] / f"nvidia_smi_{tag}.txt").write_text(r.stdout or r.stderr)
    except FileNotFoundError:
        pass


def parallel(cmds, log_prefix):
    """Start all commands at once, wait for them, raise (with the tail of the failing log) if one fails."""
    procs, logs = [], []
    for k, cmd in enumerate(cmds):
        lg = open(C["LOGS"] / f"{log_prefix}_{k}.log", "w"); logs.append(lg)
        procs.append(subprocess.Popen([str(c) for c in cmd], stdout=lg, stderr=subprocess.STDOUT, text=True, cwd=str(C["REPO_DIR"])))
    for p in procs: p.wait()
    for lg in logs: lg.close()
    rc = [p.returncode for p in procs]
    if any(rc):
        k = next(i for i, r in enumerate(rc) if r)
        print((C["LOGS"] / f"{log_prefix}_{k}.log").read_text()[-2500:]); raise RuntimeError(f"{log_prefix} failed, return codes {rc}")
    return rc


DEFAULTS = dict(
    QUICK_TEST=False,                              # True: tiny dry run of the whole pipeline (~5 min)
    N_TRAIN=8000, N_TEST=2000, SEED_TRAIN=0, SEED_TEST=1,
    N_EPOCHS=100, BATCH_PER_GPU=32, NUM_WORKERS=4, PRECISION="16-mixed", PER_VALID=0.2,
    BB_RATIO=1.0, BB_LOW_HZ=1.0, BB_HIGH_HZ=250.0, BB_ORDER=4,        # broadband sources: band 1 Hz ... BB_HIGH_HZ (must be below 0.9 x Nyquist = 450 Hz)
    SNR_LO=5.0, SNR_HI=15.0, SNR_DIST="uniform",                      # training SNR: 'uniform' = U(5, 15) dB per sample per load (the original broadband method); 'normal,10,4.5' = truncated bell
    EEG_SNR_ARG=10,                                                   # required by main_train.py, ignored (replaced by the random draw)
    EVAL_SNRS=[5, 10, 15], THDATA_N_PER_COND=1000, BAND_HZ=(80, 200), N_EVAL_SHARDS=4,
)


def setup(repo_dir=None, **s):
    """s: the settings of the notebook (QUICK_TEST, N_TRAIN, N_TEST, SEED_TRAIN, SEED_TEST, N_EPOCHS, BATCH_PER_GPU, NUM_WORKERS, PRECISION, PER_VALID, BB_RATIO, BB_LOW_HZ, BB_HIGH_HZ, BB_ORDER,
    SNR_LO, SNR_HI, SNR_DIST, EEG_SNR_ARG, EVAL_SNRS, THDATA_N_PER_COND, BAND_HZ, N_EVAL_SHARDS)."""
    """Every setting has a default (DEFAULTS); give only what differs, e.g. P.setup(BB_HIGH_HZ=350).  repo_dir: the cloned repository (default: the one this file is in)."""
    C.update(DEFAULTS); C.update(s); C["REPO_DIR"] = Path(repo_dir) if repo_dir else HERE.parent
    C["BB_HIGH_HZ"] = float(C["BB_HIGH_HZ"])
    assert 0 < C["BB_LOW_HZ"] < C["BB_HIGH_HZ"] < 450, f"BB_HIGH_HZ={C['BB_HIGH_HZ']} must be below 0.9 x Nyquist = 450 Hz (sampling rate 1000 Hz)"
    C.setdefault("RUN_NAME", f"75_bb{C['BB_HIGH_HZ']:g}_" + ("uniform" if C["SNR_DIST"] == "uniform" else "bell"))          # names of the results folder, the zip and the temporary data folder
    spec = C["SNR_DIST"]; desc = f"U({C['SNR_LO']:g},{C['SNR_HI']:g})" if spec == "uniform" else "N(" + ",".join(f"{float(v):g}" for v in spec.split(",")[1:]) + ")"
    C["MODEL"] = f"ViT-ESI 75 (1-{C['BB_HIGH_HZ']:g} Hz, SNR {desc})"
    if C["QUICK_TEST"]:
        C.update(N_TRAIN=60, N_TEST=20, N_EPOCHS=2, BATCH_PER_GPU=4, THDATA_N_PER_COND=20)
    os.environ["ESI_PIPELINE"] = "75"              # electrode configuration of the shared helper scripts (kaggle_185/config_185.py): the previous team's ORIGINAL 75 electrodes
    os.environ["ESI_SNR_DIST"] = C["SNR_DIST"]
    WORK = Path("/kaggle/working"); TEMP = Path("/tmp")          # generated data go to /tmp: not part of the notebook output
    C.update(WORK=WORK, TEMP=TEMP, DATA_ROOT=TEMP / f"data_{C['RUN_NAME']}", REF_ROOT=TEMP / f"data_{C['RUN_NAME']}_reference_erp_only", RESULTS=WORK / f"results_{C['RUN_NAME']}")
    R = C["RESULTS"]; C.update(LOGS=R / "logs", TRAIN_REC=R / "training", FIGS=R / "figures", BB_DIR=R / "broadband_checks")
    for d in (R, C["LOGS"], C["TRAIN_REC"], C["FIGS"], C["BB_DIR"]): d.mkdir(parents=True, exist_ok=True)
    C.update(TRAIN_NAME=f"train_{C['N_TRAIN']}", TEST_NAME=f"test_{C['N_TEST']}", T_START=time.time(), STEP_TIMES={},
             SIMU_REL="simulation/fsaverage/constrained/standard_1020/fsav_994/simu", LEADFIELD=C["REPO_DIR"] / "anatomy" / "leadfield_75_20k.mat",
             BBH=C["REPO_DIR"] / "kaggle_185_broadband", SCRIPTS=HERE)
    C["SIMU"] = C["DATA_ROOT"] / C["SIMU_REL"]


def check_environment():
    """GPUs, code version, packages; writes run_manifest.json."""
    import torch
    n_gpus = torch.cuda.device_count(); C["n_gpus"] = n_gpus
    print("CUDA available:", torch.cuda.is_available(), "| GPUs:", n_gpus)
    for i in range(n_gpus): print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    if n_gpus == 0: raise RuntimeError("No GPU: set Accelerator -> GPU T4 x2 in the Settings panel and restart.")
    if n_gpus < 2: print("WARNING: only one GPU is visible; training still works but is slower.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytorch-lightning", "mne", "colorednoise", "scikit-image"], check=True)
    import pytorch_lightning as pl, scipy
    commit = subprocess.check_output(["git", "-C", str(C["REPO_DIR"]), "rev-parse", "--short", "HEAD"], text=True).strip(); C["COMMIT"] = commit
    assert C["LEADFIELD"].is_file(), f"missing {C['LEADFIELD']}"
    keys = ("QUICK_TEST", "N_TRAIN", "N_TEST", "SEED_TRAIN", "SEED_TEST", "N_EPOCHS", "BATCH_PER_GPU", "NUM_WORKERS", "PRECISION", "PER_VALID", "BB_RATIO", "BB_LOW_HZ", "BB_HIGH_HZ", "BB_ORDER", "SNR_LO", "SNR_HI", "SNR_DIST", "EVAL_SNRS")
    C["manifest"] = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), git_commit=commit, settings={k: C[k] for k in keys} | dict(GLOBAL_BATCH=C["BATCH_PER_GPU"] * max(1, n_gpus)),
                         environment=dict(python=sys.version.split()[0], torch=torch.__version__, pytorch_lightning=pl.__version__, numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                                          cpu_count=os.cpu_count(), gpus=[torch.cuda.get_device_name(i) for i in range(n_gpus)]), paths=dict(data_root=str(C["DATA_ROOT"]), results=str(C["RESULTS"])))
    (C["RESULTS"] / "run_manifest.json").write_text(json.dumps(C["manifest"], indent=2)); _gpu_snapshot("before_training")
    print("repo commit", commit); print(json.dumps(C["manifest"]["settings"], indent=1))


def config_check():
    """Leadfield, electrode list / order, region map and source positions are verified (md5, shape, rank, names) before anything is generated or trained."""
    run([sys.executable, C["REPO_DIR"] / "kaggle_185" / "check_config_185.py"], "config_check.log", cwd=C["REPO_DIR"])


def generate_data():
    """Broadband generator (exact-match patch of the team's generator), 100 ERP-only reference samples (spectrum comparison), training data (seed 0) and test data (seed 1); stops if a check fails."""
    t0 = time.time(); R = C["REPO_DIR"]; gen_dir = R / "data_generation" / "sereega_broadband"
    run([sys.executable, C["BBH"] / "make_broadband_generator.py", R, gen_dir], "make_broadband_generator.log")
    env = {"ESI_GENERATOR": str(gen_dir / "simu_extended_source_bb.py"), "ESI_BB_RATIO": str(C["BB_RATIO"]), "ESI_BB_LOW": str(C["BB_LOW_HZ"]), "ESI_BB_HIGH": str(C["BB_HIGH_HZ"]), "ESI_BB_ORDER": str(C["BB_ORDER"])}
    print(env)
    run([sys.executable, R / "kaggle_185" / "generate_data_185.py", "--root", C["REF_ROOT"], "--logs_dir", C["LOGS"] / "reference", "--n_train", 100, "--n_test", 20, "--train_name", "ref_erp_only", "--test_name", "ref_test",
         "--seed_train", C["SEED_TRAIN"], "--seed_test", C["SEED_TEST"]], "data_generation_reference.log", cwd=R)
    run([sys.executable, R / "kaggle_185" / "generate_data_185.py", "--root", C["DATA_ROOT"], "--logs_dir", C["LOGS"], "--n_train", C["N_TRAIN"], "--n_test", C["N_TEST"], "--train_name", C["TRAIN_NAME"],
         "--test_name", C["TEST_NAME"], "--seed_train", C["SEED_TRAIN"], "--seed_test", C["SEED_TEST"]], "data_generation.log", env=env, cwd=R)
    C["STEP_TIMES"]["data_generation_s"] = time.time() - t0
    print_data_manifest()


def print_data_manifest():
    """sample counts, patch histogram and the broadband parameters of the generated data"""
    for k, v in json.load(open(C["DATA_ROOT"] / "data_manifest.json"))["splits"].items():
        print(k, "| samples", v["n_eeg_files"], "| patches", v["n_patch_hist"], "| orders", v["order_hist"], "| problems", v["problems"] or "none")
    print(open(C["SIMU"] / C["TRAIN_NAME"] / "broadband_params.json").read())


def verify_data():
    """Checks of the broadband data and of the random training SNR (stops if anything fails); one sample figure."""
    run([sys.executable, "-I", C["SCRIPTS"] / "verify_broadband.py", "--repo", C["REPO_DIR"], "--root", C["DATA_ROOT"], "--split", C["TRAIN_NAME"], "--reference_root", C["REF_ROOT"], "--reference_split", "ref_erp_only",
         "--out", C["BB_DIR"], "--snr_lo", C["SNR_LO"], "--snr_hi", C["SNR_HI"], "--n_check", 100, "--leadfield", C["LEADFIELD"]], "verify_broadband.log")
    show_check_figures(); sample_figure()


def show_check_figures():
    """spectrum and training-SNR figures written by verify_broadband.py; removes the ERP-only reference data"""
    from IPython.display import Image, display
    for f in ("fig_broadband_spectrum.png", "fig_training_snr.png"): display(Image(str(C["BB_DIR"] / f)))
    shutil.rmtree(C["REF_ROOT"], ignore_errors=True)


def sample_figure():
    """EEG and source waveforms of generated sample 1"""
    import matplotlib.pyplot as plt
    from scipy.io import loadmat
    d = C["SIMU"] / C["TRAIN_NAME"]
    eeg = loadmat(d / "eeg" / "infdb" / "1_eeg.mat", simplify_cells=True)["eeg_data"]["EEG"]; src = np.atleast_2d(loadmat(d / "sources" / "Jact" / "1_src_act.mat", simplify_cells=True)["Jact"]["Jact"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.5)); ax[0].plot(eeg.T, lw=0.3); ax[0].set_title(f"sample 1: EEG {eeg.shape} (75 electrodes, 500 samples at 1000 Hz, before noise)")
    ax[1].plot(src.T, lw=0.5); ax[1].set_title(f"active source waveforms ({src.shape[0]} regions)"); fig.tight_layout(); fig.savefig(C["FIGS"] / "fig_sample_data.png", dpi=120); plt.show()


def train():
    """Train ViT-ESI on both GPUs (the team's main_train.py through train_bb.py); the weights of the lowest validation loss are kept."""
    import matplotlib.pyplot as plt
    t0 = time.time(); R = C["REPO_DIR"]
    cmd = [sys.executable, C["SCRIPTS"] / "train_bb.py", C["TRAIN_NAME"], "-results_path", C["RESULTS"] / "main_train_output",
           "-simu_type", "sereega", "-source_space", "fsav_994", "-electrode_montage", "standard_1020", "-orientation", "constrained",
           "-model", "VIT", "-to_load", C["N_TRAIN"], "-per_valid", C["PER_VALID"], "-n_times", 500, "-eeg_snr", C["EEG_SNR_ARG"],
           "-loss", "cosine", "-scaler", "linear", "-batch_size", C["BATCH_PER_GPU"], "-num_workers", C["NUM_WORKERS"], "-precision", C["PRECISION"],
           "-leadfield_mat", C["LEADFIELD"], "-vit_embed_dim", 256, "-vit_depth", 6, "-vit_heads", 8, "-vit_mlp_dim", 512, "-vit_dropout", 0.1,
           "-simu_folder", C["SIMU"] / C["TRAIN_NAME"], "-n_epochs", C["N_EPOCHS"]]
    run(cmd, "training.log", env={"ESI185_RECORDS_DIR": str(C["TRAIN_REC"]), "ESI_SNR_RANGE": f"{C['SNR_LO']},{C['SNR_HI']}", "ESI_SNR_DIST": C["SNR_DIST"]}, cwd=R / "model_training")
    C["STEP_TIMES"]["training_s"] = time.time() - t0; training_report()


def training_report():
    """GPU snapshot after training, loss table and curve"""
    import matplotlib.pyplot as plt
    _gpu_snapshot("after_training")
    ep = pd.read_csv(C["TRAIN_REC"] / "training_epochs.csv")
    print(ep.tail(5).to_string()); print(f"epochs: {len(ep)} | best validation loss {ep.val_loss.min():.4f} at epoch {int(ep.loc[ep.val_loss.idxmin(), 'epoch'])}")
    ep.plot(x="epoch", y=["train_loss", "val_loss"], figsize=(8, 3), title="loss"); plt.savefig(C["FIGS"] / "fig_training_curves.png", dpi=120); plt.show()


def prepare_test():
    """cortical graph distances, best weights -> results/models, compact test store; returns (weights path, store path)"""
    R = C["REPO_DIR"]; S = C["SCRIPTS"]
    subprocess.run([sys.executable, str(S / "esi_geo.py")], env={**os.environ, "ESI_REPO": str(R)}, check=True)            # cortical graph distances (esi_geo.npz)
    sys.path.insert(0, str(R / "model_training")); sys.path.insert(0, str(S))
    from electrode_token import sources as SS
    import esi_stats as ST
    weights = C["TRAIN_REC"] / "best_val_model.pt"; assert weights.exists(), weights; C["WEIGHTS"] = weights
    (C["RESULTS"] / "models").mkdir(exist_ok=True); shutil.copy(weights, C["RESULTS"] / "models" / "best_val_model.pt")
    store = C["TEMP"] / "test_store.npz"; SS.compact(C["SIMU"] / C["TEST_NAME"], C["N_TEST"], store)
    st = SS.SourceStore(store); assert len(st) == C["N_TEST"] and st.has_meta
    npatch = np.diff(st.np_off); print("test set: patches per sample:", {int(k): int((npatch == k).sum()) for k in np.unique(npatch)})
    ff = np.fft.rfftfreq(500, 1e-3); sh = []
    for i in range(0, C["N_TEST"], max(1, C["N_TEST"] // 100)):
        pw = (np.abs(np.fft.rfft(st.dense(i), axis=1)) ** 2).sum(0); sh.append((pw[ff > C["BB_HIGH_HZ"]].sum() / pw.sum(), pw[ff > 34].sum() / pw.sum()))
    print(f"test sources: power above {C['BB_HIGH_HZ']:g} Hz {np.mean([v[0] for v in sh]):.4f} | above 34 Hz {np.mean([v[1] for v in sh]):.3f}")
    C["STORE"] = store; return weights, store


def evaluate_test():
    """Whole-window evaluation of the 2000 test samples at every test SNR (4 processes on 2 GPUs), summary tables with 95 % bootstrap intervals, tables by number of patches."""
    t0 = time.time(); R = C["REPO_DIR"]; S = C["SCRIPTS"]; weights, store = prepare_test()
    ps = C["RESULTS"] / "per_sample"; ps.mkdir(exist_ok=True); n_sh = C["N_EVAL_SHARDS"]
    for snr in C["EVAL_SNRS"]:
        parallel([[sys.executable, S / "esi_eval_final.py", "--repo", R, "--store", store, "--esi", S, "--out", ps, "--n", C["N_TEST"], "--snr", snr, "--shard", k, "--nshards", n_sh,
                    "--device", f"cuda:{k % C['n_gpus']}", "--batch", 32, "--threads", 1, "--tag", "test", "--model", f"{C['MODEL']}={weights}"] for k in range(n_sh)], f"eval_test_{snr}dB")
        print(snr, "dB done", f"({time.time() - t0:.0f} s so far)")
    C["STEP_TIMES"]["test_s"] = time.time() - t0; summarize_test()


def summarize_test():
    """collect the per-sample files of the test evaluation, median + 95 % bootstrap CI tables"""
    import esi_stats as ST
    ps = C["RESULTS"] / "per_sample"
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 500)
    D = pd.concat([pd.read_csv(f) for f in sorted(ps.glob("test_*dB_shard*.csv"))], ignore_index=True); D.to_csv(C["RESULTS"] / "test_per_sample.csv", index=False)
    assert D.groupby(["snr_db", "model"])["sample"].nunique().eq(C["N_TEST"]).all(), "missing samples"; D["peak_in_truth"] = D.peak_in_truth.astype(float)
    S1 = ST.summarize(D, ["snr_db", "model"], MET + ["peak_in_truth", "energy_gain", "dispersion", "otsu_n_active"]); S1.to_csv(C["RESULTS"] / "test_summary_by_snr_model.csv", index=False)
    S2 = ST.summarize(D[D.snr_db == 10], ["n_patches", "model"], MET); S2.to_csv(C["RESULTS"] / "test_summary_10dB_by_patches_model.csv", index=False); C["S1"], C["S2"] = S1, S2
    for snr in C["EVAL_SNRS"]: _show(S1[S1.snr_db == snr], ["snr_db"], f"===== TEST SET, whole window (W6a), {snr} dB: median [95% CI] over {C['N_TEST']} samples")
    _show(S2, ["n_patches"], "===== 10 dB by number of patches (median [95% CI])")


def _show(S, idx, label):
    t = S[S.metric.isin(MET)].copy(); t["value"] = t.apply(lambda r: "%.3f [%.3f, %.3f]" % (r["median"], r.ci_low, r.ci_high), axis=1); t["metric"] = t.metric.map(NAMES)
    print(label); print(t.pivot_table(index=idx + ["metric"], columns="model", values="value", aggfunc="first", sort=False).to_string())


def find_thdata_root():
    """folder of the attached dataset praneethanjana/th-deepsif-validation-data (None, with a warning, if it is not attached)"""
    metas = sorted(glob.glob("/kaggle/input/**/trial_metadata.mat", recursive=True)); print("trial_metadata.mat found:", metas)
    root = None
    for m in metas:
        parts = Path(m).parts
        if "single_source" in parts: root = Path(*parts[:parts.index("single_source")])
    if root is None or not any("two_source" in Path(m).parts for m in metas):
        print("WARNING: the dataset praneethanjana/th-deepsif-validation-data is not attached (Add Input): the TH-DeepSIF validation is skipped."); return None
    return root


def validate_thdata():
    """The same whole-window evaluation on the simulated trials of TH-DeepSIF (dataset praneethanjana/th-deepsif-validation-data), without band filter and with a band-pass, both GPUs."""
    t0 = time.time(); thv = C["RESULTS"] / "thdata_validation"; thv.mkdir(exist_ok=True); root = find_thdata_root()
    if root is None: return
    n_g = C["n_gpus"]; lo, hi = C["BAND_HZ"]
    parallel([[sys.executable, "-I", C["SCRIPTS"] / "eval_thdata_final.py", "--repo", C["REPO_DIR"], "--data_root", root, "--esi", C["SCRIPTS"], "--out", thv, "--n", C["THDATA_N_PER_COND"], "--shard", g, "--nshards", n_g,
                "--device", f"cuda:{g}", "--threads", 2, "--inputs", "wide,band", "--band", f"{lo},{hi}", "--model", f"{C['MODEL']}={C['WEIGHTS']}"] for g in range(n_g)], "thdata_eval")
    C["STEP_TIMES"]["thdata_validation_s"] = time.time() - t0; print(f"TH-DeepSIF validation: {C['STEP_TIMES']['thdata_validation_s']:.0f} s"); summarize_thdata()


def summarize_thdata():
    """collect the per-trial files of the TH-DeepSIF validation, tables (median + 95 % CI) by condition and input, and by SNR bin"""
    import esi_stats as ST
    thv = C["RESULTS"] / "thdata_validation"
    T = pd.concat([pd.read_csv(f) for f in sorted(thv.glob("thdata_final_shard*.csv"))], ignore_index=True); T.to_csv(thv / "per_trial_all.csv", index=False); T["peak_in_truth"] = T.peak_in_truth.astype(float)
    print("trials per condition:", T.groupby("condition").trial.nunique().to_dict(), "| rows:", len(T))
    S3 = ST.summarize(T, ["condition", "input", "model"], MET + ["peak_in_truth"]); S3.to_csv(thv / "thdata_summary_by_condition_input_model.csv", index=False)
    for cond in ("single_source", "two_source"):
        d = S3[(S3.condition == cond) & S3.metric.isin(MET)].copy(); d["value"] = d.apply(lambda r: "%.3f [%.3f, %.3f]" % (r["median"], r.ci_low, r.ci_high), axis=1); d["metric"] = d.metric.map(NAMES)
        print(f"\n===== TH-DeepSIF validation trials, {cond}: whole window (W6a), median [95% CI] over {C['THDATA_N_PER_COND']} trials, all SNR 5-20 dB")
        print(d.pivot_table(index=["input", "metric"], columns="model", values="value", aggfunc="first", sort=False).to_string())
    T["snr_bin"] = pd.cut(T.snr_db, [0, 10, 15, 25], labels=["5-10 dB", "10-15 dB", "15-20 dB"])
    S4 = ST.summarize(T, ["condition", "input", "snr_bin", "model"], ["otsu_le_sym", "auc", "w1_skill"]); S4.to_csv(thv / "thdata_summary_by_snr_bin.csv", index=False)
    print("\nmedian by SNR bin (no band filter):"); print(S4[S4.input == "no band filter"].pivot_table(index=["condition", "snr_bin", "metric"], columns="model", values="median", sort=False).round(3).to_string())


def figures_and_summary():
    import matplotlib.pyplot as plt
    S1, S2 = C["S1"], C["S2"]
    for S, x, xlabel, ticks, name in ((S1, "snr_db", "test SNR (dB)", C["EVAL_SNRS"], "fig_test_metrics_by_snr.png"), (S2, "n_patches", "number of patches (10 dB)", [1, 2, 3, 4], "fig_test_metrics_by_patches.png")):
        fig, ax = plt.subplots(1, 4, figsize=(17, 3.4))
        for a_, met in zip(ax, ["otsu_le_sym", "auc", "w1_skill", "peak_euc"]):
            for model, g in S[S.metric == met].groupby("model"):
                g = g.sort_values(x); a_.errorbar(g[x], g["median"], yerr=[g["median"] - g.ci_low, g.ci_high - g["median"]], marker="o", capsize=3, label=model)
            a_.set_title(NAMES[met]); a_.set_xlabel(xlabel); a_.set_xticks(ticks)
        ax[0].legend(fontsize=7); fig.suptitle("simulated test set, whole window (W6a): median with 95% CI"); fig.tight_layout(); fig.savefig(C["FIGS"] / name, dpi=120); plt.show()
    C["manifest"]["timings_s"] = {k: round(v, 1) for k, v in C["STEP_TIMES"].items()} | {"total_so_far_s": round(time.time() - C["T_START"], 1)}; C["manifest"]["weights_tested"] = C["WEIGHTS"].name
    (C["RESULTS"] / "run_manifest.json").write_text(json.dumps(C["manifest"], indent=2))
    lines = [f"# {C['MODEL']}: broadband 1-{C['BB_HIGH_HZ']:g} Hz, training SNR {C['SNR_DIST']} dB\n", f"git commit {C['COMMIT']}; {C['N_TRAIN']} training samples (seed {C['SEED_TRAIN']}, {int(C['PER_VALID'] * 100)} % validation), "
             f"{C['N_TEST']} test samples (seed {C['SEED_TEST']}); {C['N_EPOCHS']} epochs\n", "Evaluation: whole time window (W6a, max |J| over the 500 samples), truth = union of the true patches; median over samples\n"]
    for snr in C["EVAL_SNRS"]:
        t = S1[(S1.snr_db == snr) & S1.metric.isin(MET)].copy(); t["metric"] = t.metric.map(NAMES)
        lines.append(f"\n## test set, {snr} dB\n\n" + t.pivot_table(index="metric", columns="model", values="median", sort=False).round(3).to_string() + "\n")
    (C["RESULTS"] / "SUMMARY.md").write_text("\n".join(lines)); print((C["RESULTS"] / "SUMMARY.md").read_text()[:3000])


def package():
    """Zip the results folder (without the training output of the team's code)."""
    zp = C["WORK"] / f"results_{C['RUN_NAME']}.zip"
    if zp.exists(): zp.unlink()
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in C["RESULTS"].rglob("*"):
            if f.is_file() and "main_train_output" not in f.parts: z.write(f, f.relative_to(C["WORK"]))
    C["manifest"]["timings_s"]["total_s"] = round(time.time() - C["T_START"], 1); (C["RESULTS"] / "run_manifest.json").write_text(json.dumps(C["manifest"], indent=2))
    print(f"\nDONE in {(time.time() - C['T_START']) / 3600:.2f} h -> download {zp} ({zp.stat().st_size / 2**20:.0f} MB) from the Output tab (right panel -> Output).")
