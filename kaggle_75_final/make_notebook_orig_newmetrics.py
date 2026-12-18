"""Builds ViTESI_75_broadband_newmetrics_kaggle.ipynb from the ORIGINAL broadband notebook (kaggle_75_broadband/ViTESI_75_broadband_snr5_15_kaggle.ipynb): the architecture is unchanged
(embedded helper files, run() with logs, one cell per step); only the evaluation is replaced by the final metrics (whole window W6a: Otsu symmetric error (TH-DeepSIF), AUC, AUPRC, Wasserstein-1 and skill,
peak distance, energy fraction, Otsu precision, recall) on the simulated test set and on the TH-DeepSIF simulated trials.  Small additions: results / data names follow BB_HIGH_HZ, data in /tmp, band-aware data check.
python -P make_notebook_orig_newmetrics.py"""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "kaggle_75_broadband" / "ViTESI_75_broadband_snr5_15_kaggle.ipynb"
nb = json.load(open(SRC, encoding="utf8"))
cells = nb["cells"]
code = lambda t: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}
md = lambda t: {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
src = lambda c: "".join(c["source"])
def put(c, t): c["source"] = t.splitlines(True)
def sub(t, a, b, n=1):
    assert t.count(a) == n, (a[:60], t.count(a)); return t.replace(a, b)

# ------------------------------------------------------------------ 0: intro
t = src(cells[0])
t = sub(t, "# ViT-ESI, **75 electrodes (TH-DeepSIF's original set)**, broadband (1-300 Hz) sources, random training SNR 5-15 dB -- generate -> train -> test -> validate on the TH-DeepSIF data",
        "# ViT-ESI, **75 electrodes (TH-DeepSIF's original set)**, broadband sources (1 ... `BB_HIGH_HZ` Hz, default 300), random training SNR 5-15 dB -- generate -> train -> test -> validate on the TH-DeepSIF data (final evaluation metrics)")
t = sub(t, "ERP **x (1 + band-limited carrier 1-300 Hz)**", "ERP **x (1 + band-limited carrier 1 ... `BB_HIGH_HZ` Hz)**")
t = sub(t, "Besides the new model, the 6000-sample ERP-only ViT-ESI and the previous team's original ViT-ESI (both from the repository, `kaggle_thdeepsif_test/weights/`) are run on the same input for comparison. ", "sLORETA is run on the same input as the reference, in the implementation of TH-DeepSIF (MNE-Python: vertex level, free leadfield with cortex normals, depth weighting 0.9, average reference, lambda2 = 1/9, first vertex of each region; `sloreta_th.py`). ")
t = sub(t, "Files in `results_75_bb/` (zipped to `/kaggle/working/results_75_bb.zip`): `training/`, `test/` (10 dB), `test_snr5/`, `test_snr15/`, `test_by_snr.csv`, `thdata_validation/`, ",
        "**Evaluation (final metrics).** One map per sample = the **whole time window** (maximum of |J| over the 500 samples, per region), truth = the union of all true patches. Metrics: **Otsu symmetric location error** (as in TH-DeepSIF), **AUC**, **AUPRC**, **Wasserstein-1 distance** (mm) and **Wasserstein skill**, **peak distance**, **energy fraction**, Otsu **precision** and **recall**; median over samples with a 95 % bootstrap interval; ViT-ESI and sLORETA.\n\n"
        "Files in `results_75_bb<BB_HIGH_HZ>/` (zipped to `/kaggle/working/results_75_bb<BB_HIGH_HZ>.zip`): `training/`, `per_sample/`, `test_per_sample.csv`, `test_summary_by_snr_model.csv`, `test_summary_10dB_by_patches_model.csv`, `thdata_validation/`, ")
t = sub(t, "The generated data go to `/kaggle/temp` and are not saved.", "The generated data go to `/tmp` and are not saved.")
put(cells[0], t)

# ------------------------------------------------------------------ 1: settings (unchanged except the comment on the variable)
t = src(cells[1]); t = sub(t, "BB_LOW_HZ, BB_HIGH_HZ, BB_ORDER = 1.0, 300.0, 4", "BB_LOW_HZ, BB_HIGH_HZ, BB_ORDER = 1.0, 300.0, 4        # BB_HIGH_HZ: upper limit of the broadband sources (Hz), the value to change (below 450); everything follows it")
put(cells[1], t)

# ------------------------------------------------------------------ 2: names follow the band, data in /tmp
t = src(cells[2])
t = sub(t, 'TEMP = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else WORK        # /kaggle/temp is not saved with the notebook output', 'TEMP = Path("/tmp")                       # the generated data go to /tmp: not part of the notebook output')
t = sub(t, 'DATA_ROOT = TEMP / "data_75_bb"\nRESULTS = WORK / "results_75_bb"', 'RUN_NAME = f"75_bb{BB_HIGH_HZ:g}"                # results / data / zip names follow the upper source frequency\nDATA_ROOT = TEMP / f"data_{RUN_NAME}"\nRESULTS = WORK / f"results_{RUN_NAME}"')
t = sub(t, 'REF_ROOT = TEMP / "data_75_reference_erp_only"', 'REF_ROOT = TEMP / f"data_{RUN_NAME}_reference_erp_only"')
put(cells[2], t)
t = src(cells[4]); t = sub(t, '"(/kaggle/temp is not saved with the notebook output)" if str(DATA_ROOT).startswith("/kaggle/temp") else "(WARNING: /kaggle/temp not found, data will count towards the notebook output)"', '"(not saved with the notebook output)"'); put(cells[4], t)

# ------------------------------------------------------------------ 7: the band-aware data check replaces the embedded verify_broadband.py
VER = (HERE / "verify_broadband.py").read_text(encoding="utf8")
t = src(cells[7]); m = re.search(r"^for n, t in EMBEDDED\.items\(\):", t, re.M); assert m
t = t[:m.start()] + "# band-aware version of the data check (reads the upper limit of the generated band; also accepts ESI_SNR_DIST, default 'uniform')\nEMBEDDED['verify_broadband.py'] = " + repr(VER) + "\n" + t[m.start():]
put(cells[7], t)

# ------------------------------------------------------------------ evaluation files (embedded like the other helpers)
EVAL_FILES = ["esi_metrics.py", "esi_geo.py", "esi_stats.py", "esi_final_metrics.py", "esi_eval_final.py", "eval_thdata_final.py", "sloreta_th.py"]
embedded = "{\n" + "".join(f"    {n!r}: {(HERE / n).read_text(encoding='utf8')!r},\n" for n in EVAL_FILES) + "}"

MET_DEF = '''
MET = ["otsu_le_sym", "auc", "auprc", "w1", "w1_skill", "peak_euc", "energy_frac", "otsu_precision", "otsu_recall"]
NAMES = {"otsu_le_sym": "Otsu symmetric LE (mm)", "auc": "AUC", "auprc": "AUPRC", "w1": "Wasserstein-1 (mm)", "w1_skill": "Wasserstein skill", "peak_euc": "peak distance (mm)",
         "energy_frac": "energy fraction", "otsu_precision": "Otsu precision", "otsu_recall": "Otsu recall"}
MODEL = f"ViT-ESI 75 (1-{BB_HIGH_HZ:g} Hz, SNR U({SNR_LO:g},{SNR_HI:g}))"
'''
STEP4_A = '''
# the evaluation files (whole-window metrics), embedded like the helper files above
t0 = time.time()
ESI = REPO_DIR / "kaggle_75_eval"; ESI.mkdir(exist_ok=True)
EMBEDDED_EVAL = ''' + embedded + '''
for n, t in EMBEDDED_EVAL.items():
    (ESI / n).write_text(t, encoding="utf-8")
''' + MET_DEF + '''
def run_parallel(cmds, log_prefix):
    # start all commands at once, wait for them, show the tail of the log of one that failed
    procs = []
    for k, cmd in enumerate(cmds):
        lg = open(LOGS / f"{log_prefix}_{k}.log", "w"); procs.append((subprocess.Popen([str(c) for c in cmd], stdout=lg, stderr=subprocess.STDOUT, text=True, cwd=str(REPO_DIR)), lg))
    for p, lg in procs: p.wait(); lg.close()
    bad = [k for k, (p, _) in enumerate(procs) if p.returncode]
    if bad: print(open(LOGS / f"{log_prefix}_{bad[0]}.log").read()[-2500:]); raise RuntimeError(f"{log_prefix} failed: {[procs[k][0].returncode for k in bad]}")

def show_table(S, idx, label):
    t = S[S.metric.isin(MET)].copy(); t["value"] = t.apply(lambda r: "%.3f [%.3f, %.3f]" % (r["median"], r.ci_low, r.ci_high), axis=1); t["metric"] = t.metric.map(NAMES)
    print(label); print(t.pivot_table(index=idx + ["metric"], columns="model", values="value", aggfunc="first", sort=False).to_string())

WEIGHTS = TRAIN_REC / ("best_val_model.pt" if EVAL_WEIGHTS == "best_val" else "last_model.pt"); assert WEIGHTS.exists(), WEIGHTS
(RESULTS / "models").mkdir(exist_ok=True); shutil.copy(WEIGHTS, RESULTS / "models" / WEIGHTS.name)
subprocess.run([sys.executable, str(ESI / "esi_geo.py")], env={**os.environ, "ESI_REPO": str(REPO_DIR)}, check=True)            # cortical graph distances (Wasserstein, peak distance)
sys.path.insert(0, str(REPO_DIR / "model_training")); sys.path.insert(0, str(ESI))
from electrode_token import sources as SS
import esi_stats as ST
STORE = TEMP / "test_store.npz"; SS.compact(simu / TEST_NAME, N_TEST, STORE)           # true sources of the test samples (patches, waveforms)
st = SS.SourceStore(STORE); assert len(st) == N_TEST and st.has_meta
npatch = np.diff(st.np_off); print("test set: patches per sample:", {int(k): int((npatch == k).sum()) for k in np.unique(npatch)})
'''
STEP4_B = '''
PER_SAMPLE = RESULTS / "per_sample"; PER_SAMPLE.mkdir(exist_ok=True)
for snr in EVAL_SNRS:                      # N_EVAL_SHARDS processes at once, spread over the GPUs; every sample: whole window, truth = union of the true patches
    run_parallel([[sys.executable, ESI / "esi_eval_final.py", "--repo", REPO_DIR, "--store", STORE, "--esi", ESI, "--out", PER_SAMPLE, "--n", N_TEST, "--snr", snr, "--shard", k, "--nshards", 4,
                   "--device", f"cuda:{k % n_gpus}", "--batch", 32, "--threads", 1, "--tag", "test", "--model", f"{MODEL}={WEIGHTS}"] for k in range(4)], f"eval_test_{snr}dB")
    print(snr, "dB done", f"({time.time() - t0:.0f} s so far)")
STEP_TIMES["test_s"] = time.time() - t0
import pandas as pd
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 500)
D = pd.concat([pd.read_csv(f) for f in sorted(PER_SAMPLE.glob("test_*dB_shard*.csv"))], ignore_index=True); D.to_csv(RESULTS / "test_per_sample.csv", index=False)
assert D.groupby(["snr_db", "model"])["sample"].nunique().eq(N_TEST).all(), "missing samples"; D["peak_in_truth"] = D.peak_in_truth.astype(float)
S1 = ST.summarize(D, ["snr_db", "model"], MET + ["peak_in_truth", "energy_gain", "dispersion", "otsu_n_active"]); S1.to_csv(RESULTS / "test_summary_by_snr_model.csv", index=False)
S2 = ST.summarize(D[D.snr_db == PRIMARY_SNR], ["n_patches", "model"], MET); S2.to_csv(RESULTS / f"test_summary_{PRIMARY_SNR}dB_by_patches_model.csv", index=False)
for snr in EVAL_SNRS: show_table(S1[S1.snr_db == snr], ["snr_db"], f"===== TEST SET, whole window (W6a), {snr} dB: median [95% CI] over {N_TEST} samples")
show_table(S2, ["n_patches"], f"===== {PRIMARY_SNR} dB by number of patches (median [95% CI])")
'''
STEP5 = '''
t0 = time.time()
THV = RESULTS / "thdata_validation"; THV.mkdir(exist_ok=True)
metas = sorted(glob.glob("/kaggle/input/**/trial_metadata.mat", recursive=True)); print("trial_metadata.mat found:", metas)
TH_ROOT = None
for m in metas:
    parts = Path(m).parts
    if "single_source" in parts: TH_ROOT = Path(*parts[:parts.index("single_source")])
RUN_THDATA = TH_ROOT is not None and any("two_source" in Path(m).parts for m in metas)
if not RUN_THDATA:
    print("WARNING: the dataset praneethanjana/th-deepsif-validation-data is not attached (Add Input), step 5 is skipped.")
else:           # ViT-ESI and sLORETA on the simulated trials, input without band filter and with the 80-200 Hz band-pass, whole window, same metrics
    run_parallel([[sys.executable, "-I", ESI / "eval_thdata_final.py", "--repo", REPO_DIR, "--data_root", TH_ROOT, "--esi", ESI, "--out", THV, "--n", THDATA_N_PER_COND, "--shard", g, "--nshards", n_gpus,
                   "--device", f"cuda:{g}", "--threads", 2, "--inputs", "wide,band", "--band", f"{BAND_HZ[0]},{BAND_HZ[1]}", "--model", f"{MODEL}={WEIGHTS}"] for g in range(n_gpus)], "thdata_eval")
    STEP_TIMES["thdata_validation_s"] = time.time() - t0; print(f"evaluation: {STEP_TIMES['thdata_validation_s']:.0f} s")
'''
STEP5_B = '''
if RUN_THDATA:
    T = pd.concat([pd.read_csv(f) for f in sorted(THV.glob("thdata_final_shard*.csv"))], ignore_index=True); T.to_csv(THV / "per_trial_all.csv", index=False); T["peak_in_truth"] = T.peak_in_truth.astype(float)
    print("trials per condition:", T.groupby("condition").trial.nunique().to_dict(), "| rows:", len(T))
    S3 = ST.summarize(T, ["condition", "input", "model"], MET + ["peak_in_truth"]); S3.to_csv(THV / "thdata_summary_by_condition_input_model.csv", index=False)
    for cond in ("single_source", "two_source"):
        show_table(S3[S3.condition == cond], ["input"], f"===== TH-DeepSIF validation trials, {cond}: whole window (W6a), median [95% CI] over {THDATA_N_PER_COND} trials, SNR 5-20 dB")
    T["snr_bin"] = pd.cut(T.snr_db, [0, 10, 15, 25], labels=["5-10 dB", "10-15 dB", "15-20 dB"])
    S4 = ST.summarize(T, ["condition", "input", "snr_bin", "model"], ["otsu_le_sym", "auc", "w1_skill"]); S4.to_csv(THV / "thdata_summary_by_snr_bin.csv", index=False)
    print("\\nmedian by SNR bin (no band filter):"); print(S4[S4.input == "no band filter"].pivot_table(index=["condition", "snr_bin", "metric"], columns="model", values="median", sort=False).round(3).to_string())
'''
STEP6 = '''
manifest["timings_s"] = {k: round(v, 1) for k, v in STEP_TIMES.items()} | {"total_so_far_s": round(time.time() - T_START, 1)}
manifest["weights_tested"] = str(WEIGHTS.name)
(RESULTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
ep.plot(x="epoch", y=["train_loss", "val_loss"], figsize=(8, 3), title="loss"); plt.savefig(FIGS / "fig_training_curves.png", dpi=120); plt.close()
for S, x, xlabel, ticks, name in ((S1, "snr_db", "test SNR (dB)", EVAL_SNRS, "fig_test_metrics_by_snr.png"), (S2, "n_patches", f"number of patches ({PRIMARY_SNR} dB)", [1, 2, 3, 4], "fig_test_metrics_by_patches.png")):
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.4))
    for a_, met in zip(ax, ["otsu_le_sym", "auc", "w1_skill", "peak_euc"]):
        for model, g in S[S.metric == met].groupby("model"):
            g = g.sort_values(x); a_.errorbar(g[x], g["median"], yerr=[g["median"] - g.ci_low, g.ci_high - g["median"]], marker="o", capsize=3, label=model)
        a_.set_title(NAMES[met]); a_.set_xlabel(xlabel); a_.set_xticks(ticks)
    ax[0].legend(fontsize=7); fig.suptitle("simulated test set, whole window (W6a): median with 95% CI"); fig.tight_layout(); fig.savefig(FIGS / name, dpi=120); plt.show()
lines = [f"# {MODEL}: broadband 1-{BB_HIGH_HZ:g} Hz, training SNR U({SNR_LO:g}, {SNR_HI:g}) dB\\n", f"git commit {COMMIT}; {N_TRAIN} training samples (seed {SEED_TRAIN}, {int(PER_VALID * 100)} % validation), {N_TEST} test samples (seed {SEED_TEST}); {N_EPOCHS} epochs\\n",
         "Evaluation: whole time window (W6a, max |J| over the 500 samples), truth = union of the true patches; median over samples\\n"]
for snr in EVAL_SNRS:
    t = S1[(S1.snr_db == snr) & S1.metric.isin(MET)].copy(); t["metric"] = t.metric.map(NAMES)
    lines.append(f"\\n## test set, {snr} dB\\n\\n" + t.pivot_table(index="metric", columns="model", values="median", sort=False).round(3).to_string() + "\\n")
(RESULTS / "SUMMARY.md").write_text("\\n".join(lines)); print((RESULTS / "SUMMARY.md").read_text()[:3500])
'''
# ------------------------------------------------------------------ assemble: 0-14 kept, step 4 (15,16) replaced, step 5 (17,18,19) replaced, step 6 (20,21), 22, 23
out = cells[:15]
out += [md("## 4. Test on the 2000 test samples at 5, 10 and 15 dB (whole window, final metrics, ViT-ESI and sLORETA)"), code(STEP4_A), code(STEP4_B)]
out += [md("## 5. Validation on the TH-DeepSIF simulated trials, without band filter and with an 80-200 Hz band-pass (both GPUs; whole window, final metrics)"), code(STEP5), code(STEP5_B)]
out += [cells[20], code(STEP6), cells[22]]
z = src(cells[23]); z = sub(z, 'ZIP = WORK / "results_75_bb.zip"', 'ZIP = WORK / f"results_{RUN_NAME}.zip"'); c23 = dict(cells[23]); put(c23, z); out.append(c23)
nb["cells"] = out
for c in nb["cells"]:
    if c["cell_type"] == "code": c["outputs"] = []; c["execution_count"] = None
for c in nb["cells"]:
    if c["cell_type"] == "code":
        import ast; ast.parse("".join(c["source"]).replace("%%", "%"))
# EVAL_WEIGHTS / n_gpus / PRIMARY_SNR / TRAIN_RUN_DIR (not used any more) come from the original settings cells
o = HERE / "ViTESI_75_broadband_newmetrics_kaggle.ipynb"; json.dump(nb, open(o, "w", encoding="utf8"), indent=1); print("written", o.name, len(out), "cells")
