"""Builds ViTESI_75_broadband_snr5_15_kaggle.ipynb from the 185-electrode broadband notebook (kaggle_185_broadband/ViTESI_185_broadband_snr5_15_kaggle.ipynb):
the same pipeline (broadband 1-300 Hz SEREEGA sources, SNR drawn per sample from 5-15 dB, generate -> train -> test) with the previous team's ORIGINAL 75-electrode configuration
(the electrodes / leadfield of TH-DeepSIF: profile "75" of kaggle_185/config_185.py), plus a last validation step on the TH-DeepSIF simulated trials with and without an 80-200 Hz band-pass."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
base = json.load(open(HERE.parent / "kaggle_185_broadband" / "ViTESI_185_broadband_snr5_15_kaggle.ipynb", encoding="utf8"))
S = lambda c: "".join(c["source"])
code = lambda t: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}
md = lambda t: {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def rep(t, old, new, n=1):
    assert t.count(old) == n, (old, t.count(old))
    return t.replace(old, new)


COMMON = [("results_185", "results_75"), ("data_185", "data_75"), ("leadfield_185_20k.mat", "leadfield_75_20k.mat"),
          ("(185 electrodes", "(75 electrodes"), ("185 electrodes", "75 electrodes"), ("185-electrode", "75-electrode")]
cells = []
for i, c in enumerate(base["cells"]):
    if i == 0:
        continue
    t = S(c)
    if i == 2:
        t = rep(t, 'os.environ["ESI_PIPELINE"] = "185"          # electrode configuration of the shared helper scripts (kaggle_185/config_185.py): the 185 ccepcoreg electrodes',
                'os.environ["ESI_PIPELINE"] = "75"           # electrode configuration of the shared helper scripts (kaggle_185/config_185.py): the previous team\'s ORIGINAL 75 electrodes (TH-DeepSIF\'s)')
    if i != 7:                                         # cell 7 holds the embedded helper files: left exactly as they are
        for a, b in COMMON:
            t = t.replace(a, b)
        for a, b in (("generate_data_75.py", "generate_data_185.py"), ("package_results_75.py", "package_results_185.py")):   # the shared helper scripts keep their names
            t = t.replace(a, b)
    c = dict(c); c["source"] = t.splitlines(True)
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
    cells.append(c)

intro = md("""
# ViT-ESI, **75 electrodes (TH-DeepSIF's original set)**, broadband (1-300 Hz) sources, random training SNR 5-15 dB -- generate -> train -> test -> validate on the TH-DeepSIF data

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**, and **Add Input -> the dataset `praneethanjana/th-deepsif-validation-data`** (only step 5 needs it; if it is missing, step 5 is skipped with a warning and everything else still runs). Then **Run All**.

Same pipeline as the 185-electrode broadband run (`kaggle_185_broadband/`): 8000 training samples with seed 0, 2000 test samples with seed 1, 100 epochs, Adam lr 1e-3, cosine loss, ViT 256-6-8-512 dropout 0.1, 32 samples per GPU x 2 GPUs, 16-bit mixed precision, 4 workers per GPU, 20 % validation, test with the weights of the lowest validation loss. **Only the electrodes change**: the previous team's original 75-electrode configuration (`anatomy/leadfield_75_20k.mat`, `anatomy/electrode_75.mat`; the leadfield is not average-referenced and the EEG is `leadfield @ sources`, as in the team's 75-electrode training, which is also the head model of TH-DeepSIF).

| | previous 75-electrode runs | this run |
|---|---|---|
| source waveform | Gaussian ERP only (99 % of the power below ~34 Hz) | ERP **x (1 + band-limited carrier 1-300 Hz)** (zero-phase Butterworth, one carrier per patch, unit variance); the ERP envelope is unchanged |
| training noise | white noise, fixed SNR | white noise, SNR drawn **uniformly from 5-15 dB for every sample every time it is loaded** |
| test noise | fixed SNR | the same 2000 test samples at **5, 10 and 15 dB** |

Steps: 1 check GPUs, get the code | 2 build the broadband generator (exact-match patch of the team's generator), generate the data, check it (the notebook stops if a check fails) | 3 train on both GPUs | 4 test at 5, 10, 15 dB | **5 validation on the TH-DeepSIF simulated trials (2 x 1000 Jansen-Rit trials, single and two sources, SNR 5-20 dB) without band filter and with an 80-200 Hz band-pass, on both GPUs (one process per GPU)** | 6 figures and summary | 7 zip.

Step 5: the scalp EEG is rebuilt like the authors' evaluation loader (leadfield x source activity, per-channel 1/f noise at the trial SNR, average reference, max normalisation, 450 samples at 500 Hz); "band" = zero-phase Butterworth band-pass 80-200 Hz of the EEG. The ViT-ESI needs 500 samples at 1000 Hz: the EEG is up-sampled x2 and a 500-sample window centred on the source peak is used. Besides the new model, the 6000-sample ERP-only ViT-ESI and the previous team's original ViT-ESI (both from the repository, `kaggle_thdeepsif_test/weights/`) are run on the same input for comparison. The interictal spike that the authors add to half of their trials is not reproduced (their source bank is not published).

Files in `results_75_bb/` (zipped to `/kaggle/working/results_75_bb.zip`): `training/`, `test/` (10 dB), `test_snr5/`, `test_snr15/`, `test_by_snr.csv`, `thdata_validation/`, `broadband_checks/`, `logs/`, `figures/`, `SUMMARY.md`, `models/best_val_model.pt` (input `(batch, 75, 500)`, channel order `reference/electrode_75.mat`). The generated data go to `/kaggle/temp` and are not saved.

Set `QUICK_TEST = True` for a ~15-minute dry run (60 train / 20 test samples, 2 epochs, 20 trials per condition).
""")
cells.insert(0, intro)

# settings cell tweaks: comment only
for c in cells:
    t = S(c)
    if c["cell_type"] == "code" and "N_TRAIN, N_TEST = 8000, 2000" in t:
        t = rep(t, "# ============================ settings (everything except the two changes is the previous 75-electrode ViT-ESI run) ============================",
                "# ============================ settings (the same as the 185-electrode broadband run; only the electrode set differs) ============================")
        t += ("\n# ---- step 5: validation on the TH-DeepSIF simulated trials\nTHDATA_N_PER_COND = 20 if QUICK_TEST else 1000    # trials per condition (single_source, two_source)\nBAND_HZ = (80, 200)                              # band-pass of the 'band' input (zero-phase Butterworth, order 5, at 500 Hz)\n")
        c["source"] = t.splitlines(True)

# ---- step 5 cells, inserted before "## 5. Figures and summary report"
EVAL = (HERE / "eval_thdata_bb.py").read_text(encoding="utf-8")
k = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and S(c).startswith("## 5. Figures"))
cells[k] = md("## 6. Figures and summary report")
j = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and S(c).startswith("## 6. Zip"))
cells[j] = md("## 7. Zip the results folder (download this file)")
new = [md("## 5. Validation on the TH-DeepSIF simulated trials, without band filter and with an 80-200 Hz band-pass (both GPUs)"),
       code('''
t0 = time.time()
THV = RESULTS / "thdata_validation"; THV.mkdir(exist_ok=True)
EVAL_PATH = BBH / "eval_thdata_bb.py"
EVAL_PATH.write_text(%s, encoding="utf-8")
metas = sorted(glob.glob("/kaggle/input/**/trial_metadata.mat", recursive=True)); print("trial_metadata.mat found:", metas)
TH_ROOT = None
for m in metas:
    parts = Path(m).parts
    if "single_source" in parts: TH_ROOT = Path(*parts[:parts.index("single_source")])
RUN_THDATA = TH_ROOT is not None and any("two_source" in Path(m).parts for m in metas)
if not RUN_THDATA:
    print("WARNING: the dataset praneethanjana/th-deepsif-validation-data is not attached (Add Input), step 5 is skipped.")
else:
    W = REPO_DIR / "kaggle_thdeepsif_test" / "weights"
    models = {"ViT-ESI 75 NEW (broadband 1-300 Hz, SNR 5-15 dB)": WEIGHTS}
    if (W / "ours_VIT_model.zip").is_file(): models["ViT-ESI 75 ours before (ERP only, 6000 samples)"] = W / "ours_VIT_model.zip"
    if (W / "previous_team_VIT_model.pt").is_file(): models["ViT-ESI 75 previous team (original)"] = W / "previous_team_VIT_model.pt"
    print({k: str(v) for k, v in models.items()})
    procs = []
    for g in range(n_gpus):
        cmd = [sys.executable, "-I", str(EVAL_PATH), "--repo", str(REPO_DIR), "--net_dir", str(REPO_DIR / "kaggle_thdeepsif_test"), "--data_root", str(TH_ROOT), "--out", str(THV),
               "--n", str(THDATA_N_PER_COND), "--shard", str(g), "--nshards", str(n_gpus), "--device", f"cuda:{g}", "--threads", "2", "--inputs", "wide,band", "--band", f"{BAND_HZ[0]},{BAND_HZ[1]}"]
        for n_, p_ in models.items(): cmd += ["--model", f"{n_}={p_}"]
        logf = open(LOGS / f"thdata_eval_shard{g}.log", "w"); procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True), logf))
    while any(p.poll() is None for p, _ in procs):
        time.sleep(30)
        print(" | ".join(([l for l in open(LOGS / f"thdata_eval_shard{g}.log").read().splitlines() if l.startswith("shard")][-1:] or ["starting"])[0] for g in range(n_gpus)), flush=True)
    for g, (p, f) in enumerate(procs):
        f.close(); assert p.returncode == 0, open(LOGS / f"thdata_eval_shard{g}.log").read()[-3000:]
    STEP_TIMES["thdata_validation_s"] = time.time() - t0; print(f"evaluation: {STEP_TIMES['thdata_validation_s']:.0f} s")
''' % json.dumps(EVAL)),
       code('''
if RUN_THDATA:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    df = pd.concat([pd.read_csv(f) for f in sorted(THV.glob("thdata_results_shard*.csv"))], ignore_index=True); df.to_csv(THV / "per_trial_all.csv", index=False)
    df["system"] = df.model + " | " + df.input
    cols = ["otsu_le_mm", "otsu_precision", "otsu_sensitivity", "loc_error_mm", "time_error_ms", "auc", "nmse", "psnr_db"]
    names = {"otsu_le_mm": "Otsu LE (mm)", "otsu_precision": "Otsu precision", "otsu_sensitivity": "Otsu sensitivity", "loc_error_mm": "team LE (mm)", "time_error_ms": "time err (ms)", "auc": "AUC", "nmse": "nMSE", "psnr_db": "PSNR (dB)"}
    print("trials per condition:", df.groupby("condition").trial.nunique().to_dict(), "| rows:", len(df)); allt = []
    for cond in ("single_source", "two_source"):
        d = df[df.condition == cond]; print(f"\\n==================== {cond}: {d.trial.nunique()} trials, all SNR ====================")
        for stat in ("mean", "median"):
            t = getattr(d.groupby("system")[cols], stat)().rename(columns=names).round(3); print(stat.upper()); print(t.to_string())
            allt.append(t.assign(condition=cond, statistic=stat, snr="all").reset_index())
        print(f"\\n---- {cond}: by SNR (mean) ----")
        for snr in sorted(d.snr_db.unique()):
            e = d[d.snr_db == snr]; t = e.groupby("system")[cols].mean().rename(columns=names).round(3); print(f"SNR {int(snr)} dB ({e.trial.nunique()} trials)"); print(t.to_string())
            allt.append(t.assign(condition=cond, statistic="mean", snr=int(snr)).reset_index())
            allt.append(e.groupby("system")[cols].median().rename(columns=names).round(3).assign(condition=cond, statistic="median", snr=int(snr)).reset_index())
    pd.concat(allt).to_csv(THV / "results_by_condition_and_snr.csv", index=False)
    print("\\nPaper (TH-DeepSIF, with spikes added in half of the trials), for orientation: single source LE 4.96 mm, two source LE 9.23 mm.")
''')]
cells[k:k] = new

nb = dict(base); nb["cells"] = cells
out = HERE / "ViTESI_75_broadband_snr5_15_kaggle.ipynb"
json.dump(nb, open(out, "w", encoding="utf8"), indent=1)
txt = "\n".join(S(c) for c in cells if c["cell_type"] == "code" and "EVAL_PATH.write_text" not in S(c) and "EMBEDDED" not in S(c))
print("written", out, len(cells), "cells; remaining '185' lines in code/markdown (outside embedded files):")
for c in cells:
    if c["cell_type"] == "code" and ("EMBEDDED" in S(c) or "EVAL_PATH.write_text" in S(c)):
        continue
    for l in S(c).splitlines():
        if "185" in l:
            print("   ", l.strip()[:170])
