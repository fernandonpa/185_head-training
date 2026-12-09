"""Builds NMM_GPU_benchmark_kaggle.ipynb (run: python make_notebook_nmm_gpu.py)."""
import json
C = []
def md(t): C.append(dict(cell_type="markdown", metadata={}, source=t.strip("\n").splitlines(True)))
def code(t): C.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t.strip("\n").splitlines(True)))

md("""
# GPU-batched Jansen-Rit NMM generation -- benchmark + correctness check (Kaggle)

The original NMM data generator (`data_generation/nmm/simu_source_nmm/generate_tvb_data.py`) simulates
one of ~994 cortical regions at a time on CPU (TVB), which is why a full dataset takes days. This
notebook tests `generate_tvb_data_gpu.py`, a from-scratch reimplementation of the same Jansen-Rit +
delayed sigmoidal coupling + Heun-stochastic equations (see `jansen_rit_gpu.py`'s docstring for the exact
correspondence to TVB's source), batched over regions on GPU.

**Before running**: Settings -> **Accelerator: GPU T4 x2** (step 3 needs both; the rest work on one),
**Internet: On**. No dataset input needed -- `connectivity_998.zip` (581 KB) is committed in the repo.
Then **Run All**.

| Step | What happens |
|---|---|
| 1 | clone the repo, check the GPU(s) |
| 2 | benchmark: time the batched simulator at a few batch sizes on one GPU, extrapolate the full-dataset (998 regions x 60s) wall-clock time |
| 3 | dual-GPU check: the same region range run once on a single GPU and once split across both, to measure the actual speedup from sharding (not just assume 2x) |
| 4 | correctness/format check: generate **one** region's full output (60s, 6 chunks) the same way the real pipeline would, and sanity-check the saved `.mat` files |
| 5 | statistical sanity check (spike detection, amplitude ranges) via `validate_gpu_vs_cpu.py --gpu_only` |
| 6 | **generate the real dataset**: `TARGET_SAMPLES` spike data points spread across all 994 regions, via `generate_nmm_samples_gpu.py` (skips the MATLAB raw-extraction step entirely -- see its docstring), split across both GPUs, with a progress bar updated at least every 100 samples |

Steps 1-5 are a speed + correctness test on a small amount of work; step 6 is the actual generation run,
sized by the one `TARGET_SAMPLES` variable at the top of its cell.
""")

code('''
import os, sys, time, subprocess
from pathlib import Path

REPO_URL, BRANCH = "https://github.com/fernandonpa/185_head-training.git", "main"
WORK = Path("/kaggle/working"); REPO = WORK / "185_head-training"
NMM = REPO / "data_generation" / "nmm" / "simu_source_nmm"

import torch
n_gpus = torch.cuda.device_count()
print("GPUs:", n_gpus, [torch.cuda.get_device_name(i) for i in range(n_gpus)])
if n_gpus == 0:
    raise RuntimeError("Set Accelerator -> GPU (ideally T4 x2) and restart.")
if n_gpus < 2:
    print("Only 1 GPU visible -- step 3's dual-GPU comparison will be skipped. Set Accelerator -> GPU T4 x2 to run it.")

if not REPO.is_dir():
    subprocess.run(["git", "clone", "-q", "--branch", BRANCH, REPO_URL, str(REPO)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO), "reset", "-q", "--hard", f"origin/{BRANCH}"], check=True)
print("repo commit", subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip())
for f in ("jansen_rit_gpu.py", "generate_tvb_data_gpu.py", "validate_gpu_vs_cpu.py", "spike_extraction.py",
          "generate_nmm_samples_gpu.py"):
    assert (NMM / f).is_file(), f"missing in the repo: {NMM / f}"
assert (REPO / "anatomy" / "connectivity_998.zip").is_file(), "connectivity_998.zip missing"
sys.path.insert(0, str(NMM))
''')

md("""## 2. Benchmark: wall-clock time per batch size, extrapolated to the full dataset

Times the simulator only (`run_ms(..., discard=True)` -- the per-step result isn't stored at all, so
this measures pure compute, not memory traffic). Skips any batch size whose model state (buffer +
per-step coupling scratch) wouldn't fit in the GPU's free memory, with a safety margin, rather than
risking an out-of-memory crash.""")
code('''
from jansen_rit_gpu import JansenRitNetworkGPU, load_connectivity_998

conn = load_connectivity_998(REPO / "anatomy" / "connectivity_998.zip")
N_REGIONS_FULL, FULL_DURATION_MS, PROBE_DURATION_MS = 998, 60_000.0, 5_000.0
NNZ = int((conn.weights != 0).sum())

def estimated_gpu_bytes(batch):
    # ring buffer (horizon~127 steps x 2 x n x batch) + per-step coupling scratch (a handful of
    # (nnz, batch) tensors) -- NOT n_steps-dependent any more, since run_ms streams output off the GPU.
    buffer_bytes = 127 * 2 * N_REGIONS_FULL * batch * 4
    coupling_scratch_bytes = 6 * NNZ * batch * 4
    return buffer_bytes + coupling_scratch_bytes

free_bytes, _ = torch.cuda.mem_get_info()
safety_margin = 0.5   # leave half of free memory as headroom (fragmentation, CUDA context, etc.)

rows = []
for batch in (8, 64, 256, 994):
    need = estimated_gpu_bytes(batch)
    if need > free_bytes * safety_margin:
        print(f"batch={batch:>4}  skipped: needs ~{need/1e9:.2f} GB, only {free_bytes*safety_margin/1e9:.2f} GB "
              f"of headroom on this GPU", flush=True)
        continue
    t0 = time.time()
    net = JansenRitNetworkGPU(conn, elevated_regions=list(range(batch)), device="cuda", seed=0)
    build_s = time.time() - t0
    t0 = time.time()
    net.run_ms(PROBE_DURATION_MS, discard=True)
    torch.cuda.synchronize()
    run_s = time.time() - t0
    n_chunks = N_REGIONS_FULL / batch
    est_full_s = n_chunks * run_s * (FULL_DURATION_MS / PROBE_DURATION_MS)
    rows.append((batch, build_s, run_s, est_full_s))
    print(f"batch={batch:>4}  build={build_s:6.2f}s  {PROBE_DURATION_MS/1000:.0f}s-sim={run_s:7.2f}s  "
          f"-> est. full dataset (998 regions x 60s): {est_full_s/60:7.1f} min", flush=True)
    del net; torch.cuda.empty_cache()

print("\\nFor reference, the original CPU/TVB script (bash_tvb_simu.sh, 10 regions at a time, no overlap) "
      "is the multi-day baseline this is compared against.")
''')

md("""## 3. Dual-GPU check: does sharding across both T4s actually ~2x throughput?

Splits a modest region range in half (one process per GPU, `--device cuda:0` / `cuda:1`), the same
pattern `kaggle_thdeepsif_test`'s notebook uses for its 2-GPU evaluation, and times it against the same
total work run on a single GPU. Uses a short probe duration, not the full 60s/region.""")
code('''
TEST_REGIONS, PROBE_MS, PROBE_CHUNKS = 64, 5_000.0, 1   # modest range + short duration for a quick check

def run_gpu_job(a_start, a_end, device, out_dir, log_path):
    cmd = [sys.executable, "generate_tvb_data_gpu.py", "--folder", "dualgpu_check", "--a_start", str(a_start),
           "--a_end", str(a_end), "--batch_chunk", str(a_end - a_start), "--device", device,
           "--chunk_ms", str(PROBE_MS), "--n_chunks", str(PROBE_CHUNKS), "--out_dir", str(out_dir)]
    logf = open(log_path, "w")
    return subprocess.Popen(cmd, cwd=str(NMM), stdout=logf, stderr=subprocess.STDOUT, text=True), logf

if n_gpus < 2:
    print("Skipping: only 1 GPU visible.")
else:
    single_dir = WORK / "dualgpu_single"
    t0 = time.time()
    p, f = run_gpu_job(0, TEST_REGIONS, "cuda:0", single_dir, WORK / "single_gpu.log")
    p.wait(); f.close()
    assert p.returncode == 0, open(WORK / "single_gpu.log").read()[-2000:]
    single_s = time.time() - t0
    print(f"single GPU, {TEST_REGIONS} regions: {single_s:.1f}s")

    split_dir = WORK / "dualgpu_split"
    half = TEST_REGIONS // 2
    t0 = time.time()
    p0, f0 = run_gpu_job(0, half, "cuda:0", split_dir, WORK / "dual_gpu0.log")
    p1, f1 = run_gpu_job(half, TEST_REGIONS, "cuda:1", split_dir, WORK / "dual_gpu1.log")
    p0.wait(); p1.wait(); f0.close(); f1.close()
    assert p0.returncode == 0, open(WORK / "dual_gpu0.log").read()[-2000:]
    assert p1.returncode == 0, open(WORK / "dual_gpu1.log").read()[-2000:]
    dual_s = time.time() - t0
    print(f"2 GPUs (sharded), {TEST_REGIONS} regions: {dual_s:.1f}s")
    print(f"measured speedup: {single_s / dual_s:.2f}x  (2.0x would be perfect scaling)")
''')

md("## 4. Correctness / output-format check: generate ONE region's full data the real way")
code('''
import scipy.io as sio

out_dir = WORK / "nmm_gpu_check"
t0 = time.time()
subprocess.run([sys.executable, "generate_tvb_data_gpu.py", "--folder", "check_region0", "--a_start", "0",
                "--a_end", "1", "--batch_chunk", "1", "--device", "cuda", "--out_dir", str(out_dir)],
               cwd=str(NMM), check=True)
print(f"1 region, full 60s: {time.time() - t0:.1f}s")

region_dir = out_dir / "check_region0" / "a0"
files = sorted(region_dir.glob("*.mat"))
print("files written:", [f.name for f in files])
assert len(files) == 6, f"expected 6 chunk files, got {len(files)}"
for f in files:
    d = sio.loadmat(f)
    data, t = d["data"], d["time"]
    print(f"  {f.name}: data {data.shape} dtype {data.dtype}  range [{data.min():.2f}, {data.max():.2f}]  time pts {t.shape}")
''')

md("## 5. Statistical sanity check (spike detection, amplitude ranges, spectral content)")
code('''
subprocess.run([sys.executable, "validate_gpu_vs_cpu.py", "--region", "0", "--duration_ms", "10000",
                "--device", "cuda", "--gpu_only"], cwd=str(NMM), check=True)
''')

md("""## 6. Generate the real dataset: N spike samples spread across all 994 regions

**`TARGET_SAMPLES` is the one number to change for a different run size.** Each region stops being
simulated as soon as it has `ceil(TARGET_SAMPLES / 994)` usable spikes (not a fixed 60s), so this is
far cheaper than generating the full raw dataset. Splits the region range across both GPUs if
`n_gpus == 2`. Prints a combined progress update (saved so far, elapsed, rate, ETA) at least every
100 samples, and drives a `tqdm` bar in the notebook from the same numbers.""")
code('''
TARGET_SAMPLES = 10_000      # <-- the only thing you need to change for a different dataset size
SNR_DB = 15.0                 # matches process_raw_nmm.m's find_alpha(..., 15)
PROGRESS_EVERY = 100

try:
    from tqdm.notebook import tqdm
except ImportError:
    from tqdm import tqdm

N_REGIONS = 994
devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus >= 1 else ["cpu"]
# split the region range across the available GPUs, each with its own share of TARGET_SAMPLES
bounds = [round(i * N_REGIONS / len(devices)) for i in range(len(devices) + 1)]
shares = [round(TARGET_SAMPLES * (bounds[i + 1] - bounds[i]) / N_REGIONS) for i in range(len(devices))]

OUT = WORK / "nmm_samples_gpu"
procs = []
for k, device in enumerate(devices):
    cmd = [sys.executable, "generate_nmm_samples_gpu.py", "--target_samples", str(shares[k]),
           "--folder", f"shard{k}", "--out_dir", str(OUT), "--device", device,
           "--snr_db", str(SNR_DB), "--progress_every", str(PROGRESS_EVERY), "--seed", str(k)]
    logf = open(WORK / f"gen_shard{k}.log", "w")
    procs.append((subprocess.Popen(cmd, cwd=str(NMM), stdout=logf, stderr=subprocess.STDOUT, text=True), logf, k))
print(f"TARGET_SAMPLES={TARGET_SAMPLES}, split across {len(devices)} device(s): {list(zip(devices, shares))}")

def shard_progress(k):
    lines = [l for l in open(WORK / f"gen_shard{k}.log").read().splitlines() if l.startswith("PROGRESS") or l.startswith("DONE")]
    if not lines:
        return 0
    return int(lines[-1].split()[1].split("/")[0])

t0 = time.time()
with tqdm(total=TARGET_SAMPLES, desc="NMM samples") as bar:
    last_total = 0
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(5)
        total_now = sum(shard_progress(k) for _, _, k in procs)
        bar.update(total_now - last_total)
        last_total = total_now
    total_now = sum(shard_progress(k) for _, _, k in procs)
    bar.update(total_now - last_total)
for p, f, k in procs:
    f.close()
    assert p.returncode == 0, open(WORK / f"gen_shard{k}.log").read()[-3000:]
elapsed = time.time() - t0
saved = sum(shard_progress(k) for _, _, k in procs)
print(f"done: {saved}/{TARGET_SAMPLES} samples in {elapsed:.1f}s ({saved/elapsed:.2f}/s) across {N_REGIONS} regions")
print("output under:", OUT)
''')

nb = dict(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
json.dump(nb, open("NMM_GPU_benchmark_kaggle.ipynb", "w", encoding="utf-8"), indent=1); print("written")
