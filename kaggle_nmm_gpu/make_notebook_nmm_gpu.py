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

For an actual full-dataset run (not covered by this notebook, which only tests speed/correctness): launch
`generate_tvb_data_gpu.py` once per GPU with disjoint `--a_start`/`--a_end` ranges and `--device cuda:0` /
`--device cuda:1`, the same pattern as step 3's dual-GPU cell.

This does **not** generate a full dataset -- it is a speed + correctness test, so the next step (after
reviewing these numbers) can be deciding the batch size / region range for a real run.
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
for f in ("jansen_rit_gpu.py", "generate_tvb_data_gpu.py", "validate_gpu_vs_cpu.py"):
    assert (NMM / f).is_file(), f"missing in the repo: {NMM / f}"
assert (REPO / "anatomy" / "connectivity_998.zip").is_file(), "connectivity_998.zip missing"
sys.path.insert(0, str(NMM))
''')

md("## 2. Benchmark: wall-clock time per batch size, extrapolated to the full dataset")
code('''
from jansen_rit_gpu import JansenRitNetworkGPU, load_connectivity_998

conn = load_connectivity_998(REPO / "anatomy" / "connectivity_998.zip")
N_REGIONS_FULL, FULL_DURATION_MS, PROBE_DURATION_MS = 998, 60_000.0, 5_000.0

rows = []
for batch in (8, 64, 256, 994):
    t0 = time.time()
    net = JansenRitNetworkGPU(conn, elevated_regions=list(range(batch)), device="cuda", seed=0)
    build_s = time.time() - t0
    t0 = time.time()
    _ = net.run_ms(PROBE_DURATION_MS)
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

nb = dict(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
json.dump(nb, open("NMM_GPU_benchmark_kaggle.ipynb", "w", encoding="utf-8"), indent=1); print("written")
