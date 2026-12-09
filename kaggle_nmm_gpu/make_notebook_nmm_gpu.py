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

**Before running**: Settings -> **Accelerator: GPU T4 (x1 is enough)**, **Internet: On**. No dataset input
needed -- `connectivity_998.zip` (581 KB) is committed in the repo. Then **Run All**.

| Step | What happens |
|---|---|
| 1 | clone the repo, check the GPU |
| 2 | benchmark: time the batched simulator at a few batch sizes, extrapolate the full-dataset (998 regions x 60s) wall-clock time |
| 3 | correctness/format check: generate **one** region's full output (60s, 6 chunks) the same way the real pipeline would, and sanity-check the saved `.mat` files |
| 4 | statistical sanity check (spike detection, amplitude ranges) via `validate_gpu_vs_cpu.py --gpu_only` |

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
print("GPU available:", torch.cuda.is_available(), "->", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
if not torch.cuda.is_available():
    raise RuntimeError("Set Accelerator -> GPU and restart.")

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

md("## 3. Correctness / output-format check: generate ONE region's full data the real way")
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

md("## 4. Statistical sanity check (spike detection, amplitude ranges, spectral content)")
code('''
subprocess.run([sys.executable, "validate_gpu_vs_cpu.py", "--region", "0", "--duration_ms", "10000",
                "--device", "cuda", "--gpu_only"], cwd=str(NMM), check=True)
''')

nb = dict(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
json.dump(nb, open("NMM_GPU_benchmark_kaggle.ipynb", "w", encoding="utf-8"), indent=1); print("written")
