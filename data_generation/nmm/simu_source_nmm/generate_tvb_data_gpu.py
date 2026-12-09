"""GPU-batched drop-in replacement for generate_tvb_data.py's per-region loop.

generate_tvb_data.py simulates one region_id at a time (CPU, TVB), ~994 times, each needing 60s of
simulated Jansen-Rit dynamics -> this is what takes "days" for a full dataset. jansen_rit_gpu.py
reimplements the same equations batched over region_id on GPU, so many regions are integrated together
in one pass. This script drives that batched simulator and writes the SAME per-region .mat files
(`a<region_id>/mean_iter_<m>_a_iter_<region_id>_<chunk>.mat`, keys `time`, `data`, `A`) that
generate_tvb_data.py writes, so process_raw_nmm.m and everything downstream needs no change.

Added alongside the original script, not replacing it: generate_tvb_data.py / bash_tvb_simu.sh are left
untouched. Use this script once its output has been validated against the original (see
validate_gpu_vs_cpu.py in this folder).

Usage (mirrors generate_tvb_data.py's CLI):
    python generate_tvb_data_gpu.py --folder nmm_simu_tvb_gpu --a_start 0 --a_end 998 --batch_chunk 128

On a machine with no local GPU: run this on a Kaggle/Colab GPU notebook. The script has no TVB
dependency (only numpy, scipy, torch), so no `tvb-library` install is needed to generate data with it.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from scipy.io import savemat
from scipy.signal import resample

from jansen_rit_gpu import JansenRitNetworkGPU, load_connectivity_998

REPO_ROOT = Path(__file__).resolve().parents[3]   # .../data_generation/nmm/simu_source_nmm -> repo root
N_REGIONS_FULL = 998   # connectivity_998.zip's node count
N_REGIONS_OUT = 994    # after folding the 4 extra fsaverage5 nodes back in (reg_reshape)
CHUNK_MS = 1.0e4       # one simulated chunk = 10s, matching generate_tvb_data.py's `siml`
N_CHUNKS = 6           # iii in range(6) there -> 60s of simulated data per region
REG_FOLD = {7: 994, 325: 997, 921: 996, 949: 995}   # target_col -> source_col, as in generate_tvb_data.py


def fold_regions(data: np.ndarray, reg_reshape: bool) -> np.ndarray:
    """(T, 998) -> (T, 994): fsaverage5 has no vertices for regions 7,325,921,949; those columns are
    filled from the 4 extra 998-node columns, then the array is truncated to 994 columns, exactly as
    generate_tvb_data.py's `main()` does when `reg_reshape=True`."""
    if not reg_reshape:
        return data[:, :N_REGIONS_OUT]
    out = data.copy()
    for target, source in REG_FOLD.items():
        out[:, target] = out[:, source]
    return out[:, :N_REGIONS_OUT]


def run_chunk(region_ids: list[int], folder_name: str, out_root: Path, conn, device: str, reg_reshape: bool,
              seed: int | None, chunk_ms: float = CHUNK_MS, n_chunks: int = N_CHUNKS) -> None:
    net = JansenRitNetworkGPU(conn, elevated_regions=region_ids, device=device, seed=seed)
    for region_id in region_ids:
        (out_root / folder_name / f"a{region_id}").mkdir(parents=True, exist_ok=True)

    for chunk_idx in range(n_chunks):
        raw = net.run_ms(chunk_ms)                        # (n_steps, 998, batch), GPU
        raw = raw.to("cpu").numpy().astype(np.float32)
        t = np.arange(raw.shape[0], dtype=np.float64) * net.dt
        for b, region_id in enumerate(region_ids):
            data = fold_regions(raw[:, :, b], reg_reshape)
            data = resample(data, num=data.shape[0] // 4, axis=0)
            savemat(
                str(out_root / folder_name / f"a{region_id}" / f"mean_iter_0_a_iter_{region_id}_{chunk_idx}.mat"),
                {"time": t, "data": data.astype(np.float32), "A": np.array([3.6])},
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-batched TVB Jansen-Rit NMM simulation")
    parser.add_argument("--folder", type=str, default="raw_nmm_gpu", help="output folder under <out_dir>/")
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "data_generation" / "nmm" / "source"),
                         help="parent directory for --folder (default: data_generation/nmm/source under the repo root)")
    parser.add_argument("--a_start", type=int, default=0, help="first region id (inclusive)")
    parser.add_argument("--a_end", type=int, default=N_REGIONS_FULL, help="last region id (exclusive)")
    parser.add_argument("--batch_chunk", type=int, default=128,
                         help="how many regions to simulate together on the GPU per pass; lower this if you hit "
                              "out-of-memory (buffer memory grows ~linearly with this)")
    parser.add_argument("--device", type=str, default="cuda",
                         help="'cuda', 'cpu', or a specific GPU like 'cuda:0' / 'cuda:1' -- for multi-GPU runs, "
                              "launch one process per GPU with disjoint --a_start/--a_end ranges, each pinned "
                              "to its own device (see kaggle_nmm_gpu/'s dual-GPU cell for the pattern)")
    parser.add_argument("--no_reg_reshape", action="store_true",
                         help="skip folding regions 994-997 into 7,325,921,949 (matches generate_tvb_data.py's "
                              "reg_reshape=False path)")
    parser.add_argument("--seed", type=int, default=None, help="torch RNG seed (not a CPU-bit-exact match to "
                         "TVB's numpy RandomState -- see jansen_rit_gpu.py docstring)")
    parser.add_argument("--anatomy_dir", type=str, default=str(REPO_ROOT / "anatomy"),
                         help="directory containing connectivity_998.zip (default: repo root's anatomy/)")
    parser.add_argument("--chunk_ms", type=float, default=CHUNK_MS,
                         help="simulated ms per chunk (default 10s, matching generate_tvb_data.py); lower this "
                              "for a quick timing/correctness probe instead of a real 60s-per-region run")
    parser.add_argument("--n_chunks", type=int, default=N_CHUNKS,
                         help="number of chunks per region (default 6 -> 60s total, matching generate_tvb_data.py)")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    conn = load_connectivity_998(Path(args.anatomy_dir) / "connectivity_998.zip")

    region_ids = list(range(args.a_start, args.a_end))
    start_time = time.time()
    for i in range(0, len(region_ids), args.batch_chunk):
        chunk = region_ids[i:i + args.batch_chunk]
        t0 = time.time()
        run_chunk(chunk, args.folder, out_root, conn, args.device, not args.no_reg_reshape, args.seed,
                  args.chunk_ms, args.n_chunks)
        print(f"regions {chunk[0]}-{chunk[-1]} ({len(chunk)}): {time.time() - t0:.1f}s", flush=True)
    print(f"Total_time {time.time() - start_time:.1f}s for {len(region_ids)} regions")


if __name__ == "__main__":
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    main()
