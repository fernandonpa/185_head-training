"""Generate a configurable number of NMM spike data points, spread evenly across all 994 cortical
regions, directly from the GPU-batched Jansen-Rit simulator -- no MATLAB, no intermediate raw .mat
files on disk.

This skips process_raw_nmm.m's job (spike extraction + find_alpha/rescale_nmm_channel SNR scaling,
ported in spike_extraction.py) and goes straight from the GPU simulation to saved spike samples
(`a<region_id>/nmm_<k>.mat`, key `data`, shape (500, 994) float32 -- the same format save_spikes_.m
writes), so anything expecting that layout still works.

Each region is simulated in short chunks and extraction runs after every chunk; a region stops being
simulated as soon as it has `ceil(target_samples / 994)` usable spikes, instead of always running the
full 60s. That is the main reason this is much cheaper than generating a full raw dataset first.

Usage:
    python generate_nmm_samples_gpu.py --target_samples 10000 --device cuda --out_dir /kaggle/working/nmm_samples

--target_samples is the one number that controls the whole run; everything else has a sensible default.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from scipy.signal import resample

from generate_tvb_data_gpu import fold_regions, N_REGIONS_OUT
from jansen_rit_gpu import JansenRitNetworkGPU, load_connectivity_998
from spike_extraction import extract_region_spikes

REPO_ROOT = Path(__file__).resolve().parents[3]


def downsample_chunk(data: np.ndarray) -> np.ndarray:
    """Same downsample-by-4 generate_tvb_data.py / generate_tvb_data_gpu.py apply per 10s chunk."""
    return resample(data, num=data.shape[0] // 4, axis=0).astype(np.float32)


def generate(
    target_samples: int,
    out_dir: Path,
    folder: str,
    conn,
    fwd: np.ndarray,
    device: str = "cuda",
    batch_chunk: int = 128,
    chunk_ms: float = 10_000.0,
    max_chunks_per_region: int = 12,
    snr_db: float = 15.0,
    seed: int | None = None,
    progress_every: int = 100,
    n_regions: int = N_REGIONS_OUT,
    reg_reshape: bool = True,
    progress_cb=None,
) -> dict:
    per_region_quota = -(-target_samples // n_regions)   # ceil
    region_ids_all = list(range(n_regions))
    collected: dict[int, list[np.ndarray]] = {r: [] for r in region_ids_all}

    t_start = time.time()
    next_report = progress_every

    def total_saved() -> int:
        return sum(len(v) for v in collected.values())

    for batch_start in range(0, n_regions, batch_chunk):
        batch_regions = region_ids_all[batch_start:batch_start + batch_chunk]
        net = JansenRitNetworkGPU(conn, elevated_regions=batch_regions, device=device, seed=seed)
        remaining = set(batch_regions)

        for _chunk_idx in range(max_chunks_per_region):
            if not remaining:
                break
            raw = net.run_ms(chunk_ms).to("cpu").numpy().astype(np.float32)   # (n_steps, 998, batch)
            for b, region_id in enumerate(batch_regions):
                if region_id not in remaining:
                    continue
                data = downsample_chunk(fold_regions(raw[:, :, b], reg_reshape))
                need = per_region_quota - len(collected[region_id])
                if need <= 0:
                    remaining.discard(region_id)
                    continue
                spikes = extract_region_spikes(data, region_id, fwd, snr_db)
                collected[region_id].extend(spikes[:need])
                if len(collected[region_id]) >= per_region_quota:
                    remaining.discard(region_id)

            saved_now = total_saved()
            if saved_now >= next_report or (not remaining and batch_start + batch_chunk >= n_regions):
                elapsed = time.time() - t_start
                rate = saved_now / elapsed if elapsed > 0 else 0.0
                eta_s = (target_samples - saved_now) / rate if rate > 0 else float("inf")
                print(f"PROGRESS {saved_now}/{target_samples} elapsed={elapsed:.1f}s rate={rate:.2f}/s "
                      f"eta={eta_s:.1f}s regions_in_batch_remaining={len(remaining)}", flush=True)
                if progress_cb is not None:
                    progress_cb(saved_now, target_samples, elapsed)
                while next_report <= saved_now:
                    next_report += progress_every

        del net
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    out_root = Path(out_dir) / folder
    saved = 0
    regions_covered = 0
    for region_id, spikes in collected.items():
        if not spikes:
            continue
        regions_covered += 1
        region_dir = out_root / f"a{region_id}"
        region_dir.mkdir(parents=True, exist_ok=True)
        for k, spike in enumerate(spikes):
            if saved >= target_samples:
                break
            savemat(str(region_dir / f"nmm_{k + 1}.mat"), {"data": spike})
            saved += 1
        if saved >= target_samples:
            break

    stats = dict(target_samples=target_samples, saved=saved, regions_covered=regions_covered,
                 n_regions=n_regions, elapsed_s=time.time() - t_start)
    print(f"DONE saved={stats['saved']}/{stats['target_samples']} "
          f"regions_covered={stats['regions_covered']}/{stats['n_regions']} elapsed={stats['elapsed_s']:.1f}s")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate N NMM spike samples spread across all regions (GPU)")
    parser.add_argument("--target_samples", type=int, required=True,
                         help="total number of spike data points to generate, spread as evenly as possible "
                              "across all 994 regions")
    parser.add_argument("--folder", type=str, default="nmm_samples_gpu")
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "data_generation" / "nmm" / "source"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_chunk", type=int, default=128)
    parser.add_argument("--chunk_ms", type=float, default=10_000.0)
    parser.add_argument("--max_chunks_per_region", type=int, default=12,
                         help="safety cap (12 x chunk_ms = 120s) in case a region never reaches its quota")
    parser.add_argument("--snr_db", type=float, default=15.0, help="target SNR for the SNR rescaling step, "
                         "matching process_raw_nmm.m's find_alpha(..., 15)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--progress_every", type=int, default=100)
    parser.add_argument("--anatomy_dir", type=str, default=str(REPO_ROOT / "anatomy"))
    parser.add_argument("--leadfield", type=str, default="leadfield_75_20k.mat",
                         help="reference leadfield (under --anatomy_dir) used only for the SNR-scaling step, "
                              "same role as process_raw_nmm.m's fixed reference leadfield -- independent of "
                              "whichever montage the spikes are later combined with")
    args = parser.parse_args()

    from scipy.io import loadmat

    conn = load_connectivity_998(Path(args.anatomy_dir) / "connectivity_998.zip")
    fwd = loadmat(str(Path(args.anatomy_dir) / args.leadfield))["fwd"].astype(np.float64)

    generate(
        target_samples=args.target_samples, out_dir=Path(args.out_dir), folder=args.folder, conn=conn, fwd=fwd,
        device=args.device, batch_chunk=args.batch_chunk, chunk_ms=args.chunk_ms,
        max_chunks_per_region=args.max_chunks_per_region, snr_db=args.snr_db, seed=args.seed,
        progress_every=args.progress_every,
    )


if __name__ == "__main__":
    main()
