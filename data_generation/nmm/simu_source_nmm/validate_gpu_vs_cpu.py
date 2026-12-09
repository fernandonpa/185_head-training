"""Statistical sanity check of the GPU batched Jansen-Rit simulation against the original CPU/TVB one.

These are two independent stochastic simulations of the same equations with independently-seeded noise
(see jansen_rit_gpu.py's docstring for why bit-exact matching was never the goal), so this does NOT
diff values. It compares distributions that should match if the dynamics are the same:
  - amplitude range and standard deviation of the (y1-y2) signal, elevated region vs background region,
  - the detected-spike rate and spike amplitude using the SAME rule as find_spike_time.m (threshold 8,
    local maxima, >=100-sample spacing),
  - the dominant spectral peak of a background (non-elevated) region, which should sit in the classic
    Jansen-Rit alpha band (~8-12 Hz) regardless of which region is elevated.

Usage:
    python validate_gpu_vs_cpu.py --region 3 --duration_ms 10000

Requires `tvb-library` installed (only for the CPU reference run -- generate_tvb_data_gpu.py itself does
not need it). If TVB is not installed, pass --gpu_only to still sanity-check the GPU output alone.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import welch

CONNECTIVITY_ZIP = Path(__file__).resolve().parents[3] / "anatomy" / "connectivity_998.zip"


def find_spikes(nmm: np.ndarray, threshold: float = 8.0, min_gap: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Python port of find_spike_time.m: nmm is (time, channel)."""
    spikes_nmm = nmm.copy()
    spikes_nmm[nmm < threshold] = 0
    is_max = np.zeros_like(spikes_nmm, dtype=bool)
    is_max[1:-1] = (spikes_nmm[1:-1] > spikes_nmm[:-2]) & (spikes_nmm[1:-1] > spikes_nmm[2:]) & (spikes_nmm[1:-1] > 0)
    spike_time, spike_chan = np.nonzero(is_max)
    order = np.argsort(spike_time)
    spike_time, spike_chan = spike_time[order], spike_chan[order]
    keep = (spike_time - 249 > 0) & (spike_time + 500 < nmm.shape[0])
    gap_ok = np.ones_like(spike_time, dtype=bool)
    gap_ok[1:] = np.diff(spike_time) > min_gap
    keep &= gap_ok
    return spike_time[keep], spike_chan[keep]


def summarize(name: str, y: np.ndarray, elevated_region: int, fs_hz: float) -> None:
    """y: (time, n_regions)."""
    elevated = y[:, elevated_region]
    background_cols = [c for c in (0, y.shape[1] // 2, y.shape[1] - 1) if c != elevated_region]
    background = y[:, background_cols[0]]

    spike_t, spike_c = find_spikes(y)
    n_spikes_in_region = int((spike_c == elevated_region).sum())
    n_spikes_elsewhere = int((spike_c != elevated_region).sum())

    f, pxx = welch(background, fs=fs_hz, nperseg=min(1024, len(background)))
    peak_hz = float(f[np.argmax(pxx)])

    print(f"--- {name} ---")
    print(f"  elevated region {elevated_region}: mean={elevated.mean():.3f} std={elevated.std():.3f} "
          f"min={elevated.min():.3f} max={elevated.max():.3f}")
    print(f"  background region {background_cols[0]}: mean={background.mean():.3f} std={background.std():.3f} "
          f"max={background.max():.3f}")
    print(f"  spikes detected in elevated region: {n_spikes_in_region}  (elsewhere: {n_spikes_elsewhere})")
    print(f"  background dominant frequency: {peak_hz:.1f} Hz (Jansen-Rit alpha band ~8-12 Hz expected)")


def run_gpu(region: int, duration_ms: float, device: str) -> np.ndarray:
    from jansen_rit_gpu import JansenRitNetworkGPU, load_connectivity_998

    conn = load_connectivity_998(str(CONNECTIVITY_ZIP))
    net = JansenRitNetworkGPU(conn, elevated_regions=[region], device=device, seed=0)
    out = net.run_ms(duration_ms)
    return out[:, :, 0].cpu().numpy()   # (time, 998)


def run_cpu_tvb(region: int, duration_ms: float) -> np.ndarray:
    """One region_id via the original TVB path, inlined from generate_tvb_data.py's main() so this
    script has no import-time dependency on that file's module-level side effects."""
    from tvb.simulator.lab import connectivity, coupling, integrators, models, monitors, noise, simulator

    conn = connectivity.Connectivity.from_file(source_file=str(CONNECTIVITY_ZIP))
    conn.configure()
    A = np.ones(conn.number_of_regions) * 3.25
    A[region] = 3.6
    jrm = models.JansenRit(A=A, mu=np.array([0.087]), v0=np.array([6.0]), p_max=np.array([0.15]), p_min=np.array([0.03]))
    phi_n_scaling = (jrm.a * 3.25 * (jrm.p_max - jrm.p_min) * 0.5 * 1.0) ** 2 / 2.0
    sigma = np.zeros(6)
    sigma[4] = float(np.asarray(phi_n_scaling).reshape(-1)[0])
    noise_class = noise.Additive(random_stream=np.random.mtrand.RandomState(0), nsig=sigma)
    sim = simulator.Simulator(
        model=jrm, connectivity=conn, coupling=coupling.SigmoidalJansenRit(a=np.array([1.0])),
        integrator=integrators.HeunStochastic(dt=2 ** -1, noise=noise_class), monitors=(monitors.Raw(),),
    ).configure()
    (t, data), = sim.run(simulation_length=duration_ms)
    return (data[:, 1, :, :] - data[:, 2, :, :]).squeeze().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", type=int, default=3)
    parser.add_argument("--duration_ms", type=float, default=10000.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--gpu_only", action="store_true")
    args = parser.parse_args()

    fs_hz = 2000.0   # dt=0.5ms raw integration step -> 2000 Hz

    gpu_y = run_gpu(args.region, args.duration_ms, args.device)
    summarize("GPU (this implementation)", gpu_y, args.region, fs_hz)

    if not args.gpu_only:
        try:
            cpu_y = run_cpu_tvb(args.region, args.duration_ms)
        except ImportError:
            print("\ntvb-library not installed; skipping the CPU/TVB reference run (pass --gpu_only to silence this).")
            return
        summarize("CPU (original TVB)", cpu_y, args.region, fs_hz)


if __name__ == "__main__":
    main()
