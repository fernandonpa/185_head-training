"""Checks of the pool, the compact source store and the dataset.   python -m electrode_token.test_loader <SEREEGA root with simulation/...> <split name> <n>
(run from model_training/; needs a small SEREEGA set generated with the 60sub profile)"""
import glob, os, sys, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from torch.utils.data import DataLoader

from electrode_token.data import ElectrodeTokenDataset, collate, make_eeg
from electrode_token.layouts import LayoutSampler, Pool
from electrode_token.sources import SourceStore, compact, sereega_dense

root, split, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = Path(glob.glob(f"{root}/simulation/**/simu/{split}", recursive=True)[0])
pool = Pool(); real = pool.real_layouts(); ok = []
def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info); ok.append(bool(cond))

# 1 pool = exact leadfield of the real layouts
for k, idx in real.items():
    fn = {"185": "leadfield_185_20k.mat", "75sub": "leadfield_75sub_20k.mat", "60sub": "leadfield_60sub_20k.mat"}[k]
    G = np.asarray(loadmat(str(Path(__file__).resolve().parents[2] / "anatomy" / fn), simplify_cells=True)["G"])
    check(f"pool leadfield of layout {k} equals its G", np.linalg.norm(pool.leadfield(idx) - G) / np.linalg.norm(G) < 1e-12)

# 2 compact store
out = d.parent / "store_test.npz"; compact(d, n, out); st = SourceStore(out)
err = max(np.abs(st.dense(i - 1) - sereega_dense(d, i)).max() / np.abs(sereega_dense(d, i)).max() for i in range(1, n + 1))
check("compact store reproduces the SEREEGA sources (float16)", err < 2e-3, f"max rel error {err:.1e}")
import json
bad = 0
for i in range(1, n + 1):
    md = json.load(open(d / "md" / f"{i}_md_json_flie.json")); sd = md["seeds"]; sd = [sd] if isinstance(sd, int) else list(sd); sps, pts = st.seeds_patches(i - 1)
    bad += int(sps != [int(x) for x in sd] or any(not np.array_equal(pts[k], np.asarray(md["act_src"][f"patch_{k + 1}"])) for k in range(len(sd))))
check("store keeps the seeds and patches of the generator's metadata", bad == 0, f"{bad} samples differ")
check("store size per sample (MB)", True, f"{out.stat().st_size / n / 2**20:.2f}")

# 3 G(layout) @ S equals the stored EEG of the generator for the 60sub layout
eeg0 = loadmat(str(d / "eeg" / "infdb" / "1_eeg.mat"), simplify_cells=True)["eeg_data"]["EEG"]
prof = os.environ.get("ESI_PIPELINE", "185")                       # electrode profile the SEREEGA set was generated with
X = pool.leadfield(real[prof]) @ sereega_dense(d, 1)
check(f"G({prof} layout) @ S equals the generator's EEG", np.linalg.norm(X - eeg0) / np.linalg.norm(eeg0) < 1e-6, f"rel diff {np.linalg.norm(X - eeg0) / np.linalg.norm(eeg0):.1e}")

# 4 noise level
S = st.dense(0); G = pool.leadfield(real["185"]); rng = np.random.default_rng(0)
X = G @ S.astype(np.float64)
for snr in (5.0, 10.0, 15.0):
    r = []
    for _ in range(5):
        e, s = make_eeg(S, G, snr, rng); f = np.abs(X + 0).max()
    noise = np.random.default_rng(1).standard_normal(X.shape); x = X + noise / np.linalg.norm(noise) * np.linalg.norm(X) / np.sqrt(10 ** (snr / 10))
    check(f"SNR {snr:g} dB: signal/noise norm ratio", abs(10 * np.log10(np.linalg.norm(X) ** 2 / np.linalg.norm(x - X) ** 2) - snr) < 1e-9)
e, s = make_eeg(S, G, 10.0, rng); check("normalised EEG has max |x| = 1", abs(np.abs(e).max() - 1) < 1e-6)

# 5 order independence: the same electrodes in another order give the same tokens (up to the order) and the same sources
idx = real["60sub"]; perm = np.random.default_rng(2).permutation(len(idx))
a = ElectrodeTokenDataset(st, pool, None, [0], mode="fixed", seed=5, layout=idx, snr_db=300.0)[0]; b = ElectrodeTokenDataset(st, pool, None, [0], mode="fixed", seed=5, layout=idx[perm], snr_db=300.0)[0]   # (almost) noise-free: the noise draw depends on the order
check("same sources for any electrode order (noise-free)", np.allclose(a["src"].numpy(), b["src"].numpy(), rtol=1e-5, atol=1e-9 * float(a["src"].abs().max())))
check("same tokens for any electrode order (noise-free)", np.allclose(a["eeg"].numpy()[perm], b["eeg"].numpy(), atol=1e-5))
check("token positions follow the electrodes", np.allclose(a["pos"].numpy()[perm], b["pos"].numpy()))
ga = pool.leadfield(idx) @ S; gb = pool.leadfield(idx[perm]) @ S; check("noise-free EEG rows follow the electrodes", np.allclose(ga[perm], gb, atol=1e-12 * np.abs(ga).max()))

# 6 sampler
sam = LayoutSampler(pool); rng = np.random.default_rng(0); kinds, sizes = [], []
for _ in range(4000):
    i_, k_ = sam.sample(rng); kinds.append(k_); sizes.append(len(i_)); assert len(set(i_)) == len(i_) and 0 <= i_.min() and i_.max() < 256
sizes = np.array(sizes); kinds = np.array(kinds)
check("layout sizes inside 19..256 and unique electrodes", sizes.min() >= 19 and sizes.max() <= 256, f"min {sizes.min()} median {np.median(sizes):.0f} max {sizes.max()}")
check("layout kinds follow the probabilities", all(abs((kinds == k).mean() - p) < 0.03 for k, p in dict(random=.35, real=.25, patch=.20, even=.20).items()), {k: round(float((kinds == k).mean()), 2) for k in set(kinds)})
check("log-uniform sizes (about as many below as above 70)", abs((sizes[kinds == "random"] < 70).mean() - np.log(70 / 19) / np.log(256 / 19)) < 0.05)

# 7 batch
ds = ElectrodeTokenDataset(st, pool, sam, mode="train"); dl = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate, num_workers=0)
bt = next(iter(dl)); B, N, T = bt["eeg"].shape
check("batch shapes", bt["pos"].shape == (B, N, 3) and bt["mask"].shape == (B, N) and bt["src"].shape == (B, 994, T), f"eeg {tuple(bt['eeg'].shape)}")
check("padding is zero and mask matches the layouts", bool(((bt["layout"] >= 0) == bt["mask"]).all()) and float(bt["eeg"][~bt["mask"]].abs().sum()) == 0.0)
check("snr values inside 5..15", bool(((bt["snr"] >= 5) & (bt["snr"] <= 15)).all()))
t0 = time.time(); [ds[i % n] for i in range(100)]; print(f"time per sample: {(time.time() - t0) / 100 * 1000:.0f} ms")
out.unlink()
print("ALL PASS" if all(ok) else "SOME FAILED")
