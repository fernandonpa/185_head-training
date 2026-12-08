"""Compact store of the simulated source activity (the EEG is never stored).

A SEREEGA sample keeps only its active regions: rows of the (994 x 500) source matrix.  The store holds, for every sample, the active region indices and
their rows as float16 divided by the sample's largest absolute value (the float32 `scale` restores them), so the SEREEGA EEG files can be deleted.
about 0.17 MB per sample.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

N_REGIONS, N_TIMES = 994, 500


class SourceStore:
    def __init__(self, path: str | Path):
        z = np.load(path)
        self.offsets, self.index, self.data, self.scale = z["offsets"], z["index"].astype(np.int64), z["data"], z["scale"]
        self.n = len(self.offsets) - 1
        self.has_meta = "seed_val" in z.files                                    # seeds / patches of the sources (needed by the team-style metrics)
        if self.has_meta:
            self.np_off, self.seed_val, self.patch_off, self.patch_val = z["np_off"], z["seed_val"], z["patch_off"], z["patch_val"]

    def __len__(self):
        return self.n

    def dense(self, i: int) -> np.ndarray:
        """(994, 500) float32 source activity of sample i."""
        a, b = self.offsets[i], self.offsets[i + 1]
        S = np.zeros((N_REGIONS, N_TIMES), np.float32)
        S[self.index[a:b]] = self.data[a:b].astype(np.float32) * self.scale[i]
        return S

    def seeds_patches(self, i: int) -> tuple[list[int], list[np.ndarray]]:
        """Seed region and member regions of every patch of sample i (as in the generator's metadata: 'seeds' and 'act_src')."""
        if not self.has_meta:
            raise RuntimeError("this store has no seeds / patches: regenerate it with the current electrode_token.sources")
        a, b = self.np_off[i], self.np_off[i + 1]
        return [int(x) for x in self.seed_val[a:b]], [self.patch_val[self.patch_off[p]:self.patch_off[p + 1]].astype(np.int64) for p in range(a, b)]

    def active(self, i: int) -> np.ndarray:
        return self.index[self.offsets[i]:self.offsets[i + 1]]


def sereega_dense(simu_dir: Path, i: int) -> np.ndarray:
    """Dense (994, 500) source matrix of sample i (1-based) of a SEREEGA simulation folder, same logic as load_data.utl_data."""
    md = json.load(open(simu_dir / "md" / f"{i}_md_json_flie.json"))
    idx = []
    if md["n_patch"] == 1:
        idx = md["act_src"]["patch_1"]
    else:
        for p in range(md["n_patch"]):
            idx += md["act_src"][f"patch_{p + 1}"] if md["orders"][p] > 0 else [md["act_src"][f"patch_{p + 1}"]]
    S = np.zeros((N_REGIONS, N_TIMES))
    S[idx, :] = loadmat(str(simu_dir / "sources" / "Jact" / f"{i}_src_act.mat"))["Jact"]["Jact"][0][0]
    return S


def compact(simu_dir: str | Path, n: int, out: str | Path) -> None:
    """Convert samples 1..n of a SEREEGA folder into one store file."""
    simu_dir = Path(simu_dir)
    offs, idx, rows, scale = [0], [], [], []
    np_off, seeds, p_off, p_val = [0], [], [0], []
    for i in range(1, n + 1):
        md = json.load(open(simu_dir / "md" / f"{i}_md_json_flie.json")); sd = md["seeds"]; sd = [sd] if isinstance(sd, int) else list(sd)
        pats = [md["act_src"][f"patch_{p + 1}"] for p in range(len(sd))]
        pats = [[q] if isinstance(q, int) else list(q) for q in pats]
        seeds += [int(x) for x in sd]; np_off.append(np_off[-1] + len(sd))
        for q in pats: p_val += [int(x) for x in q]; p_off.append(p_off[-1] + len(q))
        S = sereega_dense(simu_dir, i); act = np.where(np.abs(S).max(axis=1) > 0)[0]; m = float(np.abs(S).max())
        idx.append(act.astype(np.int16)); rows.append((S[act] / m).astype(np.float16)); scale.append(m); offs.append(offs[-1] + len(act))
    np.savez(out, offsets=np.array(offs, np.int64), index=np.concatenate(idx), data=np.concatenate(rows), scale=np.array(scale, np.float32),
             np_off=np.array(np_off, np.int64), seed_val=np.array(seeds, np.int16), patch_off=np.array(p_off, np.int64), patch_val=np.array(p_val, np.int16))


def merge(paths: list, out: str | Path) -> None:
    """Concatenate several store files (chunks generated one after the other) into one store; sample order = order of `paths`."""
    zs = [np.load(p) for p in paths]; cat = lambda k: np.concatenate([z[k] for z in zs])
    shift = lambda off, lens: np.concatenate([[0]] + [z[off][1:] + base for z, base in zip(zs, np.cumsum([0] + [l for l in lens[:-1]]))])
    np.savez(out, offsets=shift("offsets", [len(z["index"]) for z in zs]), index=cat("index"), data=cat("data"), scale=cat("scale"),
             np_off=shift("np_off", [len(z["seed_val"]) for z in zs]), seed_val=cat("seed_val"), patch_off=shift("patch_off", [len(z["patch_val"]) for z in zs]), patch_val=cat("patch_val"))


if __name__ == "__main__":
    import argparse, sys
    if len(sys.argv) > 1 and sys.argv[1] == "merge":                      # python -m electrode_token.sources merge <out.npz> <chunk1.npz> <chunk2.npz> ...
        merge(sys.argv[3:], sys.argv[2]); print("written", sys.argv[2], "from", len(sys.argv) - 3, "chunks"); raise SystemExit(0)
    ap = argparse.ArgumentParser(description="python -m electrode_token.sources <SEREEGA simu folder> <n> <out.npz>   |   python -m electrode_token.sources merge <out.npz> <chunks...>")
    ap.add_argument("simu_dir"); ap.add_argument("n", type=int); ap.add_argument("out"); a = ap.parse_args()
    compact(a.simu_dir, a.n, a.out); print("written", a.out)
