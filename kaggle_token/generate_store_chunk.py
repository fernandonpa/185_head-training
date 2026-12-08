"""Generate ONE chunk of SEREEGA samples, keep only the sources (compact store) and delete everything else.

    python kaggle_token/generate_store_chunk.py --root DIR --logs_dir DIR --name train_c0 --n 2000 --seed 0 --out chunk.npz [--loader_test 40]

A full SEREEGA sample (EEG + sources + metadata) takes about 1.4 MB, so 16 000 samples do not fit on Kaggle (20 GB in /kaggle/working); a chunk of 2000 takes about 3 GB and
is deleted as soon as its compact store (about 0.17 MB per sample) is written.  Generator, settings and checks are those of kaggle_185/generate_data_185.py.
"""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

os.environ.setdefault("ESI_PIPELINE", "185")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "kaggle_185")); sys.path.insert(0, str(REPO / "model_training"))
import generate_data_185 as G           # noqa: E402
from electrode_token.sources import compact  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--logs_dir", required=True); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, required=True)
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--loader_test", type=int, default=0, help="run electrode_token.test_loader on this many samples before the files are deleted")
a = ap.parse_args(); root, logs = Path(a.root), Path(a.logs_dir); root.mkdir(parents=True, exist_ok=True); logs.mkdir(parents=True, exist_ok=True)
cmd = G.generation_cmd(a.name, a.n, a.seed, root); (logs / f"generate_{a.name}.cmd.txt").write_text(" ".join(cmd) + "\n")
with open(logs / f"generate_{a.name}.log", "w") as log:
    r = subprocess.run(cmd, cwd=str(G.C.REPO), stdout=log, stderr=subprocess.STDOUT)
if r.returncode != 0:
    sys.exit(f"generation of {a.name} failed (exit {r.returncode}); free disk (GB): {shutil.disk_usage(str(root)).free / 2**30:.1f}; see {logs / f'generate_{a.name}.log'}")
G.write_model_folder(root); v = G.verify_split(root, a.name, a.n, a.seed)
if v["problems"]:
    sys.exit(f"verification of {a.name} failed: {v['problems']}")
d = G.simu_dir(root, a.name)
if a.loader_test:
    r = subprocess.run([sys.executable, "-m", "electrode_token.test_loader", str(root), a.name, str(a.loader_test)], cwd=str(REPO / "model_training"), env=dict(os.environ, PYTHONPATH=str(REPO / "model_training")))
    if r.returncode != 0: sys.exit("loader tests failed")
compact(d, a.n, a.out)
(logs / f"chunk_{a.name}.json").write_text(json.dumps(dict(name=a.name, n=a.n, seed=a.seed, fingerprint=v["fingerprint"], n_patch_hist=v["n_patch_hist"], order_hist=v["order_hist"], patch_size=v["patch_size"]), indent=1))
shutil.rmtree(root)                                           # EEG, sources and metadata of the chunk are not needed any more
print(f"{a.name}: {a.n} samples (seed {a.seed}) -> {a.out}, generated files deleted; free disk (GB): {shutil.disk_usage(str(Path(a.out).parent)).free / 2**30:.1f}", flush=True)
