"""Evaluate ViT-ESI, the 1D-CNN and the combinations on the simulated test set with the final evaluation of the notebooks (esi_eval_final.py, whole window, same metrics).

    python kaggle_combos/eval_combo.py --repo R --store S.npz --esi ESI_DIR --out OUT --snr 10 --shard 0 --nshards 4 --device cuda:0 \
        --model "ViT-ESI=vit|W.pt" --model "1D-CNN=cnn1d|W.pt" --model "Conv tokenizer=combo1|W.pt" ...

Every `--model NAME=KIND|PATH`: KIND = vit | cnn1d | comboN (N = 1..10) | h1 | archa | archb | archb2 | archb3.  Then the maps of all models and the sLORETA reference are computed from the same noisy EEG of every sample, so the sLORETA
operator is built once.  The only change of esi_eval_final.py is the model loader (exact-string patch that must match once); the evaluation itself is untouched.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_i = sys.argv.index("--esi") if "--esi" in sys.argv else None
assert _i is not None, "--esi <dir with esi_eval_final.py> is required"
_script = Path(sys.argv[_i + 1]) / "esi_eval_final.py"
t = _script.read_text(encoding="utf-8")
OLD = 'def load_vit(path):\n    if a.arch == "deepsif":\n'
NEW = ('def load_vit(path):\n'
       '    kind, _, path = path.partition("|")\n'
       '    if kind in ("archa", "archb", "archb2", "archb3"):\n'
       '        sys.path.insert(0, %r); from arch_models import CLS\n'
       '        m_ = CLS[kind[4:].upper()](num_sensor=75, num_source=994, n_times=500, optimizer=None, lr=1e-3, criterion=None)\n'
       '    elif kind == "h1":\n'
       '        sys.path.insert(0, %r); from h1_model import H1PL\n'
       '        m_ = H1PL(num_sensor=75, num_source=994, n_times=500, optimizer=None, lr=1e-3, criterion=None)\n'
       '    elif kind.startswith("combo"):\n'
       '        sys.path.insert(0, %r); from combo_models import ComboPL\n'
       '        m_ = ComboPL(combo_id=int(kind[5:]), num_sensor=75, num_source=994, n_times=500, optimizer=None, lr=1e-3, criterion=None)\n'
       '    elif kind == "cnn1d":\n'
       '        from models.cnn_1d import CNN1Dpl\n'
       '        m_ = CNN1Dpl(channels=[75, 4096, 994], kernel_size=5, bias=False, optimizer=None, lr=1e-3, criterion=None)\n'
       '    elif a.arch == "deepsif":\n') % (str(HERE), str(HERE), str(HERE))
assert t.count(OLD) == 1, "esi_eval_final.py differs from the version this wrapper was written for"
t = t.replace(OLD, NEW)
sys.argv[0] = str(_script)
_ns = {"__name__": "__main__", "__file__": str(_script), "__builtins__": __builtins__}
exec(compile(t, str(_script), "exec"), _ns)
