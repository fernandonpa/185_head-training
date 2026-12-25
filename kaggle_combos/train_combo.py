"""Train one model of the combination study with the team's main_train.py (unchanged) through the notebook's training wrapper.

    ESI_COMBO=<1..10, H1, A or B> ESI185_RECORDS_DIR=... ESI_SNR_RANGE=5,15 python kaggle_combos/train_combo.py train_2000 -model VIT ... (the arguments of main_train.py)

How it works: main_train.py builds the ViT-ESI with `from models.vit import EEGViTpl as net`.  When the environment variable ESI_COMBO is set, this wrapper replaces
models.vit.EEGViTpl by combo_models.ComboPL (same constructor arguments) before main_train.py runs, so `-model VIT` trains combination ESI_COMBO instead.  Without ESI_COMBO nothing is
replaced (plain ViT-ESI).  Then it runs kaggle_185_broadband/train_bb.py (random training SNR + the recording callbacks + main_train.py), which the notebook writes before training.
Like train_bb.py / train_185.py, the script is executed in this process (exec) and sys.argv[0] stays this file, because PyTorch Lightning's DDP launcher re-runs sys.argv[0] in the
second GPU process: the replacement is then installed there as well.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.argv[0] = os.path.abspath(sys.argv[0])
sys.path.insert(0, str(REPO / "model_training"))
sys.path.insert(0, str(HERE))
import random
import numpy as np
import torch
_seed = int(os.environ.get("ESI_TRAIN_SEED", "0"))
random.seed(_seed); np.random.seed(_seed); torch.manual_seed(_seed)          # same initialisation seed for every model (the DDP processes read the same value)
if os.environ.get("ESI_COMBO") == "H1":                                  # hybrid H1 of the design document (kaggle_combos/h1_model.py)
    import models.vit as _vit
    import h1_model
    _vit.EEGViTpl = h1_model.H1PL
    print(f"[train_combo] {h1_model.NAME}", flush=True)
elif os.environ.get("ESI_COMBO") in ("A", "B"):                           # architectures A and B of the design document (kaggle_combos/arch_models.py)
    import models.vit as _vit
    import arch_models
    _vit.EEGViTpl = arch_models.ArchAPL if os.environ["ESI_COMBO"] == "A" else arch_models.ArchBPL
    print(f"[train_combo] {arch_models.NAMES[os.environ['ESI_COMBO']]}", flush=True)
elif os.environ.get("ESI_COMBO"):
    import models.vit as _vit
    import combo_models
    _vit.EEGViTpl = combo_models.ComboPL
    print(f"[train_combo] combination {os.environ['ESI_COMBO']}: {combo_models.NAMES[int(os.environ['ESI_COMBO'])]}", flush=True)

_script = REPO / "kaggle_185_broadband" / "train_bb.py"
assert _script.is_file(), f"{_script} is missing: run the notebook cell that writes the helper files first"
_ns = {"__name__": "__main__", "__file__": str(_script), "__builtins__": __builtins__}
exec(compile(_script.read_text(encoding="utf-8"), str(_script), "exec"), _ns)
