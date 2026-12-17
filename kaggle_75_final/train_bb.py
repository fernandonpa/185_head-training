"""Same as kaggle_185/train_185.py (which runs the team's main_train.py unchanged) but the training SNR is drawn per sample from ESI_SNR_RANGE="lo,hi" (dB).

Why a wrapper like train_185.py: PyTorch Lightning's DDP launcher re-runs sys.argv[0] in the second GPU process; it must be this file so that the SNR patch is
installed in both processes.  The data-loading workers are forked from the process that installed the patch.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.argv[0] = os.path.abspath(sys.argv[0])
sys.path.insert(0, str(REPO / "model_training"))
sys.path.insert(0, str(HERE))
rng = os.environ.get("ESI_SNR_RANGE")
if not rng:
    sys.exit("ESI_SNR_RANGE (e.g. '5,15') is not set")
lo, hi = (float(x) for x in rng.split(","))
import snr_range_patch  # noqa: E402
snr_range_patch.install(lo, hi)

_script = REPO / "kaggle_185" / "train_185.py"
_ns = {"__name__": "__main__", "__file__": str(_script), "__builtins__": __builtins__}
exec(compile(_script.read_text(encoding="utf-8"), str(_script), "exec"), _ns)
