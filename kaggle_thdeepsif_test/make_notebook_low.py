"""Builds TH_DeepSIF_data_validation_1to20Hz_kaggle.ipynb: ViT-ESI (ours and previous team) on the TH-DeepSIF trials with the 1-20 Hz band-pass only.
The notebook embeds eval_thdeepsif_data.py (written to /kaggle/working), so it does not depend on the repo copy of the script.  Run: python make_notebook_low.py"""
import json, subprocess, sys
subprocess.run([sys.executable, "make_notebook_data.py"], check=True, capture_output=True)
nb = json.load(open("TH_DeepSIF_data_validation_kaggle.ipynb", encoding="utf-8")); script = open("eval_thdeepsif_data.py", encoding="utf-8").read()
def sub(cell, pairs):
    s = "".join(cell["source"])
    for o, n in pairs:
        assert o in s, o[:70]; s = s.replace(o, n)
    cell["source"] = s.splitlines(True)
md0 = nb["cells"][0]; s = "".join(md0["source"]); i = s.index("**Before running**")
md0["source"] = ("""
# ViT-ESI (previous team and ours) on the TH-DeepSIF simulated trials with a **1-20 Hz band-pass** -- Kaggle, 2 x T4

Data: the 2 x 1000 simulated trials published with TH-DeepSIF (Rong et al. 2026; Jansen-Rit neural-mass sources, **not** SEREEGA), Kaggle dataset `praneethanjana/th-deepsif-validation-data`. The scalp EEG is rebuilt like the authors' evaluation loader (leadfield x sources, per-channel 1/f noise at the trial SNR, average reference, max normalisation), then **band-passed 1-20 Hz** (the band our models were trained on), 450 samples at 500 Hz; for the ViT-ESI models it is up-sampled x2 and a 500-sample window centred on the source peak is used.

""" + s[i:]).splitlines(True)
md0["source"] = [l.replace("check the GPUs, clone the repo (code + both ViT-ESI weights)", "check the GPUs, clone the repo (both ViT-ESI weights, anatomy, network code)") for l in md0["source"]]
setup = nb["cells"][1]
sub(setup, [("REFERENCE_TH = True                      # also run TH-DeepSIF itself as a reference (needs Internet for its weights)", "REFERENCE_TH = False                     # True: also run TH-DeepSIF itself on the same 1-20 Hz input (needs Internet for its weights)"),
            ('for f in (CODE / "eval_thdeepsif_data.py", W / "ours_VIT_model.zip", W / "previous_team_VIT_model.pt"): assert f.is_file(), f"missing in the repo: {f}"',
             'SCRIPT = WORK / "eval_thdeepsif_data.py"; SCRIPT.write_text(EVAL_SCRIPT)          # the evaluation script is embedded in this notebook (last cell)\nfor f in (CODE / "thdeepsif_network.py", W / "ours_VIT_model.zip", W / "previous_team_VIT_model.pt"): assert f.is_file(), f"missing in the repo: {f}"')])
ev = nb["cells"][3]; sub(ev, [('str(CODE / "eval_thdeepsif_data.py")', 'str(SCRIPT)'), ('"--shard", str(k),', '"--inputs", "low", "--shard", str(k),')])
# the script text must exist before the setup cell runs: put it in its own first code cell
cell = dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=("EVAL_SCRIPT = " + repr(script) + "\n").splitlines(True))
nb["cells"].insert(1, cell)
nb["cells"][1]["source"] = ["# the evaluation script (eval_thdeepsif_data.py of the repo, embedded so that this notebook is self-contained)\n"] + nb["cells"][1]["source"]
json.dump(nb, open("TH_DeepSIF_data_validation_1to20Hz_kaggle.ipynb", "w", encoding="utf-8"), indent=1); print("written")
