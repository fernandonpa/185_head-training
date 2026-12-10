"""Build the broadband (1-300 Hz) SEREEGA generator from the team's generator WITHOUT editing the team's files.

    python make_broadband_generator.py <repo_dir> <out_dir>

Reads  <repo_dir>/data_generation/sereega/{simu_extended_source.py, utils.py}  and writes patched copies to <out_dir>.
Every replacement is an exact-string replacement that must match exactly once, otherwise the script stops (so the copy can never silently differ
from the team's code in anything but the documented change).

What changes (and nothing else):
  The team's source waveform of every active region is a Gaussian ERP,  s(t) = A * env(t),  env(t) = exp(-0.5 ((t - c) / sigma)^2), sigma = width / 6.
  Its spectrum is a Gaussian of width 1 / (2 pi sigma) ~ 19 Hz, so (almost) all of the power is below ~34 Hz.
  New waveform:      s(t) = A * env(t) * (1 + r * q(t))
  q(t) = band-limited noise: white Gaussian noise -> zero-phase Butterworth band-pass [bb_low, bb_high] Hz (sosfiltfilt, order bb_order, on a signal padded
         by `pad` samples at both ends and cropped afterwards, so there are no filter start-up transients), scaled to unit standard deviation.
  r = bb_ratio (default 1).   The defaults can be set with the environment variables ESI_BB_RATIO / ESI_BB_LOW / ESI_BB_HIGH / ESI_BB_ORDER (generate_data_185.py does not pass them as arguments).
  * env(t) is unchanged: same centre / width / amplitude draws, so the evoked peak stays at the same place and the temporal evaluation still has a clear peak;
  * one carrier q(t) is drawn per PATCH and shared by all regions of the patch (they keep their Gaussian spatial amplitude profile), as one extended source
    is one coherent generator; different patches get independent carriers (otherwise all patches would be perfectly correlated);
  * the sampling rate (1000 Hz, Nyquist 500 Hz) is unchanged, bb_high must stay below 0.9 * Nyquist (checked), so nothing is aliased.
The EEG is still exactly  leadfield @ sources  (utils.generate_scalp_data is not touched).
"""
import sys
from pathlib import Path

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
src_dir = repo / "data_generation" / "sereega"
out.mkdir(parents=True, exist_ok=True)


def patch(text, old, new, name):
    n = text.count(old)
    if n != 1:
        sys.exit(f"patch '{name}': expected exactly 1 match, found {n}. The team's file differs from the one this patch was written for.")
    return text.replace(old, new)


# ------------------------------------------------------------------ utils.py : the waveform
u = (src_dir / "utils.py").read_text(encoding="utf-8")
u = patch(u,
          "        signl = self.params['ampl'] * np.exp(-0.5*((t_vec - center)/sgm)**2)\n",
          "        env = np.exp(-0.5*((t_vec - center)/sgm)**2)\n"
          "        carrier = self.params.get('carrier', None)          # BROADBAND: band-limited carrier shared by the patch (scaled by bb_ratio); None = the team's ERP\n"
          "        if carrier is None:\n"
          "            signl = self.params['ampl'] * env\n"
          "        else:\n"
          "            assert len(carrier) == len(t_vec), (len(carrier), len(t_vec))\n"
          "            signl = self.params['ampl'] * env * (1.0 + np.asarray(carrier))\n", "erp.signal")
u = patch(u,
          "erp_params= {'ampl':ampl[s], 'width':erp_params['width'], 'center':erp_params['center']}, ",
          "erp_params= {'ampl':ampl[s], 'width':erp_params['width'], 'center':erp_params['center'], 'carrier':erp_params.get('carrier', None)}, ", "carrier forwarding")
(out / "utils.py").write_text(u, encoding="utf-8")

# ------------------------------------------------------------------ simu_extended_source.py : arguments, carrier generator, per-patch carrier, parameter file
g = (src_dir / "simu_extended_source.py").read_text(encoding="utf-8")
g = patch(g, "import numpy as np\nfrom scipy.io import loadmat, savemat\n",
          "import numpy as np\nfrom scipy.io import loadmat, savemat\nfrom scipy.signal import butter, sosfiltfilt\n", "imports")
g = patch(g, "args = parser.parse_args()\n",
          'parser.add_argument("--bb_ratio", type=float, default=float(os.environ.get("ESI_BB_RATIO", 1.0)), help="BROADBAND: std of the carrier relative to the ERP peak (0 = the team\'s plain ERP)")\n'
          'parser.add_argument("--bb_low", type=float, default=float(os.environ.get("ESI_BB_LOW", 1.0)), help="BROADBAND: low edge of the carrier band [Hz]")\n'
          'parser.add_argument("--bb_high", type=float, default=float(os.environ.get("ESI_BB_HIGH", 300.0)), help="BROADBAND: high edge of the carrier band [Hz]")\n'
          'parser.add_argument("--bb_order", type=int, default=int(os.environ.get("ESI_BB_ORDER", 4)), help="BROADBAND: Butterworth order (applied forwards and backwards = zero phase)")\n'
          "args = parser.parse_args()\n", "arguments")
g = patch(g, "################ signal\n",
          "################ BROADBAND carrier\n"
          "BB_PAD = 500   # samples added on both sides before filtering and cropped afterwards (no filter start-up transient inside the trial)\n"
          "if args.bb_ratio > 0:\n"
          "    assert 0 < args.bb_low < args.bb_high < 0.9 * args.fs / 2, f'band {args.bb_low}-{args.bb_high} Hz does not fit below 0.9 x Nyquist ({0.9 * args.fs / 2} Hz) at fs={args.fs}'\n"
          "    BB_SOS = butter(args.bb_order, [args.bb_low, args.bb_high], btype='bandpass', fs=args.fs, output='sos')\n"
          "\n"
          "def make_carrier():\n"
          "    \"\"\"zero-mean, unit-variance noise limited to [bb_low, bb_high] Hz, scaled by bb_ratio; None if bb_ratio == 0\"\"\"\n"
          "    if args.bb_ratio <= 0:\n"
          "        return None\n"
          "    n = int(round(args.fs * args.duree / 1000))\n"
          "    x = sosfiltfilt(BB_SOS, np.random.randn(n + 2 * BB_PAD))[BB_PAD:BB_PAD + n]\n"
          "    return args.bb_ratio * (x - x.mean()) / x.std()\n"
          "\n################ signal\n", "carrier generator")
g = patch(g, "            'center': np.ceil( np.random.uniform(p_range_center[0] ,p_range_center[1], 1) )\n        }\n",
          "            'center': np.ceil( np.random.uniform(p_range_center[0] ,p_range_center[1], 1) ),\n"
          "            'carrier': make_carrier()      # BROADBAND: one carrier per patch, shared by its regions\n        }\n", "per-patch carrier")
g = patch(g, 'print("___________________DONE___________________")\n',
          "if not args.dont_save:\n"
          "    json.dump(dict(broadband=args.bb_ratio > 0, bb_ratio=args.bb_ratio, bb_low_hz=args.bb_low, bb_high_hz=args.bb_high, bb_order=args.bb_order, filter='zero-phase Butterworth (sosfiltfilt)',\n"
          "                   bb_pad_samples=BB_PAD if args.bb_ratio > 0 else 0, fs=args.fs, seed=args.seed, waveform='A * env(t) * (1 + carrier(t)); carrier shared by all regions of a patch'),\n"
          "              open(os.path.join(saving_folder, 'broadband_params.json'), 'w'), indent=1)\n"
          'print("___________________DONE___________________")\n', "parameter file")
(out / "simu_extended_source_bb.py").write_text(g, encoding="utf-8")
print(f"written: {out / 'simu_extended_source_bb.py'}, {out / 'utils.py'}")
