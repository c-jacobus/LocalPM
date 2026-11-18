"""SAMPLING_RESULTS 9.85 verification: potential-HEFT field chains on held-out boxes (leave-one-out calibration) -> pulls before / after the
matrix-form calibration (delta, C_extra from the train boxes excluding the target and ph3001). -> results/cosmo3_gal_verify.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util
spec = importlib.util.spec_from_file_location("pc", str(Path(__file__).resolve().parent / "plot_cosmo3_gal_calibrated.py"))
src = open(spec.origin).read().split("for T, lab in")[0]; ns = {"__file__": spec.origin}; exec(src, ns)
R, TR, X_of, calib = ns["R"], ns["TR"], ns["X_of"], ns["calib"]; rng = np.random.default_rng(9); out = {}
for B in ("3005", "3020", "3031"):
    f = R / f"chain_heftthr_abacus_k0.3_heftthr30_field30loo.npz".replace("field30loo", "field30loo") if False else None
    f = Path(str(R / "chain_heftthr_abacus_k0.3_heftthr30_field30loo.npz"))
    tags = [p for p in R.glob(f"chain_heftthr_abacus_k0.3_heftthr30_field30loo*.npz")]
    f = R / f"chain_heftthr_abacus_k0.3_heftthr30_field30loo_ph{B}.npz"
    if not f.exists():
        print("missing", f.name); continue
    th = np.load(f)["th"]; th = th[len(th) // 2:]; dl, Ce, n = calib("heftthr", {"3001", B})
    thc = np.repeat(th, 4, 0) - dl + rng.multivariate_normal(np.zeros(3), Ce + 1e-30 * np.eye(3), 4 * len(th))
    for name, A in (("uncalibrated", th), ("calibrated", thc)):
        X = X_of(A); m, s_ = X.mean(0), X.std(0); out[f"ph{B} {name}"] = dict(pull=((m - TR) / s_).tolist(), sd=s_.tolist(), n=len(th))
        print(f"ph{B} {name:13s} n {len(th)}: " + "  ".join(f"{nm} {(m[i] - TR[i]) / s_[i]:+5.1f}σ (±{s_[i]:.4f})" for i, nm in enumerate(("Ωm", "σ8", "h"))))
json.dump(out, open("/global/u1/c/cjacobus/LocalPM/results/cosmo3_gal_verify.json", "w"), indent=1)
