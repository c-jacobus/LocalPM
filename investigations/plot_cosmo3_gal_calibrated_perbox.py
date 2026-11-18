"""SAMPLING_RESULTS 9.85: one corner plot PER BOX for the potential-HEFT field chains -- uncalibrated, calibrated (theta - delta + N(0, C_extra),
calibration from the train boxes excluding that box and ph3001) and, where run, P0+P2 -- ph3001, held-out ph3013, ph3005, ph3020, ph3031.
    python plot_cosmo3_gal_calibrated_perbox.py   -> figures/cosmo3_gal_calibrated_heftthr_ph{B}.{png,pdf}"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
src = open(HERE / "plot_cosmo3_gal_calibrated.py").read().split("for T, lab in")[0]; ns = {"__file__": str(HERE / "plot_cosmo3_gal_calibrated.py")}; exec(src, ns)
R, TR, X_of, calib, corner = ns["R"], ns["TR"], ns["X_of"], ns["calib"], ns["corner"]; rng = np.random.default_rng(11); ROOT = HERE.parent
BOXES = {"3001": ("heftthr_abacus_k0.3_heftthr30_field30", "heftthr_pk_k0.3_ph3001_pk30", "ph3001"),
         "3013": ("heftthr_abacus_k0.3_heftthr30_field30loo", "heftthr_pk_k0.3_ph3013_pk30loo", "ph3013, held out"),
         "3005": ("heftthr_abacus_k0.3_heftthr30_field30loo_ph3005", None, "ph3005, held out"),
         "3020": ("heftthr_abacus_k0.3_heftthr30_field30loo_ph3020", None, "ph3020, held out"),
         "3031": ("heftthr_abacus_k0.3_heftthr30_field30loo_ph3031", None, "ph3031, held out")}
for B, (tf, tp, lab) in BOXES.items():
    th = np.load(R / f"chain_{tf}.npz")["th"]; th = th[len(th) // 2:]; dl, Ce, n = calib("heftthr", {"3001", B})
    thc = np.repeat(th, 4, 0) - dl + rng.multivariate_normal(np.zeros(3), Ce + 1e-30 * np.eye(3), 4 * len(th))
    series = {"field level, uncalibrated": X_of(th), f"field level, calibrated ({n} train boxes)": X_of(thc)}
    if tp and (R / f"chain_{tp}.npz").exists():
        tq = np.load(R / f"chain_{tp}.npz")["th"]; series[r"$P_0+P_2$ only"] = X_of(tq[len(tq) // 2:])
    for k_, X in series.items():
        m, s = X.mean(0), X.std(0); print(f"ph{B} {k_:42s} " + "  ".join(f"{nm} {(m[i] - TR[i]) / s[i]:+5.1f}σ (±{s[i]:.4f})" for i, nm in enumerate(("Ωm", "σ8", "h"))))
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR,
                    title=rf"HEFT (potential width), Abacus {lab}, true phases, 1x, $k\leq0.3$" + "\n" + r"calibrated = $\theta-\delta+\mathcal{N}(0,C_{\rm extra})$ from the other train boxes")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_gal_calibrated_heftthr_ph{B}.{ext}", dpi=150)
    print("->", ROOT / "figures" / f"cosmo3_gal_calibrated_heftthr_ph{B}.png")
