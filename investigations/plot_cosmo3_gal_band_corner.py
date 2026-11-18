"""SAMPLING_RESULTS 9.81: corner plots of the galaxy (HEFT / S3) fixed-phase field chains at 1x on ph3001: k 0.3 without band terms,
k 0.3 and 0.2 with the jointly calibrated, debiased band terms; plus the leave-one-out ph3013 chain. (Omega_m, sigma_8, h), house style.
    python plot_cosmo3_gal_band_corner.py   -> figures/cosmo3_gal_corner_{heft,s3}.{png,pdf}"""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
CT = np.load(R / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
tru = np.array([0.14303, 3.03665, 0.6736]); TR = [tru[0] / tru[2] ** 2, s8(tru), tru[2]]
for T, lab in (("heft", "HEFT"), ("s3", "S3")):
    ser = {rf"{lab} ph3001, $k\leq0.3$, no band terms": f"{T}_abacus_k0.3_{T}_noband", rf"{lab} ph3001, $k\leq0.3$, debiased band terms": f"{T}_abacus_k0.3_{T}_banddeb",
           rf"{lab} ph3001, $k\leq0.2$, debiased band terms": f"{T}_abacus_k0.2_{T}_banddeb", rf"{lab} ph3013 (held out), $k\leq0.3$, debiased": f"{T}_abacus_k0.3_{T}_banddebloo", rf"{lab} ph3013 (held out), debiased, cov shrunk 0.3": f"{T}_abacus_k0.3_{T}_banddebloo_sh0.3"}
    series = {}
    for l_, tag in ser.items():
        f = R / f"cosmo3_dm/chain_{tag}.npz"
        if not f.exists():
            continue
        th = np.load(f)["th"]; th = th[len(th) // 2:]; X = np.c_[th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th], th[:, 2]]; series[l_] = X
        m, s = X.mean(0), X.std(0); print(f"{l_:52s} n {len(th)}: " + "  ".join(f"{nm} {(m[i] - TR[i]) / s[i]:+5.1f}σ" for i, nm in enumerate(("Ωm", "σ8", "h"))) + f"  (σ8 {m[1]:.4f}±{s[1]:.4f})")
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR,
                    title=rf"{lab} galaxies (Abacus sat HOD), redshift space, true phases, field level, 1x" + "\n" + r"bias marginalised; debiased band model-error terms from 11 held-out boxes")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_gal_corner_{T}.{ext}", dpi=150)
    print("->", ROOT / "figures" / f"cosmo3_gal_corner_{T}.png")
