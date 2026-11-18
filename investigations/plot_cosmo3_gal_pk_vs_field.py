"""SAMPLING_RESULTS 9.83: P(k)-only (P0 + P2) vs field-level galaxy constraints at fixed phases, same tracer, same boxes, same forward;
both with debiased model error from the 30-box calibration. (Omega_m, sigma_8, h).  -> figures/cosmo3_gal_pk_vs_field_{heft,s3}.{png,pdf}"""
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
for T, lab in (("heftthr", "HEFT, potential width"), ("heft", "HEFT, FoG mixture"), ("s3", "S3")):
    ser = {rf"{lab} ph3001: field level": f"{T}_abacus_k0.3_{T}30_field30", rf"{lab} ph3001: $P_0+P_2$ only": f"{T}_pk_k0.3_ph3001_pk30",
           rf"{lab} ph3013 (held out): field level": f"{T}_abacus_k0.3_{T}30_field30loo", rf"{lab} ph3013 (held out): $P_0+P_2$ only": f"{T}_pk_k0.3_ph3013_pk30loo"}
    series = {}
    for l_, tag in ser.items():
        f = R / f"cosmo3_dm/chain_{tag}.npz"
        if not f.exists():
            print("missing", tag); continue
        th = np.load(f)["th"]; th = th[len(th) // 2:]; X = np.c_[th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th], th[:, 2]]; series[l_] = X
        m, s = X.mean(0), X.std(0); print(f"{l_:52s} n {len(th)}: " + "  ".join(f"{nm} {(m[i] - TR[i]) / s[i]:+5.1f}σ (±{s[i]:.4f})" for i, nm in enumerate(("Ωm", "σ8", "h"))))
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR,
                    title=rf"{lab} galaxies, redshift space, true phases, 1x, $k\leq0.3$: field level vs $P_0+P_2$" + "\n" + r"bias marginalised; debiased model error from 30 held-out boxes")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_gal_pk_vs_field_{T}.{ext}", dpi=150)
    print("->", ROOT / "figures" / f"cosmo3_gal_pk_vs_field_{T}.png")
