"""SAMPLING_RESULTS 9.80: corner plots (jointly calibrated, debiased band terms) of the field-level DM chains with per-band parameter-direction model-error terms (full cross-band
covariance from 18 held-out boxes), at the 2x and the 1x force mesh, against the T + T-error chains. (Omega_m, sigma_8, h), house style.
    python plot_cosmo3_dm_band_corner.py  -> figures/cosmo3_dm_corner_bandjdeb_{mf2,mf1}.{png,pdf}"""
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


def ch(tag):
    th = np.load(R / f"cosmo3_dm/chain_{tag}.npz")["th"]; th = th[len(th) // 2:]
    return np.c_[th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th], th[:, 2]]


def sets(tagres, lab):
    return {rf"{lab}, $k\leq0.2$: T + T error": f"abacus_fieldT_k0.2_{tagres}_Tcov", rf"{lab}, $k\leq0.3$: T + T error": f"abacus_fieldT_k0.3_{tagres}_Tcov",
            rf"{lab}, $k\leq0.3$: + debiased band terms": f"abacus_fieldT_k0.3_{tagres}_bandjdeb", rf"{lab}, $k\leq0.4$: + debiased band terms": f"abacus_fieldT_k0.4_{tagres}_bandjdeb"}


SETS = {"mf2": sets("cbmf2", "2x"), "mf1": sets("cb", "1x")}   # user: the k-band posteriors at MATCHED resolution on one plot each
for name, ser in SETS.items():
    series = {lab: ch(tag) for lab, tag in ser.items() if (R / f'cosmo3_dm/chain_{tag}.npz').exists()}
    for lab, X in series.items():
        m, s = X.mean(0), X.std(0); print(f"{name} {lab:48s} " + "  ".join(f"{nm} {(m[i] - TR[i]) / s[i]:+5.1f}σ" for i, nm in enumerate(("Ωm", "σ8", "h"))))
    fig, _ = corner(series, ticks=([np.array([0.314, 0.315, 0.316]), np.array([0.808, 0.809]), None] if name == "mf2" else [np.array([0.315, 0.316]), None, None]), names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR,
                    title=("2x" if name == "mf2" else "1x") + r" force mesh: dark matter, real space, ph3001 true phases, field level" + "\n" + r"$T(k)$ on the field + per-band $\theta$-direction model error (18 held-out boxes)")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_dm_corner_bandjdeb_{name}.{ext}", dpi=150)
    print("->", ROOT / "figures" / f"cosmo3_dm_corner_bandjdeb_{name}.png")
