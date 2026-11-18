"""SAMPLING_RESULTS 9.72: corner plots of the fixed-phase dark-matter-only chains (cosmo3_dm_fixed.py), one per k_max: Abacus ph3001 matter
(field-level and P(k)-only) and, where run, the self-mock controls; (Omega_m, sigma_8, h), house style hyppm.plotting.corner.
    python plot_cosmo3_dm_corner.py 0.1 0.2 0.3     -> figures/cosmo3_dm_corner_k{K}.{png,pdf}
"""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TRUTH = (0.31522, 0.8079, 0.6736)
CT = np.load(R / "cosmo3_pk_sat/camb_table.npz"); AS_REF = 2.083e-9; sp8 = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8_of = lambda wm, h, lnA: float(np.exp(make_interp_spline(CT["H"], sp8(wm), axis=0, k=3)(h))) * np.exp(0.5 * (lnA - np.log(AS_REF * 1e10)))


def chain(tag):
    th = np.load(R / "cosmo3_dm" / f"chain_{tag}.npz")["th"]; th = th[len(th) // 2:]
    return np.stack([th[:, 0] / th[:, 2] ** 2, np.array([s8_of(t[0], t[2], t[1]) for t in th]), th[:, 2]], 1)


RANGES = {"0.2": [(0.314, 0.321), (0.806, 0.821), (0.672, 0.681)]}   # include the truth
TICKS = {"0.2": [None, np.array([0.81, 0.815, 0.82]), None], "0.3": [np.array([0.315, 0.320]), np.array([0.81, 0.82]), None]}   # explicit where automatic labels collide
for k in sys.argv[1:]:
    series = {}
    for d, dl in (("abacus", "Abacus matter"), ("mock", "self-mock")):
        for l, ll in (("field", "field level"), ("pk", r"$P(k)$ only")):
            f = R / "cosmo3_dm" / f"chain_{d}_{l}_k{k}.npz"
            if f.exists():
                series[f"{dl}, {ll}"] = chain(f"{d}_{l}_k{k}")
    for lab, s in series.items():
        print(f"k {k} {lab:28s} " + "  ".join(f"{m:.4f} +- {sd:.4f}" for m, sd in zip(s.mean(0), s.std(0))) + f"  ({len(s)})")
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=list(TRUTH), ticks=TICKS.get(k), ranges=RANGES.get(k),
                    title=rf"Dark matter only, real space, true phases, $k \leq {k}$" + "\n" + r"$\theta = (\omega_m, \ln A_s, h)$, CAMB, ph3001, $z = 0.2$")
    out = ROOT / "figures" / f"cosmo3_dm_corner_k{k}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=150); print(f"-> {out}.{ext}")
