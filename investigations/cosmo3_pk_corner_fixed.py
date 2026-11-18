"""SAMPLING_RESULTS 9.66: corner plot of the fixed-phase Metropolis chains (12 boxes, true phases, no emulator) against the random-phase stack chains
(216 boxes, emulator) for the calibrated HEFT kernel and the S3 ladder, (Omega_m, sigma_8, h); house style hyppm.plotting.corner.
    python cosmo3_pk_corner_fixed.py KCUT     -> figures/cosmo3_pk_corner_fixed_k{KCUT}.{png,pdf}
"""
import os, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TRUTH = (0.31522, 0.8079, 0.6736)
CT = np.load(os.environ.get("C3P_CAMB", str(R / "cosmo3_pk_sat/camb_table.npz"))); AS_REF = 2.083e-9; sp8 = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8_of = lambda wm, h, lnA: float(np.exp(make_interp_spline(CT["H"], sp8(wm), axis=0, k=3)(h))) * np.exp(0.5 * (lnA - np.log(AS_REF * 1e10)))


def fixed(d, tag, kcut):
    z = np.load(R / f"cosmo3_pk_sat_{d}" / "fixedscan" / f"chain_{tag}_k{kcut:g}.npz", allow_pickle=True); th = z["th"]; th = th[len(th) // 3:]
    return np.stack([th[:, 0] / th[:, 2] ** 2, np.array([s8_of(t[0], t[2], t[1]) for t in th]), th[:, 2]], 1)


def random_phase(d, kcut, suffix=""):
    A = np.load(R / f"cosmo3_pk_sat_{d}" / f"chains{suffix}_stackA216_free_k{kcut:g}.npy"); P = A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1])
    return np.stack([P[:, 0], np.exp(P[:, 1]), P[:, 2]], 1)


def main():
    kcut = float(sys.argv[1]); series = {}
    series["HEFT, calibrated kernel: fixed phases, 12 boxes, no emulator"] = fixed("fogf", "fogf", kcut)
    series["HEFT, calibrated kernel: random phases, 216-box stack, emulator"] = random_phase("fogf", kcut)
    series["S3 ladder: fixed phases, 12 boxes, no emulator"] = fixed("s3", "s3", kcut)
    series["S3 ladder: random phases, 216-box stack, emulator"] = random_phase("s3", kcut)
    for lab, s in series.items():
        print(f"{lab:62s} " + "  ".join(f"{m:.4f} +- {sd:.4f}" for m, sd in zip(s.mean(0), s.std(0))) + f"  ({len(s)})")
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=list(TRUTH),
                    title=rf"$P_0, P_2$ of the Abacus HOD galaxies, $k \leq {kcut:g}$" + "\n" + "true phases (direct forward) vs the stack chains (emulator)")
    out = ROOT / "figures" / f"cosmo3_pk_corner_fixed_k{kcut:g}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}"); print(f"-> {out}.{ext}")


if __name__ == "__main__":
    main()
