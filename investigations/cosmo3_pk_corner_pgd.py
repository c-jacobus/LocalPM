"""REALISTIC_HALO_MODEL 7.57 f: the PGD + virialised P(k) chains as corner plots (house style, hyppm.plotting.corner).

    python cosmo3_pk_corner_pgd.py tracers KCUT   -> figures/cosmo3_pk_corner_pgd_tracers_k{KCUT}.{png,pdf}
        (Omega_m, sigma_8, h): the mixture, the held virial kick, PGD + virialised (alpha free) and the S3 ladder on the Abacus stack
    python cosmo3_pk_corner_pgd.py alpha          -> figures/cosmo3_pk_corner_pgd_alpha.{png,pdf}
        (Omega_m, sigma_8, h, alpha) of the PGD + virialised chains at k_max 0.3 and 0.2: the alpha - sigma_8 direction
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
TRUTH = (0.31522, 0.8079, 0.6736)


def load(d, kcut, suffix="", ncol=3):
    A = np.load(R / f"cosmo3_pk_sat_{d}" / f"chains{suffix}_stackA216_free_k{kcut:g}.npy")
    P = A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1])
    cols = [P[:, 0], np.exp(P[:, 1]), P[:, 2]] + ([np.exp(P[:, 3])] if ncol == 4 else [])
    return np.stack(cols, 1)


def report(lab, s):
    print(f"{lab:46s} " + "  ".join(f"{m:.4f} +- {sd:.4f}" for m, sd in zip(s.mean(0), s.std(0))) + f"  ({len(s)})")


def main():
    mode = sys.argv[1]
    if mode == "tracers":
        kcut = float(sys.argv[2])
        series = {}
        for d, lab in (("fog", "HEFT + mixture kernel (multipole-calibrated, 9.50)"), ("vir", "HEFT + virial kick (alpha 0.6 held)"),
                       ("pgdL", "HEFT + PGD + virialised width (alpha free)"), ("s3", "S3 collapse ladder")):
            series[lab] = load(d, kcut); report(lab, series[lab])
        fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=list(TRUTH),
                        title=rf"$P_0, P_2$ of the Abacus HOD galaxies, 216 boxes (27 Gpc$^3$)" + "\n" + rf"$k \leq {kcut:g}$, bias and noise coefficients free")
        out = ROOT / "figures" / f"cosmo3_pk_corner_pgd_tracers_k{kcut:g}"
    else:
        series = {}
        for kcut, lab in ((0.3, r"PGD + virialised, $k \leq 0.3$"), (0.2, r"PGD + virialised, $k \leq 0.2$")):
            series[lab] = load("pgdL", kcut, ncol=4); report(lab, series[lab])
        fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$\alpha_{\rm PGD}$"], truth=list(TRUTH) + [0.1],
                        title="HEFT + PGD + virialised width on the Abacus stack\n" + r"$\alpha$ free (prior centred on 0.1, the field-level value)")
        out = ROOT / "figures" / "cosmo3_pk_corner_pgd_alpha"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}"); print(f"-> {out}.{ext}")


if __name__ == "__main__":
    main()
