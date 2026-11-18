"""REALISTIC_HALO_MODEL 7.56 i: the P(k)-only posteriors of the tracers on the 216-box Abacus stack as one corner plot (house PRD
style, hyppm.plotting.corner). Each series is a cosmo3_pk chain file (4 chains x thinned steps x ND, the first third discarded as
the inference does); the shown parameters are (Omega_m, sigma_8, h), sigma_8 = exp(column 1).

    python cosmo3_pk_corner_tracers.py KCUT  DIR:LABEL [DIR:LABEL ...]     -> figures/cosmo3_pk_corner_tracers_k{KCUT}.{png,pdf}
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
TRUTH = (0.31522, 0.8079, 0.6736)            # Abacus c000: Omega_m, sigma_8, h


def load(d, kcut):
    A = np.load(R / f"cosmo3_pk_sat_{d}" / f"chains_stackA216_free_k{kcut:g}.npy")
    P = A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1])
    return np.stack([P[:, 0], np.exp(P[:, 1]), P[:, 2]], 1)


def main():
    kcut = float(sys.argv[1])
    series = {}
    for spec in sys.argv[2:]:
        d, lab = spec.split(":", 1)
        series[lab] = load(d, kcut)
        s = series[lab]
        print(f"{lab:48s} Omega_m {s[:, 0].mean():.4f} +- {s[:, 0].std():.4f}  sigma_8 {s[:, 1].mean():.4f} +- {s[:, 1].std():.4f}  "
              f"h {s[:, 2].mean():.4f} +- {s[:, 2].std():.4f}  ({len(s)} samples)")
    fig, axes = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=list(TRUTH),
                       title=rf"$P_0, P_2$ of the Abacus HOD galaxies, 216 boxes (27 Gpc$^3$)" + "\n"
                             + rf"$k \leq {kcut:g}$, bias and noise coefficients free")
    for ext in ("png", "pdf"):
        out = ROOT / "figures" / f"cosmo3_pk_corner_tracers_k{kcut:g}.{ext}"
        fig.savefig(out)
        print(f"-> {out}")


if __name__ == "__main__":
    main()
