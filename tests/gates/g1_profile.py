"""G1 supplement -- the tolerance-profile fit used by the two-level assembly (FFT_FREE_IC_RESULTS.md,
"The handoff band"). The plan's fit (tight above k_Nyq,coarse, unconstrained below) leaves
|T - R|/T = 2-15% up to 0.4 h/Mpc, which the coarse level would have to carry exactly up to its
own Nyquist. This fit holds R to `tol` above K_TIGHT and to tol/W_LOW down to K_A, so the coarse
level carries O(1) only at k < K_A. Written to the ledger as "G1_profile"; `gauss_fit.
fits_from_ledger(key="G1_profile")` reads it.

    python tests/gates/g1_profile.py [K_A W_LOW]
"""
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402

H = 1000.0 / 512
KN = onp.pi / H
K_HI = 0.65 * KN
K_A = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
W_LOW = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
K_TIGHT = 0.45
TRUNC = 5.0
TOL = 5e-4                   # weighted minimax tolerance for pruning


def main():
    pk = gf.load_pk()
    row = dict(k_s=K_A, k_lo=K_A, k_hi=K_HI, k_tight=K_TIGHT, w_low=W_LOW)
    for kind, smin in [("delta", 0.4), ("phi", 0.6)]:
        r = gf.fit_operator(kind, K_A, K_HI, H, pk, nonneg=True, sigma_min_h=smin,
                            sigma_max=4 / K_A, kband=K_HI, trunc=TRUNC, k_tight=K_TIGHT,
                            w_low=W_LOW, tol=TOL, prune=True, n_dir=48)
        row[kind] = dict(M=r.M, err=r.err_avg, err_all_dirs=r.err_all, sigma_min_h=smin,
                         err_tight=r.extra["err_tight"], err_loose=r.extra["err_loose"],
                         sigmas=r.sigmas.tolist(), coeffs=r.coeffs.tolist(), sigma_max=r.sigma_max)
        print(kind, f"M={r.M} err(k>={K_TIGHT})={r.extra['err_tight']:.2e} "
                    f"err([{K_A},{K_TIGHT}])={r.extra['err_loose']:.2e} sigma_max={r.sigma_max:.2f}")
    record("G1_profile", dict(config=dict(h=H, k_hi=K_HI, trunc=TRUNC, tol=TOL,
                                          stencil="bandopt<1.2h, sampled above"), rows=[row]))


if __name__ == "__main__":
    main()
