"""Gate G5 -- coarse operator (FFT_FREE_IC_LPT.md sec 4/G5). Tests P8 (BAO on the coarse grid needs
<= 2 complex-conjugate pole pairs for 1e-3) and reports multigrid residual reduction per V-cycle on
the shifted systems the fit actually produces.

Target: C = T - R (the G1_profile fine operator R), relative error measured against T, over
k in [k_F(1 Gpc/h), 0.75] (the F = 4 coarse corner). Real poles log-spaced 4/decade over
[s_min/100, 100 s_max]; complex pairs optimised by variable projection.

    CUDA_VISIBLE_DEVICES=0 python tests/gates/g5.py
"""
import os
import sys

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, coarse_op as co  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    h = fd.h
    h_lo = 4 * h
    k = onp.geomspace(2 * onp.pi / 1000.0, 0.75, 1200)
    d = onp.ones(3) / onp.sqrt(3)
    td, tp = gf.targets(k, h, pk)
    Rd, Rp = gf.eval_R(k[:, None] * d, fd), gf.eval_R(k[:, None] * d, fp)
    fits = {}
    for name, T, f in [("delta", td, td - Rd), ("phi", tp, tp - Rp)]:
        fits[name] = []
        for npair in [0, 1, 2, 3, 4]:
            r = co.fit_rational(k, f, T, per_decade=4, n_pairs=npair)
            fits[name].append(dict(n_pairs=npair, n_real=r["n_real"], max_rel_err=r["max_rel_err"],
                                   beta=[[float(b.real), float(b.imag)] for b in onp.atleast_1d(r["beta"])],
                                   all_definite=r["all_definite"]))
            print(f"{name:5s} pairs={npair} real={r['n_real']}: max|err|/T {r['max_rel_err']:.1e} "
                  f"Re(beta)>0 for all pairs: {r['all_definite']}  beta={onp.round(r['beta'], 5)}",
                  flush=True)
    # multigrid on representative shifts, n = 64 coarse cells per side (500 Mpc/h at h_lo)
    mg = {}
    shifts = {"real, screening 1/sqrt(b) = 1000 Mpc/h": 1e-6,
              "real, screening 100 Mpc/h": 1e-4,
              "real, screening 10 Mpc/h": 1e-2}
    b4 = fits["phi"][4]["beta"]
    for i, (br, bi) in enumerate(b4):
        shifts[f"fitted BAO pair {i} (phi, 4 pairs)"] = complex(br, bi)
    for name, b in shifts.items():
        nrm = co.mg_contraction(64, h_lo, b, n_cycles=12)
        rate = (nrm[-1] / nrm[4]) ** (1 / 8) if nrm[4] > 0 else float("nan")
        mg[name] = dict(beta=[b.real, b.imag] if isinstance(b, complex) else b,
                        beta_h2=(b * h_lo ** 2).real if isinstance(b, complex) else b * h_lo ** 2,
                        residual_norms=nrm.tolist(), asymptotic_rate=float(rate))
        print(f"MG {name:45s} beta h^2={mg[name]['beta_h2']:+.2e}: residual per cycle "
              f"{' '.join(f'{v:.0e}' for v in nrm[:8] / nrm[0])} ... rate {rate:.3f}", flush=True)
    p8 = [f for f in fits["phi"] if f["max_rel_err"] < 1e-3]
    record("G5", dict(
        prediction="P8: BAO on the coarse grid needs <= 2 complex-conjugate pole pairs for 1e-3",
        config=dict(h_lo=h_lo, k_range=[float(k[0]), float(k[-1])], fit="G1_profile",
                    real_poles_per_decade=4),
        rational_fits=fits, multigrid=mg,
        P8=dict(pairs_needed_phi=(p8[0]["n_pairs"] if p8 else ">4"),
                pairs_definite=all(f["all_definite"] for f in fits["phi"])),
    ))


if __name__ == "__main__":
    main()
