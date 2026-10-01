"""Gate G2 -- isotropy (FFT_FREE_IC_LPT.md sec 4/G2). Tests P2 (angular spread of the full 3D
discrete symbol at fixed |k| < 3e-4 at half Nyquist; kill if > 1e-2), with the 7-point-Laplacian
control that must reproduce the doc's ~27% at half Nyquist.

Two arms, both fitted at k_s = 0.15 (band [0.45, 0.65 k_Nyq], G1):
  * "sampled" -- the doc's construction as written (sampled Gaussians, sigma_min = 0.6h, trunc 4)
  * "bandopt" -- band-optimised 1D stencils below 1.2h, trunc 5 (the G1 production fit)

    python tests/gates/g2.py
"""
import json
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf  # noqa: E402
from hyppm.ic.ledger import record, LEDGER  # noqa: E402

H = 1000.0 / 512
KN = onp.pi / H
K_HI = 0.65 * KN
KS = onp.array([0.25, 0.5, 0.75, 1.0]) * KN


def fit_from_ledger(kind, k_s=0.15):
    return gf.fits_from_ledger(k_s)[0 if kind == "delta" else 1]


def main():
    pk = gf.load_pk()
    out = dict(k_over_kNyq=[0.25, 0.5, 0.75, 1.0])
    out["control_7pt"] = dict(phi=gf.laplacian7_control(KS, H, pk, "phi"),
                              delta=gf.laplacian7_control(KS, H, pk, "delta"),
                              k_pow_m3p5=gf.laplacian7_control(KS, H, pk, power=-3.5))
    arms = {}
    for kind in ["delta", "phi"]:
        arms[("sampled", kind)] = gf.fit_operator(kind, 0.45, K_HI, H, pk, nonneg=True,
                                                  sigma_min_h=0.6, prune=True, n_dir=48, trunc=4.0)
        arms[("bandopt", kind)] = fit_from_ledger(kind)
    for (arm, kind), r in arms.items():
        sp = gf.angular_spread(r, KS, pk, n_dir=2000)
        oned = [gf.symbol_1d_error(s, H, K_HI, r.trunc, kband=r.kband) for s in r.sigmas]
        d = dict(fit_err=r.err_avg, M=r.M, sigmas=r.sigmas.tolist(),
                 spread=[a[0] for a in sp], mean_ratio=[a[1] for a in sp],
                 oned_err_g=[a[0] for a in oned], oned_err_dog=[a[1] for a in oned])
        if kind == "phi":
            d["transverse"] = gf.transverse_fraction(r, KS, n_dir=1000)
        out[f"{arm}_{kind}"] = d
        print(f"{arm:7s} {kind:5s} M={r.M} fit={r.err_avg:.1e} spread " +
              " ".join(f"{v:.1e}" for v in d["spread"]) +
              f" | 1D max(g)={max(d['oned_err_g']):.1e} max(dog)={max(d['oned_err_dog']):.1e}", flush=True)
    print("control 7pt (phi):", " ".join(f"{v:.3f}" for v in out["control_7pt"]["phi"]))
    half = {a: max(out[f"{a}_delta"]["spread"][1], out[f"{a}_phi"]["spread"][1])
            for a in ["sampled", "bandopt"]}
    out.update(
        prediction="P2: angular spread < 3e-4 at half Nyquist; kill if > 1e-2",
        spread_half_nyq=half,
        P2_pass={a: half[a] < 3e-4 for a in half},
        P2_kill={a: half[a] > 1e-2 for a in half},
        control_reproduces_27pct=abs(out["control_7pt"]["phi"][1] - 0.27) < 0.05,
        note="0.75 and 1.0 k_Nyq lie beyond k_band = 0.65 k_Nyq (outside the fit band); spreads "
             "there are reported but no operator is required to be accurate there.")
    record("G2", out)


if __name__ == "__main__":
    main()
