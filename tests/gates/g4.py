"""Gate G4 -- restriction (FFT_FREE_IC_LPT.md sec 4/G4). Tests P6 (Haar fails at > 1e-2; Daub4 or
coiflet-3 passes at < 1e-3).

1. |S_hat(k)|^2 of the L-level cascade: flatness (max |1 - S^2| on k < x k_Nyq,c, x = 1/4, 1/2) and
   ANGULAR spread of the separable 3D product at |k| = x k_Nyq,c.
2. The real test: the two-level field (fine R + prolonged coarse T - R) against the global target
   on the same white noise, with the coarse operator applied EXACTLY (FFT stand-in, so only
   restriction/prolongation is under test). P(k) ratio and 1 - r per shell, aggregated before
   ratioing. Both the plan's fit (G1, k_s = 0.15) and the profile fit (G1_profile); F = 2, 4; with
   and without dividing the coarse symbol by the filter passband ("deconv").

    CUDA_VISIBLE_DEVICES=0 python tests/gates/g4.py [RES]
"""
import os
import sys

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, sepconv as sc, twolevel as tl, restriction as rs  # noqa
from hyppm.ic.ledger import record  # noqa: E402
from hyppm.ic.metrics import shell_stats, shell_stats_vec  # noqa: E402

RES = int(sys.argv[1]) if len(sys.argv) > 1 else 256
H = 1000.0 / 512
KB = 0.65 * onp.pi / H


def passband_table():
    out = {}
    dirs = gf.fibonacci_dirs(2000)
    for name in rs.FILTERS:
        for L in [1, 2]:
            h_lo = H * 2 ** L
            kNc = onp.pi / h_lo
            row = {}
            for x in [0.25, 0.5]:
                k = onp.linspace(0, x * kNc, 200)
                row[f"flat_1d_{x}"] = float(onp.max(abs(1 - rs.passband_1d(k, H, name, L))))
                s3 = onp.prod([rs.passband_1d(x * kNc * abs(dirs[:, i]), H, name, L)
                               for i in range(3)], axis=0)
                row[f"ang_spread_{x}"] = float(s3.max() - s3.min())
            out[f"{name}_F{2 ** L}"] = row
            print(f"{name:5s} F={2 ** L}: 1-S^2 max on k<kNc/4 {row['flat_1d_0.25']:.1e}, "
                  f"<kNc/2 {row['flat_1d_0.5']:.1e}; angular spread at kNc/4 "
                  f"{row['ang_spread_0.25']:.1e}, kNc/2 {row['ang_spread_0.5']:.1e}", flush=True)
    return out


def band_summary(st, edges_bands):
    k = onp.asarray(st["k"])
    res = {}
    for name, (lo, hi) in edges_bands.items():
        m = (k >= lo) & (k < hi)
        res[name] = dict(max_abs_dP=float(onp.max(abs(onp.asarray(st["P_ratio"])[m] - 1))),
                         max_1mr=float(onp.max(onp.asarray(st["one_minus_r"])[m])))
    return res


def main():
    pk = gf.load_pk()
    table = passband_table()
    eps = jax.random.normal(jax.random.PRNGKey(5), (RES,) * 3, jnp.float64)
    rd, rp = tl.global_reference(onp.asarray(eps), H, pk)
    kF = 2 * onp.pi / (RES * H)
    edges = onp.r_[onp.geomspace(kF * 0.999, 0.1, 6)[:-1], onp.geomspace(0.1, 0.45, 5)[:-1],
                   onp.geomspace(0.45, KB, 4)]
    bands = {"k<0.1": (0, 0.1), "0.1-0.45": (0.1, 0.45), "0.45-k_band": (0.45, KB)}
    runs = []
    for fitkey, k_s, Ls in [("G1", 0.15, [1, 2]), ("G1_profile", 0.25, [1, 2])]:
        fd, fp = gf.fits_from_ledger(k_s, key=fitkey)
        spec = sc.make_spec(fd, fp)
        fine = jax.jit(lambda e: sc.synthesize_periodic(e, spec))(eps)
        for name in rs.FILTERS:
            for L in Ls:
                for dec in [False, True]:
                    d, p, _ = tl.two_level_periodic(eps, spec, fd, fp, pk, name, L, dec, fine=fine)
                    sd = shell_stats(d, rd, H, edges=edges)
                    sp = shell_stats_vec(p, rp, H, edges=edges)
                    row = dict(fit=fitkey, filter=name, F=2 ** L, deconv=dec,
                               delta=band_summary(sd, bands), psi=band_summary(sp, bands),
                               delta_shells=sd, psi_shells=sp)
                    worst_dP = max(row[f][b]["max_abs_dP"] for f in ["delta", "psi"] for b in bands)
                    worst_r = max(row[f][b]["max_1mr"] for f in ["delta", "psi"] for b in bands)
                    row.update(worst_dP=worst_dP, worst_1mr=worst_r,
                               G6_criteria=bool(worst_dP < 1e-3 and worst_r < 1e-4))
                    runs.append(row)
                    print(f"{fitkey:10s} {name:5s} F={2 ** L} deconv={dec!s:5s} worst |dP| "
                          f"{worst_dP:.1e} worst 1-r {worst_r:.1e} "
                          f"{'PASS' if row['G6_criteria'] else 'fail'}", flush=True)
    p6 = {n: min(r["worst_dP"] for r in runs if r["filter"] == n) for n in rs.FILTERS}
    record("G4", dict(
        prediction="P6: Haar fails at > 1e-2; Daub4 or coiflet-3 passes at < 1e-3",
        config=dict(RES=RES, h=H, coarse_operator="exact FFT stand-in (test only)"),
        passband=table, runs=runs, best_worst_dP_by_filter=p6,
        P6=dict(haar_fails=p6["haar"] > 1e-2, db4_or_coif3_passes=min(p6["db4"], p6["coif3"]) < 1e-3),
    ))


if __name__ == "__main__":
    main()
