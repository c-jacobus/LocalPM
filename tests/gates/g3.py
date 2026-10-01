"""Gate G3 -- buffer (FFT_FREE_IC_LPT.md sec 4/G3). Tests P4 (a 4 sigma_max buffer gives < 1e-3
core error) and P5 (a buffer below 3 sigma_max gives a spurious LOW-k EXCESS and breaks translation
invariance).

Periodic box RES^3 at h = 1.953, tiled by NC^3 chunks. Each chunk sees white noise on its core
plus a buffer of b cells and nothing beyond; the assembled cores are compared with the untruncated
periodic synthesis of the same noise. b = f sigma_max / h for f in {2, 3, 4, 5, 6}. Two ways a chunk
can treat the missing exterior:
  * "zero-fill": full-length stencils, noise beyond the buffer = 0. Position dependent (a core cell
    deep inside sees more of its kernel than one at the face) -- the A2-type failure.
  * "cut": every 1D stencil cut to |j| <= b (not renormalised). Translation invariant by
    construction: the chunked result IS a global operator.
Translation invariance is measured directly (the doc's G7 test, run here for each b): the same
noise, decomposition shifted by half a chunk on every axis, difference of the two assemblies.

    CUDA_VISIBLE_DEVICES=0 python tests/gates/g3.py [RES] [NC]
"""
import os
import sys

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, sepconv as sc  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402
from hyppm.ic.metrics import shell_stats, shell_stats_vec  # noqa: E402

RES = int(sys.argv[1]) if len(sys.argv) > 1 else 256
NC = int(sys.argv[2]) if len(sys.argv) > 2 else 2
FIELDS = ("delta", "psi")


def chunk_assemble(eps, spec, b, mode, shift=0):
    """Assemble all NC^3 chunk cores (decomposition offset by `shift` cells on every axis)."""
    n = eps.shape[0]
    c = n // NC
    J = spec.halo
    op = sc.truncated(spec, b) if mode == "cut" else spec
    halo = b if mode == "cut" else max(b, J)
    f = jax.jit(lambda e: sc.synthesize_fine(e, op, halo, FIELDS))
    out_d = onp.zeros((n,) * 3)
    out_p = onp.zeros((3,) + (n,) * 3)
    epad = onp.pad(onp.asarray(eps), J, mode="wrap")          # global wrap, index offset J
    for i in range(NC):
        for j in range(NC):
            for k in range(NC):
                lo = [shift + a * c for a in (i, j, k)]
                idx = [onp.arange(l - b, l + c + b) % n + J for l in lo]
                e = epad[onp.ix_(*idx)]
                if halo > b:
                    e = onp.pad(e, halo - b)                   # zero exterior out to the stencil reach
                r = f(jnp.asarray(e))
                dst = onp.ix_(*[onp.arange(l, l + c) % n for l in lo])
                out_d[dst] = onp.asarray(r["delta"])
                for a in range(3):
                    out_p[a][dst] = onp.asarray(r["psi"][a])
    return out_d, out_p


def main():
    fd, fp = gf.fits_from_ledger(0.15)
    spec = sc.make_spec(fd, fp)
    h = spec.h
    smax = max(spec.sigmas)
    eps = jax.random.normal(jax.random.PRNGKey(3), (RES,) * 3, jnp.float64)
    ref = jax.jit(lambda e: sc.synthesize_periodic(e, spec, FIELDS))(eps)
    ref_d, ref_p = onp.asarray(ref["delta"]), onp.asarray(ref["psi"])
    rows = []
    for fmul in [2, 3, 4, 5, 6]:
        b = int(round(fmul * smax / h))
        for mode in ["zero", "cut"]:
            d, p = chunk_assemble(eps, spec, b, mode)
            d2, p2 = chunk_assemble(eps, spec, b, mode, shift=RES // NC // 2)
            row = dict(f=fmul, b_cells=b, b_mpc=b * h, mode=mode,
                       core_err_delta=float(onp.sqrt(onp.mean((d - ref_d) ** 2) / onp.mean(ref_d ** 2))),
                       core_err_psi=float(onp.sqrt(onp.mean((p - ref_p) ** 2) / onp.mean(ref_p ** 2))),
                       shift_diff_delta=float(onp.sqrt(onp.mean((d - d2) ** 2) / onp.mean(ref_d ** 2))),
                       shift_diff_psi=float(onp.sqrt(onp.mean((p - p2) ** 2) / onp.mean(ref_p ** 2))))
            st = shell_stats(d, ref_d, h, nbins=8)
            row["delta_shells"] = st
            row["delta_lowk_P_ratio"] = st["P_ratio"][0]
            row["delta_max_1mr"] = float(max(st["one_minus_r"]))
            std = shell_stats(d - d2, ref_d, h, nbins=8)
            row["shiftdiff_P_over_Pref"] = std["P_a_over_P_b"]
            sp = shell_stats_vec(p, ref_p, h, nbins=8)
            spd = shell_stats_vec(p - p2, ref_p, h, nbins=8)
            row["psi_shells"] = sp
            row["psi_lowk_P_ratio"] = sp["P_ratio"][0]
            row["psi_max_1mr"] = float(max(sp["one_minus_r"]))
            row["psi_shiftdiff_P_over_Pref"] = spd["P_a_over_P_b"]
            rows.append(row)
            print(f"f={fmul} b={b:2d} ({b * h:5.1f} Mpc/h) {mode:4s}: core err delta {row['core_err_delta']:.2e}"
                  f" psi {row['core_err_psi']:.2e} | lowest-k P ratio {row['delta_lowk_P_ratio']:.5f}"
                  f" max(1-r) {row['delta_max_1mr']:.1e} | shift diff {row['shift_diff_delta']:.1e}"
                  f" lowest-k shift-diff power/P {std['P_a_over_P_b'][0]:.1e}", flush=True)
            print(f"      psi: P ratio by shell " + " ".join(f"{v:.5f}" for v in sp["P_ratio"]) +
                  f" | max(1-r) {row['psi_max_1mr']:.1e} | shift diff {row['shift_diff_psi']:.1e},"
                  f" its power/P by shell " + " ".join(f"{v:.0e}" for v in spd["P_a_over_P_b"]),
                  flush=True)
    p4 = [r for r in rows if r["f"] == 4]
    record("G3", dict(
        prediction=dict(P4="4 sigma_max buffer -> core error < 1e-3",
                        P5="buffer < 3 sigma_max -> spurious LOW-k EXCESS, broken translation invariance"),
        config=dict(RES=RES, NC=NC, h=h, sigma_max=smax, kernel_halo_cells=spec.halo),
        rows=rows,
        P4_pass={r["mode"]: max(r["core_err_delta"], r["core_err_psi"]) < 1e-3 for r in p4},
    ))


if __name__ == "__main__":
    main()
