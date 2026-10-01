"""How far is the Wiener filter from the truth, in the SAME units as the basin radius?

The truth-perturbation ladder measures a basin of attraction in whitened units (`pert = 0.0` and
`0.1` converge to the same point; `0.3` does not). That radius is only useful as an initializer
target if candidate initializers can be placed on the same scale. This does that, with no
optimization at all:

    perturbation convention: `p = (N(0,1) + i N(0,1)) * pert`  =>  `E|p|^2 = 2*pert^2` per mode
    so an arbitrary start `x0` has EQUIVALENT pert  =  `|x0 - x_true| / sqrt(2*N_modes)`

Reference points on that scale:
    * a fresh PRIOR DRAW (the cold start) sits at `sqrt(2) ~ 1.414`, since two independent unit
      Gaussians differ by `E|dx|^2 = 4` per mode;
    * the measured basin radius is between `0.1` and `0.3`.

So the question this answers is quantitative and asked BEFORE building anything: how much better
than the Wiener filter would a 2LPT reconstruction have to be?
"""
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import TRUE_BIAS
from heft_p3_1_r_decomposition import decompose, report
from heft_p3_1_barrier_test import build_wf_start


def equiv_pert(x0, x_true):
    n = int(onp.prod(x_true.shape))
    return float(jnp.sqrt(jnp.sum(jnp.abs(x0 - x_true) ** 2))) / onp.sqrt(2 * n)


def main():
    print(f"=== Wiener-filter distance from truth, RES={RES}, BOXSIZE={BOXSIZE} "
          f"(dx={BOXSIZE/RES:.4f}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = jax.lax.stop_gradient(forward(s_true))
    x_true = s2x(s_true)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / (BOXSIZE / RES)
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    print("\n--- building the Wiener filter (response calibrated on an INDEPENDENT draw) ---",
          flush=True)
    x_wf = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)

    x_cold = s2x(draw(onp.random.default_rng(5)))
    x_zero = jnp.zeros_like(x_true)

    print(f"\n{'start':>22} {'|x0-x_true|':>14} {'equivalent pert':>17}", flush=True)
    for nm, x0 in [("truth (exact)", x_true), ("Wiener filter", x_wf),
                   ("zero (prior mode)", x_zero), ("cold prior draw", x_cold)]:
        d = float(jnp.sqrt(jnp.sum(jnp.abs(x0 - x_true) ** 2)))
        print(f"{nm:>22} {d:14.5e} {equiv_pert(x0, x_true):17.4f}", flush=True)

    print("\n(basin radius measured at RES=64: between 0.1 and 0.3; cold start ~ 1.414)",
          flush=True)
    report(decompose(x2s(x_wf), s_true, kmag, k_edges), "Wiener filter, per shell")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
