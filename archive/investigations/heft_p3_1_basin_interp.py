"""Does initialization change the BASIN, or only the convergence DEPTH?

At `noise_frac=1e-1` the same model reaches `-lnP=687.2` from the Wiener-filter start and
`-lnP=922.0` from a fresh prior draw (`r[worst]=0.786933` vs `0.723557`). Those are compared across
two different endpoints, and the earlier barrier test was only ever run from the WF-derived one, so
the difference could be either:

  (a) two genuinely distinct optima  -> a SECOND, independent instance of multimodality, and the
      WF is a good initializer because it finds a better basin; or
  (b) one basin, entered at different depths -> the prior-draw run simply converged less far, and
      the -lnP gap says nothing about basin structure.

Discriminator: converge both, then interpolate the objective along the straight line BETWEEN THE
TWO CONVERGED POINTS. Monotone => one basin (b). A hump above both endpoints => distinct optima (a).

Also reports, for both endpoints, the statistic set that survives the Cauchy-Schwarz correction
(see PHASE_RESULTS.md): `cos(dphi)` and `med|dphi|` for PHASE, `<a>` and `sd(a)/<a>` for AMPLITUDE.
Shell-aggregated `r` is reported only for continuity with older numbers -- it conflates the two and
is bounded below 1 by shell width alone.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from hyppm.inference.heft_p3_1_map import (_FISHER_K_CENTERS, _FISHER_VALS_REF, NOISE_FRAC_REF, run_map_lbfgs,
                           rAcosdphi_by_kshell, summarize_r)
from heft_p3_1_phase_mechanism import FULL_BIAS, NOISE_FRAC
from heft_p3_1_r_decomposition import decompose, report
from heft_p3_1_barrier_test import build_wf_start


def main():
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print(f"=== basin vs depth at noise_frac={NOISE_FRAC:.0e} (n_iters={n_iters}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, FULL_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    nv = var_d * NOISE_FRAC + 1e-12
    ll = make_loglik(forward, d_target, nv)

    def U(x):
        return -(lpw(x) + ll(x2s(x)))

    vg = jax.value_and_grad(U)
    mass = build_mass_hat(_FISHER_K_CENTERS,
                          _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / nv, RES, BOXSIZE)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    starts = {
        "WF": build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target),
        "prior-draw": s2x(draw(onp.random.default_rng(5))),
    }
    ends = {}
    for nm, x0 in starts.items():
        print(f"\n--- converging from {nm} start ---", flush=True)
        x = run_map_lbfgs(U, vg, x0, mass, s_true, x2s, kmag, k_edges, n_iters, label=nm)
        _, g = vg(x)
        gn = float(jnp.sqrt(jnp.real(jnp.sum(jnp.conj(jnp.conj(g)) * jnp.conj(g)))))
        ends[nm] = x
        rows = decompose(x2s(x), s_true, kmag, k_edges)
        print(f"  [{nm}] -lnP={float(U(x)):.6e}   |grad|={gn:.4e}", flush=True)
        report(rows, f"{nm} optimum")

    xa, xb = ends["prior-draw"], ends["WF"]
    fa, fb = float(U(xa)), float(U(xb))
    print(f"\n=== interpolation: prior-draw optimum (f={fa:.6e}) -> WF optimum (f={fb:.6e}) ===",
          flush=True)
    ts = onp.linspace(0.0, 1.0, 21)
    vals = []
    for t in ts:
        v = float(U(xa + t * (xb - xa)))
        vals.append(v)
        print(f"{t:6.2f} {v:28.8e}", flush=True)
    vals = onp.asarray(vals)
    imax = int(onp.argmax(vals))
    hi = max(vals[0], vals[-1])
    print(f"\nmonotone? {bool(onp.all(onp.diff(vals) < 0) or onp.all(onp.diff(vals) > 0))}")
    print(f"max at t={ts[imax]:.2f}, f={vals[imax]:.6e}  (endpoints {vals[0]:.6e}, {vals[-1]:.6e})")
    if vals[imax] > hi * (1 + 1e-9):
        print(f">>> DISTINCT OPTIMA: ridge is {vals[imax]/hi:.4f}x the higher endpoint -- "
              f"initialization changes the BASIN, a second independent instance of multimodality.")
    else:
        print(">>> ONE BASIN: no ridge between them -- the -lnP gap is convergence DEPTH, not "
              "basin structure, and the multimodality claim rests only on the earlier plateau "
              "test.")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
