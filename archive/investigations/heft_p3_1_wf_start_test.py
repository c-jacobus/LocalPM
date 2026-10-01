"""Is the Wiener filter inside the basin of attraction, and does fixing its AMPLITUDE put it there?

The basin radius at RES=64 is between `0.1` and `0.3` in whitened perturbation units. Measured on
that same scale, the Wiener filter sits at `0.9835` -- essentially identical to ZERO (`0.9858`) and
not far from a cold prior draw (`1.3949`). Read naively that says the WF is hopeless as an
initializer.

**But that reading is wrong, because the whitened L2 distance is AMPLITUDE-DOMINATED.** The WF
shrinks hard (`<a> = 0.58, 0.72, 0.44, 0.10, 0.0075` by shell), so `|x_WF - x_true| ~ |x_true|`
almost regardless of how good its PHASES are -- and its phases are genuinely informative at low `k`
(`cos(dphi) = 0.79, 0.95, 0.73`). The perturbation ladder, by contrast, adds noise while leaving
amplitude roughly correct. So the two live in different directions of parameter space and the L2
radius cannot rank them.

Three arms, all optimized identically, compared against the TRUTH-START endpoint
(`r = 1.000, 1.000, 0.996, 0.926, 0.577` at RES=64):

  WF        -- the Wiener filter as-is.
  WF-AMP    -- the WF with each SHELL's amplitude rescaled to match the truth's (`<a> -> 1`),
               PHASES UNTOUCHED. This is free (one pass over the shells, no new information) and
               isolates whether the WF's problem is its phases or merely its shrinkage. If WF-AMP
               lands in the basin and WF does not, the fix to the initializer is a rescale, not a
               better estimator.
  COLD      -- a fresh prior draw, for reference.

Note WF-AMP uses the TRUE shell amplitudes, so it is a DIAGNOSTIC, not a deployable initializer --
it answers "is phase the blocker?" A deployable version would rescale to the prior's expected
amplitude instead, which is available without the truth.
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
from hyppm.inference.heft_p3_1_map import build_mass_for_config, run_map_lbfgs, assert_descent_direction
from heft_p3_1_r_decomposition import decompose, report
from heft_p3_1_barrier_test import build_wf_start
from heft_p3_1_wf_distance import equiv_pert

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}


def amplitude_match(x, x_true, kmag, k_edges):
    """Rescale each shell of `x` so its RMS amplitude matches `x_true`'s. Phases untouched."""
    xn = onp.asarray(x).copy()
    xt = onp.asarray(x_true)
    for i in range(len(k_edges) - 1):
        m = (kmag >= k_edges[i]) & (kmag < k_edges[i + 1])
        if m.sum() == 0:
            continue
        a = onp.sqrt(onp.sum(onp.abs(xn[m]) ** 2))
        b = onp.sqrt(onp.sum(onp.abs(xt[m]) ** 2))
        if a > 0:
            xn[m] *= (b / a)
    return jnp.asarray(xn)


def main():
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-1
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    which = sys.argv[3] if len(sys.argv) > 3 else "WF,WFAMP"

    print(f"=== WF-start test: RES={RES}, BOXSIZE={BOXSIZE}, noise_frac={noise_frac:.1e}, "
          f"n_iters={n_iters} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = jax.lax.stop_gradient(forward(s_true))
    nv = float(jnp.var(d_target)) * noise_frac + 1e-12
    ll = make_loglik(forward, d_target, nv)

    def loglik_x(x):
        return ll(x2s(x))

    def U(x):
        return -(lpw(x) + loglik_x(x))

    vg = jax.value_and_grad(U)
    x_true = s2x(s_true)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / (BOXSIZE / RES)
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    print("\n--- measuring preconditioner Fisher at this config ---", flush=True)
    mass = build_mass_for_config(loglik_x, x_true, kmag, k_edges, RES, BOXSIZE)

    x_wf = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)
    starts = {
        "WF": x_wf,
        "WFAMP": amplitude_match(x_wf, x_true, kmag, k_edges),
        "COLD": s2x(draw(onp.random.default_rng(5))),
    }

    for nm in which.split(","):
        x0 = starts[nm]
        print(f"\n===== START {nm} =====", flush=True)
        print(f"  equivalent pert = {equiv_pert(x0, x_true):.4f}   -lnP = {float(U(x0)):.6e}",
              flush=True)
        report(decompose(x2s(x0), s_true, kmag, k_edges), f"{nm} START")
        _, g0 = vg(x0)
        assert_descent_direction(U, x0, g0, mass, label=f", {nm}")
        t0 = time.time()
        x = run_map_lbfgs(U, vg, x0, mass, s_true, x2s, kmag, k_edges, n_iters, label=nm)
        print(f"  ({time.time()-t0:.0f}s)   final -lnP = {float(U(x)):.6e}", flush=True)
        report(decompose(x2s(x), s_true, kmag, k_edges), f"{nm} FINAL")
        print(f"  compare TRUTH-START endpoint at RES=64: -lnP=1.992e4, "
              f"r = 1.000, 1.000, 0.996, 0.926, 0.577", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
