"""Is the WF->MAP plateau separated from the truth by a BARRIER, or is it a convergence artifact?

This is the test that settled the P3.1 plateau question (see PHASE_RESULTS.md), promoted out of
scratch because it produced the most consequential result in the track.

Interpolates the objective along the straight line between a chosen START POINT and the truth.
A monotone-decreasing path means no ridge between them; a hump means they are separated.

`mode` selects the start point, and the distinction is the whole methodological point:
  `start`   -- the Wiener-filter warm start itself. This is the version that answers the WRONG
               question, kept because it is the natural first thing to run and it looks decisive:
               it is monotone decreasing, which invites the conclusion "no barrier, so the plateau
               must be a convergence problem."
  `plateau` -- the point L-BFGS actually converges to from the WF start. THIS is the one that
               settles it, because the plateau is not the start (at noise_frac=1e-4: start
               `~2.99e6`, plateau `~2.95e3`, truth `~2.06e3`).

`noise_frac` matters too: the annealing data show the basin is committed in the FIRST, LOOSEST
stage, so the barrier's presence at LOOSE noise (where the choice is made) is a different and more
mechanistically informative question than at the tight noise where the optimizer ends up.
"""
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from hyppm.inference.heft_p3_1_map import (TRUE_BIAS, _FISHER_K_CENTERS, _FISHER_VALS_REF, NOISE_FRAC_REF,
                           rAcosdphi_by_kshell, run_map_lbfgs, summarize_r, _ip)
from hyppm.inference.heft_p3_1_wf_warmstart import calibrate_response, shell_to_grid


def build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target):
    T_shell, N_shell = calibrate_response(forward, draw, onp.random.default_rng(777),
                                          kmag, k_edges_cal)
    p_lin, _, _ = build_p_lin_grid(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    norm = RES ** 6 / BOXSIZE ** 3
    S_grid = onp.where(onp.isfinite(onp.asarray(p_lin) * norm), onp.asarray(p_lin) * norm, 0.0)
    T_grid = shell_to_grid(T_shell, kmag, k_edges_cal)
    N_grid = shell_to_grid(N_shell, kmag, k_edges_cal)
    d_hat = onp.asarray(jnp.fft.rfftn(d_target))
    den = T_grid ** 2 * S_grid + N_grid
    kern = onp.where(den > 0, T_grid * S_grid / onp.where(den > 0, den, 1.0), 0.0)
    return s2x(jnp.asarray(kern * d_hat))


def main():
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4
    mode = sys.argv[2] if len(sys.argv) > 2 else "plateau"
    n_to_plateau = int(sys.argv[3]) if len(sys.argv) > 3 else 200

    print(f"=== P3.1 barrier test (noise_frac={noise_frac:.1e}, start={mode}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, log_prior_whitened, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    rng = onp.random.default_rng(0)
    s_true = draw(rng)
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    nv = var_d * noise_frac + 1e-12
    ll = make_loglik(forward, d_target, nv)

    def nlp(x):
        return -(log_prior_whitened(x) + ll(x2s(x)))

    vg = jax.value_and_grad(nlp)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    x_wf = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)
    x_true = s2x(s_true)

    if mode == "plateau":
        mass = build_mass_hat(_FISHER_K_CENTERS,
                              _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / nv,
                              RES, BOXSIZE)
        print(f"--- L-BFGS from the WF start to the plateau ({n_to_plateau} iters) ---", flush=True)
        x0 = run_map_lbfgs(nlp, vg, x_wf, mass, s_true, x2s, kmag, k_edges, n_to_plateau,
                           label="plateau")
    else:
        x0 = x_wf

    f0, f1 = float(nlp(x0)), float(nlp(x_true))
    _, g0 = vg(x0)
    G = jnp.conj(g0)
    dirn = x_true - x0
    ndir = float(jnp.sqrt(_ip(dirn, dirn)))
    print(f"\nf(start point)={f0:.6e}   f(truth)={f1:.6e}   |grad(start point)|="
          f"{float(jnp.sqrt(_ip(G, G))):.4e}", flush=True)
    print(f"directional derivative along (x_true - x_start), normalized: "
          f"{_ip(G, dirn)/ndir:+.6e}   (negative => truth direction is locally downhill)",
          flush=True)

    print(f"\n{'t':>6} {'f(x_start + t*(x_true-x_start))':>34}", flush=True)
    ts = onp.linspace(0.0, 1.0, 21)
    vals = []
    for t in ts:
        v = float(nlp(x0 + t * dirn))
        vals.append(v)
        print(f"{t:6.2f} {v:34.8e}", flush=True)
    vals = onp.asarray(vals)
    imax = int(onp.argmax(vals))
    print(f"\nmonotone decreasing? {bool(onp.all(onp.diff(vals) < 0))}")
    print(f"max along path at t={ts[imax]:.2f}, f={vals[imax]:.6e}  "
          f"(endpoints {vals[0]:.6e}, {vals[-1]:.6e})")
    if vals[imax] > max(vals[0], vals[-1]) * (1 + 1e-9):
        print(f">>> BARRIER: ridge is {vals[imax]/vals[0]:.3f}x the start point and "
              f"{vals[imax]/vals[-1]:.3f}x the truth -- distinct optima along this path.")
    else:
        print(">>> NO BARRIER along this straight path.")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
