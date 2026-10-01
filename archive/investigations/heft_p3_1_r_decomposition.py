"""Is the `r[worst] ~ 0.79` signature a PHASE error at all, or an artifact of shell aggregation?

The null control in `heft_p3_1_phase_mechanism.py` (arm C: no quadratic bias, no advection -- a
model that is EXACTLY linear and k-diagonal in `delta_L`, so its MAP is a per-mode REAL rescaling
of `s_true` and cannot contain any phase error by construction) nonetheless converged to
`r[worst]=0.7905`, essentially the full model's `0.787`. That falsifies the "nonlinearity
rearranges phase" reading and points at the statistic instead.

The arithmetic: with `s_MAP(k) = c(k) s_true(k)`, `c` real and positive,

    r_shell = sum(c*w) / sqrt(sum(c^2*w) * sum(w)),     w(k) = |s_true(k)|^2

which by Cauchy-Schwarz is `<= 1` with equality **iff `c(k)` is CONSTANT across the shell**. The
Wiener factor `c = F/(1+F)` varies strongly WITHIN a broad log-spaced shell because
`F ~ R(k)^2 P_lin(k)/noise_var` and `P_lin` spans orders of magnitude. So `r_shell < 1` is EXPECTED
for a perfectly phase-preserving estimator, and the deficit measures within-shell AMPLITUDE
DISPERSION, not phase disagreement.

This script decomposes `r` to separate the two, per shell, writing
`a(k) = |s_MAP|/|s_true|`, `phi(k) = arg(s_MAP) - arg(s_true)`, `w(k) = |s_true|^2`:

    r        = sum(w a cos(phi)) / sqrt(sum(w a^2) * sum(w))     <- what is reported everywhere
    r_amp    = sum(w a)          / sqrt(sum(w a^2) * sum(w))     <- SAME a(k), phases forced to 0
    cosdphi  = sum(|s_M||s_T| cos(phi)) / sum(|s_M||s_T|)        <- pure phase agreement

If `r ~ r_amp`, the phases contribute nothing and the whole deficit is amplitude dispersion.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, LAM, WORDER, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from hyppm.inference.heft_p3_1_map import (_FISHER_K_CENTERS, _FISHER_VALS_REF, NOISE_FRAC_REF, run_map_lbfgs,
                           rAcosdphi_by_kshell, summarize_r)
from heft_p3_1_phase_mechanism import (FULL_BIAS, NOQUAD_BIAS, make_forward_unadvected, NOISE_FRAC)


def decompose(s_map, s_true, kmag, k_edges):
    kn = onp.asarray(kmag)
    sm, st = onp.asarray(s_map), onp.asarray(s_true)
    rows = []
    for i in range(len(k_edges) - 1):
        m = (kn >= k_edges[i]) & (kn < k_edges[i + 1])
        if m.sum() == 0:
            continue
        a_m, a_t = onp.abs(sm[m]), onp.abs(st[m])
        good = a_t > 0
        a_m, a_t = a_m[good], a_t[good]
        phi = onp.angle(sm[m][good]) - onp.angle(st[m][good])
        a = a_m / a_t
        w = a_t ** 2
        r = onp.sum(w * a * onp.cos(phi)) / onp.sqrt(onp.sum(w * a ** 2) * onp.sum(w))
        r_amp = onp.sum(w * a) / onp.sqrt(onp.sum(w * a ** 2) * onp.sum(w))
        cosd = onp.sum(a_m * a_t * onp.cos(phi)) / onp.sum(a_m * a_t)
        # within-shell dispersion of the amplitude ratio, weighted by |s_true|^2
        abar = onp.sum(w * a) / onp.sum(w)
        a2bar = onp.sum(w * a ** 2) / onp.sum(w)
        disp = onp.sqrt(max(a2bar - abar ** 2, 0.0)) / abar if abar > 0 else onp.nan
        medphi = onp.median(onp.abs((phi + onp.pi) % (2 * onp.pi) - onp.pi))
        rows.append((k_edges[i], k_edges[i + 1], int(good.sum()), r, r_amp, cosd, abar, disp,
                     medphi))
    return rows


def report(rows, label):
    print(f"\n--- {label} ---", flush=True)
    print(f"{'k_lo':>8} {'k_hi':>8} {'modes':>6} {'r':>9} {'r_amp':>9} {'cos(dphi)':>10} "
          f"{'<a>':>9} {'sd(a)/<a>':>10} {'med|dphi|':>10}", flush=True)
    for (lo, hi, n, r, ra, cd, ab, disp, mp) in rows:
        print(f"{lo:8.4f} {hi:8.4f} {n:6d} {r:9.6f} {ra:9.6f} {cd:10.6f} {ab:9.6f} "
              f"{disp:10.4f} {mp:10.4f}", flush=True)


def run(label, forward, s2x, x2s, lpw, draw, s_true, kmag, k_edges, n_iters):
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    nv = var_d * NOISE_FRAC + 1e-12
    ll = make_loglik(forward, d_target, nv)

    def U(x):
        return -(lpw(x) + ll(x2s(x)))

    vg = jax.value_and_grad(U)
    mass = build_mass_hat(_FISHER_K_CENTERS,
                          _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / nv, RES, BOXSIZE)
    x0 = s2x(draw(onp.random.default_rng(5)))
    x = run_map_lbfgs(U, vg, x0, mass, s_true, x2s, kmag, k_edges, n_iters, label=label)
    rows = decompose(x2s(x), s_true, kmag, k_edges)
    report(rows, label)
    return rows


def main():
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    print(f"=== r decomposition at noise_frac={NOISE_FRAC:.0e} (phase vs amplitude dispersion) ===",
          flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    rows_C = run("C (linear, k-diagonal null control)", make_forward_unadvected(q_grid, NOQUAD_BIAS),
                 s2x, x2s, lpw, draw, s_true, kmag, k_edges, n_iters)
    rows_A = run("A (full bias + advection)",
                 make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, FULL_BIAS),
                 s2x, x2s, lpw, draw, s_true, kmag, k_edges, n_iters)

    print("\n================ VERDICT ================", flush=True)
    for nm, rows in [("C (linear null)", rows_C), ("A (full)", rows_A)]:
        r = onp.array([x[3] for x in rows]); ra = onp.array([x[4] for x in rows])
        cd = onp.array([x[5] for x in rows])
        print(f"{nm:>18}:  worst r={r.min():.6f}   worst r_amp={ra.min():.6f}   "
              f"worst cos(dphi)={cd.min():.6f}   max |r-r_amp|={onp.abs(r-ra).max():.2e}",
              flush=True)
    print("\nIf r ~ r_amp and cos(dphi) ~ 1, the r deficit is WITHIN-SHELL AMPLITUDE DISPERSION of "
          "the Wiener factor, NOT phase error -- and 'r[worst]' is then the wrong statistic to "
          "have been reading as phase agreement.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
