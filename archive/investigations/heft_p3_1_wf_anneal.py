"""WF -> MAP with a sqrt(kappa)-SCALED annealing budget, then a Newton-CG endgame.

Two things this fixes about the earlier flat-budget anneal (which plateaued at r~0.966, worse than
just running L-BFGS at the target noise):

1. **Budget schedule.** The condition number is set by the DECLARED NOISE: `kappa ~ S(k)/noise_var`,
   so `kappa ~ 1e6` at `noise_frac=1e-4` and `~1e8` at `1e-6`. A CG/quasi-Newton method needs
   iterations ~ `sqrt(kappa)`, so the budget must grow by `sqrt(10) ~ 3.16x` PER DECADE of noise
   reduction -- NOT a flat 60 per stage (which is far below `sqrt(kappa)` at the tight end, which is
   exactly why the flat version plateaued). Note this is `3.16x`/decade, not `10x`: `kappa` scales
   as `1/noise_var`, so `sqrt(kappa)` scales as `1/sqrt(noise_var)`. (`10x`/decade would be the
   scaling for plain gradient descent, whose rate goes as `kappa`, not `sqrt(kappa)`.)

2. **The endgame.** L-BFGS at `kappa=1e8` converges at `(sqrt(k)-1)/(sqrt(k)+1) = 1 - 2e-4` per
   iteration -- ~1e4 iterations per e-fold, which is why 300 iterations left the loss still falling.
   But at small declared noise the posterior is likelihood-dominated and the likelihood is a
   ZERO-RESIDUAL nonlinear least-squares problem, where Newton converges QUADRATICALLY and the
   iteration count is essentially kappa-INDEPENDENT. So the tight stages should be Newton-CG, not
   L-BFGS. The FD Hessian-vector product this needs was eps-scanned first and is accurate to
   `5e-12` (at truth) / `4e-10` (displaced) relative over a 1000x eps range -- not a limitation.

Everything else is unchanged from `heft_p3_1_wf_warmstart.py`: the start is the ATLAS Wiener filter
with a response calibrated on an INDEPENDENT prior draw, so no knowledge of the truth enters.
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
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from hyppm.inference.heft_p3_1_map import (TRUE_BIAS, _FISHER_K_CENTERS, _FISHER_VALS_REF, NOISE_FRAC_REF,
                           rAcosdphi_by_kshell, assert_descent_direction, run_map_lbfgs,
                           run_map_newton_cg, gate_table, summarize_r)
from hyppm.inference.heft_p3_1_wf_warmstart import calibrate_response, shell_to_grid


def summarize_A(tbl):
    A = onp.array([row[4] for row in tbl])
    n = onp.array([row[2] for row in tbl], float)
    return float(A.mean()), float((A * n).sum() / n.sum()), float(A.min())


def report(tbl, label):
    r_u, r_m, r_w = summarize_r(tbl)
    A_u, A_m, A_w = summarize_A(tbl)
    print(f"  [{label}]  r: unw={r_u:.6f} modew={r_m:.6f} worst={r_w:.6f}   "
          f"A: unw={A_u:.6f} modew={A_m:.6f} worst={A_w:.6f}", flush=True)


def main():
    target_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
    base_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n_newton = int(sys.argv[3]) if len(sys.argv) > 3 else 12

    print(f"=== WF -> MAP, sqrt(kappa)-scaled anneal + Newton-CG endgame "
          f"(target noise_frac={target_frac:.1e}, base_iters={base_iters}, "
          f"n_newton={n_newton}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, log_prior_whitened, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    rng = onp.random.default_rng(0)
    s_true = draw(rng)
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    # ---- Wiener-filter warm start (truth-free) ----
    print("\n--- calibrating T(k), N_eff(k) on independent draws (no truth used) ---", flush=True)
    T_shell, N_shell = calibrate_response(forward, draw, onp.random.default_rng(777),
                                          kmag, k_edges_cal)
    p_lin, _, _ = build_p_lin_grid(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    norm = RES ** 6 / BOXSIZE ** 3
    S_grid = onp.asarray(p_lin) * norm
    S_grid = onp.where(onp.isfinite(S_grid), S_grid, 0.0)
    T_grid = shell_to_grid(T_shell, kmag, k_edges_cal)
    N_grid = shell_to_grid(N_shell, kmag, k_edges_cal)
    d_hat = onp.asarray(jnp.fft.rfftn(d_target))
    den = T_grid ** 2 * S_grid + N_grid
    x = s2x(jnp.asarray(onp.where(den > 0, T_grid * S_grid / onp.where(den > 0, den, 1.0), 0.0)
                        * d_hat))
    report(rAcosdphi_by_kshell(x2s(x), s_true, kmag, k_edges), "Wiener filter start")

    # ---- annealing stages, budget ~ sqrt(kappa) ~ 1/sqrt(noise_frac) ----
    # The LOOSEST stage matters more than the budget. A barrier test (see PHASE_RESULTS.md) showed
    # the WF start commits to a wrong basin within the FIRST stage, and homotopy then tracks that
    # wrong mode all the way down. Starting looser is the principled fix: as `noise_frac -> inf`
    # the posterior tends to the PRIOR, which is unimodal with its mode at 0, so a continuation
    # begun there has no wrong mode available to commit to.
    loosest = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-1
    iter_cap = int(sys.argv[5]) if len(sys.argv) > 5 else 100000
    stages = []
    f = loosest
    while f > target_frac * 1.0001:
        stages.append(f)
        f /= 10.0
    stages.append(target_frac)
    t_start = time.time()
    for si, frac in enumerate(stages):
        nv = var_d * frac + 1e-12
        ll = make_loglik(forward, d_target, nv)

        def nlp(xx, _ll=ll):
            return -(log_prior_whitened(xx) + _ll(x2s(xx)))

        vg = jax.value_and_grad(nlp)
        mass = build_mass_hat(_FISHER_K_CENTERS,
                              _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / nv,
                              RES, BOXSIZE)
        is_last = (si == len(stages) - 1)
        # sqrt(kappa) scaling: kappa ~ 1/noise_frac, so budget ~ 1/sqrt(noise_frac),
        # normalized to `base_iters` at the loosest (1e-1) stage
        # sqrt(kappa) scaling normalized to the LOOSEST stage -- note this makes the schedule
        # sensitive to where the anneal starts: from 1e-1 to 1e-6 the last stage is ~250x the base,
        # but from 1e3 it would be ~3160x (~19k iterations, a day of wall clock). Capped, because
        # continuation only needs enough iterations per stage to TRACK the mode, not to converge
        # within it -- the basin is decided early (see PHASE_RESULTS.md), not by the last stage's
        # own budget.
        iters = int(min(round(base_iters * onp.sqrt(stages[0] / frac)), iter_cap))
        kappa = float(jnp.max(mass))
        if is_last:
            print(f"\n=== FINAL stage noise_frac={frac:.1e}  (kappa~{kappa:.2e}, "
                  f"sqrt(kappa)~{onp.sqrt(kappa):.1e})  -> NEWTON-CG, {n_newton} steps ===",
                  flush=True)
            _, g0 = vg(x)
            assert_descent_direction(nlp, x, g0, mass, label=f", stage {frac:.0e}")
            x = run_map_newton_cg(nlp, vg, x, mass, s_true, x2s, kmag, k_edges, n_newton,
                                  max_cg=25, label=f"ncg{frac:.0e}")
        else:
            print(f"\n=== anneal stage noise_frac={frac:.1e}  (kappa~{kappa:.2e}) -> L-BFGS, "
                  f"{iters} iters ===", flush=True)
            x = run_map_lbfgs(nlp, vg, x, mass, s_true, x2s, kmag, k_edges, iters,
                              label=f"anneal{frac:.0e}")
        tbl = rAcosdphi_by_kshell(x2s(x), s_true, kmag, k_edges)
        report(tbl, f"after stage {frac:.0e}")

    print(f"\ntotal wall time: {time.time()-t_start:.1f}s", flush=True)
    gate_table(x, x2s, s_true, kmag, k_edges, "FINAL (anneal + Newton-CG from WF)")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
