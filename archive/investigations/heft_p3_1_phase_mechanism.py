"""What actually produces the phase attractor at the loose-noise mode?

PHASE_RESULTS.md attributes the `r[worst]=0.787` of the `noise_frac=1e-1` optimum to "the forward
model's nonlinearity rearranges phase when amplitude is suppressed." That claim deserves a direct
test, because THIS TEST BOX IS NEARLY LINEAR: `RES=16`, `BOXSIZE=200` gives `dx=12.5 Mpc/h` and
`k_Nyq=0.2516 h/Mpc`, so the whole 5-shell band sits at or below the onset of nonlinearity, and the
RMS displacement (~5.8 Mpc/h) is well under half a cell -- advection is nearly a no-op and the
quadratic operators are perturbative rather than dominant. In that regime one would naively expect
a nearly pure amplitude shrinkage, i.e. `r ~ 1`. Getting `0.787` needs explaining.

Three arms, all self-consistent (the mock is regenerated with the SAME bias the model uses, so this
tests MECHANISM, not model misspecification):

  A  FULL      -- `{O_1:1.0, O_delta:0.8, O_delta2:0.3, O_s2:0.2, O_lap:0.1}` (the standard config)
  B  NO-QUAD   -- `b_delta2 = b_s2 = 0`. The composite is then linear in `delta_L` APART FROM
                  advection. If the quadratic operators are the mechanism, `r` should jump toward 1.
  C  NO-QUAD + NO-ADVECTION (null control) -- same bias as B, but operators deposited at the
                  UNDISPLACED Lagrangian grid (`psi = 0`). The composite is then EXACTLY linear and
                  k-diagonal in `delta_L`, so for a Gaussian prior the MAP is a per-mode real
                  rescaling of `s_true` and `r = 1` EXACTLY. **This arm is a test of the test**: if
                  C does not return `r ~ 1`, the reasoning (or the code) is wrong and arms A/B
                  cannot be interpreted.

Reported per arm: `r` and `A` per k-shell at the converged `noise_frac=1e-1` optimum.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import (RES, BOXSIZE, LAM, WORDER, build_q_grid, make_forward, make_loglik)
from hyppm.inference.heft_operators_jax import build_operators_jax, advect_operators_jax, OPERATOR_NAMES
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from hyppm.inference.heft_p3_1_map import (build_mass_for_config, _FISHER_K_CENTERS, _FISHER_VALS_REF,
                           NOISE_FRAC_REF,
                           rAcosdphi_by_kshell, run_map_lbfgs, summarize_r)

NOISE_FRAC = 1e-1
FULL_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}
NOQUAD_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.0, "O_s2": 0.0, "O_lap": 0.1}


def make_forward_unadvected(q_grid, bias_vec):
    """Arm C: deposit the operators at the UNDISPLACED Lagrangian grid (psi=0). No dynamics at all,
    so the composite is exactly linear and k-diagonal in `delta_L`."""
    res, boxsize = RES, BOXSIZE

    def forward(s_hat):
        delta_L = jnp.fft.irfftn(s_hat, s=(res, res, res))
        ops = build_operators_jax(delta_L, boxsize, LAM)
        psi_zero = jnp.zeros((res, res, res, 3), dtype=delta_L.dtype)
        dep = advect_operators_jax(ops, psi_zero, q_grid, boxsize, res, worder=WORDER)
        return sum(bias_vec[n] * dep[n] for n in OPERATOR_NAMES)

    return forward


def run_arm(label, forward, s2x, x2s, log_prior_whitened, draw, s_true, kmag, k_edges,
            n_iters=120):
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    nv = var_d * NOISE_FRAC + 1e-12
    ll = make_loglik(forward, d_target, nv)

    def U(x):
        return -(log_prior_whitened(x) + ll(x2s(x)))

    vg = jax.value_and_grad(U)
    # Measure the Fisher AT THIS CONFIG rather than rescaling the RES=16/BOXSIZE=200 table, which
    # is meaningless at any other resolution.
    def loglik_x(x):
        return ll(x2s(x))
    print(f"  measuring preconditioner Fisher at this config...", flush=True)
    mass = build_mass_for_config(loglik_x, s2x(s_true), kmag, k_edges, RES, BOXSIZE)
    # start from a fresh prior draw: at loose noise the mode is a strong attractor (two entry
    # points 4 decades apart in starting noise agreed to 6 decimals), so the start should not
    # matter -- and using a neutral one avoids importing the WF's own phases into the answer.
    x0 = s2x(draw(onp.random.default_rng(5)))
    print(f"\n===== ARM {label} =====", flush=True)
    t0 = time.time()
    x = run_map_lbfgs(U, vg, x0, mass, s_true, x2s, kmag, k_edges, n_iters, label=label)
    tbl = rAcosdphi_by_kshell(x2s(x), s_true, kmag, k_edges)
    ru, rm, rw = summarize_r(tbl)
    print(f"  [{label}] -lnP={float(U(x)):.6e}  r[unw]={ru:.6f} r[modew]={rm:.6f} "
          f"r[worst]={rw:.6f}   ({time.time()-t0:.0f}s)", flush=True)
    print(f"  {'k_lo':>8} {'k_hi':>8} {'modes':>6} {'r(k)':>11} {'A(k)':>11}", flush=True)
    for (lo, hi, n, r, A, c) in tbl:
        print(f"  {lo:8.4f} {hi:8.4f} {n:6d} {r:11.6f} {A:11.6f}", flush=True)
    return ru, rm, rw


def main():
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    print(f"=== Phase-mechanism decomposition at noise_frac={NOISE_FRAC:.0e} "
          f"(RES={RES}, BOXSIZE={BOXSIZE}, dx={BOXSIZE/RES:.3f} Mpc/h, "
          f"k_Nyq={onp.pi*RES/BOXSIZE:.4f} h/Mpc) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    s2x, x2s, log_prior_whitened, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    # report the displacement scale that motivated this test, measured not assumed
    fwd_full = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, FULL_BIAS)
    from hyppm.inference.heft_diff_forward import N_BULLFROG_STEPS, CS
    from hyppm import hyperbolic
    from hyppm.run_no_split_jitted import run_no_split_jitted
    from hyppm.ic.local_2lpt import fft_2lpt
    delta_L = jnp.fft.irfftn(s_true, s=(RES, RES, RES))
    psi1, _ = fft_2lpt(delta_L, BOXSIZE)
    tau = float(hyperbolic.critical_damping(CS, 2 * (2 * onp.pi / BOXSIZE)))
    out = run_no_split_jitted(cosmo, q_grid.reshape(-1, 3), psi1.reshape(-1, 3), 0.0, BOXSIZE, RES,
                              hc.A_INI, hc.A_END, N_BULLFROG_STEPS, cs=CS, tau=tau, dtype_num=64,
                              worder=WORDER, check_momentum=False)
    disp = onp.asarray(out["pos"] - q_grid.reshape(-1, 3))
    disp = disp - BOXSIZE * onp.round(disp / BOXSIZE)
    print(f"RMS displacement = {float(onp.sqrt((disp**2).sum(axis=1).mean())):.3f} Mpc/h  "
          f"vs cell {BOXSIZE/RES:.3f} Mpc/h  -> {float(onp.sqrt((disp**2).sum(axis=1).mean()))/(BOXSIZE/RES):.3f} cells",
          flush=True)

    # arms are selectable so they can run in PARALLEL on separate GPUs -- at RES=128 each is ~1h
    which = sys.argv[2] if len(sys.argv) > 2 else "CBA"
    builders = {
        "C": ("C: NO-QUAD + NO-ADVECTION (null control, must give r~1)",
              lambda: make_forward_unadvected(q_grid, NOQUAD_BIAS)),
        "B": ("B: NO-QUAD (b_delta2=b_s2=0), full advection",
              lambda: make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, NOQUAD_BIAS)),
        "A": ("A: FULL bias (standard config)", lambda: fwd_full),
    }
    res = {}
    for tag in which:
        label, mk = builders[tag]
        res[tag] = run_arm(label, mk(), s2x, x2s, log_prior_whitened, draw, s_true, kmag, k_edges,
                           n_iters)

    print("\n================ SUMMARY ================", flush=True)
    print(f"{'arm':>34} {'r[unw]':>10} {'r[modew]':>10} {'r[worst]':>10}", flush=True)
    for k in which:
        ru, rm, rw = res[k]
        print(f"{k:>34} {ru:10.6f} {rm:10.6f} {rw:10.6f}", flush=True)
    print("\nInterpretation: C must be ~1 (test of the test). If B ~ 1 and A ~ 0.79, the QUADRATIC "
          "bias operators are the mechanism. If B ~ 0.79 too, ADVECTION is. If C is not ~1, the "
          "reasoning or the code is wrong and A/B cannot be read.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
