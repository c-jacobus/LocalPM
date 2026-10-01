"""Domain-expert critique, item 4 (corrected): does a per-step coarse-mesh solve, used ONLY as
an INITIAL GUESS for the fine relaxation (not an additive V-cycle correction, not a persistent
FAS shadow), let a SMALL fixed fine-pass budget reproduce the FULL CFL-required fine budget's own
result?

Prior session's test of this idea used the wrong mechanism (variant 2 was actually the already-
retired additive V-cycle correction, not "solve once as an initial guess") AND measured it against
an unconverged baseline (RES_PM=96, 50 passes, itself 39% wrong) -- so there was nothing correct to
compare against. This version:
  1. Restricts delta_actual (the fine source, from the REAL x_mid this step) to res_pm/FACTOR via
     `local_restrict` (the already-validated windowed-sinc FIR, no FFT).
  2. Solves the COARSE level via `field_subcycle` at its own CFL-required m_coarse (computed by
     `subcycle_counts` at dx_coarse=FACTOR*dx_fine -- exactly the mechanism that lets the FINE
     level itself reach elliptic equilibrium every step in the unmodified production driver),
     WARM-STARTED from the previous BullFrog step's own coarse phi/phi_prev (the same convention
     every other level in this project uses; only step 0 cold-starts at phi=phi_prev=0).
  3. Prolongates the converged coarse phi to the fine mesh as `phi_init`; sets `phi_prev=phi_init`
     (ZERO relaxation velocity -- deliberately NOT inherited from the previous fine state, since
     the coarse solve, not fine history, is what is being tested as the source of the initial
     guess).
  4. Relaxes the FINE mesh for only `k_fine` passes (10/20/40/80 swept), not the full CFL-required
     m_n[n].
  5. Compares the FINAL density field against the FULL-BUDGET reference (`run_no_split_lowmem_
     fp32safe`-equivalent, standard field_subcycle every step at its own full m_n[n], same real
     Quijote whole-box IC) -- NOT against outside ground truth. This isolates whether the coarse-
     predictor is a faithful approximation of the SAME elliptic solve (Gate-E3/E4-style), the
     right comparison for this specific question.

Uses float64 throughout (res_pm=512, MATCHED particle/mesh scaling -- comfortably float64-
tractable, unlike the mesh-only res_pm=768/1024 configs that hit memory walls elsewhere in this
project) so the comparison isn't confounded by float32's own noise floor.
"""
import gc
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm import driver as hyppm_driver
from hyppm import hyperbolic, forcesplit
from hyppm.attic.telescoped_long_channel import local_restrict, prolongate

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, power_and_cross, scatter_batched, kick_drift_batched,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RES_PM = RES_PARTICLE          # matched scaling, 512
FACTOR = 4
HALF_WIDTH = 8
DTYPE_NUM = 64


def load_ic():
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float64)
    grad_phi_ini = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float64)
    return q, grad_phi_ini


def build_cosmo():
    return (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                    precision="double").with_timetables().cosmo)


def run_full_budget(cosmo, q, grad_phi_ini, tau):
    """The reference: standard field_subcycle every step at its own full CFL-required m_n[n]."""
    dx = BOXSIZE_SUPER / RES_PM
    n_part_tot = q.shape[0]
    batch_size = n_part_tot // 8   # float64 needs batching even at matched res_pm=RES_PARTICLE
    schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=DTYPE_NUM)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    x = q + D_i * grad_phi_ini
    pi = grad_phi_ini

    delta0 = scatter_batched(x, n_part_tot, RES_PM, BOXSIZE_SUPER, DTYPE_NUM, 2, batch_size)
    phi = hyppm_driver.fft_poisson_solve(delta0, BOXSIZE_SUPER)
    phi_prev = phi

    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        delta_actual = scatter_batched(x_mid, n_part_tot, RES_PM, BOXSIZE_SUPER, DTYPE_NUM, 2,
                                       batch_size)
        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    CS, tau, m_n[n])
        x1, pi1, _ = kick_drift_batched(phi, x_mid, pi, dx, BOXSIZE_SUPER, RES_PM, DTYPE_NUM, 2,
                                        batch_size, alpha_n, beta_n, ddrift2_n,
                                        compute_momentum_stats=False)
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        print(f"    [full-budget] step {n+1}/{N_P} m_n={m_n[n]}", flush=True)
    return onp.asarray(x), m_n


def run_coarse_predictor(cosmo, q, grad_phi_ini, tau, k_fine):
    """Per-step: coarse solve to convergence -> prolongate as fine INITIAL GUESS (phi_prev reset
    to phi_init, zero velocity) -> k_fine fine passes only."""
    dx = BOXSIZE_SUPER / RES_PM
    dx_coarse = FACTOR * dx
    res_coarse = RES_PM // FACTOR
    n_part_tot = q.shape[0]
    batch_size = n_part_tot // 8
    schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=DTYPE_NUM)
    _, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    m_coarse_n, _ = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx_coarse, CS,
                                                 safety=0.9)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    x = q + D_i * grad_phi_ini
    pi = grad_phi_ini

    fine_shape = (RES_PM, RES_PM, RES_PM)
    phi_coarse = jnp.zeros((res_coarse,) * 3, dtype=jnp.float64)
    phi_prev_coarse = phi_coarse

    total_coarse_passes = 0
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        delta_actual = scatter_batched(x_mid, n_part_tot, RES_PM, BOXSIZE_SUPER, DTYPE_NUM, 2,
                                       batch_size)

        delta_coarse = local_restrict(delta_actual, FACTOR, HALF_WIDTH)
        phi_coarse, phi_prev_coarse = hyppm_driver.field_subcycle(
            phi_coarse, phi_prev_coarse, delta_coarse, dx_coarse, deta_n[n], CS, tau,
            int(m_coarse_n[n]))
        total_coarse_passes += int(m_coarse_n[n])

        phi_init = prolongate(phi_coarse, FACTOR, HALF_WIDTH, fine_shape)
        phi_prev_init = phi_init   # zero relaxation velocity -- deliberately not inherited

        phi, _ = hyppm_driver.field_subcycle(phi_init, phi_prev_init, delta_actual, dx, deta_n[n],
                                             CS, tau, k_fine)

        x1, pi1, _ = kick_drift_batched(phi, x_mid, pi, dx, BOXSIZE_SUPER, RES_PM, DTYPE_NUM, 2,
                                        batch_size, alpha_n, beta_n, ddrift2_n,
                                        compute_momentum_stats=False)
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi_coarse, phi_prev_coarse))
        gc.collect()
        print(f"    [coarse-predictor k_fine={k_fine}] step {n+1}/{N_P} m_coarse={m_coarse_n[n]}",
             flush=True)
    return onp.asarray(x), total_coarse_passes


def analyze_pair(pos_a, pos_b, label):
    n_part = RES_PARTICLE ** 3
    batch_size = n_part // 8
    da = onp.asarray(scatter_batched(jnp.asarray(pos_a, dtype=jnp.float64), n_part, RES_PARTICLE,
                                     BOXSIZE_SUPER, 64, 2, batch_size))
    db = onp.asarray(scatter_batched(jnp.asarray(pos_b, dtype=jnp.float64), n_part, RES_PARTICLE,
                                     BOXSIZE_SUPER, 64, 2, batch_size))
    da_dc = deconvolve_full(da, BOXSIZE_SUPER, worder=2)
    db_dc = deconvolve_full(db, BOXSIZE_SUPER, worder=2)
    k, Pa, Pb, r, nm = power_and_cross(da_dc.astype(onp.float64), db_dc.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    out = {}
    for kmax in (0.1, 0.3, 0.5, 1.0):
        band = (nm > 0) & (k <= kmax)
        dev = onp.abs(ratio[band] - 1)
        i_w = onp.nanargmax(dev)
        out[f"k<={kmax}"] = {
            "max|P_ratio-1|": float(dev[i_w]), "at_k": float(k[band][i_w]),
            "max(1-r)": float(onp.nanmax(1 - r[band])),
        }
        print(f"  [{label}] k<={kmax}: max|P_ratio-1|={dev[i_w]:.5f} at k={k[band][i_w]:.4f}, "
             f"max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)
    return out


def main():
    t0 = time.time()
    cosmo = build_cosmo()
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))

    print(f"=== coarse-predictor warm-start test, res_pm={RES_PM}, factor={FACTOR}, "
         f"boxsize={BOXSIZE_SUPER}, N_P={N_P} ===", flush=True)

    # `kick_drift_batched` donates its own position/momentum-array buffers (this project's own
    # established memory lever) -- reusing the SAME q/grad_phi_ini jnp array objects across
    # multiple top-level driver calls hits exactly that mechanism (the first call's own donation
    # deletes the underlying buffer, and a later call referencing the same Python object then
    # fails with "Array has been deleted"). Reload fresh copies for every call instead.
    t1 = time.time()
    q, grad_phi_ini = load_ic()
    pos_full, m_n = run_full_budget(cosmo, q, grad_phi_ini, tau)
    t_full = time.time() - t1
    full_budget_total = sum(m_n) * N_P if False else sum(m_n)
    print(f"full-budget dynamics: {t_full:.1f}s, total fine passes (sum m_n)={sum(m_n)}",
         flush=True)

    results = {"config": {"res_pm": RES_PM, "factor": FACTOR, "half_width": HALF_WIDTH,
                          "boxsize": BOXSIZE_SUPER, "n_p": N_P, "full_budget_m_n": m_n,
                          "full_budget_wall_s": t_full},
              "k_fine_sweep": {}}

    for k_fine in (10, 20, 40, 80):
        t1 = time.time()
        q, grad_phi_ini = load_ic()
        pos_cp, total_coarse = run_coarse_predictor(cosmo, q, grad_phi_ini, tau, k_fine)
        t_cp = time.time() - t1
        fine_equiv = k_fine + total_coarse * (1.0 / FACTOR) ** 3
        print(f"\nk_fine={k_fine}: wall={t_cp:.1f}s, total_coarse_passes={total_coarse}, "
             f"fine-equivalent={fine_equiv:.2f} vs full-budget sum(m_n)={sum(m_n)} "
             f"({sum(m_n)/fine_equiv:.1f}x fewer)", flush=True)
        cmp = analyze_pair(pos_cp, pos_full, f"k_fine={k_fine} vs full-budget")
        results["k_fine_sweep"][k_fine] = {
            "wall_s": t_cp, "total_coarse_passes": total_coarse, "fine_equiv_total": fine_equiv,
            "speedup_vs_full": sum(m_n) / fine_equiv, "comparison_vs_full_budget": cmp,
        }

    with open(RESULTS_DIR / "coarse_predictor_warmstart.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
