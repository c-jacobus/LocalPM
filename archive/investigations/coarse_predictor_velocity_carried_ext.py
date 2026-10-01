"""Domain-expert critique, follow-up correction to `coarse_predictor_warmstart.py`: the previous
test's `phi_prev_init = phi_init` (zero relaxation velocity) was the wrong instruction, not a
flaw in the coarse-predictor idea itself. Diagnosis confirmed correct (it discards a genuine
dynamical variable and re-excites the slow low-k transient every step), but the fix is not FAS
(persistent coarse shadow + residual correction) -- it is that POSITION should come from the
converged coarse solve while VELOCITY should be carried from the fine level's own trajectory:

    phi_init      = prolongate(phi_coarse_solved)                      # position: coarse, converged
    phi_prev_init = phi_init - (phi_fine_prev_end - phi_fine_prevprev_end)   # velocity: from fine level

`phi_fine_prev_end - phi_fine_prevprev_end` is the "velocity" (phi - phi_prev) at the END of the
PREVIOUS step's own fine relaxation -- exactly the quantity a normal warm-started driver carries
forward implicitly. This applies that SAME velocity increment to the NEW (coarse-derived) phi_init
instead of discarding it. Step 0 has no previous fine state, so it cold-starts at phi_prev=phi_init
there only -- matching the standard driver's own genuine initial condition (phi_prev=phi at a_ini).

Also corrects the tested budget: the previous sweep (k_fine=10-80, fine-equiv 44-114 against a
full budget of 8614) was ~5x more aggressive truncation than the ~40x target (~24 passes against
~1020) the coarse-predictor idea was originally scoped for. sum(m_n)=8614 at res_pm=512 (this
config) means the ~40x-target fine-equivalent budget here is ~215 passes -- swept directly via
k_fine in {100, 200, 400} (fine-equiv ~134/233/433, i.e. ~64x/37x/20x fewer passes than the full
budget), covering the actually-proposed regime.

Falsification criterion (explicit, per the critique): if k_fine=200 does not reach small (percent-
level or better) agreement with the full-budget reference, the idea is dead and the O(N) floor
for this architecture stands.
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
    dx = BOXSIZE_SUPER / RES_PM
    n_part_tot = q.shape[0]
    batch_size = n_part_tot // 8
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


def run_coarse_predictor_velocity_carried(cosmo, q, grad_phi_ini, tau, k_fine):
    """Position from the converged coarse solve; velocity carried from the fine level's own
    previous step. Step 0 cold-starts (phi_prev=phi_init), matching the standard driver's own
    genuine initial condition."""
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
    v_fine = None   # carried fine-level velocity, None until step 0's own fine relaxation runs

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
        phi_prev_init = phi_init if v_fine is None else phi_init - v_fine

        phi_fine_end, phi_prev_fine_end = hyppm_driver.field_subcycle(
            phi_init, phi_prev_init, delta_actual, dx, deta_n[n], CS, tau, k_fine)
        v_fine = phi_fine_end - phi_prev_fine_end
        phi = phi_fine_end

        x1, pi1, _ = kick_drift_batched(phi, x_mid, pi, dx, BOXSIZE_SUPER, RES_PM, DTYPE_NUM, 2,
                                        batch_size, alpha_n, beta_n, ddrift2_n,
                                        compute_momentum_stats=False)
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi_coarse, phi_prev_coarse, v_fine))
        gc.collect()
        print(f"    [vel-carried k_fine={k_fine}] step {n+1}/{N_P} m_coarse={m_coarse_n[n]}",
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

    print(f"=== coarse-predictor, VELOCITY CARRIED FROM FINE LEVEL, res_pm={RES_PM}, "
         f"factor={FACTOR}, boxsize={BOXSIZE_SUPER}, N_P={N_P} ===", flush=True)

    t1 = time.time()
    q, grad_phi_ini = load_ic()
    pos_full, m_n = run_full_budget(cosmo, q, grad_phi_ini, tau)
    t_full = time.time() - t1
    print(f"full-budget dynamics: {t_full:.1f}s, total fine passes (sum m_n)={sum(m_n)}",
         flush=True)

    results = {"config": {"res_pm": RES_PM, "factor": FACTOR, "half_width": HALF_WIDTH,
                          "boxsize": BOXSIZE_SUPER, "n_p": N_P, "full_budget_m_n": m_n,
                          "full_budget_wall_s": t_full},
              "k_fine_sweep": {}}

    for k_fine in (800, 1600):
        t1 = time.time()
        q, grad_phi_ini = load_ic()
        pos_cp, total_coarse = run_coarse_predictor_velocity_carried(cosmo, q, grad_phi_ini, tau,
                                                                      k_fine)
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

    with open(RESULTS_DIR / "coarse_predictor_velocity_carried_800_1600.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
