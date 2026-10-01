"""Sweep the nested-iteration coarse predictor (`multigrid_nested_iteration.py`) against the
SAME small (RES_PM=96, N_P=6) toy config as every other multigrid test in this project, for
direct comparability with the already-established baselines: plain no-correction (50 fine
passes/step) = (1-r=0.0463, P_ratio dev=0.391); best FAS = (1-r~0.037-0.045, P_ratio dev~0.354-
0.370).

Also computes the plain-relaxation baseline AT EACH TESTED total fine-equivalent budget (not just
the established 50-pass number), since the whole point of this method is to see whether accuracy
survives at a MUCH SMALLER budget than 50 -- an equally-truncated plain relaxation at, say, 24
passes may already be quite different from the 50-pass number.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic, driver, kernelsplit
from discodj.core.scatter_and_gather import scatter

from multigrid_nested_iteration import run_nested_iteration
import multigrid_vs_reference as ref_mod
from multigrid_smoothing_sweep import build_ic

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")


def run_plain_relaxation(cosmo, q, grad_phi_ini, grad_inv_mu2, m_total):
    """Plain single-level `field_subcycle`, m_total passes per BullFrog step, RECYCLED warm
    start (phi/phi_prev carried across steps) -- the actual production convention, and the fair
    comparison partner (not a cold start every step)."""
    dtype = jnp.float64
    dx = ref_mod.BOXSIZE / ref_mod.RES_PM
    deta = float(hyperbolic.max_stable_deta(dx, ref_mod.CS, safety=0.9))
    tau = float(hyperbolic.critical_damping(ref_mod.CS, ref_mod.K_F))
    n_part_tot = q.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P,
                                        dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (ref_mod.RES_PM,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, ref_mod.RES_PM, ref_mod.BOXSIZE, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, ref_mod.BOXSIZE).astype(dtype)
    phi_prev = phi

    for n in range(ref_mod.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, ref_mod.RES_PM, ref_mod.BOXSIZE,
                               dtype_num=64, worder=2)
        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta, ref_mod.CS,
                                              tau, m_total)
        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx, ref_mod.BOXSIZE, ref_mod.RES_PM,
                                                     dtype_num=64, worder=2)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


def main():
    t0 = time.time()
    cosmo, q, grad_phi_ini, grad_inv_mu2 = build_ic()
    n_part_tot = q.shape[0]

    print("--- building matched-operator monolithic reference ---", flush=True)
    pos_mono = ref_mod._monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    tau_fine = float(hyperbolic.critical_damping(ref_mod.CS, ref_mod.K_F))
    factor = ref_mod.FACTOR
    half_width = ref_mod.HALF_WIDTH
    dx_coarse = (ref_mod.BOXSIZE / ref_mod.RES_PM) * factor
    k_coarse_nyq = onp.pi / dx_coarse

    rows = []

    print("\n=== plain relaxation, equally-truncated, at several total budgets ===", flush=True)
    for m_total in (10, 24, 50, 100):
        t1 = time.time()
        pos = run_plain_relaxation(cosmo, q, grad_phi_ini, grad_inv_mu2, m_total)
        max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot,
                                               f"plain m_total={m_total}")
        rows.append(dict(method="plain", m_total=m_total, max_1mr=max_1mr, max_pdev=max_pdev,
                        wall_s=time.time() - t1))

    print("\n=== nested iteration (coarse-solve-as-warm-start), sweeping (k_coarse, k_fine, "
         "tau_coarse) ===", flush=True)
    # tau_coarse tried at both the coarse level's own Nyquist-informed value (per the earlier
    # "smoothing wavelength" finding that tau should track the LEVEL's own scale) and the shared
    # box-fundamental value (the original, naive choice) -- since this is a NEW mechanism, not
    # assumed to inherit the old V-cycle's own tau conclusion untested.
    tau_coarse_options = {
        "box_fundamental": tau_fine,
        "coarse_nyquist": float(hyperbolic.critical_damping(ref_mod.CS, k_coarse_nyq)),
    }
    configs = [
        # (k_coarse, k_fine) -- total fine-equivalent cost = k_fine + k_coarse/factor^4
        (10, 5), (20, 5), (40, 5), (10, 10), (20, 10), (40, 20), (80, 20), (10, 20),
    ]
    for tau_name, tau_coarse in tau_coarse_options.items():
        for k_coarse, k_fine in configs:
            fine_equiv = k_fine + k_coarse / factor ** 4
            t1 = time.time()
            out = run_nested_iteration(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE,
                                       ref_mod.RES_PM, ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P,
                                       cs=ref_mod.CS, tau_fine=tau_fine, tau_coarse=tau_coarse,
                                       factor=factor, half_width=half_width, k_fine=k_fine,
                                       k_coarse=k_coarse, check_momentum=False)
            pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
            label = f"nested tau={tau_name} k_coarse={k_coarse} k_fine={k_fine} (fine_equiv={fine_equiv:.2f})"
            max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
            rows.append(dict(method="nested", tau_coarse_name=tau_name, k_coarse=k_coarse,
                            k_fine=k_fine, fine_equiv_cost=fine_equiv, max_1mr=max_1mr,
                            max_pdev=max_pdev, wall_s=time.time() - t1))

    print("\n=== nested iteration, ADDITIVE variant (coarse solved toward convergence each "
         "step, but applied as an FAS-style additive correction, preserving fine-level "
         "velocity/high-k content instead of replacing them) ===", flush=True)
    for tau_name, tau_coarse in tau_coarse_options.items():
        for k_coarse, k_fine in configs:
            fine_equiv = k_fine + k_coarse / factor ** 4
            t1 = time.time()
            out = run_nested_iteration(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE,
                                       ref_mod.RES_PM, ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P,
                                       cs=ref_mod.CS, tau_fine=tau_fine, tau_coarse=tau_coarse,
                                       factor=factor, half_width=half_width, k_fine=k_fine,
                                       k_coarse=k_coarse, check_momentum=False, additive=True)
            pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
            label = (f"nested+additive tau={tau_name} k_coarse={k_coarse} k_fine={k_fine} "
                    f"(fine_equiv={fine_equiv:.2f})")
            max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
            rows.append(dict(method="nested_additive", tau_coarse_name=tau_name,
                            k_coarse=k_coarse, k_fine=k_fine, fine_equiv_cost=fine_equiv,
                            max_1mr=max_1mr, max_pdev=max_pdev, wall_s=time.time() - t1))

    print("\n=== SUMMARY ===", flush=True)
    print(f"{'method':>10} {'budget':>10} {'fine_equiv':>10} {'max_1mr':>10} {'max_pdev':>10}",
         flush=True)
    for row in rows:
        budget = row.get("m_total", f"{row.get('k_coarse')}/{row.get('k_fine')}")
        fine_equiv = row.get("m_total", row.get("fine_equiv_cost"))
        print(f"{row['method']:>10} {str(budget):>10} {fine_equiv:>10.2f} "
             f"{row['max_1mr']:>10.4e} {row['max_pdev']:>10.4f}", flush=True)

    print("\nreference baselines: plain no-correction (50 passes) = 1-r=0.0463, P_ratio dev=0.391; "
         "best FAS = 1-r~0.037-0.045, P_ratio dev~0.354-0.370", flush=True)

    with open(RESULTS_DIR / "multigrid_nested_iteration_sweep.json", "w") as f:
        json.dump(dict(rows=rows), f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
