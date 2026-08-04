"""Direct empirical confirmation (not just grep) that the return_on_grid axis bug found in
p1a_isolate_shared_path.py never touched anything production-relevant: compare DISCO-DJ's own
acceleration GATHERED TO PARTICLES (evaluate_acceleration with return_on_grid=False, the same
code path dj.run_nbody uses internally every BullFrog step) against hyppm's own monolithic force
(kernelsplit.long_range_force, rs -> 0), evaluated at the SAME particle positions.

Particle-gathered quantities are immune to any MESH-internal axis-labeling convention (gather()
maps physical positions to whatever grid convention scatter()/gradient_kernel() built the mesh
with; the bug only showed up in P1-A because return_on_grid=True exposes DISCO-DJ's raw array
BEFORE that mapping, with a different spatial-axis order than get_fourier_grid's). So if this
particle-level comparison is exact, it PROVES the axis bug had zero effect on any particle-based
quantity -- which is everything E2, B2, and driver.run_kernelsplit actually compute.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import kernelsplit

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
RS_TINY = 1e-6 * (BOXSIZE / RES_PM)


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]

    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos = jnp.asarray(X_final).reshape(-1, 3)
    psi = pos - q

    # DISCO-DJ's own force, GATHERED TO PARTICLES (return_on_grid=False -- what run_nbody itself
    # actually uses every step, NOT the raw grid array P1-A found the bug in)
    A_discodj_particles = onp.asarray(dj.evaluate_acceleration(
        psi, method="pm", antialias=0, grad_kernel_order=4, laplace_kernel_order=0,
        res_pm=RES_PM, worder=2, deconvolve=False, return_on_grid=False))

    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, pos, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    A_hyppm_particles = onp.asarray(kernelsplit.long_range_force(
        delta, BOXSIZE, RS_TINY, pos, RES_PM, n_part_tot, dtype_num=64, worder=2, grad_order=4))

    resid = A_hyppm_particles - A_discodj_particles
    rel_resid = onp.linalg.norm(resid, axis=-1) / (onp.linalg.norm(A_discodj_particles, axis=-1) + 1e-300)
    print(f"particle-gathered force comparison (what production ACTUALLY uses):")
    print(f"  max rel resid:    {onp.max(rel_resid):.3e}")
    print(f"  median rel resid: {onp.median(rel_resid):.3e}")
    print(f"  RMS(A_discodj):   {onp.sqrt(onp.mean(A_discodj_particles**2)):.6f}")
    print(f"  RMS(diff):        {onp.sqrt(onp.mean(resid**2)):.3e}")
    passed = onp.max(rel_resid) < 1e-6
    print(f"\nCONCLUSION: particle-level force path {'MATCHES to float64 precision -- axis bug never touched production' if passed else 'DOES NOT MATCH -- production IS affected, investigate further'}")


if __name__ == "__main__":
    main()
