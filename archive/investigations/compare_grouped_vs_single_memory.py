"""Direct compile-time memory comparison: single-group vs grouped scan, at a size where BOTH
still compile cleanly, to quantify (not just infer from OOM/no-OOM at the edge) whether grouped
scan has a genuine peak-memory cost relative to single-group -- the leading hypothesis for why
`run_no_split_production_scan_v2` OOMs at res_pm=768/512-matched where the simpler
`run_no_split_scan_coarseinit` (single-group, no apply_correction/predictor machinery) succeeded.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial
from hyppm import driver, hyperbolic

from run_no_split_production_scan_v2 import _build_scan_loop_v2

BOXSIZE = 1000.0
N_P = 6
CS = 1.0
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE


def measure(res_pm, res_particle, use_grouped_scan, apply_correction, warm_start_predictor):
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    cosmo = dj_cosmo.cosmo
    delta_ini = build_delta_ini_fiducial(res_particle, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=0)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(res_particle) * (BOXSIZE / res_particle)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)
    n_part_tot = int(q.shape[0])

    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    dx = BOXSIZE / res_pm
    tau = float(hyperbolic.critical_damping(CS, K_SPLIT_HINT))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, 1.0, N_P, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    m_n = tuple(int(m) for m in m_n)
    deta_n = tuple(float(d) for d in deta_n)
    alphas = tuple(float(a) for a in schedule["alpha"])
    betas = tuple(float(b) for b in schedule["beta"])
    ddrift1s = tuple(float(d) for d in schedule["ddrift1"])
    ddrift2s = tuple(float(d) for d in schedule["ddrift2"])
    all_a = tuple(float(a) for a in schedule["all_a"])

    from hyppm.forcesplit import growth_D
    if warm_start_predictor == "growth_scaled":
        gscales = tuple(float(growth_D(cosmo, all_a[n + 1]) / growth_D(cosmo, all_a[n])) for n in range(N_P))
    else:
        gscales = None

    if apply_correction:
        from composite_ratio_refit_general import refit_composite_ratio
        c = refit_composite_ratio(res_pm, BOXSIZE)
        c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    jitted = _build_scan_loop_v2(res_pm, BOXSIZE, n_part_tot, N_P, dx, CS, tau, 64, 2, m_n, deta_n,
                                alphas, betas, ddrift1s, ddrift2s, gscales, c0, c1, c2, None, 8,
                                use_grouped_scan, 2, warm_start_predictor, apply_correction)
    x0, pi0 = driver.initial_state(cosmo, q, gpi, ginv, a_ini)
    x0, pi0 = x0.astype(jnp.float64), pi0.astype(jnp.float64)
    compiled = jitted.lower(x0, pi0).compile()
    an = compiled.memory_analysis()
    return an.temp_size_in_bytes / 1e9, an.argument_size_in_bytes / 1e9


def main():
    for res_pm in (384,):
        for use_grouped_scan in (False, True):
            for apply_correction in (False, True):
                temp, arg = measure(res_pm, 256, use_grouped_scan, apply_correction, "growth_scaled")
                print(f"res_pm={res_pm} grouped={use_grouped_scan!s:5s} "
                     f"apply_correction={apply_correction!s:5s}: temp={temp:.3f}GB arg={arg:.3f}GB",
                     flush=True)


if __name__ == "__main__":
    main()
