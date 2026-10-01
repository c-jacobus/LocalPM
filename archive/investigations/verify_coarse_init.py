import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

from hyppm import driver, diagnostics
from coarse_initial_solve import run_no_split_coarse_init

BOXSIZE = 1000.0
RES = 256
RES_PM = 192
N_P = 6
K_NYQ = onp.pi * RES_PM / BOXSIZE


def main():
    dj_cosmo = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=0)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(RES) * (BOXSIZE / RES)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)
    n_part_tot = q.shape[0]

    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    k_split_hint = 2 * onp.pi / BOXSIZE

    out_orig = driver.run_no_split(dj_cosmo.cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
                                   cs=1.0, k_split_hint=k_split_hint, check_momentum=False)
    pos_orig = onp.asarray(jnp.asarray(out_orig["pos"]).reshape(-1, 3))

    for factor in (2, 4):
        out_coarse = run_no_split_coarse_init(dj_cosmo.cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini,
                                              1.0, N_P, cs=1.0, k_split_hint=k_split_hint,
                                              check_momentum=False, coarse_factor=factor)
        pos_coarse = onp.asarray(jnp.asarray(out_coarse["pos"]).reshape(-1, 3))

        mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
        from discodj.core.scatter_and_gather import scatter
        delta_o = onp.asarray(scatter(mesh0, jnp.asarray(pos_orig), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
        delta_c = onp.asarray(scatter(mesh0, jnp.asarray(pos_coarse), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))

        k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_c, delta_o, BOXSIZE)
        k_t, p_c, nm_t = diagnostics.power_spectrum(delta_c, BOXSIZE)
        _, p_o, _ = diagnostics.power_spectrum(delta_o, BOXSIZE)
        with onp.errstate(divide="ignore", invalid="ignore"):
            t_k = p_c / p_o
        mask_r = (nm_r > 0) & (k_r <= K_NYQ)
        mask_t = (nm_t > 0) & (k_t <= K_NYQ)
        max_1mr = float(onp.max(1 - r_k[mask_r]))
        max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1)))

        diff = float(onp.max(onp.abs(pos_orig - pos_coarse)))
        print(f"coarse_factor={factor}: max|pos diff|={diff:.4e}  "
             f"max(1-r) k<=kNyq={max_1mr:.4e}  max|Pdev| k<=kNyq={max_pdev:.4e}", flush=True)


if __name__ == "__main__":
    main()
