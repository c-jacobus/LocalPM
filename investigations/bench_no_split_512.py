"""Direct monolithic `run_no_split_chunked` timing at res_super=512/1 Gpc/h, N_P=6 -- for a clean,
apples-to-apples speed comparison against `bench_kernelsplit_matched_512.py`'s own number at the
SAME resolution/config (both starting from the SAME cached IC, tag "512_seed1").
"""
import gc
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from run_no_split_chunked import run_no_split_chunked
from hyppm import hyperbolic

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
RES_PM = 512


def main():
    import multi_chunk_resolution_scan as mcrs
    import buffer_width_test as bwt
    bwt.RES_SUPER = 512
    bwt.BOXSIZE_SUPER = BOXSIZE

    t0 = time.time()
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached("512_seed1")
    q_grid_cpu = onp.asarray(q_grid)
    grad_phi_ini_grid_cpu = onp.asarray(grad_phi_ini_grid)
    grad_inv_mu2_grid_cpu = onp.asarray(grad_inv_mu2_grid)
    del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid
    gc.collect()
    jax.clear_caches()
    gpu = jax.devices("gpu")[0]
    q = jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu)
    grad_phi_ini = jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu.reshape(-1, 3)), gpu)
    grad_inv_mu2 = jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu.reshape(-1, 3)), gpu)
    del q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu
    gc.collect()
    jax.block_until_ready(q)
    print(f"IC load: {time.time()-t0:.1f}s")

    n_part_tot = q.shape[0]
    chunk_size = n_part_tot // 32
    K_F = 2 * onp.pi / BOXSIZE
    tau = float(hyperbolic.critical_damping(1.0, K_F))   # matches buffer_width_test.py's own TAU convention

    t0 = time.time()
    out = run_no_split_chunked(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                               N_P, cs=1.0, tau=tau, chunk_size=chunk_size,
                               check_momentum=False)
    jax.block_until_ready(out["pos"])
    t_dynamics = time.time() - t0
    print(f"DYNAMICS ({N_P} steps, run_no_split_chunked): {t_dynamics:.2f}s "
         f"({t_dynamics/N_P:.2f}s/step)")


if __name__ == "__main__":
    main()
