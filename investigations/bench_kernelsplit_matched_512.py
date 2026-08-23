"""Full 6-step `run_kernelsplit_matched_chunked` benchmark at res_super=512/1 Gpc/h (this session,
directly comparable to pmwd's own 21.5s/63-step and 12.8s/63-step nbody numbers, and to this
project's own `run_no_split` cost at the same scale). Reuses the already-cached IC (tag
"512_seed1") and the already-cached monolithic DISCO-DJ reference (`mono_512_seed1.npy`) for a
direct accuracy check via k-resolved r(k)/P(k), per this project's own established convention.
"""
import gc
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj.core.scatter_and_gather import scatter

from hyppm import diagnostics
from run_kernelsplit_matched_chunked import run_kernelsplit_matched_chunked

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
RES_PM = 512
K_SCIENCE_MAX = 0.1


def main():
    mu_factor = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0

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
    dx = BOXSIZE / RES_PM
    mu = 1.0 / (mu_factor * dx)
    rs = 1.0 / mu

    from hyppm import kernelsplit
    n_sub = kernelsplit.default_n_sub(dx, rs)
    print(f"=== res_pm={RES_PM}  dx={dx:.4f}  mu_factor={mu_factor}  rs={rs:.2f} Mpc/h  "
         f"n_sub={n_sub}  chunk_size={chunk_size} ===")

    t0 = time.time()
    out = run_kernelsplit_matched_chunked(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                          A_INI, A_END, N_P, mu, cs=1.0, n_sub=n_sub,
                                          chunk_size=chunk_size)
    pos = jax.block_until_ready(out["pos"])
    t_dynamics = time.time() - t0
    print(f"DYNAMICS ({N_P} steps): {t_dynamics:.2f}s ({t_dynamics/N_P:.2f}s/step)")

    t0 = time.time()
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_split = onp.asarray(scatter(mesh0, jnp.asarray(pos).reshape(-1, 3), n_part_tot, RES_PM,
                                      BOXSIZE, dtype_num=64, worder=2, chunk_size=chunk_size))
    print(f"final scatter: {time.time()-t0:.1f}s")

    delta_mono = onp.load(mcrs.CACHE_DIR / "mono_512_seed1.npy")

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(
        jnp.asarray(delta_split), jnp.asarray(delta_mono), BOXSIZE)
    k_t, p_split, n_modes_t = diagnostics.power_spectrum(jnp.asarray(delta_split), BOXSIZE)
    _, p_mono, _ = diagnostics.power_spectrum(jnp.asarray(delta_mono), BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = onp.asarray(p_split) / onp.asarray(p_mono)

    k_r, r_k, n_modes_r = onp.asarray(k_r), onp.asarray(r_k), onp.asarray(n_modes_r)
    k_t, n_modes_t = onp.asarray(k_t), onp.asarray(n_modes_t)

    mask_r = (n_modes_r > 0) & (k_r <= K_SCIENCE_MAX)
    mask_t = (n_modes_t > 0) & (k_t <= K_SCIENCE_MAX)
    max_1mr = float(onp.max(1 - r_k[mask_r]))
    max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1)))

    print(f"\n=== ACCURACY vs DISCO-DJ monolithic reference (mono_512_seed1.npy), k<{K_SCIENCE_MAX} ===")
    print(f"max(1-r) = {max_1mr:.6e}")
    print(f"max|P_ratio-1| = {max_pdev:.6e}")

    result = {
        "res_pm": RES_PM, "boxsize": BOXSIZE, "mu_factor": mu_factor, "rs": rs, "n_sub": n_sub,
        "n_bullfrog_steps": N_P, "t_dynamics_s": t_dynamics, "t_per_step_s": t_dynamics / N_P,
        "max_1mr_science_band": max_1mr, "max_ampdev_science_band": max_pdev,
    }
    import json
    from pathlib import Path
    out_path = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite") / \
        f"kernelsplit_matched_512_muf{int(mu_factor)}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
