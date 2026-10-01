"""Driver for the "oracle ghosts" test (this session, continuing the twenty-fourth session's
tidal-tensor result): builds and caches the TRUE monolithic reference's own potential at each
BullFrog step's x_mid, for tag "512_seed1" -- reusing the ALREADY-cached IC
(`ic_512_seed1.npz`) so this does not repeat the expensive 2LPT/IC generation, only adds the new
per-step phi_true snapshot via `monolithic_phi_history.build_and_cache_phi_true_history`.

Moves through CPU before flattening (same res_super=512 memory pattern as `run_config`'s own
`free_ic_during_mono` branch) since JAX reshape is not a view and holding both grid-shaped and
flat copies GPU-resident simultaneously is close to this node's 40GB ceiling.
"""
import gc

import jax
import jax.numpy as jnp
import numpy as onp

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
import monolithic_phi_history as mph

CHUNK_SIZE_512 = 512 ** 3 // 32


def main():
    tag = "512_seed1"
    bwt.RES_SUPER = 512
    bwt.BOXSIZE_SUPER = mcrs.BOXSIZE_TARGET
    bwt.RES_SUB_CORE = 256
    bwt.DX = bwt.BOXSIZE_SUPER / bwt.RES_SUPER

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(tag)

    q_grid_cpu = onp.asarray(q_grid)
    grad_phi_ini_grid_cpu = onp.asarray(grad_phi_ini_grid)
    grad_inv_mu2_grid_cpu = onp.asarray(grad_inv_mu2_grid)
    del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid
    gc.collect()
    jax.clear_caches()

    gpu = jax.devices("gpu")[0]
    q_flat = jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu)
    grad_phi_ini_flat = jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu.reshape(-1, 3)), gpu)
    grad_inv_mu2_flat = jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu.reshape(-1, 3)), gpu)
    del q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu
    gc.collect()
    jax.clear_caches()

    mph.build_and_cache_phi_true_history(
        tag=tag, cosmo=cosmo, q=q_flat, grad_phi_ini=grad_phi_ini_flat, grad_inv_mu2=grad_inv_mu2_flat,
        boxsize=bwt.BOXSIZE_SUPER, res_pm=bwt.RES_SUPER, a_ini=bwt.A_INI, a_end=bwt.A_END,
        n_bullfrog_steps=bwt.N_P, cs=bwt.CS, tau=bwt.TAU, chunk_size=CHUNK_SIZE_512)

    print("=== phi_true history build complete ===")


if __name__ == "__main__":
    main()
