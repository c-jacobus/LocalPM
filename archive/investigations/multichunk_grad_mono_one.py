"""Compute ONE chunk's monolithic checkpointed gradient in its OWN fresh process (split from
tiled -- see multichunk_grad_tiled_one.py). Usage: python3 multichunk_grad_mono_one.py ix iy iz"""
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from checkpointed_monolithic import run_no_split_checkpointed
from multi_chunk_tiling import chunk_bounds

CACHE_DIR = Path("/scratch/users/jacobus/hyppm_runs/multichunk_grad_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def scalar_mono_chunk(gp, gm, cosmo, q_full, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z):
    import jax.numpy as jnp
    out = run_no_split_checkpointed(cosmo, q_full, gp, gm, bwt.BOXSIZE_SUPER, bwt.RES_SUPER,
                                    bwt.A_INI, bwt.A_END, bwt.N_P, cs=bwt.CS, tau=bwt.TAU, use_checkpoint=True)
    pos = out["pos"].reshape(-1, 3)
    mesh = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta = scatter(mesh, pos, q_full.shape[0], bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    core = delta[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
    return 0.5 * jnp.sum(core ** 2)


def main():
    ix, iy, iz = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    out_path = CACHE_DIR / f"g_mono_{ix}{iy}{iz}.npy"
    if out_path.exists():
        print(f"chunk ({ix},{iy},{iz}) mono already cached, skipping.")
        return

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    q_full = q_grid.reshape(-1, 3)
    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(ix, iy, iz)

    print(f"=== chunk ({ix},{iy},{iz}) mono grad ===")
    g_mono, _ = jax.grad(scalar_mono_chunk, argnums=(0, 1))(
        grad_phi_ini_grid.reshape(-1, 3), grad_inv_mu2_grid.reshape(-1, 3), cosmo, q_full,
        lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    g_mono = onp.asarray(g_mono).reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    onp.save(out_path, g_mono)
    print(f"chunk ({ix},{iy},{iz}) mono done.")


if __name__ == "__main__":
    main()
