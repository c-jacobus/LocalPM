"""Builds and caches the bare 2LPT-predicted density field at a=1 for tag "512_seed1" (this
session, following up on `diagnose_leave_one_chunk_oracle.py`'s finding that the res_super=512
k_F(super) anomaly is concentrated in 3 of 8 chunks, strongly correlated (corr=0.89) with each
chunk's own real-space mean-density reconstruction bias -- but NOT with that chunk's own true
density content (mean/max/std all show weak correlation).

That correlation is close to tautological for the box FUNDAMENTAL mode (whose real-space pattern
is close to constant-sign over each octant), so it doesn't yet explain WHY each chunk's own mean
bias differs. This script provides the data to answer the next question directly: is that
per-chunk bias already present in the 2LPT INITIAL CONDITIONS (a static, one-shot approximation
error, present before any chunk ever runs its own dynamics), or does it emerge/change through the
chunk's own 6 steps of local N-body evolution? `diagnose_2lpt_fundamental_mode.py` already checked
this at the GLOBAL (whole-box) level and found bare 2LPT tracks the truth well at k_F -- this
extends that same computation to save the FULL FIELD so it can be sliced per-chunk, exactly like
`diagnose_leave_one_chunk_oracle.py` did for the monolithic and tiled fields.

One-shot (single CIC deposit of an analytic displacement field, not a BullFrog loop) -- much
cheaper than the full monolithic dynamics, expected to fit without the elaborate free-grid/rebuild-
flat memory dance the multi-step loops needed at this resolution.
"""
import gc

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import multi_chunk_resolution_scan as mcrs
from hyppm import forcesplit
from discodj.core.scatter_and_gather import scatter

TAG = "512_seed1"
CHUNK_SIZE_512 = 512 ** 3 // 32


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(TAG)
    res_super = q_grid.shape[0]
    boxsize_super = mcrs.BOXSIZE_TARGET

    q_grid_cpu = onp.asarray(q_grid)
    grad_phi_ini_grid_cpu = onp.asarray(grad_phi_ini_grid)
    grad_inv_mu2_grid_cpu = onp.asarray(grad_inv_mu2_grid)
    del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid
    gc.collect()
    jax.clear_caches()

    gpu = jax.devices("gpu")[0]
    q_full = jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu)
    gp_full = jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu.reshape(-1, 3)), gpu)
    gm_full = jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu.reshape(-1, 3)), gpu)
    del q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu
    gc.collect()
    jax.clear_caches()
    n_part_full = q_full.shape[0]

    D_final = float(forcesplit.growth_D(cosmo, 1.0))
    E_final = float(forcesplit.growth_E(cosmo, 1.0))
    print(f"D(a=1)={D_final:.6f}  E(a=1)={E_final:.6f}")

    x_2lpt_full = q_full + forcesplit.psi_2lpt(D_final, E_final, gp_full, gm_full)
    mesh0 = jnp.zeros((res_super,) * 3, dtype=jnp.float64)
    delta_2lpt = onp.asarray(scatter(mesh0, x_2lpt_full, n_part_full, res_super, boxsize_super,
                                     dtype_num=64, worder=2, chunk_size=CHUNK_SIZE_512))

    out_path = mcrs.CACHE_DIR / f"bare_2lpt_{TAG}.npy"
    onp.save(out_path, delta_2lpt)
    print(f"=== saved {out_path} ===")


if __name__ == "__main__":
    main()
