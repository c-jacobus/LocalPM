"""Regression check for `abacus_openboundary_inflow_core.chunked_ghost_density`: at a scale small
enough to run BOTH the chunked and unchunked ghost-computation paths (RES_SUPER=288, where the
unchunked path already fits, per the earlier clean-boundary test), confirm they agree to near
machine precision before trusting the chunked path at RES_SUPER=576 (where only the chunked path
fits)."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from hyppm import forcesplit
from discodj.core.scatter_and_gather import scatter

from abacus_matched_ic_500mpc_openboundary_clean import (
    RES_SUPER_LOCAL, BOXSIZE_SUPER_LOCAL, patch_bwt, build_full_kernels)
from abacus_openboundary_inflow_core import chunked_ghost_density


def main():
    patch_bwt()
    q, grad_phi_ini, grad_inv_mu2 = build_full_kernels()
    q_full_flat = jnp.asarray(q, dtype=jnp.float64).reshape(-1, 3)
    gp_full_flat = jnp.asarray(grad_phi_ini, dtype=jnp.float64).reshape(-1, 3)
    gm_full_flat = jnp.asarray(grad_inv_mu2, dtype=jnp.float64).reshape(-1, 3)
    n_part_full = q_full_flat.shape[0]

    D_mid, E_mid = 0.37, 0.61  # arbitrary but fixed representative values, not step 0 (D=D_i, E=0)
    dtype = jnp.float64

    # unchunked reference
    x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_full_flat, gm_full_flat)
    mesh0 = jnp.zeros((RES_SUPER_LOCAL,) * 3, dtype=dtype)
    delta_ref = scatter(mesh0, x_2lpt_full, n_part_full, RES_SUPER_LOCAL, BOXSIZE_SUPER_LOCAL,
                       dtype_num=64, worder=2)
    delta_ref = onp.asarray(delta_ref)

    for n_chunks in (1, 4, 8, 32):
        delta_chunked = onp.asarray(chunked_ghost_density(
            q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid, RES_SUPER_LOCAL,
            BOXSIZE_SUPER_LOCAL, n_chunks, dtype=dtype))
        rel = onp.linalg.norm(delta_chunked - delta_ref) / onp.linalg.norm(delta_ref)
        print(f"n_chunks_ghost={n_chunks}: rel diff vs unchunked = {rel:.3e}", flush=True)
        assert rel < 1e-10, f"chunked_ghost_density MISMATCH at n_chunks={n_chunks}!"

    print("PASS -- chunked_ghost_density matches the unchunked reference at every n_chunks tested.",
         flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
