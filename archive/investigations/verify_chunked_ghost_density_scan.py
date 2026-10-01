"""Regression check for the scan-based rewrite of `chunked_ghost_density`
(abacus_openboundary_inflow_core.py) against a plain eager-Python-loop reference computing the
exact same quantity, at a small resolution where both are cheap. No GPU contention issue: this is
small (res_super=64) and quick."""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from abacus_openboundary_inflow_core import chunked_ghost_density


def chunked_ghost_density_eager_reference(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                          res_super, boxsize_super, n_chunks_ghost,
                                          dtype=jnp.float64):
    n_part_full = q_full_flat.shape[0]
    chunk_n = n_part_full // n_chunks_ghost
    mesh_accum = jnp.zeros((res_super,) * 3, dtype=dtype)
    w = jnp.ones((chunk_n, 1), dtype=dtype)
    for c in range(n_chunks_ghost):
        sl = slice(c * chunk_n, (c + 1) * chunk_n)
        x_2lpt_chunk = q_full_flat[sl] + D_mid * gp_full_flat[sl] + E_mid * gm_full_flat[sl]
        mesh_accum = scatter(mesh_accum, x_2lpt_chunk, chunk_n, res_super, boxsize_super,
                             dtype_num=64, worder=2, weight=w)
    rhomean = n_part_full / res_super ** 3
    return mesh_accum / rhomean - 1.0


if __name__ == "__main__":
    RES_SUPER = 64
    BOXSIZE_SUPER = 500.0
    n_part = RES_SUPER ** 3
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    q = jax.random.uniform(k1, (n_part, 3), dtype=jnp.float64) * BOXSIZE_SUPER
    gp = jax.random.normal(k2, (n_part, 3), dtype=jnp.float64) * 0.05
    gm = jax.random.normal(k3, (n_part, 3), dtype=jnp.float64) * 0.02
    D_mid, E_mid = 0.7, 0.4

    for n_chunks in [1, 4, 8, 16]:
        ref = chunked_ghost_density_eager_reference(q, gp, gm, D_mid, E_mid, RES_SUPER,
                                                     BOXSIZE_SUPER, n_chunks)
        new = chunked_ghost_density(q, gp, gm, D_mid, E_mid, RES_SUPER, BOXSIZE_SUPER, n_chunks)
        rel = float(jnp.linalg.norm(new - ref) / jnp.linalg.norm(ref))
        print(f"n_chunks_ghost={n_chunks:3d}  rel diff (scan vs eager)={rel:.3e}")
        assert rel < 1e-10, f"MISMATCH at n_chunks_ghost={n_chunks}!"

    # Also check consistency ACROSS different n_chunks_ghost choices (all should agree with
    # each other, not just with the n_chunks=1 eager reference computed above already).
    baseline = chunked_ghost_density(q, gp, gm, D_mid, E_mid, RES_SUPER, BOXSIZE_SUPER, 1)
    for n_chunks in [4, 8, 16]:
        alt = chunked_ghost_density(q, gp, gm, D_mid, E_mid, RES_SUPER, BOXSIZE_SUPER, n_chunks)
        rel = float(jnp.linalg.norm(alt - baseline) / jnp.linalg.norm(baseline))
        print(f"n_chunks_ghost={n_chunks:3d} vs n_chunks_ghost=1 (both scan): rel diff={rel:.3e}")
        assert rel < 1e-10

    # Gradient feasibility + correctness: jax.grad through the scan version vs jax.grad through
    # the eager reference, w.r.t. gp_full_flat -- must agree, not just the forward values.
    def loss_new(gp_):
        return 0.5 * jnp.sum(chunked_ghost_density(q, gp_, gm, D_mid, E_mid, RES_SUPER,
                                                    BOXSIZE_SUPER, 8) ** 2)

    def loss_ref(gp_):
        return 0.5 * jnp.sum(chunked_ghost_density_eager_reference(q, gp_, gm, D_mid, E_mid,
                                                                    RES_SUPER, BOXSIZE_SUPER,
                                                                    8) ** 2)

    g_new = jax.grad(loss_new)(gp)
    g_ref = jax.grad(loss_ref)(gp)
    rel_g = float(jnp.linalg.norm(g_new - g_ref) / jnp.linalg.norm(g_ref))
    print(f"grad rel diff (scan vs eager, n_chunks_ghost=8): {rel_g:.3e}")
    assert rel_g < 1e-8

    print("ALL PASS")
