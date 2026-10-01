"""Correctness check: `pallas_fused_scatter.fused_scatter` (atomic-add CIC scatter, weights/
indices computed inside the Pallas kernel) vs DISCO-DJ's own `scatter()`, small scale, before any
benchmarking.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj.core.scatter_and_gather import scatter as dj_scatter
from pallas_fused_scatter import fused_scatter, fused_scatter_raw


def main():
    onp.random.seed(1)
    res = 24
    boxsize = 50.0
    n_part = 3001  # not a multiple of block_n -- exercise the padding/masking path

    pos = jnp.asarray(onp.random.uniform(-boxsize, 2 * boxsize, size=(n_part, 3)), dtype=jnp.float64)

    mesh0 = jnp.zeros((res, res, res), dtype=jnp.float64)
    ref = dj_scatter(mesh0, pos, n_part_tot=n_part, res=res, boxsize=boxsize, dtype_num=64)

    out = fused_scatter(pos, res, boxsize, n_part_tot=n_part, block_n=64)

    abs_err = jnp.abs(out - ref)
    rel_err = jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref)
    print(f"delta scatter: max abs err = {float(jnp.max(abs_err)):.3e}, rel (fro-norm) err = {float(rel_err):.3e}")
    print(f"total mass check: sum(out+1)*rhomean={float(jnp.sum((out + 1)))* (n_part/res**3):.6f} vs n_part={n_part}")
    assert float(rel_err) < 1e-12, "Fused scatter diverges from DISCO-DJ reference!"

    # raw (un-normalized) scatter, mass conservation check
    raw = fused_scatter_raw(pos, res, boxsize, block_n=64)
    print(f"raw scatter total mass: {float(jnp.sum(raw)):.6f} (should equal n_part={n_part})")
    assert abs(float(jnp.sum(raw)) - n_part) < 1e-8

    # accumulate onto a nonzero initial mesh (mimic reusing an existing carry mesh)
    mesh_nonzero = jnp.asarray(onp.random.randn(res, res, res), dtype=jnp.float64)
    ref2 = dj_scatter(mesh_nonzero, pos, n_part_tot=n_part, res=res, boxsize=boxsize, dtype_num=64,
                      weight=jnp.ones((n_part, 1), dtype=jnp.float64))  # weight!=None -> no /rhomean-1
    out2 = fused_scatter_raw(pos, res, boxsize, mesh_init=mesh_nonzero, block_n=64)
    rel_err2 = jnp.linalg.norm(out2 - ref2) / jnp.linalg.norm(ref2)
    print(f"accumulate-onto-nonzero-mesh: rel err = {float(rel_err2):.3e}")
    assert float(rel_err2) < 1e-12

    print("\nAll correctness checks PASSED.")


if __name__ == "__main__":
    main()
