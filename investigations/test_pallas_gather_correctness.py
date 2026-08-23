"""Correctness check: `pallas_fused_gather.fused_gather_multi` vs DISCO-DJ's own `gather()`
(called once per channel), on a small test case, BEFORE any benchmarking.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj.core.scatter_and_gather import gather as dj_gather
from pallas_fused_gather import fused_gather_multi, fused_gather


def main():
    onp.random.seed(0)
    res = 20
    boxsize = 37.5
    n_channels = 3
    n_part = 777  # deliberately NOT a multiple of block_n, to exercise the padding path

    mesh = jnp.asarray(onp.random.randn(res, res, res, n_channels), dtype=jnp.float64)
    # positions: comoving, including some intentionally outside [0, boxsize) to exercise wrap
    pos = jnp.asarray(onp.random.uniform(-2 * boxsize, 2 * boxsize, size=(n_part, 3)), dtype=jnp.float64)

    # DISCO-DJ reference: one gather() call per channel
    ref = jnp.stack([
        dj_gather(mesh[..., c], pos, n_part_tot=n_part, res=res, boxsize=boxsize, dtype_num=64)
        for c in range(n_channels)
    ], axis=-1)

    out = fused_gather_multi(mesh, pos, res, boxsize, block_n=256)

    abs_err = jnp.abs(out - ref)
    rel_err = jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref)
    print(f"multi-channel gather: max abs err = {float(jnp.max(abs_err)):.3e}, "
          f"rel (fro-norm) err = {float(rel_err):.3e}")
    assert float(rel_err) < 1e-13, "Fused gather diverges from DISCO-DJ reference!"

    # single-channel path
    ref1 = dj_gather(mesh[..., 0], pos, n_part_tot=n_part, res=res, boxsize=boxsize, dtype_num=64)
    out1 = fused_gather(mesh[..., 0], pos, res, boxsize, block_n=256)
    rel_err1 = jnp.linalg.norm(out1 - ref1) / jnp.linalg.norm(ref1)
    print(f"single-channel gather: rel err = {float(rel_err1):.3e}")
    assert float(rel_err1) < 1e-13

    # edge case: particle exactly on a grid point (frac = 0 exactly)
    pos_edge = jnp.zeros((8, 3), dtype=jnp.float64)
    pos_edge = pos_edge.at[:, 0].set(jnp.arange(8.0) * boxsize / res)
    ref_edge = jnp.stack([
        dj_gather(mesh[..., c], pos_edge, n_part_tot=8, res=res, boxsize=boxsize, dtype_num=64)
        for c in range(n_channels)
    ], axis=-1)
    out_edge = fused_gather_multi(mesh, pos_edge, res, boxsize, block_n=8)
    rel_err_edge = jnp.linalg.norm(out_edge - ref_edge) / jnp.linalg.norm(ref_edge)
    print(f"on-grid-point edge case: rel err = {float(rel_err_edge):.3e}")
    assert float(rel_err_edge) < 1e-13

    print("\nAll correctness checks PASSED.")


if __name__ == "__main__":
    main()
