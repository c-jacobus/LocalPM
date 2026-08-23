"""Correctness check for the hand-derived custom_vjp of the fused Pallas gather
(`pallas_fused_gather_vjp.py`), verified in three stages:
  1. mesh-VJP rule alone (`fused_scatter_weighted_multi`) vs `jax.vjp` through DISCO-DJ's own
     `gather()` (summed per channel).
  2. position-VJP rule alone (`fused_gather_posgrad`) vs the same.
  3. the full wired-up `custom_vjp` (`fused_gather_diff`): `jax.grad` of
     `0.5 * sum(gathered**2)` w.r.t. BOTH mesh and positions, through our kernel with custom_vjp
     attached, vs the identical loss computed through DISCO-DJ's own `gather()` (called once per
     channel, matching how `run_no_split` actually uses it).
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj.core.scatter_and_gather import gather as dj_gather

from pallas_fused_gather import fused_gather_multi
from pallas_fused_gather_vjp import (fused_scatter_weighted_multi, fused_gather_posgrad,
                                     fused_gather_diff)


def dj_gather_3ch(mesh3, pos, n_part_tot, res, boxsize):
    return jnp.stack([
        dj_gather(mesh3[..., c], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize, dtype_num=64)
        for c in range(mesh3.shape[-1])
    ], axis=-1)


def main():
    onp.random.seed(2)
    res = 20
    boxsize = 37.5
    n_channels = 3
    n_part = 501

    mesh = jnp.asarray(onp.random.randn(res, res, res, n_channels), dtype=jnp.float64)
    pos = jnp.asarray(onp.random.uniform(-boxsize, 2 * boxsize, size=(n_part, 3)), dtype=jnp.float64)

    # ---- Stage 1: mesh-VJP rule alone ----
    def loss_dj(mesh_, pos_):
        out = dj_gather_3ch(mesh_, pos_, n_part, res, boxsize)
        return 0.5 * jnp.sum(out ** 2)

    grad_mesh_ref, grad_pos_ref = jax.grad(loss_dj, argnums=(0, 1))(mesh, pos)

    out_primal = dj_gather_3ch(mesh, pos, n_part, res, boxsize)  # cotangent for L2 loss is just the output itself
    vjp_mesh = fused_scatter_weighted_multi(pos, out_primal, res, boxsize, block_n=64)
    rel_err_mesh = float(jnp.linalg.norm(vjp_mesh - grad_mesh_ref) / jnp.linalg.norm(grad_mesh_ref))
    print(f"Stage 1 (mesh-VJP rule alone): rel err = {rel_err_mesh:.3e}")
    assert rel_err_mesh < 1e-11

    # ---- Stage 2: position-VJP rule alone ----
    vjp_pos = fused_gather_posgrad(mesh, pos, out_primal, res, boxsize, block_n=64)
    rel_err_pos = float(jnp.linalg.norm(vjp_pos - grad_pos_ref) / jnp.linalg.norm(grad_pos_ref))
    print(f"Stage 2 (position-VJP rule alone): rel err = {rel_err_pos:.3e}")
    assert rel_err_pos < 1e-11

    # ---- Stage 3: full custom_vjp wiring, jax.grad end-to-end ----
    def loss_fused(mesh_, pos_):
        out = fused_gather_diff(mesh_, pos_, res, boxsize)
        return 0.5 * jnp.sum(out ** 2)

    grad_mesh_fused, grad_pos_fused = jax.grad(loss_fused, argnums=(0, 1))(mesh, pos)

    rel_err_mesh_full = float(jnp.linalg.norm(grad_mesh_fused - grad_mesh_ref) / jnp.linalg.norm(grad_mesh_ref))
    rel_err_pos_full = float(jnp.linalg.norm(grad_pos_fused - grad_pos_ref) / jnp.linalg.norm(grad_pos_ref))
    print(f"Stage 3 (full custom_vjp, jax.grad end-to-end):")
    print(f"    grad w.r.t. mesh:      rel err = {rel_err_mesh_full:.3e}")
    print(f"    grad w.r.t. positions: rel err = {rel_err_pos_full:.3e}")
    assert rel_err_mesh_full < 1e-11
    assert rel_err_pos_full < 1e-11

    # sanity: forward value itself still matches (custom_vjp doesn't change the primal)
    out_fused = fused_gather_diff(mesh, pos, res, boxsize)
    rel_err_fwd = float(jnp.linalg.norm(out_fused - out_primal) / jnp.linalg.norm(out_primal))
    print(f"    forward value:         rel err = {rel_err_fwd:.3e}")
    assert rel_err_fwd < 1e-12

    print("\nAll VJP correctness checks PASSED.")


if __name__ == "__main__":
    main()
