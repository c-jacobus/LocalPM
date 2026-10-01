"""Verify `heft_operators_jax.advect_operators_jax` against the original numpy `heft_operators.
advect_operators` on a small random field, and -- the more important check per PHASE_INFERENCE.md
P1.2's own warning ("the deposit is the most likely culprit -- scatter operations have subtle
gradient behaviour") -- confirm jax.grad w.r.t. the PARTICLE DISPLACEMENT `psi` (not just the
operator weights) matches finite differences. Small scale, CPU or GPU either fine.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from heft_operators import build_operators, advect_operators
from hyppm.inference.heft_operators_jax import build_operators_jax, advect_operators_jax

RES = 8
RES_ANALYSIS = 8
BOXSIZE = 500.0
LAM = 0.5


def main():
    rng = onp.random.default_rng(0)
    delta_L = rng.normal(size=(RES, RES, RES)).astype(onp.float64)
    d = BOXSIZE / RES
    q1d = onp.arange(RES) * d
    qx, qy, qz = onp.meshgrid(q1d, q1d, q1d, indexing="ij")
    q = onp.stack([qx, qy, qz], axis=-1)
    psi = 0.1 * d * rng.normal(size=(RES, RES, RES, 3)).astype(onp.float64)

    ops_np = build_operators(delta_L, BOXSIZE, LAM)
    out_np = advect_operators(ops_np, psi, q, BOXSIZE, RES_ANALYSIS, worder=3)

    ops_jax = build_operators_jax(jnp.asarray(delta_L), BOXSIZE, LAM)
    out_jax = advect_operators_jax(ops_jax, jnp.asarray(psi), jnp.asarray(q), BOXSIZE,
                                   RES_ANALYSIS, worder=3)

    print("--- forward value comparison: numpy vs jax ---", flush=True)
    for name in ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap"):
        a = onp.asarray(out_np[name])
        b = onp.asarray(out_jax[name])
        max_abs = onp.max(onp.abs(a - b))
        denom = onp.max(onp.abs(a)) if onp.max(onp.abs(a)) > 0 else 1.0
        print(f"  {name:10s}  max_abs_diff={max_abs:.3e}  max_rel_diff={max_abs/denom:.3e}",
             flush=True)

    print("\n--- differentiability + FD check w.r.t. psi (particle displacement) ---", flush=True)

    def loss_psi(psi_in):
        out = advect_operators_jax(ops_jax, psi_in, jnp.asarray(q), BOXSIZE, RES_ANALYSIS,
                                   worder=3)
        return 0.5 * sum(jnp.sum(out[name] ** 2) for name in ("O_1", "O_delta", "O_delta2",
                                                              "O_s2", "O_lap"))

    psi_j = jnp.asarray(psi)
    loss_val, grad_psi = jax.value_and_grad(loss_psi)(psi_j)
    print(f"  loss={float(loss_val):.6e}  |grad_psi| mean={float(jnp.mean(jnp.abs(grad_psi))):.6e}"
         f"  max={float(jnp.max(jnp.abs(grad_psi))):.6e}  "
         f"any_nan={bool(jnp.any(jnp.isnan(grad_psi)))}", flush=True)

    eps = 1e-4
    rng2 = onp.random.default_rng(1)
    for _ in range(4):
        i, j, k, c = (rng2.integers(RES), rng2.integers(RES), rng2.integers(RES),
                     rng2.integers(3))
        p_plus = psi_j.at[i, j, k, c].add(eps)
        p_minus = psi_j.at[i, j, k, c].add(-eps)
        fd = (float(loss_psi(p_plus)) - float(loss_psi(p_minus))) / (2 * eps)
        an = float(grad_psi[i, j, k, c])
        rel_err = abs(fd - an) / max(abs(fd), 1e-300)
        print(f"  psi voxel({i},{j},{k},comp={c}): FD={fd:.6e}  analytic={an:.6e}  "
             f"rel_err={rel_err:.3e}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
