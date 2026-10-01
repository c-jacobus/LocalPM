"""Verify `heft_operators_jax.build_operators_jax` against the original numpy
`heft_operators.build_operators` on a random field, before trusting the JAX port in any gradient
chain (PHASE_INFERENCE.md P1). Also a first differentiability smoke test: jax.grad of a trivial
scalar loss through build_operators_jax, to confirm gradients actually flow (not just that the
forward values match).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from heft_operators import build_operators
from hyppm.inference.heft_operators_jax import build_operators_jax

RES = 32
BOXSIZE = 500.0
LAM = 0.5


def main():
    rng = onp.random.default_rng(0)
    delta_L = rng.normal(size=(RES, RES, RES)).astype(onp.float64)

    print("--- forward value comparison: numpy vs jax ---", flush=True)
    ops_np = build_operators(delta_L, BOXSIZE, LAM)
    ops_jax = build_operators_jax(jnp.asarray(delta_L), BOXSIZE, LAM)

    for name in ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap", "delta_Lf"):
        a = onp.asarray(ops_np[name])
        b = onp.asarray(ops_jax[name])
        max_abs = onp.max(onp.abs(a - b))
        denom = onp.max(onp.abs(a)) if onp.max(onp.abs(a)) > 0 else 1.0
        rel = max_abs / denom
        print(f"  {name:10s}  max_abs_diff={max_abs:.3e}  max_rel_diff={rel:.3e}", flush=True)

    print(f"  mask_frac: numpy={ops_np['mask_frac']:.6f}  jax={ops_jax['mask_frac']:.6f}",
         flush=True)

    print("\n--- differentiability smoke test: jax.grad through build_operators_jax ---",
         flush=True)

    def loss(delta_L_in):
        ops = build_operators_jax(delta_L_in, BOXSIZE, LAM)
        # a trivial scalar combining all 5 operators, so a zero gradient in any of them would show
        return 0.5 * sum(jnp.sum(ops[name] ** 2) for name in
                        ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap"))

    delta_L_j = jnp.asarray(delta_L)
    loss_val, grad_val = jax.value_and_grad(loss)(delta_L_j)
    print(f"  loss={float(loss_val):.6e}  |grad| mean={float(jnp.mean(jnp.abs(grad_val))):.6e}  "
         f"max={float(jnp.max(jnp.abs(grad_val))):.6e}  any_nan={bool(jnp.any(jnp.isnan(grad_val)))}",
         flush=True)

    print("\n--- finite-difference spot check of the gradient (3 random voxels) ---", flush=True)
    eps = 1e-5
    rng2 = onp.random.default_rng(1)
    idx = [(rng2.integers(RES), rng2.integers(RES), rng2.integers(RES)) for _ in range(3)]
    for (i, j, k) in idx:
        d_plus = delta_L_j.at[i, j, k].add(eps)
        d_minus = delta_L_j.at[i, j, k].add(-eps)
        fd = (float(loss(d_plus)) - float(loss(d_minus))) / (2 * eps)
        an = float(grad_val[i, j, k])
        rel_err = abs(fd - an) / max(abs(fd), 1e-300)
        print(f"  voxel({i},{j},{k}): FD={fd:.6e}  analytic={an:.6e}  rel_err={rel_err:.3e}",
             flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
