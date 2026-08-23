"""Idea (user's own suggestion, step 2 of the ordered plan): does DISCO-DJ's `gather` already
support a VECTOR-valued mesh (shape (res,res,res,3), one call) instead of 3 separate scalar
gather calls (our own current convention in `kernelsplit.short_range_acceleration`/
`run_no_split`'s own force channel)? If it does, a fused 3-component gather amortises re-reading
particle positions and recomputing the 8 CIC weights across all 3 components -- ~2x on 3/4 of the
scatter+gather cost (idea #4's own finding: scatter+gather is 63% of the real per-step cost).
Tested empirically (fastest, most reliable way to settle this) rather than traced by eye through
the general index_tuple logic.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

RES_PM = 192
BOXSIZE = 1000.0
N_PART = 256 ** 3


def main():
    rng = onp.random.default_rng(0)
    pos = jnp.asarray(rng.uniform(0, BOXSIZE, size=(N_PART, 3)))
    shape = (RES_PM,) * 3
    acc_grid_scalar = [jnp.asarray(rng.normal(size=shape)) for _ in range(3)]
    acc_grid_vector = jnp.stack(acc_grid_scalar, axis=-1)   # shape (RES_PM,RES_PM,RES_PM,3)

    print("=== Correctness check: does a vector-mesh gather() call match 3 separate scalar calls? ===")
    out_scalar = jnp.stack([gather(acc_grid_scalar[ax], pos, n_part_tot=N_PART, res=RES_PM,
                                   boxsize=BOXSIZE, dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    try:
        out_vector = gather(acc_grid_vector, pos, n_part_tot=N_PART, res=RES_PM, boxsize=BOXSIZE,
                            dtype_num=64, worder=2)
        print(f"  vector gather() output shape: {out_vector.shape} (expect ({N_PART}, 3))")
        rel = float(jnp.linalg.norm(out_vector - out_scalar) / jnp.linalg.norm(out_scalar))
        print(f"  rel diff vs 3 separate scalar gathers: {rel:.3e}")
        vector_gather_works = rel < 1e-10 and out_vector.shape == (N_PART, 3)
    except Exception as e:
        print(f"  vector gather() FAILED: {type(e).__name__}: {e}")
        vector_gather_works = False
    print(f"  -> fused vector gather {'WORKS' if vector_gather_works else 'does NOT work as-is'}")

    print("\n=== Timing: 3 separate scalar gathers vs (if it works) 1 vector gather, warm ===")
    f_scalar = jax.jit(lambda p: jnp.stack([gather(acc_grid_scalar[ax], p, n_part_tot=N_PART, res=RES_PM,
                                                   boxsize=BOXSIZE, dtype_num=64, worder=2)
                                            for ax in range(3)], axis=-1))
    out = f_scalar(pos); jax.block_until_ready(out)
    t0 = time.time()
    for _ in range(10):
        out = f_scalar(pos)
    jax.block_until_ready(out)
    t_scalar = (time.time() - t0) / 10
    print(f"  3 separate scalar gathers: {t_scalar*1000:.2f} ms/call")

    if vector_gather_works:
        f_vector = jax.jit(lambda p: gather(acc_grid_vector, p, n_part_tot=N_PART, res=RES_PM,
                                            boxsize=BOXSIZE, dtype_num=64, worder=2))
        out = f_vector(pos); jax.block_until_ready(out)
        t0 = time.time()
        for _ in range(10):
            out = f_vector(pos)
        jax.block_until_ready(out)
        t_vector = (time.time() - t0) / 10
        print(f"  1 fused vector gather:      {t_vector*1000:.2f} ms/call  (speedup {t_scalar/t_vector:.2f}x)")

    print("\n=== Same check for scatter: does scatter() already batch chunk_size-wise scan calls "
         "efficiently, and is the DEPOSIT (not gather) side also worth checking? ===")
    mesh0 = jnp.zeros(shape, dtype=jnp.float64)
    f_deposit = jax.jit(lambda p: scatter(mesh0, p, N_PART, RES_PM, BOXSIZE, dtype_num=64, worder=2))
    out_d = f_deposit(pos); jax.block_until_ready(out_d)
    t0 = time.time()
    for _ in range(10):
        out_d = f_deposit(pos)
    jax.block_until_ready(out_d)
    t_deposit = (time.time() - t0) / 10
    print(f"  1 scatter (deposit) call: {t_deposit*1000:.2f} ms/call")

    print(f"\n=== Summary (per-call, {N_PART} particles, RES_PM={RES_PM}) ===")
    print(f"  scatter (deposit):        {t_deposit*1000:.2f} ms")
    print(f"  gather x3 (current):      {t_scalar*1000:.2f} ms")
    if vector_gather_works:
        print(f"  gather x1 fused:          {t_vector*1000:.2f} ms")
    print(f"  ratio gather/scatter: {t_scalar/t_deposit:.2f}x")


if __name__ == "__main__":
    main()
