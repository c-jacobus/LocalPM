"""Session-2 follow-up critique: the CIC-control run (NO adaptive kernel at all) STILL shows a
growing |mean(A)|/RMS(A) drift (2.2e-9 at step 0 -> 1.05e-5 at step 15) -- ruling out kernel
translation-invariance as the explanation (there is no kernel here). Tests whether this is a
MEASUREMENT-PRECISION artifact: `run_no_split_adaptive_softening.py`'s own momentum check does
`jnp.mean(A_mid, axis=0)` / `jnp.sqrt(jnp.mean(A_mid**2))` directly on a float32 (134M,3) array,
UNLIKE `stencil_pm_driver_gated.py`'s own more careful float64-accumulated version -- and per-
particle force magnitude becomes increasingly SKEWED (a few huge cluster-core values, many tiny
values) as structure collapses, exactly the regime where naive float32 summation loses precision.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

rng = onp.random.default_rng(0)
n = 134_217_728  # the real production particle count

def draw_uniform():
    return rng.normal(size=(n, 3)).astype(onp.float32)


def draw_skewed():
    base = rng.standard_normal(size=(n, 3))
    scale = onp.exp(rng.normal(scale=2.5, size=(n, 1)))
    return (base * scale).astype(onp.float32)


for label, draw in [
    ("uniform (mild dynamic range)", draw_uniform),
    ("lognormal (collapsed, skewed, matches late-time force statistics)", draw_skewed),
]:
    A = draw().astype(onp.float32)
    A = A - A.mean(axis=0, dtype=onp.float64)  # force the TRUE mean to be exactly zero (float64
                                               # reference), so any nonzero MEASURED mean below is
                                               # purely a measurement/summation artifact.
    A32 = jnp.asarray(A, dtype=jnp.float32)
    A64 = jnp.asarray(A, dtype=jnp.float64)

    mean32 = jnp.mean(A32, axis=0); rms32 = jnp.sqrt(jnp.mean(A32 ** 2))
    ratio32 = float(jnp.linalg.norm(mean32) / rms32)

    mean64 = jnp.mean(A64, axis=0); rms64 = jnp.sqrt(jnp.mean(A64 ** 2))
    ratio64 = float(jnp.linalg.norm(mean64) / rms64)

    # the careful pattern `stencil_pm_driver_gated.py` uses: SUM in float64, divide by n.
    sum_A64 = jnp.sum(A32.astype(jnp.float64), axis=0)
    sum_A2_64 = jnp.sum(A32.astype(jnp.float64) ** 2)
    mean_careful = sum_A64 / n
    rms_careful = jnp.sqrt(sum_A2_64 / (n * 3))
    ratio_careful = float(jnp.linalg.norm(mean_careful) / rms_careful)

    print(f"\n[{label}]")
    print(f"  float32 jnp.mean directly:            ratio = {ratio32:.3e}")
    print(f"  float64 jnp.mean directly:             ratio = {ratio64:.3e}")
    print(f"  float32 data, float64 SUM (careful):   ratio = {ratio_careful:.3e}")

print("\nDONE")
