"""Profile the res_pm=768/res_particle=384 memory wall directly, per critique follow-up: neither
`jax.lax.scan` (mesh-temporal duplication fix) nor `chunk_size` (scatter/gather workspace fix),
separately or combined, reduced the ~57GB requirement at all -- the original "6 unrolled mesh
copies" diagnosis is retracted. This uses the project's own established `jax.jit(f).lower().
compile().memory_analysis()` technique (CLAUDE.md, "efficiency-gap follow-up") to get a real
breakdown WITHOUT executing (compile-only, so it doesn't itself OOM) -- and an ablation (drop
scatter, drop gather, drop the field-solve substep loop, one at a time) to isolate which piece's
absence actually shrinks the compiled memory estimate, mirroring `profile_no_split_components.py`'s
own established methodology at the fiducial resolution.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, hyperbolic
from hyppm.operators import apply_laplacian, gradient

from composite_ratio_refit_general import refit_composite_ratio
from run_no_split_production_scan import field_subcycle_masked

RES_PM = 768
BOXSIZE = 2000.0
N_PART_TOT = 384 ** 3
DX = BOXSIZE / RES_PM
CS = 1.0
N_BULLFROG_STEPS = 6
DETA = 0.05
M = 500  # representative substep count, order-of-magnitude matching this project's own CFL
DTYPE = jnp.float64
SHAPE = (RES_PM,) * 3

c0, c1, c2 = (float(x) for x in refit_composite_ratio(RES_PM, BOXSIZE))


def report(name, fn, *args):
    t0 = time.time()
    lowered = jax.jit(fn).lower(*args)
    compiled = lowered.compile()
    t1 = time.time()
    ma = compiled.memory_analysis()
    total_gib = (ma.argument_size_in_bytes + ma.temp_size_in_bytes + ma.output_size_in_bytes) / 2**30
    print(f"{name:>28s}: temp={ma.temp_size_in_bytes/2**30:8.3f} GiB  "
         f"arg={ma.argument_size_in_bytes/2**30:8.3f} GiB  "
         f"out={ma.output_size_in_bytes/2**30:8.3f} GiB  "
         f"generated_code={ma.generated_code_size_in_bytes/2**20:8.1f} MiB  "
         f"total~{total_gib:8.3f} GiB  compile_time={t1-t0:.1f}s", flush=True)
    return ma


def make_x_pi():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (N_PART_TOT, 3), dtype=DTYPE) * BOXSIZE
    pi = jnp.zeros((N_PART_TOT, 3), dtype=DTYPE)
    return x, pi


def full_step(x, pi, phi, phi_prev):
    """One BullFrog step's worth of work (scatter + field_subcycle_masked + corrected
    acceleration + gather), matching `_build_scan_loop`'s own `step_body` exactly, but as a
    standalone function so it (and each ablation below) can be compiled and inspected in
    isolation."""
    x_mid = x + 0.3 * pi
    mesh0 = jnp.zeros(SHAPE, dtype=DTYPE)
    delta_actual = scatter(mesh0, x_mid, N_PART_TOT, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    phi, phi_prev = field_subcycle_masked(phi, phi_prev, delta_actual, DX, DETA, CS, 1.0, M, M)
    Ls = apply_laplacian(delta_actual, DX)
    phi_corrected = c0 * phi + c1 * delta_actual + c2 * Ls
    acc_grid = [-gradient(phi_corrected, DX, axis=ax) for ax in range(3)]
    A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=N_PART_TOT, res=RES_PM,
                              boxsize=BOXSIZE, dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    pi1 = 0.9 * pi + 0.1 * A_mid
    x1 = x_mid + 0.3 * pi1
    return x1, pi1, phi, phi_prev


def no_scatter_step(x, pi, phi, phi_prev):
    """Ablation: skip scatter, feed field_subcycle a FIXED (already-mesh-shaped) delta instead."""
    x_mid = x + 0.3 * pi
    delta_actual = phi * 0 + 1.0  # same shape/dtype, no scatter call
    phi, phi_prev = field_subcycle_masked(phi, phi_prev, delta_actual, DX, DETA, CS, 1.0, M, M)
    Ls = apply_laplacian(delta_actual, DX)
    phi_corrected = c0 * phi + c1 * delta_actual + c2 * Ls
    acc_grid = [-gradient(phi_corrected, DX, axis=ax) for ax in range(3)]
    A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=N_PART_TOT, res=RES_PM,
                              boxsize=BOXSIZE, dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    pi1 = 0.9 * pi + 0.1 * A_mid
    x1 = x_mid + 0.3 * pi1
    return x1, pi1, phi, phi_prev


def no_gather_step(x, pi, phi, phi_prev):
    """Ablation: skip gather, use a fixed acceleration instead."""
    x_mid = x + 0.3 * pi
    mesh0 = jnp.zeros(SHAPE, dtype=DTYPE)
    delta_actual = scatter(mesh0, x_mid, N_PART_TOT, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    phi, phi_prev = field_subcycle_masked(phi, phi_prev, delta_actual, DX, DETA, CS, 1.0, M, M)
    A_mid = jnp.zeros_like(x)
    pi1 = 0.9 * pi + 0.1 * A_mid
    x1 = x_mid + 0.3 * pi1
    return x1, pi1, phi, phi_prev


def no_subcycle_step(x, pi, phi, phi_prev):
    """Ablation: skip field_subcycle_masked entirely (phi, phi_prev pass through unchanged)."""
    x_mid = x + 0.3 * pi
    mesh0 = jnp.zeros(SHAPE, dtype=DTYPE)
    delta_actual = scatter(mesh0, x_mid, N_PART_TOT, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    Ls = apply_laplacian(delta_actual, DX)
    phi_corrected = c0 * phi + c1 * delta_actual + c2 * Ls
    acc_grid = [-gradient(phi_corrected, DX, axis=ax) for ax in range(3)]
    A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=N_PART_TOT, res=RES_PM,
                              boxsize=BOXSIZE, dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    pi1 = 0.9 * pi + 0.1 * A_mid
    x1 = x_mid + 0.3 * pi1
    return x1, pi1, phi, phi_prev


def make_full_step_unroll(unroll_val):
    def f(x, pi, phi, phi_prev):
        x_mid = x + 0.3 * pi
        mesh0 = jnp.zeros(SHAPE, dtype=DTYPE)
        delta_actual = scatter(mesh0, x_mid, N_PART_TOT, RES_PM, BOXSIZE, dtype_num=64, worder=2)
        phi2, phi_prev2 = field_subcycle_masked(phi, phi_prev, delta_actual, DX, DETA, CS, 1.0, M, M,
                                                unroll=unroll_val)
        Ls = apply_laplacian(delta_actual, DX)
        phi_corrected = c0 * phi2 + c1 * delta_actual + c2 * Ls
        acc_grid = [-gradient(phi_corrected, DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=N_PART_TOT, res=RES_PM,
                                  boxsize=BOXSIZE, dtype_num=64, worder=2) for ax in range(3)], axis=-1)
        pi1 = 0.9 * pi + 0.1 * A_mid
        x1 = x_mid + 0.3 * pi1
        return x1, pi1, phi2, phi_prev2
    return f


def no_correction_step(x, pi, phi, phi_prev):
    """Ablation: skip the composite correction (c1/c2 terms + apply_laplacian), plain phi gradient."""
    x_mid = x + 0.3 * pi
    mesh0 = jnp.zeros(SHAPE, dtype=DTYPE)
    delta_actual = scatter(mesh0, x_mid, N_PART_TOT, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    phi, phi_prev = field_subcycle_masked(phi, phi_prev, delta_actual, DX, DETA, CS, 1.0, M, M)
    acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
    A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=N_PART_TOT, res=RES_PM,
                              boxsize=BOXSIZE, dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    pi1 = 0.9 * pi + 0.1 * A_mid
    x1 = x_mid + 0.3 * pi1
    return x1, pi1, phi, phi_prev


def main():
    x, pi = make_x_pi()
    phi = jnp.zeros(SHAPE, dtype=DTYPE)
    phi_prev = phi

    print(f"=== res_pm={RES_PM}, n_part_tot={N_PART_TOT}, mesh array size = "
         f"{RES_PM**3*8/2**30:.3f} GiB each ===", flush=True)

    report("FULL (one BullFrog step)", full_step, x, pi, phi, phi_prev)
    for u in (1, 2, 4, 8):
        report(f"FULL, subcycle unroll={u}", make_full_step_unroll(u), x, pi, phi, phi_prev)
    report("no scatter", no_scatter_step, x, pi, phi, phi_prev)
    report("no gather", no_gather_step, x, pi, phi, phi_prev)
    report("no field_subcycle", no_subcycle_step, x, pi, phi, phi_prev)
    report("no composite correction", no_correction_step, x, pi, phi, phi_prev)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
