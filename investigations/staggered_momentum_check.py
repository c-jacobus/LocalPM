"""Step 2b of the staggered vector-field task: does momentum conservation actually hold, to this
project's usual ~1e-16-1e-17 floor, for the staggered force -- the exact question the "eleventh
session" (RESULTS.md) left parked (measured ~4.5% residual there, diagnosed but not fixed)?

Sweeps the small combinatorial space the adjoint derivation (staggered_adjoint_check.py) actually
implies is worth checking: source kind (D_fwd vs D_bwd of delta_res) x gather shift sign (-1, +1)
-- 4 combinations, only one of which ("Design A": D_fwd source + shift_sign=-1) is the physically
correct registration; the other 3 are deliberate controls, exactly the discipline
`kernelsplit.assert_momentum_conserved`'s own docstring calls for ("Call this on any newly-
introduced force computation before trusting its dynamics").

Uses a small, fast, self-contained random test (no cosmology/DiscoDJ IC needed for this check --
`assert_momentum_conserved` only needs a realistic-shaped delta_res and particle positions) so this
runs in seconds, before committing to any real BullFrog dynamics.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from hyppm import hyperbolic, kernelsplit
from staggered_field_solver import staggered_source, staggered_acceleration, field_subcycle_stagg


def build_staggered_force(delta_res, pos, dx, boxsize, res_pm, n_part_tot, cs, tau, deta, m,
                          source_kind, shift_sign, dtype_num=64, worder=2):
    g_list = []
    for axis in range(3):
        source = staggered_source(delta_res, dx, axis, kind=source_kind)
        g0 = jnp.zeros_like(delta_res)
        g_prev0 = jnp.zeros_like(delta_res)
        g, _ = field_subcycle_stagg(g0, g_prev0, source, dx, deta, cs, tau, m)
        g_list.append(g)
    return staggered_acceleration(g_list, pos, dx, boxsize, res_pm, n_part_tot,
                                  shift_sign=shift_sign, dtype_num=dtype_num, worder=worder)


def main():
    res_pm = 24
    boxsize = 100.0
    dx = boxsize / res_pm
    n_part = 4000
    cs, tau = 1.0, 0.5
    deta = float(hyperbolic.max_stable_deta(dx, cs, safety=0.9))
    m = 15  # a handful of substeps -- enough that g is a genuine relaxation product, not just
            # a single Euler step, but this check doesn't need full elliptic convergence

    key = jax.random.PRNGKey(42)
    kp, kd = jax.random.split(key)
    pos = jax.random.uniform(kp, (n_part, 3), dtype=jnp.float64, minval=0.0, maxval=boxsize)

    mesh0 = jnp.zeros((res_pm,) * 3, dtype=jnp.float64)
    delta_res = scatter(mesh0, pos, n_part, res_pm, boxsize, dtype_num=64, worder=2)
    delta_res = delta_res - jnp.mean(delta_res)

    print(f"res_pm={res_pm}, boxsize={boxsize}, n_part={n_part}, m={m} substeps\n")
    print(f"{'source_kind':>12} {'shift_sign':>10} {'|mean(A)|/RMS(A)':>20}")
    results = {}
    for source_kind in ("fwd", "bwd"):
        for shift_sign in (-1, +1):
            A = build_staggered_force(delta_res, pos, dx, boxsize, res_pm, n_part, cs, tau, deta, m,
                                      source_kind, shift_sign)
            mean_A = jnp.mean(A, axis=0)
            rms_A = jnp.sqrt(jnp.mean(A ** 2))
            ratio = float(jnp.linalg.norm(mean_A) / (rms_A + 1e-300))
            results[(source_kind, shift_sign)] = ratio
            print(f"{source_kind:>12} {shift_sign:>10} {ratio:>20.6e}")

    print("\nDesign A (fwd, -1) is the physically-correct registration (array index i <-> "
          "position (i+0.5)*dx for D_fwd's own convention, so gather must query at pos-0.5dx).")
    print(f"Design A ratio: {results[('fwd', -1)]:.6e}")
    print(f"Design B (bwd, +1) mirror-image ratio: {results[('bwd', +1)]:.6e}")
    print(f"Wrong-sign controls: (fwd,+1)={results[('fwd', +1)]:.6e}, (bwd,-1)={results[('bwd', -1)]:.6e}")

    # Also compare directly against the co-located baseline's own floor, for scale.
    from hyppm.operators import gradient
    phi0 = jnp.zeros_like(delta_res)
    phi, _ = field_subcycle_stagg(phi0, phi0, delta_res, dx, deta, cs, tau, m)
    acc_grid = [-gradient(phi, dx, axis=ax) for ax in range(3)]
    from discodj.core.scatter_and_gather import gather
    A_colocated = jnp.stack([gather(acc_grid[ax], pos, n_part_tot=n_part, res=res_pm, boxsize=boxsize,
                                    dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    ratio_colocated = kernelsplit.assert_momentum_conserved(A_colocated, tol=1.0, label="colocated baseline")
    print(f"\nCo-located baseline (short_range_acceleration-equivalent) ratio: {ratio_colocated:.6e}  "
          f"(this project's usual momentum-conservation floor)")


if __name__ == "__main__":
    main()
