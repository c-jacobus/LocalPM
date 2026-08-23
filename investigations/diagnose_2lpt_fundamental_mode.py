"""Direct test of the "wavelength exceeds chunk size" hypothesis for the res_super=512 low-k P(k)
anomaly (this session, continuing RESULTS.md's twenty-second/twenty-third sessions): the mode at
k_F(super) has wavelength EQUAL TO THE FULL BOX -- larger than any single 500 Mpc/h chunk. A
chunk's own local N-body dynamics can only correctly evolve modes with wavelength <~ its own
extent; anything larger enters ONLY through the 2LPT-predicted ghost boundary values. So this
mode's accuracy in the ASSEMBLED reconstruction should be bounded by bare 2LPT's own accuracy
relative to the true (full N-body) field, AT z=0, AT THIS SPECIFIC k -- independent of chunking,
zero-mode projection, or any other per-chunk machinery.

Tests this directly: build the bare 2LPT-predicted density field at a=1 (identical mechanism to
`checkpointed_multi_chunk.py`'s own ghost computation, done here at z=0 for the WHOLE super-box)
and compare its P(k)/r(k) against the TRUE monolithic N-body reference, at and near k_F. Cheap: no
new N-body dynamics, just one CIC deposit of an analytic displacement field.
"""
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
from hyppm import forcesplit, diagnostics
from discodj.core.scatter_and_gather import scatter


def main(tag, res_super):
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(tag)
    boxsize_super = mcrs.BOXSIZE_TARGET

    q_full = q_grid.reshape(-1, 3)
    gp_full = grad_phi_ini_grid.reshape(-1, 3)
    gm_full = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full.shape[0]

    D_final = float(forcesplit.growth_D(cosmo, 1.0))
    E_final = float(forcesplit.growth_E(cosmo, 1.0))
    print(f"D(a=1)={D_final:.6f}  E(a=1)={E_final:.6f}")

    x_2lpt_full = q_full + forcesplit.psi_2lpt(D_final, E_final, gp_full, gm_full)
    mesh0 = jnp.zeros((res_super,) * 3, dtype=jnp.float64)
    delta_2lpt = onp.asarray(scatter(mesh0, x_2lpt_full, n_part_full, res_super, boxsize_super,
                                     dtype_num=64, worder=2))

    delta_mono = onp.load(mcrs.CACHE_DIR / f"mono_{tag}.npy")

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(
        jnp.asarray(delta_2lpt), jnp.asarray(delta_mono), boxsize_super)
    k_t, p_2lpt, n_modes_t = diagnostics.power_spectrum(jnp.asarray(delta_2lpt), boxsize_super)
    _, p_mono, _ = diagnostics.power_spectrum(jnp.asarray(delta_mono), boxsize_super)

    k_r, r_k, n_modes_r = onp.asarray(k_r), onp.asarray(r_k), onp.asarray(n_modes_r)
    k_t, p_2lpt, p_mono, n_modes_t = onp.asarray(k_t), onp.asarray(p_2lpt), onp.asarray(p_mono), onp.asarray(n_modes_t)

    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_2lpt / p_mono

    valid = n_modes_t > 0
    print(f"\n2LPT (bare, z=0) vs TRUE monolithic N-body reference, tag={tag}:")
    print(f"{'k':>10} {'n_modes':>8} {'1-r(k)':>12} {'P_2lpt/P_mono':>14}")
    for i in range(len(k_t)):
        if not valid[i] or k_t[i] > 0.06:
            continue
        print(f"{k_t[i]:>10.5f} {n_modes_t[i]:>8} {(1-r_k[i]):>12.4e} {t_k[i]:>14.4f}")

    lowest = int(onp.argmax(valid))
    print(f"\nAt the lowest mode (k={k_t[lowest]:.5f}): P_2lpt/P_mono = {t_k[lowest]:.4f}  "
         f"(implied gain error: {(t_k[lowest]-1)*100:.1f}%)")
    print(f"For comparison, the ASSEMBLED/TILED reconstruction's own P_ratio there (from the "
         f"seed-check run) was measured separately -- compare by eye against this bare-2LPT number.")


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "512_seed1"
    res_super = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    main(tag, res_super)
