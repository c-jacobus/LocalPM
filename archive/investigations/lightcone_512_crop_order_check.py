"""Task #100 of the RES_SUB_CORE=512 P(k)/r(k) comparison investigation: quantify the
"crop-then-2LPT vs 2LPT-then-crop" systematic for THIS specific extraction (core region
[OFFSET:OFFSET+512) on each axis of the RES_SUPER=692 super-box), before trusting a
phi-injection-built fresh res=512 DiscoDJ reference for the final P(k)/r(k) comparison.

Method: crop the super-box's own real-space linear potential (`phi_super`, recovered via
`DiscoDJ.phi_ini` from a from-scratch rebuild of the cached `with_ics()` step -- task #99,
verified to reproduce the cached `q_grid` before this script is trusted) to the pure core region
(no buffer), inject it into a FRESH res=512/boxsize=1000 DiscoDJ via the official
`with_external_ics(phi=...)` API (validated bit-identical at tiny scale, task #98), run
`with_lpt(n_order=2, exact_growth=True)` on it, and compare its own `q`/`psi_1`/`psi_2_ex` against
the ALREADY-CROPPED `q_local_core`/`gp_local_core`/`gm_local_core` (plain numpy slice of the cached
super-box kernels, no wraparound needed since the core sits entirely inside [0, RES_SUPER)).

This project's own established precedent (25th session, non-lightcone multi-chunk work) found this
systematic to be small (~2e-6 in 1-r(k) at k_F) for bare 2LPT -- this script gets a DIRECT number
for this specific crop, both as a real-space max-diff AND (per this project's own k-resolved-only
accuracy rule) as a 1-r(k)/P_ratio(k) comparison of the resulting linearly-extrapolated density
field.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import forcesplit, diagnostics

from lightcone_extract_512 import (
    build_and_cache_super_box_ic, RES_SUPER, OFFSET, RES_SUB_CORE, DX, A_INI, COSMO_KWARGS,
    CACHE_DIR,
)

PHI_SUPER_PATH = CACHE_DIR / "phi_super_res692.npy"
BOXSIZE_CORE = 1000.0


def main():
    t0 = time.time()
    print("loading cached super-box kernels + phi_super...", flush=True)
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    phi_super = onp.load(PHI_SUPER_PATH)
    print(f"... loaded, phi_super.shape={phi_super.shape}, {time.time()-t0:.1f}s", flush=True)

    lo, hi = OFFSET, OFFSET + RES_SUB_CORE
    assert hi <= RES_SUPER, "core region must not wrap for this plain-slice extraction"

    # "2LPT-then-crop": already-cropped fine kernels, core only (no buffer), local coordinates.
    q_local_core = q_grid[lo:hi, lo:hi, lo:hi, :].copy()
    q_local_core[..., 0] -= lo * DX
    q_local_core[..., 1] -= lo * DX
    q_local_core[..., 2] -= lo * DX
    q_local_core = q_local_core.reshape(-1, 3)
    gp_local_core = gp_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    gm_local_core = gm_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    print(f"... 2LPT-then-crop kernels ready, q_local_core.shape={q_local_core.shape}", flush=True)

    # "crop-then-2LPT": crop phi first, then run a FRESH, independent 2LPT solve on the smaller
    # periodic domain via the validated with_external_ics(phi=...) injection.
    phi_core = onp.asarray(phi_super[lo:hi, lo:hi, lo:hi])
    t1 = time.time()
    with jax.default_device(jax.devices("cpu")[0]):
        dj_core = DiscoDJ(dim=3, res=RES_SUB_CORE, boxsize=BOXSIZE_CORE, cosmo=COSMO_KWARGS,
                          precision="double")
        dj_core = (dj_core.with_timetables()
                   .with_linear_ps(transfer_function="Eisenstein-Hu")
                   .with_external_ics(phi=jnp.asarray(phi_core))
                   .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
        q_ext = onp.asarray(dj_core.q).reshape(-1, 3)
        gp_ext, gm_ext = forcesplit.extract_kernels(dj_core._lpt.psi)
        gp_ext = onp.asarray(gp_ext).reshape(-1, 3)
        gm_ext = onp.asarray(gm_ext).reshape(-1, 3)
    print(f"... crop-then-2LPT dj_core built in {time.time()-t1:.1f}s, q_ext.shape={q_ext.shape}",
         flush=True)

    diff_q = onp.abs(q_ext - q_local_core)
    diff_gp = onp.abs(gp_ext - gp_local_core)
    diff_gm = onp.abs(gm_ext - gm_local_core)
    print(f"max|diff q|  = {diff_q.max():.6e}  (max|q_local_core|={onp.abs(q_local_core).max():.4f})")
    print(f"max|diff gp| = {diff_gp.max():.6e}  (max|gp_local_core|={onp.abs(gp_local_core).max():.4f})")
    print(f"max|diff gm| = {diff_gm.max():.6e}  (max|gm_local_core|={onp.abs(gm_local_core).max():.4f})")
    print(f"mean|diff q| = {diff_q.mean():.6e}, mean|diff gp|={diff_gp.mean():.6e}, "
         f"mean|diff gm|={diff_gm.mean():.6e}")

    # k-resolved comparison (this project's own non-negotiable: real-space scalars are diagnostics
    # only). Build the linear (a_ini) Eulerian density each kernel set implies and compare P(k)/r(k).
    from discodj.core.scatter_and_gather import scatter

    D_i = float(forcesplit.growth_D(dj_core.cosmo, A_INI))
    E_i = float(forcesplit.growth_E(dj_core.cosmo, A_INI))

    x_2lpt = q_local_core + D_i * gp_local_core + E_i * gm_local_core
    x_ext = q_ext + D_i * gp_ext + E_i * gm_ext

    mesh0 = jnp.zeros((RES_SUB_CORE,) * 3, dtype=jnp.float64)
    n_part = x_2lpt.shape[0]
    delta_2lpt = scatter(mesh0, jnp.asarray(x_2lpt), n_part, RES_SUB_CORE, BOXSIZE_CORE,
                        dtype_num=64, worder=2, chunk_size=RES_SUB_CORE ** 2)
    delta_ext = scatter(mesh0, jnp.asarray(x_ext), n_part, RES_SUB_CORE, BOXSIZE_CORE,
                       dtype_num=64, worder=2, chunk_size=RES_SUB_CORE ** 2)

    k, r_k, n_modes = diagnostics.cross_correlation_coefficient(delta_2lpt, delta_ext, BOXSIZE_CORE)
    k_arr, p_2lpt, _ = diagnostics.power_spectrum(delta_2lpt, BOXSIZE_CORE)
    _, p_ext, _ = diagnostics.power_spectrum(delta_ext, BOXSIZE_CORE)
    k_arr = onp.asarray(k_arr); r_k = onp.asarray(r_k); n_modes = onp.asarray(n_modes)
    p_2lpt = onp.asarray(p_2lpt); p_ext = onp.asarray(p_ext)

    K_F = 2 * onp.pi / BOXSIZE_CORE
    valid = (n_modes > 0) & (k_arr <= 0.1)
    print(f"\nk<=0.1 science band: max(1-r)={onp.max(1 - r_k[valid]):.3e}, "
         f"max|P_ratio-1|={onp.max(onp.abs(p_ext[valid]/onp.where(p_2lpt[valid]>0,p_2lpt[valid],onp.nan) - 1)):.3e}")
    i_kf = onp.argmin(onp.abs(k_arr - K_F))
    print(f"at k~k_F={K_F:.5f}: k={k_arr[i_kf]:.5f}, 1-r={1-r_k[i_kf]:.3e}, "
         f"P_ratio={p_ext[i_kf]/p_2lpt[i_kf]:.6f}")

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    print("DONE")


if __name__ == "__main__":
    main()
