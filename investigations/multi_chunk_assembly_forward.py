"""The multi-chunk tiling assembly test, forward-field part (RESULTS.md, twenty-first session).
Assembles 8 independently-evolved tiled chunks (2x2x2 grid of L_core=1000, b=100, covering the
FULL L_super=2000 super-box exactly) and compares against the monolithic reference -- the actual
tiling claim, not a single-chunk-vs-reference test.

Comb diagnostic: L_super = 2*L_core exactly, so the chunk-periodicity wavenumber
2*pi/L_core = 2*k_F(super) is exactly the SECOND natural mode of the super-box's own discrete
k-grid (spacing k_F(super) = 2*pi/2000 = 0.00314). If chunk seams introduce coherent,
correlated-across-chunks error, it should show up as EXCESS power at EVEN harmonics of k_F(super)
(commensurate with the L_core=1000 chunk periodicity) relative to ODD harmonics (not commensurate)
in the residual (assembled - monolithic) field's own power spectrum.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics
from multi_chunk_tiling import chunk_bounds, run_open_buffered_subbox_general, BUF_CELLS, N_CHUNKS_PER_AXIS

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_SCIENCE_MAX = 0.1
K_F_SUPER = 2 * onp.pi / bwt.BOXSIZE_SUPER


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()

    print("=== monolithic reference ===")
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_mono = onp.asarray(scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER,
                                     bwt.BOXSIZE_SUPER, dtype_num=64, worder=2))

    assembled = onp.zeros((bwt.RES_SUPER,) * 3)
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(ix, iy, iz)
                print(f"=== chunk ({ix},{iy},{iz}): core=[{lo_x}:{hi_x})x[{lo_y}:{hi_y})x[{lo_z}:{hi_z}) ===")
                pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_general(
                    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                    lo_x - BUF_CELLS, hi_x + BUF_CELLS, lo_y - BUF_CELLS, hi_y + BUF_CELLS,
                    lo_z - BUF_CELLS, hi_z + BUF_CELLS)
                mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
                delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c,
                                                   dtype_num=64, worder=2))
                b = BUF_CELLS
                delta_c_core = delta_c_full[b:b + bwt.RES_SUB_CORE, b:b + bwt.RES_SUB_CORE, b:b + bwt.RES_SUB_CORE]
                assembled[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = delta_c_core

    rel_rms = float(onp.linalg.norm(assembled - delta_mono) / onp.linalg.norm(delta_mono))
    print(f"\nassembled vs monolithic: rel_rms = {rel_rms:.4f}")

    # 1. k-resolved r(k), amp_ratio, full box
    rows = kbinned_diagnostics(assembled, delta_mono, bwt.BOXSIZE_SUPER, bwt.RES_SUPER, K_SCIENCE_MAX, 100.0, n_bins=16)
    print(f"\nk-resolved 1-r(k), amp_ratio, ASSEMBLED vs MONOLITHIC, k<{K_SCIENCE_MAX}:")
    for r in rows:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:5d})  1-r={r['one_minus_r']:.5f}  amp_ratio={r['amp_ratio']:.4f}")
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
    print(f"  --> max(1-r) k<0.1: {max_1mr:.5f}   max|amp_ratio-1| k<0.1: {max_ampdev:.5f}")

    # 2. residual seam map: boundary planes (x=127/128, y=127/128, z=127/128) vs deep interior
    resid = assembled - delta_mono
    boundary_mask = onp.zeros_like(resid, dtype=bool)
    for plane in [127, 128]:
        boundary_mask[plane, :, :] = True
        boundary_mask[:, plane, :] = True
        boundary_mask[:, :, plane] = True
    interior_margin = 20
    ax = onp.arange(bwt.RES_SUPER)
    dist_to_seam = onp.minimum(onp.minimum(onp.abs(ax[:, None, None] - 127), onp.abs(ax[:, None, None] - 128)),
                               bwt.RES_SUPER)
    dist_to_seam_y = onp.minimum(onp.minimum(onp.abs(ax[None, :, None] - 127), onp.abs(ax[None, :, None] - 128)),
                                 bwt.RES_SUPER)
    dist_to_seam_z = onp.minimum(onp.minimum(onp.abs(ax[None, None, :] - 127), onp.abs(ax[None, None, :] - 128)),
                                 bwt.RES_SUPER)
    min_dist = onp.minimum(onp.minimum(dist_to_seam, dist_to_seam_y), dist_to_seam_z)
    near_seam_mask = min_dist <= 3
    deep_interior_mask = min_dist >= interior_margin

    rms_near_seam = float(onp.sqrt(onp.mean(resid[near_seam_mask] ** 2)))
    rms_deep_interior = float(onp.sqrt(onp.mean(resid[deep_interior_mask] ** 2)))
    rms_overall = float(onp.sqrt(onp.mean(resid ** 2)))
    print(f"\nresidual RMS: overall={rms_overall:.6e}  near-seam(<=3 cells)={rms_near_seam:.6e}  "
          f"deep-interior(>={interior_margin} cells)={rms_deep_interior:.6e}  "
          f"ratio(near-seam/deep-interior)={rms_near_seam/rms_deep_interior:.4f}")

    # 3. residual power spectrum -- comb check at even vs odd harmonics of k_F(super)
    fresid = onp.fft.fftn(resid)
    kfreq = onp.fft.fftfreq(bwt.RES_SUPER, d=bwt.BOXSIZE_SUPER / bwt.RES_SUPER) * 2 * onp.pi
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    power = onp.abs(fresid) ** 2

    print(f"\nresidual power spectrum at harmonics of k_F(super)={K_F_SUPER:.5f} "
          f"(EVEN n commensurate with L_core=1000 chunk periodicity):")
    comb_rows = []
    n_max = int(K_SCIENCE_MAX / K_F_SUPER) + 1
    for n in range(1, n_max + 1):
        k_target = n * K_F_SUPER
        shell = (k_mag >= k_target - 0.3 * K_F_SUPER) & (k_mag < k_target + 0.3 * K_F_SUPER)
        if shell.sum() == 0:
            continue
        mean_power = float(power[shell].mean())
        tag = "EVEN (comb)" if n % 2 == 0 else "odd"
        comb_rows.append({"n": n, "k": k_target, "mean_power": mean_power, "n_modes": int(shell.sum()), "parity": tag})
        print(f"  n={n:2d} (k={k_target:.4f}, {tag:12s}, n_modes={int(shell.sum()):5d})  mean_power={mean_power:.6e}")

    even_powers = [r["mean_power"] for r in comb_rows if r["n"] % 2 == 0]
    odd_powers = [r["mean_power"] for r in comb_rows if r["n"] % 2 == 1]
    print(f"\nmean power at EVEN harmonics (comb): {onp.mean(even_powers):.6e}")
    print(f"mean power at ODD harmonics (non-comb): {onp.mean(odd_powers):.6e}")
    print(f"ratio (even/odd): {onp.mean(even_powers)/onp.mean(odd_powers):.4f}")

    with open(RESULTS_DIR / "multi_chunk_assembly_forward.json", "w") as f:
        json.dump({"rel_rms": rel_rms, "rows_kresolved": rows, "max_1mr_science_band": max_1mr,
                  "max_ampdev_science_band": max_ampdev,
                  "rms_near_seam": rms_near_seam, "rms_deep_interior": rms_deep_interior,
                  "rms_overall": rms_overall, "comb_rows": comb_rows,
                  "even_odd_power_ratio": float(onp.mean(even_powers) / onp.mean(odd_powers))}, f, indent=2)


if __name__ == "__main__":
    main()
