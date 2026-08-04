"""Error bars for the multi-chunk tiling assembly test via multiple IC realizations (RESULTS.md,
twenty-first session continuation). The decisive forward-assembly result (assembled rel_rms=0.088,
k-resolved max(1-r)=0.00073, seam ratio=1.47, comb even/odd ratio=0.90) was measured on a SINGLE
realization (seed=0) -- this session's own standing caveat on every number reported. Reruns the
identical test (`multi_chunk_assembly_forward.py`'s own logic, unmodified) at seed in {1, 2},
without touching `buffer_width_test.py` (SEED=0 is relied on by many other scripts/committed gate
results) -- duplicates just the ~10-line IC-generation call with a parameterized seed instead.

Forward-only (no jax.grad) -- confirmed safe on an 11GB GPU (the gradient assembly needs >16GB
and is out of scope for this node; see RESULTS.md for that finding).
"""
import json
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics
from multi_chunk_tiling import chunk_bounds, run_open_buffered_subbox_general, BUF_CELLS, N_CHUNKS_PER_AXIS

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_SCIENCE_MAX = 0.1
K_F_SUPER = 2 * onp.pi / bwt.BOXSIZE_SUPER


def build_super_box_seeded(seed):
    """Identical to buffer_width_test.build_super_box, parameterized by seed. Duplicated (not
    imported+monkeypatched) so SEED=0 in buffer_width_test.py -- relied on by many other scripts
    and committed gate results -- is never touched."""
    dj = DiscoDJ(dim=3, res=bwt.RES_SUPER, boxsize=bwt.BOXSIZE_SUPER, cosmo=bwt.COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=seed, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q_grid = jnp.asarray(dj.q)
    grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
    if q_grid.ndim == 2:
        q_grid = q_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
        grad_phi_ini_grid = grad_phi_ini_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
        grad_inv_mu2_grid = grad_inv_mu2_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    return cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid


def run_one_seed(seed):
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = build_super_box_seeded(seed)

    print(f"=== seed {seed}: monolithic reference ===")
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_mono = onp.asarray(scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER,
                                     bwt.BOXSIZE_SUPER, dtype_num=64, worder=2))

    assembled = onp.zeros((bwt.RES_SUPER,) * 3)
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(ix, iy, iz)
                print(f"=== seed {seed}: chunk ({ix},{iy},{iz}) ===")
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

    rows = kbinned_diagnostics(assembled, delta_mono, bwt.BOXSIZE_SUPER, bwt.RES_SUPER, K_SCIENCE_MAX, 100.0, n_bins=16)
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)

    resid = assembled - delta_mono
    ax = onp.arange(bwt.RES_SUPER)
    dist_to_seam = onp.minimum(onp.minimum(onp.abs(ax[:, None, None] - 127), onp.abs(ax[:, None, None] - 128)),
                               bwt.RES_SUPER)
    dist_to_seam_y = onp.minimum(onp.minimum(onp.abs(ax[None, :, None] - 127), onp.abs(ax[None, :, None] - 128)),
                                 bwt.RES_SUPER)
    dist_to_seam_z = onp.minimum(onp.minimum(onp.abs(ax[None, None, :] - 127), onp.abs(ax[None, None, :] - 128)),
                                 bwt.RES_SUPER)
    min_dist = onp.minimum(onp.minimum(dist_to_seam, dist_to_seam_y), dist_to_seam_z)
    near_seam_mask = min_dist <= 3
    deep_interior_mask = min_dist >= 20
    rms_near_seam = float(onp.sqrt(onp.mean(resid[near_seam_mask] ** 2)))
    rms_deep_interior = float(onp.sqrt(onp.mean(resid[deep_interior_mask] ** 2)))
    rms_overall = float(onp.sqrt(onp.mean(resid ** 2)))
    seam_ratio = rms_near_seam / rms_deep_interior

    fresid = onp.fft.fftn(resid)
    kfreq = onp.fft.fftfreq(bwt.RES_SUPER, d=bwt.BOXSIZE_SUPER / bwt.RES_SUPER) * 2 * onp.pi
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    power = onp.abs(fresid) ** 2
    n_max = int(K_SCIENCE_MAX / K_F_SUPER) + 1
    even_powers, odd_powers = [], []
    for n in range(1, n_max + 1):
        k_target = n * K_F_SUPER
        shell = (k_mag >= k_target - 0.3 * K_F_SUPER) & (k_mag < k_target + 0.3 * K_F_SUPER)
        if shell.sum() == 0:
            continue
        mean_power = float(power[shell].mean())
        (even_powers if n % 2 == 0 else odd_powers).append(mean_power)
    even_odd_ratio = float(onp.mean(even_powers) / onp.mean(odd_powers))

    result = {"seed": seed, "rel_rms": rel_rms, "max_1mr_science_band": max_1mr,
             "max_ampdev_science_band": max_ampdev, "rms_near_seam": rms_near_seam,
             "rms_deep_interior": rms_deep_interior, "rms_overall": rms_overall,
             "seam_ratio": seam_ratio, "even_odd_power_ratio": even_odd_ratio}
    print(f"\nseed {seed} summary: rel_rms={rel_rms:.4f}  max(1-r)={max_1mr:.5f}  "
          f"max|amp-1|={max_ampdev:.5f}  seam_ratio={seam_ratio:.4f}  even/odd={even_odd_ratio:.4f}")
    return result


def main():
    seed = int(sys.argv[1])
    result = run_one_seed(seed)
    with open(RESULTS_DIR / f"multi_chunk_seed_scan_seed{seed}.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
