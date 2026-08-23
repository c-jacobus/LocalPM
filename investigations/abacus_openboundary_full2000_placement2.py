"""Second, independent 500 Mpc/h core placement within the SAME already-built RES_SUPER=576 native
super-box, to test whether the fundamental-mode r(k) residual found in
`abacus_matched_ic_500mpc_openboundary_full2000.py` (k=0.0172, only 17 modes, r~0.97-0.98,
P_ratio~0.80-0.83, unmoved by shell width or super-box size) is genuine sample variance at that low
a mode count, or a reproducible bias. Reuses the cached `full_kernels_res576.npz` (no need to
rebuild q/psi_1) -- only a different lo/hi window (core index [144,288), i.e. physical position
[500,1000) Mpc/h of the real box, vs the first test's own [0,144)/[0,500) corner) and a matching
offset-aware ground truth crop (`abacus_ground_truth_offset.py`).
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from abacus_matched_ic_500mpc import DX, COSMO_KWARGS, deconvolve
from abacus_matched_ic_500mpc_openboundary_full2000 import (
    RES_CORE, BUF_CELLS, BOXSIZE_CORE, RES_LOCAL, RES_SUPER, BOXSIZE_SUPER, N_CHUNKS_GHOST,
    patch_bwt, build_full_kernels)
from abacus_ground_truth_offset import build_ground_truth_offset
from abacus_openboundary_inflow_core import run_open_buffered_subbox_inflow_checkpointed
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_ob_full2000")

CORE_IDX_OFFSET = 144  # core occupies grid index [144, 288) -- physical [500, 1000) Mpc/h
OFFSET_MPC = CORE_IDX_OFFSET * DX
SHELL_WIDTH = 10


def main():
    t0 = time.time()
    patch_bwt()
    print(f"=== Second core placement: grid index [{CORE_IDX_OFFSET},{CORE_IDX_OFFSET+RES_CORE}), "
         f"physical [{OFFSET_MPC:.2f},{OFFSET_MPC+BOXSIZE_CORE:.2f}) Mpc/h, shell_width={SHELL_WIDTH} "
         f"===", flush=True)

    q, grad_phi_ini, grad_inv_mu2 = build_full_kernels()
    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS,
                        precision="double").with_timetables())
    cosmo = dj_cosmo.cosmo

    lo, hi = CORE_IDX_OFFSET - BUF_CELLS, CORE_IDX_OFFSET + RES_CORE + BUF_CELLS
    print(f"lo={lo} hi={hi} (no wraparound needed, comfortably within [0,{RES_SUPER}))", flush=True)

    out_path_pos = CACHE_DIR / f"pos_local_placement2_sw{SHELL_WIDTH}.npz"
    if out_path_pos.exists():
        print(f"[cache hit] {out_path_pos}", flush=True)
        pos_local = onp.load(out_path_pos)["pos_local"]
    else:
        t1 = time.time()
        pos_local, n_part_local_ret, boxsize_local_ret, res_local_ret = \
            run_open_buffered_subbox_inflow_checkpointed(
                cosmo, jnp.asarray(q, dtype=jnp.float64), jnp.asarray(grad_phi_ini, dtype=jnp.float64),
                jnp.asarray(grad_inv_mu2, dtype=jnp.float64), lo, hi, shell_width=SHELL_WIDTH,
                n_chunks_ghost=N_CHUNKS_GHOST, apply_correction=True,
                warm_start_predictor="growth_scaled", warmstart_step0=1000, warmstart_per_step=0)
        pos_local = onp.asarray(pos_local)
        print(f"n_part_local={n_part_local_ret} res_local={res_local_ret} ({time.time()-t1:.1f}s)",
             flush=True)
        onp.savez(out_path_pos, pos_local=pos_local.astype(onp.float32))

    delta_gt, P_shot_gt, n_eff = build_ground_truth_offset(RES_CORE, BOXSIZE_CORE, OFFSET_MPC)
    print(f"ground truth (offset={OFFSET_MPC:.1f} Mpc/h) ready, {time.time()-t0:.1f}s", flush=True)

    core_mask_3d = onp.zeros((RES_LOCAL,) * 3, dtype=bool)
    core_mask_3d[BUF_CELLS:BUF_CELLS + RES_CORE, BUF_CELLS:BUF_CELLS + RES_CORE,
                BUF_CELLS:BUF_CELLS + RES_CORE] = True
    pos_core = pos_local[core_mask_3d.ravel()].astype(onp.float64)
    # local mesh spans global index [lo, hi) = [CORE_IDX_OFFSET-BUF, CORE_IDX_OFFSET+RES_CORE+BUF);
    # shift local coordinate back to the GLOBAL physical frame, then to [0, BOXSIZE_CORE) relative
    # to this core's own corner (subtract OFFSET_MPC, matching the ground truth's own convention).
    pos_core_global = pos_core + lo * DX - OFFSET_MPC
    pos_core_global = onp.mod(pos_core_global, BOXSIZE_CORE)

    mesh0 = jnp.zeros((RES_CORE,) * 3, dtype=jnp.float64)
    delta_final = onp.asarray(scatter(mesh0, jnp.asarray(pos_core_global), pos_core_global.shape[0],
                                     RES_CORE, BOXSIZE_CORE, dtype_num=64, worder=2))
    P_shot = BOXSIZE_CORE ** 3 / pos_core_global.shape[0]
    delta_deconv = deconvolve(delta_final, BOXSIZE_CORE, RES_CORE)
    delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE_CORE, RES_CORE)

    n_bins = RES_CORE // 2
    k_c, P_o, nm1 = power_spectrum(delta_deconv, BOXSIZE_CORE, n_bins=n_bins)
    _, P_gt, nm2 = power_spectrum(delta_gt_deconv, BOXSIZE_CORE, n_bins=n_bins)
    _, C, _ = cross_power_spectrum(delta_deconv, delta_gt_deconv, BOXSIZE_CORE, n_bins=n_bins)
    P_o_s = P_o - P_shot
    P_gt_s = P_gt - P_shot_gt
    r_k = C / onp.sqrt(onp.clip(P_o_s * P_gt_s, 1e-300, None))
    P_ratio = onp.where(P_gt_s > 0, P_o_s / P_gt_s, onp.nan)
    valid = (nm1 > 0) & (nm2 > 0)

    mask_sci = valid & (k_c <= 0.1)
    mask_07 = valid & (k_c <= 0.7)
    print(f"\n=== Placement 2 (physical [{OFFSET_MPC:.0f},{OFFSET_MPC+BOXSIZE_CORE:.0f}) Mpc/h), "
         f"shell_width={SHELL_WIDTH} ===", flush=True)
    print(f"r(k) k<=0.1 mean={onp.nanmean(r_k[mask_sci]):.4f}  k<=0.7 mean={onp.nanmean(r_k[mask_07]):.4f}",
         flush=True)
    for i in onp.where(valid)[0][:10]:
        print(f"    k={k_c[i]:.4f}  r={r_k[i]:.4f}  P_ratio={P_ratio[i]:.4f}  n_modes={nm1[i]}",
             flush=True)

    print("\ncompare, placement 1 (physical [0,500) Mpc/h), shell_width=10:", flush=True)
    print("  r(k) k<=0.1 mean=0.9767  k<=0.7 mean=0.9390", flush=True)
    print("  k=0.0172  r=0.9670  P_ratio=0.8263  n_modes=17", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
