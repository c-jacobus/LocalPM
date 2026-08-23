"""Per explicit user request: widen the particle-inflow-BC shell and rerun the clean open-boundary
test (`abacus_matched_ic_500mpc_openboundary_clean.py`), to test whether it fixes that test's own
found weakness -- r(k) WORSE than even the small periodic box at the very lowest k (first r<0.99
at k=0.017, vs the periodic box's k=0.055), consistent with the already-documented "missing-
particle mass deficit concentrated near the buffer edge, worst at the lowest k" mechanism this
project's own history already diagnosed and fixed elsewhere (SHELL_WIDTH 1->10 cells in the
lightcone pipeline).

Sweeps shell_width in {0, 3, 10, 20} cells (0 reproduces the existing clean-test result exactly --
verified before trusting shell_width>0; 10 matches this project's own already-adopted lightcone
default; 20 tests whether more helps further, within the 30-cell buffer).
"""
import time
import gc
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from abacus_matched_ic_500mpc_openboundary_clean import (
    RES_CORE, BUF_CELLS, BOXSIZE_CORE, RES_LOCAL, RES_SUPER_LOCAL, BOXSIZE_SUPER_LOCAL,
    patch_bwt, build_full_kernels)
from abacus_matched_ic_500mpc import DX, COSMO_KWARGS, deconvolve
from abacus_halo_catalog_ground_truth import build_halo_plus_field_ground_truth
from abacus_openboundary_inflow_core import run_open_buffered_subbox_inflow_checkpointed
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_ob_clean")
SHELL_WIDTHS = [0, 3, 10, 20]


def run_one(shell_width, cosmo, q, grad_phi_ini, grad_inv_mu2, lo, hi, chunk_size_full):
    out_path = CACHE_DIR / f"pos_local_inflow_sw{shell_width}.npz"
    if out_path.exists():
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)["pos_local"]
    t1 = time.time()
    pos_local, n_part_local_ret, boxsize_local_ret, res_local_ret = \
        run_open_buffered_subbox_inflow_checkpointed(
            cosmo, jnp.asarray(q, dtype=jnp.float64), jnp.asarray(grad_phi_ini, dtype=jnp.float64),
            jnp.asarray(grad_inv_mu2, dtype=jnp.float64), lo, hi, shell_width=shell_width,
            chunk_size_full=chunk_size_full, apply_correction=True,
            warm_start_predictor="growth_scaled", warmstart_step0=1000, warmstart_per_step=0)
    pos_local = onp.asarray(pos_local)
    print(f"shell_width={shell_width}: n_part_local={n_part_local_ret} res_local={res_local_ret} "
         f"({time.time()-t1:.1f}s)", flush=True)
    onp.savez(out_path, pos_local=pos_local.astype(onp.float32))
    return pos_local


def rk_from_pos(pos_local, delta_gt_deconv, P_shot_gt):
    core_mask_3d = onp.zeros((RES_LOCAL,) * 3, dtype=bool)
    core_mask_3d[BUF_CELLS:BUF_CELLS + RES_CORE, BUF_CELLS:BUF_CELLS + RES_CORE,
                BUF_CELLS:BUF_CELLS + RES_CORE] = True
    pos_core = pos_local[core_mask_3d.ravel()].astype(onp.float64)
    pos_core_global = onp.mod(pos_core - BUF_CELLS * DX, BOXSIZE_CORE)

    mesh0 = jnp.zeros((RES_CORE,) * 3, dtype=jnp.float64)
    delta_final = onp.asarray(scatter(mesh0, jnp.asarray(pos_core_global), pos_core_global.shape[0],
                                     RES_CORE, BOXSIZE_CORE, dtype_num=64, worder=2))
    P_shot = BOXSIZE_CORE ** 3 / pos_core_global.shape[0]
    delta_deconv = deconvolve(delta_final, BOXSIZE_CORE, RES_CORE)

    n_bins = RES_CORE // 2
    k_c, P_o, nm1 = power_spectrum(delta_deconv, BOXSIZE_CORE, n_bins=n_bins)
    _, P_gt, nm2 = power_spectrum(delta_gt_deconv, BOXSIZE_CORE, n_bins=n_bins)
    _, C, _ = cross_power_spectrum(delta_deconv, delta_gt_deconv, BOXSIZE_CORE, n_bins=n_bins)
    P_o_s = P_o - P_shot
    P_gt_s = P_gt - P_shot_gt
    r_k = C / onp.sqrt(onp.clip(P_o_s * P_gt_s, 1e-300, None))
    P_ratio = onp.where(P_gt_s > 0, P_o_s / P_gt_s, onp.nan)
    valid = (nm1 > 0) & (nm2 > 0)
    return k_c, r_k, P_ratio, valid, nm1


def main():
    t0 = time.time()
    patch_bwt()
    print(f"=== Inflow-BC shell-width sweep: {SHELL_WIDTHS} cells, core={BOXSIZE_CORE:.0f} Mpc/h, "
         f"buffer={BUF_CELLS} cells ({BUF_CELLS*DX:.1f} Mpc/h) ===", flush=True)

    q, grad_phi_ini, grad_inv_mu2 = build_full_kernels()
    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER_LOCAL, cosmo=COSMO_KWARGS,
                        precision="double").with_timetables())
    cosmo = dj_cosmo.cosmo
    lo, hi = -BUF_CELLS, RES_CORE + BUF_CELLS
    n_part_full = RES_SUPER_LOCAL ** 3
    chunk_size_full = n_part_full // 4

    delta_gt, P_shot_gt, n_eff = build_halo_plus_field_ground_truth(res_core=RES_CORE,
                                                                    boxsize_core=BOXSIZE_CORE)
    delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE_CORE, RES_CORE)
    print(f"kernels + ground truth ready, {time.time()-t0:.1f}s", flush=True)

    # --- Regression check: shell_width=0 must match the existing clean-test cached result ---
    ref_pos = onp.load(CACHE_DIR / "pos_local_final.npz")["pos_local"]
    sw0_pos = run_one(0, cosmo, q, grad_phi_ini, grad_inv_mu2, lo, hi, chunk_size_full)
    rel = float(onp.linalg.norm(sw0_pos - ref_pos) / onp.linalg.norm(ref_pos))
    print(f"[regression check] shell_width=0 vs existing clean-test cache: rel diff = {rel:.3e}",
         flush=True)
    assert rel < 1e-5, "shell_width=0 does NOT reproduce the existing clean-test result!"
    print("  PASS.", flush=True)

    results = {}
    for sw in SHELL_WIDTHS:
        pos_local = run_one(sw, cosmo, q, grad_phi_ini, grad_inv_mu2, lo, hi, chunk_size_full)
        k_c, r_k, P_ratio, valid, nm = rk_from_pos(pos_local, delta_gt_deconv, P_shot_gt)
        results[sw] = dict(k=k_c, r_k=r_k, P_ratio=P_ratio, valid=valid, nm=nm)

        mask_sci = valid & (k_c <= 0.1)
        mask_07 = valid & (k_c <= 0.7)
        first99 = next((k_c[i] for i in onp.where(valid)[0]
                        if onp.isfinite(r_k[i]) and r_k[i] < 0.99), None)
        first90 = next((k_c[i] for i in onp.where(valid)[0]
                        if onp.isfinite(r_k[i]) and r_k[i] < 0.90), None)
        print(f"\nshell_width={sw} ({sw*DX:.2f} Mpc/h): r(k) k<=0.1 mean="
             f"{onp.nanmean(r_k[mask_sci]):.4f}  k<=0.7 mean={onp.nanmean(r_k[mask_07]):.4f}  "
             f"first<0.99={first99}  first<0.90={first90}", flush=True)
        for i in onp.where(valid)[0][:8]:
            print(f"    k={k_c[i]:.4f}  r={r_k[i]:.4f}  P_ratio={P_ratio[i]:.4f}  n_modes={nm[i]}",
                 flush=True)

    print("\ncompare: PERIODIC RES=144/BOX=500  r(k<=0.1)=0.9850  r(k<=0.7)=0.6559  "
         "<0.99@0.0554  <0.90@0.1801", flush=True)
    print("         PERIODIC RES=288/BOX=1000 r(k<=0.1)=0.9921  r(k<=0.7)=0.7818  "
         "<0.99@0.0719  <0.90@0.2341", flush=True)

    # --- Figure ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    colors = {0: "#888888", 3: "#2a6f97", 10: "#c1440e", 20: "#3a923a"}
    for sw in SHELL_WIDTHS:
        r = results[sw]
        v = r["valid"]
        ax1.plot(r["k"][v], r["P_ratio"][v], "o-", ms=3, lw=0.9, color=colors.get(sw, None),
                 label=f"shell_width={sw} ({sw*DX:.0f} Mpc/h)")
        ax2.plot(r["k"][v], r["r_k"][v], "o-", ms=3, lw=0.9, color=colors.get(sw, None),
                 label=f"shell_width={sw} ({sw*DX:.0f} Mpc/h)")
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax1.set_xscale("log")
    ax1.set_ylabel(r"$P_{\rm ratio}$ vs ground truth")
    ax1.set_title(f"Inflow-BC shell-width sweep: core={BOXSIZE_CORE:.0f} Mpc/h, "
                 f"buffer={BUF_CELLS*DX:.0f} Mpc/h")
    ax1.legend(fontsize=8)
    ax1.set_ylim(0.0, 2.0)

    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2.axhspan(0.99, 1.01, color="gray", alpha=0.15, label="1% target band")
    ax2.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax2.axvline(0.7, color="gray", lw=0.8, ls="-.", label="k=0.7")
    ax2.set_xscale("log")
    ax2.set_xlabel("k [h/Mpc] (log scale)")
    ax2.set_ylabel(r"$r(k)$")
    ax2.legend(fontsize=8)
    ax2.set_ylim(-0.2, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_matched_ic_500mpc_openboundary_inflow_sweep.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
