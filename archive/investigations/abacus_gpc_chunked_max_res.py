"""Main driver, per direct user request: assemble a REAL 2 Gpc/h volume from 8x 1 Gpc/h chunks
(2x2x2 tiling), at the finest tractable NATIVE Abacus IC resolution (N1152, RES=576/chunk-core, no
upsampling), using the intended open-boundary + buffer + particle-inflow-BC mechanism -- "exactly
as true inference would be" -- with the ghost/boundary channel sourced from the ALREADY-CACHED,
ALREADY-VALIDATED coarser native RES_SUPER=576 (N576) full-box kernels (this project's own
established ghost-mesh-decoupling technique, `lightcone4_extract.py`). Records wall time for every
major action. Produces a side-by-side density-field figure and log-k P(k)/r(k) diagnostics against
a real Abacus ground truth built at the SAME effective resolution.
"""
import time
import json
import glob
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from abacusnbody.data.read_abacus import read_asdf
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog

from abacus_ic_recovery_test import patch_abacus_cosmology, ABACUS_COSMO_KWARGS
from abacus_matched_ic_500mpc import DX as DX_N576, deconvolve
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum, cross_power_spectrum
from abacus_gpc_ghost_decoupled_core import run_chunk_ghost_decoupled

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_gpc_chunked_max_res")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
GHOST_CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_ob_full2000/"
                   "full_kernels_res576.npz")

BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
DENS_N1152_PATH = ("/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/"
                   "AbacusSummit_base_c000_ph000/ic_dens_N1152.asdf")
Z_LABEL = "z0.200"
BOXSIZE_TOTAL = 2000.0
RES_SUPER_GHOST = 576
DX_GHOST = DX_N576  # 3.472222

RES_NATIVE_N1152 = 1152
DX_LOCAL = BOXSIZE_TOTAL / RES_NATIVE_N1152  # 1.736111
RES_CORE = 576  # per 1 Gpc/h chunk, native N1152
BOXSIZE_CORE = 1000.0
BUF_CELLS = int(round(100.0 / DX_LOCAL))  # 58 cells ~= 100.69 Mpc/h
RES_LOCAL = RES_CORE + 2 * BUF_CELLS
N_CHUNKS_PER_AXIS = 2
N_P = 6
CS = 1.0
Z_INIT = 99.0
A_INI = 1.0 / (1.0 + Z_INIT)
Z_FINAL = 0.2
A_END = 1.0 / (1.0 + Z_FINAL)
RES_ASSEMBLED = RES_NATIVE_N1152  # 1152, matched effective resolution across the full 2 Gpc/h box


def timed(label, timing, fn, *args, **kwargs):
    t0 = time.time()
    result = fn(*args, **kwargs)
    dt = time.time() - t0
    timing[label] = dt
    print(f"[TIMING] {label}: {dt:.1f}s", flush=True)
    return result


def load_full_n1152_density():
    with asdf.open(DENS_N1152_PATH, lazy_load=True) as af:
        arr = af.tree["data"]["density"]
        density = onp.asarray(arr, dtype=onp.float64)
    return density


def wrapped_crop(density_full, lo, hi, res_full):
    idx = onp.arange(lo, hi) % res_full
    return density_full[onp.ix_(idx, idx, idx)].copy()


def build_chunk_kernels(density_full, chunk_idx, cosmo, D_i):
    ci, cj, ck = chunk_idx
    los = [ci * RES_CORE - BUF_CELLS, cj * RES_CORE - BUF_CELLS, ck * RES_CORE - BUF_CELLS]
    his = [l + RES_LOCAL for l in los]
    idx_x = onp.arange(los[0], his[0]) % RES_NATIVE_N1152
    idx_y = onp.arange(los[1], his[1]) % RES_NATIVE_N1152
    idx_z = onp.arange(los[2], his[2]) % RES_NATIVE_N1152
    delta_crop = density_full[onp.ix_(idx_x, idx_y, idx_z)].copy()

    psi_1, _ = fft_2lpt(jnp.asarray(delta_crop), BOXSIZE_CORE + 2 * BUF_CELLS * DX_LOCAL,
                        aliased=True)
    grad_phi_ini_local = onp.asarray(psi_1) / D_i

    dj_grid = DiscoDJ(dim=3, res=RES_LOCAL, boxsize=BOXSIZE_CORE + 2 * BUF_CELLS * DX_LOCAL,
                      cosmo=ABACUS_COSMO_KWARGS, precision="double")
    q_local = onp.asarray(dj_grid.q).reshape(-1, 3)
    grad_inv_mu2_local = onp.zeros_like(grad_phi_ini_local).reshape(-1, 3)

    return (jnp.asarray(q_local, dtype=jnp.float64),
           jnp.asarray(grad_phi_ini_local.reshape(-1, 3), dtype=jnp.float64),
           jnp.asarray(grad_inv_mu2_local, dtype=jnp.float64), los[0])


def build_real_ground_truth_fullbox(res, force=False):
    out_path = CACHE_DIR / f"gt_fullbox_res{res}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return d["delta"], float(d["P_shot"]), int(d["n_eff"])

    t0 = time.time()
    mesh = jnp.zeros((res,) * 3, dtype=jnp.float64)
    n_sample_total = 0
    field_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/field_rv_A/*.asdf"))
    for i, fn in enumerate(field_files):
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_TOTAL / 2.0
        n = pos.shape[0]
        n_sample_total += n
        w = jnp.full((n, 1), 1.0 / 0.03, dtype=jnp.float64)
        mesh = scatter(mesh, jnp.asarray(pos), n, res, BOXSIZE_TOTAL, dtype_num=64, worder=2,
                      weight=w, chunk_size=n // 4)
        if i % 10 == 0 or i == len(field_files) - 1:
            print(f"  [field {i+1}/{len(field_files)}] {time.time()-t0:.1f}s", flush=True)

    halo_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/halo_info/*.asdf"))
    n_halo_total = 0.0
    for i, fn in enumerate(halo_files):
        cat = CompaSOHaloCatalog(fn, fields=["N", "x_L2com"])
        x = onp.asarray(cat.halos["x_L2com"], dtype=onp.float64) + BOXSIZE_TOTAL / 2.0
        N = onp.asarray(cat.halos["N"], dtype=onp.float64)
        n_halo_total += float(N.sum())
        if x.shape[0] > 0:
            w = jnp.asarray(N.reshape(-1, 1))
            mesh = scatter(mesh, jnp.asarray(x), x.shape[0], res, BOXSIZE_TOTAL, dtype_num=64,
                          worder=2, weight=w)
        if i % 10 == 0 or i == len(halo_files) - 1:
            print(f"  [halo {i+1}/{len(halo_files)}] {time.time()-t0:.1f}s", flush=True)

    n_true_diffuse = n_sample_total / 0.03
    n_true_total = n_true_diffuse + n_halo_total
    rho_bar = n_true_total / res ** 3
    delta = onp.asarray(mesh) / rho_bar - 1.0
    P_shot = BOXSIZE_TOTAL ** 3 / n_true_diffuse
    onp.savez(out_path, delta=delta.astype(onp.float32), P_shot=P_shot, n_eff=int(n_true_total))
    print(f"ground truth built, {time.time()-t0:.1f}s", flush=True)
    return delta, P_shot, int(n_true_total)


def main():
    timing = {}
    t0 = time.time()
    print(f"=== Max-res 2 Gpc/h chunked assembly: {N_CHUNKS_PER_AXIS}^3 chunks, "
         f"RES_CORE={RES_CORE} (native N1152), buffer={BUF_CELLS} cells "
         f"({BUF_CELLS*DX_LOCAL:.1f} Mpc/h), ghost@RES_SUPER={RES_SUPER_GHOST} (native N576) "
         f"===", flush=True)

    timed("patch_cosmology", timing, patch_abacus_cosmology)
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_TOTAL, cosmo=ABACUS_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"D_i={D_i:.6e}", flush=True)

    density_full = timed("load_full_N1152_density", timing, load_full_n1152_density)
    print(f"N1152 density loaded, shape={density_full.shape}, std={density_full.std():.4f}",
         flush=True)

    ghost = onp.load(GHOST_CACHE)
    q_ghost = jnp.asarray(ghost["q"].astype(onp.float64)).reshape(-1, 3)
    gp_ghost = jnp.asarray(ghost["grad_phi_ini"].astype(onp.float64)).reshape(-1, 3)
    gm_ghost = jnp.asarray(ghost["grad_inv_mu2"].astype(onp.float64)).reshape(-1, 3)
    print(f"ghost kernels loaded (RES_SUPER_GHOST={RES_SUPER_GHOST})", flush=True)

    all_pos_core = []
    chunk_timings = {}
    for ci in range(N_CHUNKS_PER_AXIS):
        for cj in range(N_CHUNKS_PER_AXIS):
            for ck in range(N_CHUNKS_PER_AXIS):
                tag = f"{ci}{cj}{ck}"
                print(f"\n--- chunk {tag} ---", flush=True)
                t_chunk0 = time.time()

                q_local, gp_local, gm_local, lo_fine = timed(
                    f"chunk_{tag}_build_kernels", timing, build_chunk_kernels,
                    density_full, (ci, cj, ck), cosmo, D_i)

                chunk_timing = {}
                pos_local, n_part_local, boxsize_local, res_local = run_chunk_ghost_decoupled(
                    cosmo, q_local, gp_local, gm_local,
                    q_ghost, gp_ghost, gm_ghost,
                    RES_LOCAL, BOXSIZE_CORE + 2 * BUF_CELLS * DX_LOCAL, DX_LOCAL,
                    RES_SUPER_GHOST, BOXSIZE_TOTAL, DX_GHOST,
                    lo_fine, lo_fine + RES_LOCAL,
                    A_INI, A_END, N_P, cs=CS,
                    shell_width=10, chunk_size_local=res_local ** 2,
                    chunk_size_ghost=(RES_SUPER_GHOST ** 3) // 32,
                    apply_correction=True, warm_start_predictor="growth_scaled",
                    warmstart_step0=1000, warmstart_per_step=0,
                    timing=chunk_timing)
                chunk_timings[tag] = chunk_timing
                timing[f"chunk_{tag}_dynamics_total"] = chunk_timing["chunk_total"]
                print(f"[TIMING] chunk_{tag}_dynamics_total: {chunk_timing['chunk_total']:.1f}s",
                     flush=True)

                pos_local = onp.asarray(pos_local)
                core_mask_3d = onp.zeros((RES_LOCAL,) * 3, dtype=bool)
                core_mask_3d[BUF_CELLS:BUF_CELLS + RES_CORE, BUF_CELLS:BUF_CELLS + RES_CORE,
                            BUF_CELLS:BUF_CELLS + RES_CORE] = True
                pos_core = pos_local[core_mask_3d.ravel()].astype(onp.float64)
                # local coordinate 0 <-> global fine index lo_fine; shift to true global position.
                pos_core_global = pos_core + lo_fine * DX_LOCAL
                pos_core_global = onp.mod(pos_core_global, BOXSIZE_TOTAL)
                all_pos_core.append(pos_core_global.astype(onp.float32))

                onp.savez(CACHE_DIR / f"chunk_{tag}_pos.npz", pos=pos_core_global.astype(onp.float32))
                print(f"[TIMING] chunk_{tag}_total_incl_kernels: {time.time()-t_chunk0:.1f}s",
                     flush=True)
                timing[f"chunk_{tag}_total_incl_kernels"] = time.time() - t_chunk0

    del density_full
    print(f"\nall 8 chunks done, {time.time()-t0:.1f}s total so far", flush=True)

    pos_all = onp.concatenate(all_pos_core, axis=0).astype(onp.float64)
    n_part_assembled = pos_all.shape[0]
    print(f"assembled particle count: {n_part_assembled}", flush=True)

    def assemble_mesh(res):
        mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
        return onp.asarray(scatter(mesh0, jnp.asarray(pos_all), n_part_assembled, res,
                                  BOXSIZE_TOTAL, dtype_num=64, worder=2,
                                  chunk_size=n_part_assembled // 16))

    delta_assembled = timed("assemble_mesh", timing, assemble_mesh, RES_ASSEMBLED)
    P_shot_assembled = BOXSIZE_TOTAL ** 3 / n_part_assembled

    delta_gt, P_shot_gt, n_eff_gt = timed("build_ground_truth", timing,
                                          build_real_ground_truth_fullbox, RES_ASSEMBLED)
    delta_gt = onp.asarray(delta_gt, dtype=onp.float64)

    delta_assembled_deconv = deconvolve(delta_assembled, BOXSIZE_TOTAL, RES_ASSEMBLED)
    delta_gt_deconv = deconvolve(delta_gt, BOXSIZE_TOTAL, RES_ASSEMBLED)

    n_bins = RES_ASSEMBLED // 4
    k_c, P_a, nm1 = power_spectrum(delta_assembled_deconv, BOXSIZE_TOTAL, n_bins=n_bins)
    _, P_g, nm2 = power_spectrum(delta_gt_deconv, BOXSIZE_TOTAL, n_bins=n_bins)
    _, C, _ = cross_power_spectrum(delta_assembled_deconv, delta_gt_deconv, BOXSIZE_TOTAL,
                                   n_bins=n_bins)
    P_a_s = P_a - P_shot_assembled
    P_g_s = P_g - P_shot_gt
    r_k = C / onp.sqrt(onp.clip(P_a_s * P_g_s, 1e-300, None))
    P_ratio = onp.where(P_g_s > 0, P_a_s / P_g_s, onp.nan)
    valid = (nm1 > 0) & (nm2 > 0) & (k_c > 0)

    print(f"\n=== 2 Gpc/h assembled result (RES={RES_ASSEMBLED}) ===", flush=True)
    for i in onp.where(valid)[0][::4]:
        print(f"  k={k_c[i]:.4f}  r={r_k[i]:.4f}  P_ratio={P_ratio[i]:.4f}  n_modes={nm1[i]}",
             flush=True)
    mask_sci = valid & (k_c <= 0.1)
    print(f"\nr(k) k<=0.1 mean={onp.nanmean(r_k[mask_sci]):.4f}", flush=True)

    result = dict(timing=timing, chunk_timings=chunk_timings, n_part_assembled=n_part_assembled,
                 k_centers=k_c[valid].tolist(), r_k=r_k[valid].tolist(),
                 P_ratio=P_ratio[valid].tolist(), n_modes=nm1[valid].tolist(),
                 r_sci_mean=float(onp.nanmean(r_k[mask_sci])),
                 total_wall_time=time.time() - t0)
    with open(RESULTS_DIR / "abacus_gpc_chunked_max_res.json", "w") as f:
        json.dump(result, f, indent=2)
    onp.savez(CACHE_DIR / "assembled_fields.npz",
             delta_assembled=delta_assembled.astype(onp.float32),
             delta_gt=delta_gt.astype(onp.float32))

    # --- Figures ---
    iz = RES_ASSEMBLED // 4  # a representative slab, not the exact center (avoid a chunk seam)
    slab = 2

    def slice_log(field):
        s = field[:, :, iz - slab:iz + slab].mean(axis=2)
        return onp.log10(onp.clip(1 + s, 1e-3, None))

    log_a = slice_log(delta_assembled)
    log_g = slice_log(delta_gt)
    vmin, vmax = onp.percentile(onp.concatenate([log_a.ravel(), log_g.ravel()]), [0.5, 99.5])

    fig1, axes1 = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    im0 = axes1[0].imshow(log_a.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                         extent=[0, BOXSIZE_TOTAL, 0, BOXSIZE_TOTAL])
    axes1[0].set_title(f"Assembled 2 Gpc/h box (8x1 Gpc/h chunks, RES_CORE={RES_CORE}, native)")
    im1 = axes1[1].imshow(log_g.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                         extent=[0, BOXSIZE_TOTAL, 0, BOXSIZE_TOTAL])
    axes1[1].set_title(f"Real Abacus field (z={Z_FINAL})")
    for ax in axes1:
        ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
    fig1.colorbar(im1, ax=axes1, label=r"$\log_{10}(1+\delta)$", shrink=0.8)
    out1 = RESULTS_DIR / "abacus_gpc_chunked_max_res_density.png"
    fig1.savefig(out1, dpi=140, bbox_inches="tight")
    print(f"saved {out1}", flush=True)

    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    ax2a.plot(k_c[valid], P_ratio[valid], "o-", ms=3, lw=0.9, color="#2a6f97")
    ax2a.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2a.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax2a.set_xscale("log")
    ax2a.set_ylabel(r"$P_{\rm assembled}/P_{\rm true}$")
    ax2a.set_title(f"2 Gpc/h max-res chunked assembly vs real Abacus (RES={RES_ASSEMBLED})")
    ax2a.set_ylim(0.0, 2.0)

    ax2b.plot(k_c[valid], r_k[valid], "o-", ms=3, lw=0.9, color="#c1440e")
    ax2b.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2b.axhspan(0.99, 1.01, color="gray", alpha=0.12)
    ax2b.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax2b.set_xscale("log")
    ax2b.set_xlabel("k [h/Mpc] (log scale)")
    ax2b.set_ylabel(r"$r(k)$")
    ax2b.legend(fontsize=9)
    ax2b.set_ylim(-0.2, 1.05)
    fig2.tight_layout()
    out2 = RESULTS_DIR / "abacus_gpc_chunked_max_res_pk_rk.png"
    fig2.savefig(out2, dpi=140, bbox_inches="tight")
    print(f"saved {out2}", flush=True)

    print(f"\n=== ALL TIMINGS ===", flush=True)
    for k, v in timing.items():
        print(f"  {k}: {v:.1f}s" if isinstance(v, float) else f"  {k}: {v}", flush=True)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
