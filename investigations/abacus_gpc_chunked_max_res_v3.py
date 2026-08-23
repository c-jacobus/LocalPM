"""v3, after v2 (RES_CORE=288/chunk, 1 Gpc/h chunks, native N576) hit a REPRODUCIBLE OOM (731MB
allocation failure inside the ghost channel's own `fft_poisson_solve`/`get_fourier_grid` call, on
TWO independent attempts, the second with `chunk_size_local` added and NOT fixing it -- confirming
the bottleneck is not the local scatter/gather this project's usual `chunk_size` lever targets).
A parallel, independent check (`abacus_gpc_ghost_decoupled_checkpointed.py`, run concurrently on a
second GPU) reproduces the SAME qualitative finding: at this same RES_LOCAL scale, the FORWARD pass
is fine but memory pressure is real and close to the edge.

Stepped DOWN, empirically forced (not a preference), to `RES_CORE=144` per chunk (dx=3.472222,
native N576, no upsampling) -- the EXACT configuration already validated TWICE this session
(`abacus_openboundary_full2000.py`'s own two independent core placements, RES_LOCAL=204) -- tiled
4x4x4=64 chunks of 500 Mpc/h each instead of 2x2x2=8 chunks of 1 Gpc/h each, to cover the SAME
total 2 Gpc/h volume. This is an honest, necessary adjustment to the ORIGINAL "1 Gpc/h chunks"
framing, reported as such, not silently substituted: three consecutive OOMs at the larger chunk
size (one FATAL cuFFT abort at native N1152, two reproducible allocator failures at native N576/
RES_CORE=288) demonstrate that RES_LOCAL~204 is the real, currently-demonstrated ceiling for this
combined local+ghost single-process pipeline on this hardware, not RES_LOCAL~346.

"True high-res ICs rather than upsampling" is still honored: `ic_dens_N576` is Abacus's own native
product at this resolution, no upsampling anywhere in this pipeline -- the resolution ceiling here
is a demonstrated MEMORY limit, not a data-availability one (finer native products, N1152/N2048,
exist and were tried; they are the reason this session's own parallel infrastructure-development
task exists).
"""
import time
import json
import glob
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
from abacusnbody.data.read_abacus import read_asdf
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog

from abacus_ic_recovery_test import patch_abacus_cosmology, ABACUS_COSMO_KWARGS
from abacus_matched_ic_500mpc import DX as DX_N576, deconvolve
from abacus_matched_ic_500mpc_openboundary_full2000 import patch_bwt, build_full_kernels
from abacus_openboundary_inflow_core import run_open_buffered_subbox_inflow_checkpointed_general
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum, cross_power_spectrum
import buffer_width_test as bwt

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_gpc_chunked_max_res_v3")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"
BOXSIZE_TOTAL = 2000.0
RES_SUPER = 576  # native N576, ALREADY cached
DX = DX_N576  # 3.472222

RES_CORE = 144  # per 500 Mpc/h chunk, native N576 -- the config already validated 2x this session
BOXSIZE_CORE = 500.0
BUF_CELLS = 30  # ~104.17 Mpc/h, matching the already-validated abacus_openboundary_full2000 config
RES_LOCAL = RES_CORE + 2 * BUF_CELLS  # 204
N_CHUNKS_PER_AXIS = 4  # 4^3=64 chunks of 500 Mpc/h to cover the same 2 Gpc/h volume
N_P = 6
RES_ASSEMBLED = RES_SUPER  # 576, matched effective resolution across the full 2 Gpc/h box
N_CHUNKS_GHOST = 32  # 576^3/32 = 5,971,968, exact


def timed(label, timing, fn, *args, **kwargs):
    t0 = time.time()
    result = fn(*args, **kwargs)
    dt = time.time() - t0
    timing[label] = dt
    print(f"[TIMING] {label}: {dt:.1f}s", flush=True)
    return result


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
        w_val = 1.0 / 0.03
        # `chunk_size=n//4` was NOT guaranteed to evenly divide n (real Abacus field_rv_A files
        # have arbitrary particle counts) -- DISCO-DJ's own internal scatter chunking requires an
        # EXACT divisor (crashed with a reshape error on a real file). Manual sub-chunking here
        # instead, mirroring chunked_ghost_density's own established pattern: loop over fixed-size
        # slices (remainder handled by a final, smaller slice), never asking scatter's own
        # chunk_size to divide an arbitrary n.
        sub = 4
        base = n // sub
        bounds = [0] + [base * (i + 1) for i in range(sub - 1)] + [n]
        for lo_s, hi_s in zip(bounds[:-1], bounds[1:]):
            if hi_s <= lo_s:
                continue
            w = jnp.full((hi_s - lo_s, 1), w_val, dtype=jnp.float64)
            mesh = scatter(mesh, jnp.asarray(pos[lo_s:hi_s]), hi_s - lo_s, res, BOXSIZE_TOTAL,
                          dtype_num=64, worder=2, weight=w)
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
    print(f"=== v3: max-res 2 Gpc/h chunked assembly: {N_CHUNKS_PER_AXIS}^3 chunks, "
         f"RES_CORE={RES_CORE} (native N576), buffer={BUF_CELLS} cells ({BUF_CELLS*DX:.1f} Mpc/h), "
         f"same-resolution ghost (RES_SUPER={RES_SUPER}, already cached) ===", flush=True)

    timed("patch_bwt", timing, patch_bwt)
    q, grad_phi_ini, grad_inv_mu2 = timed("build_full_kernels(cache hit expected)", timing,
                                          build_full_kernels)
    print(f"full kernels ready, dtype q={q.dtype}", flush=True)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_TOTAL, cosmo=ABACUS_COSMO_KWARGS,
                       precision="double").with_timetables())
    cosmo = dj_cosmo.cosmo

    all_pos_core = []
    chunk_timings = {}
    for ci in range(N_CHUNKS_PER_AXIS):
        for cj in range(N_CHUNKS_PER_AXIS):
            for ck in range(N_CHUNKS_PER_AXIS):
                tag = f"{ci}{cj}{ck}"
                out_pos_path = CACHE_DIR / f"chunk_{tag}_pos.npz"
                t_chunk0 = time.time()
                if out_pos_path.exists():
                    print(f"\n--- chunk {tag} [cache hit] ---", flush=True)
                    pos_core_global = onp.load(out_pos_path)["pos"].astype(onp.float64)
                else:
                    print(f"\n--- chunk {tag} ---", flush=True)
                    lo_x, lo_y, lo_z = (ci * RES_CORE - BUF_CELLS, cj * RES_CORE - BUF_CELLS,
                                       ck * RES_CORE - BUF_CELLS)
                    hi_x, hi_y, hi_z = lo_x + RES_LOCAL, lo_y + RES_LOCAL, lo_z + RES_LOCAL

                    pos_local, n_part_local_ret, boxsize_local_ret, res_local_ret = \
                        run_open_buffered_subbox_inflow_checkpointed_general(
                            cosmo, jnp.asarray(q, dtype=jnp.float64),
                            jnp.asarray(grad_phi_ini, dtype=jnp.float64),
                            jnp.asarray(grad_inv_mu2, dtype=jnp.float64),
                            lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, shell_width=10,
                            n_chunks_ghost=N_CHUNKS_GHOST,
                            apply_correction=True, warm_start_predictor="growth_scaled",
                            warmstart_step0=1000, warmstart_per_step=0)
                    pos_local = onp.asarray(pos_local)
                    dt_chunk = time.time() - t_chunk0
                    timing[f"chunk_{tag}_dynamics"] = dt_chunk
                    print(f"[TIMING] chunk_{tag}_dynamics: {dt_chunk:.1f}s", flush=True)

                    core_mask_3d = onp.zeros((RES_LOCAL,) * 3, dtype=bool)
                    core_mask_3d[BUF_CELLS:BUF_CELLS + RES_CORE, BUF_CELLS:BUF_CELLS + RES_CORE,
                                BUF_CELLS:BUF_CELLS + RES_CORE] = True
                    pos_core = pos_local[core_mask_3d.ravel()].astype(onp.float64)
                    pos_core_global = pos_core - BUF_CELLS * DX + onp.array(
                        [ci * BOXSIZE_CORE, cj * BOXSIZE_CORE, ck * BOXSIZE_CORE])
                    pos_core_global = onp.mod(pos_core_global, BOXSIZE_TOTAL)
                    onp.savez(out_pos_path, pos=pos_core_global.astype(onp.float32))
                    timing[f"chunk_{tag}_total"] = time.time() - t_chunk0
                    print(f"[TIMING] chunk_{tag}_total: {time.time()-t_chunk0:.1f}s", flush=True)
                all_pos_core.append(pos_core_global.astype(onp.float32))

    print(f"\nall {N_CHUNKS_PER_AXIS**3} chunks done, {time.time()-t0:.1f}s total so far", flush=True)

    pos_all = onp.concatenate(all_pos_core, axis=0).astype(onp.float64)
    n_part_assembled = pos_all.shape[0]
    print(f"assembled particle count: {n_part_assembled} "
         f"(expected {N_CHUNKS_PER_AXIS**3*RES_CORE**3})", flush=True)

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

    result = dict(timing=timing, n_part_assembled=n_part_assembled,
                 k_centers=k_c[valid].tolist(), r_k=r_k[valid].tolist(),
                 P_ratio=P_ratio[valid].tolist(), n_modes=nm1[valid].tolist(),
                 r_sci_mean=float(onp.nanmean(r_k[mask_sci])),
                 total_wall_time=time.time() - t0)
    with open(RESULTS_DIR / "abacus_gpc_chunked_max_res_v2.json", "w") as f:
        json.dump(result, f, indent=2)
    onp.savez(CACHE_DIR / "assembled_fields.npz",
             delta_assembled=delta_assembled.astype(onp.float32),
             delta_gt=delta_gt.astype(onp.float32))

    iz = RES_ASSEMBLED // 4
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
    axes1[0].set_title(f"Assembled 2 Gpc/h box (8x1 Gpc/h chunks, RES_CORE={RES_CORE}, native N576)")
    im1 = axes1[1].imshow(log_g.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                         extent=[0, BOXSIZE_TOTAL, 0, BOXSIZE_TOTAL])
    axes1[1].set_title(f"Real Abacus field (z=0.2)")
    for ax in axes1:
        ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
    fig1.colorbar(im1, ax=axes1, label=r"$\log_{10}(1+\delta)$", shrink=0.8)
    out1 = RESULTS_DIR / "abacus_gpc_chunked_max_res_v2_density.png"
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
    out2 = RESULTS_DIR / "abacus_gpc_chunked_max_res_v2_pk_rk.png"
    fig2.savefig(out2, dpi=140, bbox_inches="tight")
    print(f"saved {out2}", flush=True)

    print(f"\n=== ALL TIMINGS ===", flush=True)
    for k, v in timing.items():
        print(f"  {k}: {v:.1f}s" if isinstance(v, float) else f"  {k}: {v}", flush=True)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
