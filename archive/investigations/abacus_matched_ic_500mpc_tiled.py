"""Per explicit user follow-up ("apply both of these recommended fixes, further chunk the volume
for memory savings if needed"): (1) the taper fix to `fourier_upsample` (already applied in
`abacus_matched_ic_500mpc_openboundary.py`, imported here), removing the Gibbs-ringing "combing"
artifact; (2) widen the open-boundary buffer back to this project's own established 100 Mpc/h
default (was reduced to 40 Mpc/h to fit a single 500 Mpc/h chunk in 40GB of GPU memory) -- done here
by TILING the 500 Mpc/h core into a 2x2x2 grid of 250 Mpc/h sub-chunks, each with its OWN full
100 Mpc/h buffer, keeping every individual chunk's own local particle count (260^3=17.6M) well
under the ~37-66M range that OOM'd/barely-fit a single monolithic 500 Mpc/h chunk. Sub-chunks are
assembled back into one 500 Mpc/h core via Lagrangian-ownership + particle-domain scatter -- the
SAME two fixes (ownership disjointness, filter-not-wrap at the assembled volume's own outer
boundary) already established and validated earlier this session for the synthetic-IC tiled/mosaic
comparison (`abacus_tiled_window_filter.py`).
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm import driver, forcesplit, hyperbolic
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

import buffer_width_test as bwt
import checkpointed_multi_chunk as cmc
from hyppm.ic.local_2lpt import fft_2lpt
from abacus_tiled_window_filter import filter_to_window
from abacus_matched_ic_500mpc_openboundary import (
    fourier_upsample, COSMO_KWARGS, DENS_PATH, BOXSIZE_FULL, RES_NATIVE_FULL, DX_NATIVE,
    NATIVE_CROP_CELLS, RES_SUPER, BOXSIZE_SUPER, DX, Z_INIT, A_INI, Z_FINAL, A_END, N_P, CS,
    K_F_SUPER, TAU, WARMSTART_STEP0, WARMSTART_PER_STEP,
    build_abacus_ground_truth_crop as _build_abacus_ground_truth_crop_288, deconvolve,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_tiled")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")

RES_CORE_TOTAL = 288  # 500 Mpc/h total, matches every earlier test in this family
N_CHUNKS_PER_AXIS = 2
RES_SUB_CORE = RES_CORE_TOTAL // N_CHUNKS_PER_AXIS  # 144 (250 Mpc/h per sub-chunk)
BOXSIZE_CORE_TOTAL = RES_CORE_TOTAL * DX  # 500.0

BUFFER_MPC = 100.0  # back to this project's own established default (was 40 Mpc/h, memory-limited)
BUF_CELLS = int(round(BUFFER_MPC / DX))  # 58 (~100.5 Mpc/h)
RES_SUB_LOCAL = RES_SUB_CORE + 2 * BUF_CELLS  # 260


def build_super_box_kernels(force=False):
    out_path = CACHE_DIR / f"super_box_kernels_res{RES_SUPER}_tapered.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["q_grid"], d["gp_grid"]

    import asdf
    import abacusnbody.data.asdf as abasdf  # noqa: F401
    import gc

    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"loaded ic_dens_N576, {time.time()-t0:.1f}s", flush=True)

    density_crop = density_576[0:NATIVE_CROP_CELLS, 0:NATIVE_CROP_CELLS, 0:NATIVE_CROP_CELLS].copy()
    del density_576
    gc.collect()

    delta_super = fourier_upsample(density_crop, RES_SUPER, taper_frac=0.25)
    print(f"upsampled (TAPERED) {NATIVE_CROP_CELLS}->{RES_SUPER}: mean={delta_super.mean():.3e} "
         f"std={delta_super.std():.4f}, {time.time()-t0:.1f}s", flush=True)
    del density_crop
    gc.collect()

    psi_1, _ = fft_2lpt(jnp.asarray(delta_super), BOXSIZE_SUPER, aliased=True)
    psi_1 = onp.asarray(psi_1)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    grad_phi_ini = psi_1 / D_ai

    dj_grid = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
    q_grid = onp.asarray(dj_grid.q).reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)

    onp.savez(out_path, q_grid=q_grid, gp_grid=grad_phi_ini)
    print(f"saved to {out_path}, {time.time()-t0:.1f}s", flush=True)
    return q_grid, grad_phi_ini


def run_subchunk(ix, iy, iz, q_grid, gp_grid, force=False):
    out_path = CACHE_DIR / f"subchunk_{ix}_{iy}_{iz}_buf{BUF_CELLS}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] subchunk ({ix},{iy},{iz}): {out_path}", flush=True)
        d = onp.load(out_path)
        return d["pos"], float(d["boxsize_local"]), int(d["res_local"]), int(d["lo"])

    bwt.RES_SUPER = RES_SUPER
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
    bwt.DX = DX
    bwt.A_INI = A_INI
    bwt.A_END = A_END
    bwt.N_P = N_P
    bwt.CS = CS
    bwt.TAU = TAU

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    gm_grid = onp.zeros_like(gp_grid)

    lo_x, hi_x = ix * RES_SUB_CORE - BUF_CELLS, ix * RES_SUB_CORE + RES_SUB_CORE + BUF_CELLS
    lo_y, hi_y = iy * RES_SUB_CORE - BUF_CELLS, iy * RES_SUB_CORE + RES_SUB_CORE + BUF_CELLS
    lo_z, hi_z = iz * RES_SUB_CORE - BUF_CELLS, iz * RES_SUB_CORE + RES_SUB_CORE + BUF_CELLS
    res_local = hi_x - lo_x
    assert res_local == RES_SUB_LOCAL == (hi_y - lo_y) == (hi_z - lo_z)
    n_part_full = RES_SUPER ** 3
    n_part_local = res_local ** 3
    chunk_size_full = n_part_full // 64
    chunk_size_local = n_part_local // 8 if n_part_local % 8 == 0 else None

    t0 = time.time()
    print(f"=== subchunk ({ix},{iy},{iz}): res_local={res_local}, lo=({lo_x},{lo_y},{lo_z}), "
         f"n_part_local={n_part_local} ===", flush=True)
    x_local, n_part_local_out, boxsize_local, res_local_out = \
        cmc.run_open_buffered_subbox_general_checkpointed(
            cosmo, jnp.asarray(q_grid), jnp.asarray(gp_grid), jnp.asarray(gm_grid),
            lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, use_checkpoint=True,
            chunk_size_local=chunk_size_local, chunk_size_full=chunk_size_full,
            warmstart_step0=WARMSTART_STEP0, warmstart_per_step=WARMSTART_PER_STEP)
    x_local = onp.asarray(x_local)
    print(f"subchunk ({ix},{iy},{iz}) done, {time.time()-t0:.1f}s, pos.shape={x_local.shape}",
         flush=True)

    onp.savez(out_path, pos=x_local, boxsize_local=boxsize_local, res_local=res_local_out, lo=lo_x)
    return x_local, float(boxsize_local), int(res_local_out), lo_x


def load_owned(ix, iy, iz):
    """Lagrangian-ownership mask: keep only particles whose INITIAL (Lagrangian) local grid index
    falls within [BUF_CELLS, BUF_CELLS+RES_SUB_CORE) on all 3 axes -- fixed, disjoint, exhaustive
    across all 8 sub-chunks, never re-evaluated from final position (this project's own established
    fix for the Eulerian double-count/gap defect)."""
    d = onp.load(CACHE_DIR / f"subchunk_{ix}_{iy}_{iz}_buf{BUF_CELLS}.npz")
    pos_local = d["pos"]
    res_local = int(d["res_local"])
    lo_x = int(d["lo"])
    assert res_local == RES_SUB_LOCAL

    idx = onp.arange(res_local)
    owned_1d = (idx >= BUF_CELLS) & (idx < BUF_CELLS + RES_SUB_CORE)
    owned_3d = owned_1d[:, None, None] & owned_1d[None, :, None] & owned_1d[None, None, :]
    owned_flat = owned_3d.reshape(-1)
    assert owned_flat.sum() == RES_SUB_CORE ** 3
    pos_owned_local = pos_local[owned_flat]

    # local -> global core coordinates: this chunk's own local index 0 corresponds to global
    # Lagrangian cell lo_x (can be negative -- that's fine, just a coordinate offset, not wrapped)
    global_offset = onp.array([lo_x, iy * RES_SUB_CORE - BUF_CELLS, iz * RES_SUB_CORE - BUF_CELLS]) * DX
    pos_owned_global = pos_owned_local + global_offset
    return pos_owned_global


def main():
    t0 = time.time()
    print(f"=== Phase-matched, TILED (2x2x2), 2x-resolution, FULL {BUFFER_MPC:.0f} Mpc/h buffer, "
         f"TAPERED upsample validation ===", flush=True)
    print(f"RES_SUPER={RES_SUPER}  BOXSIZE_SUPER={BOXSIZE_SUPER:.4f}  DX={DX:.6f}  "
         f"RES_CORE_TOTAL={RES_CORE_TOTAL}  BOXSIZE_CORE_TOTAL={BOXSIZE_CORE_TOTAL:.4f}  "
         f"N_CHUNKS_PER_AXIS={N_CHUNKS_PER_AXIS}  RES_SUB_CORE={RES_SUB_CORE}  "
         f"BUF_CELLS={BUF_CELLS} ({BUF_CELLS*DX:.2f} Mpc/h)  RES_SUB_LOCAL={RES_SUB_LOCAL}",
         flush=True)

    q_grid, gp_grid = build_super_box_kernels()
    print(f"super-box kernels ready, {time.time()-t0:.1f}s", flush=True)

    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                run_subchunk(ix, iy, iz, q_grid, gp_grid)
    print(f"all 8 sub-chunks ready, {time.time()-t0:.1f}s", flush=True)

    all_pos = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                all_pos.append(load_owned(ix, iy, iz))
    pos_tiled = onp.concatenate(all_pos, axis=0)
    del all_pos
    expected_total = RES_CORE_TOTAL ** 3
    print(f"assembled {pos_tiled.shape[0]} owned particles (expected {expected_total}), "
         f"{time.time()-t0:.1f}s", flush=True)
    assert pos_tiled.shape[0] == expected_total

    pos_kept, n_dropped, n_owned = filter_to_window(pos_tiled, BOXSIZE_CORE_TOTAL)
    print(f"dropped {n_dropped}/{n_owned} ({100*n_dropped/n_owned:.4f}%) particles outside "
         f"[0,{BOXSIZE_CORE_TOTAL:.0f})^3 (open outer boundary, not wrapped)", flush=True)
    n_part_core = pos_kept.shape[0]
    mesh0 = jnp.zeros((RES_CORE_TOTAL,) * 3, dtype=jnp.float64)
    delta_ours_final = onp.asarray(scatter(mesh0, jnp.asarray(pos_kept), n_part_core,
                                          RES_CORE_TOTAL, BOXSIZE_CORE_TOTAL, dtype_num=64, worder=2))
    P_shot_ours = BOXSIZE_CORE_TOTAL ** 3 / n_part_core

    delta_abacus_final, P_shot_abacus, n_sample_in_crop = _build_abacus_ground_truth_crop_288()
    print(f"abacus ground truth ready, {time.time()-t0:.1f}s", flush=True)

    delta_ours_deconv = deconvolve(delta_ours_final, BOXSIZE_CORE_TOTAL, RES_CORE_TOTAL)
    delta_abacus_deconv = deconvolve(onp.asarray(delta_abacus_final, dtype=onp.float64),
                                     BOXSIZE_CORE_TOTAL, RES_CORE_TOTAL)

    n_bins = RES_CORE_TOTAL // 2
    centers_o, P_o, nm_o = power_spectrum(delta_ours_deconv, BOXSIZE_CORE_TOTAL, n_bins=n_bins)
    centers_a, P_a, nm_a = power_spectrum(delta_abacus_deconv, BOXSIZE_CORE_TOTAL, n_bins=n_bins)
    _, C_oa, _ = cross_power_spectrum(delta_ours_deconv, delta_abacus_deconv, BOXSIZE_CORE_TOTAL,
                                      n_bins=n_bins)

    P_o_s = P_o - P_shot_ours
    P_a_s = P_a - P_shot_abacus
    r_oa = C_oa / onp.sqrt(onp.clip(P_o_s * P_a_s, 1e-300, None))
    ratio_oa = onp.where(P_a_s > 0, P_o_s / P_a_s, onp.nan)

    valid = (nm_o > 0) & (nm_a > 0)
    k_nyq = onp.pi * RES_CORE_TOTAL / BOXSIZE_CORE_TOTAL
    mask_sci = valid & (centers_o <= 0.1)
    print(f"\n=== Result (k_Nyq={k_nyq:.3f}, TILED 2x2x2, buffer={BUFFER_MPC:.0f} Mpc/h, "
         f"tapered upsample) ===", flush=True)
    print(f"  P_ratio, all valid k: mean={ratio_oa[valid].mean():.4f}  std={ratio_oa[valid].std():.4f}",
         flush=True)
    print(f"  P_ratio, k<=0.1: mean={ratio_oa[mask_sci].mean():.4f}  std={ratio_oa[mask_sci].std():.4f}",
         flush=True)
    print(f"  r(k), all valid k: mean={onp.nanmean(r_oa[valid]):.4f}  std={onp.nanstd(r_oa[valid]):.4f}",
         flush=True)
    print(f"  r(k), k<=0.1: mean={onp.nanmean(r_oa[mask_sci]):.4f}  std={onp.nanstd(r_oa[mask_sci]):.4f}",
         flush=True)
    for i in onp.where(valid)[0][::max(1, valid.sum() // 20)]:
        print(f"    k={centers_o[i]:.4f}  P_ratio={ratio_oa[i]:.4f}  r={r_oa[i]:.4f}  "
             f"n_modes={nm_o[i]}", flush=True)

    result = dict(res_super=RES_SUPER, boxsize_super=BOXSIZE_SUPER, res_core_total=RES_CORE_TOTAL,
                 boxsize_core_total=BOXSIZE_CORE_TOTAL, dx=DX, n_chunks_per_axis=N_CHUNKS_PER_AXIS,
                 res_sub_core=RES_SUB_CORE, buf_cells=BUF_CELLS, buffer_mpc=BUFFER_MPC,
                 res_sub_local=RES_SUB_LOCAL, taper_frac=0.25, z_init=Z_INIT, z_final=Z_FINAL,
                 n_p=N_P, n_sample_in_crop=n_sample_in_crop, n_dropped=int(n_dropped),
                 mean_ratio=float(ratio_oa[valid].mean()), std_ratio=float(ratio_oa[valid].std()),
                 mean_ratio_sci=float(ratio_oa[mask_sci].mean()), std_ratio_sci=float(ratio_oa[mask_sci].std()),
                 mean_rk=float(onp.nanmean(r_oa[valid])), std_rk=float(onp.nanstd(r_oa[valid])),
                 mean_rk_sci=float(onp.nanmean(r_oa[mask_sci])),
                 k_centers=centers_o.tolist(), ratio=ratio_oa.tolist(), r_k=r_oa.tolist(),
                 n_modes=nm_o.tolist())
    with open(RESULTS_DIR / "abacus_matched_ic_500mpc_tiled.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved {RESULTS_DIR / 'abacus_matched_ic_500mpc_tiled.json'}", flush=True)

    # --- Figures ---
    SLAB_CELLS = 8
    iz0, iz1 = RES_CORE_TOTAL // 2 - SLAB_CELLS // 2, RES_CORE_TOTAL // 2 + SLAB_CELLS // 2

    def slab(d3):
        return onp.asarray(d3)[:, :, iz0:iz1].mean(axis=2)

    log_ours_final = onp.log10(onp.clip(1 + slab(delta_ours_final), 1e-3, None))
    log_abacus_final = onp.log10(onp.clip(1 + slab(delta_abacus_final), 1e-3, None))
    combined = onp.concatenate([log_ours_final.ravel(), log_abacus_final.ravel()])
    vmin, vmax = onp.percentile(combined, [0.5, 99.5])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6), constrained_layout=True)
    axes[0].imshow(log_ours_final.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                  extent=[0, BOXSIZE_CORE_TOTAL, 0, BOXSIZE_CORE_TOTAL], interpolation="nearest")
    axes[0].set_title(f"HYP-PM (matched IC, TILED 2x2x2, 100 Mpc/h buffer, tapered), z={Z_FINAL}")
    axes[1].imshow(log_abacus_final.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                  extent=[0, BOXSIZE_CORE_TOTAL, 0, BOXSIZE_CORE_TOTAL], interpolation="nearest")
    axes[1].set_title(f"Abacus real field, same [0,{BOXSIZE_CORE_TOTAL:.0f})$^3$ window, z={Z_FINAL}")
    for ax in axes:
        ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
    fig.suptitle(f"Phase-matched final density slice, TILED + full buffer + tapered upsample "
                f"(r(k)={result['mean_rk_sci']:.3f} at k<=0.1) --\nsame colorscale, dx={DX:.4f} "
                f"Mpc/h", y=1.05)
    fig.savefig(RESULTS_DIR / "abacus_matched_ic_500mpc_tiled_final_slice.png", dpi=140,
               bbox_inches="tight")
    print(f"saved {RESULTS_DIR / 'abacus_matched_ic_500mpc_tiled_final_slice.png'}", flush=True)

    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    ax2a.plot(centers_o[valid], ratio_oa[valid], "o-", ms=3, lw=0.8, color="#2a6f97",
             label=f"tiled, full buffer, tapered (mean={result['mean_ratio']:.3f})")
    ax2a.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2a.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax2a.set_ylabel(r"$P_{\rm ours}/P_{\rm Abacus}$")
    ax2a.set_title(f"Phase-matched, TILED 2x2x2, {BUFFER_MPC:.0f} Mpc/h buffer, tapered upsample "
                  f"-- {valid.sum()} k-bins\nRES_CORE_TOTAL={RES_CORE_TOTAL}, "
                  f"BOXSIZE_CORE={BOXSIZE_CORE_TOTAL:.0f} Mpc/h, N_p={N_P}")
    ax2a.legend(fontsize=9); ax2a.set_ylim(0.0, 2.0)

    ax2b.plot(centers_o[valid], r_oa[valid], "o-", ms=3, lw=0.8, color="#c1440e",
             label=f"r(k) (mean={result['mean_rk']:.3f}, k<=0.1: {result['mean_rk_sci']:.3f})")
    ax2b.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2b.axhline(0.0, color="gray", lw=0.5, ls=":")
    ax2b.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax2b.set_xlabel("k [h/Mpc]"); ax2b.set_ylabel(r"$r(k)$")
    ax2b.legend(fontsize=9); ax2b.set_ylim(-0.2, 1.1)
    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "abacus_matched_ic_500mpc_tiled_pk_rk.png", dpi=140,
                bbox_inches="tight")
    print(f"saved {RESULTS_DIR / 'abacus_matched_ic_500mpc_tiled_pk_rk.png'}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


def run_one_subchunk_cli(ix, iy, iz):
    """CLI entry point for running a single sub-chunk in its own process (4-way GPU-parallel
    launch, this project's own established pattern for independent embarrassingly-parallel work)."""
    q_grid, gp_grid = build_super_box_kernels()
    run_subchunk(ix, iy, iz, q_grid, gp_grid)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4:
        run_one_subchunk_cli(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
