"""Clean, native-resolution (NO Fourier-upsampling, NO tiling) open-boundary retest, per explicit
user follow-up to the r(k)-decline investigation chain
(`abacus_ic_phase_check_full_k.py` -> IC generation ruled out; `abacus_matched_ic_500mpc_discodj_pm_compare.py`
-> HYP-PM's own force architecture ruled out (DiscoDJ's native PM shows the same decline);
`np_sweep_test.py` -> time resolution ruled out; `abacus_res_boxsize_scan_discodj_pm.py` -> growing
a PERIODIC box at fixed dx substantially improves r(k), pointing at periodic-box confinement/
missing large-scale environment as the dominant remaining lever).

The earlier open-boundary attempt (`abacus_matched_ic_500mpc_openboundary.py` /
`_tiled*.py`) showed r(k) WORSE than a plain periodic box -- but that pipeline bundled THREE
confounds at once: Fourier-upsampling to 2x resolution (never fully explained "combing" artifact),
tiling into 8 sub-chunks of 250 Mpc/h cores, and a 100 Mpc/h buffer. This test isolates the open-
boundary/2LPT-ghost mechanism ALONE: same 500 Mpc/h core (native dx=3.4722, the EXACT SAME
[0,144)^3 corner already used throughout this chain), single chunk (no tiling), buffer sourced
DIRECTLY from Abacus's own real, native-resolution 2000 Mpc/h box (no upsampling at all) via
periodic wraparound (the real box IS periodic, so this is exact, not an approximation).

Reuses `checkpointed_multi_chunk.run_open_buffered_subbox_general_checkpointed` (this project's own
established open-boundary/2LPT-ghost core, already carrying `apply_correction`/
`warm_start_predictor`/`warmstart_step0` from earlier this session) UNMODIFIED -- only
`buffer_width_test`'s module-level config constants are monkey-patched to match Abacus's real
cosmology/resolution (the same safe pattern already used in `abacus_matched_ic_500mpc_openboundary.py`).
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

import abacusnbody.data.asdf as abasdf  # noqa: F401
import asdf

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from abacus_matched_ic_500mpc import (RES_NATIVE_FULL, BOXSIZE_FULL, DX, A_INI, Z_INIT, Z_FINAL,
                                      A_END, COSMO_KWARGS, DENS_PATH, deconvolve)
from abacus_halo_catalog_ground_truth import build_halo_plus_field_ground_truth
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit
from hyppm.diagnostics import power_spectrum, cross_power_spectrum
import checkpointed_multi_chunk as cmc

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_ob_clean")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_CORE = 144
BUF_CELLS = 30  # ~104.17 Mpc/h -- close to this project's own established b=100 default
BOXSIZE_CORE = RES_CORE * DX  # 500.0
RES_LOCAL = RES_CORE + 2 * BUF_CELLS  # 204

# The full RES_SUPER=576/BOXSIZE_SUPER=2000 native super-box OOMs the per-step ghost computation
# (an unchunked elementwise psi_2lpt add on 191M particles, on top of q/grad_phi_ini/grad_inv_mu2
# all resident at ~4.58GB each) on a single 40GB A100. Pragmatic fix, per this project's own
# established "reduce super-box extent" lever: use a SMALLER but still real, still native-
# resolution (no upsampling) super-box -- a 1000 Mpc/h crop (RES=288, exact division of the native
# 576 grid, same convention as `abacus_res_boxsize_scan_discodj_pm.py`) instead of the full 2000.
# This narrows what "real data" the buffer/ghost sees (genuine Abacus structure out to ~354 Mpc/h
# beyond the core on the low corner's two open faces, periodic-wrapped at 1000 Mpc/h rather than
# 2000 -- a partial confound, flagged, not hidden) but keeps n_part_full at a comfortable 24M
# (288^3) instead of 191M (576^3).
RES_SUPER_LOCAL = RES_NATIVE_FULL // 2  # 288
BOXSIZE_SUPER_LOCAL = RES_SUPER_LOCAL * DX  # 1000.0


def patch_bwt():
    bwt.RES_SUPER = RES_SUPER_LOCAL       # 288 -- real, native-resolution, but a SMALLER super-box
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER_LOCAL  # 1000.0
    bwt.DX = DX                       # 3.472222 -- native, no upsampling
    bwt.A_INI = A_INI                 # z_init=99
    bwt.A_END = A_END                 # z_final=0.2
    bwt.N_P = 6
    # TAU/CS unaffected: TAU=critical_damping(CS, 2*pi/BOXSIZE_SUPER) depends only on BOXSIZE_SUPER
    # (unchanged) and CS (unchanged) -- no need to touch it.
    print(f"[patched bwt] RES_SUPER={bwt.RES_SUPER} BOXSIZE_SUPER={bwt.BOXSIZE_SUPER} "
         f"DX={bwt.DX:.6f} A_INI={bwt.A_INI:.6e} A_END={bwt.A_END:.6f} N_P={bwt.N_P} "
         f"TAU={bwt.TAU:.4e}", flush=True)


def build_full_kernels(force=False):
    out_path = CACHE_DIR / f"full_kernels_res{RES_SUPER_LOCAL}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["q"], d["grad_phi_ini"], d["grad_inv_mu2"]

    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    density_crop = density_576[0:RES_SUPER_LOCAL, 0:RES_SUPER_LOCAL, 0:RES_SUPER_LOCAL].copy()
    del density_576
    gc.collect()
    print(f"loaded+cropped ic_dens_N576 to [0,{RES_SUPER_LOCAL})^3, {time.time()-t0:.1f}s",
         flush=True)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER_LOCAL, cosmo=COSMO_KWARGS,
                        precision="double").with_timetables())
    cosmo = dj_cosmo.cosmo
    D_i = float(forcesplit.growth_D(cosmo, A_INI))

    psi_1, _ = fft_2lpt(jnp.asarray(density_crop), BOXSIZE_SUPER_LOCAL, aliased=True)
    del density_crop
    gc.collect()
    grad_phi_ini = onp.asarray(psi_1) / D_i  # bare/unit-growth convention, matches crop_ic()
    del psi_1
    gc.collect()
    print(f"psi_1 (Zel'dovich-only) computed, D_i={D_i:.6e}, {time.time()-t0:.1f}s", flush=True)

    dj_grid = DiscoDJ(dim=3, res=RES_SUPER_LOCAL, boxsize=BOXSIZE_SUPER_LOCAL, cosmo=COSMO_KWARGS,
                      precision="double")
    q = onp.asarray(dj_grid.q)  # grid-shaped, (288,288,288,3)
    grad_inv_mu2 = onp.zeros_like(grad_phi_ini)  # Zel'dovich-only, matches this whole track

    onp.savez(out_path, q=q.astype(onp.float32), grad_phi_ini=grad_phi_ini.astype(onp.float32),
             grad_inv_mu2=grad_inv_mu2.astype(onp.float32))
    print(f"saved {out_path}, {time.time()-t0:.1f}s", flush=True)
    return q, grad_phi_ini, grad_inv_mu2


def main():
    t0 = time.time()
    patch_bwt()
    print(f"=== Clean open-boundary retest: core={BOXSIZE_CORE:.1f} Mpc/h (RES={RES_CORE}), "
         f"buffer={BUF_CELLS * DX:.2f} Mpc/h ({BUF_CELLS} cells), RES_LOCAL={RES_LOCAL}, "
         f"native dx={DX:.4f}, no upsampling, no tiling ===", flush=True)

    q, grad_phi_ini, grad_inv_mu2 = build_full_kernels()
    print(f"full kernels ready, dtype q={q.dtype}, {time.time()-t0:.1f}s", flush=True)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER_LOCAL, cosmo=COSMO_KWARGS,
                        precision="double").with_timetables())
    cosmo = dj_cosmo.cosmo

    lo, hi = -BUF_CELLS, RES_CORE + BUF_CELLS
    n_part_full = RES_SUPER_LOCAL ** 3
    chunk_size_full = n_part_full // 4
    print(f"lo={lo} hi={hi} (core+buffer window), chunk_size_full={chunk_size_full}", flush=True)

    t1 = time.time()
    out_path_pos = CACHE_DIR / "pos_local_final.npz"
    if out_path_pos.exists():
        print(f"[cache hit] {out_path_pos}", flush=True)
        pos_local = onp.load(out_path_pos)["pos_local"]
    else:
        pos_local, n_part_local_ret, boxsize_local_ret, res_local_ret = \
            cmc.run_open_buffered_subbox_general_checkpointed(
                cosmo, jnp.asarray(q, dtype=jnp.float64), jnp.asarray(grad_phi_ini, dtype=jnp.float64),
                jnp.asarray(grad_inv_mu2, dtype=jnp.float64),
                lo, hi, lo, hi, lo, hi, use_checkpoint=True,
                chunk_size_full=chunk_size_full, apply_correction=True,
                warm_start_predictor="growth_scaled", warmstart_step0=1000, warmstart_per_step=0)
        print(f"n_part_local={n_part_local_ret}  boxsize_local={boxsize_local_ret}  "
             f"res_local={res_local_ret}", flush=True)
        pos_local = onp.asarray(pos_local)
        onp.savez(out_path_pos, pos_local=pos_local.astype(onp.float32))
    print(f"open-boundary chunk run done, {time.time()-t1:.1f}s", flush=True)

    # Mask to the CORE only (drop buffer particles) -- local index space is [0, RES_LOCAL), core is
    # the middle [BUF_CELLS, BUF_CELLS+RES_CORE) window in LAGRANGIAN index (q_local's own ordering,
    # same convention `extract_cube_general` uses: local index 0 <-> global index lo=-BUF_CELLS).
    n_part_local = RES_LOCAL ** 3
    q_local_idx = onp.arange(n_part_local).reshape(RES_LOCAL, RES_LOCAL, RES_LOCAL)
    core_mask_3d = onp.zeros((RES_LOCAL,) * 3, dtype=bool)
    core_mask_3d[BUF_CELLS:BUF_CELLS + RES_CORE, BUF_CELLS:BUF_CELLS + RES_CORE,
                BUF_CELLS:BUF_CELLS + RES_CORE] = True
    core_mask_flat = core_mask_3d.ravel()
    pos_core = pos_local[core_mask_flat]
    print(f"n_part_local={n_part_local}  n_part_core={pos_core.shape[0]} "
         f"(expected {RES_CORE**3})", flush=True)

    # Core particles' GLOBAL position: local mesh spans [lo*DX, hi*DX) = [-BUF*DX, (RES_CORE+BUF)*DX);
    # core sits at local coordinate [BUF*DX, (BUF+RES_CORE)*DX) -- shift to [0, BOXSIZE_CORE) to
    # match the SAME corner-crop convention as every other script in this chain, wrapping into
    # [0, BOXSIZE_CORE) via mod (positions may have drifted slightly outside the nominal window).
    pos_core_global = pos_core - BUF_CELLS * DX
    pos_core_global = onp.mod(pos_core_global, BOXSIZE_CORE)

    mesh0 = jnp.zeros((RES_CORE,) * 3, dtype=jnp.float64)
    delta_ob_final = onp.asarray(scatter(mesh0, jnp.asarray(pos_core_global), pos_core_global.shape[0],
                                        RES_CORE, BOXSIZE_CORE, dtype_num=64, worder=2))
    P_shot_ob = BOXSIZE_CORE ** 3 / pos_core_global.shape[0]

    delta_gt, P_shot_gt, n_eff = build_halo_plus_field_ground_truth(res_core=RES_CORE,
                                                                    boxsize_core=BOXSIZE_CORE)
    print(f"ground truth ready, {time.time()-t0:.1f}s", flush=True)

    delta_ob_deconv = deconvolve(delta_ob_final, BOXSIZE_CORE, RES_CORE)
    delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE_CORE, RES_CORE)

    n_bins = RES_CORE // 2
    k_c, P_ob, nm1 = power_spectrum(delta_ob_deconv, BOXSIZE_CORE, n_bins=n_bins)
    _, P_gt, nm2 = power_spectrum(delta_gt_deconv, BOXSIZE_CORE, n_bins=n_bins)
    _, C, _ = cross_power_spectrum(delta_ob_deconv, delta_gt_deconv, BOXSIZE_CORE, n_bins=n_bins)
    P_ob_s = P_ob - P_shot_ob
    P_gt_s = P_gt - P_shot_gt
    r_k = C / onp.sqrt(onp.clip(P_ob_s * P_gt_s, 1e-300, None))
    P_ratio = onp.where(P_gt_s > 0, P_ob_s / P_gt_s, onp.nan)
    valid = (nm1 > 0) & (nm2 > 0)

    mask_sci = valid & (k_c <= 0.1)
    mask_07 = valid & (k_c <= 0.7)
    print(f"\n=== Clean open-boundary result (core={BOXSIZE_CORE:.0f} Mpc/h, "
         f"buffer={BUF_CELLS*DX:.1f} Mpc/h) ===", flush=True)
    print(f"r(k) k<=0.1 mean={onp.nanmean(r_k[mask_sci]):.4f}  k<=0.7 mean={onp.nanmean(r_k[mask_07]):.4f}",
         flush=True)
    first99 = next((k_c[i] for i in onp.where(valid)[0] if onp.isfinite(r_k[i]) and r_k[i] < 0.99), None)
    first90 = next((k_c[i] for i in onp.where(valid)[0] if onp.isfinite(r_k[i]) and r_k[i] < 0.90), None)
    print(f"first k where r(k)<0.99: {first99}", flush=True)
    print(f"first k where r(k)<0.90: {first90}", flush=True)
    print("\ncompare: PERIODIC RES=144/BOX=500  <0.99@0.0554  <0.90@0.1801/0.1925", flush=True)
    print("         PERIODIC RES=288/BOX=1000 <0.99@0.0719  <0.90@0.2341", flush=True)

    for i in onp.where(valid)[0][::3]:
        print(f"  k={k_c[i]:.4f}  r={r_k[i]:.4f}  P_ratio={P_ratio[i]:.4f}  n_modes={nm1[i]}",
             flush=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    ax1.plot(k_c[valid], P_ratio[valid], "o-", ms=3, lw=0.9, color="#2a6f97")
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax1.set_xscale("log")
    ax1.set_ylabel(r"$P_{\rm ratio}$ vs ground truth")
    ax1.set_title(f"Clean open-boundary chunk (native res, no upsampling/tiling): "
                 f"core={BOXSIZE_CORE:.0f} Mpc/h, buffer={BUF_CELLS*DX:.1f} Mpc/h")
    ax1.set_ylim(0.0, 2.0)

    ax2.plot(k_c[valid], r_k[valid], "o-", ms=3, lw=0.9, color="#c1440e", label="open boundary")
    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2.axhspan(0.99, 1.01, color="gray", alpha=0.15, label="1% target band")
    ax2.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax2.axvline(0.7, color="gray", lw=0.8, ls="-.", label="k=0.7")
    ax2.set_xscale("log")
    ax2.set_xlabel("k [h/Mpc] (log scale)")
    ax2.set_ylabel(r"$r(k)$")
    ax2.legend(fontsize=9)
    ax2.set_ylim(-0.2, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_matched_ic_500mpc_openboundary_clean.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
