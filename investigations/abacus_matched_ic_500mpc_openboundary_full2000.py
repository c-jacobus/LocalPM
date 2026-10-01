"""Per explicit user request ("fix the OOM and try the full 2000 Mpc/h box"): rerun the clean
open-boundary test with the buffer/ghost sourced from the TRUE full native Abacus box (RES_SUPER=
576, BOXSIZE_SUPER=2000 Mpc/h) instead of the 1000 Mpc/h compromise used in
`abacus_matched_ic_500mpc_openboundary_clean.py` / the inflow-BC sweep. The OOM (an unchunked
elementwise `q_full_flat + psi_2lpt(...)` materializing a (191M,3) float64 array every BullFrog
step, before `scatter()`'s own `chunk_size` ever gets a chance to help) is fixed by
`abacus_openboundary_inflow_core.chunked_ghost_density` (verified to match the unchunked path to
~2e-16 relative in `verify_chunked_ghost_density.py`).

Same core (500 Mpc/h, native dx=3.4722, single chunk, no tiling, no upsampling) and same buffer
width (30 cells, ~104 Mpc/h) as the earlier clean test -- only the super-box extent changes, so
this isolates exactly the effect the earlier test's own super-box compromise was suspected of
causing (periodic wraparound at only 1000 Mpc/h, close to the very modes being measured).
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
from abacus_matched_ic_500mpc import (RES_NATIVE_FULL, BOXSIZE_FULL, DX, A_INI, A_END,
                                      COSMO_KWARGS, DENS_PATH, deconvolve)
from abacus_halo_catalog_ground_truth import build_halo_plus_field_ground_truth
from abacus_openboundary_inflow_core import run_open_buffered_subbox_inflow_checkpointed
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_ob_full2000")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_CORE = 144
BUF_CELLS = 30  # ~104.17 Mpc/h, same as the earlier clean/inflow tests
BOXSIZE_CORE = RES_CORE * DX  # 500.0
RES_LOCAL = RES_CORE + 2 * BUF_CELLS  # 204

RES_SUPER = RES_NATIVE_FULL     # 576 -- the TRUE full native Abacus box, no compromise
BOXSIZE_SUPER = BOXSIZE_FULL    # 2000.0
N_CHUNKS_GHOST = 32             # 191102976 / 32 = 5,971,968 particles/chunk, comfortably small
SHELL_WIDTHS = [0, 10]          # 0 = baseline; 10 = this project's own established default


def patch_bwt():
    bwt.RES_SUPER = RES_SUPER
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
    bwt.DX = DX
    bwt.A_INI = A_INI
    bwt.A_END = A_END
    bwt.N_P = 6
    print(f"[patched bwt] RES_SUPER={bwt.RES_SUPER} BOXSIZE_SUPER={bwt.BOXSIZE_SUPER} "
         f"DX={bwt.DX:.6f} A_INI={bwt.A_INI:.6e} A_END={bwt.A_END:.6f} N_P={bwt.N_P} "
         f"TAU={bwt.TAU:.4e}", flush=True)


def build_full_kernels(force=False):
    out_path = CACHE_DIR / f"full_kernels_res{RES_SUPER}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["q"], d["grad_phi_ini"], d["grad_inv_mu2"]

    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"loaded ic_dens_N576 (full, no crop), {time.time()-t0:.1f}s", flush=True)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS,
                        precision="double").with_timetables())
    cosmo = dj_cosmo.cosmo
    D_i = float(forcesplit.growth_D(cosmo, A_INI))

    psi_1, _ = fft_2lpt(jnp.asarray(density_576), BOXSIZE_SUPER, aliased=True)
    del density_576
    gc.collect()
    grad_phi_ini = onp.asarray(psi_1) / D_i
    del psi_1
    gc.collect()
    print(f"psi_1 (Zel'dovich-only) computed, D_i={D_i:.6e}, {time.time()-t0:.1f}s", flush=True)

    dj_grid = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS,
                      precision="double")
    q = onp.asarray(dj_grid.q)
    grad_inv_mu2 = onp.zeros_like(grad_phi_ini)

    onp.savez(out_path, q=q.astype(onp.float32), grad_phi_ini=grad_phi_ini.astype(onp.float32),
             grad_inv_mu2=grad_inv_mu2.astype(onp.float32))
    print(f"saved {out_path}, {time.time()-t0:.1f}s", flush=True)
    return q, grad_phi_ini, grad_inv_mu2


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
    print(f"=== Open-boundary test, TRUE full native super-box: RES_SUPER={RES_SUPER}, "
         f"BOXSIZE_SUPER={BOXSIZE_SUPER:.0f} Mpc/h, core={BOXSIZE_CORE:.0f} Mpc/h, "
         f"buffer={BUF_CELLS*DX:.1f} Mpc/h, n_chunks_ghost={N_CHUNKS_GHOST} ===", flush=True)

    q, grad_phi_ini, grad_inv_mu2 = build_full_kernels()
    print(f"full kernels ready, dtype q={q.dtype}, {time.time()-t0:.1f}s", flush=True)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS,
                        precision="double").with_timetables())
    cosmo = dj_cosmo.cosmo
    lo, hi = -BUF_CELLS, RES_CORE + BUF_CELLS

    delta_gt, P_shot_gt, n_eff = build_halo_plus_field_ground_truth(res_core=RES_CORE,
                                                                    boxsize_core=BOXSIZE_CORE)
    delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE_CORE, RES_CORE)
    print(f"ground truth ready, {time.time()-t0:.1f}s", flush=True)

    results = {}
    for sw in SHELL_WIDTHS:
        out_path_pos = CACHE_DIR / f"pos_local_sw{sw}.npz"
        if out_path_pos.exists():
            print(f"[cache hit] {out_path_pos}", flush=True)
            pos_local = onp.load(out_path_pos)["pos_local"]
        else:
            t1 = time.time()
            pos_local, n_part_local_ret, boxsize_local_ret, res_local_ret = \
                run_open_buffered_subbox_inflow_checkpointed(
                    cosmo, jnp.asarray(q, dtype=jnp.float64),
                    jnp.asarray(grad_phi_ini, dtype=jnp.float64),
                    jnp.asarray(grad_inv_mu2, dtype=jnp.float64), lo, hi, shell_width=sw,
                    n_chunks_ghost=N_CHUNKS_GHOST, apply_correction=True,
                    warm_start_predictor="growth_scaled", warmstart_step0=1000,
                    warmstart_per_step=0)
            pos_local = onp.asarray(pos_local)
            print(f"shell_width={sw}: n_part_local={n_part_local_ret} res_local={res_local_ret} "
                 f"({time.time()-t1:.1f}s)", flush=True)
            onp.savez(out_path_pos, pos_local=pos_local.astype(onp.float32))

        k_c, r_k, P_ratio, valid, nm = rk_from_pos(pos_local, delta_gt_deconv, P_shot_gt)
        results[sw] = dict(k=k_c, r_k=r_k, P_ratio=P_ratio, valid=valid, nm=nm)

        mask_sci = valid & (k_c <= 0.1)
        mask_07 = valid & (k_c <= 0.7)
        first99 = next((k_c[i] for i in onp.where(valid)[0]
                        if onp.isfinite(r_k[i]) and r_k[i] < 0.99), None)
        first90 = next((k_c[i] for i in onp.where(valid)[0]
                        if onp.isfinite(r_k[i]) and r_k[i] < 0.90), None)
        print(f"\nshell_width={sw}: r(k) k<=0.1 mean={onp.nanmean(r_k[mask_sci]):.4f}  "
             f"k<=0.7 mean={onp.nanmean(r_k[mask_07]):.4f}  first<0.99={first99}  "
             f"first<0.90={first90}", flush=True)
        for i in onp.where(valid)[0][:10]:
            print(f"    k={k_c[i]:.4f}  r={r_k[i]:.4f}  P_ratio={P_ratio[i]:.4f}  n_modes={nm[i]}",
                 flush=True)

    print("\ncompare: PERIODIC RES=144/BOX=500   r(k<=0.1)=0.9850  r(k<=0.7)=0.6559  "
         "<0.99@0.0554  <0.90@0.1801", flush=True)
    print("         PERIODIC RES=288/BOX=1000  r(k<=0.1)=0.9921  r(k<=0.7)=0.7818  "
         "<0.99@0.0719  <0.90@0.2341", flush=True)
    print("         OPEN BC, super=1000 Mpc/h  r(k<=0.1)=0.9646  r(k<=0.7)=0.7437  "
         "<0.99@0.0172  <0.90@0.2174", flush=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    colors = {0: "#888888", 10: "#c1440e"}
    for sw in SHELL_WIDTHS:
        r = results[sw]
        v = r["valid"]
        ax1.plot(r["k"][v], r["P_ratio"][v], "o-", ms=3, lw=0.9, color=colors.get(sw),
                 label=f"shell_width={sw}")
        ax2.plot(r["k"][v], r["r_k"][v], "o-", ms=3, lw=0.9, color=colors.get(sw),
                 label=f"shell_width={sw}")
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax1.set_xscale("log")
    ax1.set_ylabel(r"$P_{\rm ratio}$ vs ground truth")
    ax1.set_title(f"Open-boundary, TRUE full native super-box ({BOXSIZE_SUPER:.0f} Mpc/h): "
                 f"core={BOXSIZE_CORE:.0f} Mpc/h, buffer={BUF_CELLS*DX:.0f} Mpc/h")
    ax1.legend(fontsize=9)
    ax1.set_ylim(0.0, 2.0)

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
    out_path = RESULTS_DIR / "abacus_matched_ic_500mpc_openboundary_full2000.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
