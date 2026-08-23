"""Full-k, log-k r(k)/P(k) diagnosis of the CLEANEST available dynamical test -- reuses the
already-cached `our_method_res144.npz` from `abacus_matched_ic_500mpc.py` (periodic box, NO
tiling, NO open boundary, NO Fourier-upsampling -- Abacus's own native ic_dens_N576 resolution,
real-cropped, no resampling at all) so this measures the dynamics' OWN contribution to any r(k)
decline, isolated from every piece of machinery this project has since added on top (which could
in principle introduce their own artifacts, e.g. the still-unexplained "combing" texture from the
Fourier-upsampling path).

Motivation: `abacus_ic_phase_check_full_k.py` (this session, immediately prior) just showed our own
`fft_2lpt`-derived displacement matches Abacus's OWN REAL ic_disp field to r(k)>0.9998 at EVERY k up
to native Nyquist (k_Nyq=0.905) -- ruling out an IC-generation/transfer-function inconsistency as
the source of the previously-reported r(k) decline. If the decline is real and already present in
THIS simplest dynamical test (no upsampling/tiling to blame), it must be introduced during the
z=99->z=0.2 nonlinear evolution itself (periodic-box confinement, FD-vs-spectral force gap, or
genuine chaos) -- not at the IC stage.

Ground truth: the accurate halo_info (exact N, x_L2com) + field_rv_A (3% diffuse) combination
already built and validated in `abacus_halo_catalog_ground_truth.py` (confirmed near-identical to
the plain 3%-subsample ground truth at every k up to ~1.5, decisively ruling out subsampling as an
r(k) driver) -- built here at RES=144/BOXSIZE=500 to match this specific test.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.table import Table

from discodj.core.scatter_and_gather import scatter

from abacus_matched_ic_500mpc import RES, BOXSIZE, DX, CACHE_DIR, deconvolve
from abacus_halo_catalog_ground_truth import build_halo_plus_field_ground_truth
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
POWER_DIR = ("/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/power/"
            "AbacusSummit_base_c000_ph000/z0.200")


def load_official_spectrum(label="pack9"):
    t = Table.read(f"{POWER_DIR}/{label}/power_nfft2048.csv", format="ascii.ecsv")
    kavg = onp.asarray(t["kavg"], dtype=onp.float64)
    power = onp.asarray(t["power"], dtype=onp.float64)
    valid = ~onp.isnan(kavg) & (kavg > 0)
    return kavg[valid], power[valid]


def main():
    t0 = time.time()
    print(f"=== Full-k diagnosis, cleanest test: RES={RES}, BOXSIZE={BOXSIZE}, dx={DX:.4f} "
         "(native, no tiling/OB/upsampling) ===", flush=True)

    d = onp.load(CACHE_DIR / f"our_method_res{RES}.npz")
    pos_ours = d["pos"]
    n_part = RES ** 3
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_ours_final = onp.asarray(scatter(mesh0, jnp.asarray(pos_ours), n_part, RES, BOXSIZE,
                                          dtype_num=64, worder=2))
    P_shot_ours = BOXSIZE ** 3 / n_part
    print(f"loaded cached our_method positions, {time.time()-t0:.1f}s", flush=True)

    delta_gt, P_shot_gt, n_eff = build_halo_plus_field_ground_truth(res_core=RES, boxsize_core=BOXSIZE)
    print(f"halo+field ground truth ready (n_eff={n_eff:.3e}), {time.time()-t0:.1f}s", flush=True)

    delta_ours_deconv = deconvolve(delta_ours_final, BOXSIZE, RES)
    delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE, RES)

    n_bins = RES // 2
    k_c, P_ours, nm_o = power_spectrum(delta_ours_deconv, BOXSIZE, n_bins=n_bins)
    _, P_gt, nm_g = power_spectrum(delta_gt_deconv, BOXSIZE, n_bins=n_bins)
    _, C, _ = cross_power_spectrum(delta_ours_deconv, delta_gt_deconv, BOXSIZE, n_bins=n_bins)

    P_ours_s = P_ours - P_shot_ours
    P_gt_s = P_gt - P_shot_gt
    r_k = C / onp.sqrt(onp.clip(P_ours_s * P_gt_s, 1e-300, None))
    P_ratio = onp.where(P_gt_s > 0, P_ours_s / P_gt_s, onp.nan)

    valid = (nm_o > 0) & (nm_g > 0)
    k_nyq = onp.pi * RES / BOXSIZE
    kavg_off, power_off = load_official_spectrum("pack9")
    P_official_interp = onp.interp(k_c[valid], kavg_off, power_off)
    P_ratio_official = P_ours_s[valid] / P_official_interp

    print(f"\n=== r(k)/P(k) vs halo+field ground truth (k_Nyq={k_nyq:.3f}) ===", flush=True)
    print(f"{'k':>9s} {'r(k)':>9s} {'P_ratio(gt)':>12s} {'P_ratio(off)':>13s} {'n_modes':>9s}",
         flush=True)
    idx_valid = onp.where(valid)[0]
    for j, i in enumerate(idx_valid):
        flag = ""
        if onp.isfinite(r_k[i]) and r_k[i] < 0.99:
            flag = "  <1%"
        if onp.isfinite(r_k[i]) and r_k[i] < 0.90:
            flag = "  <10% !!!"
        print(f"{k_c[i]:9.4f} {r_k[i]:9.4f} {P_ratio[i]:12.4f} {P_ratio_official[j]:13.4f} "
             f"{nm_o[i]:9d}{flag}", flush=True)

    mask_sci = valid & (k_c <= 0.1)
    mask_07 = valid & (k_c <= 0.7)
    print(f"\nr(k) k<=0.1 mean={onp.nanmean(r_k[mask_sci]):.4f}  "
         f"r(k) k<=0.7 mean={onp.nanmean(r_k[mask_07]):.4f}", flush=True)
    first99 = next((k_c[i] for i in idx_valid if onp.isfinite(r_k[i]) and r_k[i] < 0.99), None)
    first90 = next((k_c[i] for i in idx_valid if onp.isfinite(r_k[i]) and r_k[i] < 0.90), None)
    print(f"first k where r(k)<0.99: {first99}", flush=True)
    print(f"first k where r(k)<0.90: {first90}", flush=True)

    # --- Figure: log-k, full range ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    ax1.plot(k_c[valid], P_ratio_official, "o-", ms=3, lw=0.9, color="#2a6f97",
             label="P_ratio vs Abacus OFFICIAL spectrum")
    ax1.plot(k_c[valid], P_ratio[valid], "s-", ms=2.5, lw=0.7, color="#7fa8c9", alpha=0.7,
             label="P_ratio vs halo+field ground truth (this crop)")
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.axhspan(0.99, 1.01, color="gray", alpha=0.15)
    ax1.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax1.axvline(0.7, color="gray", lw=0.8, ls="-.")
    ax1.set_xscale("log")
    ax1.set_ylabel(r"$P_{\rm ours}/P_{\rm truth}$")
    ax1.set_title(f"Cleanest dynamical test (native res, no tiling/OB/upsample): "
                 f"RES={RES}, BOX={BOXSIZE:.0f} Mpc/h, N_p=6")
    ax1.legend(fontsize=9)
    ax1.set_ylim(0.0, 2.0)

    ax2.plot(k_c[valid], r_k[valid], "o-", ms=3, lw=0.9, color="#c1440e",
             label="r(k) vs halo+field ground truth")
    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2.axhspan(0.99, 1.01, color="gray", alpha=0.15, label="1% target band")
    ax2.axhline(0.0, color="gray", lw=0.5, ls=":")
    ax2.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax2.axvline(0.7, color="gray", lw=0.8, ls="-.", label="k=0.7")
    ax2.set_xscale("log")
    ax2.set_xlabel("k [h/Mpc] (log scale)")
    ax2.set_ylabel(r"$r(k)$")
    ax2.set_title("r(k) -- dynamics-only contribution (IC stage independently confirmed clean)")
    ax2.legend(fontsize=9)
    ax2.set_ylim(-0.2, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_matched_ic_500mpc_full_k_diagnosis.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
