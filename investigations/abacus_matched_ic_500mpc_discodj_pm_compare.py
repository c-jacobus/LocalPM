"""Decisive follow-up to `abacus_matched_ic_500mpc_full_k_diagnosis.py`: that test found r(k) (our
own HYP-PM result vs Abacus's real z=0.2 field) already declines below 0.99 by k=0.055 and below
0.90 by k=0.19, in the SIMPLEST possible setup (periodic box, native resolution, no tiling/open-
boundary/upsampling machinery to blame) -- and a companion IC-level test just showed our own ICs
match Abacus's REAL displacement field to r(k)>0.9998 at every k up to native Nyquist. So the
decline is a DYNAMICS-stage effect, not an IC-generation one.

This test asks the next natural question: is that dynamics-stage decline SPECIFIC to HYP-PM's own
hyperbolic-residual force solve, or is it a property ANY few-step PM method would show at this box
size/step count (i.e. a generic quasi-N-body/few-large-step limitation, already documented
elsewhere in this project for AMPLITUDE/P(k) but not yet checked for PHASE/r(k) specifically)?
Reuses `discodj_pm_baseline_compare.build_discodj_pm_reference` UNMODIFIED -- the already-
established "two PM methods, same IC/schedule, only the force differs" technique -- run on the
EXACT SAME matched Abacus IC (same q, same delta_ini, same N_p=6 BullFrog schedule, same a_ini/
a_end) as `abacus_matched_ic_500mpc.py`'s own cleanest HYP-PM test, then compared against the SAME
halo+field ground truth AND directly against our own cached HYP-PM result.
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

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from abacus_matched_ic_500mpc import (RES, BOXSIZE, DX, Z_INIT, A_INI, Z_FINAL, A_END, N_P,
                                      COSMO_KWARGS, CACHE_DIR, crop_ic, deconvolve)
from abacus_halo_catalog_ground_truth import build_halo_plus_field_ground_truth
from discodj_pm_baseline_compare import build_discodj_pm_reference
from hyppm import driver, forcesplit
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def rk_pratio(delta_a, delta_b, boxsize, res, P_shot_a=0.0, P_shot_b=0.0, n_bins=None):
    if n_bins is None:
        n_bins = res // 2
    k_c, P_a, nm_a = power_spectrum(delta_a, boxsize, n_bins=n_bins)
    _, P_b, nm_b = power_spectrum(delta_b, boxsize, n_bins=n_bins)
    _, C, _ = cross_power_spectrum(delta_a, delta_b, boxsize, n_bins=n_bins)
    P_a_s = P_a - P_shot_a
    P_b_s = P_b - P_shot_b
    r_k = C / onp.sqrt(onp.clip(P_a_s * P_b_s, 1e-300, None))
    P_ratio = onp.where(P_b_s > 0, P_a_s / P_b_s, onp.nan)
    valid = (nm_a > 0) & (nm_b > 0)
    return k_c, r_k, P_ratio, valid, nm_a


def main():
    t0 = time.time()
    print(f"=== DiscoDJ-native-PM vs HYP-PM, same matched Abacus IC: RES={RES}, BOXSIZE={BOXSIZE}, "
         f"N_p={N_P} ===", flush=True)

    delta_ic, grad_phi_ini_zel, q = crop_ic()
    print(f"loaded cached matched IC, {time.time()-t0:.1f}s", flush=True)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    # crop_ic() already divided psi_1 by D_i to get grad_phi_ini_zel; build_discodj_pm_reference
    # instead expects the BARE (unit-growth) delta_ini and does its OWN fft_2lpt + D_i application
    # internally (matching abacus_ic_recovery_test.build_delta_true's established convention) --
    # so feed it delta_ic/D_i here, not delta_ic directly (else D_i gets applied twice).
    delta_ini_bare = jnp.asarray(delta_ic) / D_i
    print(f"D(a_ini={A_INI:.4e})={D_i:.6e}", flush=True)

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    q_j = jnp.asarray(q)

    t1 = time.time()
    mesh_discodj = build_discodj_pm_reference(delta_ini_bare, cosmo, COSMO_KWARGS, q_j, schedule,
                                               RES, BOXSIZE, A_INI)
    delta_discodj_final = onp.asarray(mesh_discodj) / (RES ** 3 / BOXSIZE ** 3) - 1.0
    print(f"DiscoDJ native PM run done, {time.time()-t1:.1f}s", flush=True)

    d = onp.load(CACHE_DIR / f"our_method_res{RES}.npz")
    pos_ours = d["pos"]
    n_part = RES ** 3
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_ours_final = onp.asarray(scatter(mesh0, jnp.asarray(pos_ours), n_part, RES, BOXSIZE,
                                          dtype_num=64, worder=2))
    P_shot_ours = BOXSIZE ** 3 / n_part
    P_shot_discodj = BOXSIZE ** 3 / n_part

    delta_gt, P_shot_gt, n_eff = build_halo_plus_field_ground_truth(res_core=RES, boxsize_core=BOXSIZE)
    print(f"ground truth ready, {time.time()-t0:.1f}s", flush=True)

    delta_ours_deconv = deconvolve(delta_ours_final, BOXSIZE, RES)
    delta_discodj_deconv = deconvolve(delta_discodj_final, BOXSIZE, RES)
    delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE, RES)

    k_c, r_discodj_vs_gt, P_discodj_vs_gt, valid1, nm1 = rk_pratio(
        delta_discodj_deconv, delta_gt_deconv, BOXSIZE, RES, P_shot_discodj, P_shot_gt)
    _, r_ours_vs_gt, P_ours_vs_gt, valid2, nm2 = rk_pratio(
        delta_ours_deconv, delta_gt_deconv, BOXSIZE, RES, P_shot_ours, P_shot_gt)
    _, r_ours_vs_discodj, P_ours_vs_discodj, valid3, nm3 = rk_pratio(
        delta_ours_deconv, delta_discodj_deconv, BOXSIZE, RES, P_shot_ours, P_shot_discodj)

    k_nyq = onp.pi * RES / BOXSIZE
    print(f"\n=== r(k) vs halo+field ground truth (k_Nyq={k_nyq:.3f}) ===", flush=True)
    print(f"{'k':>9s} {'r_discodj':>10s} {'r_ours':>9s} {'r_ours_vs_discodj':>18s} "
         f"{'n_modes':>9s}", flush=True)
    valid = valid1 & valid2 & valid3
    for i in onp.where(valid)[0]:
        print(f"{k_c[i]:9.4f} {r_discodj_vs_gt[i]:10.4f} {r_ours_vs_gt[i]:9.4f} "
             f"{r_ours_vs_discodj[i]:18.4f} {nm1[i]:9d}", flush=True)

    mask_sci = valid & (k_c <= 0.1)
    mask_07 = valid & (k_c <= 0.7)
    print(f"\nr(k) vs ground truth, k<=0.1: discodj={onp.nanmean(r_discodj_vs_gt[mask_sci]):.4f}  "
         f"ours={onp.nanmean(r_ours_vs_gt[mask_sci]):.4f}", flush=True)
    print(f"r(k) vs ground truth, k<=0.7: discodj={onp.nanmean(r_discodj_vs_gt[mask_07]):.4f}  "
         f"ours={onp.nanmean(r_ours_vs_gt[mask_07]):.4f}", flush=True)
    print(f"r(k) ours-vs-discodj (do the two PM methods agree with EACH OTHER), k<=0.1: "
         f"{onp.nanmean(r_ours_vs_discodj[mask_sci]):.4f}  k<=0.7: "
         f"{onp.nanmean(r_ours_vs_discodj[mask_07]):.4f}", flush=True)

    first99_discodj = next((k_c[i] for i in onp.where(valid)[0]
                            if onp.isfinite(r_discodj_vs_gt[i]) and r_discodj_vs_gt[i] < 0.99), None)
    first90_discodj = next((k_c[i] for i in onp.where(valid)[0]
                            if onp.isfinite(r_discodj_vs_gt[i]) and r_discodj_vs_gt[i] < 0.90), None)
    print(f"\nDiscoDJ-native-PM: first k where r(k)<0.99: {first99_discodj}, <0.90: {first90_discodj}",
         flush=True)
    print("(compare to HYP-PM's own: <0.99 at k=0.0554, <0.90 at k=0.1925, from the prior "
         "full_k_diagnosis run)", flush=True)

    # --- Figure ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    ax1.plot(k_c[valid], P_discodj_vs_gt[valid], "o-", ms=3, lw=0.9, color="#3a923a",
             label="DiscoDJ native PM / ground truth")
    ax1.plot(k_c[valid], P_ours_vs_gt[valid], "s-", ms=3, lw=0.9, color="#c1440e",
             label="HYP-PM / ground truth")
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax1.axvline(0.7, color="gray", lw=0.8, ls="-.")
    ax1.set_xscale("log")
    ax1.set_ylabel(r"$P_{\rm ratio}$ vs ground truth")
    ax1.set_title(f"DiscoDJ native PM vs HYP-PM, same matched Abacus IC, N_p={N_P}, "
                 f"RES={RES}, BOX={BOXSIZE:.0f} Mpc/h")
    ax1.legend(fontsize=9)
    ax1.set_ylim(0.0, 2.0)

    ax2.plot(k_c[valid], r_discodj_vs_gt[valid], "o-", ms=3, lw=0.9, color="#3a923a",
             label="r(k): DiscoDJ native PM vs ground truth")
    ax2.plot(k_c[valid], r_ours_vs_gt[valid], "s-", ms=3, lw=0.9, color="#c1440e",
             label="r(k): HYP-PM vs ground truth")
    ax2.plot(k_c[valid], r_ours_vs_discodj[valid], "^-", ms=3, lw=0.7, color="#666666", alpha=0.7,
             label="r(k): HYP-PM vs DiscoDJ native PM (mutual agreement)")
    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2.axhspan(0.99, 1.01, color="gray", alpha=0.15, label="1% target band")
    ax2.axhline(0.0, color="gray", lw=0.5, ls=":")
    ax2.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax2.axvline(0.7, color="gray", lw=0.8, ls="-.", label="k=0.7")
    ax2.set_xscale("log")
    ax2.set_xlabel("k [h/Mpc] (log scale)")
    ax2.set_ylabel(r"$r(k)$")
    ax2.set_title("Is the r(k) decline specific to HYP-PM, or shared by a standard spectral-PM code?")
    ax2.legend(fontsize=8)
    ax2.set_ylim(-0.2, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_matched_ic_500mpc_discodj_pm_compare.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
