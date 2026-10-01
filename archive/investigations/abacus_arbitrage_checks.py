"""Two cheap, falsifiable checks per direct user follow-up critique of the ceiling-exceedance
finding, both from already-cached data (transfer_function_T.npz, the T(k) calibration's own
bias-ceiling-scan table):

1. Recompute b1 restricted to k<0.02 (where T~1.02) -- if the "T-corrected" b1 matches the TRUE-
   matter ceiling's OWN b1 AT THE SAME k_max (not the asymptotic 0.7401), this confirms the
   undershoot at full range is a 1/T-weighting artifact of applying T over a band where T grows
   large, not sample noise.
2. Plot the ceiling-exceedance ratio (reconstruction r(k) / ceiling r(k)) against T(k) at the same
   k -- if monotonic, confirms the "prior arbitrage scales with T(k)" mechanism directly.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj.core.grids import get_fourier_grid

from hyppm.inference import sampler_premise_forward as spf
from abacus_ic_recovery_test import patch_abacus_cosmology
from abacus_transfer_function_calibration import (build_transfer_function, apply_transfer,
                                                   bias_ceiling_scan, RES, BOXSIZE, N_P)

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")


def main():
    patch_abacus_cosmology()
    forward = spf.get_forward(RES, BOXSIZE, N_P)

    chain = onp.load(CACHE_DIR / "ic_recovery_no_bias_real_matter_chain.npz")
    delta_true = jnp.asarray(chain["delta_true"].astype(onp.float64))
    matter_true = chain["matter_true"].astype(onp.float64)
    pred_at_truth = onp.asarray(forward(delta_true))

    T_grid, k_bins, T_bins = build_transfer_function(pred_at_truth, matter_true, BOXSIZE, n_bins=16)
    pred_corrected = onp.asarray(apply_transfer(jnp.asarray(pred_at_truth), T_grid, RES, BOXSIZE))

    bias = onp.load(CACHE_DIR / "bias_layer_products.npz")
    delta_halo = bias["delta_halo"].astype(onp.float64)

    # === Check 1: b1 restricted to small k_max, true-matter ceiling vs T-corrected model, AT
    # THE SAME k_max (not the asymptotic 0.7401) ===
    k_max_list_fine = onp.array([0.008, 0.012, 0.016, 0.02, 0.025, 0.030, 0.0503])
    ceiling_true = bias_ceiling_scan(matter_true, delta_halo, BOXSIZE, k_max_list_fine)
    ceiling_corrected = bias_ceiling_scan(pred_corrected, delta_halo, BOXSIZE, k_max_list_fine)
    ceiling_raw = bias_ceiling_scan(pred_at_truth, delta_halo, BOXSIZE, k_max_list_fine)

    print("=== Check 1: b1 vs k_max, true-matter ceiling vs T-corrected model (SAME k_max) ===",
         flush=True)
    print(f"{'k_max':>8s} {'b1(true, same k_max)':>20s} {'b1(raw model)':>14s} "
         f"{'b1(T-corrected)':>16s} {'miss(corrected-true)':>20s}", flush=True)
    for i in range(len(k_max_list_fine)):
        miss = ceiling_corrected[i]["b1"] - ceiling_true[i]["b1"]
        print(f"{k_max_list_fine[i]:8.4f} {ceiling_true[i]['b1']:20.4f} "
             f"{ceiling_raw[i]['b1']:14.4f} {ceiling_corrected[i]['b1']:16.4f} {miss:20.4f}",
             flush=True)

    # Power-weighted <T> over k<=0.02 and over the full k<=0.0503 band, matching the ceiling-scan's
    # own weighting (mean over modes, not a plain bin average) -- direct test of the user's own
    # "b1_fit ~= b1_raw/<T>_power-weighted" mechanism.
    grid = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kmag_full = onp.asarray(grid["|k|"])
    fm = onp.fft.rfftn(pred_at_truth)
    T_grid_np = onp.asarray(T_grid)
    for k_max in (0.02, 0.0503):
        mask = (kmag_full > 0) & (kmag_full <= k_max)
        Pmm_weighted_T = onp.average(T_grid_np[mask], weights=onp.abs(fm[mask]) ** 2)
        print(f"\npower-weighted <T> over k<={k_max}: {Pmm_weighted_T:.4f}", flush=True)
        b1_raw_here = next(c["b1"] for c, kk in zip(ceiling_raw, k_max_list_fine) if abs(kk - k_max) < 1e-6) \
            if k_max in k_max_list_fine else None
        if b1_raw_here is not None:
            print(f"  predicted b1_corrected ~= b1_raw/<T> = {b1_raw_here:.4f}/{Pmm_weighted_T:.4f} "
                 f"= {b1_raw_here/Pmm_weighted_T:.4f}", flush=True)

    # === Check 2: ceiling-exceedance ratio vs T(k) -- monotonicity check ===
    with open(RESULTS_DIR / "abacus_joint_bias_inference_measured_noise.json") as f:
        recon_mn = json.load(f)
    with open(RESULTS_DIR / "abacus_joint_param_posterior.json") as f:
        recon_j = json.load(f)

    _, r_ceiling_16, _ = None, None, None
    from hyppm.diagnostics import cross_correlation_coefficient
    k_ceiling, r_ceiling, _ = cross_correlation_coefficient(pred_at_truth, matter_true, BOXSIZE,
                                                             n_bins=16)
    T_at_ceiling_k = onp.interp(k_ceiling, k_bins, T_bins)

    k_recon_mn = onp.asarray(recon_mn["k_late"])
    r_recon_mn = onp.asarray(recon_mn["r_late"])
    k_recon_j = onp.asarray(recon_j["k_late"])
    r_recon_j = onp.asarray(recon_j["r_late"])

    valid = (k_ceiling > 0) & (r_ceiling > 1e-3)
    ratio_mn = onp.interp(k_ceiling[valid], k_recon_mn[k_recon_mn > 0], r_recon_mn[k_recon_mn > 0]) \
        / r_ceiling[valid]
    ratio_j = onp.interp(k_ceiling[valid], k_recon_j[k_recon_j > 0], r_recon_j[k_recon_j > 0]) \
        / r_ceiling[valid]
    T_valid = T_at_ceiling_k[valid]
    k_valid = k_ceiling[valid]

    print("\n=== Check 2: exceedance ratio vs T(k) ===", flush=True)
    print(f"{'k':>8s} {'T(k)':>8s} {'ratio(measured-noise)':>22s} {'ratio(joint-b1)':>16s}",
         flush=True)
    order = onp.argsort(T_valid)
    for i in order:
        print(f"{k_valid[i]:8.4f} {T_valid[i]:8.3f} {ratio_mn[i]:22.4f} {ratio_j[i]:16.4f}",
             flush=True)

    # monotonicity check: Spearman-style rank correlation between T and ratio
    def rank_corr(x, y):
        rx = onp.argsort(onp.argsort(x)).astype(float)
        ry = onp.argsort(onp.argsort(y)).astype(float)
        return onp.corrcoef(rx, ry)[0, 1]

    print(f"\nrank correlation (T vs ratio): measured-noise={rank_corr(T_valid, ratio_mn):.4f}  "
         f"joint-b1={rank_corr(T_valid, ratio_j):.4f}  (1.0 = perfectly monotonic increasing)",
         flush=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(T_valid[order], ratio_mn[order], "o-", color="#2a6f97", label="measured-noise, fixed b1")
    ax.plot(T_valid[order], ratio_j[order], "s-", color="#c1440e", label="joint (b1,noise_std)")
    ax.axhline(1.0, color="black", lw=0.8, ls=":", label="ratio=1 (at the ceiling)")
    ax.set_xlabel("T(k) at the same k")
    ax.set_ylabel("reconstruction r(k) / ceiling r(k)")
    ax.set_title("Ceiling-exceedance ratio vs T(k) -- prior-arbitrage mechanism check")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_arbitrage_ratio_vs_T.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
