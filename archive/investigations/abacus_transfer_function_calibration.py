"""Item 1 of the user's ordered plan, per direct critique of the b1-drift finding: calibrate a
transfer function T(k) = sqrt(P_true/P_model) INSIDE the forward model (applied to its output,
matched phases, BEFORE any bias layer), then check whether refitting b1 against the T-corrected
model output returns close to the original "ceiling" estimate (0.7401) -- the falsifiable
prediction the critique made explicitly. A scale-INDEPENDENT b1 cannot compensate a scale-
DEPENDENT power deficit (the critique's own point, confirmed numerically:
`(1.237/0.740)^2=2.79 ~= 1/0.36`, matching the measured P_model/P_true deficit at this resolution);
T(k) fixes the deficit at its own source (the forward model's output), so b1 should go back to
being a genuine, scale-independent bias parameter.

T(k) is measured at RES=64/BOXSIZE=2000/N_p=4 -- the RECONSTRUCTION's own configuration (not the
RES=144/BOX=500 phase-matched validation's config) -- using the exact same real, matched-phase
comparison `abacus_ic_recovery_no_bias_real_matter.py` already ran: `forward(delta_true)` (the
model's own prediction from the TRUE ICs) vs `matter_true` (Abacus's real z=0.2 field at those same
ICs). This is deliberately the SAME resolution the reconstruction runs at -- T(k) calibrated at one
resolution should not be assumed to transfer to another (the critique's own caveat about T(k) being
cosmology/redshift/config-dependent applies equally to resolution).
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

from discodj.core.grids import get_fourier_grid

from hyppm.inference import sampler_premise_forward as spf
from abacus_ic_recovery_test import patch_abacus_cosmology, ABACUS_COSMO_KWARGS
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")

RES = 64
BOXSIZE = 2000.0
N_P = 4


def build_transfer_function(pred_at_truth, matter_true, boxsize, n_bins=16):
    """T(k) = sqrt(P_true/P_pred), binned then interpolated onto the full 3D Fourier grid (log-log
    interpolation in k, matching the smooth-function-on-grid convention `build_p_target_grid`
    already uses for the prior's own P(k)). Returns (T_grid, k_bin_centers, T_bin_values)."""
    res = pred_at_truth.shape[0]
    k_c, P_pred, nm_pred = power_spectrum(pred_at_truth, boxsize, n_bins=n_bins)
    _, P_true, nm_true = power_spectrum(matter_true, boxsize, n_bins=n_bins)
    valid = (nm_pred > 0) & (nm_true > 0) & (P_pred > 0) & (P_true > 0)
    T_bins = onp.sqrt(P_true[valid] / P_pred[valid])
    k_valid = k_c[valid]

    grid = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    k_vecs = grid["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))

    # log-log interpolation, clipped at the edges (flat extrapolation) -- k=0 mode gets T=1 (no
    # correction; the prior already excludes it and the mean mode carries no power info here).
    log_k_valid = onp.log(k_valid)
    log_T_valid = onp.log(T_bins)
    log_kmag = onp.log(onp.clip(kmag, k_valid.min(), k_valid.max()))
    log_T_grid = onp.interp(log_kmag, log_k_valid, log_T_valid)
    T_grid = onp.where(kmag > 0, onp.exp(log_T_grid), 1.0)
    return jnp.asarray(T_grid), k_valid, T_bins


def apply_transfer(field, T_grid, res, boxsize):
    f = jnp.fft.rfftn(field)
    return jnp.fft.irfftn(T_grid * f, s=(res, res, res))


def bias_ceiling_scan(delta_model, delta_halo, boxsize, k_max_list):
    res = delta_model.shape[0]
    fm = onp.fft.rfftn(onp.asarray(delta_model))
    fh = onp.fft.rfftn(onp.asarray(delta_halo))
    grid = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kmag = onp.asarray(grid["|k|"])
    results = []
    for k_max in k_max_list:
        mask = (kmag > 0) & (kmag <= k_max)
        Pmm = onp.mean(onp.abs(fm[mask]) ** 2)
        Pmh = onp.mean((fm[mask] * onp.conj(fh[mask])).real)
        Phh = onp.mean(onp.abs(fh[mask]) ** 2)
        b1 = Pmh / Pmm
        r = Pmh / onp.sqrt(Pmm * Phh) if Pmm > 0 and Phh > 0 else onp.nan
        results.append(dict(k_max=float(k_max), b1=float(b1), r=float(r)))
    return results


def main():
    t0 = time.time()
    print("=== T(k) transfer-function calibration inside the forward model (RES=64/BOX=2000) ===",
         flush=True)

    patch_abacus_cosmology()
    forward = spf.get_forward(RES, BOXSIZE, N_P)

    chain = onp.load(CACHE_DIR / "ic_recovery_no_bias_real_matter_chain.npz")
    delta_true = jnp.asarray(chain["delta_true"].astype(onp.float64))
    matter_true = chain["matter_true"].astype(onp.float64)

    pred_at_truth = onp.asarray(forward(delta_true))
    print(f"forward(delta_true): std={pred_at_truth.std():.4f}  matter_true std="
         f"{matter_true.std():.4f}, {time.time()-t0:.1f}s", flush=True)

    T_grid, k_bins, T_bins = build_transfer_function(pred_at_truth, matter_true, BOXSIZE, n_bins=16)
    print(f"\nT(k) bins (should be >1 where the model under-produces power):", flush=True)
    for kk, tt in zip(k_bins, T_bins):
        print(f"  k={kk:.4f}  T(k)={tt:.4f}  T(k)^2={tt**2:.4f}", flush=True)

    pred_corrected = onp.asarray(apply_transfer(jnp.asarray(pred_at_truth), T_grid, RES, BOXSIZE))

    # Sanity: by construction P(pred_corrected) should now equal P(matter_true) almost exactly.
    k_c, P_before, _ = power_spectrum(pred_at_truth, BOXSIZE, n_bins=16)
    _, P_after, _ = power_spectrum(pred_corrected, BOXSIZE, n_bins=16)
    _, P_true_b, _ = power_spectrum(matter_true, BOXSIZE, n_bins=16)
    _, r_before, _ = cross_correlation_coefficient(pred_at_truth, matter_true, BOXSIZE, n_bins=16)
    _, r_after, _ = cross_correlation_coefficient(pred_corrected, matter_true, BOXSIZE, n_bins=16)
    print(f"\nsanity: P_ratio before-correction and after-correction (should -> ~1.0 after):",
         flush=True)
    for i in range(len(k_c)):
        if P_true_b[i] > 0:
            print(f"  k={k_c[i]:.4f}  P_ratio_before={P_before[i]/P_true_b[i]:.4f}  "
                 f"P_ratio_after={P_after[i]/P_true_b[i]:.4f}  r_before={r_before[i]:.4f}  "
                 f"r_after={r_after[i]:.4f}", flush=True)

    # --- The falsifiable check: refit b1 (ceiling-scan style) using the T-corrected model output
    # in place of the raw model / raw true-matter field, against the SAME real halo tracer.
    bias = onp.load(CACHE_DIR / "bias_layer_products.npz")
    delta_halo = bias["delta_halo"].astype(onp.float64)
    b1_ceiling_original = float(bias["b1_final"])

    k_nyq = onp.pi * RES / BOXSIZE
    k_max_list = onp.linspace(0.01, k_nyq / 2, 10)
    ceiling_corrected = bias_ceiling_scan(pred_corrected, delta_halo, BOXSIZE, k_max_list)
    ceiling_true = bias_ceiling_scan(matter_true, delta_halo, BOXSIZE, k_max_list)
    ceiling_raw_model = bias_ceiling_scan(pred_at_truth, delta_halo, BOXSIZE, k_max_list)

    print(f"\n{'k_max':>8s} {'b1(true matter)':>16s} {'b1(raw model)':>14s} "
         f"{'b1(T-corrected model)':>22s}", flush=True)
    for i in range(len(k_max_list)):
        print(f"{ceiling_true[i]['k_max']:8.4f} {ceiling_true[i]['b1']:16.4f} "
             f"{ceiling_raw_model[i]['b1']:14.4f} {ceiling_corrected[i]['b1']:22.4f}", flush=True)

    b1_true_final = ceiling_true[-1]["b1"]
    b1_raw_final = ceiling_raw_model[-1]["b1"]
    b1_corrected_final = ceiling_corrected[-1]["b1"]
    print(f"\n=== FALSIFIABLE PREDICTION CHECK ===", flush=True)
    print(f"b1 against TRUE matter field (original ceiling, cached): {b1_ceiling_original:.4f}", flush=True)
    print(f"b1 against TRUE matter field (recomputed here):          {b1_true_final:.4f}", flush=True)
    print(f"b1 against RAW model output (uncorrected, drift proxy):  {b1_raw_final:.4f}", flush=True)
    print(f"b1 against T-CORRECTED model output:                     {b1_corrected_final:.4f}", flush=True)
    print(f"Prediction was: b1 should return to ~{b1_ceiling_original:.4f} once T(k) is applied.",
         flush=True)
    print(f"Distance from ceiling: raw={abs(b1_raw_final-b1_ceiling_original):.4f}  "
         f"corrected={abs(b1_corrected_final-b1_ceiling_original):.4f}", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, k_bins=k_bins.tolist(), T_bins=T_bins.tolist(),
                 b1_ceiling_original=b1_ceiling_original, b1_true_recomputed=b1_true_final,
                 b1_raw_model=b1_raw_final, b1_T_corrected=b1_corrected_final,
                 ceiling_true=ceiling_true, ceiling_raw_model=ceiling_raw_model,
                 ceiling_corrected=ceiling_corrected)
    with open(RESULTS_DIR / "abacus_transfer_function_calibration.json", "w") as f:
        json.dump(result, f, indent=2)

    onp.savez(CACHE_DIR / "transfer_function_T.npz", T_grid=onp.asarray(T_grid).astype(onp.float32),
             k_bins=k_bins, T_bins=T_bins)

    # --- Figure: T(k), and b1(k_max) before/after correction ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    ax1.plot(k_bins, T_bins, "o-", color="#2a6f97")
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.set_xscale("log")
    ax1.set_xlabel("k [h/Mpc] (log scale)")
    ax1.set_ylabel("T(k) = sqrt(P_true/P_model)")
    ax1.set_title("Transfer function calibrated at RES=64/BOX=2000 (reconstruction's own config)")

    kmax_arr = [c["k_max"] for c in ceiling_true]
    ax2.plot(kmax_arr, [c["b1"] for c in ceiling_true], "o-", color="black", label="vs true matter (ceiling)")
    ax2.plot(kmax_arr, [c["b1"] for c in ceiling_raw_model], "s-", color="#c1440e", label="vs raw model output")
    ax2.plot(kmax_arr, [c["b1"] for c in ceiling_corrected], "^-", color="#3a923a", label="vs T-corrected model output")
    ax2.axhline(b1_ceiling_original, color="gray", lw=0.8, ls="--")
    ax2.set_xlabel("k_max [h/Mpc]")
    ax2.set_ylabel("b1 (ceiling-scan fit)")
    ax2.set_title("Does T(k)-correction bring b1 back to the ceiling estimate?")
    ax2.legend(fontsize=9)

    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_transfer_function_calibration.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
