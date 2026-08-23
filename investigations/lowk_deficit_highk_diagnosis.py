"""Diagnose the "huge amplitude mismatch at high-k" seen in `lowk_deficit_production_config_pk_rk.
png`'s bottom-left panel (tiled/COMPLETE-reference P_ratio rising to ~3.4x by k~0.8) -- per direct
user request for a 1% (ideal) / 5% (floor) amplitude-accuracy target out to k=0.5.

Uses ONLY already-cached position arrays from the last two sessions (`lowk_deficit_production_
config.py`, `lowk_deficit_production_config_resolution_control.py`) -- NO new BullFrog dynamics is
run here, just re-scattering already-evolved particles onto their OWN native-resolution meshes
(the previous session's mistake: it scattered the coarse 256^3-particle reference onto a 512^3
analysis mesh matched to the FINE side, which is not how a fair cross-resolution P(k) comparison
should be done -- each field's P(k) should be computed on its own native mesh, then compared via
k-binned ratios, exactly as this project's established "matched vs mesh-only" resolution-scaling
comparisons already do).

Three comparisons, disentangling resolution from completeness cleanly:
  A. tiled (dx=1.953, 512^3) vs isolated-crop reference (dx=1.953, 512^3) -- SAME resolution,
     ARCHITECTURE ONLY. This is the number that actually answers "does the tiled production
     architecture meet the 1%/5% target at k=0.5" -- the isolated-crop reference is missing the
     true tidal environment, but that effect is a LOW-k phenomenon (established elsewhere in this
     project); at k=0.5 it is irrelevant, so this is a clean high-k architecture check.
  B. isolated-crop-coarse (dx=3.906, 256^3, own native mesh) vs isolated-crop-FINE (dx=1.953,
     512^3, own native mesh) -- SAME physics (both isolated, zero completeness difference),
     DIFFERENT resolution. If this reproduces a similar-shaped/sized P_ratio blowup to the
     original "tiled vs complete" comparison, that proves the blowup is a pure resolution
     artifact, not a real completeness or architecture effect.
  C. isolated-crop-coarse (256^3) vs complete reference (256^3) -- SAME (coarse) resolution,
     COMPLETENESS ONLY, extended honestly out to this mesh's own k_Nyquist=0.804 (not stopped at
     the usual "recommended" half-Nyquist=0.402), since the user's target reaches k=0.5.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj.core.scatter_and_gather import scatter
from fast_diagnostics import power_spectrum_fast, cross_correlation_coefficient_fast
from lightcone_512_tiled_extract import CACHE_DIR as SOURCE_CACHE_DIR
from lowk_deficit_production_config import NEW_CACHE_DIR, BOXSIZE_CORE

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
K_TARGETS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def scatter_native(pos, res, boxsize=BOXSIZE_CORE):
    pos = jnp.asarray(pos, dtype=jnp.float64)
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None))


def table_at(k_arr, val_arr, n_arr, targets):
    valid = n_arr > 0
    return {f"k={t}": float(onp.interp(t, k_arr[valid], val_arr[valid])) for t in targets}


def main():
    t0 = time.time()
    print("=== loading already-cached position arrays (no new dynamics) ===", flush=True)
    pos_tiled = onp.load(NEW_CACHE_DIR / "tiled_production_sw10_assembled_pos.npy")
    with onp.load(SOURCE_CACHE_DIR / "periodic_ablation_tiled_core.npz") as d:
        pos_isolated_fine = d["pos"]
    with onp.load(NEW_CACHE_DIR / "isolated_crop_coarse_core.npz") as d:
        pos_isolated_coarse = d["pos"]
    pos_complete_coarse = onp.load(NEW_CACHE_DIR / "complete_reference_core_pos.npy")
    print(f"... loaded, {time.time()-t0:.1f}s", flush=True)

    print("=== scattering each onto its OWN native-resolution mesh ===", flush=True)
    delta_tiled_512 = scatter_native(pos_tiled, 512)
    delta_isolated_fine_512 = scatter_native(pos_isolated_fine, 512)
    delta_isolated_coarse_256 = scatter_native(pos_isolated_coarse, 256)
    delta_complete_coarse_256 = scatter_native(pos_complete_coarse, 256)
    print(f"... scattered, {time.time()-t0:.1f}s", flush=True)

    print("\n=== A: tiled vs isolated-crop, SAME resolution (512^3) -- ARCHITECTURE ONLY ===",
         flush=True)
    k_a, r_a, n_a = cross_correlation_coefficient_fast(delta_isolated_fine_512, delta_tiled_512,
                                                         BOXSIZE_CORE)
    _, p_iso_a, _ = power_spectrum_fast(delta_isolated_fine_512, BOXSIZE_CORE)
    _, p_tiled_a, _ = power_spectrum_fast(delta_tiled_512, BOXSIZE_CORE)
    ratio_a = onp.where(p_iso_a > 0, p_tiled_a / p_iso_a, onp.nan)
    dev_a = onp.abs(ratio_a - 1)
    table_a = table_at(k_a, dev_a, n_a, K_TARGETS)
    for t in K_TARGETS:
        print(f"  k={t}: |P_ratio-1| = {table_a[f'k={t}']*100:.3f}%", flush=True)
    knyq_512 = onp.pi * 512 / BOXSIZE_CORE
    valid_a = n_a > 0
    print(f"  max over full range (k<=k_Nyq={knyq_512:.3f}): "
         f"|P_ratio-1| = {onp.nanmax(dev_a[valid_a])*100:.3f}%, "
         f"max(1-r) = {onp.nanmax(1-r_a[valid_a]):.4e}", flush=True)

    print("\n=== B: isolated-crop-coarse (256, own mesh) vs isolated-crop-FINE (512, own mesh) "
         "-- SAME physics, DIFFERENT resolution, ZERO completeness confound ===", flush=True)
    k_b_coarse, p_b_coarse, n_b_coarse = power_spectrum_fast(delta_isolated_coarse_256, BOXSIZE_CORE)
    k_b_fine, p_b_fine, n_b_fine = power_spectrum_fast(delta_isolated_fine_512, BOXSIZE_CORE)
    valid_b_coarse = n_b_coarse > 0
    valid_b_fine = n_b_fine > 0
    p_fine_interp_on_coarse_k = onp.interp(k_b_coarse[valid_b_coarse], k_b_fine[valid_b_fine],
                                           p_b_fine[valid_b_fine])
    ratio_b = p_fine_interp_on_coarse_k / p_b_coarse[valid_b_coarse]
    dev_b = onp.abs(ratio_b - 1)
    table_b = {f"k={t}": float(onp.interp(t, k_b_coarse[valid_b_coarse], dev_b)) for t in K_TARGETS}
    for t in K_TARGETS:
        print(f"  k={t}: |P_ratio-1| = {table_b[f'k={t}']*100:.3f}%", flush=True)
    knyq_256 = onp.pi * 256 / BOXSIZE_CORE
    print(f"  (coarse mesh's own k_Nyquist={knyq_256:.3f} -- values near/above this are the "
         f"coarse mesh's own particle-Nyquist regime, expect this to explain most of the rise)",
         flush=True)

    print("\n=== C: isolated-crop-coarse vs COMPLETE reference, SAME resolution (256^3) -- "
         "COMPLETENESS ONLY, extended to this mesh's own Nyquist ===", flush=True)
    k_c, r_c, n_c = cross_correlation_coefficient_fast(delta_isolated_coarse_256,
                                                        delta_complete_coarse_256, BOXSIZE_CORE)
    _, p_iso_c, _ = power_spectrum_fast(delta_isolated_coarse_256, BOXSIZE_CORE)
    _, p_comp_c, _ = power_spectrum_fast(delta_complete_coarse_256, BOXSIZE_CORE)
    ratio_c = onp.where(p_iso_c > 0, p_comp_c / p_iso_c, onp.nan)
    dev_c = onp.abs(ratio_c - 1)
    valid_c = n_c > 0
    table_c = table_at(k_c, dev_c, n_c, [t for t in K_TARGETS if t <= knyq_256])
    for t in K_TARGETS:
        if t <= knyq_256:
            print(f"  k={t}: |P_ratio-1| = {table_c[f'k={t}']*100:.3f}%", flush=True)
        else:
            print(f"  k={t}: past this mesh's own k_Nyquist={knyq_256:.3f}, not meaningful",
                 flush=True)

    verdict_1pct = all(table_a[f"k={t}"] <= 0.01 for t in K_TARGETS if t <= 0.5)
    verdict_5pct = all(table_a[f"k={t}"] <= 0.05 for t in K_TARGETS if t <= 0.5)
    print(f"\n=== VERDICT: architecture-only (same-resolution) |P_ratio-1| for k<=0.5: "
         f"meets 1%? {verdict_1pct}   meets 5%? {verdict_5pct} ===", flush=True)

    summary = {
        "A_architecture_only_same_res_512": {"table_pct": {k: v*100 for k, v in table_a.items()},
                                             "meets_1pct_to_k0.5": verdict_1pct,
                                             "meets_5pct_to_k0.5": verdict_5pct},
        "B_pure_resolution_artifact_256_vs_512_isolated": {k: v*100 for k, v in table_b.items()},
        "C_pure_completeness_same_res_256": {k: v*100 for k, v in table_c.items()},
        "k_nyquist_512": knyq_512, "k_nyquist_256": knyq_256,
        "wall_time_s": time.time() - t0,
    }
    with open(RESULTS_DIR / "lowk_deficit_highk_diagnosis.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)
    ax.semilogy(k_a[valid_a], dev_a[valid_a] * 100, "-", lw=2,
               label="A: tiled vs isolated-crop (SAME res 512) -- architecture only")
    ax.semilogy(k_b_coarse[valid_b_coarse], dev_b * 100, "-", lw=2, color="tab:red",
               label="B: isolated-coarse(256) vs isolated-FINE(512) -- pure resolution artifact")
    ax.semilogy(k_c[valid_c], dev_c[valid_c] * 100, "-", lw=2, color="tab:green",
               label="C: isolated-coarse vs COMPLETE (SAME res 256) -- pure completeness")
    ax.axhline(1.0, color="gray", ls="--", lw=1, label="1% target")
    ax.axhline(5.0, color="gray", ls=":", lw=1, label="5% floor")
    ax.axvline(0.5, color="black", ls="-", lw=1, alpha=0.5, label="k=0.5 target")
    ax.axvline(knyq_256, color="tab:red", ls=":", lw=1, alpha=0.5)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("|P_ratio - 1| [%]")
    ax.set_title("Disentangling the high-k amplitude mismatch:\n"
                "architecture-only vs pure-resolution-artifact vs pure-completeness")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(0.01, 0.85)

    outpath = RESULTS_DIR / "lowk_deficit_highk_diagnosis.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
