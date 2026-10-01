"""Session-2, fourth follow-up critique, priority #1 (the decisive, free test): regress the
DISCO-DJ spectral-substitution positions against the baseline CIC positions -- TWO MODELS, same
ICs/phases, different force, NO truth involved. If the model-vs-model slope ALSO falls toward
~0.66 in the highest mass bin (matching the model-vs-truth decline), the critique's own "chaotic
decorrelation, not a growing physical deficit" explanation is confirmed. If it stays near the
overall ceiling/near unity while model-vs-truth still falls, the original mass-stratified finding
survives and is strengthened. Zero new dynamics -- both position arrays are already cached.
"""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_P
from mu_calibration_test import build_q_flat, compute_mu_field, CACHE_DIR
from mu_ceiling_and_mass_stratified import MASS_EDGES, calibration_slope

CEILING_OVERALL = 0.7905228948934809


def main():
    group_id = build_fof_catalog()
    group_size, _ = group_sizes_and_labels(group_id)
    del group_id
    host_mass = group_size.astype(onp.float64) * M_P

    q_flat = build_q_flat()

    print("Computing mu_baseline...", flush=True)
    x_baseline = onp.load(CACHE_DIR / "model_pos_respm1024.npy")
    mu_baseline = compute_mu_field(x_baseline, q_flat)
    del x_baseline

    print("Computing mu_spectral (DISCO-DJ substitution)...", flush=True)
    x_spectral = onp.load(CACHE_DIR / "discodj_spectral_pos_respm1024.npy")
    mu_spectral = compute_mu_field(x_spectral, q_flat)
    del x_spectral

    print("Computing mu_true (for a same-bin reference column)...", flush=True)
    from mu_calibration_test import QUIJOTE_DIR
    from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE
    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    x_true = ((q_flat.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3) + disp_true)
             % BOXSIZE_SUPER).reshape(-1, 3).astype(onp.float32)
    mu_true = compute_mu_field(x_true, q_flat)
    del disp_true, x_true

    halo_mask_all = host_mass >= MASS_EDGES[0]
    print(f"\nTotal M>=1e13 particles: {onp.sum(halo_mask_all)}", flush=True)

    lb_all = onp.log(mu_baseline[halo_mask_all])
    ls_all = onp.log(mu_spectral[halo_mask_all])
    lt_all = onp.log(mu_true[halo_mask_all])
    slope_mm_all, _ = calibration_slope(lb_all, ls_all)
    slope_bt_all, _ = calibration_slope(lt_all, lb_all)
    slope_st_all, _ = calibration_slope(lt_all, ls_all)
    print(f"=== OVERALL (M>=1e13) ===")
    print(f"  model-vs-model (baseline vs spectral): slope={slope_mm_all}")
    print(f"  baseline-vs-truth: slope={slope_bt_all}")
    print(f"  spectral-vs-truth: slope={slope_st_all}")

    print(f"\n=== STRATIFIED BY HOST HALO MASS ===")
    print(f"{'M range':>22} {'N_part':>12} {'model-vs-model':>16} "
         f"{'baseline-vs-truth':>18} {'spectral-vs-truth':>18}")
    for lo_m, hi_m in zip(MASS_EDGES[:-1], MASS_EDGES[1:]):
        sel = (host_mass >= lo_m) & (host_mass < hi_m)
        n = int(onp.sum(sel))
        label_range = f"[{lo_m:.0e},{hi_m:.0e})"
        if n < 200:
            print(f"{label_range:>22} {n:>12} (n<200)")
            continue
        lb, ls, lt = onp.log(mu_baseline[sel]), onp.log(mu_spectral[sel]), onp.log(mu_true[sel])
        slope_mm, _ = calibration_slope(lb, ls)
        slope_bt, _ = calibration_slope(lt, lb)
        slope_st, _ = calibration_slope(lt, ls)
        print(f"{label_range:>22} {n:>12} "
             f"{slope_mm if slope_mm is not None else float('nan'):>16.4f} "
             f"{slope_bt if slope_bt is not None else float('nan'):>18.4f} "
             f"{slope_st if slope_st is not None else float('nan'):>18.4f}")

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
