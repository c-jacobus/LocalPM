"""Session-2, fifth follow-up critique, priority #3: the SHARPER decorrelation control. The
model-vs-model test (baseline CIC vs. spectral, both N_P=16) shares almost identical particle
orbits inside halos (same mesh, same step count, only a bounded 13% high-k force-amplitude
discretization differs) -- not a real test of whether dynamically DIFFERENT trajectories
decorrelate with mass. N_P=16 vs. N_P=1024 (SAME spectral force, wildly different orbits inside
halos from very different step counts) is the sharper control, and both position arrays are
already cached -- zero new dynamics needed."""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_P
from mu_calibration_test import build_q_flat, compute_mu_field, CACHE_DIR
from mu_ceiling_and_mass_stratified import MASS_EDGES, calibration_slope


def main():
    group_id = build_fof_catalog()
    group_size, _ = group_sizes_and_labels(group_id)
    del group_id
    host_mass = group_size.astype(onp.float64) * M_P

    q_flat = build_q_flat()

    print("Computing mu for spectral N_P=16...", flush=True)
    x_np16 = onp.load(CACHE_DIR / "discodj_spectral_pos_respm1024.npy")
    mu_np16 = compute_mu_field(x_np16, q_flat)
    del x_np16

    print("Computing mu for spectral N_P=1024...", flush=True)
    x_np1024 = onp.load(CACHE_DIR / "discodj_spectral_pos_respm1024_np1024.npy")
    mu_np1024 = compute_mu_field(x_np1024, q_flat)
    del x_np1024

    halo_mask_all = host_mass >= MASS_EDGES[0]
    print(f"\nTotal M>=1e13 particles: {onp.sum(halo_mask_all)}", flush=True)

    l16_all = onp.log(mu_np16[halo_mask_all])
    l1024_all = onp.log(mu_np1024[halo_mask_all])
    slope_all, _ = calibration_slope(l16_all, l1024_all)
    print(f"=== OVERALL (M>=1e13): N_P=16 vs N_P=1024 slope = {slope_all:.4f} ===")

    print(f"\n=== STRATIFIED BY HOST HALO MASS ===")
    print(f"{'M range':>22} {'N_part':>12} {'N_P=16 vs N_P=1024 slope':>26}")
    for lo_m, hi_m in zip(MASS_EDGES[:-1], MASS_EDGES[1:]):
        sel = (host_mass >= lo_m) & (host_mass < hi_m)
        n = int(onp.sum(sel))
        label_range = f"[{lo_m:.0e},{hi_m:.0e})"
        if n < 200:
            print(f"{label_range:>22} {n:>12} (n<200)")
            continue
        l16, l1024 = onp.log(mu_np16[sel]), onp.log(mu_np1024[sel])
        slope, _ = calibration_slope(l16, l1024)
        print(f"{label_range:>22} {n:>12} "
             f"{slope if slope is not None else float('nan'):>26.4f}")

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
