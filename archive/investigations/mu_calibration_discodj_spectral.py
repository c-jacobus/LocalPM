"""Session-2, third follow-up critique, priority #3 (continued): score the DISCO-DJ spectral-force
substitution's own mu-calibration slope (same machinery as every other mu number in this
document), against BOTH unity and the measured ceiling (`mu_ceiling_and_mass_stratified.py`)."""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_MIN_LIST
from mu_calibration_test import build_q_flat, compute_mu_field, report, CACHE_DIR, QUIJOTE_DIR

CEILING = 0.7905228948934809  # from mu_ceiling_and_mass_stratified.py's own OVERALL (M>=1e13) run


def main():
    group_id = build_fof_catalog()
    _, labels = group_sizes_and_labels(group_id)
    halo_mask = labels[M_MIN_LIST[0]]
    q_flat = build_q_flat()

    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE
    x_true = ((q_flat.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3) + disp_true)
             % BOXSIZE_SUPER).reshape(-1, 3).astype(onp.float32)
    mu_true = compute_mu_field(x_true, q_flat)
    del disp_true, x_true

    x_model = onp.load(CACHE_DIR / "discodj_spectral_pos_respm1024.npy")
    mu_model = compute_mu_field(x_model, q_flat)
    r = report(mu_model, mu_true, halo_mask, "DISCO-DJ spectral-force substitution")
    slope, _ = onp.polyfit(r["bin_centers"], r["bin_means_model"], 1) if len(r["bin_centers"]) >= 2 else (None, None)
    print(f"\nslope={slope:.4f}, slope/1.0={slope:.4f}, slope/ceiling({CEILING:.4f})="
         f"{slope / CEILING:.4f}")
    print("\nDONE")


if __name__ == "__main__":
    main()
