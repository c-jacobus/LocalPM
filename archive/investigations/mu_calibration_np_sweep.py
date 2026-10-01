"""Session-2 follow-up critique, priority #4 (conditional on the force-comparison test): 'the
earlier N_P plateau was measured on P(k), which the table above shows is a weak probe of collapse
depth. Re-run the N_P sweep scoring the mu-calibration slope, not P(k<=1.0).' Reuses `mu_calibration_
test.py`'s own established `compute_mu_field`/`report` machinery unmodified, applied to `N_P in
{4,16,64}` (the two new position-saving reruns, `quijote_np_sweep_positions.py`, plus the already-
cached `N_P=16` baseline)."""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_MIN_LIST
from mu_calibration_test import build_q_flat, compute_mu_field, report, CACHE_DIR, QUIJOTE_DIR
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE


def main():
    group_id = build_fof_catalog()
    _, labels = group_sizes_and_labels(group_id)
    halo_mask = labels[M_MIN_LIST[0]]  # M_min=1e13
    print(f"halo_mask (M_min={M_MIN_LIST[0]:.0e}): {onp.sum(halo_mask)} of {halo_mask.size} "
         f"particles ({100 * onp.mean(halo_mask):.2f}%)", flush=True)

    q_flat = build_q_flat()

    print("\nComputing mu_true from Quijote's own real z=0 displacement field...", flush=True)
    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    x_true = ((q_flat.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3) + disp_true)
             % BOXSIZE_SUPER).reshape(-1, 3).astype(onp.float32)
    mu_true = compute_mu_field(x_true, q_flat)
    del disp_true, x_true

    results = {}
    for n_p, pos_path in [(4, "model_pos_respm1024_np4.npy"), (16, "model_pos_respm1024.npy"),
                         (64, "model_pos_respm1024_np64.npy")]:
        full_path = CACHE_DIR / pos_path
        if not full_path.exists():
            print(f"[skip] N_P={n_p}: {pos_path} not found", flush=True)
            continue
        print(f"\nComputing mu_model from N_P={n_p} ({pos_path})...", flush=True)
        x_model = onp.load(full_path)
        mu_model = compute_mu_field(x_model, q_flat)
        results[f"N_P={n_p}"] = report(mu_model, mu_true, halo_mask, f"N_P={n_p}")
        del x_model, mu_model

    print("\n=== Summary: calibration slope and offset vs N_P ===")
    for label, r in results.items():
        if len(r["bin_centers"]) >= 2:
            slope, _ = onp.polyfit(r["bin_centers"], r["bin_means_model"], 1)
            print(f"  {label}: offset={r['offset']:.4f}, calibration slope={slope:.4f}")

    onp.savez(CACHE_DIR / "mu_calibration_np_sweep_results.npz",
             **{f"{k}__{kk}": onp.asarray(vv) for k, v in results.items() for kk, vv in v.items()
                if kk != "bin_counts"})
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
