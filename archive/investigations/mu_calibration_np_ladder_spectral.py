"""Session-2, fourth follow-up critique, priority #2: mu-calibration slope for the DISCO-DJ
spectral-force driver's own N_P ladder ({16,64,256,1024} at RES_PM=1024) -- scores whichever
`discodj_spectral_pos_respm1024_np{N_P}.npy` files are currently cached, so it can be rerun as each
N_P finishes."""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_MIN_LIST
from mu_calibration_test import build_q_flat, compute_mu_field, report, CACHE_DIR, QUIJOTE_DIR
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE

CEILING = 0.7905228948934809

N_P_LIST = [16, 64, 256, 1024]


def main():
    group_id = build_fof_catalog()
    _, labels = group_sizes_and_labels(group_id)
    halo_mask = labels[M_MIN_LIST[0]]
    q_flat = build_q_flat()

    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    x_true = ((q_flat.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3) + disp_true)
             % BOXSIZE_SUPER).reshape(-1, 3).astype(onp.float32)
    mu_true = compute_mu_field(x_true, q_flat)
    del disp_true, x_true

    results = {}
    for n_p in N_P_LIST:
        fname = f"discodj_spectral_pos_respm1024_np{n_p}.npy" if n_p != 16 else \
               "discodj_spectral_pos_respm1024.npy"
        p = CACHE_DIR / fname
        if not p.exists():
            print(f"[skip] N_P={n_p}: {fname} not found yet", flush=True)
            continue
        print(f"Computing mu_model for N_P={n_p} ({fname})...", flush=True)
        x_model = onp.load(p)
        mu_model = compute_mu_field(x_model, q_flat)
        r = report(mu_model, mu_true, halo_mask, f"spectral N_P={n_p}")
        slope, _ = (onp.polyfit(r["bin_centers"], r["bin_means_model"], 1)
                   if len(r["bin_centers"]) >= 2 else (None, None))
        results[n_p] = slope
        del x_model, mu_model

    print("\n=== Summary: spectral-driver mu-calibration slope vs N_P ===")
    print(f"{'N_P':>6} {'slope':>10} {'slope/ceiling':>14}")
    for n_p, slope in results.items():
        print(f"{n_p:>6} {slope:>10.4f} {slope / CEILING:>14.4f}")

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
