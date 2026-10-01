"""Session-2, fifth follow-up critique, priority #4: the resolution scan. The N_P ladder (already
run) isolates TIME resolution; this isolates MESH resolution, at fixed RES_PARTICLE=512, sweeping
RES_PM in {512,768,1024,1536} at N_P=64 (already established to be converged-in-time to within
0.003 of N_P=1024, per the N_P-ladder writeup -- cheaper than re-running the full N_P=1024 ladder
at every mesh size). Decides between two readings of the residual gap between the converged-mesh-
limit (0.6743, at RES_PM=1024) and the ceiling (0.7905): if the slope keeps rising with RES_PM
(no sign of saturating well below the ceiling), the gap is mesh-resolution-limited and a finer
mesh would eventually close more of it; if it saturates below the ceiling by RES_PM=1024 already
(consistent with the N_P=1024 point itself), the residual is mass-resolution-limited (bounded by
RES_PARTICLE=512, not by RES_PM), which no mesh refinement at fixed particle count can fix.

Reuses `run_no_split_discodj_spectral.main(n_p, res_pm)` unmodified -- RES_PM and RES_PARTICLE are
already fully independent parameters in that driver."""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_MIN_LIST
from mu_calibration_test import build_q_flat, compute_mu_field, report, CACHE_DIR, QUIJOTE_DIR
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE

CEILING = 0.7905228948934809
CONVERGED_MESH_LIMIT_RESPM1024 = 0.6743  # N_P=1024 point of the already-run N_P ladder, for context

RES_PM_LIST = [512, 768, 1024, 1536]
N_P = 64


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
    for res_pm in RES_PM_LIST:
        fname = f"discodj_spectral_pos_respm{res_pm}_np{N_P}.npy"
        p = CACHE_DIR / fname
        if not p.exists():
            print(f"[skip] RES_PM={res_pm}: {fname} not found yet", flush=True)
            continue
        print(f"Computing mu_model for RES_PM={res_pm} ({fname})...", flush=True)
        x_model = onp.load(p)
        mu_model = compute_mu_field(x_model, q_flat)
        r = report(mu_model, mu_true, halo_mask, f"spectral RES_PM={res_pm}, N_P={N_P}")
        slope, _ = (onp.polyfit(r["bin_centers"], r["bin_means_model"], 1)
                   if len(r["bin_centers"]) >= 2 else (None, None))
        results[res_pm] = slope
        del x_model, mu_model

    print(f"\n=== Summary: spectral-driver mu-calibration slope vs RES_PM (N_P={N_P} fixed) ===")
    print(f"{'RES_PM':>8} {'slope':>10} {'slope/ceiling':>14}")
    for res_pm, slope in results.items():
        print(f"{res_pm:>8} {slope:>10.4f} {slope / CEILING:>14.4f}")

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
