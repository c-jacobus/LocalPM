"""A4 sec 4's own explicit request: report the halo-scale velocity dispersion against Quijote
alongside the P/r numbers (A4 damps velocity dispersion by construction -- artificial viscosity --
which will matter for RSD and any velocity statistic later).

Compares, restricted to particles in a resolved FoF halo (`collapse_roc.py`'s own cached catalog,
`M_min=1e13`): (1) baseline model's own `pi` dispersion (no adhesion), (2) A4 model's own `pi`
dispersion (with adhesion), (3) Quijote's own real `vel_z0.0.npy` dispersion (physical km/s, a
different unit convention from our own `pi` -- reported for qualitative context, NOT a strict
unit-matched comparison; the self-consistent, primary diagnostic is the (2)/(1) RATIO, which is
unit-independent).
"""
from pathlib import Path

import numpy as onp

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_MIN_LIST, N_MIN_LIST
from quijote_realphase_wholebox_compare import CACHE_DIR as WHOLEBOX_CACHE_DIR

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")


def per_component_dispersion(v, mask):
    v_sel = v[mask]
    return float(onp.std(v_sel))


def main():
    group_id = build_fof_catalog()
    _, labels = group_sizes_and_labels(group_id)
    halo_mask = labels[M_MIN_LIST[0]]  # M_min=1e13 threshold, matching HC2's own primary result
    print(f"halo_mask (M_min={M_MIN_LIST[0]:.0e}): {onp.sum(halo_mask)} of {halo_mask.size} "
         f"particles ({100*onp.mean(halo_mask):.2f}%)", flush=True)

    pi_baseline_path = CACHE_DIR / "adhesion_pi_final_alpha0.0.npy"
    pi_adhesion_path = CACHE_DIR / "adhesion_pi_final_alpha0.1.npy"
    vel_true = onp.load(QUIJOTE_DIR / "vel_z0.0.npy").reshape(-1, 3)
    sigma_true = per_component_dispersion(vel_true, halo_mask)
    print(f"Quijote true vel dispersion (halo, per-component, km/s): {sigma_true:.3f}", flush=True)

    if pi_baseline_path.exists():
        pi_baseline = onp.load(pi_baseline_path).reshape(-1, 3)
        sigma_base = per_component_dispersion(pi_baseline, halo_mask)
        print(f"Model (no adhesion) pi dispersion (halo, per-component, internal units): "
             f"{sigma_base:.6f}", flush=True)
    else:
        print(f"[skip] {pi_baseline_path} not found -- run the baseline A4 comparison driver "
             f"first and save its own final `pi`.", flush=True)
        sigma_base = None

    if pi_adhesion_path.exists():
        pi_adhesion = onp.load(pi_adhesion_path).reshape(-1, 3)
        sigma_adh = per_component_dispersion(pi_adhesion, halo_mask)
        print(f"Model (WITH adhesion) pi dispersion (halo, per-component, internal units): "
             f"{sigma_adh:.6f}", flush=True)
        if sigma_base is not None:
            print(f"Ratio (adhesion/baseline): {sigma_adh/sigma_base:.4f} "
                 f"(A4 is expected to REDUCE this below 1.0 -- artificial viscosity)", flush=True)
    else:
        print(f"[skip] {pi_adhesion_path} not found -- run A4's own production driver first.",
             flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
