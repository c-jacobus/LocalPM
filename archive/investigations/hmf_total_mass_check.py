"""Session-2, fifth follow-up critique, priority #2 (the one-line check): total mass in halos
(sum(M) over all FoF groups with N>=N_MIN_FLOOR=15, matching this project's own M_min=1e13
convention) for truth / baseline / A3(f=0.1) / A3(f=0.25) -- reuses all four ALREADY-CACHED FoF
catalogs, zero new dynamics or FoF builds. Decides between two readings of the HMF result: if A3's
own total mass is flat against baseline while the distribution shifts to lower mass, it's FoF
fragmentation (splitting clusters into core+subhalos, not genuine recovery); if the total rises
toward truth, the recovery is genuine.
"""
import numpy as onp

from collapse_roc import M_P
from mu_calibration_test import CACHE_DIR

N_MIN_FLOOR = 15

CATALOGS = {
    "quijote_true": "fof_group_id_quijote_true_res512_blink0.2.npy",
    "baseline": "fof_group_id_baseline_res512_blink0.2.npy",
    "a3_f0.1": "fof_group_id_a3_res512_blink0.2.npy",
    "a3_f0.25": "fof_group_id_a3_f025_eps03_res512_blink0.2.npy",
}


def total_halo_mass(group_id, n_min=N_MIN_FLOOR):
    counts = onp.bincount(group_id, minlength=int(group_id.max()) + 1)
    halo_counts = counts[counts >= n_min]
    n_halos = len(halo_counts)
    n_part_in_halos = int(halo_counts.sum())
    total_mass = n_part_in_halos * M_P
    return n_halos, n_part_in_halos, total_mass


if __name__ == "__main__":
    print(f"{'label':>14} {'n_halos':>10} {'n_part_in_halos':>16} {'total_mass':>14} "
         f"{'ratio_to_truth':>14}")
    results = {}
    for label, fname in CATALOGS.items():
        group_id = onp.load(CACHE_DIR / fname)
        n_halos, n_part, total_mass = total_halo_mass(group_id)
        results[label] = (n_halos, n_part, total_mass)
        del group_id

    true_mass = results["quijote_true"][2]
    for label, (n_halos, n_part, total_mass) in results.items():
        ratio = total_mass / true_mass
        print(f"{label:>14} {n_halos:>10,} {n_part:>16,} {total_mass:>14.4e} {ratio:>14.4f}")

    print("\nDONE")
