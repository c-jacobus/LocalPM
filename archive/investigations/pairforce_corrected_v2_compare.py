"""Compares the [1.0,4.0]-fit-domain pair-force-corrected fields (`run_pairforce_corrected_v2_
single.py`, tag `v2_r1to4`) against the already-cached uncorrected baseline and real Quijote
ground truth -- no dynamics rerun, no GPU needed.
"""
from pathlib import Path

import numpy as onp

from abacus_realphase_wholebox_vs_abacus_res768 import power_and_cross
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE, build_quijote_true_field
from run_pairforce_corrected_meshres_compare import MESHRES_CACHE_DIR, OUT_CACHE_DIR

TAG = "v2_r1to4"


def compare_vs_truth(delta, delta_truth, label):
    k, Pa, Pb, r, nm = power_and_cross(delta.astype(onp.float64), delta_truth.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    valid = nm > 0
    for kmax in (0.1, 0.5, 1.0):
        band = valid & (k <= kmax)
        dev = onp.abs(ratio[band] - 1)
        i_w = onp.nanargmax(dev)
        print(f"  [{label}] k<={kmax}: max|P_ratio-1|={dev[i_w]:.4f} at k={k[band][i_w]:.4f}, "
             f"max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)


def main():
    delta_truth = build_quijote_true_field()
    for res_pm in (768, 1024):
        delta_uncorrected = onp.load(MESHRES_CACHE_DIR / f"delta_meshres{res_pm}.npy")
        delta_corrected = onp.load(OUT_CACHE_DIR / f"delta_pairforce_corrected_{TAG}_respm{res_pm}.npy")
        print(f"\n--- res_pm={res_pm} [{TAG}] ---", flush=True)
        compare_vs_truth(delta_uncorrected, delta_truth, f"res_pm={res_pm} UNCORRECTED")
        compare_vs_truth(delta_corrected, delta_truth, f"res_pm={res_pm} CORRECTED [{TAG}]")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
