"""Session-2, fourth follow-up critique, priority #4: 'A3/ceiling=1.051 in [1e13,3e13) -- either
the ceiling is mis-measured there, or A3 is over-collapsing low-mass halos. Cheap check: mass-
stratified HMF at f=0.25.' Reuses `hmf_compare.py`'s own KDE+Silverman-reflection machinery
unmodified, at A3's CURRENT recommended config (`f=0.25, eps_soft=0.3`, the config this document
now recommends by default), and reports the mass-BINNED ratio to Quijote truth directly (not just
the aggregate halo count), to check for a low-mass overshoot / high-mass undershoot pattern.
"""
from pathlib import Path

import numpy as onp

from collapse_roc import build_fof_catalog, build_fof_catalog_from_positions, BOXSIZE
from hmf_compare import sizes_to_hmf, get_halo_sizes, CACHE_DIR, N_MIN_FLOOR


def main():
    print("Building Quijote truth HMF...", flush=True)
    group_id_true = build_fof_catalog()
    sizes_true = get_halo_sizes(group_id_true)
    mass_ctrs, hmf_true = sizes_to_hmf(sizes_true)
    print(f"  n_halos (N>={N_MIN_FLOOR})={len(sizes_true)}", flush=True)

    pos_path = "a3_pos_respm1024_w3_f0.25_K1_eps0.3.npy"
    print(f"Building FoF + HMF for A3 (f=0.25, eps=0.3): {pos_path}...", flush=True)
    pos = onp.load(CACHE_DIR / pos_path).astype(onp.float64) % BOXSIZE
    group_id = build_fof_catalog_from_positions(pos, tag="a3_f025_eps03")
    sizes = get_halo_sizes(group_id)
    mc, hmf_a3 = sizes_to_hmf(sizes)
    print(f"  n_halos (N>={N_MIN_FLOOR})={len(sizes)}", flush=True)

    with onp.errstate(divide="ignore", invalid="ignore"):
        ratio = hmf_a3 / hmf_true
    print(f"\n{'log10(M)':>10} {'M (Msun/h)':>14} {'hmf_true':>12} {'hmf_a3':>12} {'ratio':>8}")
    for i in range(0, len(mass_ctrs), 10):
        if not onp.isfinite(ratio[i]):
            continue
        print(f"{mass_ctrs[i]:>10.3f} {10**mass_ctrs[i]:>14.3e} {hmf_true[i]:>12.4e} "
             f"{hmf_a3[i]:>12.4e} {ratio[i]:>8.4f}")

    valid = onp.isfinite(ratio)
    print(f"\noverall n_halos: true={len(sizes_true)}, A3(f=0.25,eps=0.3)={len(sizes)} "
         f"({100*len(sizes)/len(sizes_true):.1f}%)")
    print(f"ratio range over valid mass bins: min={onp.nanmin(ratio[valid]):.4f}, "
         f"max={onp.nanmax(ratio[valid]):.4f}")
    # explicit low-mass vs high-mass bins
    low_sel = (mass_ctrs >= 13.0) & (mass_ctrs < 13.3) & valid
    high_sel = (mass_ctrs >= 14.3) & valid
    if onp.any(low_sel):
        print(f"low-mass (M~1-2e13) mean ratio: {onp.nanmean(ratio[low_sel]):.4f}")
    if onp.any(high_sel):
        print(f"high-mass (M>=2e14) mean ratio: {onp.nanmean(ratio[high_sel]):.4f}")

    onp.savez(CACHE_DIR / "hmf_mass_stratified_f025_results.npz", mass_ctrs=mass_ctrs,
             hmf_true=hmf_true, hmf_a3=hmf_a3, ratio=ratio)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
