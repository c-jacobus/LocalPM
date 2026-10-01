"""Session-2, fifth follow-up critique, check #2 under the FoF-fragmentation hypothesis
(conditional on the total-mass check, priority #2): does the high-mass HMF regression (A3 resid
-4.9% to -3.9% at log10(M)=14.5-15.0, vs baseline's milder -2.3% to -1.2%) come from cluster
FRAGMENTATION (one true massive halo splitting into a core + several A3 subhalos, spreading its
Lagrangian particles across multiple A3 groups) rather than genuine mass loss?

The total-mass check already shows the GLOBAL effect is dominated by genuine recovery, not
fragmentation (total mass rises monotonically toward truth as the correction strengthens) -- this
narrows the question to whether a SMALLER, LOCALIZED fragmentation effect specifically explains the
high-mass regression, which the total-mass check (dominated by the much more numerous low/mid-mass
halos) would not detect on its own.

Zero new dynamics/FoF builds -- pure Lagrangian-index cross-reference on already-cached group_id
arrays (all four catalogs share the same particle ordering/indexing by construction, since they are
built from the same q_grid). For each of the N most massive Quijote-truth halos: find every A3
group its member particles land in, and report (a) the fraction of its mass captured by the SINGLE
largest corresponding A3 group, and (b) how many DISTINCT A3 groups (with >=15 members from this
truth halo) it maps to. Fragmentation => low largest-fraction, many distinct groups. Genuine
one-to-one correspondence (even with some mass loss/gain) => high largest-fraction, ~1 distinct
group."""
import numpy as onp

from mu_calibration_test import CACHE_DIR

N_MIN_FLOOR = 15
N_TOP_HALOS = 30  # most massive Quijote-truth halos to cross-match

TRUE_CATALOG = "fof_group_id_quijote_true_res512_blink0.2.npy"
A3_CATALOG = "fof_group_id_a3_f025_eps03_res512_blink0.2.npy"
BASELINE_CATALOG = "fof_group_id_baseline_res512_blink0.2.npy"


def top_massive_group_ids(group_id, n_top, n_min=N_MIN_FLOOR):
    counts = onp.bincount(group_id, minlength=int(group_id.max()) + 1)
    valid_ids = onp.where(counts >= n_min)[0]
    order = onp.argsort(-counts[valid_ids])
    return valid_ids[order[:n_top]], counts[valid_ids][order[:n_top]]


def cross_match(true_group_id, other_group_id, top_ids, label, n_min=N_MIN_FLOOR):
    print(f"\n=== Cross-match: Quijote-true top-{len(top_ids)} massive halos -> {label} ===")
    print(f"{'true_N':>8} {'n_distinct_groups':>18} {'largest_frac':>13} {'largest_N':>10}")
    largest_fracs = []
    n_distincts = []
    for gid in top_ids:
        member_mask = true_group_id == gid
        n_true = int(member_mask.sum())
        other_ids_for_members = other_group_id[member_mask]
        other_counts_in_match = onp.bincount(other_ids_for_members)
        distinct = other_counts_in_match[other_counts_in_match >= n_min]
        n_distinct = len(distinct)
        largest = int(distinct.max()) if n_distinct > 0 else 0
        largest_frac = largest / n_true
        largest_fracs.append(largest_frac)
        n_distincts.append(n_distinct)
        print(f"{n_true:>8} {n_distinct:>18} {largest_frac:>13.4f} {largest:>10}")

    largest_fracs = onp.array(largest_fracs)
    n_distincts = onp.array(n_distincts)
    print(f"\n{label} summary (N={len(top_ids)} halos): "
         f"mean largest_frac={largest_fracs.mean():.4f}, "
         f"mean n_distinct_groups={n_distincts.mean():.2f}, "
         f"max n_distinct_groups={n_distincts.max()}")
    return largest_fracs, n_distincts


def main():
    true_group_id = onp.load(CACHE_DIR / TRUE_CATALOG)
    top_ids, top_counts = top_massive_group_ids(true_group_id, N_TOP_HALOS)
    print(f"Top {N_TOP_HALOS} Quijote-true halos: N_part range "
         f"[{top_counts.min()},{top_counts.max()}]")

    a3_group_id = onp.load(CACHE_DIR / A3_CATALOG)
    cross_match(true_group_id, a3_group_id, top_ids, "A3 (f=0.25)")
    del a3_group_id

    baseline_group_id = onp.load(CACHE_DIR / BASELINE_CATALOG)
    cross_match(true_group_id, baseline_group_id, top_ids, "baseline")
    del baseline_group_id

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
