"""Session-2 request: HMF (halo mass function) comparison, per KALEIDO's own jFoF/HMF methodology
(`~/KALEIDO/HMF_FoF_LNCA.py::sizes_to_hmf`) -- NOT a plain histogram, a Gaussian KDE in
log10(M) with boundary reflection at the FoF particle-count floor (Silverman 1986 correction: a
plain KDE leaks probability density below the hard floor since real halos cannot have fewer than
N_min particles; mirroring the log-mass samples below the floor and re-combining removes this
leak). Uses HYP-PM's own already-validated periodic FoF catalog (`collapse_roc.py`, b=0.2 in units
of mean interparticle spacing -- confirmed to match KALEIDO's own `FOF_LINK_B=0.2` convention
exactly) rather than rebuilding via KALEIDO's own jFoF implementation -- the catalog is already
built, cached, and HC1/HC2-validated; only the HMF ESTIMATOR (KDE+reflection, not the halo finder
itself) is adopted from KALEIDO here.
"""
from pathlib import Path

import numpy as onp
from scipy.stats import gaussian_kde

from collapse_roc import build_fof_catalog, build_fof_catalog_from_positions, M_P, BOXSIZE

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")

N_MIN_FLOOR = 15  # matches this project's own M_min=1e13 threshold (m_p=6.6e11)
LOG_M_FLOOR = onp.log10(N_MIN_FLOOR * M_P)
LOG_M_MIN, LOG_M_MAX, N_MASS_BINS = 12.5, 15.0, 200


def sizes_to_hmf(halo_sizes, m_particle=M_P, boxsize=BOXSIZE, log_m_floor=LOG_M_FLOOR,
                 log_m_min=LOG_M_MIN, log_m_max=LOG_M_MAX, n_bins=N_MASS_BINS):
    """halo_sizes: (n_halos,) particle counts, ALREADY filtered to >=N_MIN_FLOOR (singletons and
    sub-floor groups excluded before calling this). Returns (mass_ctrs, hmf) in h^3 Mpc^-3 dex^-1,
    NaN below `log_m_floor` (Silverman boundary-reflection KDE, matching KALEIDO's own convention).
    """
    log_m = onp.log10(halo_sizes.astype(onp.float64) * m_particle)
    log_m_reflected = 2 * log_m_floor - log_m  # mirror across the floor
    combined = onp.concatenate([log_m, log_m_reflected])
    kde = gaussian_kde(combined)

    mass_ctrs = onp.linspace(log_m_min, log_m_max, n_bins + 1)
    density = kde(mass_ctrs) * 2.0  # x2: reflection puts half the effective mass on the mirror
    density = density * len(log_m) / boxsize ** 3  # normalize: kde integrates to 1 over ALL halos
    hmf = onp.where(mass_ctrs >= log_m_floor, density, onp.nan)
    return mass_ctrs, hmf


def get_halo_sizes(group_id, n_min=N_MIN_FLOOR):
    n_groups = group_id.max() + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    return counts[counts >= n_min]


def main():
    print("Building Quijote truth HMF...", flush=True)
    group_id_true = build_fof_catalog()
    sizes_true = get_halo_sizes(group_id_true)
    mass_ctrs, hmf_true = sizes_to_hmf(sizes_true)
    print(f"  n_halos (N>={N_MIN_FLOOR})={len(sizes_true)}", flush=True)

    results = {"quijote_true": (mass_ctrs, hmf_true, len(sizes_true))}

    for pos_path, tag in [
        ("model_pos_respm1024.npy", "baseline"),
        ("a3_pos_respm1024_w3_f0.1_K1_eps0.3.npy", "a3"),
    ]:
        full_path = CACHE_DIR / pos_path
        if not full_path.exists():
            # fall back to the pre-Session-2 filename (no eps suffix) if the re-tagged one
            # doesn't exist yet
            full_path = CACHE_DIR / pos_path.replace("_eps0.3", "")
        if not full_path.exists():
            print(f"[skip] {pos_path} not found", flush=True)
            continue
        print(f"Building FoF + HMF for {tag} ({pos_path})...", flush=True)
        pos = onp.load(full_path).astype(onp.float64) % BOXSIZE
        group_id = build_fof_catalog_from_positions(pos, tag=tag)
        sizes = get_halo_sizes(group_id)
        mc, hmf = sizes_to_hmf(sizes)
        results[tag] = (mc, hmf, len(sizes))
        print(f"  n_halos (N>={N_MIN_FLOOR})={len(sizes)}", flush=True)

    onp.savez(CACHE_DIR / "hmf_results.npz",
             **{f"{k}_mass_ctrs": v[0] for k, v in results.items()},
             **{f"{k}_hmf": v[1] for k, v in results.items()},
             **{f"{k}_n_halos": v[2] for k, v in results.items()})
    print("Saved hmf_results.npz", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
