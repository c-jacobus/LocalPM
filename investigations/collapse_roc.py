"""HC1 (reused)/HC2: the ROC discriminator that decides which arm to build, plus A5 (excursion-set
reference). Builds a REAL friends-of-friends halo catalog directly from Quijote's own real z=0
particle positions (no official Quijote FoF product is locally accessible on this system -- the
`quijote` CFS group directory exists but is permission-denied, and Pylians' `readfof` failed to
build from source; a standard periodic FoF via `scipy.spatial.cKDTree` + connected components,
b=0.2 in units of mean interparticle spacing -- the standard convention Quijote's own official
catalogs use -- is a legitimate, self-consistent substitute, run on the SAME real N-body positions
this whole project already treats as ground truth). Tractability verified first on a real 7M-
particle clustered sub-cube (2.78s tree build, 3.21s query_pairs, 24M pairs) before committing to
the full 134M-particle run.

Particle mass: m_p=6.6e11 Msun/h (already established in SHORT_RANGE_LAGRANGIAN_STENCIL.md for
this exact config: dx_part=1.953 Mpc/h, Omega_m=0.3175). M_min in {1e13,3e13,1e14} -> N_min in
{15,45,152} particles, matching the design brief's own annotation exactly.
"""
import time
from pathlib import Path

import numpy as onp
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

BOXSIZE = 1000.0
RES = 512
DX = BOXSIZE / RES
B_LINK_FRAC = 0.2
B_LINK = B_LINK_FRAC * DX
M_P = 6.6e11  # Msun/h, established elsewhere in this project for this exact config
M_MIN_LIST = [1e13, 3e13, 1e14]
N_MIN_LIST = [int(round(m / M_P)) for m in M_MIN_LIST]

QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def build_fof_catalog(force=False):
    """Runs FoF on Quijote's REAL z=0 particle positions (from disp_z0.0.npy, already Lagrangian-
    grid-ordered per HC1). Returns group_id (N,) int32 array, flat in the SAME (i,j,k) C-order as
    disp_z0.0.npy itself -- so group_id.reshape(RES,RES,RES) is directly indexed by Lagrangian q,
    no separate ID-decoding needed (HC1 already verified this ordering is correct)."""
    disp = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    idx = onp.arange(RES) * DX
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = onp.stack([qx, qy, qz], axis=-1)
    pos = ((q + disp) % BOXSIZE).reshape(-1, 3).astype(onp.float32)
    del disp, q, qx, qy, qz
    return build_fof_catalog_from_positions(pos, tag="quijote_true", force=force)


def build_fof_catalog_from_positions(pos, tag, force=False):
    """Generalization (Session 2, per the jFoF/HMF request): run the SAME periodic FoF on any
    (N,3) Eulerian position array (e.g. a MODEL's own final positions), cached by `tag` so
    different arms/configs don't collide. `pos` must already be wrapped into [0,BOXSIZE)."""
    out_path = CACHE_DIR / f"fof_group_id_{tag}_res{RES}_blink{B_LINK_FRAC}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    # Cast to float32 FIRST, then wrap -- found and fixed a real bug (Session 2): wrapping into
    # [0,BOXSIZE) at float64 precision and THEN casting to float32 can round a value like
    # 999.99999531 (safely < 1000 at float64) UP to exactly 1000.0f (float32's own precision near
    # 1000 is only ~1.2e-4), which cKDTree's periodic mode rejects outright ("greater than the
    # size of the periodic box"). Wrapping AFTER the cast guarantees the result respects float32's
    # own representable range, not float64's.
    pos = onp.mod(onp.asarray(pos, dtype=onp.float32), onp.float32(BOXSIZE))
    # `onp.mod` itself, at float32 precision, can still land EXACTLY on `BOXSIZE` for a handful of
    # particles (float32 mod arithmetic is not perfectly exact) -- clip with a strict safety
    # margin rather than relying on the mod alone, confirmed necessary by direct test (7 particles
    # still landed at exactly 1000.0 out of 134M with the mod-after-cast fix alone).
    pos = onp.clip(pos, 0.0, onp.float32(BOXSIZE) * onp.float32(1.0 - 1e-7))
    n_part = pos.shape[0]
    print(f"... FoF on '{tag}', n_part={n_part}", flush=True)

    t1 = time.time()
    tree = cKDTree(pos, boxsize=BOXSIZE)
    print(f"... periodic tree built, {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    pairs = tree.query_pairs(r=B_LINK, output_type="ndarray")
    print(f"... query_pairs: {len(pairs)} pairs, {time.time()-t2:.1f}s", flush=True)

    t3 = time.time()
    row, col = pairs[:, 0], pairs[:, 1]
    graph = coo_matrix((onp.ones(len(row), dtype=onp.int8), (row, col)), shape=(n_part, n_part))
    n_groups, group_id = connected_components(graph, directed=False)
    print(f"... connected_components: {n_groups} groups (incl. {n_part} singletons), "
         f"{time.time()-t3:.1f}s", flush=True)

    onp.save(out_path, group_id.astype(onp.int32))
    print(f"Saved {out_path}, total {time.time()-t0:.1f}s", flush=True)
    return group_id.astype(onp.int32)


def group_sizes_and_labels(group_id):
    """group_id: flat (N,) int32. Returns (group_size_per_particle, labels dict keyed by N_min)."""
    n_groups = group_id.max() + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    group_size_per_particle = counts[group_id]
    labels = {}
    for m_min, n_min in zip(M_MIN_LIST, N_MIN_LIST):
        labels[m_min] = (group_size_per_particle >= n_min)
    return group_size_per_particle, labels


if __name__ == "__main__":
    print(f"B_LINK={B_LINK:.4f} Mpc/h, N_MIN_LIST={N_MIN_LIST} for M_MIN_LIST={M_MIN_LIST}",
         flush=True)
    group_id = build_fof_catalog(force=False)
    sizes, labels = group_sizes_and_labels(group_id)
    for m_min, n_min in zip(M_MIN_LIST, N_MIN_LIST):
        n_in_halo = int(labels[m_min].sum())
        print(f"M_min={m_min:.0e} (N_min={n_min}): {n_in_halo} particles in halos "
             f"({100*n_in_halo/len(group_id):.2f}% of box)", flush=True)
    n_singletons = int((sizes == 1).sum())
    print(f"singletons (unlinked): {n_singletons} ({100*n_singletons/len(group_id):.2f}%)",
         flush=True)
    print("DONE", flush=True)
