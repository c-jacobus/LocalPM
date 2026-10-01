"""SHORT_RANGE_LAGRANGIAN_STENCIL.md sec 4: Phase 0, the decisive measurement, before any solver
code. What fraction of the short-range force does a half-width-`w` Lagrangian stencil actually
capture at z=0? Answerable from cached data with no dynamics: Quijote's `disp_z0.0.npy` is
already indexed by Lagrangian grid `(i,j,k)`, so Eulerian position and Lagrangian index are both
known for every particle.

Method: sample ~1e6 random particles as query centers, build a `scipy.spatial.cKDTree` on the
FULL 512^3 position set (periodic, via cKDTree's own `boxsize` parameter -- handles toroidal
wraparound directly, no manual periodic-image bookkeeping needed), query all neighbours within
`r_cut` for the sampled centers, and for every returned pair compute the Lagrangian index
separation `|s|_inf` (itself periodic-wrapped, since the Lagrangian grid is also a periodic
512-cube) from the two flat particle indices.

Reports `f_captured(w)` (unweighted, sec 4 point 1) directly from cached Quijote data. The
force-weighted version (point 2) needs `Delta_F(r)` from the pair-force calibration and is
computed by a separate pass once that's available (see `main(weight_by_delta_f=...)`).
"""
import json
import time
from pathlib import Path

import numpy as onp
from scipy.spatial import cKDTree

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
BOXSIZE = 1000.0
RES = 512
DX_PARTICLE = BOXSIZE / RES         # 1.953125
DX_MESH = BOXSIZE / 1024.0          # 0.9765625, the production force-mesh spacing

N_CENTERS = 1_000_000
W_MAX = 8
SEED = 0


def build_eulerian_positions():
    cache_path = CACHE_DIR / "z0_eulerian_pos_flat.npy"
    if cache_path.exists():
        print(f"[cache hit] {cache_path}", flush=True)
        return onp.load(cache_path, mmap_mode="r")
    disp = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")   # (512,512,512,3), real N-body ground truth
    idx = onp.arange(RES, dtype=onp.float64) * DX_PARTICLE
    q_grid = onp.stack(onp.meshgrid(idx, idx, idx, indexing="ij"), axis=-1)
    pos = onp.mod(q_grid + disp, BOXSIZE).astype(onp.float64).reshape(-1, 3)
    onp.save(cache_path, pos)
    return pos


def lagrangian_sep_periodic(flat_a, flat_b, res=RES):
    """Periodic Lagrangian index separation |s|_inf, |s|_2 for two FLAT particle indices,
    vectorized. Flat index -> (i,j,k) via unravel (C-order, matching the grid build above)."""
    ia, ja, ka = onp.unravel_index(flat_a, (res, res, res))
    ib, jb, kb = onp.unravel_index(flat_b, (res, res, res))

    def wrap(d):
        return ((d + res // 2) % res) - res // 2

    di = wrap(ia.astype(onp.int64) - ib.astype(onp.int64))
    dj = wrap(ja.astype(onp.int64) - jb.astype(onp.int64))
    dk = wrap(ka.astype(onp.int64) - kb.astype(onp.int64))
    s_inf = onp.maximum(onp.maximum(onp.abs(di), onp.abs(dj)), onp.abs(dk))
    s_2 = onp.sqrt(di.astype(onp.float64) ** 2 + dj.astype(onp.float64) ** 2
                  + dk.astype(onp.float64) ** 2)
    return s_inf, s_2


def main():
    t0 = time.time()
    pos = build_eulerian_positions()
    n_part = pos.shape[0]
    print(f"... n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    print("... building cKDTree (periodic, full 512^3 position set) ...", flush=True)
    t1 = time.time()
    tree = cKDTree(onp.asarray(pos), boxsize=BOXSIZE)
    print(f"    tree built in {time.time()-t1:.1f}s", flush=True)

    rng = onp.random.default_rng(SEED)
    center_idx = rng.choice(n_part, size=N_CENTERS, replace=False)
    centers = onp.asarray(pos[center_idx])

    r_cuts = {f"{m}dx": m * DX_MESH for m in (1, 2, 3, 4)}
    results = {}
    for label, r_cut in r_cuts.items():
        t2 = time.time()
        neighbor_lists = tree.query_ball_point(centers, r_cut, workers=-1)
        n_pairs = sum(len(nb) for nb in neighbor_lists) - N_CENTERS  # exclude self-pairs
        print(f"  r_cut={label} ({r_cut:.4f} Mpc/h): {n_pairs} pairs (excl self), "
             f"query {time.time()-t2:.1f}s", flush=True)

        flat_a = onp.repeat(center_idx, [len(nb) for nb in neighbor_lists])
        flat_b = onp.concatenate(neighbor_lists) if n_pairs + N_CENTERS > 0 else onp.array([], dtype=int)
        keep = flat_a != flat_b
        flat_a, flat_b = flat_a[keep], flat_b[keep]

        s_inf, s_2 = lagrangian_sep_periodic(flat_a, flat_b)
        n_total = len(s_inf)
        f_captured = {}
        for w in range(1, W_MAX + 1):
            f_captured[w] = float(onp.mean(s_inf <= w)) if n_total > 0 else float("nan")
        results[label] = {
            "r_cut": r_cut, "n_pairs": int(n_total),
            "f_captured": f_captured,
            "s_inf_mean": float(onp.mean(s_inf)) if n_total > 0 else float("nan"),
            "s_inf_median": float(onp.median(s_inf)) if n_total > 0 else float("nan"),
        }
        print(f"    f_captured: " + ", ".join(f"w={w}:{f_captured[w]:.4f}" for w in (1, 2, 3, 4, 8)),
             flush=True)

    with open(RESULTS_DIR / "lagrangian_locality_measurement.json", "w") as f:
        json.dump({"n_centers": N_CENTERS, "seed": SEED, "boxsize": BOXSIZE, "res": RES,
                  "dx_particle": DX_PARTICLE, "dx_mesh": DX_MESH, "results": results}, f, indent=2)
    print(f"\nSaved results, total {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
