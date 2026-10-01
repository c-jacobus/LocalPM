"""SHORT_RANGE_LAGRANGIAN_STENCIL.md sec 4 point 2 + sec 4.1's GO/NO-GO criterion: the
FORCE-WEIGHTED f_captured(w) -- what actually matters, since near pairs count more. Reuses
`lagrangian_locality_measurement.py`'s own cached Eulerian positions and re-runs the cKDTree
query (cheap: tree build 67.7s, each radius query 2-11s, per the unweighted pass), this time also
recording each pair's actual Euclidean separation `r` so it can be weighted by the calibrated
`|Delta_F(r)|` (interpolated from `pm_pair_force_calibration.py`'s own tabulated
`Delta_F_raw`, monotonically tapered to 0 at `r_taper` -- see `build_delta_f_interpolant`).
"""
import json
import time
from pathlib import Path

import numpy as onp
from scipy.spatial import cKDTree

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

BOXSIZE = 1000.0
RES = 512
DX_MESH = BOXSIZE / 1024.0
N_CENTERS = 1_000_000
W_MAX = 8
SEED = 0
R_TAPER_MULT = 4.0   # taper Delta_F to 0 by r_taper = R_TAPER_MULT * dx_mesh


def build_delta_f_interpolant():
    with open(CACHE_DIR / "pm_pair_force_calibration.json") as f:
        calib = json.load(f)
    rows = calib["rows"]
    r_arr = onp.array([row["r"] for row in rows])
    delta_f_raw = onp.array([row["Delta_F_raw"] for row in rows])
    order = onp.argsort(r_arr)
    r_arr, delta_f_raw = r_arr[order], delta_f_raw[order]

    r_taper = R_TAPER_MULT * DX_MESH
    taper = onp.clip(1.0 - r_arr / r_taper, 0.0, 1.0) ** 2   # smooth (C1) taper to 0 at r_taper
    delta_f_tapered = delta_f_raw * taper

    def interp(r):
        r = onp.clip(r, r_arr.min(), r_taper)
        val = onp.interp(r, r_arr, delta_f_tapered, right=0.0)
        val = onp.where(r >= r_taper, 0.0, val)
        return val

    return interp, calib


def lagrangian_sep_periodic(flat_a, flat_b, res=RES):
    ia, ja, ka = onp.unravel_index(flat_a, (res, res, res))
    ib, jb, kb = onp.unravel_index(flat_b, (res, res, res))

    def wrap(d):
        return ((d + res // 2) % res) - res // 2

    di = wrap(ia.astype(onp.int64) - ib.astype(onp.int64))
    dj = wrap(ja.astype(onp.int64) - jb.astype(onp.int64))
    dk = wrap(ka.astype(onp.int64) - kb.astype(onp.int64))
    return onp.maximum(onp.maximum(onp.abs(di), onp.abs(dj)), onp.abs(dk))


def main():
    t0 = time.time()
    delta_f_interp, calib = build_delta_f_interpolant()
    print(f"Delta_F interpolant built from {len(calib['rows'])} calibration points, "
         f"Gm_eff={calib['gm_effective']:.4e}, r_taper={R_TAPER_MULT*DX_MESH:.4f} Mpc/h",
         flush=True)

    pos = onp.load(CACHE_DIR / "z0_eulerian_pos_flat.npy", mmap_mode="r")
    n_part = pos.shape[0]
    print(f"... n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    print("... rebuilding cKDTree ...", flush=True)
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
        counts = onp.array([len(nb) for nb in neighbor_lists])
        flat_a = onp.repeat(center_idx, counts)
        flat_b = onp.concatenate(neighbor_lists) if counts.sum() > 0 else onp.array([], dtype=int)
        keep = flat_a != flat_b
        flat_a, flat_b = flat_a[keep], flat_b[keep]

        pos_a = onp.asarray(pos[flat_a])
        pos_b = onp.asarray(pos[flat_b])
        d = pos_a - pos_b
        d -= BOXSIZE * onp.round(d / BOXSIZE)   # periodic minimum-image separation
        r = onp.sqrt(onp.sum(d ** 2, axis=-1))

        s_inf = lagrangian_sep_periodic(flat_a, flat_b)
        weight = onp.abs(delta_f_interp(r))
        n_total = len(r)
        w_total = float(onp.sum(weight))

        f_captured_unweighted = {w: float(onp.mean(s_inf <= w)) for w in range(1, W_MAX + 1)}
        f_captured_weighted = {
            w: (float(onp.sum(weight[s_inf <= w]) / w_total) if w_total > 0 else float("nan"))
            for w in range(1, W_MAX + 1)
        }
        results[label] = {
            "r_cut": r_cut, "n_pairs": int(n_total), "w_total": w_total,
            "f_captured_unweighted": f_captured_unweighted,
            "f_captured_weighted": f_captured_weighted,
        }
        print(f"  r_cut={label}: n_pairs={n_total}, w_total={w_total:.4e}, "
             f"query+calc {time.time()-t2:.1f}s", flush=True)
        print(f"    unweighted: " + ", ".join(f"w={w}:{f_captured_unweighted[w]:.4f}"
                                              for w in (1, 2, 3, 4, 8)), flush=True)
        print(f"    WEIGHTED:   " + ", ".join(f"w={w}:{f_captured_weighted[w]:.4f}"
                                              for w in (1, 2, 3, 4, 8)), flush=True)

    go_metric = results["2dx"]["f_captured_weighted"][3]
    go_metric_w4 = results["2dx"]["f_captured_weighted"][4]
    best = max(go_metric, go_metric_w4)
    if best >= 0.7:
        verdict = "GO -- proceed with full stencil"
    elif best >= 0.4:
        verdict = "PROCEED WITH CAVEAT -- partial fix expected, report captured fraction alongside every accuracy number"
    else:
        verdict = "NO-GO -- Lagrangian-locality premise fails at z=0 for this resolution; report as real negative, fall back to sec 7"
    print(f"\n=== GO/NO-GO (sec 4.1): f_captured(w=3,4, force-weighted, r_cut=2dx) = "
         f"{go_metric:.4f}, {go_metric_w4:.4f} -> {verdict} ===", flush=True)

    with open(RESULTS_DIR / "lagrangian_locality_force_weighted.json", "w") as f:
        json.dump({"n_centers": N_CENTERS, "seed": SEED, "r_taper": R_TAPER_MULT * DX_MESH,
                  "results": results, "go_verdict": verdict,
                  "go_metric_w3_r2dx": go_metric, "go_metric_w4_r2dx": go_metric_w4}, f, indent=2)
    print(f"\nSaved, total {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
