"""A spherical-overdensity catalogue at `Delta_vir`, so the mass function stops being a conversion.

Section 47 closed most of the abundance gap by re-linking the FoF truth at `b_vir = 0.164` and
applying the Warren correction -- but both are ways of APPROXIMATING, from a percolation catalogue,
the threshold the model's barrier states outright. `B = delta_c = 1.686` is a virialization
threshold, and the object it describes is a sphere enclosing `Delta_vir` times the mean matter
density. This builds that object directly.

Definition, in particle units so no mass convention enters: with `n_bar = N_tot/V` the mean number
density, `R_Delta` is the LARGEST radius at which the enclosed count satisfies

    N(<R) >= Delta_vir * n_bar * (4/3) pi R^3,

and `M_Delta = N(<R_Delta) m_p`. `Delta_vir = 326.05` relative to the MEAN density is read from
H0C, where it was computed from Bryan-Norman at this cosmology -- the same number that produced
`b_vir`, so the two definitions are the same statement in two forms.

Three steps, each with the choice stated rather than buried:

1. **Seeds.** FoF groups (`N >= 30`) supply candidate centres. This is standard, and its known
   limitation is honest to state: two clumps that FoF bridges give ONE seed, so a genuine SO
   finder seeded on all local density peaks would split them and find slightly MORE halos. The
   seeding is therefore run at both `b = 0.2` (heavily bridged) and `b = 0.164` (much less so) and
   the difference between the two is reported as the size of that systematic.
2. **Centring.** Shrinking spheres on each group's own members -- start at the periodic mean,
   repeatedly recompute the centre of mass inside a radius that shrinks by 0.75 each pass. This is
   what keeps a bridged group's centre from landing in the vacuum between its two clumps, and it
   is fully vectorised across halos (no Python loop over 265k groups).
3. **Growth.** Neighbours within `R_max = 1.6 R_Delta^est` from the global periodic KD-tree,
   distances sorted, `R_Delta` taken at the OUTERMOST crossing. Halos whose crossing sits at the
   edge of `R_max` are counted and reported, not silently kept.

Finally, SO halos whose centre falls inside a more massive halo's own `R_Delta` are removed, which
is the standard de-duplication and is what stops two FoF seeds on one real object from being
counted twice.

Env: HS_REAL (default 2), HS_SEED_BLINKS (default "0.2,0.164"), HS_NMIN (default 30).
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
from scipy.spatial import cKDTree

from collapse_roc import M_P
from hs_c1_s1 import halo_table, periodic_mean
from hs_s2_headtohead import RES, BOX

REAL = int(os.environ.get("HS_REAL", 2))
SEED_BLINKS = [float(x) for x in os.environ.get("HS_SEED_BLINKS", "0.2,0.164").split(",")]
N_MIN = int(os.environ.get("HS_NMIN", 30))
N_SHRINK, SHRINK, R_FLOOR, N_KEEP = 12, 0.75, 0.25, 10
R_MAX_FAC = 1.6
OUT = Path(__file__).resolve().parent.parent / "results"
FOF = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
V = BOX ** 3
N_TOT = RES ** 3
NBAR = N_TOT / V


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def wrap(d):
    return d - BOX * onp.round(d / BOX)


def shrink_centres(pos, members, offsets):
    """Vectorised shrinking-sphere centring, all halos at once."""
    cnt = onp.diff(offsets).astype(onp.float64)
    c = periodic_mean(pos[members], onp.ones(members.size), offsets, BOX)
    d = wrap(pos[members] - onp.repeat(c, cnt.astype(onp.int64), axis=0))
    rad = onp.maximum.reduceat(onp.linalg.norm(d, axis=1), offsets[:-1])
    for _ in range(N_SHRINK):
        rad = onp.maximum(rad * SHRINK, R_FLOOR)
        d = wrap(pos[members] - onp.repeat(c, cnt.astype(onp.int64), axis=0))
        m = (onp.linalg.norm(d, axis=1) < onp.repeat(rad, cnt.astype(onp.int64))).astype(
            onp.float64)
        nin = onp.add.reduceat(m, offsets[:-1])
        shift = onp.add.reduceat(d * m[:, None], offsets[:-1]) / onp.maximum(nin, 1.0)[:, None]
        good = nin >= N_KEEP
        c[good] = (c[good] + shift[good]) % BOX
    return c


def grow_spheres(tree, pos, centres, n_seed, delta):
    """Outermost radius at which the enclosed count still exceeds `delta * nbar`."""
    C = delta * NBAR * (4.0 / 3.0) * onp.pi
    r_est = (n_seed / C) ** (1.0 / 3.0)
    r_max = onp.maximum(R_MAX_FAC * r_est, 0.6)
    n_so = onp.zeros(centres.shape[0], dtype=onp.int64)
    r_so = onp.zeros(centres.shape[0])
    edge = 0
    # group by r_max so each query uses one scalar radius (fast path in cKDTree)
    bins = onp.unique(onp.clip(onp.ceil(r_max / 0.25) * 0.25, 0.5, 12.0))
    which = onp.clip(onp.ceil(r_max / 0.25) * 0.25, 0.5, 12.0)
    for rb in bins:
        sel = onp.flatnonzero(which == rb)
        for s0 in range(0, sel.size, 20000):
            ii = sel[s0:s0 + 20000]
            nb = tree.query_ball_point(centres[ii], r=float(rb), workers=-1,
                                       return_sorted=False)
            for a, j in enumerate(ii):
                idx = onp.asarray(nb[a], dtype=onp.int64)
                if idx.size < 2:
                    continue
                r = onp.sort(onp.linalg.norm(wrap(pos[idx] - centres[j]), axis=1))
                k = onp.arange(1, r.size + 1)
                ok = k >= C * r ** 3
                if not ok.any():
                    continue
                last = int(onp.flatnonzero(ok)[-1])
                n_so[j] = last + 1
                r_so[j] = r[last]
                if last == r.size - 1:
                    edge += 1
    return n_so, r_so, edge


def dedup(centres, n_so, r_so):
    """Drop any halo whose centre lies inside a MORE massive halo's own R_Delta."""
    keep = onp.ones(centres.shape[0], dtype=bool)
    order = onp.argsort(-n_so)
    t = cKDTree(onp.mod(centres, BOX * (1 - 1e-12)), boxsize=BOX)
    for j in order:
        if not keep[j] or n_so[j] == 0:
            continue
        for q in t.query_ball_point(centres[j], r=float(r_so[j]), workers=-1):
            if q != j and keep[q] and n_so[q] <= n_so[j]:
                keep[q] = False
    return keep


def main():
    t0 = time.time()
    delta = float(json.load(open(OUT / f"HS_H0C_FOF_DEFINITION_real2.json"))["delta_vir_mean"])
    log(f"=== SO catalogue, seed {REAL}, Delta_vir = {delta:.3f} x mean, m_p = {M_P:.4e} ===")

    from hyppm.inference import heft_common as hc
    q = hc.load_q_grid()
    disp = onp.load(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}/disp_z0.0.npy")
    pos = ((q + disp) % BOX).reshape(-1, 3).astype(onp.float64)
    del q, disp
    posf = onp.clip(onp.mod(pos.astype(onp.float32), onp.float32(BOX)), 0.0,
                    onp.float32(BOX) * onp.float32(1 - 1e-7))
    log(f"positions ready, {pos.shape[0]} particles")
    tree = cKDTree(posf, boxsize=BOX)
    log(f"periodic tree built, {time.time()-t0:.0f}s")

    res = {}
    for b in SEED_BLINKS:
        tb = time.time()
        p = FOF / f"fof_group_id_fiducial_real{REAL}_res{RES}_blink{b}.npy"
        gid = onp.load(p)
        tbl = halo_table(gid, N_MIN)
        del gid
        log(f"[b={b}] {tbl['n_halo']} FoF seeds (N>={N_MIN})")
        c = shrink_centres(pos, tbl["members"], tbl["offsets"])
        log(f"[b={b}] centres done, {time.time()-tb:.0f}s")
        n_so, r_so, edge = grow_spheres(tree, pos, c, tbl["counts"].astype(onp.float64), delta)
        log(f"[b={b}] spheres grown, {time.time()-tb:.0f}s; {edge} hit R_max "
            f"({100*edge/max(tbl['n_halo'],1):.2f}%)")
        keep = dedup(c, n_so, r_so) & (n_so >= N_MIN)
        log(f"[b={b}] kept {int(keep.sum())} of {tbl['n_halo']} after dedup + N>={N_MIN}")
        M = n_so[keep] * M_P
        onp.savez_compressed(CACHE / f"so_catalog_real{REAL}_b{b}.npz",
                             mass=M, n_part=n_so[keep], r_delta=r_so[keep],
                             centre=c[keep], delta_vir=delta, m_p=M_P)
        res[str(b)] = dict(n_seed=int(tbl["n_halo"]), n_so=int(keep.sum()),
                           edge_hits=int(edge), f_coll=float(M.sum() / (V * NBAR * M_P)),
                           M_min=float(M.min()), M_max=float(M.max()),
                           wall=time.time() - tb)
        log(f"[b={b}] f_coll(SO) = {res[str(b)]['f_coll']:.4f}, "
            f"M in [{M.min():.3e}, {M.max():.3e}]")
        del tbl, c, n_so, r_so, keep, M

    p = OUT / f"HS_SO_CATALOG_real{REAL}.json"
    json.dump(dict(results=res, meta=dict(seed=REAL, delta_vir=delta, n_min=N_MIN, m_p=M_P,
                                          r_max_fac=R_MAX_FAC, shrink=SHRINK,
                                          n_shrink=N_SHRINK, wall_seconds=time.time() - t0)),
              open(p, "w"), indent=1)
    log(f"=== done in {time.time()-t0:.0f}s | wrote {p} ===")


if __name__ == "__main__":
    main()
