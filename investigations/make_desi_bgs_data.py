"""The REAL DESI DR1 BGS_BRIGHT-21.5 galaxy field on the lightcone driver's global cell grid, built with ATLAS's own
cg_wiener machinery (fields.py), for `lightcone_map_sharded.py` (LH_DATA + LH_NBAR_MAP):

* N_g(x): the clustering catalogs (NGC + SGC, RA/DEC/Z, WEIGHT) at their OBSERVED redshifts (redshift space),
  comoving R [Mpc/h] from ATLAS's cosmology, equatorial Cartesian axes (x = R cos d cos a, ...), CIC deposit
  (not interlaced, not deconvolved -- the model's galaxy field is a plain deposit too);
* N_ran(x): ATLAS's separable selection C_cap(ra, dec) p_cap(R)/R^2 (per cap, the cached DR1 selection);
* alpha: sum_w(data) / sum N_ran over the footprint (alpha N_ran > 1e-5), as fields.compute_tracer_statistics;
  lambda = alpha N_ran = the expected weighted count per voxel;
* kappa = sum w^2 / sum w (the weighted-shot-noise factor ATLAS divides N^-1 by).

Outputs (float32, the driver's global grid shape (NCH C, NCH C, NZ C), observer at the box centre in x, y and at
OBSZ of z -- the same grid as make_desi_nbar.py):
  <out>_nbar.npy : n_eff(x) = lambda / (kappa dx^3) [(h/Mpc)^3]   -> LH_NBAR_MAP (noise and footprint)
  <out>_data.npy : 1 + delta_g = N_g / lambda on the footprint, 0 off it   -> LH_DATA
  <out>_meta.json

    JaxCosmo python:  python make_desi_bgs_data.py NCH NZ C /pscratch/sd/c/cjacobus/desi_bgs_slab2x2x025
    BGS_ANY, 2 x 2 x 1 Gpc/h (4 x 4 x 2 chunks of C = 256):
      MDB_CONFIG=.../configs/desi_dr1_bgsany_r1000_rsd.yaml python make_desi_bgs_data.py 4 2 256 /pscratch/sd/c/cjacobus/desi_bgsany_2x2x1
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/global/homes/c/cjacobus/ATLAS/cg_wiener")
from cg_wiener import config as cfgmod  # noqa: E402
from cg_wiener import fields  # noqa: E402
from cg_wiener.grid import GridSpec  # noqa: E402

# MDB_CONFIG (2026-10-15): the ATLAS config whose "BGS" tracer spec defines the sample -- default the v2 production
# config (BGS_BRIGHT-21.5); the BGS_ANY R <= 1 Gpc/h sample is configs/desi_dr1_bgsany_r1000_rsd.yaml (BGS_ANY, z < 0.3661)
CONFIG = os.environ.get("MDB_CONFIG", "/global/homes/c/cjacobus/ATLAS/cg_wiener/configs/desi_dr1_3tracer_v2.yaml")
DX = 1000.0 / 512


def log(*a):
    print(*a, flush=True)


def main(nch, nz, C, out, obsz=0.5):
    t0 = time.time()
    cfg = cfgmod.load_config(CONFIG)
    cosmo = cfgmod.build_cosmology(cfg)
    spec = next(s for s in cfgmod.build_tracer_specs(cfg) if s.name == "BGS")
    n = (nch * C, nch * C, nz * C)
    box = tuple(float(v * DX) for v in n)
    obs = np.array([0.5 * box[0], 0.5 * box[1], obsz * box[2]])
    grid = GridSpec(n=n, box_mpch=box, origin_mpch=tuple(-obs), observer_mpch=(0.0, 0.0, 0.0))
    log(f"grid {n}, box {box} Mpc/h, dx {DX:.6f}, origin {tuple(-obs)}; tracer {spec.catalog_prefix} ({spec.radial_profile})")

    pts = fields.load_data_points(spec, cosmo, progress=log)
    sw = sum(float(np.sum(p["WEIGHT"])) for p in pts)
    sw2 = sum(float(np.sum(p["WEIGHT"] ** 2)) for p in pts)
    kappa = sw2 / sw                                     # over the WHOLE sample, as ATLAS's kappa_global
    # keep only galaxies whose CIC cloud lies inside the box: ATLAS's deposit wraps periodically, and this slab
    # cuts through the survey (a galaxy above the slab would otherwise land at its bottom)
    lo, hi = -obs + 0.5 * DX, -obs + np.array(box) - 0.5 * DX
    kept = []
    for p in pts:
        m = ((p["x"] >= lo[0]) & (p["x"] < hi[0]) & (p["y"] >= lo[1]) & (p["y"] < hi[1])
             & (p["z"] >= lo[2]) & (p["z"] < hi[2]))
        kept.append({k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == m.shape else v) for k, v in p.items()})
    pts = kept
    log(f"data: kappa = sum w^2 / sum w = {kappa:.3f} (whole sample); {sum(p['WEIGHT'].size for p in pts)} galaxies "
        f"inside the slab  ({time.time() - t0:.0f}s)")
    N_g = fields.build_galaxy_counts_cic(pts, grid, interlace=False, deconvolve=False).astype(np.float32)
    log(f"N_g: sum {float(N_g.sum(dtype=np.float64)):.1f} in the slab  ({time.time() - t0:.0f}s)")

    sel = fields.load_or_build_selection(spec, cosmo, cfg["output"]["selection_cache_dir"], progress=log)
    N_ran, _ = fields.project_selection_to_grid(spec, sel, grid)
    N_ran = N_ran.astype(np.float32)
    # alpha exactly as compute_tracer_statistics (footprint support): first pass over all, then over alpha N_ran > 1e-5
    a1 = float(N_g.sum(dtype=np.float64) / N_ran.sum(dtype=np.float64))
    fp = N_ran > np.float32(spec.footprint_floor / a1)
    alpha = float(N_g[fp].sum(dtype=np.float64) / N_ran[fp].sum(dtype=np.float64))
    lam = (alpha * N_ran).astype(np.float32)
    fp = lam > spec.footprint_floor
    data = np.where(fp, N_g / np.maximum(lam, 1e-30), 0.0).astype(np.float32)
    nbar = np.where(fp, lam / (kappa * DX ** 3), 0.0).astype(np.float32)
    np.save(out + "_nbar.npy", nbar)
    np.save(out + "_data.npy", data)

    # absolute sanity numbers: footprint fraction, n_eff, and delta_g's mean / variance against pure shot noise
    d = data[fp] - 1.0
    shot = float(np.mean(kappa / lam[fp]))
    meta = dict(tracer=spec.catalog_prefix, shape=list(n), box=list(box), dx=DX, observer_cell=list(obs / DX),
                alpha=alpha, kappa=kappa, f_footprint=float(fp.mean()), n_eff_median=float(np.median(nbar[fp])),
                n_eff_p90=float(np.percentile(nbar[fp], 90)), delta_mean=float(d.mean()), delta_var=float(d.var()),
                shot_var_mean=shot, n_gal_slab=float(N_g.sum(dtype=np.float64)), config=CONFIG)
    json.dump(meta, open(out + "_meta.json", "w"), indent=1)
    log(json.dumps(meta, indent=1))
    log(f"saved {out}_{{nbar,data}}.npy  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
