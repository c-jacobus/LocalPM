"""Per direct user follow-up ("is some of the r(k) deficit driven by the 3% subsample? check if a
fuller sample is available"): YES, a fuller sample for the HALO-MASS component specifically is
directly available and unsubsampled -- `halo_info`'s own `N` (exact particle count per halo, from
the halo finder's own full census, not a subsample) and `x_L2com` (halo center-of-mass position).
Confirmed directly: halos hold 36.0% of all particles in this box at z=0.2 (`halo_info`'s own
N-sum across all 34 files vs NP=6912^3) -- a substantial, highly-biased/clustered mass component
whose contribution to the SMALL-SCALE power spectrum (exactly where r(k) has been declining) is
almost certainly much larger than its 36% MASS fraction alone suggests.

New ground truth = `field_rv_A` (3% subsample of the DIFFUSE/non-halo population, upweighted by
1/0.03, UNCHANGED from every earlier reduction) + `halo_info`'s own (`x_L2com`, weight=`N`) for
EVERY halo, with NO subsampling and NO upweighting needed (`N` already IS the exact particle
count). `halo_rv_A` (the sparse 3% subsample of INDIVIDUAL halo-member particles) is DROPPED
entirely -- using it together with `halo_info` would double-count the same halo mass twice.
Depositing each halo as a single mass-weighted point at its own center-of-mass smooths over the
halo's own internal (sub-virial-radius) structure, but should still be a large, real improvement
over a random 3%-particle subsample's own shot noise for any k not deep inside a single halo's
own profile.
"""
import time
import json
import glob
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from abacusnbody.data.read_abacus import read_asdf
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
from discodj.core.scatter_and_gather import scatter

from abacus_matched_ic_500mpc_openboundary import RES_CORE as RES_CORE_500, BOXSIZE_CORE as BOXSIZE_CORE_500

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"
BOXSIZE_FULL = 2000.0
SUBSAMPLE_FRAC = 0.03


CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_halo_catalog_ground_truth")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def build_halo_plus_field_ground_truth(res_core=RES_CORE_500, boxsize_core=BOXSIZE_CORE_500,
                                       force=False):
    cache_path = CACHE_DIR / f"halo_plus_field_res{res_core}_box{int(boxsize_core)}.npz"
    if cache_path.exists() and not force:
        print(f"[cache hit] {cache_path}", flush=True)
        d = onp.load(cache_path)
        return d["delta_crop"], float(d["P_shot"]), int(d["n_eff_total"])

    t0 = time.time()
    mesh = jnp.zeros((res_core,) * 3, dtype=jnp.float64)

    # --- diffuse ("field") component: SAME 3%-subsample methodology as every earlier reduction ---
    n_sample_total = 0
    n_field_in_crop = 0
    field_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/field_rv_A/*.asdf"))
    print(f"{len(field_files)} field_rv_A slab files", flush=True)
    for i, fn in enumerate(field_files):
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_FULL / 2.0
        n = pos.shape[0]
        n_sample_total += n
        in_crop = onp.all((pos >= 0) & (pos < boxsize_core), axis=-1)
        pos_crop = pos[in_crop]
        n_crop = pos_crop.shape[0]
        n_field_in_crop += n_crop
        if n_crop > 0:
            w = jnp.full((n_crop, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
            mesh = scatter(mesh, jnp.asarray(pos_crop), n_crop, res_core, boxsize_core, dtype_num=64,
                          worder=2, weight=w)
        if i % 10 == 0 or i == len(field_files) - 1:
            print(f"  [field {i+1}/{len(field_files)}] n={n} n_in_crop={n_crop}, "
                 f"{time.time()-t0:.1f}s", flush=True)

    # --- halo-bound component: FULL, UNSUBSAMPLED halo catalog (x_L2com, weight=N) ---
    halo_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/halo_info/*.asdf"))
    print(f"{len(halo_files)} halo_info slab files", flush=True)
    n_halo_particles_total = 0
    n_halo_particles_in_crop = 0
    n_halo_count_in_crop = 0
    for i, fn in enumerate(halo_files):
        cat = CompaSOHaloCatalog(fn, fields=["N", "x_L2com"])
        x = onp.asarray(cat.halos["x_L2com"], dtype=onp.float64) + BOXSIZE_FULL / 2.0
        N = onp.asarray(cat.halos["N"], dtype=onp.float64)
        n_halo_particles_total += float(N.sum())
        in_crop = onp.all((x >= 0) & (x < boxsize_core), axis=-1)
        x_crop, N_crop = x[in_crop], N[in_crop]
        n_halo_particles_in_crop += float(N_crop.sum())
        n_halo_count_in_crop += int(in_crop.sum())
        if x_crop.shape[0] > 0:
            w = jnp.asarray(N_crop.reshape(-1, 1))
            mesh = scatter(mesh, jnp.asarray(x_crop), x_crop.shape[0], res_core, boxsize_core,
                          dtype_num=64, worder=2, weight=w)
        if i % 10 == 0 or i == len(halo_files) - 1:
            print(f"  [halo {i+1}/{len(halo_files)}] n_halos={x.shape[0]} "
                 f"N_in_crop={N_crop.sum():.3e}, {time.time()-t0:.1f}s", flush=True)

    print(f"\ndiffuse: n_sample_total(full box)={n_sample_total}  n_field_in_crop={n_field_in_crop}",
         flush=True)
    print(f"halo: n_halo_particles_total(full box)={n_halo_particles_total:.4e}  "
         f"n_halo_particles_in_crop={n_halo_particles_in_crop:.4e}", flush=True)

    # rho_bar from the FULL box's own TRUE total (diffuse, upweighted, + halo, exact) -- NOT the
    # crop's own mean, matching every earlier reduction's own established convention.
    n_true_diffuse_full = n_sample_total / SUBSAMPLE_FRAC
    n_true_total_full = n_true_diffuse_full + n_halo_particles_total
    rho_bar_true = (n_true_total_full / BOXSIZE_FULL ** 3) * (boxsize_core / res_core) ** 3
    delta = onp.asarray(mesh) / rho_bar_true - 1.0
    delta_bar = float(delta.mean())
    print(f"\nrho_bar_true={rho_bar_true:.4f}  delta_bar={delta_bar:.3e}", flush=True)

    # Effective shot noise: diffuse component still shot-noise-limited at the 3%-subsample level;
    # halo component is (to good approximation) shot-noise-FREE in particle-count terms (N is
    # exact), though each halo is still a discrete point mass at its own center -- a DIFFERENT,
    # generally much smaller "halo discreteness" floor (1/n_bar_halo, not 1/(frac*n_bar_particle)),
    # computed here for completeness though expected to be subdominant to the diffuse term at any
    # k probed.
    n_bar_diffuse_true = n_true_diffuse_full / BOXSIZE_FULL ** 3
    n_bar_halo_count_true = (n_halo_count_in_crop / boxsize_core ** 3)  # halo NUMBER density (not mass) in the crop
    P_shot_diffuse = 1.0 / (SUBSAMPLE_FRAC * n_bar_diffuse_true)
    print(f"P_shot (diffuse component, dominant): {P_shot_diffuse:.4e} (Mpc/h)^3", flush=True)
    print(f"n_halos_in_crop={n_halo_count_in_crop} (for reference -- halo-DISCRETENESS floor is a "
         f"separate, smaller effect not folded into P_shot here)", flush=True)

    n_eff_total = int(n_true_total_full)
    onp.savez(cache_path, delta_crop=delta.astype(onp.float32), P_shot=P_shot_diffuse,
             n_eff_total=n_eff_total, n_halo_count_in_crop=n_halo_count_in_crop)
    print(f"saved {cache_path}, {time.time()-t0:.1f}s", flush=True)
    return delta, P_shot_diffuse, n_eff_total


if __name__ == "__main__":
    build_halo_plus_field_ground_truth(force=True)
    print("DONE", flush=True)
