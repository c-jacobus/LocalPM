"""Offset-aware generalization of `abacus_halo_catalog_ground_truth.build_halo_plus_field_ground_
truth`, needed to test a SECOND, independent core placement within the same super-box (that
function always crops from the [0, boxsize_core) corner). Used to check whether the fundamental-
mode r(k) residual found in `abacus_matched_ic_500mpc_openboundary_full2000.py` (k=0.0172, only 17
modes, r~0.97-0.98, P_ratio~0.80-0.83, unmoved by shell width or super-box size) is genuine sample
variance at that low a mode count, or a reproducible bias -- by rerunning the identical dynamics at
a DIFFERENT 500 Mpc/h corner of the SAME real box and comparing.
"""
import time
import glob
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from abacusnbody.data.read_abacus import read_asdf
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
from discodj.core.scatter_and_gather import scatter

BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"
BOXSIZE_FULL = 2000.0
SUBSAMPLE_FRAC = 0.03

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_halo_catalog_ground_truth")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def build_ground_truth_offset(res_core, boxsize_core, offset_mpc, force=False):
    """Same construction as `build_halo_plus_field_ground_truth`, but crops
    `[offset_mpc, offset_mpc+boxsize_core)` on every axis instead of always starting at 0."""
    cache_path = CACHE_DIR / f"halo_plus_field_res{res_core}_box{int(boxsize_core)}_off{int(offset_mpc)}.npz"
    if cache_path.exists() and not force:
        print(f"[cache hit] {cache_path}", flush=True)
        d = onp.load(cache_path)
        return d["delta_crop"], float(d["P_shot"]), int(d["n_eff_total"])

    t0 = time.time()
    mesh = jnp.zeros((res_core,) * 3, dtype=jnp.float64)
    lo_phys, hi_phys = offset_mpc, offset_mpc + boxsize_core

    n_sample_total = 0
    n_field_in_crop = 0
    field_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/field_rv_A/*.asdf"))
    for i, fn in enumerate(field_files):
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_FULL / 2.0
        n = pos.shape[0]
        n_sample_total += n
        in_crop = onp.all((pos >= lo_phys) & (pos < hi_phys), axis=-1)
        pos_crop = pos[in_crop] - lo_phys
        n_crop = pos_crop.shape[0]
        n_field_in_crop += n_crop
        if n_crop > 0:
            w = jnp.full((n_crop, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
            mesh = scatter(mesh, jnp.asarray(pos_crop), n_crop, res_core, boxsize_core, dtype_num=64,
                          worder=2, weight=w)
        if i % 10 == 0 or i == len(field_files) - 1:
            print(f"  [field {i+1}/{len(field_files)}] n_in_crop={n_crop}, {time.time()-t0:.1f}s",
                 flush=True)

    halo_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/halo_info/*.asdf"))
    n_halo_particles_total = 0.0
    n_halo_particles_in_crop = 0.0
    n_halo_count_in_crop = 0
    for i, fn in enumerate(halo_files):
        cat = CompaSOHaloCatalog(fn, fields=["N", "x_L2com"])
        x = onp.asarray(cat.halos["x_L2com"], dtype=onp.float64) + BOXSIZE_FULL / 2.0
        N = onp.asarray(cat.halos["N"], dtype=onp.float64)
        n_halo_particles_total += float(N.sum())
        in_crop = onp.all((x >= lo_phys) & (x < hi_phys), axis=-1)
        x_crop, N_crop = x[in_crop] - lo_phys, N[in_crop]
        n_halo_particles_in_crop += float(N_crop.sum())
        n_halo_count_in_crop += int(in_crop.sum())
        if x_crop.shape[0] > 0:
            w = jnp.asarray(N_crop.reshape(-1, 1))
            mesh = scatter(mesh, jnp.asarray(x_crop), x_crop.shape[0], res_core, boxsize_core,
                          dtype_num=64, worder=2, weight=w)
        if i % 10 == 0 or i == len(halo_files) - 1:
            print(f"  [halo {i+1}/{len(halo_files)}] N_in_crop={N_crop.sum():.3e}, "
                 f"{time.time()-t0:.1f}s", flush=True)

    n_true_diffuse_full = n_sample_total / SUBSAMPLE_FRAC
    n_true_total_full = n_true_diffuse_full + n_halo_particles_total
    rho_bar_true = (n_true_total_full / BOXSIZE_FULL ** 3) * (boxsize_core / res_core) ** 3
    delta = onp.asarray(mesh) / rho_bar_true - 1.0
    print(f"\nrho_bar_true={rho_bar_true:.4f}  delta_bar={float(delta.mean()):.3e}  "
         f"n_field_in_crop={n_field_in_crop}  n_halo_particles_in_crop={n_halo_particles_in_crop:.3e}",
         flush=True)

    n_bar_diffuse_true = n_true_diffuse_full / BOXSIZE_FULL ** 3
    P_shot_diffuse = 1.0 / (SUBSAMPLE_FRAC * n_bar_diffuse_true)
    n_eff_total = int(n_true_total_full)
    onp.savez(cache_path, delta_crop=delta.astype(onp.float32), P_shot=P_shot_diffuse,
             n_eff_total=n_eff_total, n_halo_count_in_crop=n_halo_count_in_crop)
    print(f"saved {cache_path}, {time.time()-t0:.1f}s", flush=True)
    return delta, P_shot_diffuse, n_eff_total
