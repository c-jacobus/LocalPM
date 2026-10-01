"""Third clean ablation in the r(k)-decline chase (after IC-level phase check and the DiscoDJ-
native-PM cross-check, both of which ruled out IC generation and HYP-PM's own force architecture as
the cause; an N_p sweep 6->64 also ruled out time-integration coarseness -- see
`abacus_ic_phase_check_full_k.py`, `abacus_matched_ic_500mpc_discodj_pm_compare.py`,
`np_sweep_test.py`). This one checks force/mass-resolution and box-size jointly: does a native
(no-upsampling), 2x-larger-box, 2x-finer-mesh crop (RES=288, BOXSIZE=1000 Mpc/h -- still an EXACT
division of Abacus's own N576/2000 Mpc/h grid, `576=2*288`, `2000=2*1000`, no resampling artifacts)
show the SAME r(k)-decline crossing points as the RES=144/BOXSIZE=500 test, or does it improve?
Uses the fast DiscoDJ-native-PM path (~1 min at this resolution) rather than the full HYP-PM
hyperbolic solve, since the point here is isolating resolution/box-size, not the force method
(already shown to barely matter between the two methods).
"""
import time
import gc
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacusnbody.data.asdf as abasdf  # noqa: F401
import asdf

from discodj import DiscoDJ

from abacus_matched_ic_500mpc import (RES_NATIVE_FULL, BOXSIZE_FULL, DX, Z_INIT, A_INI, Z_FINAL,
                                      A_END, COSMO_KWARGS, DENS_PATH, deconvolve)
from abacus_halo_catalog_ground_truth import build_halo_plus_field_ground_truth
from discodj_pm_baseline_compare import build_discodj_pm_reference
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import driver, forcesplit
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

RES2 = RES_NATIVE_FULL // 2  # 288
BOXSIZE2 = RES2 * DX  # exactly 1000.0 Mpc/h
CACHE_DIR2 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_res288_box1000")
CACHE_DIR2.mkdir(parents=True, exist_ok=True)


def crop_ic_res288():
    out_path = CACHE_DIR2 / f"ic_crop_res{RES2}.npz"
    if out_path.exists():
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["delta_crop"], d["q"]
    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    delta_crop = density_576[0:RES2, 0:RES2, 0:RES2].copy()
    del density_576
    gc.collect()
    dj_grid = DiscoDJ(dim=3, res=RES2, boxsize=BOXSIZE2, cosmo=COSMO_KWARGS, precision="double")
    q = onp.asarray(dj_grid.q).reshape(-1, 3)
    onp.savez(out_path, delta_crop=delta_crop, q=q)
    print(f"built+saved {out_path}, {time.time()-t0:.1f}s", flush=True)
    return delta_crop, q


def main():
    t0 = time.time()
    print(f"=== Resolution/box-size scan: RES={RES2}, BOXSIZE={BOXSIZE2:.1f} Mpc/h (native, no "
         f"upsampling) vs the established RES=144/BOX=500 result ===", flush=True)

    delta_ic, q = crop_ic_res288()
    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE2, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    delta_ini_bare = jnp.asarray(delta_ic) / D_i
    q_j = jnp.asarray(q)

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, 6, dtype_num=64)
    t1 = time.time()
    mesh_pm = build_discodj_pm_reference(delta_ini_bare, cosmo, COSMO_KWARGS, q_j, schedule, RES2,
                                         BOXSIZE2, A_INI)
    delta_final = onp.asarray(mesh_pm) / (RES2 ** 3 / BOXSIZE2 ** 3) - 1.0
    print(f"DiscoDJ native PM run @ RES={RES2}: {time.time()-t1:.1f}s", flush=True)

    delta_gt, P_shot_gt, n_eff = build_halo_plus_field_ground_truth(res_core=RES2, boxsize_core=BOXSIZE2)
    print(f"ground truth ready, {time.time()-t0:.1f}s", flush=True)

    delta_final_deconv = deconvolve(delta_final, BOXSIZE2, RES2)
    delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE2, RES2)

    n_part = RES2 ** 3
    P_shot_pm = BOXSIZE2 ** 3 / n_part
    n_bins = RES2 // 2
    k_c, P_pm, nm1 = power_spectrum(delta_final_deconv, BOXSIZE2, n_bins=n_bins)
    _, P_gt, nm2 = power_spectrum(delta_gt_deconv, BOXSIZE2, n_bins=n_bins)
    _, C, _ = cross_power_spectrum(delta_final_deconv, delta_gt_deconv, BOXSIZE2, n_bins=n_bins)
    P_pm_s = P_pm - P_shot_pm
    P_gt_s = P_gt - P_shot_gt
    r_k = C / onp.sqrt(onp.clip(P_pm_s * P_gt_s, 1e-300, None))
    valid = (nm1 > 0) & (nm2 > 0)

    mask_sci = valid & (k_c <= 0.1)
    mask_07 = valid & (k_c <= 0.7)
    print(f"\n=== RES={RES2}, BOXSIZE={BOXSIZE2:.0f} Mpc/h, dx={DX:.4f} (SAME dx as the RES=144 "
         f"test -- this changes BOX SIZE and mesh resolution together relative to the k range, "
         f"but crucially the physical FORCE resolution dx is identical) ===", flush=True)
    print(f"r(k) k<=0.1 mean={onp.nanmean(r_k[mask_sci]):.4f}  k<=0.7 mean={onp.nanmean(r_k[mask_07]):.4f}",
         flush=True)
    first99 = next((k_c[i] for i in onp.where(valid)[0] if onp.isfinite(r_k[i]) and r_k[i] < 0.99), None)
    first90 = next((k_c[i] for i in onp.where(valid)[0] if onp.isfinite(r_k[i]) and r_k[i] < 0.90), None)
    print(f"first k where r(k)<0.99: {first99}", flush=True)
    print(f"first k where r(k)<0.90: {first90}", flush=True)
    print("\n(compare to RES=144/BOX=500's own DiscoDJ-PM curve: <0.99 at k=0.0554, <0.90 at "
         "k=0.1801)", flush=True)

    for i in onp.where(valid)[0][::3]:
        print(f"  k={k_c[i]:.4f}  r={r_k[i]:.4f}  n_modes={nm1[i]}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
