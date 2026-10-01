"""Push the box-size scan (`abacus_res_boxsize_scan_discodj_pm.py`) to its logical limit: the
FULL native Abacus box (RES=576, BOXSIZE=2000 Mpc/h) -- no crop at all, so there is no "missing
large-scale environment" left to blame. RES=144/BOX=500 -> RES=288/BOX=1000 already showed a
sizeable, monotonic r(k) improvement at MATCHED PHYSICAL k with dx held fixed (native
3.4722 Mpc/h throughout) -- this checks whether the trend continues all the way to zero box-size
effect. Reuses the same DiscoDJ-native-PM fast path (no HYP-PM field relaxation needed -- the two
methods already shown to track each other closely).
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacusnbody.data.asdf as abasdf  # noqa: F401
import asdf
from abacusnbody.data.read_abacus import read_asdf
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from abacus_matched_ic_500mpc import (RES_NATIVE_FULL, BOXSIZE_FULL, A_INI, A_END, COSMO_KWARGS,
                                      DENS_PATH, BOX_DIR, Z_LABEL, SUBSAMPLE_FRAC, deconvolve)
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import driver, forcesplit
from hyppm.diagnostics import power_spectrum, cross_power_spectrum


def run_discodj_pm_aliased(delta_ini, cosmo, cosmo_kwargs, q, schedule, res, boxsize, a_ini):
    """Same as discodj_pm_baseline_compare.build_discodj_pm_reference, but forces aliased=True
    (no 3/2-rule dealiasing padding) -- at RES=576 the dealiased default needs an 864^3 padded
    grid and OOMs; aliased=True stays at native 576^3, matching the convention already used
    throughout this session's other Abacus-IC scripts at this exact resolution."""
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize, aliased=True)
    gp, gm = psi_1.reshape(-1, 3), psi_2_ex.reshape(-1, 3)
    x0, pi0 = driver.initial_state(cosmo, q, gp, gm, a_ini)
    n_part = q.shape[0]

    dj_min = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=cosmo_kwargs, precision="double")
    x, pi = x0, pi0
    for n in range(len(schedule["alpha"])):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        psi_mid = x_mid - q
        A_mid = dj_min.evaluate_acceleration(psi_mid, method="pm", antialias=0,
                                             grad_kernel_order=4, laplace_kernel_order=0,
                                             res_pm=res, worder=2, deconvolve=False)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    mesh0 = jnp.zeros((res, res, res), dtype=jnp.float64)
    return scatter(mesh0, x, n_part, res, boxsize, dtype_num=64, worder=2)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_fullbox")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES, BOXSIZE = RES_NATIVE_FULL, BOXSIZE_FULL  # 576, 2000.0 -- the ENTIRE box, native resolution


def build_fullbox_ground_truth(force=False):
    out_path = CACHE_DIR / f"gt_res{RES}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["delta"], float(d["P_shot"]), int(d["n_eff"])

    import glob
    t0 = time.time()
    mesh = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    n_sample_total = 0
    field_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/field_rv_A/*.asdf"))
    for i, fn in enumerate(field_files):
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_FULL / 2.0
        n = pos.shape[0]
        n_sample_total += n
        w = jnp.full((n, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
        mesh = scatter(mesh, jnp.asarray(pos), n, RES, BOXSIZE, dtype_num=64, worder=2, weight=w)
        if i % 10 == 0 or i == len(field_files) - 1:
            print(f"  [field {i+1}/{len(field_files)}] n={n}, {time.time()-t0:.1f}s", flush=True)

    halo_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/halo_info/*.asdf"))
    n_halo_total = 0.0
    for i, fn in enumerate(halo_files):
        cat = CompaSOHaloCatalog(fn, fields=["N", "x_L2com"])
        x = onp.asarray(cat.halos["x_L2com"], dtype=onp.float64) + BOXSIZE_FULL / 2.0
        N = onp.asarray(cat.halos["N"], dtype=onp.float64)
        n_halo_total += float(N.sum())
        if x.shape[0] > 0:
            w = jnp.asarray(N.reshape(-1, 1))
            mesh = scatter(mesh, jnp.asarray(x), x.shape[0], RES, BOXSIZE, dtype_num=64, worder=2,
                          weight=w)
        if i % 10 == 0 or i == len(halo_files) - 1:
            print(f"  [halo {i+1}/{len(halo_files)}] n_halos={x.shape[0]}, {time.time()-t0:.1f}s",
                 flush=True)

    n_true_diffuse = n_sample_total / SUBSAMPLE_FRAC
    n_true_total = n_true_diffuse + n_halo_total
    rho_bar_true = n_true_total / BOXSIZE ** 3 * (BOXSIZE / RES) ** 3
    delta = onp.asarray(mesh) / rho_bar_true - 1.0
    P_shot = 1.0 / (SUBSAMPLE_FRAC * (n_true_diffuse / BOXSIZE ** 3))
    print(f"rho_bar_true={rho_bar_true:.4f}  delta_bar={delta.mean():.3e}  P_shot={P_shot:.4e}  "
         f"n_true_total={n_true_total:.4e}, {time.time()-t0:.1f}s", flush=True)
    onp.savez(out_path, delta=delta.astype(onp.float32), P_shot=P_shot, n_eff=int(n_true_total))
    return delta, P_shot, int(n_true_total)


def main():
    t0 = time.time()
    print(f"=== FULL native box: RES={RES}, BOXSIZE={BOXSIZE:.1f} Mpc/h, dx={BOXSIZE/RES:.4f} -- "
         "no crop, no missing environment at all ===", flush=True)

    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"loaded ic_dens_N576, {time.time()-t0:.1f}s", flush=True)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    delta_ini_bare = jnp.asarray(density_576) / D_i
    del density_576

    dj_grid = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    q = jnp.asarray(onp.asarray(dj_grid.q).reshape(-1, 3))
    print(f"q built, {time.time()-t0:.1f}s", flush=True)

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, 6, dtype_num=64)
    t1 = time.time()
    mesh_pm = run_discodj_pm_aliased(delta_ini_bare, cosmo, COSMO_KWARGS, q, schedule, RES,
                                     BOXSIZE, A_INI)
    delta_final = onp.asarray(mesh_pm) / (RES ** 3 / BOXSIZE ** 3) - 1.0
    print(f"DiscoDJ native PM run @ RES={RES}: {time.time()-t1:.1f}s", flush=True)

    delta_gt, P_shot_gt, n_eff = build_fullbox_ground_truth()
    print(f"ground truth ready, {time.time()-t0:.1f}s", flush=True)

    delta_final_deconv = deconvolve(delta_final, BOXSIZE, RES)
    delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE, RES)

    n_part = RES ** 3
    P_shot_pm = BOXSIZE ** 3 / n_part
    n_bins = RES // 2
    k_c, P_pm, nm1 = power_spectrum(delta_final_deconv, BOXSIZE, n_bins=n_bins)
    _, P_gt, nm2 = power_spectrum(delta_gt_deconv, BOXSIZE, n_bins=n_bins)
    _, C, _ = cross_power_spectrum(delta_final_deconv, delta_gt_deconv, BOXSIZE, n_bins=n_bins)
    P_pm_s = P_pm - P_shot_pm
    P_gt_s = P_gt - P_shot_gt
    r_k = C / onp.sqrt(onp.clip(P_pm_s * P_gt_s, 1e-300, None))
    valid = (nm1 > 0) & (nm2 > 0)

    mask_sci = valid & (k_c <= 0.1)
    mask_07 = valid & (k_c <= 0.7)
    print(f"\n=== FULL BOX RES={RES}, BOXSIZE={BOXSIZE:.0f} Mpc/h ===", flush=True)
    print(f"r(k) k<=0.1 mean={onp.nanmean(r_k[mask_sci]):.4f}  k<=0.7 mean={onp.nanmean(r_k[mask_07]):.4f}",
         flush=True)
    first99 = next((k_c[i] for i in onp.where(valid)[0] if onp.isfinite(r_k[i]) and r_k[i] < 0.99), None)
    first90 = next((k_c[i] for i in onp.where(valid)[0] if onp.isfinite(r_k[i]) and r_k[i] < 0.90), None)
    print(f"first k where r(k)<0.99: {first99}", flush=True)
    print(f"first k where r(k)<0.90: {first90}", flush=True)
    print("\ncompare: RES=144/BOX=500  <0.99@0.0554  <0.90@0.1801", flush=True)
    print("         RES=288/BOX=1000 <0.99@0.0719  <0.90@0.2341", flush=True)

    for i in onp.where(valid)[0][::5]:
        print(f"  k={k_c[i]:.4f}  r={r_k[i]:.4f}  n_modes={nm1[i]}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
