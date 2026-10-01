import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from abacus_matched_ic_500mpc import RES, BOXSIZE, A_INI, A_END, COSMO_KWARGS, crop_ic, deconvolve
from abacus_halo_catalog_ground_truth import build_halo_plus_field_ground_truth
from discodj_pm_baseline_compare import build_discodj_pm_reference
from hyppm import driver, forcesplit
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

t0 = time.time()
delta_ic, _, q = crop_ic()
dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
           .with_timetables())
cosmo = dj_cosmo.cosmo
D_i = float(forcesplit.growth_D(cosmo, A_INI))
delta_ini_bare = jnp.asarray(delta_ic) / D_i
q_j = jnp.asarray(q)

delta_gt, P_shot_gt, n_eff = build_halo_plus_field_ground_truth(res_core=RES, boxsize_core=BOXSIZE)
delta_gt_deconv = deconvolve(onp.asarray(delta_gt, dtype=onp.float64), BOXSIZE, RES)
n_part = RES ** 3
P_shot_pm = BOXSIZE ** 3 / n_part

results = {}
for n_p in (6, 16, 32, 64):
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, n_p, dtype_num=64)
    t1 = time.time()
    mesh = build_discodj_pm_reference(delta_ini_bare, cosmo, COSMO_KWARGS, q_j, schedule, RES,
                                      BOXSIZE, A_INI)
    delta_final = onp.asarray(mesh) / (RES ** 3 / BOXSIZE ** 3) - 1.0
    delta_deconv = deconvolve(delta_final, BOXSIZE, RES)
    k_c, P_pm, nm1 = power_spectrum(delta_deconv, BOXSIZE, n_bins=RES // 2)
    _, P_gt, nm2 = power_spectrum(delta_gt_deconv, BOXSIZE, n_bins=RES // 2)
    _, C, _ = cross_power_spectrum(delta_deconv, delta_gt_deconv, BOXSIZE, n_bins=RES // 2)
    P_pm_s = P_pm - P_shot_pm
    P_gt_s = P_gt - P_shot_gt
    r_k = C / onp.sqrt(onp.clip(P_pm_s * P_gt_s, 1e-300, None))
    valid = (nm1 > 0) & (nm2 > 0)
    results[n_p] = (k_c, r_k, valid)
    mask_sci = valid & (k_c <= 0.1)
    mask_07 = valid & (k_c <= 0.7)
    first99 = next((k_c[i] for i in onp.where(valid)[0] if onp.isfinite(r_k[i]) and r_k[i] < 0.99), None)
    first90 = next((k_c[i] for i in onp.where(valid)[0] if onp.isfinite(r_k[i]) and r_k[i] < 0.90), None)
    print(f"N_p={n_p:3d}: r(k) k<=0.1 mean={onp.nanmean(r_k[mask_sci]):.4f}  "
         f"k<=0.7 mean={onp.nanmean(r_k[mask_07]):.4f}  first<0.99: {first99}  first<0.90: {first90}  "
         f"({time.time()-t1:.1f}s)", flush=True)

print(f"\ntotal: {time.time()-t0:.1f}s")
print("DONE")
