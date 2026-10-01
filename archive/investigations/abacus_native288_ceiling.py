"""Per direct user follow-up: "try the conditioned inference on a much higher resolution, like
what we have actually been validating, holding bias and cosmology fixed." Extends the
`abacus_native144_ceiling.py` foundation check to RES=288/BOX=500 using Abacus's own native
`ic_dens_N1152.asdf` (dx=1.736111 Mpc/h, `1152=8*144`, `288=1152/4` -- an exact division, no
upsampling, same convention as the N576->144 crop). Same crop corner ([0,500)^3), same cosmology,
bias, and pipeline as `abacus_native144_ceiling.py` -- ONLY the IC resolution changes, per the
explicit "holding bias and cosmology fixed" instruction.
"""
import time
import json
import glob
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdf

from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid

from hyppm.inference import sampler_premise_forward as spf
from abacus_ic_recovery_test import patch_abacus_cosmology, ABACUS_COSMO_KWARGS
from hyppm import forcesplit
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum
from abacus_native144_ceiling import build_halo_density_field_cropped, bias_ceiling_scan, MASS_MIN_HMSUN

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_native288")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
DENS_PATH = ("/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/"
            "AbacusSummit_base_c000_ph000/ic_dens_N1152.asdf")
Z_LABEL = "z0.200"
BOXSIZE_FULL = 2000.0
RES_NATIVE_FULL = 1152

RES = 288
BOXSIZE = 500.0  # native corner crop [0,500)^3, exact division of the 1152/2000 native grid
N_P = 6


def build_delta_true_native288(cosmo):
    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_1152 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"loaded ic_dens_N1152, shape={density_1152.shape}, {time.time()-t0:.1f}s", flush=True)
    delta_ic = density_1152[0:RES, 0:RES, 0:RES].copy()
    del density_1152
    D_i = float(forcesplit.growth_D(cosmo, spf.A_INI))
    delta_true = delta_ic / D_i
    print(f"delta_true (native RES=288 corner crop, no upsampling): mean={delta_true.mean():.3e} "
         f"std={delta_true.std():.4f}  D_i={D_i:.6e}, {time.time()-t0:.1f}s", flush=True)
    return jnp.asarray(delta_true)


def main():
    t0 = time.time()
    print(f"=== Native RES={RES}/BOX={BOXSIZE} ceiling check (ic_dens_N1152, no upsampling) ===",
         flush=True)

    patch_abacus_cosmology()
    from discodj import DiscoDJ
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=ABACUS_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)

    delta_true = build_delta_true_native288(cosmo)
    print(f"delta_true ready, {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    forward = spf.get_forward(RES, BOXSIZE, N_P)
    pred_at_truth = onp.asarray(forward(delta_true))
    print(f"forward model built + evaluated, {time.time()-t1:.1f}s  "
         f"(total {time.time()-t0:.1f}s)", flush=True)

    from abacus_halo_catalog_ground_truth import build_halo_plus_field_ground_truth
    matter_true, P_shot_gt, n_eff = build_halo_plus_field_ground_truth(res_core=RES,
                                                                       boxsize_core=BOXSIZE)
    matter_true = onp.asarray(matter_true, dtype=onp.float64)
    print(f"real matter ground truth ready, {time.time()-t0:.1f}s", flush=True)

    k_c, r_ceiling, _ = cross_correlation_coefficient(pred_at_truth, matter_true, BOXSIZE, n_bins=16)
    _, P_pred, _ = power_spectrum(pred_at_truth, BOXSIZE, n_bins=16)
    _, P_true, _ = power_spectrum(matter_true, BOXSIZE, n_bins=16)
    valid = (k_c > 0) & (P_true > 0) & (P_pred > 0)
    T_k = onp.sqrt(P_true[valid] / P_pred[valid])

    k_nyq = onp.pi * RES / BOXSIZE
    print(f"\n=== Native RES=288/BOX=500 ceiling (k_Nyq={k_nyq:.4f}) ===", flush=True)
    print(f"{'k':>8s} {'k/k_Nyq':>8s} {'r_ceiling':>10s} {'T(k)':>8s} {'P_ratio':>8s}", flush=True)
    for kk, rr, tt, pp in zip(k_c[valid], r_ceiling[valid], T_k, (P_pred[valid]/P_true[valid])):
        print(f"{kk:8.4f} {kk/k_nyq:8.3f} {rr:10.4f} {tt:8.3f} {pp:8.4f}", flush=True)

    mask_sci = valid & (k_c <= 0.1)
    print(f"\nr(k) k<=0.1 mean = {onp.nanmean(r_ceiling[mask_sci]):.4f}", flush=True)
    print(f"max T(k) over the tested range: {T_k.max():.3f}  "
         f"(compare RES=144/BOX=500's own 1.91, RES=64/BOX=2000's own 5.11)", flush=True)

    delta_halo, n_bar_halo, n_halo = build_halo_density_field_cropped(RES, BOXSIZE, BOXSIZE_FULL,
                                                                      Z_LABEL, MASS_MIN_HMSUN)
    k_max_list = onp.linspace(0.02, k_nyq / 2, 10)
    ceiling_true_b1 = bias_ceiling_scan(matter_true, delta_halo, BOXSIZE, k_max_list)
    ceiling_model_b1 = bias_ceiling_scan(pred_at_truth, delta_halo, BOXSIZE, k_max_list)
    print(f"\n{'k_max':>8s} {'b1(true matter)':>16s} {'b1(model, uncorrected)':>22s} "
         f"{'ratio':>8s}", flush=True)
    for i in range(len(k_max_list)):
        ratio = ceiling_model_b1[i]["b1"] / ceiling_true_b1[i]["b1"]
        print(f"{k_max_list[i]:8.4f} {ceiling_true_b1[i]['b1']:16.4f} "
             f"{ceiling_model_b1[i]['b1']:22.4f} {ratio:8.4f}", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, k_nyq=float(k_nyq),
                 k_centers=k_c[valid].tolist(), r_ceiling=r_ceiling[valid].tolist(),
                 T_k=T_k.tolist(), P_ratio=(P_pred[valid]/P_true[valid]).tolist(),
                 r_sci_mean=float(onp.nanmean(r_ceiling[mask_sci])), T_max=float(T_k.max()),
                 ceiling_true_b1=ceiling_true_b1, ceiling_model_b1=ceiling_model_b1,
                 n_bar_halo=n_bar_halo, n_halo=n_halo)
    with open(RESULTS_DIR / "abacus_native288_ceiling.json", "w") as f:
        json.dump(result, f, indent=2)

    onp.savez(CACHE_DIR / "native288_ceiling_fields.npz",
             delta_true=onp.asarray(delta_true).astype(onp.float32),
             pred_at_truth=pred_at_truth.astype(onp.float32),
             matter_true=matter_true.astype(onp.float32),
             delta_halo=onp.asarray(delta_halo).astype(onp.float32))

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
