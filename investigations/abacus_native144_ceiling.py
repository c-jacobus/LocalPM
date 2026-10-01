"""Item 5, step 1 (per direct user critique, promoted above item 3): before attempting the full
whitened-Fourier-coordinate reconstruction at native RES=144/BOX=500 (no upsampling, from
ic_dens_N576 directly -- 576=4*144, 2000=4*500 exactly), verify the FOUNDATION of the whole
argument for promoting this item: does the forward model's own transfer function T(k) stay close
to 1 across the trusted band at THIS resolution, unlike the RES=64/BOX=2000 config where it reached
5.11? This uses `sampler_premise_forward.get_forward` (the SAME machinery the eventual
reconstruction will use, NOT `driver.run_no_split` directly -- so this is the actual, relevant
ceiling for the reconstruction pipeline about to be built, not just a re-confirmation of the
already-known `abacus_matched_ic_500mpc.py` result via a different code path).

Builds a REAL halo tracer field (`delta_halo`), cropped natively to the [0,500)^3 corner at
RES=144, reusing `abacus_bias_layer.py`'s own halo-reading/mass-threshold convention -- needed for
the eventual bias-inference reconstruction at this resolution (this script's own immediate use:
computing the bias-ceiling scan's own r(k)/b1 at this new resolution, to check whether b1 comes
out close to a genuine, resolution-independent value once T(k)~1).
"""
import os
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
from abacus_chunked_highres_compare import fourier_downsample
from hyppm import forcesplit
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_native144")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
DENS_PATH = ("/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/"
            "AbacusSummit_base_c000_ph000/ic_dens_N576.asdf")
Z_LABEL = "z0.200"
BOXSIZE_FULL = 2000.0
RES_NATIVE_FULL = 576

RES = 144
BOXSIZE = 500.0  # native corner crop [0,500)^3, exact division of the 576/2000 native grid
N_P = 6  # matches abacus_matched_ic_500mpc.py's own already-validated convention at this config
MASS_MIN_HMSUN = 20 * 2109081520.453063  # same threshold as abacus_bias_layer.py


def build_delta_true_native144(cosmo):
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    delta_ic = density_576[0:RES, 0:RES, 0:RES].copy()
    del density_576
    D_i = float(forcesplit.growth_D(cosmo, spf.A_INI))
    delta_true = delta_ic / D_i
    print(f"delta_true (native RES=144 corner crop, no upsampling): mean={delta_true.mean():.3e} "
         f"std={delta_true.std():.4f}  D_i={D_i:.6e}", flush=True)
    return jnp.asarray(delta_true)


def build_halo_density_field_cropped(res, boxsize_crop, boxsize_full, z_label, mass_min_hmsun,
                                     force=False):
    out_path = CACHE_DIR / f"halo_delta_res{res}_box{int(boxsize_crop)}_{z_label}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return d["delta_halo"], float(d["n_bar_halo"]), int(d["n_halo_total"])

    t0 = time.time()
    files = sorted(glob.glob(f"{BOX_DIR}/halos/{z_label}/halo_info/halo_info_*.asdf"))
    mesh = jnp.zeros((res,) * 3, dtype=jnp.float64)
    n_halo_total = 0
    n_halo_in_crop = 0
    for i, fn in enumerate(files):
        with asdf.open(fn, lazy_load=True) as af:
            data = af.tree["data"]
            header = af.tree["header"]
            particle_mass = float(header["ParticleMassHMsun"])
            N = onp.asarray(data["N"])
            mass = N.astype(onp.float64) * particle_mass
            keep = mass >= mass_min_hmsun
            pos = (onp.asarray(data["x_L2com"], dtype=onp.float64)[keep] + 0.5) * boxsize_full
        n_halo_total += pos.shape[0]
        in_crop = onp.all((pos >= 0) & (pos < boxsize_crop), axis=-1)
        pos_crop = pos[in_crop]
        n_halo_in_crop += pos_crop.shape[0]
        if pos_crop.shape[0] > 0:
            w = jnp.ones((pos_crop.shape[0], 1), dtype=jnp.float64)
            mesh = scatter(mesh, jnp.asarray(pos_crop), pos_crop.shape[0], res, boxsize_crop,
                          dtype_num=64, worder=2, weight=w)
        if i % 10 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] n_in_crop={pos_crop.shape[0]}, running_total="
                 f"{n_halo_in_crop}, {time.time()-t0:.1f}s", flush=True)

    n_bar_halo = n_halo_in_crop / boxsize_crop ** 3
    rho_bar = float(jnp.mean(mesh))
    delta_halo = onp.asarray(mesh / rho_bar - 1.0)
    print(f"n_halo_in_crop={n_halo_in_crop}  n_bar_halo={n_bar_halo:.4e}  "
         f"delta_bar={delta_halo.mean():.3e}, {time.time()-t0:.1f}s", flush=True)
    onp.savez(out_path, delta_halo=delta_halo.astype(onp.float32), n_bar_halo=n_bar_halo,
             n_halo_total=n_halo_in_crop)
    return delta_halo, n_bar_halo, n_halo_in_crop


def bias_ceiling_scan(delta_matter, delta_halo, boxsize, k_max_list):
    res = delta_matter.shape[0]
    fm = onp.fft.rfftn(onp.asarray(delta_matter))
    fh = onp.fft.rfftn(onp.asarray(delta_halo))
    grid = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kmag = onp.asarray(grid["|k|"])
    results = []
    for k_max in k_max_list:
        mask = (kmag > 0) & (kmag <= k_max)
        Pmm = onp.mean(onp.abs(fm[mask]) ** 2)
        Pmh = onp.mean((fm[mask] * onp.conj(fh[mask])).real)
        Phh = onp.mean(onp.abs(fh[mask]) ** 2)
        b1 = Pmh / Pmm
        r = Pmh / onp.sqrt(Pmm * Phh) if Pmm > 0 and Phh > 0 else onp.nan
        results.append(dict(k_max=float(k_max), b1=float(b1), r=float(r)))
    return results


def main():
    t0 = time.time()
    print(f"=== Item 5 step 1: native RES={RES}/BOX={BOXSIZE} ceiling check "
         f"(sampler_premise_forward pipeline) ===", flush=True)

    patch_abacus_cosmology()
    from discodj import DiscoDJ
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=ABACUS_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)

    delta_true = build_delta_true_native144(cosmo)
    print(f"delta_true ready, {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    forward = spf.get_forward(RES, BOXSIZE, N_P)
    pred_at_truth = onp.asarray(forward(delta_true))
    print(f"forward model built + evaluated, {time.time()-t1:.1f}s  "
         f"(total {time.time()-t0:.1f}s)", flush=True)

    # Real matter field at this native crop -- reuse the already-cached, already-validated
    # abacus_matched_ic_500mpc.py ground truth if present; else build via the field+halo
    # combination this session already established (abacus_halo_catalog_ground_truth.py).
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
    print(f"\n=== Native RES=144/BOX=500 ceiling (k_Nyq={k_nyq:.4f}) ===", flush=True)
    print(f"{'k':>8s} {'k/k_Nyq':>8s} {'r_ceiling':>10s} {'T(k)':>8s} {'P_ratio':>8s}", flush=True)
    for kk, rr, tt, pp in zip(k_c[valid], r_ceiling[valid], T_k, (P_pred[valid]/P_true[valid])):
        print(f"{kk:8.4f} {kk/k_nyq:8.3f} {rr:10.4f} {tt:8.3f} {pp:8.4f}", flush=True)

    mask_sci = valid & (k_c <= 0.1)
    print(f"\nr(k) k<=0.1 mean = {onp.nanmean(r_ceiling[mask_sci]):.4f}  "
         f"(compare: abacus_matched_ic_500mpc.py's own driver.run_no_split result was 0.987)",
         flush=True)
    print(f"max T(k) over the tested range: {T_k.max():.3f}  (compare RES=64/BOX=2000's own 5.11)",
         flush=True)

    # Real halo tracer at this native crop, and its own bias-ceiling scan against the real matter
    # field (analogous to abacus_bias_layer.py, but at this resolution/crop).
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
    with open(RESULTS_DIR / "abacus_native144_ceiling.json", "w") as f:
        json.dump(result, f, indent=2)

    onp.savez(CACHE_DIR / "native144_ceiling_fields.npz",
             delta_true=onp.asarray(delta_true).astype(onp.float32),
             pred_at_truth=pred_at_truth.astype(onp.float32),
             matter_true=matter_true.astype(onp.float32),
             delta_halo=onp.asarray(delta_halo).astype(onp.float32))

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
