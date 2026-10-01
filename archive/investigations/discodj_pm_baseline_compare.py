"""Test our own sampler forward model (`sampler_premise_forward.get_forward`, HYP-PM's own
hyperbolic-residual field solve, `run_no_split_jitted`'s machinery) against DiscoDJ's OWN native
PM force (`evaluate_acceleration(method="pm", grad_kernel_order=4)`) -- "two PM methods" that
should, per direct user expectation, give near-identical power spectra, EVERYTHING else held fixed
(same delta_ini, same 2LPT q/psi_1/psi_2_ex, same BullFrog schedule/step count, same A_INI/A_END).
This is deliberately NOT a comparison against real Abacus N-body data (that comparison has an
already well-documented, expected quasi-N-body small-scale deficit); this one isolates the force-
discretization question alone.

Construction mirrors `abacus_chunked_highres_compare.py`'s own established "DISCO-DJ reference"
pattern (`evaluate_acceleration` is a pure function of particle displacement `psi`, sidestepping
the `with_external_ics`+`with_lpt` "different-boxsize Poisson resolve" trap documented there) --
reused, not re-derived. Unlike that script, both arms here start from the EXACT SAME `x0`/`pi0`
(`driver.initial_state`, called once) and the EXACT SAME BullFrog schedule -- only the per-step
force evaluation differs (HYP-PM's own local-FD hyperbolic-residual solve vs DiscoDJ's own
spectral-gradient PM), the most tightly matched comparison this project has run.

**A separate, real finding surfaced while building this** (see `flag_a_end_mismatch` below):
`sampler_premise_forward.A_END` is a hardcoded module constant (`=1.0`, i.e. z=0), never patched by
`patch_abacus_cosmology()` -- every "late-time" comparison this session's bias-layer track has made
against Abacus's real z=0.2 field (`abacus_bias_layer.py`, `abacus_joint_bias_inference.py`, both
plotting scripts) has been comparing a z=0 PREDICTION against a z=0.2 TRUTH. Flagged with a direct
growth-factor-ratio measurement, not fixed here (fixing it changes the sampler's own scope, a
bigger decision than this diagnostic script should make unilaterally).
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm.inference import sampler_premise_forward as spf
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import driver, forcesplit
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum
from abacus_ic_recovery_test import patch_abacus_cosmology, build_delta_true
from abacus_halo_slab_sample import build_slab_sample

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")

import os
RES = int(os.environ.get("ABACUS_RES", 64))
BOXSIZE = 2000.0
N_P = 4  # match sampler_premise_forward.get_forward's own default used throughout this track
_SUFFIX = "" if RES == 64 else f"_res{RES}"


def flag_a_end_mismatch(cosmo):
    """Quantify (not fix) the z=0-vs-z=0.2 mismatch: how much extra linear growth our own
    forward() applies (a_end=1.0) relative to the epoch matter_true actually is (z=0.2,
    a=1/1.2=0.8333)."""
    a_true = 1.0 / 1.2
    D_end = forcesplit.growth_D(cosmo, spf.A_END)
    D_true = forcesplit.growth_D(cosmo, a_true)
    print(f"[A_END check] sampler evolves to a_end={spf.A_END} (z=0); matter_true is at "
         f"a={a_true:.4f} (z=0.2) -- D(a_end)/D(a_true)={D_end / D_true:.4f} "
         f"({100 * (D_end / D_true - 1):.1f}% extra LINEAR growth applied, uncorrected for)",
         flush=True)


def build_discodj_pm_reference(delta_ini, cosmo, cosmo_kwargs, q, schedule, res, boxsize, a_ini):
    """Same `q`/psi_1/psi_2_ex/initial_state as `sampler_premise_forward.forward`, but stepped
    with DiscoDJ's own native PM force instead of HYP-PM's hyperbolic-residual field solve."""
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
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


def compare(name, field_a, field_b, label_a, label_b, boxsize, n_bins=10):
    k_c, P_a, _ = power_spectrum(onp.asarray(field_a), boxsize, n_bins=n_bins)
    _, P_b, _ = power_spectrum(onp.asarray(field_b), boxsize, n_bins=n_bins)
    _, r_k, _ = cross_correlation_coefficient(onp.asarray(field_a), onp.asarray(field_b), boxsize,
                                              n_bins=n_bins)
    print(f"\n[{name}] {label_a} vs {label_b}:", flush=True)
    for i in range(len(k_c)):
        print(f"  k={k_c[i]:.4f}  r={r_k[i]:.4f}  P_a={P_a[i]:.4e}  P_b={P_b[i]:.4e}  "
             f"P_a/P_b={P_a[i] / P_b[i]:.4f}", flush=True)
    return dict(k=k_c.tolist(), P_a=P_a.tolist(), P_b=P_b.tolist(), r=r_k.tolist())


def main():
    t0 = time.time()
    print("=== Two PM methods, same IC: HYP-PM (ours) vs DiscoDJ native PM ===", flush=True)
    patch_abacus_cosmology()

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=spf.COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    flag_a_end_mismatch(cosmo)

    delta_true = build_delta_true(RES, cosmo)
    forward = spf.get_forward(RES, BOXSIZE, N_P)
    q = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=spf.COSMO_KWARGS, precision="double").q
    )).reshape(-1, 3)
    schedule = driver.bullfrog_schedule(cosmo, spf.A_INI, spf.A_END, N_P, dtype_num=64)

    print(f"\n--- forward-evolving delta_true through BOTH PM methods (N_P={N_P}, "
         f"a_ini={spf.A_INI:.4f}, a_end={spf.A_END}) ---", flush=True)
    t1 = time.time()
    pred_ours = onp.asarray(forward(delta_true))
    print(f"ours (HYP-PM hyperbolic-residual): {time.time() - t1:.1f}s", flush=True)
    t1 = time.time()
    pred_discodj = onp.asarray(build_discodj_pm_reference(delta_true, cosmo, spf.COSMO_KWARGS, q,
                                                          schedule, RES, BOXSIZE, spf.A_INI))
    print(f"DiscoDJ native PM: {time.time() - t1:.1f}s", flush=True)

    result_main = compare("delta_true: ours vs DiscoDJ-PM", pred_ours, pred_discodj,
                         "ours", "discodj_pm", BOXSIZE)

    # Also run the recovered posterior-mean IC through DiscoDJ's own PM, for direct comparison
    # against the figures already generated (matter_pred = forward(post_mean) vs matter_true).
    chain = onp.load(CACHE_DIR / f"joint_bias_chain{_SUFFIX}.npz")
    post_mean = jnp.asarray(chain["post_mean"].astype(onp.float64))
    matter_true = chain["matter_true"].astype(onp.float64)
    t1 = time.time()
    pred_discodj_postmean = onp.asarray(build_discodj_pm_reference(post_mean, cosmo,
                                                                   spf.COSMO_KWARGS, q, schedule,
                                                                   RES, BOXSIZE, spf.A_INI))
    print(f"DiscoDJ native PM (post_mean IC): {time.time() - t1:.1f}s", flush=True)
    result_postmean = compare("post_mean: DiscoDJ-PM vs Abacus true (z=0.2, uncorrected epoch)",
                             pred_discodj_postmean, matter_true, "discodj_pm(post_mean)",
                             "abacus_true_z0.2", BOXSIZE)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, a_ini=spf.A_INI, a_end=spf.A_END,
                 delta_true_vs_discodj=result_main, discodj_postmean_vs_abacus=result_postmean)
    with open(RESULTS_DIR / f"discodj_pm_baseline_compare{_SUFFIX}.json", "w") as f:
        json.dump(result, f, indent=2)
    onp.savez(CACHE_DIR / f"discodj_pm_baseline_compare{_SUFFIX}.npz",
             delta_true=onp.asarray(delta_true).astype(onp.float32),
             pred_ours=pred_ours.astype(onp.float32),
             pred_discodj=pred_discodj.astype(onp.float32),
             pred_discodj_postmean=pred_discodj_postmean.astype(onp.float32),
             matter_true=matter_true.astype(onp.float32))

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
