"""Follow-up to `discodj_pm_baseline_compare.py`'s Test 1 (ours vs DiscoDJ-PM, same delta_true):
found a real, non-monotonic ~5-16% amplitude-only gap (r(k)~1.00 throughout) between our own
sampler forward model and DiscoDJ's own native PM. `sampler_premise_forward.py`'s own force
pipeline (`run_no_split_jitted._build_jitted_loop`) has NO `apply_correction` reference at all --
it is the UNCORRECTED baseline `driver.run_no_split` predates its own composite-ratio fix. This
tests directly whether `driver.run_no_split(apply_correction=True)` (already validated, already
the RECOMMENDED setting for accuracy-sensitive work) closes the gap at THIS specific, much coarser
config (RES=64/BOXSIZE=2000/N_P=4) than the fiducial RES_PM=192 configuration the correction was
originally validated at -- reusing the EXACT same q/psi_1/psi_2_ex already built for Test 1's own
DiscoDJ-PM comparison, so all three (ours-uncorrected, run_no_split-uncorrected as a sanity check,
run_no_split-corrected) are driven by the identical initial state.
"""
import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm.inference import sampler_premise_forward as spf
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import driver, hyperbolic
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum
from abacus_ic_recovery_test import patch_abacus_cosmology, build_delta_true

RES = 64
BOXSIZE = 2000.0
N_P = 4
CACHE_DIR = "/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres"


def main():
    t0 = time.time()
    patch_abacus_cosmology()
    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=spf.COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    delta_true = build_delta_true(RES, cosmo)

    q = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=spf.COSMO_KWARGS, precision="double").q
    )).reshape(-1, 3)
    psi_1, psi_2_ex = fft_2lpt(delta_true, BOXSIZE)
    gp, gm = psi_1.reshape(-1, 3), psi_2_ex.reshape(-1, 3)

    k_f = 2 * onp.pi / BOXSIZE
    tau = float(hyperbolic.critical_damping(1.0, k_f))
    n_part_tot = q.shape[0]

    def deposit(pos):
        from discodj.core.scatter_and_gather import scatter
        mesh0 = jnp.zeros((RES, RES, RES), dtype=jnp.float64)
        return scatter(mesh0, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2)

    print("--- run_no_split, apply_correction=False (sanity check vs sampler's own forward) ---",
         flush=True)
    t1 = time.time()
    out_false = driver.run_no_split(cosmo, q, gp, gm, BOXSIZE, RES, spf.A_INI, spf.A_END, N_P,
                                    cs=1.0, tau=tau, check_momentum=False)
    pred_uncorrected = onp.asarray(deposit(out_false["pos"]))
    print(f"{time.time() - t1:.1f}s", flush=True)

    print("--- run_no_split, apply_correction=True ---", flush=True)
    t1 = time.time()
    out_true = driver.run_no_split(cosmo, q, gp, gm, BOXSIZE, RES, spf.A_INI, spf.A_END, N_P,
                                   cs=1.0, tau=tau, check_momentum=False, apply_correction=True)
    pred_corrected = onp.asarray(deposit(out_true["pos"]))
    print(f"{time.time() - t1:.1f}s", flush=True)

    chain = onp.load(f"{CACHE_DIR}/discodj_pm_baseline_compare.npz")
    pred_ours_sampler = chain["pred_ours"].astype(onp.float64)
    pred_discodj = chain["pred_discodj"].astype(onp.float64)

    for name, field in [("run_no_split (apply_correction=False)", pred_uncorrected),
                       ("run_no_split (apply_correction=True)", pred_corrected)]:
        k_c, P_a, _ = power_spectrum(field, BOXSIZE, n_bins=10)
        _, P_b, _ = power_spectrum(pred_discodj, BOXSIZE, n_bins=10)
        _, r_k, _ = cross_correlation_coefficient(field, pred_discodj, BOXSIZE, n_bins=10)
        print(f"\n[{name}] vs DiscoDJ-PM:", flush=True)
        for i in range(len(k_c)):
            print(f"  k={k_c[i]:.4f}  r={r_k[i]:.4f}  P_ratio={P_a[i] / P_b[i]:.4f}", flush=True)

    # Sanity: does run_no_split(apply_correction=False) actually reproduce the sampler's own
    # forward(delta_true) output? (Different code path -- run_no_split_jitted vs driver.run_no_split
    # -- but should be mathematically identical: same schedule, same force, same tau convention.)
    _, r_sanity, _ = cross_correlation_coefficient(pred_uncorrected, pred_ours_sampler, BOXSIZE,
                                                    n_bins=10)
    k_c, P_u, _ = power_spectrum(pred_uncorrected, BOXSIZE, n_bins=10)
    _, P_s, _ = power_spectrum(pred_ours_sampler, BOXSIZE, n_bins=10)
    print("\n[sanity] run_no_split(False) vs sampler's own forward(delta_true):", flush=True)
    for i in range(len(k_c)):
        print(f"  k={k_c[i]:.4f}  r={r_sanity[i]:.4f}  P_ratio={P_u[i] / P_s[i]:.4f}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
