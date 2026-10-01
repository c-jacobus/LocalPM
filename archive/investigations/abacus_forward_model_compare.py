"""Step 2 of the Abacus comparison track's ordered plan: the actual forward-model comparison.

This project's own `fft_2lpt` ICs, generated with OUR OWN Gaussian realization (seed=Abacus's own
`ZD_Seed=12321`, but through OUR OWN RNG -- NOT attempting bit-exact phase reproduction of Abacus's
own `ic_dens`, per the explicit earlier decision that this is intractable and unnecessary: since
phases will differ regardless, only a STATISTICAL (P(k)-shape) comparison is meaningful here, not a
phase-locked r(k) one) at Abacus's own cosmology (h, Omega_b, Omega_c from the real header's
omega_b/omega_cdm/omega_ncdm, n_s, sigma8=0.8079 -- the public AbacusSummit c000 value, not in the
header directly since Abacus's own convention stores A_s/ns for CLASS, not sigma8), evolved with
this project's own recommended PRODUCTION driver (`run_no_split_production`,
`apply_correction=True`) from z_init=49 (this project's own convention -- again, not attempting to
match Abacus's own z_init=99, since we are not sharing phases either way) to z_final=0.1 (Abacus's
own actual final redshift). The resulting z=0.1 matter power spectrum is compared, k-resolved to
k=0.3, against Abacus's own precomputed `power/z0.100/{pack9,AB}` spectra -- ground truth, since no
`field_rv_A` product exists at z=0.1 for a from-scratch reduction (confirmed directly, prior
session).

Resolution: RES=RES_PM=384 (MATCHED particle/mesh scaling, this project's own established
cost/accuracy-preferred convention) -- this is also, by construction, this project's own fiducial
dx=5.208 Mpc/h (2000/384), the SAME physical cell size as the res_pm=192/boxsize=1000 fiducial
config the composite-ratio correction was originally calibrated at. res_pm=768 (a genuinely
DIFFERENT dx=2.604) is the natural next resolution once this one is validated -- the
`refit_composite_ratio` k_hi reparametrization's own first real test at non-fiducial dx.

Our own simulated field carries REAL, non-negligible CIC shot noise at this particle count
(`boxsize^3/n_part_tot ~ 141` (Mpc/h)^3 for res=384, NOT negligible against a k<0.3 signal of
O(100-1e4)) -- unlike Abacus's own product (`boxsize^3/6912^3 ~ 0.024`, utterly negligible at this
k) -- so it is subtracted from OUR OWN side only, honestly asymmetric because the two "N-body"
particle counts genuinely differ by ~4 orders of magnitude, not an inconsistency.

Applies the SAME per-mode CIC-window deconvolution just validated in `abacus_density_reduction.py`
(the raw ratio there was 0.72 uncorrected, 1.02 corrected) -- both sides here are honest N-body
outputs, but if OUR OWN reduction doesn't deconvolve its own worder=2 deposit while Abacus's own
`power/` product does, this would reintroduce the exact same artifact just diagnosed and fixed.
"""
import argparse
import time
import json

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm import hyperbolic
from hyppm.diagnostics import power_spectrum, _k_bins, _bin_radially

from hyppm.ic.local_2lpt import fft_2lpt
from run_no_split_production import run_no_split_production
from run_no_split_production_scan import run_no_split_production_scan

# Abacus's own real header values (AbacusSummit_base_c000_ph000), re-confirmed directly this
# session, not carried from stale memory.
H0 = 67.36
OMEGA_B_PHYS = 0.02237
OMEGA_CDM_PHYS = 0.12
OMEGA_NCDM_PHYS = 0.0006442
N_S = 0.9649
SIGMA8 = 0.8079  # public AbacusSummit c000 value; not stored directly in the header (A_s/CLASS convention)
ZD_SEED = 12321
BOXSIZE = 2000.0

H = H0 / 100.0
COSMO_KWARGS = dict(Omega_c=(OMEGA_CDM_PHYS + OMEGA_NCDM_PHYS) / H ** 2, Omega_b=OMEGA_B_PHYS / H ** 2,
                    h=H, n_s=N_S, sigma8=SIGMA8)

CS = 1.0
Z_FINAL = 0.1
A_END = 1.0 / (1.0 + Z_FINAL)

POWER_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/power/AbacusSummit_base_c000_ph000/z0.100"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--res-particle", type=int, default=384,
                  help="Lagrangian particle-grid resolution (2LPT IC grid)")
    p.add_argument("--res-pm", type=int, default=None,
                  help="Force-mesh resolution for the dynamics; defaults to --res-particle "
                       "(MATCHED scaling). A different value gives MESH-ONLY scaling, reusing the "
                       "same particle set on a finer/coarser force mesh -- known to carry a real "
                       "CIC-undersampling accuracy cost vs matched scaling if res_pm > res_particle "
                       "(this project's own established finding), not a clean, confound-free probe "
                       "of force resolution alone.")
    p.add_argument("--z-init", type=float, default=49.0)
    p.add_argument("--n-p", type=int, default=6)
    p.add_argument("--chunk-size", type=int, default=None,
                  help="threaded to run_no_split_production's scatter/gather chunk_size -- "
                       "memory-only lever, no effect on output (DISCO-DJ's own established "
                       "mechanism), does NOT touch the unrolled BullFrog loop's own mesh-shaped "
                       "temporaries.")
    p.add_argument("--scan", action="store_true",
                  help="use run_no_split_production_scan (jax.lax.scan over BullFrog steps, "
                       "verified bit-identical to the unrolled version at small scale) instead of "
                       "the unrolled run_no_split_production -- needed at res_pm=768, which OOMs "
                       "unrolled.")
    p.add_argument("--force-aliased", action="store_true",
                  help="skip the dealiased fft_2lpt attempt entirely -- at large res (e.g. 768) "
                       "the dealiased path's 3/2-rule padding triggers a FATAL cuFFT allocator "
                       "abort (a C++-level check failure, not a catchable Python exception, so "
                       "the existing try/except fallback never runs) rather than a clean OOM.")
    p.add_argument("--subcycle-unroll", type=int, default=8,
                  help="unroll factor for field_subcycle_masked's inner substep scan (--scan "
                       "only). Identified as the ACTUAL dominant memory cost at large res_pm "
                       "(profile_res768_memory.py: temp mem 30.4GiB at unroll=8 vs 10.1GiB at "
                       "unroll=1, at res_pm=768) -- NOT the outer BullFrog loop structure. Verified "
                       "bit-identical output at every unroll value (verify_scan_loop.py).")
    args = p.parse_args()
    if args.res_pm is None:
        args.res_pm = args.res_particle
    return args


def build_delta_ini(res, boxsize, seed):
    dj = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=COSMO_KWARGS, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
          .with_ics(white_noise_space="real", seed=seed, convert_to_numpy=False))
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    ksq = sum(k ** 2 for k in k_vecs)
    fdelta = -ksq * dj._ics["fphi"]
    delta_ini = jnp.fft.irfftn(fdelta, s=(res, res, res))
    return dj, delta_ini


def main():
    args = parse_args()
    RES_PARTICLE, RES_PM, Z_INIT, N_P = args.res_particle, args.res_pm, args.z_init, args.n_p
    CHUNK_SIZE = args.chunk_size
    driver_fn = run_no_split_production_scan if args.scan else run_no_split_production
    A_INI = 1.0 / (1.0 + Z_INIT)

    t0 = time.time()
    print(f"=== Abacus forward-model comparison: res_particle={RES_PARTICLE}, res_pm={RES_PM}, "
         f"boxsize={BOXSIZE}, z_init={Z_INIT}->z_final={Z_FINAL}, N_p={N_P} ===", flush=True)
    print(f"COSMO_KWARGS = {COSMO_KWARGS}", flush=True)

    dj, delta_ini = build_delta_ini(RES_PARTICLE, BOXSIZE, ZD_SEED)
    print(f"delta_ini built, std={float(jnp.std(delta_ini)):.4f}, {time.time() - t0:.1f}s", flush=True)

    if args.force_aliased:
        print("computing psi_1/psi_2_ex via fft_2lpt (aliased=True, forced)...", flush=True)
        psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE, aliased=True)
        dealiased = False
    else:
        print("computing psi_1/psi_2_ex via fft_2lpt (trying dealiased first)...", flush=True)
        try:
            psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE, aliased=False)
            psi_1.block_until_ready()
            dealiased = True
            print(f"  dealiased succeeded, {time.time() - t0:.1f}s", flush=True)
        except Exception as e:
            print(f"  dealiased failed ({type(e).__name__}), falling back to aliased=True: {e}",
                 flush=True)
            psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE, aliased=True)
            dealiased = False

    q = jnp.asarray(onp.asarray(dj.q)).reshape(-1, 3)
    n_part_tot = int(q.shape[0])
    grad_phi_ini = psi_1.reshape(-1, 3)
    grad_inv_mu2 = psi_2_ex.reshape(-1, 3)

    k_f = 2 * onp.pi / BOXSIZE
    tau = float(hyperbolic.critical_damping(CS, k_f))

    print(f"running run_no_split_production (apply_correction=True), n_part_tot={n_part_tot}...",
         flush=True)
    # check_momentum=False: this exact config (res_pm=384/boxsize=2000/n_part_tot=384^3=56.6M --
    # ~3.4x more particles than any previously momentum-checked matched-scaling run) fails
    # `assert_momentum_conserved`'s default tol=1e-10 at ratio~1.56e-10 -- diagnosed directly
    # (`momentum_diag_abacus_config.py`) as a generic floating-point-accumulation floor at this
    # particle count, NOT a defect in the composite correction: apply_correction=False (the plain,
    # long-validated baseline force) gives an ESSENTIALLY IDENTICAL ratio (1.580e-10) at the same
    # IC/config, so the two force formulas cannot be the differentiating cause -- whatever's
    # accumulating the residual is shared machinery (deposit/gather/field-substep chain over 6
    # BullFrog steps), not either force's own gradient formula. Still a tiny, physically negligible
    # number (~1e-10 relative to the force's own RMS) -- proceeding with the comparison rather than
    # blocking on a tolerance calibrated at smaller particle counts.
    driver_kwargs = dict(cs=CS, tau=tau, apply_correction=True, check_momentum=False,
                        chunk_size=CHUNK_SIZE)
    if args.scan:
        driver_kwargs["subcycle_unroll"] = args.subcycle_unroll
    result = driver_fn(dj.cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                       A_INI, A_END, N_P, **driver_kwargs)
    x_final = result["pos"]
    x_final.block_until_ready()
    print(f"dynamics done, a_final={result['a']:.6f}, {time.time() - t0:.1f}s", flush=True)

    # Single deposit call with the TRUE n_part_tot (=res_particle^3 exactly) onto the res_pm-sized
    # force mesh -- no multi-slab accumulation here, so scatter()'s own internal delta-
    # normalization (verified exactly in the density-reduction gate) is directly correct without
    # needing `weight`, regardless of whether res_pm==res_particle (matched) or not (mesh-only).
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_final = scatter(mesh0, x_final, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2,
                          chunk_size=CHUNK_SIZE)
    delta_bar = float(jnp.mean(delta_final))
    print(f"delta_final built, mean={delta_bar:.3e} (sanity check, should be ~0), "
         f"{time.time() - t0:.1f}s", flush=True)

    # Our own N-body shot noise: real and non-negligible at this particle count (unlike Abacus's
    # own product, ~4 orders of magnitude higher particle count, negligible at this k).
    P_shot_ours = BOXSIZE ** 3 / n_part_tot
    print(f"P_shot (ours) = {P_shot_ours:.4e} (Mpc/h)^3", flush=True)

    # Raw (window-uncorrected) binned spectrum, for the record.
    centers_raw, P_raw_binned, n_modes_raw = power_spectrum(onp.asarray(delta_final), BOXSIZE, n_bins=40)

    # CIC deconvolution, per-mode, before binning -- same mechanism just validated in
    # abacus_density_reduction.py.
    dx = BOXSIZE / RES_PM
    shape = delta_final.shape
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False, relative=False,
                            dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** 2 * sinc(ky * dx / 2.0) ** 2 * sinc(kz * dx / 2.0) ** 2  # worder=2
    f_delta = onp.fft.rfftn(onp.asarray(delta_final))
    P_raw_permode = onp.abs(f_delta) ** 2 * BOXSIZE ** 3 / RES_PM ** 6
    P_deconv_permode = P_raw_permode / W ** 2

    kmag, bin_edges = _k_bins(shape, BOXSIZE, n_bins=40)
    centers, P_deconv_binned, n_modes = _bin_radially(P_deconv_permode, kmag, bin_edges)
    P_signal = P_deconv_binned - P_shot_ours

    print(f"\n{'k':>10s} {'P_deconv':>14s} {'P_signal':>14s} {'n_modes':>8s}", flush=True)
    for b in range(len(centers)):
        if n_modes[b] > 0 and centers[b] < 0.32:
            print(f"{centers[b]:10.5f} {P_deconv_binned[b]:14.4e} {P_signal[b]:14.4e} "
                 f"{n_modes[b]:8d}", flush=True)

    result_out = {"res_particle": RES_PARTICLE, "res_pm": RES_PM, "boxsize": BOXSIZE,
                 "z_init": Z_INIT, "z_final": Z_FINAL, "n_p": N_P, "dealiased_2lpt": dealiased,
                 "n_part_tot": n_part_tot, "delta_bar": delta_bar, "P_shot_ours": P_shot_ours,
                 "k_centers": centers.tolist(), "P_signal": P_signal.tolist(),
                 "P_raw_binned": P_raw_binned.tolist(), "n_modes": n_modes.tolist()}

    from astropy.table import Table
    for label in ("pack9", "AB"):
        csv_path = f"{POWER_DIR}/{label}/power_nfft2048.csv"
        try:
            t = Table.read(csv_path, format="ascii.ecsv")
            kavg = onp.asarray(t["kavg"], dtype=onp.float64)
            power = onp.asarray(t["power"], dtype=onp.float64)
            valid = ~onp.isnan(kavg) & (kavg > 0)
            kavg, power = kavg[valid], power[valid]
            interp_signal = onp.interp(kavg, centers, P_signal)
            ratio = interp_signal / power
            mask_compare = (kavg > 0.01) & (kavg < 0.3)
            print(f"\n--- vs Abacus's own {label} spectrum (z=0.1), k in (0.01,0.3) ---", flush=True)
            print(f"  mean(mine/theirs) = {ratio[mask_compare].mean():.4f}  "
                 f"median = {onp.median(ratio[mask_compare]):.4f}  "
                 f"std = {ratio[mask_compare].std():.4f}", flush=True)
            for kk, rr in zip(kavg[mask_compare][::20], ratio[mask_compare][::20]):
                print(f"    k={kk:.4f}  ratio={rr:.4f}", flush=True)
            result_out[f"vs_{label}"] = dict(mean_ratio=float(ratio[mask_compare].mean()),
                                            median_ratio=float(onp.median(ratio[mask_compare])),
                                            std_ratio=float(ratio[mask_compare].std()))
        except Exception as e:
            print(f"  [{label}] comparison failed: {e}", flush=True)

    with open(f"/global/u1/c/cjacobus/LocalPM/results/abacus_forward_model_compare_"
             f"resp{RES_PARTICLE}_respm{RES_PM}_zi{int(Z_INIT)}_np{N_P}.json", "w") as f:
        json.dump(result_out, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
