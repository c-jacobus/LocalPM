"""Per the critique: the degree-2-in-lambda_disc fit has almost no resolving power at k<0.1,
because lambda_disc ~ k^2 compresses the low-k end into a tiny sliver of the fit variable
((0.1/k_Nyq_half)^2 of the range, ~1% of modes under equal per-mode weighting) -- the "sliver
geometry" pattern, now in the force channel rather than the local prior. Fix tried here: keep the
fit domain (k<=k_Nyq/2) and taper (k_lo=0.18, k_hi=0.35) UNCHANGED, but weight k<0.1 modes ~100x in
the least-squares objective, instead of narrowing the taper (which starves the fit, per the
already-documented negative result). One attempt, per explicit instruction -- if this doesn't move
2.5%, the degree-2 form is the honest limit.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid

from hyppm import forcesplit, hyperbolic, diagnostics
from hyppm.kernelsplit import lambda_disc
from run_no_split_corrected import run_no_split_corrected

RES = 256
RES_PM = 192
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
K_NYQ = onp.pi * RES_PM / BOXSIZE
K_NYQ_HALF = K_NYQ / 2.0
TAU = float(hyperbolic.critical_damping(CS, K_F))

K_LO_FRAC = 0.596831  # k_lo=0.18 at the fiducial config, unchanged
K_HI_FRAC = 1.160505  # k_hi=0.35 at the fiducial config, unchanged
WEIGHT_BOOST = 100.0
WEIGHT_K_THRESH = 0.1


def weighted_refit_composite_ratio(res_pm, boxsize, k_lo_frac, k_hi_frac, weight_k_thresh,
                                   weight_boost):
    dx = boxsize / res_pm
    k_nyq = onp.pi * res_pm / boxsize
    k_lo = k_lo_frac * (k_nyq / 2.0)
    k_hi = k_hi_frac * (k_nyq / 2.0)
    shape = (res_pm,) * 3
    grid = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = onp.broadcast_arrays(*grid["k_vecs"])
    kmag2 = kx ** 2 + ky ** 2 + kz ** 2
    kmag = onp.sqrt(kmag2)

    lam = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], dx))
    sin2_sum = sum(onp.sin(ki * dx) ** 2 for ki in (kx, ky, kz)) / dx ** 2
    with onp.errstate(divide="ignore", invalid="ignore"):
        Fdisc2 = sin2_sum / lam ** 2
        Fideal2 = onp.where(kmag2 > 0, 1.0 / kmag2, 0.0)
        T3d = onp.where(kmag2 > 0, onp.sqrt(Fdisc2 / Fideal2), 1.0)

    mask_fit = (kmag > 0) & (kmag <= k_nyq / 2)
    lam_fit = lam[mask_fit]
    t_fit = T3d[mask_fit]
    kmag_fit = kmag[mask_fit]

    def blend_weight(k):
        t = onp.clip((k - k_lo) / (k_hi - k_lo), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    w_blend = blend_weight(kmag_fit)
    target_refit = (1.0 - w_blend) * (1.0 / t_fit) + w_blend * 1.0

    target_c0pinned = target_refit - 1.0
    design_c0pinned = onp.stack([lam_fit, lam_fit ** 2], axis=-1)

    # NEW: per-mode fit weight, boosting k<weight_k_thresh
    fit_weight = onp.where(kmag_fit < weight_k_thresh, weight_boost, 1.0)
    sqrt_w = onp.sqrt(fit_weight)
    design_w = design_c0pinned * sqrt_w[:, None]
    target_w = target_c0pinned * sqrt_w

    c12, *_ = onp.linalg.lstsq(design_w, target_w, rcond=None)
    return float(1.0), float(c12[0]), float(c12[1])


def measure(c0, c1, c2, label, pos_fft, n_part_tot, cosmo, q, grad_phi_ini, grad_inv_mu2):
    out = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI,
                                 A_END, N_P, cs=CS, tau=TAU, c0=c0, c1=c1, c2=c2, c3=0.0,
                                 apply_correction=True, check_momentum=False)
    pos_corr = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_corr = onp.asarray(scatter(mesh0, jnp.asarray(pos_corr), n_part_tot, RES_PM, BOXSIZE,
                                     dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, jnp.asarray(pos_fft), n_part_tot, RES_PM, BOXSIZE,
                                    dtype_num=64, worder=2))
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_corr, delta_fft, BOXSIZE)
    k_t, p_corr, n_modes_t = diagnostics.power_spectrum(delta_corr, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_corr / p_fft
    for kt_label, kt in [("k<0.1", 0.1), ("k<=k_Nyq/2", K_NYQ_HALF)]:
        mr = (n_modes_r > 0) & (k_r <= kt)
        mt = (n_modes_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mr])) if onp.any(mr) else None
        max_pdev = float(onp.max(onp.abs(t_k[mt] - 1))) if onp.any(mt) else None
        print(f"  [{label}] {kt_label}: max(1-r)={max_1mr:.5f}  max|P_ratio-1|={max_pdev:.5f}",
             flush=True)


def main():
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]
    print(f"IC/LPT ready, {time.time() - t0:.1f}s", flush=True)

    print("=== DISCO-DJ spectral reference ===", flush=True)
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    print(f"reference done, {time.time() - t0:.1f}s", flush=True)

    print(f"\n=== Weighted refit: k<0.{int(WEIGHT_K_THRESH*10)} weighted {WEIGHT_BOOST}x, "
         f"same fit domain (k<=k_Nyq/2) and taper (k_lo=0.18,k_hi=0.35) as default ===",
         flush=True)
    c0, c1, c2 = weighted_refit_composite_ratio(RES_PM, BOXSIZE, K_LO_FRAC, K_HI_FRAC,
                                                WEIGHT_K_THRESH, WEIGHT_BOOST)
    print(f"  coeffs: c0={c0}, c1={c1:.6f}, c2={c2:.6f}  (default was c1=-2.466254, "
         f"c2=-26.197955)", flush=True)
    measure(c0, c1, c2, "weighted100x", pos_fft, n_part_tot, cosmo, q, grad_phi_ini, grad_inv_mu2)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
