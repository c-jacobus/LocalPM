"""Proof-of-concept static test of telescoping bands (per the conversation's option (a)): split
G_long into TWO bands instead of one, each represented on its OWN appropriately-sized coarse mesh,
and check whether the combined reconstruction beats a single-band coarse mesh at comparable cost.

Current production G_long(q^2) [q^2 = -lambda_disc, matching hyppm's own screened convention] is
already a single telescoping band with mu_0=0 (unscreened base) and mu_1=mu (the short/long
boundary): G_long = -[1/q^2 - 1/(q^2+mu_1^2)]. Split further with an intermediate mu_0 = mu_1/2:

    Band_A(q^2) = 1/(q^2+mu_1^2) - 1/(q^2+mu_0^2)   [decays k^-4 between mu_0 and mu_1's scales,
                                                       needs resolution matched to mu_1 -- same
                                                       mesh as the current single-band test]
    Band_B(q^2) = 1/(q^2+mu_0^2) - 1/q^2             [decays k^-4 too, but concentrated at an even
                                                       LONGER range (mu_0 = mu_1/2), representable
                                                       on an even COARSER mesh]
    Band_A + Band_B = 1/(q^2+mu_1^2) - 1/q^2 = -G_long  -- recombines exactly (checked below)

Static, single z=0 snapshot -- decisive proof of concept before committing multiple days to a full
production telescoping implementation.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import kernelsplit

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
RES_A = 48    # band A's own coarse mesh (matches the current single-band test)
RES_B = 12    # band B's own, coarser mesh (4x coarser than band A, matching mu_0=mu_1/4's longer range)
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX_FINE = BOXSIZE / RES_PM
MU_1 = 1.0 / (4.0 * DX_FINE)
MU_0 = MU_1 / 4.0
N_BINS = 10
K_F = 2 * onp.pi / BOXSIZE


def full_k_vecs(res, boxsize):
    freqs = jnp.fft.fftfreq(res, d=boxsize / res) * 2 * jnp.pi
    shape_for = lambda ax: tuple(res if a == ax else 1 for a in range(3))
    return [freqs.reshape(shape_for(ax)) for ax in range(3)]


def band_force_fft(delta, boxsize, res, mu_hi, mu_lo):
    """Force from band (1/(q^2+mu_hi^2) - 1/(q^2+mu_lo^2)) * (-1) [matching G_long's own sign],
    with mu_lo=None meaning the 1/q^2 term (unscreened base, mu_lo->0)."""
    dx = boxsize / res
    k_vecs = full_k_vecs(res, boxsize)
    lam = kernelsplit.lambda_disc(k_vecs, dx)  # = -q^2
    q2 = -lam
    term_hi = jnp.where(q2 + mu_hi ** 2 > 1e-300, 1.0 / (q2 + mu_hi ** 2), 0.0)
    if mu_lo is None:
        term_lo = jnp.where(q2 > 1e-300, 1.0 / q2, 0.0)
    else:
        term_lo = jnp.where(q2 + mu_lo ** 2 > 1e-300, 1.0 / (q2 + mu_lo ** 2), 0.0)
    G_hat = -(term_hi - term_lo)  # matches -G_long's own sign convention (see module docstring)
    fdelta = jnp.fft.fftn(delta) / delta.size
    fphi = G_hat * fdelta
    return [-kernelsplit.D1_symbol(kv, dx) * fphi for kv in k_vecs]


def extract_coarse_block(fine_hat, res_fine, res_coarse):
    half = res_coarse // 2
    idx = onp.concatenate([onp.arange(0, half), onp.arange(res_fine - half, res_fine)])
    return fine_hat[onp.ix_(idx, idx, idx)]


def rel_err_binned(fine_hat_full, approx_hat, res_fine, res_approx, k_f, n_bins):
    """fine_hat_full: 3 x (res_fine,)^3 (the TRUTH, at fine resolution). approx_hat: 3 x
    (res_approx,)^3 (the reconstruction to test, already at its own, possibly coarser, resolution).
    Compares in the RES_APPROX mesh's own resolved k-range."""
    k_vecs = full_k_vecs(res_approx, BOXSIZE)
    kx, ky, kz = k_vecs
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k_mag = onp.asarray(jnp.sqrt(jnp.broadcast_to(k2, (res_approx,) * 3)))
    k_cut = onp.pi * res_approx / BOXSIZE
    bin_edges = onp.linspace(k_f, k_cut, n_bins + 1)

    total_resid = onp.zeros((res_approx,) * 3)
    total_ref = onp.zeros((res_approx,) * 3)
    for ax in range(3):
        fine_block = onp.asarray(extract_coarse_block(fine_hat_full[ax], res_fine, res_approx))
        approx_full = onp.asarray(approx_hat[ax])
        total_resid += onp.abs(approx_full - fine_block) ** 2
        total_ref += onp.abs(fine_block) ** 2

    rows = []
    for i in range(n_bins):
        mask = (k_mag >= bin_edges[i]) & (k_mag < bin_edges[i + 1])
        n = int(mask.sum())
        if n == 0:
            continue
        err = float(onp.sqrt(total_resid[mask].sum() / (total_ref[mask].sum() + 1e-300)))
        rows.append({"k": float(k_mag[mask].mean()), "n_modes": n, "rel_err": err})
    return rows


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    n_part_tot = RES ** 3

    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos = jnp.asarray(X_final).reshape(-1, 3)

    def deposit(res):
        mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
        return scatter(mesh0, pos, n_part_tot, res, BOXSIZE, dtype_num=64, worder=2)

    delta_fine = deposit(RES_PM)
    delta_A = deposit(RES_A)
    delta_B = deposit(RES_B)

    # --- completeness check: Band_A + Band_B == single-band G_long, on the fine mesh, exactly ---
    bandA_fine = band_force_fft(delta_fine, BOXSIZE, RES_PM, MU_1, MU_0)
    bandB_fine = band_force_fft(delta_fine, BOXSIZE, RES_PM, MU_0, None)
    single_fine = band_force_fft(delta_fine, BOXSIZE, RES_PM, MU_1, None)  # the ORIGINAL single-band G_long
    max_completeness_err = 0.0
    for ax in range(3):
        sum_ab = onp.asarray(bandA_fine[ax] + bandB_fine[ax])
        single = onp.asarray(single_fine[ax])
        rel = onp.linalg.norm(sum_ab - single) / (onp.linalg.norm(single) + 1e-300)
        max_completeness_err = max(max_completeness_err, float(rel))
    print(f"telescoping completeness (Band_A+Band_B vs single-band G_long, fine mesh): {max_completeness_err:.3e}")

    # --- the actual test: 2-band (each on its own coarse mesh) vs 1-band (res=48) reconstruction ---
    bandA_coarse = band_force_fft(delta_A, BOXSIZE, RES_A, MU_1, MU_0)
    bandB_coarse = band_force_fft(delta_B, BOXSIZE, RES_B, MU_0, None)
    single_coarse = band_force_fft(delta_A, BOXSIZE, RES_A, MU_1, None)  # 1-band baseline, SAME mesh as band A

    # combine 2-band reconstruction back onto the RES_A mesh's own k-range for a fair comparison
    # (band B lives on a coarser mesh; zero-pad its spectrum up to RES_A's resolution)
    def zero_pad_to(hat_coarse, res_coarse, res_target):
        out = onp.zeros((res_target,) * 3, dtype=onp.complex128)
        half = res_coarse // 2
        idx = onp.concatenate([onp.arange(0, half), onp.arange(res_target - half, res_target)])
        out[onp.ix_(idx, idx, idx)] = onp.asarray(hat_coarse)
        return out

    two_band = [onp.asarray(bandA_coarse[ax]) + zero_pad_to(bandB_coarse[ax], RES_B, RES_A) for ax in range(3)]

    rows_1band = rel_err_binned(single_fine, single_coarse, RES_PM, RES_A, K_F, N_BINS)
    rows_2band = rel_err_binned(single_fine, two_band, RES_PM, RES_A, K_F, N_BINS)

    print(f"\n{'k':>8} {'1-band (res=48) err':>20} {'2-band (48+24) err':>20}")
    for r1, r2 in zip(rows_1band, rows_2band):
        print(f"{r1['k']:8.4f} {r1['rel_err']:20.5f} {r2['rel_err']:20.5f}")

    with open(RESULTS_DIR / "telescoping_bands_test.json", "w") as f:
        json.dump({"completeness_err": max_completeness_err, "rows_1band": rows_1band,
                  "rows_2band": rows_2band}, f, indent=2)


if __name__ == "__main__":
    main()
