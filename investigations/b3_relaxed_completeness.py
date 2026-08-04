"""B3 -- relaxed-channel completeness (the gate whose absence let both prior bugs through).
Freeze one genuinely nonlinear z=0 configuration. Compute A_short via the ACTUAL local relaxation
(not FFT) at the converged N_sub=64 (screened kernel, per P2-B), A_long via FFT (exact spectral).
Compare A_long + A_short against the monolithic FFT force, per k-bin AND per angular sub-bin
(cos_theta = |k_x|/|k|), to test the lambda_disc-vs-lambda_cont operator-mismatch hypothesis:
if A_long's FFT uses the continuum symbol (-k^2) while the relaxation's own steady state is
governed by the DISCRETE 7-point stencil's symbol (-(4/dx^2) sum sin^2(k_i dx/2)), the two
channels don't telescope, and the mismatch should be STRONGLY ANISOTROPIC within a k-shell
(axis-aligned modes worse than diagonal ones, since the discrete/continuum symbol ratio itself is
anisotropic). If the error is isotropic within shells instead, the hypothesis is wrong.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import inv_laplace_kernel, gradient_kernel

from hyppm import hyperbolic

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX = BOXSIZE / RES_PM
MU = 1.0 / (4.0 * DX)
CS = 1.0
SAFETY = 0.9
N_SUB = 64
N_BINS = 10
K_F = 2 * onp.pi / BOXSIZE
K_NYQ = onp.pi * RES_PM / BOXSIZE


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
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, pos, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    shape = delta.shape

    k_vecs = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kx, ky, kz = k_vecs
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)

    # monolithic (exact spectral, continuum symbol) -- the reference
    fdelta = jnp.fft.rfftn(delta)
    fphi_mono = G_hat * fdelta
    mono_grid = []
    for ax in range(3):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True)
        mono_grid.append(-jnp.fft.irfftn(grad_k * fphi_mono, s=shape))

    # A_long: screened FFT channel (continuum symbol, exact spectral)
    S = MU ** 2 / (k2 + MU ** 2)
    G_long_hat = G_hat * S
    fphi_long = G_long_hat * fdelta
    long_grid = []
    for ax in range(3):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True)
        long_grid.append(-jnp.fft.irfftn(grad_k * fphi_long, s=shape))

    # A_short: via the ACTUAL local relaxation (discrete stencil), N_sub=64, screened
    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
    tau = float(hyperbolic.critical_damping(CS, MU))
    phi0 = jnp.zeros_like(delta)

    def body(carry, _):
        a, b = carry
        return hyperbolic.step(a, b, delta, DX, deta, CS, tau, mu=MU), None
    (phi_short, _), _ = jax.lax.scan(body, (phi0, phi0), None, length=N_SUB)
    from hyppm.operators import gradient
    short_grid = [-gradient(phi_short, DX, axis=ax) for ax in range(3)]

    # per-axis residual field: (A_long + A_short) - A_mono, in FOURIER space directly (so we can
    # bin by k AND angle without re-FFTing gathered particle quantities)
    k_mag = onp.asarray(jnp.sqrt(k2))
    cos_theta = onp.asarray(jnp.abs(kx) / jnp.maximum(jnp.sqrt(k2), 1e-300))

    bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_NYQ), N_BINS + 1)

    total_resid_power = onp.zeros(k_mag.shape)
    total_mono_power = onp.zeros(k_mag.shape)
    for ax in range(3):
        f_sum = jnp.fft.rfftn(long_grid[ax] + short_grid[ax])
        f_mono = jnp.fft.rfftn(mono_grid[ax])
        resid = onp.asarray(jnp.abs(f_sum - f_mono) ** 2)
        mono_p = onp.asarray(jnp.abs(f_mono) ** 2)
        total_resid_power += resid
        total_mono_power += mono_p

    rows = []
    print(f"config: res_pm={RES_PM} dx={DX:.4f} mu={MU:.5f} N_sub={N_SUB} kernel=screened seed={SEED}")
    print(f"{'k':>8} {'region':>12} {'Nmod':>8} {'rel_force_err':>14}")
    for i in range(N_BINS):
        klo, khi = bin_edges[i], bin_edges[i + 1]
        in_bin = (k_mag >= klo) & (k_mag < khi)
        for region, mask_extra in [("axis(>0.8)", cos_theta > 0.8), ("diag(<0.65)", cos_theta < 0.65)]:
            mask = in_bin & mask_extra
            n = int(mask.sum())
            if n == 0:
                continue
            err = float(onp.sqrt(total_resid_power[mask].sum() / (total_mono_power[mask].sum() + 1e-300)))
            k_mean = float(k_mag[mask].mean())
            rows.append({"k": k_mean, "region": region, "n_modes": n, "rel_force_err": err})
            print(f"{k_mean:8.4f} {region:>12} {n:8d} {err:14.4f}")

    with open(RESULTS_DIR / "b3_relaxed_completeness.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "dx": DX, "mu": MU, "n_sub": N_SUB,
                             "kernel": "screened", "seed": SEED}, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
