"""Apply the lambda_disc-consistent fix B3 motivated: build A_long from the SAME discrete
7-point-stencil symbol the relaxation channel actually delivers (lambda_disc = operators.
apply_laplacian's own Fourier symbol, -(4/dx^2) sum sin^2(k_i dx/2)), instead of the continuum
symbol -k^2. Split filter redefined as S_disc(k) = mu^2/(mu^2 - lambda_disc(k)), so that:

    G_hat_disc        = 1/lambda_disc                      (zero at k=0, matching inv_laplace_kernel's convention)
    G_long_hat_disc   = G_hat_disc * S_disc  = S_disc/lambda_disc
    G_short_hat_disc  = G_hat_disc * (1-S_disc) = -1/(mu^2 - lambda_disc)

G_short_hat_disc is EXACTLY what hyperbolic.step's screened relaxation (lphi = apply_laplacian(phi,dx)
- mu^2*phi, steady state lambda_disc*phi - mu^2*phi = delta) converges to -- by construction, not
approximation. So (A_long via G_long_hat_disc) + (A_short via the actual relaxation) should
recombine into G_hat_disc[delta] essentially exactly (limited only by relaxation convergence, not
by any operator mismatch) -- this is the corrected B2/B3 check. Separately reports the SAME
comparison against the TRUE (continuum, spectral) monolithic target DISCO-DJ's reference actually
uses, to see how much residual bias is simply lambda_disc's own inherent 2nd-order deviation from
continuum (expected small and separately characterizable, not the anisotropic SPLIT-inconsistency
error B3 found).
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
from hyppm.operators import gradient as local_gradient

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


def lambda_disc(k_vecs, dx):
    return -(4.0 / dx ** 2) * sum(jnp.sin(kv * dx / 2.0) ** 2 for kv in k_vecs)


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
    G_hat_cont = inv_laplace_kernel(k_vecs, order=0, with_jax=True)

    lam = lambda_disc(k_vecs, DX)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S_disc = MU ** 2 / (MU ** 2 - lam)
    G_long_hat_disc = G_hat_disc * S_disc

    fdelta = jnp.fft.rfftn(delta)

    def grid_from_ghat(G_hat):
        fphi = G_hat * fdelta
        return [-jnp.fft.irfftn(gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True) * fphi, s=shape)
               for ax in range(3)]

    mono_cont_grid = grid_from_ghat(G_hat_cont)
    mono_disc_grid = grid_from_ghat(G_hat_disc)
    long_grid = grid_from_ghat(G_long_hat_disc)

    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
    tau = float(hyperbolic.critical_damping(CS, MU))
    phi0 = jnp.zeros_like(delta)

    def body(carry, _):
        a, b = carry
        return hyperbolic.step(a, b, delta, DX, deta, CS, tau, mu=MU), None
    (phi_short, _), _ = jax.lax.scan(body, (phi0, phi0), None, length=N_SUB)
    short_grid = [-local_gradient(phi_short, DX, axis=ax) for ax in range(3)]

    k_mag = onp.asarray(jnp.sqrt(k2))
    cos_theta = onp.asarray(jnp.abs(kx) / jnp.maximum(jnp.sqrt(k2), 1e-300))
    bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_NYQ), N_BINS + 1)

    total_resid_vs_disc = onp.zeros(k_mag.shape)
    total_mono_disc_power = onp.zeros(k_mag.shape)
    total_resid_vs_cont = onp.zeros(k_mag.shape)
    total_mono_cont_power = onp.zeros(k_mag.shape)
    for ax in range(3):
        f_sum = jnp.fft.rfftn(long_grid[ax] + short_grid[ax])
        f_mono_disc = jnp.fft.rfftn(mono_disc_grid[ax])
        f_mono_cont = jnp.fft.rfftn(mono_cont_grid[ax])
        total_resid_vs_disc += onp.asarray(jnp.abs(f_sum - f_mono_disc) ** 2)
        total_mono_disc_power += onp.asarray(jnp.abs(f_mono_disc) ** 2)
        total_resid_vs_cont += onp.asarray(jnp.abs(f_sum - f_mono_cont) ** 2)
        total_mono_cont_power += onp.asarray(jnp.abs(f_mono_cont) ** 2)

    # global (all-k) completeness vs the DISCRETE target -- should be ~1e-14-level (limited only by
    # relaxation convergence at N_sub=64, not by any operator mismatch)
    max_rel = float(onp.sqrt(onp.max(total_resid_vs_disc / (total_mono_disc_power + 1e-300))))
    global_rel = float(onp.sqrt(total_resid_vs_disc.sum() / total_mono_disc_power.sum()))
    print(f"lambda_disc-consistent completeness (vs DISCRETE monolithic target): "
          f"global rel err={global_rel:.3e}  max per-mode={max_rel:.3e}")

    rows = []
    print(f"\n{'k':>8} {'region':>12} {'Nmod':>8} {'err_vs_disc':>12} {'err_vs_cont':>12}")
    for i in range(N_BINS):
        klo, khi = bin_edges[i], bin_edges[i + 1]
        in_bin = (k_mag >= klo) & (k_mag < khi)
        for region, mask_extra in [("axis(>0.8)", cos_theta > 0.8), ("diag(<0.65)", cos_theta < 0.65)]:
            mask = in_bin & mask_extra
            n = int(mask.sum())
            if n == 0:
                continue
            err_disc = float(onp.sqrt(total_resid_vs_disc[mask].sum() / (total_mono_disc_power[mask].sum() + 1e-300)))
            err_cont = float(onp.sqrt(total_resid_vs_cont[mask].sum() / (total_mono_cont_power[mask].sum() + 1e-300)))
            k_mean = float(k_mag[mask].mean())
            rows.append({"k": k_mean, "region": region, "n_modes": n,
                        "err_vs_disc": err_disc, "err_vs_cont": err_cont})
            print(f"{k_mean:8.4f} {region:>12} {n:8d} {err_disc:12.5f} {err_cont:12.5f}")

    with open(RESULTS_DIR / "b3_lambdadisc_fix.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "dx": DX, "mu": MU, "n_sub": N_SUB},
                  "global_rel_err_vs_disc": global_rel, "max_rel_err_vs_disc": max_rel,
                  "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
