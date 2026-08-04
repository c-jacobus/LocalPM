"""P2 -- screened kernel vs Gaussian kernel. Time-constrained combined script: P2-A (completeness
with kernel B) + P2-B (static force error vs N_sub, both kernels), on the same frozen z=0 snapshot
used throughout (res_pm=192, rs=4*dx / mu=1/(4*dx)).

Screened kernel B: S(k) = mu^2/(k^2+mu^2), G_short_hat = -1/(k^2+mu^2) (exact inverse of
-grad^2 + mu^2, realized by hyperbolic.step's new optional mu term -- see hyperbolic.py). Gaussian
kernel A: S(k) = exp(-k^2 rs^2) (existing kernelsplit.py).
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import inv_laplace_kernel, gradient_kernel

from hyppm import hyperbolic, kernelsplit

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
RS = 4.0 * DX
MU = 1.0 / (4.0 * DX)
CS = 1.0
SAFETY = 0.9


def screened_kernels(shape, boxsize, mu, dtype_num=64):
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    k2 = sum(kv ** 2 for kv in k_vecs)
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    S = mu ** 2 / (k2 + mu ** 2)
    return G_hat * S, G_hat * (1.0 - S)


def monolithic_force(delta, boxsize, pos, res, n_part_tot, grad_order=4):
    dim = delta.ndim
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    fphi = G_hat * jnp.fft.rfftn(delta)
    grids = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=grad_order, with_jax=True)
        grids.append(-jnp.fft.irfftn(grad_k * fphi, s=shape))
    return jnp.stack([gather(grids[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                             dtype_num=64, worder=2) for ax in range(dim)], axis=-1)


def force_from_ghat(delta, G_hat, boxsize, pos, res, n_part_tot, grad_order=4):
    dim = delta.ndim
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    fphi = G_hat * jnp.fft.rfftn(delta)
    grids = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=grad_order, with_jax=True)
        grids.append(-jnp.fft.irfftn(grad_k * fphi, s=shape))
    return jnp.stack([gather(grids[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                             dtype_num=64, worder=2) for ax in range(dim)], axis=-1)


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

    A_mono = onp.asarray(monolithic_force(delta, BOXSIZE, pos, RES_PM, n_part_tot))

    # --- P2-A: completeness, kernel B (screened), exact spectral both channels ---
    G_long_s, G_short_s = screened_kernels(delta.shape, BOXSIZE, MU)
    A_long_s = onp.asarray(force_from_ghat(delta, G_long_s, BOXSIZE, pos, RES_PM, n_part_tot))
    A_short_s_exact = onp.asarray(force_from_ghat(delta, G_short_s, BOXSIZE, pos, RES_PM, n_part_tot))
    resid = (A_long_s + A_short_s_exact) - A_mono
    rel_resid = onp.linalg.norm(resid, axis=-1) / (onp.linalg.norm(A_mono, axis=-1) + 1e-300)
    print(f"P2-A completeness (screened, mu={MU:.5f}): max rel resid = {onp.max(rel_resid):.3e}")

    # --- P2-B: static force error vs N_sub, both kernels ---
    print("\nP2-B: static force error (long_exact + relaxed_short) vs N_sub")
    results = {"P2A_max_rel_resid_screened": float(onp.max(rel_resid))}
    for kernel_name, G_long_hat, G_short_hat, mu_or_0 in [
        ("gaussian", *kernelsplit.green_split_kernels(delta.shape, BOXSIZE, RS), 0.0),
        ("screened", G_long_s, G_short_s, MU),
    ]:
        A_long = onp.asarray(force_from_ghat(delta, G_long_hat, BOXSIZE, pos, RES_PM, n_part_tot))
        if kernel_name == "gaussian":
            delta_short = kernelsplit.short_range_source(delta, BOXSIZE, RS)
            tau = float(kernelsplit.default_tau(CS, RS))
        # screened kernel needs no explicit source pre-filtering: the -mu^2*phi screening term
        # itself suppresses the low-k response in the operator's own steady state (phi_hat ->
        # -delta_hat/mu^2, finite, as k->0), so hyperbolic.step is sourced by the FULL delta below.
        results[kernel_name] = {}
        for n_sub in [8, 16, 32, 64, 128]:
            t0 = time.time()
            if kernel_name == "gaussian":
                deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
                phi0 = jnp.zeros_like(delta)
                phi, _ = kernelsplit.short_range_relaxation(phi0, phi0, delta_short, DX, deta, CS, tau, n_sub)
                A_short = onp.asarray(kernelsplit.short_range_acceleration(phi, pos, DX, BOXSIZE, RES_PM))
            else:
                deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
                tau_s = float(hyperbolic.critical_damping(CS, MU))
                phi0 = jnp.zeros_like(delta)

                def body(carry, _):
                    a, b = carry
                    return hyperbolic.step(a, b, delta, DX, deta, CS, tau_s, mu=MU), None
                (phi, _), _ = jax.lax.scan(body, (phi0, phi0), None, length=n_sub)
                A_short = onp.asarray(kernelsplit.short_range_acceleration(phi, pos, DX, BOXSIZE, RES_PM))

            A_sum = A_long + A_short
            resid = A_sum - A_mono
            rel_resid = onp.linalg.norm(resid, axis=-1) / (onp.linalg.norm(A_mono, axis=-1) + 1e-300)
            med = float(onp.median(rel_resid))
            results[kernel_name][n_sub] = med
            print(f"  {kernel_name} n_sub={n_sub}: median rel force error = {med:.4f}  ({time.time()-t0:.1f}s)")

    with open(RESULTS_DIR / "p2_screened_kernel.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
