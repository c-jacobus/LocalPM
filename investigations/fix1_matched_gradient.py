"""Fix 1 (per conversation): the false dilemma was reading "local gradient" (DESIGN.md's
non-negotiable, motivated by "no global FFT in the time loop") as "must use the 2nd-order central
difference symbol." The long channel is ALREADY spectral (an FFT solve), so it can adopt ANY
symbol for free -- including the SHORT channel's own local-gradient symbol D1(k) = i sin(k dx)/dx
(the exact Fourier transform of operators.gradient's (f[i+1]-f[i-1])/(2dx) stencil). Give the long
channel that symbol instead of the order-4 spectral gradient it was using, so BOTH channels'
force extraction is symbolically identical -- completeness should return to 1e-14, and B3's
anisotropy (which came from the gradient MISMATCH, not primarily lambda_disc -- confirmed in the
prior session: swapping the short channel to spectral gradient dropped completeness error from
4.9% to 1.1e-4, dominating over the lambda_disc contribution) should vanish.

Keeps lambda_disc for the Laplacian symbol (still correct/harmless on its own), but the FIX here is
specifically the gradient symbol match: A_long_hat = -D1(k) * G_long_hat_disc(k), same D1(k) the
short channel's local relaxation force extraction (operators.gradient) already implements exactly
in real space.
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
from discodj.core.kernels import inv_laplace_kernel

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


def D1_symbol(kv, dx):
    """Exact Fourier symbol of operators.gradient's (f[i+1]-f[i-1])/(2dx) central difference."""
    return 1j * jnp.sin(kv * dx) / dx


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
    lam = lambda_disc(k_vecs, DX)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S_disc = MU ** 2 / (MU ** 2 - lam)
    G_long_hat_disc = G_hat_disc * S_disc

    fdelta = jnp.fft.rfftn(delta)

    def grid_matched_gradient(G_hat):
        """Force grid using D1's own symbol (matched to the local/short channel), not order-4 spectral."""
        fphi = G_hat * fdelta
        grids = []
        for kv in (kx, ky, kz):
            d1 = D1_symbol(kv, DX)
            grids.append(-jnp.fft.irfftn(d1 * fphi, s=shape))
        return grids

    mono_grid = grid_matched_gradient(G_hat_disc)   # the FULLY discrete-consistent monolithic reference
    long_grid = grid_matched_gradient(G_long_hat_disc)

    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
    tau = float(hyperbolic.critical_damping(CS, MU))
    phi0 = jnp.zeros_like(delta)

    def body(carry, _):
        a, b = carry
        return hyperbolic.step(a, b, delta, DX, deta, CS, tau, mu=MU), None
    (phi_short, _), _ = jax.lax.scan(body, (phi0, phi0), None, length=N_SUB)
    short_grid = [-local_gradient(phi_short, DX, axis=ax) for ax in range(3)]

    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k_mag = onp.asarray(jnp.sqrt(k2))
    cos_theta = onp.asarray(jnp.abs(kx) / jnp.maximum(jnp.sqrt(k2), 1e-300))
    bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_NYQ), N_BINS + 1)

    total_resid = onp.zeros(k_mag.shape)
    total_mono = onp.zeros(k_mag.shape)
    for ax in range(3):
        f_sum = jnp.fft.rfftn(long_grid[ax] + short_grid[ax])
        f_mono = jnp.fft.rfftn(mono_grid[ax])
        total_resid += onp.asarray(jnp.abs(f_sum - f_mono) ** 2)
        total_mono += onp.asarray(jnp.abs(f_mono) ** 2)

    global_rel = float(onp.sqrt(total_resid.sum() / total_mono.sum()))
    max_rel_mode = float(onp.sqrt(onp.max(total_resid / (total_mono + 1e-300))))
    print(f"Fix 1 completeness (matched D1 gradient, both channels): global rel err={global_rel:.3e}  max per-mode={max_rel_mode:.3e}")

    rows = []
    print(f"\n{'k':>8} {'region':>12} {'Nmod':>8} {'rel_force_err':>14}")
    for i in range(N_BINS):
        klo, khi = bin_edges[i], bin_edges[i + 1]
        in_bin = (k_mag >= klo) & (k_mag < khi)
        for region, mask_extra in [("axis(>0.8)", cos_theta > 0.8), ("diag(<0.65)", cos_theta < 0.65)]:
            mask = in_bin & mask_extra
            n = int(mask.sum())
            if n == 0:
                continue
            err = float(onp.sqrt(total_resid[mask].sum() / (total_mono[mask].sum() + 1e-300)))
            k_mean = float(k_mag[mask].mean())
            rows.append({"k": k_mean, "region": region, "n_modes": n, "rel_force_err": err})
            print(f"{k_mean:8.4f} {region:>12} {n:8d} {err:14.6f}")

    with open(RESULTS_DIR / "fix1_matched_gradient.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "dx": DX, "mu": MU, "n_sub": N_SUB},
                  "global_rel_err": global_rel, "max_rel_err_mode": max_rel_mode, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
