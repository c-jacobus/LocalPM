"""Fix 2A: staggered (face-centered) gradient for BOTH channels, instead of Fix 1's matched-but-
crude 2nd-order central-difference symbol. D_stag f|_{i+1/2} = (f[i+1]-f[i])/dx has raw Fourier
symbol (applied to an array still indexed like the original grid) 2i*exp(i*k*dx/2)*sin(k*dx/2)/dx
-- the array it produces holds the derivative evaluated at the HALF-CELL-SHIFTED point (i+0.5)*dx
in the differentiated axis, so gathering it at a physical position must shift the QUERY position
by -0.5*dx in that SAME axis (not the other two) before calling the standard (non-staggered)
gather -- this is the "half-cell-offset CIC" the fix calls for. Amplitude factor at Nyquist is
sinc(k dx/2), not sinc(k dx): 0.07 -> 0.68 at 0.93 k_Nyq.

sum_i D_stag_i^T D_stag_i reproduces the exact 7-point Laplacian (apply_laplacian's own symbol,
lambda_disc) -- the staggered gradient is the TRUE local factorization of the operator the
relaxation already solves, unlike the plain central difference (whose self-composition gives a
"wide", checkerboard-null-space Laplacian, not the compact one -- flagged back in the fifth
session's structural audit and now resolved).

Trap avoided: do NOT average the two staggered faces back to a cell-centered value first (that
reintroduces a cos(k dx/2) factor and lands back at the plain 2nd-order symbol) -- gather each
component directly from its own staggered grid via three separate offset gathers.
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


def lambda_disc(k_vecs, dx):
    return -(4.0 / dx ** 2) * sum(jnp.sin(kv * dx / 2.0) ** 2 for kv in k_vecs)


def D_stagger_symbol(kv, dx):
    return 2j * jnp.exp(1j * kv * dx / 2.0) * jnp.sin(kv * dx / 2.0) / dx


def force_grid_staggered(G_hat, fdelta, k_vecs, dx, shape):
    grids = []
    for kv in k_vecs:
        d = D_stagger_symbol(kv, dx)
        grids.append(-jnp.fft.irfftn(d * G_hat * fdelta, s=shape))
    return grids


def gather_staggered(grid, pos, ax, dx, n_part_tot, res, boxsize, dtype_num=64, worder=2):
    shift = onp.zeros(3)
    shift[ax] = -0.5 * dx
    pos_shifted = pos + jnp.asarray(shift)
    return gather(grid, pos_shifted, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                 dtype_num=dtype_num, worder=worder)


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
    mono_grid_fourier = force_grid_staggered(G_hat_disc, fdelta, k_vecs, DX, shape)
    long_grid_fourier = force_grid_staggered(G_long_hat_disc, fdelta, k_vecs, DX, shape)

    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
    tau = float(hyperbolic.critical_damping(CS, MU))
    phi0 = jnp.zeros_like(delta)

    def body(carry, _):
        a, b = carry
        return hyperbolic.step(a, b, delta, DX, deta, CS, tau, mu=MU), None
    (phi_short, _), _ = jax.lax.scan(body, (phi0, phi0), None, length=N_SUB)

    # short channel: staggered gradient of phi_short (real-space finite difference: f[i+1]-f[i], no FFT)
    def stagger_real(f, ax, dx):
        return (jnp.roll(f, -1, axis=ax) - f) / dx
    short_grid_fourier = [-stagger_real(phi_short, ax, DX) for ax in range(3)]

    # completeness check: gather all three (mono, long, short) via matching staggered-offset gathers
    A_mono = jnp.stack([gather_staggered(mono_grid_fourier[ax], pos, ax, DX, n_part_tot, RES_PM, BOXSIZE)
                       for ax in range(3)], axis=-1)
    A_long = jnp.stack([gather_staggered(long_grid_fourier[ax], pos, ax, DX, n_part_tot, RES_PM, BOXSIZE)
                       for ax in range(3)], axis=-1)
    A_short = jnp.stack([gather_staggered(short_grid_fourier[ax], pos, ax, DX, n_part_tot, RES_PM, BOXSIZE)
                        for ax in range(3)], axis=-1)

    A_sum = onp.asarray(A_long + A_short)
    A_mono_np = onp.asarray(A_mono)
    resid = A_sum - A_mono_np
    rel_resid = onp.linalg.norm(resid, axis=-1) / (onp.linalg.norm(A_mono_np, axis=-1) + 1e-300)
    print(f"Fix 2A completeness (staggered gradient, particle-level): "
          f"median={onp.median(rel_resid):.3e}  max={onp.max(rel_resid):.3e}")

    # k-binned + angular check, on the GRID (Fourier-space) level, matching B3's own convention
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k_mag = onp.asarray(jnp.sqrt(k2))
    cos_theta = onp.asarray(jnp.abs(kx) / jnp.maximum(jnp.sqrt(k2), 1e-300))
    bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_NYQ), N_BINS + 1)

    total_resid = onp.zeros(k_mag.shape)
    total_mono = onp.zeros(k_mag.shape)
    for ax in range(3):
        f_sum = jnp.fft.rfftn(long_grid_fourier[ax] + short_grid_fourier[ax])
        f_mono = jnp.fft.rfftn(mono_grid_fourier[ax])
        total_resid += onp.asarray(jnp.abs(f_sum - f_mono) ** 2)
        total_mono += onp.asarray(jnp.abs(f_mono) ** 2)
    global_rel = float(onp.sqrt(total_resid.sum() / total_mono.sum()))
    print(f"Fix 2A completeness (grid-level, same convention as B2/B3): global rel err={global_rel:.3e}")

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

    with open(RESULTS_DIR / "fix2a_staggered_gradient.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "dx": DX, "mu": MU, "n_sub": N_SUB},
                  "particle_level_median_rel_resid": float(onp.median(rel_resid)),
                  "particle_level_max_rel_resid": float(onp.max(rel_resid)),
                  "grid_level_global_rel_err": global_rel, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
