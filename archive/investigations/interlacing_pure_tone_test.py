"""Pure-tone verification of interlaced CIC deposit before trusting it in any dynamics: particles
on a regular Lagrangian grid (undisplaced -- isolates the DEPOSIT operation from any dynamical
question), weight modulated as `1 + A*cos(K*qx)` with `K` chosen strictly between the COARSE
mesh's own Nyquist and 2x that Nyquist, so the true k=K signal aliases into the coarse band at
`k_alias = 2*k_Nyq_coarse - K`. Checks that interlacing (two deposits, staggered by half a
coarse cell, combined via `0.5*(F_a + F_b*exp(-i*k.dx/2))`) suppresses the power measured at
`k_alias` relative to plain CIC, without disturbing the true, unaliased signal at k=K itself
(measured on a fine reference mesh that resolves K natively).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid
from hyppm.diagnostics import _k_bins, _bin_radially

BOXSIZE = 1000.0
RES_FINE = 256
RES_COARSE = 64
A_MOD = 0.5

K_NYQ_COARSE = onp.pi * RES_COARSE / BOXSIZE
K_TONE = 1.5 * K_NYQ_COARSE   # strictly between k_Nyq_coarse and 2*k_Nyq_coarse
K_ALIAS = 2 * K_NYQ_COARSE - K_TONE


def build_particles():
    dx = BOXSIZE / RES_FINE
    idx = onp.arange(RES_FINE)
    q = (idx[:, None, None] * dx, idx[None, :, None] * dx, idx[None, None, :] * dx)
    qx = onp.broadcast_to(q[0], (RES_FINE, RES_FINE, RES_FINE)).reshape(-1)
    qy = onp.broadcast_to(q[1], (RES_FINE, RES_FINE, RES_FINE)).reshape(-1)
    qz = onp.broadcast_to(q[2], (RES_FINE, RES_FINE, RES_FINE)).reshape(-1)
    pos = onp.stack([qx, qy, qz], axis=-1)
    weight = 1.0 + A_MOD * onp.cos(K_TONE * qx)
    return pos, weight


def plain_scatter(pos, weight, res):
    n = pos.shape[0]
    mesh = jnp.zeros((res,) * 3, dtype=jnp.float64)
    w = jnp.asarray(weight, dtype=jnp.float64).reshape(-1, 1)
    mesh = scatter(mesh, jnp.asarray(pos, dtype=jnp.float64), n, res, BOXSIZE, dtype_num=64,
                  worder=2, weight=w)
    rho_bar = float(jnp.mean(mesh))
    return onp.asarray(mesh / rho_bar - 1.0)


def interlaced_scatter(pos, weight, res):
    dx = BOXSIZE / res
    delta_a = plain_scatter(pos, weight, res)
    pos_shifted = (pos - 0.5 * dx) % BOXSIZE
    delta_b = plain_scatter(pos_shifted, weight, res)

    grid = get_fourier_grid((res, res, res), boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])
    phase = onp.exp(-1j * (kx * dx / 2.0 + ky * dx / 2.0 + kz * dx / 2.0))
    Fa = onp.fft.rfftn(delta_a)
    Fb = onp.fft.rfftn(delta_b)
    F = 0.5 * (Fa + Fb * phase)
    return onp.fft.irfftn(F, s=(res, res, res))


def power_1d_x_only(delta, res):
    """Shell-averaged P(k) isn't ideal for a single-axis pure tone (power concentrated on the
    kx-axis alone) -- read the power directly off the kx-axis line (ky=kz=0) instead."""
    F = onp.fft.rfftn(delta)
    return onp.abs(F[:, 0, 0]) ** 2 * BOXSIZE ** 3 / res ** 6


def main():
    pos, weight = build_particles()
    print(f"K_NYQ_COARSE={K_NYQ_COARSE:.4f}, K_TONE={K_TONE:.4f} ({K_TONE/K_NYQ_COARSE:.3f}x "
         f"coarse Nyq), K_ALIAS={K_ALIAS:.4f}", flush=True)

    delta_fine = plain_scatter(pos, weight, RES_FINE)
    delta_coarse_plain = plain_scatter(pos, weight, RES_COARSE)
    delta_coarse_interlaced = interlaced_scatter(pos, weight, RES_COARSE)

    dk_fine = 2 * onp.pi / BOXSIZE
    n_tone_fine = int(round(K_TONE / dk_fine))
    P_fine_at_tone = power_1d_x_only(delta_fine, RES_FINE)[n_tone_fine]
    print(f"P(k=K_TONE) on fine (native) mesh: {P_fine_at_tone:.6e}  "
         f"(expected ~ (A/2)^2 * boxsize^3 = {(A_MOD/2)**2 * BOXSIZE**3:.6e})", flush=True)

    dk_coarse = 2 * onp.pi / BOXSIZE
    n_alias_coarse = int(round(K_ALIAS / dk_coarse))
    P_alias_plain = power_1d_x_only(delta_coarse_plain, RES_COARSE)[n_alias_coarse]
    P_alias_interlaced = power_1d_x_only(delta_coarse_interlaced, RES_COARSE)[n_alias_coarse]
    n_tone_coarse = int(round(K_TONE / dk_coarse))  # may not exist if beyond coarse array size
    print(f"\nAt k_alias={K_ALIAS:.4f} (bin {n_alias_coarse}), coarse mesh:", flush=True)
    print(f"  plain CIC:        P={P_alias_plain:.6e}", flush=True)
    print(f"  interlaced CIC:   P={P_alias_interlaced:.6e}", flush=True)
    print(f"  suppression factor (plain/interlaced): "
         f"{P_alias_plain/max(P_alias_interlaced,1e-300):.3e}", flush=True)

    # sanity: interlacing should NOT disturb the true k=0 mean or grossly distort low-k content
    print(f"\nmean(delta): fine={delta_fine.mean():.3e}, coarse_plain={delta_coarse_plain.mean():.3e}, "
         f"coarse_interlaced={delta_coarse_interlaced.mean():.3e}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
