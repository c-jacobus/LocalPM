"""Microbenchmark: does the substep loop's Laplacian stencil (`apply_laplacian_open_xyz`, built
via 6 `jnp.concatenate` calls, each materializing a FULL new (res_local)^3 temporary array purely
to inject one ghost face) cost more than a fused/padded alternative? This is the dominant cost in
the whole pipeline (`profile_chunk_timing_breakdown.py`: ~52% of a chunk's total time, m_n_val in
the 900-2600 range per BullFrog step) -- worth checking for a cheap, zero-risk win before touching
anything with accuracy/stability implications.

Since the substep loop is ALREADY one compiled `jax.lax.scan` (no per-iteration Python dispatch),
any win here has to come from GENUINE KERNEL EFFICIENCY (avoiding unnecessary intermediate array
materialization / memory traffic), not from removing framework overhead.

Three implementations of the same 7-point open-boundary Laplacian, benchmarked via an identical
`jax.lax.scan`-wrapped loop (same iteration count, only `.block_until_ready()` at the very end, so
Python/dispatch overhead is identical across all three and only the per-iteration KERNEL cost
differs):
  1. concatenate  -- the current production implementation.
  2. pad          -- builds one (res+2)^3 padded array (jnp.pad + .at[] ghost injection) per
                    iteration, then slices 6 shifted views from it (single materialization instead
                    of 6).
  3. conv         -- `jax.lax.conv_general_dilated` with the padded array above and a 7-point
                    stencil kernel (a genuine depthwise/single-channel 3D convolution).
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

RES = 358   # matches production buf=100 res_local
N_ITERS = 500
DX = 1.953125


def make_ghosts(rng, res):
    return {
        "x_lo": jnp.asarray(rng.normal(size=(res, res))), "x_hi": jnp.asarray(rng.normal(size=(res, res))),
        "y_lo": jnp.asarray(rng.normal(size=(res, res))), "y_hi": jnp.asarray(rng.normal(size=(res, res))),
        "z_lo": jnp.asarray(rng.normal(size=(res, res))), "z_hi": jnp.asarray(rng.normal(size=(res, res))),
    }


def laplacian_concatenate(phi, dx, ghosts):
    phi_xm1 = jnp.concatenate([ghosts["x_lo"][None, :, :], phi[:-1, :, :]], axis=0)
    phi_xp1 = jnp.concatenate([phi[1:, :, :], ghosts["x_hi"][None, :, :]], axis=0)
    phi_ym1 = jnp.concatenate([ghosts["y_lo"][:, None, :], phi[:, :-1, :]], axis=1)
    phi_yp1 = jnp.concatenate([phi[:, 1:, :], ghosts["y_hi"][:, None, :]], axis=1)
    phi_zm1 = jnp.concatenate([ghosts["z_lo"][:, :, None], phi[:, :, :-1]], axis=2)
    phi_zp1 = jnp.concatenate([phi[:, :, 1:], ghosts["z_hi"][:, :, None]], axis=2)
    lap = -6.0 * phi + phi_xm1 + phi_xp1 + phi_ym1 + phi_yp1 + phi_zm1 + phi_zp1
    return lap / dx ** 2


def laplacian_pad(phi, dx, ghosts):
    res = phi.shape[0]
    padded = jnp.pad(phi, 1)
    padded = padded.at[0, 1:-1, 1:-1].set(ghosts["x_lo"])
    padded = padded.at[-1, 1:-1, 1:-1].set(ghosts["x_hi"])
    padded = padded.at[1:-1, 0, 1:-1].set(ghosts["y_lo"])
    padded = padded.at[1:-1, -1, 1:-1].set(ghosts["y_hi"])
    padded = padded.at[1:-1, 1:-1, 0].set(ghosts["z_lo"])
    padded = padded.at[1:-1, 1:-1, -1].set(ghosts["z_hi"])
    lap = (padded[0:-2, 1:-1, 1:-1] + padded[2:, 1:-1, 1:-1]
          + padded[1:-1, 0:-2, 1:-1] + padded[1:-1, 2:, 1:-1]
          + padded[1:-1, 1:-1, 0:-2] + padded[1:-1, 1:-1, 2:]
          - 6.0 * phi)
    return lap / dx ** 2


_STENCIL_KERNEL = jnp.zeros((3, 3, 3), dtype=jnp.float64)
_STENCIL_KERNEL = _STENCIL_KERNEL.at[0, 1, 1].set(1.0).at[2, 1, 1].set(1.0)
_STENCIL_KERNEL = _STENCIL_KERNEL.at[1, 0, 1].set(1.0).at[1, 2, 1].set(1.0)
_STENCIL_KERNEL = _STENCIL_KERNEL.at[1, 1, 0].set(1.0).at[1, 1, 2].set(1.0)
_STENCIL_KERNEL = _STENCIL_KERNEL.at[1, 1, 1].set(-6.0)


def laplacian_conv(phi, dx, ghosts):
    res = phi.shape[0]
    padded = jnp.pad(phi, 1)
    padded = padded.at[0, 1:-1, 1:-1].set(ghosts["x_lo"])
    padded = padded.at[-1, 1:-1, 1:-1].set(ghosts["x_hi"])
    padded = padded.at[1:-1, 0, 1:-1].set(ghosts["y_lo"])
    padded = padded.at[1:-1, -1, 1:-1].set(ghosts["y_hi"])
    padded = padded.at[1:-1, 1:-1, 0].set(ghosts["z_lo"])
    padded = padded.at[1:-1, 1:-1, -1].set(ghosts["z_hi"])
    lap = jax.lax.conv_general_dilated(
        padded[None, None, :, :, :], _STENCIL_KERNEL[None, None, :, :, :],
        window_strides=(1, 1, 1), padding="VALID",
        dimension_numbers=("NCDHW", "OIDHW", "NCDHW"))[0, 0]
    return lap / dx ** 2


def bench(name, lap_fn, phi0, ghosts, n_iters):
    def substep_body(carry, _):
        phi = carry
        lphi = lap_fn(phi, DX, ghosts)
        phi_next = phi + 1e-6 * lphi   # dummy update, just needs to depend on lphi
        return phi_next, None

    scan_fn = jax.jit(lambda phi: jax.lax.scan(substep_body, phi, None, length=n_iters)[0])
    out = scan_fn(phi0)
    jax.block_until_ready(out)   # warm-up / compile

    t0 = time.time()
    out = scan_fn(phi0)
    jax.block_until_ready(out)
    dt = time.time() - t0
    print(f"{name:>14}: {dt:.3f}s for {n_iters} iters ({1000*dt/n_iters:.3f} ms/iter)  "
         f"checksum={float(jnp.sum(out)):.6f}")
    return dt


def main():
    rng = onp.random.default_rng(0)
    phi0 = jnp.asarray(rng.normal(size=(RES, RES, RES)))
    ghosts = make_ghosts(rng, RES)

    print(f"=== Laplacian stencil microbenchmark, res_local={RES}, {N_ITERS} iterations ===")
    dt_cat = bench("concatenate", laplacian_concatenate, phi0, ghosts, N_ITERS)
    dt_pad = bench("pad", laplacian_pad, phi0, ghosts, N_ITERS)
    dt_conv = bench("conv", laplacian_conv, phi0, ghosts, N_ITERS)

    print(f"\npad vs concatenate: {dt_cat/dt_pad:.2f}x")
    print(f"conv vs concatenate: {dt_cat/dt_conv:.2f}x")


if __name__ == "__main__":
    main()
