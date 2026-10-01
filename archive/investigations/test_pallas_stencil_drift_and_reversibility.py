"""Task step 5(c): does the Pallas kernel's own floating-point accumulation order (fancy-index
gather-based neighbor sums, vs `apply_laplacian`'s `jnp.roll`-based sums) introduce measurable
numerical drift over a REAL multi-step run, not just one isolated substep? And a quick check of
the Pallas kernel's own reversibility (a `step_inverse` analog), since any recommendation to adopt
it would need one (Gate D's non-negotiable).

Part A (drift): runs the FULL production driver (RES=256/RES_PM=512/BOXSIZE=1000, N_p=6) twice --
once with `run_no_split_field_subcycle_fast` (hoisted, no Pallas -- today's best verified
candidate) and once with `run_no_split_field_subcycle_pallas` (hoisted + Pallas stencil kernel,
block_n=128, the best block_n found in `bench_pallas_stencil.py`'s own sweep) -- and compares final
particle state.

Part B (reversibility): derives and tests the Pallas kernel's own algebraic inverse at small scale
(same closed-form solve as `hyperbolic.step_inverse`, just using the Pallas-gathered Laplacian
instead of `apply_laplacian`'s `jnp.roll`).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.experimental.pallas as pl

from hyppm import forcesplit, hyperbolic
from discodj import DiscoDJ

from pallas_fused_stencil import pallas_stencil_step, _build_pallas_stencil, _make_stencil_kernel
from run_no_split_field_subcycle_fast import run_no_split_field_subcycle_fast
from run_no_split_field_subcycle_pallas import run_no_split_field_subcycle_pallas

RES = 256
BOXSIZE = 1000.0
RES_PM = 512
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def part_a_drift():
    print("=== Part A: numerical drift over a REAL N_p=6 production run, hoisted vs "
         "hoisted+Pallas(block_n=128) ===")
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini_np = onp.asarray(grad_phi_ini_mesh, dtype=onp.float64).reshape(-1, 3)
    grad_inv_mu2_np = onp.asarray(grad_inv_mu2_mesh, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    del dj
    q = jnp.asarray(q_np, dtype=jnp.float64)
    grad_phi_ini = jnp.asarray(grad_phi_ini_np, dtype=jnp.float64)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_np, dtype=jnp.float64)
    chunk_size = n_part_tot // 64

    t0 = time.time()
    out_hoisted = run_no_split_field_subcycle_fast(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                                   A_INI, A_END, N_P, cs=CS, tau=TAU,
                                                   apply_correction=True, check_momentum=True,
                                                   chunk_size=chunk_size, unroll=1)
    jax.block_until_ready(out_hoisted["pos"])
    print(f"  hoisted (no Pallas): {time.time()-t0:.2f}s")

    t0 = time.time()
    out_pallas = run_no_split_field_subcycle_pallas(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                                    A_INI, A_END, N_P, cs=CS, tau=TAU,
                                                    apply_correction=True, check_momentum=True,
                                                    chunk_size=chunk_size, block_n=128)
    jax.block_until_ready(out_pallas["pos"])
    print(f"  hoisted + Pallas (block_n=128): {time.time()-t0:.2f}s")

    rel_pos = float(jnp.linalg.norm(out_pallas["pos"] - out_hoisted["pos"]) / jnp.linalg.norm(out_hoisted["pos"]))
    rel_pi = float(jnp.linalg.norm(out_pallas["pi"] - out_hoisted["pi"]) / jnp.linalg.norm(out_hoisted["pi"]))
    max_abs_pos = float(jnp.max(jnp.abs(out_pallas["pos"] - out_hoisted["pos"])))
    print(f"  rel diff final pos: {rel_pos:.3e}   rel diff final pi: {rel_pi:.3e}   "
         f"max abs diff pos (Mpc/h): {max_abs_pos:.3e}")
    print("  (both drivers already independently verified to match run_no_split_production to "
         "~1e-15/~4.5e-16 respectively at small scale -- this number is the ACCUMULATED, real, "
         "full-6-step drift between the two field-solve implementations, not a single-substep "
         "check)")
    return rel_pos, rel_pi


def part_b_reversibility():
    print("\n=== Part B: Pallas kernel's own algebraic inverse, round-trip reversibility ===")
    R = 64
    onp.random.seed(2)
    phi0 = jnp.asarray(onp.random.randn(R, R, R))
    phi_prev0 = jnp.asarray(onp.random.randn(R, R, R))
    delta_res = jnp.asarray(onp.random.randn(R, R, R))
    dx, deta, cs, tau = 3.14159, 0.02, 1.0, 0.05
    delta_proj = delta_res - jnp.mean(delta_res)
    M = 50

    def pallas_step_inverse(phi_next, phi, delta_res_projected, dx, deta, cs, tau, block_n=64):
        """Algebraic inverse of `pallas_stencil_step`: same closed-form solve as
        `hyperbolic.step_inverse`, using the SAME Pallas Laplacian-gather kernel structure (built
        by reusing `_make_stencil_kernel`'s own neighbor-index arithmetic via a tiny wrapper that
        computes phi_prev instead of phi_next)."""
        import functools

        @functools.lru_cache(maxsize=8)
        def _build(R_, dx_, deta_, cs_, tau_, block_n_):
            R_ = int(R_)
            R2, N = R_ * R_, R_ * R_ * R_
            dx_, deta_, cs_, tau_ = float(dx_), float(deta_), float(cs_), float(tau_)

            def kernel(phi_next_ref, delta_ref, phi_any_ref, out_ref):
                block_n = phi_next_ref.shape[0]
                i0 = pl.program_id(0) * block_n
                local = jax.lax.iota(jnp.int32, block_n)
                idx = i0 + local
                row_start = idx - jnp.mod(idx, R_)
                col = jnp.mod(idx, R_)
                n_x0 = row_start + jnp.mod(col - 1, R_)
                n_x1 = row_start + jnp.mod(col + 1, R_)
                plane_start = idx - jnp.mod(idx, R2)
                within_plane = jnp.mod(idx, R2)
                row_in_plane = within_plane // R_
                col_in_plane = jnp.mod(within_plane, R_)
                n_y0 = plane_start + jnp.mod(row_in_plane - 1, R_) * R_ + col_in_plane
                n_y1 = plane_start + jnp.mod(row_in_plane + 1, R_) * R_ + col_in_plane
                cube = idx // R2
                rest = jnp.mod(idx, R2)
                n_z0 = jnp.mod(cube - 1, R_) * R2 + rest
                n_z1 = jnp.mod(cube + 1, R_) * R2 + rest
                phi_c = phi_any_ref[idx]
                sum6 = (phi_any_ref[n_x0] + phi_any_ref[n_x1] + phi_any_ref[n_y0] + phi_any_ref[n_y1] +
                       phi_any_ref[n_z0] + phi_any_ref[n_z1])
                lphi = (sum6 - 6.0 * phi_c) / (dx_ ** 2)
                phi_next = phi_next_ref[...]
                delta = delta_ref[...]
                rhs = 2.0 * phi_c + cs_ ** 2 * deta_ ** 2 * (lphi - delta) - (1.0 + 0.5 * tau_ * deta_) * phi_next
                out_ref[...] = rhs / (1.0 - 0.5 * tau_ * deta_)

            assert N % block_n_ == 0
            grid = (N // block_n_,)

            def call(phi_next_flat, phi_flat, delta_flat):
                return pl.pallas_call(
                    kernel, grid=grid,
                    in_specs=[pl.BlockSpec((block_n_,), lambda i: (i,)),
                             pl.BlockSpec((block_n_,), lambda i: (i,)),
                             pl.BlockSpec(memory_space=pl.ANY)],
                    out_specs=pl.BlockSpec((block_n_,), lambda i: (i,)),
                    out_shape=jax.ShapeDtypeStruct((N,), phi_flat.dtype),
                    backend="triton",
                )(phi_next_flat, delta_flat, phi_flat)
            return call

        call = _build(phi.shape[0], dx, deta, cs, tau, block_n)
        phi_prev_flat = call(jnp.reshape(phi_next, (-1,)), jnp.reshape(phi, (-1,)),
                             jnp.reshape(delta_res_projected, (-1,)))
        return phi, jnp.reshape(phi_prev_flat, phi.shape)

    # forward M steps with the Pallas kernel
    phi, phi_prev = phi0, phi_prev0
    for _ in range(M):
        phi, phi_prev = pallas_stencil_step(phi, phi_prev, delta_proj, dx, deta, cs, tau, block_n=64)
    # backward M steps with the Pallas inverse
    for _ in range(M):
        phi, phi_prev = pallas_step_inverse(phi, phi_prev, delta_proj, dx, deta, cs, tau, block_n=64)

    rel_phi = float(jnp.linalg.norm(phi - phi0) / jnp.linalg.norm(phi0))
    rel_phi_prev = float(jnp.linalg.norm(phi_prev - phi_prev0) / jnp.linalg.norm(phi_prev0))
    print(f"  Pallas kernel round-trip (m={M}): rel diff phi0={rel_phi:.3e}  rel diff phi_prev0={rel_phi_prev:.3e}")

    # compare to the plain (non-Pallas) hyperbolic.step/step_inverse round-trip at the SAME m,
    # to see whether the Pallas kernel's own gather-based summation order changes the
    # chain-accumulation floor at all
    phi_ref, phi_prev_ref = phi0, phi_prev0
    for _ in range(M):
        phi_ref, phi_prev_ref = hyperbolic.step(phi_ref, phi_prev_ref, delta_res, dx, deta, cs, tau)
    for _ in range(M):
        phi_ref, phi_prev_ref = hyperbolic.step_inverse(phi_ref, phi_prev_ref, delta_res, dx, deta, cs, tau)
    rel_phi_ref = float(jnp.linalg.norm(phi_ref - phi0) / jnp.linalg.norm(phi0))
    print(f"  plain (jnp.roll) kernel round-trip (m={M}), for comparison: rel diff phi0={rel_phi_ref:.3e}")


if __name__ == "__main__":
    part_a_drift()
    part_b_reversibility()
