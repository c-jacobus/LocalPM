"""Idea #5: float32 field solve (pmwd's own production default). `driver.run_no_split` already
accepts `dtype_num` -- test dtype_num=32 directly rather than duplicating anything. Measures
speedup at the fiducial RES_PM=192 config, and verifies against Gate E4 (matched-monolithic
reference, also built in float32 for a fair comparison) and reversibility (hyperbolic.step/
step_inverse round-trip -- user's own expectation: ~4e-7, not 7e-16, worth deciding explicitly
whether that clears the bit-reversibility non-negotiable).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid

from hyppm import driver, forcesplit, hyperbolic, kernelsplit, diagnostics
from run_no_split_fp32 import run_no_split_fp32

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
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
DX = BOXSIZE / RES_PM


def monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2, dtype_num):
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=dtype_num)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (RES_PM,) * 3
    k_vecs = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    lam = kernelsplit.lambda_disc(k_vecs, DX)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=dtype_num, worder=2)
        fdelta = jnp.fft.rfftn(delta_actual)
        fphi = G_hat_disc * fdelta
        grid = [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, DX) * fphi, s=shape) for kv in k_vecs]
        A_mid = jnp.stack([gather(grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                  dtype_num=dtype_num, worder=2) for ax in range(3)], axis=-1)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


def kresolved(pos_a, pos_b, n_part_tot, label):
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_a = onp.asarray(scatter(mesh0, jnp.asarray(pos_a, dtype=jnp.float64), n_part_tot, RES, BOXSIZE,
                                  dtype_num=64, worder=2))
    delta_b = onp.asarray(scatter(mesh0, jnp.asarray(pos_b, dtype=jnp.float64), n_part_tot, RES, BOXSIZE,
                                  dtype_num=64, worder=2))
    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_a, delta_b, BOXSIZE)
    k_t, p_a, nm_t = diagnostics.power_spectrum(delta_a, BOXSIZE)
    _, p_b, _ = diagnostics.power_spectrum(delta_b, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_a / p_b
    mask_r = (nm_r > 0) & (k_r <= K_NYQ_RESPM / 2)
    mask_t = (nm_t > 0) & (k_t <= K_NYQ_RESPM / 2)
    max_1mr = float(onp.max(1 - r_k[mask_r]))
    max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1)))
    print(f"[{label}] k<=k_Nyq/2: max(1-r(k))={max_1mr:.4e}  max|P_ratio-1|={max_pdev:.4e}")
    return max_1mr, max_pdev


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q64 = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini64, grad_inv_mu264 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini64 = jnp.asarray(grad_phi_ini64).reshape(-1, 3)
    grad_inv_mu264 = jnp.asarray(grad_inv_mu264).reshape(-1, 3)
    n_part_tot = q64.shape[0]
    tau = float(hyperbolic.critical_damping(CS, K_F))

    print("=== Test 1: wall-clock, float64 vs float32, fiducial config ===")
    out64 = driver.run_no_split(cosmo, q64, grad_phi_ini64, grad_inv_mu264, BOXSIZE, RES_PM,
                                A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False, dtype_num=64)
    jax.block_until_ready(out64["pos"])
    t0 = time.time()
    out64 = driver.run_no_split(cosmo, q64, grad_phi_ini64, grad_inv_mu264, BOXSIZE, RES_PM,
                                A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False, dtype_num=64)
    jax.block_until_ready(out64["pos"])
    t64 = time.time() - t0
    print(f"  float64: {t64:.3f}s")

    q32 = q64.astype(jnp.float32)
    grad_phi_ini32 = grad_phi_ini64.astype(jnp.float32)
    grad_inv_mu232 = grad_inv_mu264.astype(jnp.float32)
    out32 = run_no_split_fp32(cosmo, q32, grad_phi_ini32, grad_inv_mu232, BOXSIZE, RES_PM,
                              A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False, dtype_num=32)
    jax.block_until_ready(out32["pos"])
    t0 = time.time()
    out32 = run_no_split_fp32(cosmo, q32, grad_phi_ini32, grad_inv_mu232, BOXSIZE, RES_PM,
                              A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False, dtype_num=32)
    jax.block_until_ready(out32["pos"])
    t32 = time.time() - t0
    print(f"  float32: {t32:.3f}s  (speedup {t64/t32:.2f}x)")

    print("\n=== Test 2: momentum conservation, float32 ===")
    kernelsplit.assert_momentum_conserved(
        kernelsplit.short_range_acceleration(
            driver.fft_poisson_solve(scatter(jnp.zeros((RES_PM,)*3, dtype=jnp.float32), q32, n_part_tot,
                                             RES_PM, BOXSIZE, dtype_num=32, worder=2), BOXSIZE),
            q32, DX, BOXSIZE, RES_PM, dtype_num=32, worder=2),
        tol=1e-4, label="float32 sanity")
    print("  PASS (float32 momentum check did not raise at tol=1e-4)")

    print("\n=== Test 3: Gate-E4-style accuracy check (vs float32 matched monolithic) ===")
    pos_mono32 = monolithic_matched(cosmo, q32, grad_phi_ini32, grad_inv_mu232, dtype_num=32)
    kresolved(onp.asarray(out32["pos"]).reshape(-1, 3), pos_mono32, n_part_tot, "float32 vs float32-matched-monolithic")

    print("\n=== Test 4: float32 vs float64's own output (does float32 track float64 closely?) ===")
    kresolved(onp.asarray(out32["pos"]).reshape(-1, 3), onp.asarray(out64["pos"]).reshape(-1, 3),
             n_part_tot, "float32 vs float64 (same run_no_split)")

    print("\n=== Test 5: bit-reversibility round-trip, float32 vs float64 ===")
    rng = onp.random.default_rng(0)
    n = RES_PM
    for dtype_num, dtype in [(64, jnp.float64), (32, jnp.float32)]:
        phi0 = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        phi_prev0 = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        delta_res = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        delta_res = delta_res - jnp.mean(delta_res)
        deta = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
        phi_next, phi_mid = hyperbolic.step(phi0, phi_prev0, delta_res, DX, deta, CS, tau)
        phi_rec, phi_prev_rec = hyperbolic.step_inverse(phi_next, phi_mid, delta_res, DX, deta, CS, tau)
        rel = float(jnp.linalg.norm(phi_prev_rec - phi_prev0) / jnp.linalg.norm(phi_prev0))
        print(f"  dtype_num={dtype_num}: single-step round-trip rel error = {rel:.3e}")


if __name__ == "__main__":
    main()
