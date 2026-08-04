"""Clean decomposition of Fix 1's total error vs DISCO-DJ's true (order-4 spectral, continuum
Laplacian) reference into two additive pieces:

  1. SPLIT error: Fix 1 (long+short, split) vs a MONOLITHIC reference using the EXACT SAME
     operators Fix 1 itself uses (lambda_disc Laplacian, D1_symbol gradient) -- zero discretization
     mismatch by construction, so any remaining difference is purely from splitting the force into
     two channels (one FFT, one local relaxation) instead of solving it as one piece.
  2. DISCRETIZATION systematic: that same lambda_disc+D1 monolithic reference vs DISCO-DJ's own
     true (order-4 spectral, continuum) reference -- the "bounded, standard FD-gradient
     discretization choice every FD-gradient PM code carries" (per the conversation), decoupled
     entirely from anything about hyppm's split architecture.

Total error (Fix 1 vs true reference) should approximately equal (1) + (2) combined -- reported
side by side, not asserted equal, since 1-r doesn't strictly add.
"""
import gc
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

from hyppm import driver, forcesplit, hyperbolic, diagnostics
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
K_F = 2 * onp.pi / BOXSIZE
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
N_BINS = 14


def lambda_disc(k_vecs, dx):
    return -(4.0 / dx ** 2) * sum(jnp.sin(kv * dx / 2.0) ** 2 for kv in k_vecs)


def D1_symbol(kv, dx):
    return 1j * jnp.sin(kv * dx) / dx


def gathered(grid_axes, pos, n_part_tot, res, boxsize):
    return jnp.stack([gather(grid_axes[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                             dtype_num=64, worder=2) for ax in range(3)], axis=-1)


def run_monolithic_lambdadisc_D1(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end, n_p):
    """Monolithic (unsplit) force, using EXACTLY Fix 1's own operators: lambda_disc Laplacian,
    D1_symbol gradient. Zero discretization mismatch with Fix 1 by construction."""
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (res_pm,) * 3
    dx = boxsize / res_pm
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    lam = lambda_disc(k_vecs, dx)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)

    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=64, worder=2)
        fdelta = jnp.fft.rfftn(delta_actual)
        fphi = G_hat_disc * fdelta
        grid = [-jnp.fft.irfftn(D1_symbol(kv, dx) * fphi, s=shape) for kv in k_vecs]
        A_mid = gathered(grid, x_mid, n_part_tot, res_pm, boxsize)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


def run_fix1(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end, n_p, mu, n_sub):
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (res_pm,) * 3
    dx = boxsize / res_pm
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    lam = lambda_disc(k_vecs, dx)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S_disc = mu ** 2 / (mu ** 2 - lam)
    G_long_hat_disc = G_hat_disc * S_disc
    tau = float(hyperbolic.critical_damping(CS, mu))
    deta = float(hyperbolic.max_stable_deta(dx, CS, safety=SAFETY))
    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=64, worder=2)
        fdelta = jnp.fft.rfftn(delta_actual)
        long_grid = [-jnp.fft.irfftn(D1_symbol(kv, dx) * G_long_hat_disc * fdelta, s=shape) for kv in k_vecs]
        A_long = gathered(long_grid, x_mid, n_part_tot, res_pm, boxsize)

        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, delta_actual, dx, deta, CS, tau, mu=mu), None
        (phi_short, phi_short_prev), _ = jax.lax.scan(body, (phi_short, phi_short_prev), None, length=n_sub)
        short_grid = [-local_gradient(phi_short, dx, axis=ax) for ax in range(3)]
        A_short = gathered(short_grid, x_mid, n_part_tot, res_pm, boxsize)

        A_mid = A_long + A_short
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


def summarize(delta_a, delta_b, boxsize, res_viz, label):
    d1k = jnp.fft.rfftn(jnp.asarray(delta_a))
    d2k = jnp.fft.rfftn(jnp.asarray(delta_b))
    p11 = onp.asarray((d1k * jnp.conj(d1k)).real) * (boxsize ** 3) / (res_viz ** 6)
    p22 = onp.asarray((d2k * jnp.conj(d2k)).real) * (boxsize ** 3) / (res_viz ** 6)
    p12 = onp.asarray((d1k * jnp.conj(d2k)).real) * (boxsize ** 3) / (res_viz ** 6)
    k_grid = onp.asarray(get_fourier_grid((res_viz,) * 3, boxsize=boxsize, sparse_k_vecs=False, full=False,
                                          relative=False, dtype_num=64, with_jax=False)["|k|"])
    bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_NYQ_RESPM), N_BINS + 1)
    k_mean, p11_b, n_modes = diagnostics._bin_radially(p11, k_grid, bin_edges)
    _, p22_b, _ = diagnostics._bin_radially(p22, k_grid, bin_edges)
    _, p12_b, _ = diagnostics._bin_radially(p12, k_grid, bin_edges)
    with onp.errstate(divide="ignore", invalid="ignore"):
        r_k = p12_b / onp.sqrt(p11_b * p22_b)
        T_k = onp.sqrt(p11_b / p22_b)
    print(f"\n--- {label} ---")
    print(f"{'k':>8} {'Nmod':>8} {'T-1':>9} {'1-r':>9}")
    rows = []
    for i in range(N_BINS):
        if n_modes[i] == 0:
            continue
        row = {"k": float(k_mean[i]), "n_modes": int(n_modes[i]), "T_minus_1": float(T_k[i] - 1.0),
              "one_minus_r": float(1.0 - r_k[i])}
        rows.append(row)
        print(f"{row['k']:8.4f} {row['n_modes']:8d} {row['T_minus_1']:9.4f} {row['one_minus_r']:9.2e}")
    from hyppm import diagnostics as _diag
    k_r_c, r_k_c, nm_r_c = _diag.cross_correlation_coefficient(onp.asarray(delta_a), onp.asarray(delta_b), boxsize)
    k_t_c, p_o_c, nm_t_c = _diag.power_spectrum(onp.asarray(delta_a), boxsize)
    _, p_f_c, _ = _diag.power_spectrum(onp.asarray(delta_b), boxsize)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k_c = p_o_c / p_f_c
    cumulative = {}
    for kt in [0.3, 0.5, K_NYQ_RESPM, 0.75, 1.0]:
        mr = (nm_r_c > 0) & (k_r_c <= kt)
        mt = (nm_t_c > 0) & (k_t_c <= kt)
        max_1mr = float(onp.max(1 - r_k_c[mr])) if onp.any(mr) else None
        max_pdev = float(onp.max(onp.abs(t_k_c[mt] - 1))) if onp.any(mt) else None
        cumulative[f"k<{kt:.3f}"] = {"max_1-r": max_1mr, "max_|Pratio-1|": max_pdev}
        print(f"  cumulative k<{kt:.3f}: max_1-r={max_1mr:.5f}  max_|Pratio-1|={max_pdev:.5f}")
    return rows, cumulative


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]

    print("=== DISCO-DJ true reference (first) ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_true = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    gc.collect()

    print("=== monolithic lambda_disc+D1 reference (Fix 1's own operators, unsplit) ===")
    pos_mono_matched = run_monolithic_lambdadisc_D1(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P)
    gc.collect()

    print("=== Fix 1 (split) ===")
    pos_fix1 = run_fix1(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P, MU, N_SUB)
    gc.collect()

    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_true = scatter(mesh0, jnp.asarray(pos_true), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2)
    delta_mono_matched = scatter(mesh0, jnp.asarray(pos_mono_matched), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2)
    delta_fix1 = scatter(mesh0, jnp.asarray(pos_fix1), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2)

    rows_a, cum_a = summarize(delta_fix1, delta_mono_matched, BOXSIZE, res_viz,
                              "(1) SPLIT ERROR: Fix1 (split) vs monolithic lambda_disc+D1 (same operators)")
    rows_b, cum_b = summarize(delta_mono_matched, delta_true, BOXSIZE, res_viz,
                              "(2) DISCRETIZATION SYSTEMATIC: monolithic lambda_disc+D1 vs DISCO-DJ true reference")
    rows_c, cum_c = summarize(delta_fix1, delta_true, BOXSIZE, res_viz,
                              "(3) TOTAL: Fix1 (split) vs DISCO-DJ true reference (should be ~ (1)+(2) combined)")

    with open(RESULTS_DIR / "decomposition_split_vs_discretization.json", "w") as f:
        json.dump({"split_error": {"rows": rows_a, "cumulative": cum_a},
                  "discretization_systematic": {"rows": rows_b, "cumulative": cum_b},
                  "total": {"rows": rows_c, "cumulative": cum_c}}, f, indent=2)


if __name__ == "__main__":
    main()
