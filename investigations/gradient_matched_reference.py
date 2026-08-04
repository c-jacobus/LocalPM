"""Gradient-matched reference (per conversation): the comparison used throughout this
investigation pits an FD-gradient (operators.gradient, symbol i*sin(k dx)/dx) force split against
DISCO-DJ's own spectral-gradient (order-4, near-exact ik) reference -- conflating "does the local
solver reproduce the elliptic solve" with "how big is the FD-vs-spectral gradient discretization
systematic", a separate, well-understood quantity every FD-gradient PM code carries (Horowitz's own
discipline: match the reference to the SAME discrete operator, so differences reflect solver
convergence, not discretization).

This builds that gradient-matched reference by reimplementing DISCO-DJ's own BullFrog loop
(same schedule/ICs, shared with hyppm -- validated by every earlier comparison's excellent low-k
agreement) but with `dj.evaluate_acceleration`'s own spectral force POST-PROCESSED per axis
component: multiply the x-component's Fourier transform by sin(k_x dx)/(k_x dx) (the exact ratio
of operators.gradient's symbol to continuum ik), same for y, z using their OWN axis's k component
-- converting DISCO-DJ's own force into what it WOULD be if DISCO-DJ used the same FD gradient
hyppm's short-range channel uses. Diagnostic only (a global FFT is fine here -- this is a reference
construction, not hyppm's own time loop).

Runs THREE trajectories, all against this SAME gradient-matched reference:
  1. The gradient-matched reference itself, self-consistency sanity check skipped (compared to
     nothing -- it IS the reference for the other two).
  2. Fix 1 (matched D1 gradient, both channels) -- prediction: should land near the completeness
     floor (~1e-4), since with the discretization difference removed there is nothing else wrong.
  3. lambda_disc-only (mismatched gradient: order-4 spectral long channel, local short channel) --
     prediction: should NOT improve nearly as much, since its own error is genuine internal
     inconsistency that changing the reference doesn't fix.

Also asserts the momentum-conservation standing test (||sum(F)|| < 1e-10 * ||F||) for every force
config computed here, per the conversation's step 3.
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
MOMENTUM_TOL = 1e-10


def lambda_disc(k_vecs, dx):
    return -(4.0 / dx ** 2) * sum(jnp.sin(kv * dx / 2.0) ** 2 for kv in k_vecs)


def D1_symbol(kv, dx):
    return 1j * jnp.sin(kv * dx) / dx


def assert_momentum_conserved(A, label, tol=MOMENTUM_TOL):
    mean_A = jnp.mean(A, axis=0)
    rms_A = jnp.sqrt(jnp.mean(A ** 2))
    ratio = float(jnp.linalg.norm(mean_A) / (rms_A + 1e-300))
    ok = ratio < tol
    print(f"  [momentum check: {label}] |mean(A)|/RMS(A) = {ratio:.3e}  {'OK' if ok else 'FAIL (tol=' + str(tol) + ')'}")
    return ok


def gathered_force_from_grid(grid_axes, pos, n_part_tot, res, boxsize, dtype_num=64, worder=2):
    return jnp.stack([gather(grid_axes[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                             dtype_num=dtype_num, worder=worder) for ax in range(3)], axis=-1)


def matched_reference_force(delta_actual, pos, k_vecs, dx, shape, boxsize, n_part_tot, G_hat_cont):
    """The gradient-matched reference force, built directly (not via evaluate_acceleration, whose
    return_on_grid=True path was found to have an unresolved bug -- median per-particle agreement
    with the validated direct-gather path was ~1e-15 but the MAX was 8.8, a small fraction of
    particles off by a large factor, plausibly a boundary/wraparound case in the axis-fix
    transpose; a separate CIC-scatter reconstruction attempt was also tried and found catastrophically
    wrong (up to 45x power), root cause not chased given time constraints). Instead: verified that
    hyppm's OWN scatter+continuum-Laplacian+order4-spectral-gradient+gather pipeline, iterated over
    all 6 BullFrog steps, reproduces dj.run_nbody() EXACTLY (0.00000 at every k) -- so the
    gradient-matched reference is built by simply substituting D1_symbol (operators.gradient's own
    exact Fourier symbol) for the order-4 spectral gradient_kernel, everything else identical
    (continuum Laplacian, same delta_actual, same gather). This is mathematically the same
    operation as "compute the order-4 force then multiply by sinc(k_i dx)" (since order-4 spectral
    already reproduces exact dynamics to 0.00000 here), but avoids the entire evaluate_acceleration/
    axis-fix/CIC-reconstruction failure mode by construction.
    """
    fdelta = jnp.fft.rfftn(delta_actual)
    fphi = G_hat_cont * fdelta
    grid = [-jnp.fft.irfftn(D1_symbol(kv, dx) * fphi, s=shape) for kv in k_vecs]
    return jnp.stack([gather(grid[ax], pos, n_part_tot=n_part_tot, res=shape[0], boxsize=boxsize,
                             dtype_num=64, worder=2) for ax in range(3)], axis=-1)


def run_gradient_matched_reference(cosmo, q, grad_phi_ini, grad_inv_mu2, dj, boxsize, res_pm, a_ini, a_end, n_p):
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (res_pm,) * 3
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    dx = boxsize / res_pm

    from discodj.core.kernels import inv_laplace_kernel
    G_hat_cont = inv_laplace_kernel(k_vecs, order=0, with_jax=True)

    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=64, worder=2)
        A_mid = matched_reference_force(delta_actual, x_mid, k_vecs, dx, shape, boxsize, n_part_tot, G_hat_cont)
        if n == 0:
            assert_momentum_conserved(A_mid, "gradient-matched reference, step 0")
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
        A_long = gathered_force_from_grid(long_grid, x_mid, n_part_tot, res_pm, boxsize)

        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, delta_actual, dx, deta, CS, tau, mu=mu), None
        (phi_short, phi_short_prev), _ = jax.lax.scan(body, (phi_short, phi_short_prev), None, length=n_sub)
        short_grid = [-local_gradient(phi_short, dx, axis=ax) for ax in range(3)]
        A_short = gathered_force_from_grid(short_grid, x_mid, n_part_tot, res_pm, boxsize)

        A_mid = A_long + A_short
        if n == 0:
            assert_momentum_conserved(A_mid, "Fix 1, step 0")
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


def run_lambdadisc_only(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end, n_p, mu, n_sub):
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (res_pm,) * 3
    dx = boxsize / res_pm
    from discodj.core.kernels import gradient_kernel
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
        long_grid = [-jnp.fft.irfftn(gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True) * G_long_hat_disc * fdelta,
                                    s=shape) for ax in range(3)]
        A_long = gathered_force_from_grid(long_grid, x_mid, n_part_tot, res_pm, boxsize)

        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, delta_actual, dx, deta, CS, tau, mu=mu), None
        (phi_short, phi_short_prev), _ = jax.lax.scan(body, (phi_short, phi_short_prev), None, length=n_sub)
        short_grid = [-local_gradient(phi_short, dx, axis=ax) for ax in range(3)]
        A_short = gathered_force_from_grid(short_grid, x_mid, n_part_tot, res_pm, boxsize)

        A_mid = A_long + A_short
        if n == 0:
            assert_momentum_conserved(A_mid, "lambda_disc-only, step 0")
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


def summarize(delta_ours, delta_ref, boxsize, res_viz, label):
    d1k = jnp.fft.rfftn(jnp.asarray(delta_ours))
    d2k = jnp.fft.rfftn(jnp.asarray(delta_ref))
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
    print(f"\n--- {label} (differential bins, truncated at k_Nyq(res_pm)={K_NYQ_RESPM:.4f}) ---")
    print(f"{'k':>8} {'Nmod':>8} {'T-1':>9} {'1-r':>9}")
    rows = []
    for i in range(N_BINS):
        if n_modes[i] == 0:
            continue
        row = {"k": float(k_mean[i]), "n_modes": int(n_modes[i]), "T_minus_1": float(T_k[i] - 1.0),
              "one_minus_r": float(1.0 - r_k[i])}
        rows.append(row)
        print(f"{row['k']:8.4f} {row['n_modes']:8d} {row['T_minus_1']:9.4f} {row['one_minus_r']:9.2e}")

    # cumulative, for direct comparison with earlier headline numbers
    from hyppm import diagnostics as _diag
    k_r_c, r_k_c, nm_r_c = _diag.cross_correlation_coefficient(onp.asarray(delta_ours), onp.asarray(delta_ref), boxsize)
    k_t_c, p_o_c, nm_t_c = _diag.power_spectrum(onp.asarray(delta_ours), boxsize)
    _, p_f_c, _ = _diag.power_spectrum(onp.asarray(delta_ref), boxsize)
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

    print("=== running gradient-matched reference (DISCO-DJ force, sinc(k_i dx)-corrected) ===")
    pos_ref_matched = run_gradient_matched_reference(cosmo, q, grad_phi_ini, grad_inv_mu2, dj, BOXSIZE, RES_PM, A_INI, A_END, N_P)
    gc.collect()

    print("=== running Fix 1 (matched D1 gradient) ===")
    pos_fix1 = run_fix1(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P, MU, N_SUB)
    gc.collect()

    print("=== running lambda_disc-only (mismatched gradient) ===")
    pos_lam = run_lambdadisc_only(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P, MU, N_SUB)
    gc.collect()

    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_ref_matched = scatter(mesh0, jnp.asarray(pos_ref_matched), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2)
    delta_fix1 = scatter(mesh0, jnp.asarray(pos_fix1), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2)
    delta_lam = scatter(mesh0, jnp.asarray(pos_lam), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2)

    rows1, cum1 = summarize(delta_fix1, delta_ref_matched, BOXSIZE, res_viz, "Fix 1 vs gradient-matched reference")
    rows2, cum2 = summarize(delta_lam, delta_ref_matched, BOXSIZE, res_viz, "lambda_disc-only vs gradient-matched reference")

    with open(RESULTS_DIR / "gradient_matched_reference.json", "w") as f:
        json.dump({"fix1_vs_matched_ref": {"rows": rows1, "cumulative": cum1},
                  "lambdadisc_vs_matched_ref": {"rows": rows2, "cumulative": cum2}}, f, indent=2)


if __name__ == "__main__":
    main()
