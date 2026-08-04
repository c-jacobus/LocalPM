"""P2-C rerun with Fix 1 (matched D1 gradient for the long channel), reported DIFFERENTIAL
(per-bin, not cumulative k<X) and truncated at k_Nyq(res_pm) -- cumulative bins integrate over
everything below and hide a differential (sinc-shaped) signature; res_pm's own Nyquist is where
the force mesh stops resolving anything, so quoting deficits above it is meaningless.

Also overlays the measured differential T(k)-1 against the PREDICTED shape from the gradient
symbol alone: sinc(k dx) = sin(k dx)/(k dx) (2nd-order central difference, the pre-Fix-1 long-vs-
short mismatch) and sinc(k dx/2) (the staggered gradient's factor, for reference/Fix-2 context) --
the closure check the last two sessions skipped.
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
from discodj.core.kernels import inv_laplace_kernel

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

    print("=== DISCO-DJ FFT reference (computed FIRST, see ninth-session ordering note) ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    gc.collect()

    dtype = jnp.float64
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (RES_PM,) * 3
    k_vecs = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    lam = lambda_disc(k_vecs, DX)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S_disc = MU ** 2 / (MU ** 2 - lam)
    G_long_hat_disc = G_hat_disc * S_disc

    tau = float(hyperbolic.critical_damping(CS, MU))
    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))

    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    print("=== running Fix-1 (matched D1 gradient) screened kernel-split BullFrog loop ===")
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)

        fdelta = jnp.fft.rfftn(delta_actual)
        fphi_long = G_long_hat_disc * fdelta
        long_grid = [-jnp.fft.irfftn(D1_symbol(kv, DX) * fphi_long, s=shape) for kv in k_vecs]
        A_long = jnp.stack([gather(long_grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                   dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, delta_actual, DX, deta, CS, tau, mu=MU), None
        (phi_short, phi_short_prev), _ = jax.lax.scan(body, (phi_short, phi_short_prev), None, length=N_SUB)

        short_grid = [-local_gradient(phi_short, DX, axis=ax) for ax in range(3)]
        A_short = jnp.stack([gather(short_grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                    dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        A_mid = A_long + A_short
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    pos_ours = onp.asarray(x.reshape(-1, 3))

    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, jnp.asarray(pos_ours), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, jnp.asarray(pos_fft), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))

    dx_viz = BOXSIZE / res_viz
    k_vecs_viz = get_fourier_grid((res_viz,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                  relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kxv, kyv, kzv = k_vecs_viz

    d1k = jnp.fft.rfftn(delta_ours)
    d2k = jnp.fft.rfftn(delta_fft)
    p11 = onp.asarray((d1k * jnp.conj(d1k)).real) * (BOXSIZE ** 3) / (res_viz ** 6)
    p22 = onp.asarray((d2k * jnp.conj(d2k)).real) * (BOXSIZE ** 3) / (res_viz ** 6)
    p12 = onp.asarray((d1k * jnp.conj(d2k)).real) * (BOXSIZE ** 3) / (res_viz ** 6)
    k_grid = onp.asarray(get_fourier_grid((res_viz,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                          relative=False, dtype_num=64, with_jax=False)["|k|"])

    # DIFFERENTIAL bins, truncated at k_Nyq(res_pm) -- above that the force mesh resolves nothing
    bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_NYQ_RESPM), N_BINS + 1)
    k_mean, p11_b, n_modes = diagnostics._bin_radially(p11, k_grid, bin_edges)
    _, p22_b, _ = diagnostics._bin_radially(p22, k_grid, bin_edges)
    _, p12_b, _ = diagnostics._bin_radially(p12, k_grid, bin_edges)
    with onp.errstate(divide="ignore", invalid="ignore"):
        r_k = p12_b / onp.sqrt(p11_b * p22_b)
        T_k = onp.sqrt(p11_b / p22_b)

    print(f"\nres_pm={RES_PM}  k_Nyq(res_pm)={K_NYQ_RESPM:.4f}  (differential bins, NOT cumulative)")
    print(f"{'k':>8} {'Nmod':>8} {'T-1':>9} {'1-r':>9} {'sinc(kh)':>10} {'sinc(kh/2)':>10}")
    rows = []
    for i in range(N_BINS):
        if n_modes[i] == 0:
            continue
        kk = float(k_mean[i])
        u = kk * DX
        sinc_kh = onp.sin(u) / u if u > 0 else 1.0
        sinc_kh2 = onp.sin(u / 2) / (u / 2) if u > 0 else 1.0
        row = {"k": kk, "n_modes": int(n_modes[i]), "T_minus_1": float(T_k[i] - 1.0),
              "one_minus_r": float(1.0 - r_k[i]), "sinc_kh": float(sinc_kh), "sinc_kh2": float(sinc_kh2)}
        rows.append(row)
        print(f"{kk:8.4f} {int(n_modes[i]):8d} {row['T_minus_1']:9.4f} {row['one_minus_r']:9.2e} "
              f"{sinc_kh:10.4f} {sinc_kh2:10.4f}")

    # ALSO report the standard cumulative k<X metric (diagnostics' own linear-binned convention),
    # for direct comparison with the earlier (pre-Fix-1) headline numbers.
    from hyppm import diagnostics as _diag
    k_r_c, r_k_c, nm_r_c = _diag.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t_c, p_o_c, nm_t_c = _diag.power_spectrum(delta_ours, BOXSIZE)
    _, p_f_c, _ = _diag.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k_c = p_o_c / p_f_c
    cumulative = {}
    print(f"\n{'k<X (cumulative, old convention)':>36}")
    for kt in [0.1, 0.3, 0.5, 0.603, 0.75, 1.0]:
        mr = (nm_r_c > 0) & (k_r_c <= kt)
        mt = (nm_t_c > 0) & (k_t_c <= kt)
        max_1mr = float(onp.max(1 - r_k_c[mr])) if onp.any(mr) else None
        max_pdev = float(onp.max(onp.abs(t_k_c[mt] - 1))) if onp.any(mt) else None
        flag = "" if kt <= K_NYQ_RESPM else "  <-- ABOVE k_Nyq(res_pm), not physically meaningful"
        cumulative[f"k<{kt}"] = {"max_1-r": max_1mr, "max_|Pratio-1|": max_pdev}
        print(f"  k<{kt}: max_1-r={max_1mr:.5f}  max_|Pratio-1|={max_pdev:.5f}{flag}")

    with open(RESULTS_DIR / "p2d_fix1_differential.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "k_nyq_respm": K_NYQ_RESPM, "mu": MU, "n_sub": N_SUB},
                  "rows": rows, "cumulative_for_comparison": cumulative}, f, indent=2)


if __name__ == "__main__":
    main()
