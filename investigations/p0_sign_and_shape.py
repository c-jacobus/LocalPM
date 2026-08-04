"""P0 -- sign and shape (the branch point). See conversation for full spec.

Fixed configuration: N=256, L_box=1000 h^-1Mpc, dx=3.90625, k_F=2pi/L_box, k_Nyq=pi*N/L_box,
z_init=49, a_end=1.0, N_p=6, seed reported below. Reference = DISCO-DJ BullFrog, N_p=6, same seed,
same ICs. This reuses the SAME kernel-split configuration as the existing E2 test
(hyppm.driver.run_kernelsplit, rs=4*dx_respm, res_pm=192, cs=1.0, n_sub=250) -- not a fresh
parameter choice -- and reports signed T(k)-1 (T = sqrt(P_hyp/P_ref)) in 12 log-spaced k-bins from
2*k_F to k_Nyq, alongside the shell-averaged CIC FORCE window W_shell (deposit x interpolate,
i.e. squared single-CIC-application window), computed on the res=256 analysis mesh (dx=3.90625 --
verified by direct numerical check against the quoted expected W_shell values, which matched this
dx and NOT the res_pm=192 force-mesh dx of 5.208).
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid

from hyppm import driver, forcesplit, diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N = 256
BOXSIZE = 1000.0
DX = BOXSIZE / N
K_F = 2 * onp.pi / BOXSIZE
K_NYQ = onp.pi * N / BOXSIZE
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES_PM = 192
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

RS = 4.0 * (BOXSIZE / RES_PM)
CS = 1.0
N_SUB = 250
KERNEL = "gaussian"
DECONV = "none"

N_BINS = 12


def W_force_shell(shape, boxsize, dx, n_bins, bin_edges):
    """Shell-averaged CIC force window (deposit x interpolate = single-CIC-window squared),
    evaluated numerically on the actual 3D Fourier grid (not the 1D formula at |k|, which
    differs from the true shell average by tens of percent near Nyquist for an anisotropic mesh).
    """
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=False, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kx, ky, kz = k_vecs
    s = lambda q: onp.sinc(q * dx / (2 * onp.pi))
    W = (s(kx) * s(ky) * s(kz)) ** 4
    k_mag = onp.asarray(get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=False, full=False,
                                        relative=False, dtype_num=64, with_jax=False)["|k|"])
    _, W_shell, n_modes = diagnostics._bin_radially(W, k_mag, bin_edges)
    return W_shell, n_modes


def main():
    dj = DiscoDJ(dim=3, res=N, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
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

    print(f"config: N={N} L_box={BOXSIZE} dx={DX:.5f} k_F={K_F:.5f} k_Nyq={K_NYQ:.4f} seed={SEED}")

    out_ours = driver.run_kernelsplit(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                      A_INI, A_END, N_P, RS, cs=CS, n_sub=N_SUB)
    pos_ours = jnp.asarray(out_ours["pos"]).reshape(-1, 3)

    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_ref = jnp.asarray(X_final).reshape(-1, 3)

    mesh0 = jnp.zeros((N,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, N, BOXSIZE, dtype_num=64, worder=2))
    delta_ref = onp.asarray(scatter(mesh0, pos_ref, n_part_tot, N, BOXSIZE, dtype_num=64, worder=2))

    bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_NYQ), N_BINS + 1)

    # Reimplement power/cross-power with CUSTOM log bin edges (diagnostics.power_spectrum's own
    # binning is linear-only), same normalization convention as hyppm.diagnostics.
    dim = 3
    d1k = jnp.fft.rfftn(delta_ours)
    d2k = jnp.fft.rfftn(delta_ref)
    p11 = onp.asarray((d1k * jnp.conj(d1k)).real) * (BOXSIZE ** dim) / (N ** (2 * dim))
    p22 = onp.asarray((d2k * jnp.conj(d2k)).real) * (BOXSIZE ** dim) / (N ** (2 * dim))
    p12 = onp.asarray((d1k * jnp.conj(d2k)).real) * (BOXSIZE ** dim) / (N ** (2 * dim))

    k_grid = onp.asarray(get_fourier_grid((N,) * dim, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                          relative=False, dtype_num=64, with_jax=False)["|k|"])

    k_mean, p11_b, n_modes = diagnostics._bin_radially(p11, k_grid, bin_edges)
    _, p22_b, _ = diagnostics._bin_radially(p22, k_grid, bin_edges)
    _, p12_b, _ = diagnostics._bin_radially(p12, k_grid, bin_edges)

    with onp.errstate(divide="ignore", invalid="ignore"):
        r_k = p12_b / onp.sqrt(p11_b * p22_b)
        T_k = onp.sqrt(p11_b / p22_b)

    W_shell, n_modes_w = W_force_shell((N,) * dim, BOXSIZE, DX, N_BINS, bin_edges)

    bins = []
    print(f"\nP0 | kernel={KERNEL} deconv={DECONV} N_sub={N_SUB} seed={SEED}")
    print(f"{'k':>8} {'Nmod':>8} {'T-1':>9} {'1-r':>9} {'W_sh':>8} {'(T-1)/(W_sh-1)':>16}")
    for i in range(N_BINS):
        if n_modes[i] == 0:
            continue
        t_minus_1 = float(T_k[i] - 1.0)
        one_minus_r = float(1.0 - r_k[i])
        w = float(W_shell[i])
        denom = w - 1.0
        ratio = (t_minus_1 / denom) if abs(denom) > 1e-3 else None
        bins.append({
            "k": float(k_mean[i]), "n_modes": int(n_modes[i]),
            "T_minus_1": t_minus_1, "one_minus_r": one_minus_r,
            "W_shell": w, "T_over_Wm1": ratio,
        })
        ratio_str = f"{ratio:16.3f}" if ratio is not None else f"{'—':>16}"
        print(f"{k_mean[i]:8.4f} {int(n_modes[i]):8d} {t_minus_1:9.4f} {one_minus_r:9.2e} {w:8.4f} {ratio_str}")

    scalars = {}
    for kt in [0.3, 0.5, 0.75]:
        idx = int(onp.argmin(onp.abs(onp.array([b['k'] for b in bins]) - kt)))
        scalars[f"T_minus_1_near_k{kt}"] = bins[idx]["T_minus_1"]
    scalars["max_one_minus_r_below_0.75"] = float(onp.max([b["one_minus_r"] for b in bins if b["k"] < 0.75]))

    result = {
        "test_id": "P0",
        "config": {"N": N, "L_box": BOXSIZE, "dx": DX, "seed": SEED, "N_p": N_P,
                  "N_sub": N_SUB, "kernel": KERNEL, "r_s_over_dx_respm": RS / (BOXSIZE / RES_PM),
                  "rs": RS, "res_pm": RES_PM, "deconv": DECONV, "a_end": A_END,
                  "reference": "discodj_bullfrog_Np6"},
        "bins": bins,
        "scalars": scalars,
    }
    with open(RESULTS_DIR / "p0_sign_and_shape.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
