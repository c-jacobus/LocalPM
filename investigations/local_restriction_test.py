"""Test whether a CHEAP, LOCAL (non-FFT) density restriction operator -- repeated small-stencil
smoothing followed by subsampling -- can approximate the EXACT (FFT-truncation) restriction well
enough to fix telescoping bands' real bottleneck (telescoping_bands_test.py: an independent CIC
deposit per band introduces fresh, uncorrelated aliasing noise that makes multi-band WORSE than
single-band; an exact FFT-truncation restriction of the fine deposit fixes it, but requires a
fine-mesh FFT and so defeats the cost-saving point).

Local restriction operator: apply a separable 3-tap binomial smoothing stencil ([1/4, 1/2, 1/4],
periodic, via jnp.roll) N_SMOOTH times across all 3 axes, then subsample every FACTOR-th point.
This is a local, O(N^3) stencil convolution per pass -- genuinely cheap, no FFT anywhere in the
restriction itself (a small FFT is still used afterward to SOLVE G_long on the now-coarse mesh --
that part was never the expensive one; only the fine-mesh solve/restriction was).

Three candidate coarse-mesh densities, all solved for G_long (screened filter) via the SAME coarse
FFT solve, then compared (k-binned, Fourier space) against the fine-mesh G_long's own low-k content
(the ground truth, same methodology as static_aliasing_budget_v2.py):
  (a) delta_coarse_cic   -- independent CIC deposit at coarse res directly (the naive/bad case)
  (b) delta_coarse_local -- local smoothing + subsample of the fine-mesh deposit (the candidate)
  (c) delta_coarse_exact -- analytic FFT-truncation restriction of the fine-mesh deposit (the
                            ceiling; this is what telescoping_bands_test.py's positive result used)
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import kernelsplit

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
RES_COARSE = 48  # 4x coarser, matching the static_aliasing_budget's own worst-case (hardest) test
FACTOR = RES_PM // RES_COARSE
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX_FINE = BOXSIZE / RES_PM
MU = 1.0 / (4.0 * DX_FINE)
N_BINS = 10
K_F = 2 * onp.pi / BOXSIZE
K_CUT = onp.pi * RES_COARSE / BOXSIZE


def S_screened(lam, mu):
    return mu ** 2 / (mu ** 2 - lam)


def full_k_vecs(res, boxsize):
    freqs = jnp.fft.fftfreq(res, d=boxsize / res) * 2 * jnp.pi
    shape_for = lambda ax: tuple(res if a == ax else 1 for a in range(3))
    return [freqs.reshape(shape_for(ax)) for ax in range(3)]


def smooth_1d(field, axis):
    return 0.25 * jnp.roll(field, 1, axis=axis) + 0.5 * field + 0.25 * jnp.roll(field, -1, axis=axis)


def smooth_3d(field, n_passes):
    for _ in range(n_passes):
        for axis in range(3):
            field = smooth_1d(field, axis)
    return field


def local_restrict(field, factor, n_passes):
    smoothed = smooth_3d(field, n_passes)
    return smoothed[::factor, ::factor, ::factor]


def windowed_sinc_kernel(factor, half_width):
    """Hann-windowed sinc, a standard decimation anti-aliasing FIR filter -- compact support
    (2*half_width+1 taps), designed for cutoff matched to the coarse mesh's own Nyquist, unlike the
    iterated binomial filter's smooth (non-adjustable-sharpness) Gaussian-like rolloff."""
    x = onp.arange(-half_width, half_width + 1)
    h = onp.sinc(x / factor)
    window = onp.hanning(2 * half_width + 1) if half_width > 0 else onp.ones(1)
    h = h * window
    h = h / h.sum()
    return h


def apply_fir_1d(field, kernel, axis):
    half = len(kernel) // 2
    out = kernel[half] * field
    for i in range(1, half + 1):
        out = out + kernel[half + i] * jnp.roll(field, -i, axis=axis)
        out = out + kernel[half - i] * jnp.roll(field, i, axis=axis)
    return out


def sinc_restrict(field, factor, half_width):
    kernel = jnp.asarray(windowed_sinc_kernel(factor, half_width))
    smoothed = field
    for axis in range(3):
        smoothed = apply_fir_1d(smoothed, kernel, axis)
    return smoothed[::factor, ::factor, ::factor]


def exact_restrict_density(delta_fine, res_fine, res_coarse):
    fdelta = jnp.fft.fftn(delta_fine) / delta_fine.size
    half = res_coarse // 2
    idx = onp.concatenate([onp.arange(0, half), onp.arange(res_fine - half, res_fine)])
    fblock = onp.asarray(fdelta)[onp.ix_(idx, idx, idx)]
    # inverse transform at coarse resolution, renormalized for the coarse mesh's own convention
    return jnp.asarray(onp.fft.ifftn(fblock).real) * res_coarse ** 3


def long_force_potential_fft(delta, boxsize, res, mu, S_fn):
    dx = boxsize / res
    k_vecs = full_k_vecs(res, boxsize)
    lam = kernelsplit.lambda_disc(k_vecs, dx)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S = S_fn(lam, mu)
    G_long_hat = G_hat_disc * S
    fdelta = jnp.fft.fftn(delta) / delta.size
    fphi = G_long_hat * fdelta
    return [-kernelsplit.D1_symbol(kv, dx) * fphi for kv in k_vecs]


def extract_coarse_block(fine_hat, res_fine, res_coarse):
    half = res_coarse // 2
    idx = onp.concatenate([onp.arange(0, half), onp.arange(res_fine - half, res_fine)])
    return fine_hat[onp.ix_(idx, idx, idx)]


def rel_err_binned(fine_hat_full, approx_hat, res_fine, res_approx, k_f, n_bins):
    k_vecs = full_k_vecs(res_approx, BOXSIZE)
    kx, ky, kz = k_vecs
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k_mag = onp.asarray(jnp.sqrt(jnp.broadcast_to(k2, (res_approx,) * 3)))
    k_cut = onp.pi * res_approx / BOXSIZE
    bin_edges = onp.linspace(k_f, k_cut, n_bins + 1)

    total_resid = onp.zeros((res_approx,) * 3)
    total_ref = onp.zeros((res_approx,) * 3)
    for ax in range(3):
        fine_block = onp.asarray(extract_coarse_block(fine_hat_full[ax], res_fine, res_approx))
        approx_full = onp.asarray(approx_hat[ax])
        total_resid += onp.abs(approx_full - fine_block) ** 2
        total_ref += onp.abs(fine_block) ** 2

    rows = []
    for i in range(n_bins):
        mask = (k_mag >= bin_edges[i]) & (k_mag < bin_edges[i + 1])
        n = int(mask.sum())
        if n == 0:
            continue
        err = float(onp.sqrt(total_resid[mask].sum() / (total_ref[mask].sum() + 1e-300)))
        rows.append({"k": float(k_mag[mask].mean()), "n_modes": n, "rel_err": err})
    return rows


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

    def deposit(res):
        mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
        return scatter(mesh0, pos, n_part_tot, res, BOXSIZE, dtype_num=64, worder=2)

    delta_fine = deposit(RES_PM)
    delta_coarse_cic = deposit(RES_COARSE)
    delta_coarse_exact = exact_restrict_density(delta_fine, RES_PM, RES_COARSE)

    single_fine = long_force_potential_fft(delta_fine, BOXSIZE, RES_PM, MU, S_screened)

    A_cic = long_force_potential_fft(delta_coarse_cic, BOXSIZE, RES_COARSE, MU, S_screened)
    A_exact = long_force_potential_fft(delta_coarse_exact, BOXSIZE, RES_COARSE, MU, S_screened)

    rows_cic = rel_err_binned(single_fine, A_cic, RES_PM, RES_COARSE, K_F, N_BINS)
    rows_exact = rel_err_binned(single_fine, A_exact, RES_PM, RES_COARSE, K_F, N_BINS)

    results = {"cic": rows_cic, "exact": rows_exact}
    n_passes_list = [1, 2, 4, 8, 16, 32]
    for n_passes in n_passes_list:
        delta_coarse_local = local_restrict(delta_fine, FACTOR, n_passes)
        A_local = long_force_potential_fft(delta_coarse_local, BOXSIZE, RES_COARSE, MU, S_screened)
        rows_local = rel_err_binned(single_fine, A_local, RES_PM, RES_COARSE, K_F, N_BINS)
        results[f"local_n{n_passes}"] = rows_local

    half_width_list = [4, 8, 16, 24]
    for half_width in half_width_list:
        delta_coarse_sinc = sinc_restrict(delta_fine, FACTOR, half_width)
        A_sinc = long_force_potential_fft(delta_coarse_sinc, BOXSIZE, RES_COARSE, MU, S_screened)
        rows_sinc = rel_err_binned(single_fine, A_sinc, RES_PM, RES_COARSE, K_F, N_BINS)
        results[f"sinc_hw{half_width}"] = rows_sinc

    header = ["k"] + list(results.keys())
    print((" ".join(f"{h:>16}" for h in header)))
    n_rows = len(rows_cic)
    for i in range(n_rows):
        vals = [f"{rows_cic[i]['k']:16.4f}"]
        for key in results:
            vals.append(f"{results[key][i]['rel_err']:16.5f}")
        print(" ".join(vals))

    with open(RESULTS_DIR / "local_restriction_test.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "res_coarse": RES_COARSE, "factor": FACTOR,
                              "mu": MU, "k_cut": K_CUT, "n_passes_list": n_passes_list,
                              "half_width_list": half_width_list},
                  "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
