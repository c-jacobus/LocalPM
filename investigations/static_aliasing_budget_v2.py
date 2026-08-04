"""Static aliasing budget v2: a CLEAN on-grid comparison, replacing v1's CIC-scatter round-trip
(which needed a density floor hack to avoid NaN in near-empty cells, and whose own error
contribution was never isolated from the true aliasing budget).

Method: deposit particles at BOTH the fine (res_pm) and coarse (res_coarse) resolutions directly
(as production would), solve A_long on each mesh in full complex Fourier space (fftn, not rfftn,
for explicit symmetric index control), then extract the EXACT low-k block from the fine mesh's
FFT that corresponds to the coarse mesh's own resolved k-range (indices [0:res_coarse/2] and
[res_fine-res_coarse/2 : res_fine] per axis -- the standard ideal-decimation correspondence for
FFTs related by an integer factor). Compare coarse-mesh A_long directly against this extracted
block, mode by mode, k-binned. No particle-level re-deposit, no density floor, no round-trip.

Tests both the current production screened filter (S ~ k^-2 tail) and the proposed squared-screened
filter (S ~ k^-4 tail, per the conversation) to see whether either is adequately represented by a
4x-coarser mesh below the coarse mesh's own Nyquist.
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

from hyppm import kernelsplit

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
RES_COARSE = 96  # 4x coarser, matching the rs=4*dx_fine convention (192/48 = 4 exactly)
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX_FINE = BOXSIZE / RES_PM
MU = 1.0 / (4.0 * DX_FINE)
N_BINS = 10
K_F = 2 * onp.pi / BOXSIZE
K_CUT = onp.pi * RES_COARSE / BOXSIZE  # coarse mesh's own Nyquist


def S_screened(lam, mu):
    return mu ** 2 / (mu ** 2 - lam)


def S_squared_screened(lam, mu):
    return mu ** 4 / (mu ** 2 - lam) ** 2


def full_k_vecs(res, boxsize):
    """Full (not rfft-truncated) sparse k-vectors for a real fftn/ifftn round trip."""
    freqs = jnp.fft.fftfreq(res, d=boxsize / res) * 2 * jnp.pi
    shape_for = lambda ax: tuple(res if a == ax else 1 for a in range(3))
    return [freqs.reshape(shape_for(ax)) for ax in range(3)]


def long_force_potential_fft(delta, boxsize, res, mu, S_fn):
    """A_long's Fourier-space vector field (fftn convention, full complex), NOT gathered --
    stays on the grid for a direct spectral comparison. Returns list of 3 complex arrays."""
    dx = boxsize / res
    k_vecs = full_k_vecs(res, boxsize)
    lam = kernelsplit.lambda_disc(k_vecs, dx)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S = S_fn(lam, mu)
    G_long_hat = G_hat_disc * S
    fdelta = jnp.fft.fftn(delta) / delta.size  # normalize by N^3 so coefficients at a shared
    # physical k are directly comparable across different mesh resolutions (jnp.fft.fftn's raw
    # output otherwise differs by (res_fine/res_coarse)^3 at the SAME k purely from the unnormalized
    # DFT convention -- confirmed empirically: ratio was exactly 64.1-64.2 for res 192 vs 48,
    # matching (192/48)^3 = 64 to within CIC-deposit-resolution noise, not a real physics effect)
    fphi = G_long_hat * fdelta
    return [-kernelsplit.D1_symbol(kv, dx) * fphi for kv in k_vecs]  # A_long = -grad(phi)


def extract_coarse_block(fine_hat, res_fine, res_coarse):
    """Exact low-k Fourier block from a fine fftn array corresponding to a coarse mesh's own
    resolved k-range (ideal decimation correspondence for res_fine = integer * res_coarse)."""
    half = res_coarse // 2
    idx = onp.concatenate([onp.arange(0, half), onp.arange(res_fine - half, res_fine)])
    return fine_hat[onp.ix_(idx, idx, idx)]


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

    mesh_fine = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_fine = scatter(mesh_fine, pos, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    mesh_coarse = jnp.zeros((RES_COARSE,) * 3, dtype=jnp.float64)
    delta_coarse = scatter(mesh_coarse, pos, n_part_tot, RES_COARSE, BOXSIZE, dtype_num=64, worder=2)

    # k-grid for binning, matching the COARSE mesh's own resolved range
    k_vecs_coarse = full_k_vecs(RES_COARSE, BOXSIZE)
    kx, ky, kz = k_vecs_coarse
    k2 = kx ** 2 + ky ** 2 + kz ** 2  # broadcasts to (RES_COARSE,)*3 via sparse per-axis shapes
    k_mag = onp.asarray(jnp.sqrt(jnp.broadcast_to(k2, (RES_COARSE,) * 3)))
    bin_edges = onp.linspace(K_F, K_CUT, N_BINS + 1)

    results = {}
    for name, S_fn in [("screened (k^-2)", S_screened), ("squared-screened (k^-4)", S_squared_screened)]:
        A_fine_hat = long_force_potential_fft(delta_fine, BOXSIZE, RES_PM, MU, S_fn)     # 3 x (192,192,192) complex
        A_coarse_hat = long_force_potential_fft(delta_coarse, BOXSIZE, RES_COARSE, MU, S_fn)  # 3 x (48,48,48)

        total_resid = onp.zeros((RES_COARSE,) * 3)
        total_ref = onp.zeros((RES_COARSE,) * 3)
        for ax in range(3):
            fine_block = onp.asarray(extract_coarse_block(A_fine_hat[ax], RES_PM, RES_COARSE))
            coarse_full = onp.asarray(A_coarse_hat[ax])
            total_resid += onp.abs(coarse_full - fine_block) ** 2
            total_ref += onp.abs(fine_block) ** 2

        rows = []
        print(f"\n--- {name}: coarse (res={RES_COARSE}) vs fine-mesh's own low-k content, k_cut={K_CUT:.4f} ---")
        print(f"{'k':>8} {'Nmod':>8} {'rel_err':>10}")
        for i in range(N_BINS):
            mask = (k_mag >= bin_edges[i]) & (k_mag < bin_edges[i + 1])
            n = int(mask.sum())
            if n == 0:
                continue
            err = float(onp.sqrt(total_resid[mask].sum() / (total_ref[mask].sum() + 1e-300)))
            k_mean = float(k_mag[mask].mean())
            rows.append({"k": k_mean, "n_modes": n, "rel_err": err})
            print(f"{k_mean:8.4f} {n:8d} {err:10.6f}")
        results[name] = rows

    with open(RESULTS_DIR / "static_aliasing_budget_v2.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "res_coarse": RES_COARSE, "mu": MU, "k_cut": K_CUT},
                  "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
