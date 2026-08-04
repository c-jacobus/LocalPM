"""Static aliasing budget (per conversation, step 2 of the sequence): does A_long computed on a
COARSE mesh agree with A_long on the FINE mesh, differentially k-binned, for the screened filter
S=mu^2/(mu^2-lambda_disc) (decays k^-2, the current production filter) vs the squared-screened
filter S=mu^4/(mu^2-lambda_disc)^2 (decays k^-4, proposed to be adequately suppressed by a coarse
mesh)? De-risks Trial 2 (making the long channel actually cheap/local) before committing to
implementing either a coarse-mesh production path or telescoping bands.

Single static nonlinear (z=0) snapshot, no dynamics -- fast, and exactly what's needed to test
"is the k^-4 tail small enough for a coarse mesh to represent" before spending a day implementing it.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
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
RES_COARSE = 48  # 4x coarser, matching the rs=4*dx_fine convention
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX_FINE = BOXSIZE / RES_PM
MU = 1.0 / (4.0 * DX_FINE)
N_BINS = 10
K_F = 2 * onp.pi / BOXSIZE
K_CUT = onp.pi * RES_COARSE / BOXSIZE  # coarse mesh's own Nyquist -- the budget's target scale


def S_screened(lam, mu):
    return mu ** 2 / (mu ** 2 - lam)


def S_squared_screened(lam, mu):
    return mu ** 4 / (mu ** 2 - lam) ** 2


def long_force_on_mesh(delta, boxsize, res, mu, S_fn, pos, n_part_tot):
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    dx = boxsize / res
    lam = kernelsplit.lambda_disc(k_vecs, dx)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S = S_fn(lam, mu)
    G_long_hat = G_hat_disc * S
    fdelta = jnp.fft.rfftn(delta)
    fphi = G_long_hat * fdelta
    grid = [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, dx) * fphi, s=shape) for kv in k_vecs]
    return jnp.stack([gather(grid[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                             dtype_num=64, worder=2) for ax in range(3)], axis=-1)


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

    results = {}
    for name, S_fn in [("screened (k^-2)", S_screened), ("squared-screened (k^-4)", S_squared_screened)]:
        A_fine = long_force_on_mesh(delta_fine, BOXSIZE, RES_PM, MU, S_fn, pos, n_part_tot)
        A_coarse = long_force_on_mesh(delta_coarse, BOXSIZE, RES_COARSE, MU, S_fn, pos, n_part_tot)

        # k-binned relative error, using the FINE mesh's own particle-level force fields deposited
        # (mass-weighted) back onto a common analysis mesh for a fair Fourier comparison
        aw = jnp.zeros((RES,) * 3, dtype=jnp.float64)
        density = jnp.maximum(scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2) + 1.0, 1e-3)
        total_resid = onp.zeros((RES, RES, RES // 2 + 1))
        total_ref = onp.zeros((RES, RES, RES // 2 + 1))
        for ax in range(3):
            fine_grid = scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2, weight=A_fine[:, ax:ax + 1]) / density
            coarse_grid = scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2, weight=A_coarse[:, ax:ax + 1]) / density
            f_fine = jnp.fft.rfftn(fine_grid)
            f_coarse = jnp.fft.rfftn(coarse_grid)
            total_resid += onp.asarray(jnp.abs(f_coarse - f_fine) ** 2)
            total_ref += onp.asarray(jnp.abs(f_fine) ** 2)

        k_grid = onp.asarray(get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                              relative=False, dtype_num=64, with_jax=False)["|k|"])
        bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_CUT * 1.5), N_BINS + 1)
        from hyppm import diagnostics
        k_mean, resid_b, n_modes = diagnostics._bin_radially(total_resid, k_grid, bin_edges)
        _, ref_b, _ = diagnostics._bin_radially(total_ref, k_grid, bin_edges)

        rows = []
        print(f"\n--- {name}: fine (res_pm={RES_PM}) vs coarse (res={RES_COARSE}) A_long, k_cut(coarse Nyq)={K_CUT:.4f} ---")
        print(f"{'k':>8} {'Nmod':>8} {'rel_err':>10}")
        for i in range(N_BINS):
            if n_modes[i] == 0:
                continue
            err = float(onp.sqrt(resid_b[i] / (ref_b[i] + 1e-300)))
            rows.append({"k": float(k_mean[i]), "n_modes": int(n_modes[i]), "rel_err": err})
            print(f"{k_mean[i]:8.4f} {int(n_modes[i]):8d} {err:10.5f}")
        results[name] = rows

    with open(RESULTS_DIR / "static_aliasing_budget.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "res_coarse": RES_COARSE, "mu": MU, "k_cut": K_CUT},
                  "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
