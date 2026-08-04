"""P1-A -- isolate the shared path. Static, ONE frozen (genuinely nonlinear, z=0) particle
configuration, no evolution. Compare hyppm's own monolithic force (kernelsplit.long_range_force
with rs set so small that G_long ~ G_hat -- i.e. the split's long channel captures ALL scales,
unfiltered) against DISCO-DJ's own dj.evaluate_acceleration on the IDENTICAL particles. B2 already
proved the split is exact to 1e-14, so any difference here is in deposit/interpolate/gradient
conventions, not the split.

Note on rs convention: G_long_hat = G_hat * exp(-k^2 rs^2) -- this is a LOW-PASS filter that
approaches G_hat (unfiltered, "captures everything") as rs -> 0, not rs -> infinity (exp(-k^2
rs^2) -> 0 as rs -> infinity for any k > 0). Implemented with rs = 1e-6 * dx (effectively zero)
to realize "A_long is everything".

Reports per-AXIS force ON THE FORCE MESH (before CIC-gathering to particles -- the mesh-level
field is what the power-spectrum/T(k) machinery operates on), in the same 12 log-spaced k-bins
as P0, using res_pm=192 (the force mesh both methods actually solve on) since that IS the shared
path under test here (unlike P0, which deliberately used the res=256 analysis mesh).

AXIS-CONVENTION NOTE (found by this test, before the fix below): dj.evaluate_acceleration(...,
return_on_grid=True)'s output has its SPATIAL mesh axes in REVERSED order relative to
get_fourier_grid/scatter's own convention (per-axis real-space Pearson correlation was ~0.01-0.07
for every axis pairing until the spatial axes -- not the vector-component index, which was already
correctly ordered -- were reversed, after which all three axes correlate at EXACTLY 1.0000). This
was caught by first checking the k=(k_F,0,0) fundamental mode: hyppm's own monolithic force showed
it concentrated in component 0 (correct: a gradient of a field varying only along array axis 0
must point along axis 0), while DISCO-DJ's grid showed it concentrated in component 2 -- the
tell that this was an axis-labeling artifact in this comparison harness, not a real force
disagreement. Corrected below; without the fix this test would have (wrongly) reported a
near-total force decorrelation that has nothing to do with hyppm's actual force computation.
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
from discodj.core.kernels import inv_laplace_kernel, gradient_kernel

from hyppm import diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N = 256
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES_PM = 192
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
N_BINS = 12
DX_RESPM = BOXSIZE / RES_PM
RS_TINY = 1e-6 * DX_RESPM


def hyppm_monolithic_force_on_grid(delta, boxsize, rs, res_pm, grad_order=4):
    """Same math as kernelsplit.long_range_force, but returns the ON-GRID force (not gathered),
    for a direct field-level comparison with DISCO-DJ's own on-grid acceleration."""
    dim = delta.ndim
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    k2 = sum(kv ** 2 for kv in k_vecs)
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    filt = jnp.exp(-k2 * rs ** 2)
    G_long_hat = G_hat * filt
    fphi_long = G_long_hat * jnp.fft.rfftn(delta)
    grids = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=grad_order, with_jax=True)
        grids.append(-jnp.fft.irfftn(grad_k * fphi_long, s=shape))
    return grids  # list of dim arrays, shape (res_pm,)*dim


def main():
    dj = DiscoDJ(dim=3, res=N, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]

    print("=== getting a realistic z=0 nonlinear snapshot (DISCO-DJ's own reference) ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos = jnp.asarray(X_final).reshape(-1, 3)
    psi = pos - q

    print("=== DISCO-DJ's own on-grid acceleration (evaluate_acceleration, return_on_grid=True) ===")
    A_discodj_grid = dj.evaluate_acceleration(psi, method="pm", antialias=0, grad_kernel_order=4,
                                              laplace_kernel_order=0, res_pm=RES_PM, worder=2,
                                              deconvolve=False, return_on_grid=True)
    # shape (dim, res_pm, res_pm, res_pm) or (res_pm,...,dim) -- check and normalize
    A_discodj_grid = onp.asarray(A_discodj_grid)
    print("A_discodj_grid shape:", A_discodj_grid.shape)

    print("=== hyppm's own monolithic force (kernelsplit long-range channel, rs -> 0) ===")
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, pos, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    A_hyppm_grid = hyppm_monolithic_force_on_grid(delta, BOXSIZE, RS_TINY, RES_PM, grad_order=4)
    A_hyppm_grid = onp.stack([onp.asarray(g) for g in A_hyppm_grid], axis=0)  # (dim, res,res,res)

    # normalize discodj's axis ordering to (dim, res, res, res) to match
    if A_discodj_grid.shape[0] != 3 and A_discodj_grid.shape[-1] == 3:
        A_discodj_grid = onp.moveaxis(A_discodj_grid, -1, 0)
    # CONFIRMED empirically (see conversation): dj.evaluate_acceleration(return_on_grid=True)'s
    # SPATIAL mesh axes are stored in REVERSED order relative to get_fourier_grid/scatter's own
    # convention -- per-axis real-space correlation goes from ~0.03-0.07 to EXACTLY 1.0000 once
    # the spatial axes (not the vector-component index, which is already correctly ordered) are
    # reversed. This is a pure axis-labeling convention mismatch in THIS diagnostic's comparison
    # harness, not a physics bug -- see module docstring update below.
    A_discodj_grid = onp.transpose(A_discodj_grid, (0, 3, 2, 1))
    print("normalized A_discodj_grid shape:", A_discodj_grid.shape, " A_hyppm_grid shape:", A_hyppm_grid.shape)

    K_F = 2 * onp.pi / BOXSIZE
    K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
    bin_edges = onp.logspace(onp.log10(2 * K_F), onp.log10(K_NYQ_RESPM), N_BINS + 1)
    k_grid = onp.asarray(get_fourier_grid((RES_PM,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                          relative=False, dtype_num=64, with_jax=False)["|k|"])

    result_axes = {}
    for ax, axname in enumerate(["x", "y", "z"]):
        f1 = jnp.asarray(A_hyppm_grid[ax])
        f2 = jnp.asarray(A_discodj_grid[ax])
        f1k = jnp.fft.rfftn(f1)
        f2k = jnp.fft.rfftn(f2)
        p11 = onp.asarray((f1k * jnp.conj(f1k)).real) * (BOXSIZE ** 3) / (RES_PM ** 6)
        p22 = onp.asarray((f2k * jnp.conj(f2k)).real) * (BOXSIZE ** 3) / (RES_PM ** 6)
        p12 = onp.asarray((f1k * jnp.conj(f2k)).real) * (BOXSIZE ** 3) / (RES_PM ** 6)
        k_mean, p11_b, n_modes = diagnostics._bin_radially(p11, k_grid, bin_edges)
        _, p22_b, _ = diagnostics._bin_radially(p22, k_grid, bin_edges)
        _, p12_b, _ = diagnostics._bin_radially(p12, k_grid, bin_edges)
        with onp.errstate(divide="ignore", invalid="ignore"):
            r_k = p12_b / onp.sqrt(p11_b * p22_b)
            T_k = onp.sqrt(p11_b / p22_b)
        bins = []
        for i in range(N_BINS):
            if n_modes[i] == 0:
                continue
            bins.append({"k": float(k_mean[i]), "n_modes": int(n_modes[i]),
                        "T_minus_1": float(T_k[i] - 1.0), "one_minus_r": float(1.0 - r_k[i])})
        result_axes[axname] = bins
        print(f"\n--- axis {axname}: hyppm monolithic force vs DISCO-DJ force, on-grid, res_pm={RES_PM} ---")
        print(f"{'k':>8} {'Nmod':>8} {'T-1':>9} {'1-r':>9}")
        for b in bins:
            print(f"{b['k']:8.4f} {b['n_modes']:8d} {b['T_minus_1']:9.4f} {b['one_minus_r']:9.2e}")

    result = {
        "test_id": "P1-A",
        "config": {"N": N, "L_box": BOXSIZE, "res_pm": RES_PM, "seed": SEED, "N_p": N_P,
                  "rs_tiny": RS_TINY, "a_end": A_END},
        "axes": result_axes,
    }
    with open(RESULTS_DIR / "p1a_isolate_shared_path.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
