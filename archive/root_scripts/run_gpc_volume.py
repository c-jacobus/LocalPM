"""Full Gpc-volume production run: hyppm split-force BullFrog vs. DISCO-DJ's own reference
(unsplit FFT BullFrog), at the fiducial N=256, L_box=1000 h^-1 Mpc (=1 Gpc/h) box, z_init=49 -> z=0.

Uses res_pm=192 (the Gate E fix, see RESULTS.md and tests/test_e_crosscorr.py's own docstring) for
both methods' internal force mesh, matching the corrected Gate E configuration.

Saves:
  - gpc_volume_slice_data.npz: the full 3D delta fields (both methods) and the extracted 2D slices
    (raw and log-transformed), plus the residual, for anyone who wants to re-plot or re-analyze.
  - gpc_volume_slice.png: the actual figure (log-density slice: ours, DISCO-DJ reference, residual).
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, diagnostics

OUT_DIR = Path("/home/users/jacobus/LocalPM/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Fiducial config (DESIGN.md sec 5), res_pm fixed per the Gate E investigation ---
RES = 256                 # particle grid: 256^3 = ~16.8M particles
BOXSIZE = 1000.0          # h^-1 Mpc = 1 Gpc/h
RES_PM = 192              # fixed (was 130) -- see tests/test_e_crosscorr.py "FIX" docstring
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
CS = 1.0 / 30.0
SEED = 0

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
K_SPLIT_PREDICTED = 1.0 / (driver.HUBBLE_DISTANCE * CS * onp.sqrt(0.01))

# Mesh used to build the visualization slice -- finer than res_pm for visual detail, matched to
# the particle grid so no particle information is thrown away by the deposit.
RES_VIZ = 256
SLICE_THICKNESS_CELLS = 4  # average this many adjacent cells into the 2D slice, to reduce noise


def log_density(delta, floor=-0.99):
    """log10(1 + delta), clipped so log10 of a near-empty (delta -> -1) cell stays finite."""
    return onp.log10(1.0 + onp.maximum(delta, floor))


def main():
    t0 = time.time()
    print(f"=== Building DiscoDJ pipeline: RES={RES}, BOXSIZE={BOXSIZE}, z_init={Z_INIT} ===")
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]
    print(f"    ... {time.time()-t0:.1f}s, n_part_tot={n_part_tot}")

    t1 = time.time()
    print("=== Running hyppm split-force BullFrog (ours) ===")
    out_ours = driver.run(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                          CS, k_split=K_SPLIT_PREDICTED, safety=0.9, dtype_num=64, worder=2)
    pos_ours = jnp.asarray(out_ours["pos"]).reshape(-1, 3)
    print(f"    ... {time.time()-t1:.1f}s, final a={out_ours['a']}")

    t2 = time.time()
    print("=== Running DISCO-DJ's own reference (unsplit FFT BullFrog) ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = jnp.asarray(X_final).reshape(-1, 3)
    print(f"    ... {time.time()-t2:.1f}s, final a={a_final}")

    t3 = time.time()
    print(f"=== Depositing both final particle sets onto a {RES_VIZ}^3 mesh for visualization ===")
    mesh0 = jnp.zeros((RES_VIZ,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, RES_VIZ, BOXSIZE, dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, pos_fft, n_part_tot, RES_VIZ, BOXSIZE, dtype_num=64, worder=2))
    print(f"    ... {time.time()-t3:.1f}s")

    # --- Also compute r(k)/T(k) at this (finer) comparison mesh, for the record ---
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft

    # --- Extract a thin slice through the middle of the box, averaged over a few cells ---
    mid = RES_VIZ // 2
    lo, hi = mid - SLICE_THICKNESS_CELLS // 2, mid + SLICE_THICKNESS_CELLS // 2
    slice_ours = delta_ours[:, :, lo:hi].mean(axis=2)
    slice_fft = delta_fft[:, :, lo:hi].mean(axis=2)
    residual = slice_ours - slice_fft

    log_ours = log_density(slice_ours)
    log_fft = log_density(slice_fft)

    print(f"=== Saving data and figure (total {time.time()-t0:.1f}s) ===")
    onp.savez_compressed(
        OUT_DIR / "gpc_volume_slice_data.npz",
        delta_ours_3d=delta_ours.astype(onp.float32), delta_fft_3d=delta_fft.astype(onp.float32),
        slice_ours=slice_ours, slice_fft=slice_fft, residual=residual,
        log_ours=log_ours, log_fft=log_fft,
        k_r=k_r, r_k=r_k, n_modes_r=n_modes_r, k_t=k_t, t_k=t_k, n_modes_t=n_modes_t,
        res=RES, res_pm=RES_PM, res_viz=RES_VIZ, boxsize=BOXSIZE, z_init=Z_INIT, n_p=N_P, cs=CS,
    )

    summary = {
        "res": RES, "res_pm": RES_PM, "res_viz": RES_VIZ, "boxsize": BOXSIZE, "z_init": Z_INIT,
        "n_p": N_P, "cs": CS, "n_part_tot": n_part_tot,
        "final_a_ours": float(out_ours["a"]), "final_a_fft": float(a_final),
        "slice_thickness_cells": SLICE_THICKNESS_CELLS, "slice_mid_index": mid,
        "residual_std": float(onp.std(residual)), "residual_max_abs": float(onp.max(onp.abs(residual))),
        "delta_ours_std": float(onp.std(delta_ours)), "delta_fft_std": float(onp.std(delta_fft)),
        "wall_time_s": time.time() - t0,
    }
    with open(OUT_DIR / "gpc_volume_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
