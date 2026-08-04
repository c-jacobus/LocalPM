"""Full Gpc-volume production run, v2: hyppm's BEST VALIDATED split-force scheme (lambda_disc-
consistent screened kernel split, `driver.run_kernelsplit_screened` -- see RESULTS.md "P2-C") vs.
DISCO-DJ's own reference (unsplit FFT BullFrog), at the fiducial N=256, L_box=1000 h^-1 Mpc
(=1 Gpc/h) box, z_init=49 -> z=0.

Supersedes run_gpc_volume.py (which used the original analytic-2LPT + hyperbolic-residual split,
`driver.run` -- since shown to have an O(1) phase mismatch at these scales, RESULTS.md "fifth
session"). Reference computed FIRST (see RESULTS.md "ninth session": calling it after `driver.
run_kernelsplit_screened` on a memory-constrained GPU can OOM or, if worked around carelessly,
silently misbehave -- computing it first avoids the issue entirely and needs no cache-clearing).

Saves:
  - gpc_volume_v2_slice_data.npz: the full 3D delta fields (both methods) and the extracted 2D
    slices (raw and log-transformed), plus the residual, r(k), and P_ours/P_ref.
  - gpc_volume_v2_summary.json: run configuration and summary statistics.
"""
import gc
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

RES = 256                 # particle grid: 256^3 = ~16.8M particles
BOXSIZE = 1000.0          # h^-1 Mpc = 1 Gpc/h
RES_PM = 192              # force mesh (Gate E fix)
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
MU = 1.0 / (4.0 * (BOXSIZE / RES_PM))   # screening mass, matches rs=4*dx_respm
N_SUB = 64                              # converged substep count (RESULTS.md "P2-B")

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

RES_VIZ = 256
SLICE_THICKNESS_CELLS = 4


def log_density(delta, floor=-0.99):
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

    # Reference FIRST (see module docstring)
    t2 = time.time()
    print("=== Running DISCO-DJ's own reference (unsplit FFT BullFrog) ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    print(f"    ... {time.time()-t2:.1f}s, final a={a_final}")
    gc.collect()

    t1 = time.time()
    print("=== Running hyppm lambda_disc-consistent screened kernel-split BullFrog (ours) ===")
    out_ours = driver.run_kernelsplit_screened(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                               A_INI, A_END, N_P, MU, cs=1.0, n_sub=N_SUB)
    pos_ours = onp.asarray(jnp.asarray(out_ours["pos"]).reshape(-1, 3))
    print(f"    ... {time.time()-t1:.1f}s, final a={out_ours['a']}")

    t3 = time.time()
    print(f"=== Depositing both final particle sets onto a {RES_VIZ}^3 mesh ===")
    mesh0 = jnp.zeros((RES_VIZ,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, jnp.asarray(pos_ours), n_part_tot, RES_VIZ, BOXSIZE, dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, jnp.asarray(pos_fft), n_part_tot, RES_VIZ, BOXSIZE, dtype_num=64, worder=2))
    print(f"    ... {time.time()-t3:.1f}s")

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft

    mid = RES_VIZ // 2
    lo, hi = mid - SLICE_THICKNESS_CELLS // 2, mid + SLICE_THICKNESS_CELLS // 2
    slice_ours = delta_ours[:, :, lo:hi].mean(axis=2)
    slice_fft = delta_fft[:, :, lo:hi].mean(axis=2)
    residual = slice_ours - slice_fft

    log_ours = log_density(slice_ours)
    log_fft = log_density(slice_fft)

    print(f"=== Saving data and figure (total {time.time()-t0:.1f}s) ===")
    onp.savez_compressed(
        OUT_DIR / "gpc_volume_v2_slice_data.npz",
        delta_ours_3d=delta_ours.astype(onp.float32), delta_fft_3d=delta_fft.astype(onp.float32),
        slice_ours=slice_ours, slice_fft=slice_fft, residual=residual,
        log_ours=log_ours, log_fft=log_fft,
        k_r=k_r, r_k=r_k, n_modes_r=n_modes_r, k_t=k_t, t_k=t_k, n_modes_t=n_modes_t,
        res=RES, res_pm=RES_PM, res_viz=RES_VIZ, boxsize=BOXSIZE, z_init=Z_INIT, n_p=N_P,
        mu=MU, n_sub=N_SUB,
    )

    summary = {
        "method": "kernelsplit_screened_lambdadisc",
        "res": RES, "res_pm": RES_PM, "res_viz": RES_VIZ, "boxsize": BOXSIZE, "z_init": Z_INIT,
        "n_p": N_P, "mu": MU, "n_sub": N_SUB, "n_part_tot": n_part_tot,
        "final_a_ours": float(out_ours["a"]), "final_a_fft": float(a_final),
        "slice_thickness_cells": SLICE_THICKNESS_CELLS, "slice_mid_index": mid,
        "residual_std": float(onp.std(residual)), "residual_max_abs": float(onp.max(onp.abs(residual))),
        "delta_ours_std": float(onp.std(delta_ours)), "delta_fft_std": float(onp.std(delta_fft)),
        "wall_time_s": time.time() - t0,
    }
    for kt in [0.1, 0.3, 0.5, 0.75, 1.0]:
        mr = (n_modes_r > 0) & (k_r <= kt)
        mt = (n_modes_t > 0) & (k_t <= kt)
        summary[f"max_1-r_k<{kt}"] = float(onp.max(1 - r_k[mr])) if onp.any(mr) else None
        summary[f"max_|Pratio-1|_k<{kt}"] = float(onp.max(onp.abs(t_k[mt] - 1))) if onp.any(mt) else None
    with open(OUT_DIR / "gpc_volume_v2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
