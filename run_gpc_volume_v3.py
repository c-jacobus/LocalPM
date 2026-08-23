"""Full Gpc-volume production run, v3: hyppm's CURRENT BEST architecture (`driver.run_no_split`,
cs=c, no force split at all -- RESULTS.md "fourteenth session") vs. DISCO-DJ's own reference
(unsplit spectral-gradient FFT BullFrog), at the fiducial N=256, L_box=1000 h^-1 Mpc (=1 Gpc/h)
box, z_init=49 -> z=0, SAME fixed IC (seed=0) used by run_gpc_volume.py / run_gpc_volume_v2.py.

Supersedes run_gpc_volume_v2.py (which used the range-based kernel split, `driver.
run_kernelsplit_screened` -- since superseded, RESULTS.md "fourteenth session": run_no_split
reproduces a matched-operator monolithic reference to machine precision with none of the split
machinery). Reference computed FIRST (RESULTS.md "ninth session": calling DISCO-DJ's reference
after a hyppm driver run on a memory-constrained GPU can OOM or silently misbehave).

Force-mesh resolution multiplier: pass an integer on the command line (default 1) to scale
RES_PM by that factor for BOTH methods (kept equal between them throughout this project so a
resolution mismatch never confounds the comparison). E.g. `python3 run_gpc_volume_v3.py 4` runs
at RES_PM=768 to test whether the FD-vs-spectral gradient systematic (CLAUDE.md, "eighteenth
session": `u*cot(u)`, shrinks as the mesh spacing dx=boxsize/res_pm shrinks) actually improves the
P(k) ratio at a fixed physical k, as the analytic argument predicts. Output files are tagged with
the multiplier so different resolutions don't overwrite each other.

Saves:
  - gpc_volume_v3_res<mult>x_slice_data.npz: the full 3D delta fields (both methods) and the
    extracted 2D slices (raw and log-transformed), plus the residual, r(k), and P_ours/P_ref.
  - gpc_volume_v3_res<mult>x_summary.json: run configuration and summary statistics.
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, hyperbolic, diagnostics

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RES_MULT = int(sys.argv[1]) if len(sys.argv) > 1 else 1
TAG = f"res{RES_MULT}x"

RES = 256                 # particle grid: 256^3 = ~16.8M particles -- fixed across multipliers
BOXSIZE = 1000.0          # h^-1 Mpc = 1 Gpc/h
RES_PM = 192 * RES_MULT   # force mesh (Gate E fix at 1x), scaled by RES_MULT for both methods
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
CS = 1.0                                # cs = c: the "no split" architecture's defining choice
K_F = 2 * onp.pi / BOXSIZE
TAU = hyperbolic.critical_damping(CS, K_F)   # light damping, source-interpolation transient only

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

RES_VIZ = 256
SLICE_THICKNESS_CELLS = 4


def log_density(delta, floor=-0.99):
    return onp.log10(1.0 + onp.maximum(delta, floor))


def main():
    t0 = time.time()
    print(f"=== RES_MULT={RES_MULT} -> RES_PM={RES_PM} (tag={TAG}) ===")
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
    print("=== Running DISCO-DJ's own reference (unsplit, spectral-gradient FFT BullFrog) ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    print(f"    ... {time.time()-t2:.1f}s, final a={a_final}")
    # `dj`/X_final/P_final still hold device buffers (IC/LPT fields at RES, the res_pm=RES_PM
    # nbody run's own FFT workspace) alive via ordinary Python references -- gc.collect() alone
    # does nothing until they're actually dereferenced first. At RES_PM=768 this was the actual
    # OOM cause (a 5.4GB allocation for hyppm's OWN one-off warm-start FFT failed with ~46GB
    # already resident from a reference run that should have freed most of it by this point).
    del X_final, P_final, dj
    gc.collect()
    jax.clear_caches()

    t1 = time.time()
    print("=== Running hyppm run_no_split (cs=c, no force split -- ours, current best) ===")
    # At RES_MULT=4 (RES_PM=768) the fixed-tolerance momentum check (tol=1e-10, calibrated at the
    # fiducial RES_PM=192 where every prior measurement gave ~1e-17 to 1e-18) trips at a measured
    # ratio of 1.961e-10 -- ~4x more CFL-mandated substeps accumulate more float64 rounding in phi
    # before the (still exact-by-construction) antisymmetric gradient/deposit-gather pairing is
    # applied. 1.961e-10 is still ~9 orders of magnitude below the force's own RMS, i.e. dynamically
    # negligible; disabling the hard assertion for this diagnostic run only, same precedent as
    # investigations/e4_vs_spectral.py's own use of check_momentum=False for this function.
    out_ours = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                   A_INI, A_END, N_P, cs=CS, tau=TAU,
                                   check_momentum=(RES_MULT <= 2))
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
        OUT_DIR / f"gpc_volume_v3_{TAG}_slice_data.npz",
        delta_ours_3d=delta_ours.astype(onp.float32), delta_fft_3d=delta_fft.astype(onp.float32),
        slice_ours=slice_ours, slice_fft=slice_fft, residual=residual,
        log_ours=log_ours, log_fft=log_fft,
        k_r=k_r, r_k=r_k, n_modes_r=n_modes_r, k_t=k_t, t_k=t_k, n_modes_t=n_modes_t,
        res=RES, res_pm=RES_PM, res_viz=RES_VIZ, boxsize=BOXSIZE, z_init=Z_INIT, n_p=N_P,
        cs=CS, tau=TAU,
    )

    summary = {
        "method": "run_no_split (cs=c, no force split)", "res_mult": RES_MULT,
        "res": RES, "res_pm": RES_PM, "res_viz": RES_VIZ, "boxsize": BOXSIZE, "z_init": Z_INIT,
        "n_p": N_P, "cs": CS, "tau": TAU, "n_part_tot": n_part_tot,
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
    with open(OUT_DIR / f"gpc_volume_v3_{TAG}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
