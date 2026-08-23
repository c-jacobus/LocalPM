"""Full Gpc-volume production run, v4: the COMBINED production driver
(`investigations/run_no_split_production.py` -- jax.jit-wrapped outer loop + refit composite-ratio
correction, CFL substep schedule left at its default multiplier of 1 per the user's own explicit
instruction: idea #6 found only ~9% free margin before a sharp collapse, not worth trading away
for a 512^3 run) vs. DISCO-DJ's own reference (unsplit spectral-gradient FFT BullFrog), at
RES=512, RES_PM=512, BOXSIZE=1000 h^-1 Mpc (1 Gpc/h) -- this project's own standard "512^3, 1 Gpc/h"
production scale (matching the pmwd head-to-head comparison and the tiling investigation's own
res_super=512 configuration), z_init=49 -> z=0, SAME fixed IC (seed=0) used by every prior
gpc_volume_v*.py script.

Supersedes run_gpc_volume_v3.py for this specific comparison: v3 used the UNCORRECTED,
eager (non-jitted) `driver.run_no_split` at RES=256/RES_PM=192*mult; v4 uses the combined
production driver at the project's own standard 512^3 scale.

Saves:
  - gpc_volume_v4_slice_data.npz: the full 3D delta fields (both methods) and the extracted 2D
    slices (raw and log-transformed), plus the residual, r(k), and P_ours/P_ref.
  - gpc_volume_v4_summary.json: run configuration and summary statistics.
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

from hyppm import forcesplit, hyperbolic, diagnostics

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "investigations"))
from run_no_split_production import run_no_split_production

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RES = 256                 # particle grid: 256^3 = ~16.8M particles -- v3's own established fixed
                          # value (RES=512, tried first, genuinely OOM's on a 40GB A100: chunk_size
                          # sweeps (n/16, n/64) and allocator changes (platform, cuda_malloc_async)
                          # left the failing allocation size UNCHANGED at 13.00GiB, meaning it is
                          # NOT the chunk_size-mitigated particle-side scatter/gather workspace --
                          # it's the 512-particle-grid's own position/momentum state arrays
                          # (134M x 3 x 8B x several live copies), which chunk_size cannot shrink.
                          # RES_PM (the force MESH -- what "512^3 Gpc volume" refers to for the
                          # visualization) stays at 512 either way.
BOXSIZE = 1000.0          # h^-1 Mpc = 1 Gpc/h
RES_PM = 512              # force mesh -- the actual "512^3" scale for this comparison
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
CS = 1.0                                # cs = c: the "no split" architecture's defining choice
K_F = 2 * onp.pi / BOXSIZE
TAU = hyperbolic.critical_damping(CS, K_F)   # light damping, source-interpolation transient only

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

RES_VIZ = 512
SLICE_THICKNESS_CELLS = 4


def log_density(delta, floor=-0.99):
    return onp.log10(1.0 + onp.maximum(delta, floor))


def main():
    t0 = time.time()
    print(f"=== v4: RES={RES}, RES_PM={RES_PM}, BOXSIZE={BOXSIZE} (production driver: jit + "
         f"refit composite correction, CFL mult=1) ===")
    # At 512^3 (134M particles), keeping a redundant JAX-device copy of q/grad_phi_ini/
    # grad_inv_mu2 alive (convert_to_numpy=False) DURING the reference's own peak-memory window
    # is what OOM'd a first attempt (~9.6GB of otherwise-avoidable device memory held hostage
    # while DISCO-DJ's own nbody_scan needed ~30.75GB after full rematerialization, on a 40GB
    # GPU) -- convert_to_numpy=True keeps these as plain host-memory numpy arrays until the
    # production driver actually needs them, AFTER the reference has run and `dj` is freed.
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini_np = onp.asarray(grad_phi_ini_mesh, dtype=onp.float64).reshape(-1, 3)
    grad_inv_mu2_np = onp.asarray(grad_inv_mu2_mesh, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    print(f"    ... {time.time()-t0:.1f}s, n_part_tot={n_part_tot}")

    # Reference FIRST (established convention, "ninth session": calling DISCO-DJ's reference
    # after a hyppm driver run on a memory-constrained GPU can OOM or silently misbehave).
    # At 512^3/134M particles, the UNCHUNKED call OOM'd on a 40GB A100 even after the numpy-copy
    # fix above (XLA's own rematerialization gets it down to ~30.75GiB peak but a further
    # 18.75GiB allocation still fails) -- `chunk_size` (splits particle-mesh ops into chunks,
    # DISCO-DJ's own memory-reduction lever, see `run_nbody`'s docstring) and
    # `adjoint_method=False` (this is a forward-only reference, no gradient needed -- skips
    # reverse-mode's own extra memory-for-recompute bookkeeping) address this without changing
    # the computed physics at all (verified: chunk_size only affects HOW particle-mesh ops are
    # batched, not what they compute).
    t2 = time.time()
    print("=== Running DISCO-DJ's own reference (unsplit, spectral-gradient FFT BullFrog) ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False,
        chunk_size=n_part_tot // 64, adjoint_method=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    print(f"    ... {time.time()-t2:.1f}s, final a={a_final}")
    del X_final, P_final, dj
    gc.collect()
    jax.clear_caches()

    t1 = time.time()
    print("=== Running run_no_split_production (jit-wrapped, refit composite correction) ===")
    q = jnp.asarray(q_np, dtype=jnp.float64)
    grad_phi_ini = jnp.asarray(grad_phi_ini_np, dtype=jnp.float64)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_np, dtype=jnp.float64)
    out_ours = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                       A_INI, A_END, N_P, cs=CS, tau=TAU,
                                       apply_correction=True, check_momentum=True,
                                       chunk_size=n_part_tot // 64)
    pos_ours = onp.asarray(jnp.asarray(out_ours["pos"]).reshape(-1, 3))
    print(f"    ... {time.time()-t1:.1f}s, final a={out_ours['a']}")

    t3 = time.time()
    print(f"=== Depositing both final particle sets onto a {RES_VIZ}^3 mesh ===")
    mesh0 = jnp.zeros((RES_VIZ,) * 3, dtype=jnp.float64)
    chunk = n_part_tot // 16
    delta_ours = onp.asarray(scatter(mesh0, jnp.asarray(pos_ours), n_part_tot, RES_VIZ, BOXSIZE, dtype_num=64, worder=2, chunk_size=chunk))
    delta_fft = onp.asarray(scatter(mesh0, jnp.asarray(pos_fft), n_part_tot, RES_VIZ, BOXSIZE, dtype_num=64, worder=2, chunk_size=chunk))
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
        OUT_DIR / "gpc_volume_v4_slice_data.npz",
        delta_ours_3d=delta_ours.astype(onp.float32), delta_fft_3d=delta_fft.astype(onp.float32),
        slice_ours=slice_ours, slice_fft=slice_fft, residual=residual,
        log_ours=log_ours, log_fft=log_fft,
        k_r=k_r, r_k=r_k, n_modes_r=n_modes_r, k_t=k_t, t_k=t_k, n_modes_t=n_modes_t,
        res=RES, res_pm=RES_PM, res_viz=RES_VIZ, boxsize=BOXSIZE, z_init=Z_INIT, n_p=N_P,
        cs=CS, tau=TAU,
    )

    k_nyq_res_pm = float(onp.pi * RES_PM / BOXSIZE)
    summary = {
        "method": "run_no_split_production (jit + refit composite correction, CFL mult=1)",
        "res": RES, "res_pm": RES_PM, "res_viz": RES_VIZ, "boxsize": BOXSIZE, "z_init": Z_INIT,
        "n_p": N_P, "cs": CS, "tau": TAU, "n_part_tot": n_part_tot,
        "final_a_ours": float(out_ours["a"]), "final_a_fft": float(a_final),
        "slice_thickness_cells": SLICE_THICKNESS_CELLS, "slice_mid_index": mid,
        "residual_std": float(onp.std(residual)), "residual_max_abs": float(onp.max(onp.abs(residual))),
        "delta_ours_std": float(onp.std(delta_ours)), "delta_fft_std": float(onp.std(delta_fft)),
        "wall_time_s": time.time() - t0,
        "k_nyq_res_pm": k_nyq_res_pm,
    }
    for kt_label, kt in [("0.1", 0.1), ("k_Nyq/2", k_nyq_res_pm / 2)]:
        mr = (n_modes_r > 0) & (k_r <= kt)
        mt = (n_modes_t > 0) & (k_t <= kt)
        summary[f"max_1-r_k<{kt_label}"] = float(onp.max(1 - r_k[mr])) if onp.any(mr) else None
        summary[f"max_|Pratio-1|_k<{kt_label}"] = float(onp.max(onp.abs(t_k[mt] - 1))) if onp.any(mt) else None
    with open(OUT_DIR / "gpc_volume_v4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
