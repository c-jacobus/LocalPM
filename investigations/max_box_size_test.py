"""User's explicit question: "How large of a box can we handle on one GPU?" -- tests
`run_no_split_production` ALONE (no DISCO-DJ reference call needed -- isolating OUR OWN model's
own single-GPU capacity, not a comparison run) at progressively larger resolutions on a single
40GB A100, using `chunk_size` (DISCO-DJ's own memory-reduction lever, already verified to be an
exact no-op on the computed physics) to push as far as possible. Two separate scaling axes tested
independently (memory scales differently along each, per the v4-run OOM saga: particle count
scales position/momentum state arrays; mesh resolution scales the field-solve/scatter-gather
workspace):

  (A) MESH-ONLY scaling: RES (particles) held fixed at 256 (~16.8M particles, already confirmed to
      work), RES_PM (force mesh) scanned up (512, 640, 768, 896, 1024, ...) at BOXSIZE=1000 (this
      project's standard convention) -- answers "how fine a mesh, at the standard box".
  (B) MATCHED scaling: RES=RES_PM together (the "how big a box at fixed comoving resolution dx"
      question), scanned between the last known-good point (256) and the last known-bad point
      (512, per the v4 OOM saga) to locate the actual ceiling.

Catches OOM (RESOURCE_EXHAUSTED) explicitly and reports the boundary; does not otherwise interpret
accuracy (this is a capacity test, not an accuracy test -- momentum conservation still checked as a
correctness sanity gate, since a crashed/garbage run is not really "successful capacity" either).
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
from hyppm import forcesplit, hyperbolic

from run_no_split_production import run_no_split_production

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def try_config(res, res_pm, chunk_divisor=128):
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=res, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini_np = onp.asarray(grad_phi_ini_mesh, dtype=onp.float64).reshape(-1, 3)
    grad_inv_mu2_np = onp.asarray(grad_inv_mu2_mesh, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    del dj
    gc.collect()

    q = jnp.asarray(q_np, dtype=jnp.float64)
    grad_phi_ini = jnp.asarray(grad_phi_ini_np, dtype=jnp.float64)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_np, dtype=jnp.float64)
    chunk_size = max(1, n_part_tot // chunk_divisor)

    out = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, res_pm,
                                  A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                  check_momentum=True, chunk_size=chunk_size)
    jax.block_until_ready(out["pos"])
    dt = time.time() - t0
    dx = BOXSIZE / res_pm
    return {"res": res, "res_pm": res_pm, "n_part_tot": n_part_tot, "dx": dx,
           "chunk_size": chunk_size, "wall_time_s": dt, "status": "ok"}


def run_sweep(label, configs):
    print(f"\n########## {label} ##########")
    rows = []
    for res, res_pm in configs:
        print(f"\n=== res={res}, res_pm={res_pm} (n_part={res**3:,}, mesh_cells={res_pm**3:,}) ===")
        try:
            row = try_config(res, res_pm)
            print(f"  OK: {row['wall_time_s']:.1f}s, dx={row['dx']:.4f}, chunk_size={row['chunk_size']}")
            rows.append(row)
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"  FAILED: {msg}")
            rows.append({"res": res, "res_pm": res_pm, "status": "error", "error": msg})
        jax.clear_caches()
        gc.collect()
    return rows


def main():
    all_rows = {}

    # (A) MESH-ONLY: particles fixed at 256, push RES_PM up
    all_rows["mesh_only"] = run_sweep(
        "MESH-ONLY (RES=256 fixed, RES_PM scanned)",
        [(256, 512), (256, 640), (256, 768), (256, 896), (256, 1024)])

    # (B) MATCHED: RES=RES_PM together, between last-known-good (256) and last-known-bad (512)
    all_rows["matched"] = run_sweep(
        "MATCHED (RES=RES_PM together)",
        [(320, 320), (384, 384), (448, 448), (512, 512)])

    with open(RESULTS_DIR / "max_box_size_test.json", "w") as f:
        json.dump(all_rows, f, indent=2)
    print("\nDONE")


if __name__ == "__main__":
    main()
