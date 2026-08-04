"""JVP/Jacobian test (RESULTS.md, "twenty-first session", task 4 -- per the user, the one item
that decides whether the tiled/buffered architecture is safe for field-level inference (FLI) or
only for forward simulation). Forward-field convergence (the whole rest of this investigation)
shows the tiled scheme's OUTPUT matches the monolithic reference to ~0.1% in the science band at
b=100. That does NOT show its SENSITIVITY to exterior initial conditions matches -- FLI samples
the ICs of the WHOLE volume and needs d(delta_core)/d(delta_ext) to be right, not just
delta_core(delta_ext_fiducial) to be right. The tiled scheme's ghosts are 2LPT (2nd-order in the
linear field), so this derivative could be systematically wrong even where the forward value is
fine.

Implemented as a FINITE-DIFFERENCE proxy for the JVP (not exact autodiff through the pipeline --
simpler to get right under time pressure, and the existing driver code already mixes float() with
jnp ops in ways that would need auditing before trusting jax.jvp through it blindly). Tangent
direction: a small multiplicative bump to grad_phi_ini_grid/grad_inv_mu2_grid (the 2LPT kernels
that set BOTH initial particle position and momentum, driver.initial_state) inside a patch located
STRICTLY OUTSIDE core+buffer, at fixed b=100 (the config validated all session). Compare:
  diff_mono  = delta_core(monolithic, eps) - delta_core(monolithic, eps=0)
  diff_tiled = delta_c_core(tiled, eps)    - delta_c_core(tiled, eps=0)
via the SAME k-binned diagnostic (1-r(k), amplitude ratio, k<0.1) used throughout this
investigation (per the new standing rule: k-resolved, not a real-space scalar) -- this time
treating diff_mono as the "reference" and diff_tiled as the "test" signal.

CAUTION (discovered the hard way): do NOT cache the eps=0 baselines across separate process
launches to save compute. This session already established that this solver's subcycled leapfrog
has only a 10% CFL safety margin, and separate process launches of the "same" computation differ
at the ~1e-13 relative level (GPU scatter/reduction non-associativity / cuFFT plan selection) --
enough for that margin to chaotically amplify a supposedly-identical eps=0 baseline into an O(1)
difference when compared against a freshly-computed eps=0 from a DIFFERENT process. Each eps value
here recomputes BOTH the eps=0 and eps=e runs FRESH, in the same process, even though this repeats
the (cheap relative to the buffered/monolithic evolution itself) eps=0 cost -- correctness over
speed, given how this bit us on the very first attempt at this optimization.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics, K_SCIENCE_MAX

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("/scratch/users/jacobus/hyppm_runs/jvp_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

B_MPC = 100.0
BUMP_X = slice(206, 222)   # strictly outside b=100's core+buffer hi edge (hi_cb=205)
BUMP_Y = slice(120, 136)
BUMP_Z = slice(120, 136)


def apply_bump(grad_phi_ini_grid, grad_inv_mu2_grid, eps):
    gp = grad_phi_ini_grid.at[BUMP_X, BUMP_Y, BUMP_Z, :].multiply(1.0 + eps)
    gm = grad_inv_mu2_grid.at[BUMP_X, BUMP_Y, BUMP_Z, :].multiply(1.0 + eps)
    return gp, gm


def run_monolithic_core(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid):
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])
    del pos_super, n_part_super, mesh_super, delta_super
    return core


def run_tiled_core(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, buf_cells):
    pos_c, n_part_c, boxsize_c, res_c = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
    core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE]
    del pos_c, n_part_c, mesh_c, delta_c_full
    return onp.asarray(core)


def main():
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
    print(f"b={B_MPC}, buf_cells={buf_cells}, core+buffer=[{lo_cb}:{hi_cb})^3, "
          f"bump region x={BUMP_X} (outside hi_cb={hi_cb}), eps={eps}")
    assert BUMP_X.start >= hi_cb, "bump region must be strictly outside core+buffer"

    gp0, gm0 = grad_phi_ini_grid, grad_inv_mu2_grid
    gpe, gme = apply_bump(grad_phi_ini_grid, grad_inv_mu2_grid, eps)
    bump_mag = float(jnp.max(jnp.abs(gpe - gp0)))
    print(f"max abs bump magnitude in grad_phi_ini: {bump_mag:.6e}")

    print("=== monolithic, eps=0 (also serves as numerical warm-up; recomputed fresh each run -- see module docstring) ===")
    core_mono_0 = run_monolithic_core(cosmo, q_grid, gp0, gm0)
    gc.collect(); jax.clear_caches()

    print(f"=== monolithic, eps={eps} ===")
    core_mono_e = run_monolithic_core(cosmo, q_grid, gpe, gme)
    gc.collect(); jax.clear_caches()

    diff_mono = core_mono_e - core_mono_0
    print(f"diff_mono: std={diff_mono.std():.6e}  max|.|={onp.max(onp.abs(diff_mono)):.6e}")

    print("=== tiled, eps=0 (recomputed fresh each run) ===")
    core_tiled_0 = run_tiled_core(cosmo, q_grid, gp0, gm0, lo_cb, hi_cb, buf_cells)
    gc.collect(); jax.clear_caches()

    print(f"=== tiled, eps={eps} ===")
    core_tiled_e = run_tiled_core(cosmo, q_grid, gpe, gme, lo_cb, hi_cb, buf_cells)
    gc.collect(); jax.clear_caches()

    diff_tiled = core_tiled_e - core_tiled_0
    print(f"diff_tiled: std={diff_tiled.std():.6e}  max|.|={onp.max(onp.abs(diff_tiled)):.6e}")

    rel_rms = float(onp.linalg.norm(diff_tiled - diff_mono) / (onp.linalg.norm(diff_mono) + 1e-300))
    print(f"\nrel_rms(diff_tiled vs diff_mono) = {rel_rms:.4f}")

    rows = kbinned_diagnostics(diff_tiled, diff_mono, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, K_SCIENCE_MAX, B_MPC)
    print("k-binned JVP comparison (diff_tiled vs diff_mono), science band:")
    for r in rows:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:3d})  1-r={r['one_minus_r']:.5f}  amp_ratio={r['amp_ratio']:.4f}")
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
    print(f"--> max(1-r) k<0.1: {max_1mr:.5f}   max|amp_ratio-1| k<0.1: {max_ampdev:.5f}")

    out_path = RESULTS_DIR / f"jvp_exterior_test_eps{eps}.json"
    with open(out_path, "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "eps": eps, "bump_region": [206, 222, 120, 136, 120, 136],
                              "k_science_max": K_SCIENCE_MAX},
                  "diff_mono_std": float(diff_mono.std()), "diff_tiled_std": float(diff_tiled.std()),
                  "rel_rms": rel_rms, "rows": rows, "max_1mr_science_band": max_1mr,
                  "max_ampdev_science_band": max_ampdev}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
