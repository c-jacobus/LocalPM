"""Run ONE buffer width in its own fresh process (see kband_make_reference.py for why), merging
its result into the shared results JSON. Usage: python3 kband_run_one_b.py <b_mpc>"""
import json
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics, lowest_individual_modes, K_SCIENCE_MAX

CACHE_DIR = Path("/scratch/users/jacobus/hyppm_runs/kband_cache")
RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")


def main():
    b = float(sys.argv[1])
    delta_ref_core = onp.load(CACHE_DIR / "delta_ref_core.npy")

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()

    # Warm-up: a "cold" first-JIT/cuFFT-plan numerical path in a fresh process was found to differ
    # from a "warm" one at the ~1e-13 relative level (see debug_full_v2style.py), and this solver's
    # subcycled leapfrog only has a 10% CFL safety margin (subcycle_for_step, safety=0.9) -- enough
    # for that tiny difference to blow up over 6 BullFrog steps. Running (and discarding) the same
    # reference evolution here reproduces the numerically-stable path validated in the single-process
    # run, while still keeping per-b GPU memory/compilation-cache isolation.
    _warmup_pos, _warmup_n = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    del _warmup_pos, _warmup_n
    import gc
    gc.collect()
    jax.clear_caches()

    buf_cells = int(round(b / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
    pos_c, n_part_c, boxsize_c, res_c = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
    delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                buf_cells:buf_cells + bwt.RES_SUB_CORE]

    rel_rms = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
    rows = kbinned_diagnostics(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, K_SCIENCE_MAX, b)
    lowest = lowest_individual_modes(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, 4, b)

    print(f"b={b}: rel_rms={rel_rms:.4f}")
    for r in lowest:
        print(f"  k={r['k']:.5f}  amp_ratio={r['amp_ratio']:.4f}  e^-kb_pred={r['e_neg_kb_predicted']:.4e}")
    for r in rows:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:3d})  1-r={r['one_minus_r']:.5f}  "
              f"amp_ratio={r['amp_ratio']:.4f}  e^-kb_pred={r['e_neg_kb_predicted']:.4e}")
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
    print(f"  --> max(1-r) k<0.1: {max_1mr:.5f}   max|amp_ratio-1| k<0.1: {max_ampdev:.5f}")

    with open(RESULTS_DIR / "buffer_kband_convergence.json") as f:
        data = json.load(f)
    data["results"][str(b)] = {"rel_rms": rel_rms, "rows": rows, "lowest_modes": lowest,
                               "max_1mr_science_band": max_1mr, "max_ampdev_science_band": max_ampdev}
    data.setdefault("config", {})["b_list"] = sorted(
        float(k) for k in data["results"].keys() if k != "periodic")
    with open(RESULTS_DIR / "buffer_kband_convergence.json", "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
