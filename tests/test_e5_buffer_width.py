"""Gate E5 -- buffer-width open-domain validation (RESULTS.md, "sixteenth session"): the positive,
decisive demonstration of the non-periodicity claim. Real 2LPT particles, full production dynamics
(Np=6, cs=1, tau=2*c*k_F -- the RELAXED regime where `run_no_split` is validated, per the N_p scan
in the same session), a genuine 6-face open boundary fed by 2LPT-predicted ghosts at the current
growth factor D (dynamically updated every BullFrog step), compared against (A) a monolithic
super-box reference and (B) a periodic sub-box (what any FFT/elliptic code must do).

Gated at a single buffer width (b=50 h^-1 Mpc, at the reduced RES_SUPER=256 config validated in
`investigations/buffer_width_test.py`) for speed -- the full multi-width convergence curve lives in
that investigation script, not repeated here. Two conditions:
  1. The open+buffered result must beat the periodic sub-box (the core claim: buffer-decay-based
     open domains outperform what any periodic/FFT code is forced to do).
  2. The open+buffered result's rel_rms must stay below a generous but real threshold (validated
     run measured ~0.21; gated at 0.35 to catch a genuine regression without breaking on ordinary
     white-noise-realization noise).
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "investigations"))
import buffer_width_test as bwt  # noqa: E402

B_FIXED = 50.0
REL_RMS_TOL = 0.35


def test_buffer_beats_periodic_and_meets_tolerance():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)

    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

    pos_b, n_part_b, boxsize_b, res_b = bwt.run_periodic_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, bwt.LO_CORE, bwt.HI_CORE)
    mesh_b = jnp.zeros((res_b,) * 3, dtype=jnp.float64)
    delta_b = onp.asarray(scatter(mesh_b, pos_b, n_part_b, res_b, boxsize_b, dtype_num=64, worder=2))
    rel_rms_periodic = float(onp.linalg.norm(delta_b - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))

    buf_cells = int(round(B_FIXED / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
    pos_c, n_part_c, boxsize_c, res_c = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
    delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                buf_cells:buf_cells + bwt.RES_SUB_CORE]
    rel_rms_open = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))

    result = {"gate": "E5 (buffer-width open domain)", "buffer_mpc": B_FIXED,
             "rel_rms_open": rel_rms_open, "rel_rms_periodic": rel_rms_periodic, "tol": REL_RMS_TOL}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_e5_buffer_width.json", "w") as f:
        json.dump(result, f, indent=2)

    assert rel_rms_open < rel_rms_periodic, (
        f"open+buffered (b={B_FIXED}) rel_rms={rel_rms_open} did not beat periodic rel_rms={rel_rms_periodic}")
    assert rel_rms_open < REL_RMS_TOL, f"open+buffered rel_rms={rel_rms_open} exceeds tol {REL_RMS_TOL}"


if __name__ == "__main__":
    test_buffer_beats_periodic_and_meets_tolerance()
    print("PASS")
