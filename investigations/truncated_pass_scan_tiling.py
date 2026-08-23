"""Idea #6, revived with the user's own proper justification: idea #4 showed the substep loop is
already near-bandwidth-saturated on the MONOLITHIC fiducial config (fusion buys at most 1.3-2.5x),
so the only remaining lever on the field solve itself is FEWER PASSES or FEWER CELLS -- and this
matters most on the TILING path specifically, where (per the twenty-sixth session's own profile)
the field solve is ~52% of a chunk's own cost and the mesh is ~17x larger than the monolithic
fiducial config (res_local~410 vs res_pm=192). Scans `m_substep_multiplier` (already-existing
infrastructure, `checkpointed_multi_chunk.py`, built in the 24th session for a >=1x scan -- reused
here in the <1x, UNMEASURED direction) at a single-chunk, buffer=100 config, to map out the
truncated-pass accuracy curve between the full CFL-required budget and the point where reducing
substeps either (a) costs real accuracy gradually, or (b) hits the CFL wall and diverges outright
(the sixteenth session's own already-documented failure mode for reducing N_sub below the
CFL-required floor at FIXED elapsed time -- `m_substep_multiplier<1` does EXACTLY this: `m_n_val
*= mult`, `deta_n_val /= mult`, so mult<1 makes deta_n_val LARGER, testing the same wall).
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics, K_SCIENCE_MAX
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed
from discodj.core.scatter_and_gather import scatter

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
B = 100.0


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

    buf_cells = int(round(B / bwt.DX))
    lo, hi = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
    res_local = hi - lo
    print(f"b={B}, buf_cells={buf_cells}, res_local={res_local} (mesh cells: {res_local**3})")

    rows = []
    for mult in [1.0, 0.95, 0.91, 0.9, 0.89, 0.88, 0.87, 0.85, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1]:
        t0 = time.time()
        try:
            pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_general_checkpointed(
                cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, lo, hi, lo, hi,
                use_checkpoint=False, m_substep_multiplier=mult)
            jax.block_until_ready(pos_c)
            dt = time.time() - t0
            # Check pos_c itself, not a derived density field: scatter's CIC deposit
            # silently truncates NaN positions to a finite (but garbage/degenerate)
            # cell index via float->int casting, so a NaN-position divergence does NOT
            # reliably propagate into NaN in the deposited mesh -- verified directly
            # (pos_c all-NaN at mult=0.75, but delta_c_core came back fully finite).
            if onp.any(onp.isnan(pos_c)):
                print(f"[mult={mult}] NaN -- CFL wall crossed, diverged. time={dt:.2f}s")
                rows.append({"mult": mult, "status": "nan", "time_s": dt})
                continue
            mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
            delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
            delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                        buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                        buf_cells:buf_cells + bwt.RES_SUB_CORE]
            diag_rows = kbinned_diagnostics(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE,
                                            bwt.RES_SUB_CORE, K_SCIENCE_MAX, B)
            max_1mr = max(r["one_minus_r"] for r in diag_rows)
            max_ampdev = max(abs(r["amp_ratio"] - 1) for r in diag_rows)
            print(f"[mult={mult}] max(1-r) k<0.1={max_1mr:.5f}  max|amp_ratio-1| k<0.1={max_ampdev:.5f}  "
                 f"time={dt:.2f}s")
            rows.append({"mult": mult, "status": "ok", "max_1mr": max_1mr, "max_ampdev": max_ampdev, "time_s": dt})
        except Exception as e:
            dt = time.time() - t0
            print(f"[mult={mult}] EXCEPTION: {type(e).__name__}: {e}  time={dt:.2f}s")
            rows.append({"mult": mult, "status": "error", "error": str(e), "time_s": dt})

    with open(RESULTS_DIR / "truncated_pass_scan_tiling.json", "w") as f:
        json.dump({"b": B, "res_local": res_local, "rows": rows}, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'truncated_pass_scan_tiling.json'}")


if __name__ == "__main__":
    main()
