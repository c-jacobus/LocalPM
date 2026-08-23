"""Direct response to a critique of §4.5 (buffer-prize-without-mesh): that test compared two
OUTPUT-CROP conventions (Eulerian vs Lagrangian) at IDENTICAL dynamics, not two decomposition
strategies -- the Lagrangian crop is guaranteed to lose because it is not a complete mass census of
any region (particles that left the crop window are not replaced by particles that should have
entered it, since those belong to a neighbor's own Lagrangian set and were never part of this
chunk's own particle set at all). Lagrangian ownership BY ITSELF does not shrink the required
buffer -- the missing particles were never initialized, and changing who owns what doesn't create
them.

What DOES buy something, per the critique: pairing ownership with a Lagrangian HALO EXCHANGE --
each step, neighbors supply the CURRENT positions of particles whose Lagrangian label lies within a
width `w` of this chunk's own boundary, and those are deposited into the LOCAL density source
alongside the chunk's own owned/evolved particles. If `w` exceeds the field's own 99th-percentile
displacement (~19.4 Mpc/h, already measured in this project), the local mesh gets a complete mass
census "for free" -- the remaining buffer requirement is only the FIELD's own domain-of-dependence
(the 2LPT-ghost boundary-value decay), independent of any particle-census issue.

This script tests the mechanism directly with an ORACLE halo (per this project's own established
"oracle ghosts" precedent, CLAUDE.md's twenty-fourth session): instead of building the real,
multi-chunk distributed exchange infrastructure, the halo shell's own CURRENT positions at each
BullFrog step are read directly from the ALREADY-COMPUTED monolithic reference's own trajectory
history (`driver.run_no_split(..., collect_all=True)`) -- an upper bound on what a real exchange
with an imperfectly-evolving neighbor could achieve, cheap to test before committing to the real
infrastructure. The CORE's own particles are evolved by this chunk's own normal KDK dynamics; the
halo's own particles are NOT evolved by this chunk (no KDK applied to them here) -- they are purely
a density-source contribution, lagged by one BullFrog step (this step's own halo positions are the
monolithic reference's OWN positions from the END of the PREVIOUS step, matching what a real
once-per-step exchange could actually provide, not an unrealistic mid-step synchronization).

Evaluation, per the critique's own explicit request ("a complete-census output crop in both arms,
so the comparison is like-for-like"): accuracy is reported on the SAME narrow inner CORE window
(RES_SUB_CORE=128) used throughout this project's own established buffer-width convention, via a
plain EULERIAN deposit of core(evolved)+halo(oracle) particles -- i.e. the comparison against the
EXISTING buffer-width curve (buffer_width_test.py, buffer=all evolved by this chunk's own dynamics,
no oracle) is at MATCHED total local-mesh extent (core+w vs core+buffer), isolating exactly one
variable: whether the "extra" particles beyond the core are (a) this chunk's own possibly-
inaccurate local simulation of them, or (b) the true (oracle) trajectory a real exchange would
approximate.

Per the critique's own explicit warning (repeating exactly the bug it flagged from §4.5): halo
particles are deposited onto the FULL core+w local mesh with an EXPLICIT origin shift, never
relying on `scatter()`'s own periodic-wraparound convention on a mesh sized only for the halo
region itself.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

W_LIST_MPC = [20.0, 40.0, 80.0]


def run_reference_super_with_history(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid):
    """Same as bwt.run_reference_super, but with collect_all=True -- needed for the oracle halo's
    own per-step positions. Returns (final_pos, n_part, history) where history[n]["pos"] is the
    FULL super-box's own particle position (flat, matching q_grid.reshape(-1,3) ordering) at the
    END of BullFrog step n (a_n+1)."""
    q = q_grid.reshape(-1, 3)
    grad_phi_ini = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2 = grad_inv_mu2_grid.reshape(-1, 3)
    out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, bwt.BOXSIZE_SUPER, bwt.RES_SUPER,
                              bwt.A_INI, bwt.A_END, bwt.N_P, cs=bwt.CS, tau=bwt.TAU,
                              check_momentum=False, collect_all=True)
    return jnp.asarray(out["pos"]).reshape(-1, 3), q.shape[0], out["history"]


def halo_index_mask(res_super, lo_core, hi_core, w_cells):
    """Boolean mask, shape (res_super,res_super,res_super), True for the Lagrangian HALO shell:
    within w_cells of the core on any axis, but NOT inside the core itself. Matches the SAME
    q-index convention `extract_cube`/`bwt.LO_CORE`/`HI_CORE` already use."""
    idx = onp.arange(res_super)
    lo_h, hi_h = lo_core - w_cells, hi_core + w_cells
    in_halo_1d = (idx >= lo_h) & (idx < hi_h)
    in_core_1d = (idx >= lo_core) & (idx < hi_core)
    in_halo_box = in_halo_1d[:, None, None] & in_halo_1d[None, :, None] & in_halo_1d[None, None, :]
    in_core_box = in_core_1d[:, None, None] & in_core_1d[None, :, None] & in_core_1d[None, None, :]
    return in_halo_box & (~in_core_box), (lo_h, hi_h)


def run_oracle_halo_subbox(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, w_mpc, history_full,
                          pos_full_initial):
    """CORE evolved by this chunk's own real KDK dynamics; HALO(w) sourced each step from the
    monolithic reference's own (lagged-by-one-step) trajectory -- NOT evolved by this chunk.
    Ghost boundary placed at the edge of core+halo(w) (same 2LPT-ghost mechanism as bwt's own
    `run_open_buffered_subbox`, just at a NARROWER extent than the pure-buffer version)."""
    w_cells = int(round(w_mpc / bwt.DX))
    lo_core, hi_core = bwt.LO_CORE, bwt.HI_CORE
    halo_mask, (lo_h, hi_h) = halo_index_mask(bwt.RES_SUPER, lo_core, hi_core, w_cells)
    halo_mask_flat = halo_mask.ravel()
    n_halo = int(halo_mask_flat.sum())

    res_local = hi_h - lo_h  # core+halo(w) extent, matches bwt's own "core+buffer" role but narrower
    boxsize_local = res_local * bwt.DX
    origin = jnp.asarray([lo_h * bwt.DX, lo_h * bwt.DX, lo_h * bwt.DX])

    q_core, gpi_core, ginv_core = bwt.extract_cube(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                                                   lo_core, hi_core)
    # core's own q, but expressed in the core+halo(w) LOCAL frame (not the core-only frame
    # `extract_cube` would give) -- needed so core and halo particles share one coordinate system.
    q_core_local = q_core + jnp.asarray([lo_core * bwt.DX, lo_core * bwt.DX, lo_core * bwt.DX]) - origin
    n_part_core = q_core_local.shape[0]

    q_full_flat = q_grid.reshape(-1, 3)
    grad_phi_ini_full_flat = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full_flat = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full_flat.shape[0]

    dtype = jnp.float64
    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)

    x_core, pi_core = driver.initial_state(cosmo, q_core_local, gpi_core, ginv_core, bwt.A_INI)
    x_core, pi_core = x_core.astype(dtype), pi_core.astype(dtype)

    shape_local = (res_local,) * 3

    def halo_positions_local(step_idx):
        """step_idx<0 -> initial (a_ini) 2LPT-predicted position for the halo particles (matching
        how core's own x_core starts at initial_state); step_idx>=0 -> monolithic reference's OWN
        position at the END of that step, i.e. the 'lagged by one step' convention."""
        if step_idx < 0:
            D_ini = float(schedule["all_D"][0])
            E_ini = float(forcesplit.growth_E(cosmo, bwt.A_INI))
            x_halo_full = (q_full_flat
                          + forcesplit.psi_2lpt(D_ini, E_ini, grad_phi_ini_full_flat, grad_inv_mu2_full_flat))
        else:
            x_halo_full = history_full[step_idx]["pos"]
        x_halo = x_halo_full[jnp.asarray(halo_mask_flat)]
        return jnp.mod(x_halo - origin, boxsize_local)

    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    x_core_wrapped = jnp.mod(x_core, boxsize_local)
    x_halo0 = halo_positions_local(-1)
    delta0 = scatter(mesh0_local, jnp.concatenate([x_core_wrapped, x_halo0], axis=0),
                     n_part_core + n_halo, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_core_mid = jnp.mod(x_core + ddrift1_n * pi_core, boxsize_local)
        x_halo_n = halo_positions_local(n - 1)  # lagged: halo's own position at START of this step

        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, jnp.concatenate([x_core_mid, x_halo_n], axis=0),
                               n_part_core + n_halo, res_local, boxsize_local, dtype_num=64, worder=2)

        x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full_flat, grad_inv_mu2_full_flat)
        mesh0_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                                  dtype_num=64, worder=2)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[(lo_h - 1) % bwt.RES_SUPER, lo_h:hi_h, lo_h:hi_h],
            "x_hi": phi_2lpt_full[hi_h % bwt.RES_SUPER, lo_h:hi_h, lo_h:hi_h],
            "y_lo": phi_2lpt_full[lo_h:hi_h, (lo_h - 1) % bwt.RES_SUPER, lo_h:hi_h],
            "y_hi": phi_2lpt_full[lo_h:hi_h, hi_h % bwt.RES_SUPER, lo_h:hi_h],
            "z_lo": phi_2lpt_full[lo_h:hi_h, lo_h:hi_h, (lo_h - 1) % bwt.RES_SUPER],
            "z_hi": phi_2lpt_full[lo_h:hi_h, lo_h:hi_h, hi_h % bwt.RES_SUPER],
        }

        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = bwt.apply_laplacian_open_xyz(phi, bwt.DX, ghosts)
            num = (2.0 * phi - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev
                  + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res))
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_core_mid, n_part_tot=n_part_core, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        pi_core1 = alpha_n * pi_core + beta_n * A_mid
        x_core1 = x_core_mid + ddrift2_n * pi_core1
        x_core, pi_core = x_core1, pi_core1

    return x_core.reshape(-1, 3), n_part_core, boxsize_local, res_local, origin


def main():
    t_setup0 = time.time()
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    print(f"setup: {time.time()-t_setup0:.1f}s", flush=True)

    t0 = time.time()
    pos_super, n_part_super, history_full = run_reference_super_with_history(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    print(f"(A) reference super-box run (collect_all=True): {time.time()-t0:.1f}s", flush=True)

    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                          dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE,
                                             bwt.LO_CORE:bwt.HI_CORE])

    results = {}
    for w in W_LIST_MPC:
        print(f"\n--- oracle halo w={w} Mpc/h ---", flush=True)
        t0 = time.time()
        x_core, n_part_core, boxsize_local, res_local, origin = run_oracle_halo_subbox(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, w, history_full, pos_super)
        print(f"  done, {time.time()-t0:.1f}s", flush=True)

        x_core_global = jnp.mod(x_core + origin, bwt.BOXSIZE_SUPER)
        mesh_core = jnp.zeros((bwt.RES_SUB_CORE,) * 3, dtype=jnp.float64)
        delta_core = onp.asarray(scatter(mesh_core, x_core_global - jnp.asarray(
            [bwt.LO_CORE * bwt.DX] * 3), n_part_core, bwt.RES_SUB_CORE, bwt.BOXSIZE_SUB_CORE,
            dtype_num=64, worder=2))

        diff = delta_core - delta_ref_core
        rel_rms = float(onp.linalg.norm(diff) / (onp.linalg.norm(delta_ref_core) + 1e-300))
        rows = kbinned_diagnostics(delta_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE,
                                   k_max=0.1, b=w, n_bins=8)
        max_1mr = max(r["one_minus_r"] for r in rows)
        max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
        print(f"  w={w}: rel_rms={rel_rms:.4f}  max(1-r) k<0.1={max_1mr:.5f}  "
             f"max|amp_ratio-1| k<0.1={max_ampdev:.5f}", flush=True)
        results[str(w)] = {"w_mpc": w, "rel_rms": rel_rms, "max_1mr": max_1mr,
                          "max_ampdev": max_ampdev, "rows": rows}

    with open(RESULTS_DIR / "buffer_oracle_halo_test.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
