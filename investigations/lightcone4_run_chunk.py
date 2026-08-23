"""4x1x1 diagnostic version of lightcone_run_chunk_buffered.py -- same buffer/ghost mechanism and
particle-inflow BC (kept UNCHANGED, per user decision: "keep buffer/ghost, fix only deposit"), but
computes TWO alternative final particle selections side by side so lightcone4_assemble.py can
directly compare them on the SAME underlying dynamics run:

  - `pos_global_old` / `crossed_old`-derived `keep_old`: the CURRENT production convention --
    mask by each particle's own FINAL Eulerian position landing inside the chunk's nominal core
    box. Buffer particles borrowed from a neighbor's own core can double-count or drop here (see
    the plan/CLAUDE.md for the full mechanism).
  - `pos_global_new` / `keep_new`: the NEW convention -- mask by each particle's own FIXED,
    disjoint LAGRANGIAN starting index (`q_local`, decided once at extraction, never re-evaluated
    from where the particle ends up). Buffer-owned particles (borrowed from a neighbor) are NEVER
    deposited by this chunk under the new scheme, regardless of where they end up -- structurally
    ruling out double-counting or loss, since Lagrangian ownership partitions the super-box exactly
    once.

Both selections additionally require `crossed` (the onion-shell lightcone condition) -- onion-shell
selection itself was directly isolated (this session) and confirmed NOT responsible for the
internal grid-line/wedge artifact seen in the assembled figure; it is orthogonal to this ownership
fix and kept unmodified.

**Ghost resolution decoupled from local resolution (this session, per direct user instruction) --
see lightcone4_extract.py's own module docstring for the full rationale.** The per-step ghost
potential now sources from the coarser RES_SUPER_GHOST kernels (block-averaged from the same fine
realization), not the fine RES_SUPER ones -- avoiding a ~72GB-on-GPU wall at RES_SUPER=1024. Local
particle extraction/dynamics is UNCHANGED and still runs at the full fine RES_SUPER resolution. The
ghost face arrays are gathered via NEAREST-CELL lookup from the coarse mesh onto the local mesh's
own (finer) boundary-face index grid (`_fine_range_to_ghost_idx`/`_fine_single_to_ghost_idx`) --
a piecewise-constant approximation at the ghost mesh's own cell size, consistent with the design
premise that this channel is deliberately smooth/low-resolution by choice.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather

from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient

from buffer_width_test import apply_laplacian_open_xyz
from lightcone_geometry import build_lightcone_geometry, COSMO_KWARGS
from lightcone_selection import select_lightcone_shell
from lightcone4_extract import (
    build_and_cache_super_box_ic, build_and_cache_ghost_super_box_ic,
    BOXSIZE_SUPER, BOXSIZE_SUPER_PHYSICAL, RES_SUPER, RES_SUPER_GHOST, RES_SUB_CORE, OFFSET,
    DX, DX_GHOST, A_INI, CACHE_DIR,
)
from lightcone_run_chunk_buffered import (
    cheap_cosmo, extract_cube_general_numpy, _compute_ghost_phi,
)

BOXSIZE_CHUNK = 1000.0
N_P = 16
CS = 1.0
# TAU tied to the LOGICAL tiling extent's own fundamental mode (BOXSIZE_SUPER_PHYSICAL=4000), not
# the padded BOXSIZE_SUPER (4312.5) -- the padding is a pure wraparound-avoidance implementation
# detail, not a physically-intended change in domain size, and must not silently change the
# damping (see diagnose_wraparound_fix_nowrap.py, which caught exactly this confound).
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
BUFFER_MPC_DEFAULT = 150.0
SHELL_WIDTH_DEFAULT = 1
CHUNK_SIZE_FULL_GHOST = (RES_SUPER_GHOST ** 3) // 64
# Open-BC warm-start relaxation (root-cause fix for the grid-aligned ringing artifact -- see
# RESULTS.md's newest session and diagnose_warmstart_sweep.py for the full derivation). `phi` is
# warm-started via a PERIODIC FFT Poisson solve (fft_poisson_solve assumes the local box is
# periodic), then immediately handed to the OPEN-boundary operator: a discontinuous BC-TYPE
# transition at step 0 that launches a transient standing wave. Separately, even though the BC
# TYPE stays "open" for every step after that, the ghost VALUES themselves still jump
# discontinuously every step (D_mid/E_mid update once per BullFrog step, not continuously) -- phi
# is equilibrated to step n's own ghosts, then handed a new set with no transition, a smaller
# recurring version of the same shock. Both were swept and found to saturate quickly (step0: no
# further gain from 5000->20000; per_step: no further gain from 1000->3000) -- 5000/3000 is the
# validated, saturated choice, not an arbitrary large margin.
WARMSTART_STEP0_DEFAULT = 5000
WARMSTART_PER_STEP_DEFAULT = 3000


_GHOST_FACTOR = RES_SUPER // RES_SUPER_GHOST
assert RES_SUPER % RES_SUPER_GHOST == 0


def _fine_range_to_ghost_idx(lo_fine, hi_fine):
    """Map a FINE (RES_SUPER-resolution) index range [lo_fine,hi_fine) -- possibly negative or
    >=RES_SUPER, periodic -- to the coarser ghost mesh's own index array of the SAME length, via
    EXACT floor-division matching `lightcone4_extract._block_average`'s own grouping exactly (fine
    indices [g*factor,(g+1)*factor) -> ghost cell g). Correction: an earlier version of this
    function used `round(phys_pos/DX_GHOST)` -- physical-position "nearest cell" rounding -- which
    round-half-to-evens differently than floor-division at odd offsets within a block (e.g.
    fine_idx=3, factor=2: floor(3/2)=1 but round(3/2)=round(1.5)=2, banker's-rounds to the wrong
    ghost cell), silently misassigning roughly half the boundary-face lookups to the wrong ghost
    cell. Never actually applied to this production file even though it was fixed in this
    investigation's own standalone diagnostic scripts -- fixed here now."""
    fine_idx = onp.arange(lo_fine, hi_fine)
    ghost_idx = (fine_idx // _GHOST_FACTOR) % RES_SUPER_GHOST
    return jnp.asarray(ghost_idx)


def _fine_single_to_ghost_idx(fine_idx_wrapped):
    """Same mapping as `_fine_range_to_ghost_idx`, for a single already-wrapped fine index
    (e.g. the one-cell-beyond-the-boundary face index `(lo_x-1) % RES_SUPER`)."""
    return int(fine_idx_wrapped // _GHOST_FACTOR) % RES_SUPER_GHOST


def run_chunk4(ix, iy=0, buffer_mpc=BUFFER_MPC_DEFAULT, n_p=N_P, iz=0,
              shell_width=SHELL_WIDTH_DEFAULT, force=False,
              warmstart_step0=WARMSTART_STEP0_DEFAULT, warmstart_per_step=WARMSTART_PER_STEP_DEFAULT):
    out_path = CACHE_DIR / f"chunk4_{ix}_{iy}_lightcone_buffered.npz"
    if out_path.exists() and not force:
        print(f"chunk4 ({ix},{iy}): already cached at {out_path}")
        return out_path

    t0 = time.time()
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    core_offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, iz * BOXSIZE_CHUNK])
    r_min = float(onp.linalg.norm(core_offset))
    r_max = float(onp.linalg.norm(core_offset + BOXSIZE_CHUNK))
    z_near = float(r_to_z(r_min))
    z_far = float(r_to_z(r_max))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"=== chunk4 ({ix},{iy}) [buffered, b={buffer_mpc} Mpc/h]: core_offset={core_offset.tolist()}, "
         f"r in [{r_min:.1f},{r_max:.1f}] Mpc/h, z in [{z_near:.4f},{z_far:.4f}], a_end={a_end:.6f} ===")

    buf_cells = int(round(buffer_mpc / DX))
    assert OFFSET > buf_cells, (
        f"OFFSET={OFFSET} must exceed buf_cells={buf_cells} so ghost-face lookups "
        "((lo-1)%RES_SUPER, hi%RES_SUPER) never wrap -- see lightcone4_extract.py")
    # OFFSET pads every chunk's bounds into the interior of the (padded) super-box so neither the
    # local extraction nor the ghost-face lookups ever wrap (root-cause fix -- see
    # lightcone4_extract.py's own module docstring and diagnose_wraparound_fix_nowrap.py).
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    assert lo_x >= 1 and lo_y >= 1 and lo_z >= 1, "OFFSET too small -- ghost-face lo lookup would wrap"
    assert hi_x < RES_SUPER and hi_y < RES_SUPER and hi_z < RES_SUPER, (
        "OFFSET/RES_SUPER too small -- ghost-face hi lookup would wrap")
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    # Subtract OFFSET's own contribution so global_offset stays in the TRUE observer-frame physical
    # coordinate system (OFFSET is purely an internal super-box indexing detail, not a real shift
    # of where this chunk sits relative to the observer).
    global_offset = onp.array([(lo_x - OFFSET) * DX, (lo_y - OFFSET) * DX, (lo_z - OFFSET) * DX])
    print(f"    ... buf_cells={buf_cells}, res_local={res_local}, local bounds x=[{lo_x},{hi_x}) "
         f"y=[{lo_y},{hi_y}) z=[{lo_z},{hi_z}) (OFFSET={OFFSET})")

    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]
    del q_grid, gp_grid, gm_grid  # fine (RES_SUPER^3) host arrays -- only needed for extraction
                                 # above; never transferred to GPU (that's the whole point of the
                                 # ghost-resolution decoupling -- see module docstring).

    q_grid_ghost, gp_grid_ghost, gm_grid_ghost = build_and_cache_ghost_super_box_ic()
    q_full_flat = jnp.asarray(q_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
    n_part_full_ghost = q_full_flat.shape[0]
    print(f"    ... IC extraction {time.time()-t0:.1f}s, n_part_local={n_part_local}, "
         f"n_part_full_ghost={n_part_full_ghost}")

    cosmo = cheap_cosmo()
    schedule = driver.bullfrog_schedule(cosmo, A_INI, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, A_INI)
    x, pi = x.astype(jnp.float64), pi.astype(jnp.float64)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float64)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float64)
    phi_prev = phi

    if shell_width > 0:
        shell_lo = shell_width * DX
        shell_hi = (res_local - shell_width) * DX
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

    # Lagrangian-ownership mask (NEW): fixed, disjoint per-chunk core based on the STARTING
    # (Lagrangian) local index range [buf_cells, buf_cells+RES_SUB_CORE) on every axis -- exactly
    # the mirror image of `in_shell` above (that one guards the OUTER buffer edge; this one guards
    # the INNER core/buffer boundary). Decided once from q_local, never re-evaluated from where a
    # particle ends up -- this is what makes ownership disjoint and exhaustive across chunks.
    owns_lo = buf_cells * DX
    owns_hi = (buf_cells + RES_SUB_CORE) * DX
    owns_core = jnp.all((q_local >= owns_lo) & (q_local < owns_hi), axis=-1)
    owns_core_np = onp.asarray(owns_core)
    print(f"    ... Lagrangian core ownership: {float(owns_core.mean()):.6f} of local particles "
         f"(expect ~{(RES_SUB_CORE/res_local)**3:.6f})")

    # Ghost face indices are mapped onto the COARSER RES_SUPER_GHOST mesh (nearest-cell lookup on
    # physical position), not the fine RES_SUPER one -- see module docstring.
    idx_x = _fine_range_to_ghost_idx(lo_x, hi_x)
    idx_y = _fine_range_to_ghost_idx(lo_y, hi_y)
    idx_z = _fine_range_to_ghost_idx(lo_z, hi_z)
    idx_x_lo = _fine_single_to_ghost_idx(int((lo_x - 1) % RES_SUPER))
    idx_x_hi = _fine_single_to_ghost_idx(int(hi_x % RES_SUPER))
    idx_y_lo = _fine_single_to_ghost_idx(int((lo_y - 1) % RES_SUPER))
    idx_y_hi = _fine_single_to_ghost_idx(int(hi_y % RES_SUPER))
    idx_z_lo = _fine_single_to_ghost_idx(int((lo_z - 1) % RES_SUPER))
    idx_z_hi = _fine_single_to_ghost_idx(int(hi_z % RES_SUPER))

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    history = [{"a": A_INI, "pos": onp.asarray(x)}]
    t1 = time.time()
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float64)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2)

        phi_2lpt_full = _compute_ghost_phi(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                          n_part_full_ghost, RES_SUPER_GHOST, BOXSIZE_SUPER,
                                          CHUNK_SIZE_FULL_GHOST)
        ghosts = {
            "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
        }

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
        deta_n_val = d_eta / m_n_val
        delta_res_frozen = delta_actual - jnp.mean(delta_actual)

        def substep_body(carry, _):
            phi_c, phi_prev_c = carry
            lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * TAU * deta_n_val) * phi_prev_c
                  + CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * TAU * deta_n_val)
            return (phi_next, phi_c), None

        # Relax phi under THIS step's own (open-BC) operator before the official substep count --
        # n==0 removes the one-time periodic-warm-start-to-open-BC shock; n>0 removes the smaller,
        # recurring ghost-value jump at every step. See WARMSTART_STEP0_DEFAULT's own comment above.
        extra = warmstart_step0 if n == 0 else warmstart_per_step
        if extra > 0:
            (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)

        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

        acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2)
                          for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1

        if in_shell is not None:
            a_new = float(schedule["all_a"][n + 1])
            D_new = float(schedule["all_D"][n + 1])
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                       / cosmo.Dplusda(a_new))
            x_2lpt_local_new = q_local + forcesplit.psi_2lpt(D_new, E_new, gp_local, gm_local)
            pi_2lpt_local_new = gp_local + dEdD_new * gm_local
            x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
            pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)

        x, pi = x1, pi1

        history.append({"a": float(schedule["all_a"][n + 1]), "pos": onp.asarray(x)})

    print(f"    ... dynamics {time.time()-t1:.1f}s (N_P={n_p}), final a={history[-1]['a']}")

    sel = select_lightcone_shell(history, comoving_dist, observer_pos=onp.zeros(3),
                                 global_offset=global_offset)
    pos_global, z_cross, crossed = sel["pos_global"], sel["z_cross"], sel["crossed"]

    core_lo = core_offset
    core_hi = core_offset + BOXSIZE_CHUNK
    in_core_eulerian = onp.all((pos_global >= core_lo) & (pos_global < core_hi), axis=-1)
    keep_old = crossed & in_core_eulerian
    keep_new = crossed & owns_core_np

    frac_crossed = float(crossed.mean())
    frac_kept_old = float(keep_old.mean())
    frac_kept_new = float(keep_new.mean())
    print(f"    ... selection done: frac_crossed={frac_crossed:.6f}, "
         f"frac_kept(OLD eulerian)={frac_kept_old:.6f}, frac_kept(NEW lagrangian)={frac_kept_new:.6f}, "
         f"total {time.time()-t0:.1f}s")

    onp.savez_compressed(
        out_path,
        pos_global_old=pos_global[keep_old].astype(onp.float32),
        z_cross_old=z_cross[keep_old].astype(onp.float32),
        pos_global_new=pos_global[keep_new].astype(onp.float32),
        z_cross_new=z_cross[keep_new].astype(onp.float32),
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, buffer_mpc=buffer_mpc, buf_cells=buf_cells, res_local=res_local,
        core_offset=core_offset,
        r_min=r_min, r_max=r_max, z_near=z_near, z_far=z_far, a_end=a_end,
        n_p=n_p, frac_crossed=frac_crossed, frac_kept_old=frac_kept_old, frac_kept_new=frac_kept_new,
        wall_time_s=time.time() - t0,
    )
    print(f"    ... saved to {out_path}")
    return out_path


if __name__ == "__main__":
    ix = int(sys.argv[1])
    iy = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    buffer_mpc = float(sys.argv[3]) if len(sys.argv) > 3 else BUFFER_MPC_DEFAULT
    run_chunk4(ix, iy, buffer_mpc=buffer_mpc)
    print("DONE")
