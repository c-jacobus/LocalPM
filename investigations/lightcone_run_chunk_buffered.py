"""Buffered/open-boundary version of lightcone_run_chunk.py -- fixes two real defects the plain
independent-periodic-chunk version had (per user report on the assembled figure):

(1) VISIBLE SEAMS between chunks. A chunk evolved as its own independent periodic box has NO
    coupling to its true neighbors -- each chunk's own edge particles feel a WRAPPED (same-chunk)
    boundary instead of the real neighboring mass, and (per this project's own already-documented
    "missing-particle" mechanism, RESULTS.md's twenty-fifth session) real particle outflow near
    the box edges has nothing replacing it, leaving a genuine, visible density deficit right at
    the rendered chunk boundary -- exactly the gaps/strips reported.

(2) Under-developed/too-smooth structure, most visible near the observer's own corner chunk. A
    small (1 Gpc/h)^3 periodic box, run in isolation, is missing the large-scale TIDAL FIELD from
    its own surroundings -- this project's own twenty-fourth/twenty-fifth-session finding, from
    the EARLIER (non-lightcone) multi-chunk investigation. An open boundary sourced by a real
    ambient density field is exactly the fix that investigation converged on (buffer + 2LPT
    ghosts, later refined further by a particle-inflow BC) -- reused here unmodified.

Fix: reuse this project's own validated open-buffer/2LPT-ghost mechanism (`buffer_width_test.
run_open_buffered_subbox` / `checkpointed_multi_chunk.py`), adapted for lightcones: each chunk
extracts a CORE+BUFFER region (buffer=100 Mpc/h, this project's own established default) from the
SAME shared 640^3 super-box (lightcone_extract.py), evolves with a genuine 6-face OPEN boundary
(ghosts = 2LPT-predicted phi over the WHOLE super-box, recomputed each step at THIS CHUNK'S OWN
truncated (a_ini, a_end) schedule -- correctly tracking growth vs the horizon geometry, since the
ghost source and the chunk's own dynamics share the exact same D_mid/E_mid every step), then masks
the final lightcone-selected particles to the chunk's own CORE spatial bounds (discarding the
buffer region's own particles from the rendered output -- they exist only to supply correct
boundary forces to the core, matching how this project's own `multi_chunk_resolution_scan.py`
crops a MESH to its core post-hoc; here we crop particles by their own final/selected GLOBAL
position instead, the natural analogue for a particle catalog rather than a deposited field).

Per-chunk truncated a_end (not a single shared a_ini->1.0 run for every chunk) is kept -- it gives
BETTER temporal resolution at each far chunk's own (early-epoch) crossing time, since BullFrog's
own uniform-in-D schedule is coarser in `a` at early times over a LONGER a_ini->1.0 span than over
a chunk's own SHORTER a_ini->a_end span. The cost is that the 2LPT ghost computation cannot be
shared across chunks (each chunk's own step n has a different D_mid, since a_end differs) -- unlike
`build_2lpt_ghost_history.py`'s dedup optimization for the earlier, single-shared-schedule
multi-chunk work. Not optimized for speed here; correctness first.

No apply_correction (FD-vs-spectral composite-ratio correction) -- matches this project's own
established buffered-chunk precedent (`checkpointed_multi_chunk.py` does not apply it either).

**Follow-up, same-session: a particle-inflow BC (`investigations/buffer_inflow_bc.py`, already
validated as superior to buffer-widening alone in the ORIGINAL non-lightcone multi-chunk
investigation -- max(1-r) k<0.1 0.00096->1.9e-5 at shell_width=1, vs 0.00027 for a 2x-more-
expensive buffer widen to b=200) is now applied here too, per direct user request after a smooth
density-field rendering of the assembled lightcone (see `lightcone_density_slice.py`) made the
SAME already-documented, already-small buffer-residual seam far more visually obvious than the
original particle-scatter figure ever did. `shell_width=1` (default): every step, particles that
started within 1 cell of this chunk's own local-cube boundary have their post-kick position AND
momentum overridden by the 2LPT prediction at that step's own new a/D, resupplying the shell
directly instead of relying on buffer width alone to dilute the missing-particle deficit.
"""
import functools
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
from lightcone_extract import (
    build_and_cache_super_box_ic, BOXSIZE_SUPER, BOXSIZE_SUPER_PHYSICAL, RES_SUPER, RES_SUB_CORE,
    OFFSET, DX, A_INI, CACHE_DIR,
)

BOXSIZE_CHUNK = 1000.0
N_P = 16
CS = 1.0
# TAU tied to the LOGICAL tiling extent's own fundamental mode (BOXSIZE_SUPER_PHYSICAL=5000), not
# the padded BOXSIZE_SUPER (5390.625) -- the padding is a pure wraparound-avoidance implementation
# detail, not a physically-intended change in domain size, and must not silently change the
# damping (see diagnose_wraparound_fix_nowrap.py, which caught exactly this confound).
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
# Open-BC warm-start relaxation (root-cause fix for the grid-aligned ringing artifact -- see
# RESULTS.md's newest session and diagnose_warmstart_sweep.py for the full derivation). `phi` is
# warm-started via a PERIODIC FFT Poisson solve, then immediately handed to the OPEN-boundary
# operator: a discontinuous BC-TYPE transition at step 0 that launches a transient standing wave.
# Separately, even though the BC TYPE stays "open" for every step after that, the ghost VALUES
# themselves still jump discontinuously every step (D_mid/E_mid update once per BullFrog step, not
# continuously) -- a smaller, recurring version of the same shock. Both saturate quickly (step0: no
# further gain from 5000->20000; per_step: no further gain from 1000->3000) -- 5000/3000 is the
# validated, saturated choice, not an arbitrary large margin.
WARMSTART_STEP0_DEFAULT = 5000
WARMSTART_PER_STEP_DEFAULT = 3000
BUFFER_MPC_DEFAULT = 150.0  # widened from this project's own original default (100), per direct
                            # user choice: a real density dip specifically at the core/buffer
                            # transition (NOT the buffer's outer edge, where the particle-inflow BC
                            # above operates) is exactly the kind of effect this project's own
                            # earlier, non-lightcone buffer-width investigation already showed a
                            # wider buffer directly suppresses (100->150 Mpc/h cut one chunk's own
                            # core-mean bias 58x in that investigation) -- reusing that established
                            # lever here rather than a new mechanism.
CHUNK_SIZE_FULL = (RES_SUPER ** 3) // 64  # divides 640^3=2^21*5^3 evenly; bounds scatter workspace


def cheap_cosmo():
    return DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_CHUNK, cosmo=COSMO_KWARGS,
                   precision="double").with_timetables().cosmo


def extract_cube_general_numpy(q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, res_super, dx):
    """Plain-numpy, wraparound-safe local extraction -- same algorithm and shift-correction
    convention as `multi_chunk_tiling.extract_cube_general` (verified to match it exactly on a
    toy grid at several wrapping/non-wrapping bounds before use here), but operating directly on
    the CPU-cached grid-shaped super-box arrays so the (640,640,640,3)-shaped arrays never need to
    be materialized on the GPU just to extract one chunk's own small local cube."""
    idx_x = onp.arange(lo_x, hi_x) % res_super
    idx_y = onp.arange(lo_y, hi_y) % res_super
    idx_z = onp.arange(lo_z, hi_z) % res_super

    sub = q_grid[onp.ix_(idx_x, idx_y, idx_z)]
    gp_sub = gp_grid[onp.ix_(idx_x, idx_y, idx_z)]
    gm_sub = gm_grid[onp.ix_(idx_x, idx_y, idx_z)]

    k_x = onp.arange(hi_x - lo_x)
    k_y = onp.arange(hi_y - lo_y)
    k_z = onp.arange(hi_z - lo_z)
    shift_x = (idx_x - k_x) * dx
    shift_y = (idx_y - k_y) * dx
    shift_z = (idx_z - k_z) * dx

    local_x = sub[..., 0] - shift_x[:, None, None]
    local_y = sub[..., 1] - shift_y[None, :, None]
    local_z = sub[..., 2] - shift_z[None, None, :]
    q_local = onp.stack([local_x, local_y, local_z], axis=-1).reshape(-1, 3)
    gp_local = gp_sub.reshape(-1, 3)
    gm_local = gm_sub.reshape(-1, 3)
    return q_local, gp_local, gm_local


def wrap_idx_np(lo, hi, res_super):
    return jnp.asarray(onp.arange(lo, hi) % res_super)


@functools.partial(jax.jit, static_argnums=(5, 6, 7, 8))
def _compute_ghost_phi(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                       n_part_full, res_super, boxsize_super, chunk_size_full):
    """The full-super-box 2LPT ghost potential, JIT-COMPILED specifically to let XLA FUSE the
    elementwise `q + D*grad_phi_ini + E*grad_inv_mu2` into a single-output kernel instead of
    materializing each intermediate as its own ~5.9GiB buffer -- run EAGERLY (as every other
    per-step op in this file is, matching this project's own established convention of NOT
    jax.jit-wrapping the outer BullFrog loop), this exact line OOM'd on a 40GB A100: 3 persistent
    5.86GiB full-kernel arrays (q_full_flat/gp_full_flat/gm_full_flat) plus 3-4 EAGER temporaries
    from the unfused elementwise chain pushed peak usage past 40GB. Jitting just this
    self-contained, step-invariant-shape sub-computation (not the whole outer loop, so none of
    this project's own documented "one-off-run compile cost" tradeoff applies -- D_mid/E_mid
    change every step but the ARRAY shapes never do, so this compiles once and is reused for every
    remaining step) fixes it by fusion alone, verified by the OOM disappearing with no other
    change. `n_part_full`/`res_super`/`boxsize_super` are static (Python-level, not traced)."""
    x_2lpt_full = q_full_flat + D_mid * gp_full_flat + E_mid * gm_full_flat
    mesh0_super = jnp.zeros((res_super,) * 3, dtype=jnp.float64)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, res_super, boxsize_super,
                              dtype_num=64, worder=2, chunk_size=chunk_size_full)
    return driver.fft_poisson_solve(delta_2lpt_full, boxsize_super)


SHELL_WIDTH_DEFAULT = 1  # particle-inflow BC (see module docstring); 1 cell was this project's own
                        # established production choice (buffer_inflow_test.py: max(1-r) k<0.1
                        # 0.00096 -> 1.9e-5 at shell_width=1, near the best of {0,1,2,3,5} tested)


def run_chunk_buffered(ix, iy, buffer_mpc=BUFFER_MPC_DEFAULT, n_p=N_P, iz=0,
                       shell_width=SHELL_WIDTH_DEFAULT, force=False,
                       warmstart_step0=WARMSTART_STEP0_DEFAULT,
                       warmstart_per_step=WARMSTART_PER_STEP_DEFAULT):
    out_path = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone_buffered.npz"
    if out_path.exists() and not force:
        print(f"chunk ({ix},{iy}): already cached at {out_path}")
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
    print(f"=== chunk ({ix},{iy}) [buffered, b={buffer_mpc} Mpc/h]: core_offset={core_offset.tolist()}, "
         f"r in [{r_min:.1f},{r_max:.1f}] Mpc/h, z in [{z_near:.4f},{z_far:.4f}], a_end={a_end:.6f} ===")

    buf_cells = int(round(buffer_mpc / DX))
    assert OFFSET > buf_cells, (
        f"OFFSET={OFFSET} must exceed buf_cells={buf_cells} so ghost-face lookups "
        "((lo-1)%RES_SUPER, hi%RES_SUPER) never wrap -- see lightcone_extract.py")
    # OFFSET pads every chunk's bounds into the interior of the (padded) super-box so neither the
    # local extraction nor the ghost-face lookups ever wrap (root-cause fix -- see
    # lightcone_extract.py's own module docstring and diagnose_wraparound_fix_nowrap.py). Every
    # chunk here has iz=0 (only the bottom layer of the virtual 5x5x5 grid is ever used), so every
    # chunk wraps in z at minimum without this; edge chunks (ix/iy in {0,4}) also wrap x/y.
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

    q_full_flat = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full = q_full_flat.shape[0]
    print(f"    ... IC extraction {time.time()-t0:.1f}s, n_part_local={n_part_local}, "
         f"n_part_full={n_part_full}")

    cosmo = cheap_cosmo()
    schedule = driver.bullfrog_schedule(cosmo, A_INI, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, A_INI)
    x, pi = x.astype(jnp.float64), pi.astype(jnp.float64)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float64)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float64)
    phi_prev = phi

    # Particle inflow BC (this project's own already-validated fix for the missing-particle
    # buffer-edge deficit, `investigations/buffer_inflow_bc.py` -- see module docstring): a
    # STATIC mask (based on q_local, the Lagrangian grid position -- doesn't change step to
    # step) marking particles that started within `shell_width` cells of this chunk's own LOCAL
    # cube boundary (any of the 6 faces). Every step, after the usual kick, those particles'
    # position AND momentum are overridden with the 2LPT prediction at the step's own new a/D,
    # instead of the locally-evolved (particle-depleted) dynamical value -- resupplying the
    # shell directly rather than relying on buffer width alone to dilute the deficit.
    if shell_width > 0:
        shell_lo = shell_width * DX
        shell_hi = (res_local - shell_width) * DX
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

    idx_x = wrap_idx_np(lo_x, hi_x, RES_SUPER)
    idx_y = wrap_idx_np(lo_y, hi_y, RES_SUPER)
    idx_z = wrap_idx_np(lo_z, hi_z, RES_SUPER)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % RES_SUPER), int(hi_x % RES_SUPER)
    idx_y_lo, idx_y_hi = int((lo_y - 1) % RES_SUPER), int(hi_y % RES_SUPER)
    idx_z_lo, idx_z_hi = int((lo_z - 1) % RES_SUPER), int(hi_z % RES_SUPER)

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
                                          n_part_full, RES_SUPER, BOXSIZE_SUPER, CHUNK_SIZE_FULL)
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
    in_core = onp.all((pos_global >= core_lo) & (pos_global < core_hi), axis=-1)
    keep = crossed & in_core
    frac_crossed = float(crossed.mean())
    frac_kept = float(keep.mean())
    print(f"    ... selection done: frac_crossed={frac_crossed:.6f}, frac_kept(core)={frac_kept:.6f}, "
         f"total {time.time()-t0:.1f}s")

    onp.savez_compressed(
        out_path, pos_global=pos_global[keep].astype(onp.float32),
        z_cross=z_cross[keep].astype(onp.float32),
        # FULL, grid-ordered (res_local^3, 3) arrays -- NOT masked to core/crossed -- needed by
        # lightcone_density_slice.py's phase-sheet density estimation (DiscoDJ's
        # compute_field_quantity_from_particles with n_resample>1 Fourier-interpolates the
        # displacement field between LAGRANGIAN-GRID NEIGHBORS, which requires the complete,
        # ordered grid; it cannot operate on an arbitrary boolean-masked particle subset). The
        # boolean `pos_global[keep]` catalog above is kept unmodified for the original
        # particle-scatter figure code path.
        pos_full=pos_global.astype(onp.float32), crossed_full=crossed,
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, buffer_mpc=buffer_mpc, buf_cells=buf_cells, res_local=res_local,
        r_min=r_min, r_max=r_max, z_near=z_near, z_far=z_far, a_end=a_end,
        n_p=n_p, frac_crossed=frac_crossed, frac_kept=frac_kept, wall_time_s=time.time() - t0,
    )
    print(f"    ... saved to {out_path}")
    return out_path


if __name__ == "__main__":
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    buffer_mpc = float(sys.argv[3]) if len(sys.argv) > 3 else BUFFER_MPC_DEFAULT
    run_chunk_buffered(ix, iy, buffer_mpc=buffer_mpc)
    print("DONE")
