"""Small-scale, CORRECTNESS-focused proof-of-concept for the "coarsen the buffer, keep the core
fine" idea (#2 from the architecture discussion) -- this session's second experiment. NOT a
production benchmark: the goal here is to check the CONCEPT is even sound (does a masked-source,
coarse-buffer/fine-core scheme track the existing single-fine-mesh reference reasonably well)
before investing in the real engineering (proper windowed-sinc-consistent coarse ghosts, non-
aligned interpolation at the coarse/fine interface, chunk_size-aware production scaling).

Scheme, one BullFrog step:
  1. Coarse mesh (factor F coarser, covers the WHOLE local extent core+buffer): sourced by ALL
    local particles (no mask), ghosts from a DOWNSAMPLED (crude 2x2x2 block-average, not the
    validated windowed-sinc restriction -- a deliberate simplification for this proof-of-concept)
    version of the shared global ghost potential. Relaxed at the coarse mesh's own (larger, hence
    cheaper) CFL-stable substep size.
  2. Fine core-only mesh (res_sub_core, NOT res_local -- the actual point of this scheme): sourced
    by ONLY the particles physically inside the core (a position-dependent boolean mask multiplied
    into `scatter`'s own `weight` parameter -- particles outside the core get wrapped by DISCO-DJ's
    periodic convention, but their weight is exactly 0, so the wrap is harmless). Ghosts are the
    COARSE mesh's OWN just-updated solution, sampled at the fine core's boundary (integer-aligned
    coarse indices in this toy config -- production would need proper interpolation for the
    general, non-aligned case).
  3. Force on each particle = fine-mesh force if inside the core, else coarse-mesh force (a
    `jnp.where` blend on the SAME position mask used for the source weighting).

Toy config chosen so every coarsening/interface index divides evenly (F=1 by default here -- see
below -- BUF=8, RES_SUB_CORE=24) -- deliberately avoids the interpolation question to isolate
whether the CORE idea (masked source + coarse-mesh boundary handoff) is sound at all.

Debugging session (this session, continued from an earlier unresolved 175%-discrepancy result):
Round 1 fix -- the reference (`_run_open_buffered_subbox_core`) warm-starts phi via an FFT-Poisson
bootstrap of the initial density (phi = fft_poisson_solve(delta0), phi_prev = phi), NOT a cold
zero start as this prototype originally did. Fixed here for both meshes.
Round 2 diagnostic -- `run_mixed(force_coarse_only=True)` disables the fine mesh entirely (A_mid =
A_coarse everywhere), isolating whether the COARSE channel ALONE (at F=1, same resolution as the
reference) reproduces the reference before trusting the fine-mesh coupling on top of it.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import buffer_width_test as bwt
from discodj import DiscoDJ
from hyppm import driver, forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import scatter, gather
from multi_chunk_tiling import extract_cube_general, wrap_idx
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed

bwt.RES_SUPER = 48
bwt.BOXSIZE_SUPER = 300.0
bwt.RES_SUB_CORE = 24
bwt.DX = bwt.BOXSIZE_SUPER / bwt.RES_SUPER
bwt.A_INI = 1.0 / 11
bwt.A_END = 1.0
bwt.N_P = 4
bwt.CS = 1.0
K_F = 2 * onp.pi / bwt.BOXSIZE_SUPER
bwt.TAU = 2 * bwt.CS * K_F

RS = bwt.RES_SUPER
BUF = 8
RES_SUB_CORE = 24
F = 1   # coarsening factor for the buffer/coarse mesh
res_local = RES_SUB_CORE + 2 * BUF          # 40
assert res_local % F == 0
res_local_coarse = res_local // F           # 20 (at F=2) / 40 (at F=1)
assert BUF % F == 0 and RES_SUB_CORE % F == 0
dx_fine = bwt.DX
dx_coarse = dx_fine * F

dj = DiscoDJ(dim=3, res=RS, boxsize=bwt.BOXSIZE_SUPER, cosmo=bwt.COSMO_KWARGS, precision="double")
dj = (dj.with_timetables()
        .with_linear_ps(transfer_function="Eisenstein-Hu")
        .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
        .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
cosmo = dj.cosmo
q_grid = jnp.asarray(dj.q)
grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
if q_grid.ndim == 2:
    q_grid = q_grid.reshape(RS, RS, RS, 3)
    grad_phi_ini_grid = grad_phi_ini_grid.reshape(RS, RS, RS, 3)
    grad_inv_mu2_grid = grad_inv_mu2_grid.reshape(RS, RS, RS, 3)

lo_x, hi_x = 0, RES_SUB_CORE
lo_x_b, hi_x_b = lo_x - BUF, hi_x + BUF
lo_y_b, hi_y_b, lo_z_b, hi_z_b = lo_x_b, hi_x_b, lo_x_b, hi_x_b

# --- Reference: existing, validated single-fine-mesh entry point ---
pos_ref, n_part_ref, boxsize_ref, res_ref = run_open_buffered_subbox_general_checkpointed(
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
    lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b, use_checkpoint=True)
pos_ref = onp.asarray(pos_ref)
mesh0_ref = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
delta_ref_full = onp.asarray(scatter(mesh0_ref, jnp.asarray(pos_ref), n_part_ref, res_local,
                                     boxsize_ref, dtype_num=64, worder=2))
delta_ref_core = delta_ref_full[BUF:BUF + RES_SUB_CORE, BUF:BUF + RES_SUB_CORE, BUF:BUF + RES_SUB_CORE]
print(f"reference (single fine mesh): pos norm={onp.linalg.norm(pos_ref):.6f}")

# --- Mixed-resolution prototype setup (shared across both diagnostic runs below) ---
q_local, gp_local, gm_local = extract_cube_general(
    q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b)
q_full_flat = q_grid.reshape(-1, 3)
gp_full_flat = grad_phi_ini_grid.reshape(-1, 3)
gm_full_flat = grad_inv_mu2_grid.reshape(-1, 3)
n_part_full = q_full_flat.shape[0]

dtype = jnp.float64
n_part_local = q_local.shape[0]
boxsize_local = res_local * dx_fine
boxsize_core = RES_SUB_CORE * dx_fine
shape_local_coarse = (res_local_coarse,) * 3
shape_core_fine = (RES_SUB_CORE,) * 3

idx_x, idx_y, idx_z = wrap_idx(lo_x_b, hi_x_b, RS), wrap_idx(lo_y_b, hi_y_b, RS), wrap_idx(lo_z_b, hi_z_b, RS)
idx_x_lo, idx_x_hi = int((lo_x_b - 1) % RS), int(hi_x_b % RS)
idx_y_lo, idx_y_hi = int((lo_y_b - 1) % RS), int(hi_y_b % RS)
idx_z_lo, idx_z_hi = int((lo_z_b - 1) % RS), int(hi_z_b % RS)

# Coarse-mesh GLOBAL index arrays (length res_local_coarse, not res_local) -- take every F-th fine
# local index, then map to the downsampled GLOBAL coarse mesh's own index (RS//F sized). Valid
# because this toy config's own bounds (lo_x_b, hi_x_b, ...) are all F-divisible by construction.
RS_COARSE = RS // F
idx_x_c = (idx_x[::F] // F) % RS_COARSE
idx_y_c = (idx_y[::F] // F) % RS_COARSE
idx_z_c = (idx_z[::F] // F) % RS_COARSE
idx_x_lo_c, idx_x_hi_c = (idx_x_lo // F) % RS_COARSE, (idx_x_hi // F) % RS_COARSE
idx_y_lo_c, idx_y_hi_c = (idx_y_lo // F) % RS_COARSE, (idx_y_hi // F) % RS_COARSE
idx_z_lo_c, idx_z_hi_c = (idx_z_lo // F) % RS_COARSE, (idx_z_hi // F) % RS_COARSE

schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
x_init, pi_init = driver.initial_state(cosmo, q_local, gp_local, gm_local, bwt.A_INI)
x_init, pi_init = x_init.astype(dtype), pi_init.astype(dtype)

# Round 3 fix: `extract_cube_general` ALREADY returns positions in the LOCAL frame (0-based from
# the cube's own lo corner -- verified directly: q_local ranges [0, (res_local-1)*dx_fine], not
# [lo_x_b*dx_fine, hi_x_b*dx_fine]). The reference (`_run_open_buffered_subbox_core`) uses x_mid
# directly with NO further shift. This prototype previously subtracted an EXTRA `offset0 =
# lo_x_b*dx_fine` (negative, since lo_x_b=-BUF) from already-local coordinates -- since subtracting
# a negative number ADDS it, this silently shifted every position by +BUF*dx_fine (50 h^-1 Mpc in
# this config) before any masking/scattering, misplacing the assumed "core" region relative to the
# actual mesh and the density field along with it -- a uniform coordinate-frame error, not a
# boundary-local one, exactly consistent with the flat (non-decaying-with-distance) residual
# profile found earlier. Fix: use x_mid (and x, pos_mixed) directly -- they are ALREADY local.

# Core-boundary location in the COARSE mesh's own index units (integer-aligned by construction).
c_lo, c_hi = BUF // F, (BUF + RES_SUB_CORE) // F
c_lo_ghost, c_hi_ghost = c_lo - 1, c_hi


def block_average_3d(field, factor):
    s = field.shape[0] // factor
    return field.reshape(s, factor, s, factor, s, factor).mean(axis=(1, 3, 5))


def upsample_face(face2d, factor):
    # Nearest-neighbor upsample -- a deliberate simplification for this proof-of-concept
    # (production would want a windowed-sinc-consistent prolongation, matching this project's
    # own validated `local_restrict`/`prolongate` pair).
    return jnp.repeat(jnp.repeat(face2d, factor, axis=0), factor, axis=1)


def run_mixed(force_coarse_only=False, warm_start=True, verbose=False, fine_passthrough_check=False):
    """One full N_P-step run of the mixed-resolution scheme. `force_coarse_only=True` disables the
    fine mesh entirely (A_mid = A_coarse for every particle, core_mask treated as always False for
    the FORCE blend only, though the fine mesh is still built/relaxed in parallel so this stays a
    minimal, single-flag diagnostic rather than a second code path) -- isolates whether the coarse
    channel alone (at F=1, same resolution as the reference) matches the reference before trusting
    the fine-mesh coupling. `warm_start=False` reverts to the ORIGINAL cold (zero) phi start, kept
    only to demonstrate the round-1 fix's own effect on request. `fine_passthrough_check=True`
    (round 3): implies force_coarse_only (particle trajectory is then KNOWN to exactly match the
    reference, verified separately), and at every step prints |phi_fine - phi_coarse_core_slice| --
    since the trajectory is exact in this mode, phi_coarse's own core-region slice IS the ground
    truth, isolating whether the fine mesh's own relaxation (given correct ghosts + correct masked
    source for a known-correct trajectory) reproduces it, independent of any particle-feedback
    divergence."""
    if fine_passthrough_check:
        force_coarse_only = True
    x, pi = x_init, pi_init

    x0_local = x
    core_mask0 = jnp.all((x0_local >= BUF * dx_fine) & (x0_local < (BUF + RES_SUB_CORE) * dx_fine), axis=-1)

    if warm_start:
        # Round 1 fix: mirror the reference's own phi = fft_poisson_solve(delta0); phi_prev = phi
        # warm start exactly, instead of cold-starting both meshes at zero (see module docstring).
        mesh0_coarse_init = jnp.zeros(shape_local_coarse, dtype=dtype)
        delta0_coarse = scatter(mesh0_coarse_init, x0_local, n_part_local, res_local_coarse, boxsize_local,
                               dtype_num=64, worder=2)
        phi_coarse = driver.fft_poisson_solve(delta0_coarse, boxsize_local).astype(dtype)
        phi_coarse_prev = phi_coarse

        x0_core_local = x0_local - BUF * dx_fine
        mesh0_fine_init = jnp.zeros(shape_core_fine, dtype=dtype)
        delta0_fine = scatter(mesh0_fine_init, x0_core_local, RES_SUB_CORE ** 3, RES_SUB_CORE, boxsize_core,
                             dtype_num=64, worder=2, weight=core_mask0.astype(dtype)[:, None])
        # Round 3 fix (see module docstring): the reference's own zero-mode projection subtracts
        # the mean over the WHOLE local (core+buffer) region -- which is exactly 0 by construction
        # (n_part_local/res_local_coarse**3 == 1 exactly) -- NOT the core sub-region's own local
        # mean. Subtracting delta_fine's own local mean instead zeros out a REAL large-scale signal
        # specific to this small sub-volume (this core region's own true density relative to its
        # enclosing patch), producing a wrong elliptic source. Use the same global-consistent
        # normalization (subtract 1.0, the fixed global rhomean, not the local sample mean).
        delta0_fine_frozen = delta0_fine - 1.0
        phi_fine = driver.fft_poisson_solve(delta0_fine_frozen, boxsize_core).astype(dtype)
        phi_fine_prev = phi_fine
        if verbose:
            print(f"  [warm start] phi_coarse norm={float(jnp.linalg.norm(phi_coarse)):.4f}, "
                 f"phi_fine norm={float(jnp.linalg.norm(phi_fine)):.4f}")
    else:
        phi_coarse = jnp.zeros(shape_local_coarse, dtype=dtype)
        phi_coarse_prev = jnp.zeros(shape_local_coarse, dtype=dtype)
        phi_fine = jnp.zeros(shape_core_fine, dtype=dtype)
        phi_fine_prev = jnp.zeros(shape_core_fine, dtype=dtype)

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
        deta_fine, m_fine = bwt.subcycle_for_step(cosmo, schedule, n)
        deta_coarse = deta_fine * F   # CFL-stable step at F-times-coarser dx scales linearly
        m_coarse = max(4, int(round(m_fine / F)))

        x_mid = x + ddrift1_n * pi
        x_local = x_mid
        core_mask = jnp.all((x_local >= BUF * dx_fine) & (x_local < (BUF + RES_SUB_CORE) * dx_fine), axis=-1)

        # Global ghost source (2LPT, shared) -- same mechanism as the production architecture.
        x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_full_flat, gm_full_flat)
        mesh0_super = jnp.zeros((RS,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RS, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
        phi_2lpt_full_coarse = block_average_3d(phi_2lpt_full, F)   # crude downsample for coarse ghosts

        ghosts_coarse = {
            "x_lo": phi_2lpt_full_coarse[idx_x_lo_c][idx_y_c][:, idx_z_c],
            "x_hi": phi_2lpt_full_coarse[idx_x_hi_c][idx_y_c][:, idx_z_c],
            "y_lo": phi_2lpt_full_coarse[idx_x_c][:, idx_y_lo_c][:, idx_z_c],
            "y_hi": phi_2lpt_full_coarse[idx_x_c][:, idx_y_hi_c][:, idx_z_c],
            "z_lo": phi_2lpt_full_coarse[idx_x_c][:, idx_y_c][:, :, idx_z_lo_c],
            "z_hi": phi_2lpt_full_coarse[idx_x_c][:, idx_y_c][:, :, idx_z_hi_c],
        }

        mesh0_coarse = jnp.zeros(shape_local_coarse, dtype=dtype)
        delta_coarse = scatter(mesh0_coarse, x_mid,
                              n_part_local, res_local_coarse, boxsize_local, dtype_num=64, worder=2)
        delta_coarse_frozen = delta_coarse - jnp.mean(delta_coarse)

        def substep_coarse(carry, _):
            phi_c, phi_prev_c = carry
            lphi = bwt.apply_laplacian_open_xyz(phi_c, dx_coarse, ghosts_coarse)
            num = (2.0 * phi_c - (1.0 - 0.5 * bwt.TAU * deta_coarse) * phi_prev_c
                  + bwt.CS ** 2 * deta_coarse ** 2 * (lphi - delta_coarse_frozen))
            return (num / (1.0 + 0.5 * bwt.TAU * deta_coarse), phi_c), None
        (phi_coarse, phi_coarse_prev), _ = jax.lax.scan(substep_coarse, (phi_coarse, phi_coarse_prev), None, length=m_coarse)

        ghosts_fine = {
            "x_lo": upsample_face(phi_coarse[c_lo_ghost, c_lo:c_hi, c_lo:c_hi], F),
            "x_hi": upsample_face(phi_coarse[c_hi_ghost, c_lo:c_hi, c_lo:c_hi], F),
            "y_lo": upsample_face(phi_coarse[c_lo:c_hi, c_lo_ghost, c_lo:c_hi], F),
            "y_hi": upsample_face(phi_coarse[c_lo:c_hi, c_hi_ghost, c_lo:c_hi], F),
            "z_lo": upsample_face(phi_coarse[c_lo:c_hi, c_lo:c_hi, c_lo_ghost], F),
            "z_hi": upsample_face(phi_coarse[c_lo:c_hi, c_lo:c_hi, c_hi_ghost], F),
        }

        x_core_local = x_local - BUF * dx_fine
        mesh0_fine = jnp.zeros(shape_core_fine, dtype=dtype)
        delta_fine = scatter(mesh0_fine, x_core_local, RES_SUB_CORE ** 3, RES_SUB_CORE, boxsize_core,
                            dtype_num=64, worder=2, weight=core_mask.astype(dtype)[:, None])
        if n == 0 and verbose:
            print(f"    [debug step 0] core_mask.sum()={int(core_mask.sum())} (expect ~{RES_SUB_CORE**3}) "
                 f"n_part_local={n_part_local}  mean(delta_fine)={float(jnp.mean(delta_fine)):.4f} "
                 f"(expect ~1.0)  std(delta_fine)={float(jnp.std(delta_fine)):.4f}")
        delta_fine_frozen = delta_fine - 1.0   # round 3 fix -- see warm-start comment above

        def substep_fine(carry, _):
            phi_c, phi_prev_c = carry
            lphi = bwt.apply_laplacian_open_xyz(phi_c, dx_fine, ghosts_fine)
            num = (2.0 * phi_c - (1.0 - 0.5 * bwt.TAU * deta_fine) * phi_prev_c
                  + bwt.CS ** 2 * deta_fine ** 2 * (lphi - delta_fine_frozen))
            return (num / (1.0 + 0.5 * bwt.TAU * deta_fine), phi_c), None
        (phi_fine, phi_fine_prev), _ = jax.lax.scan(substep_fine, (phi_fine, phi_fine_prev), None, length=m_fine)

        if fine_passthrough_check:
            phi_coarse_core_slice = phi_coarse[c_lo:c_hi, c_lo:c_hi, c_lo:c_hi]
            diff = onp.asarray(phi_fine - phi_coarse_core_slice)
            rel = float(jnp.linalg.norm(diff) / jnp.linalg.norm(phi_coarse_core_slice))
            print(f"    [passthrough n={n}] |phi_fine - phi_coarse_core_slice| / |phi_coarse_core_slice| "
                 f"= {rel:.4e}   (phi_fine norm={float(jnp.linalg.norm(phi_fine)):.4f}, "
                 f"phi_coarse_core norm={float(jnp.linalg.norm(phi_coarse_core_slice)):.4f})")
            if n == bwt.N_P - 1:
                ax_ = onp.arange(RES_SUB_CORE)
                dist_ = onp.minimum(ax_, RES_SUB_CORE - 1 - ax_)
                dist3_ = onp.minimum(onp.minimum(
                    dist_[:, None, None] * onp.ones((1, RES_SUB_CORE, RES_SUB_CORE)),
                    dist_[None, :, None] * onp.ones((RES_SUB_CORE, 1, RES_SUB_CORE))),
                    dist_[None, None, :] * onp.ones((RES_SUB_CORE, RES_SUB_CORE, 1)))
                print(f"    [passthrough n={n}] per-shell (distance from fine mesh's OWN edge) phi residual:")
                for d in range(0, RES_SUB_CORE // 2):
                    m_ = dist3_ == d
                    if m_.sum() == 0:
                        continue
                    print(f"      dist={d:>2}  rms(diff)={onp.sqrt((diff[m_]**2).mean()):>10.4f}  "
                         f"rms(phi_coarse_core)={onp.sqrt((onp.asarray(phi_coarse_core_slice)[m_]**2).mean()):>10.4f}  "
                         f"n_cells={int(m_.sum())}")

        acc_coarse_grid = [-gradient(phi_coarse, dx_coarse, axis=ax) for ax in range(3)]
        A_coarse = jnp.stack([gather(acc_coarse_grid[ax], x_mid,
                                     n_part_tot=n_part_local, res=res_local_coarse, boxsize=boxsize_local,
                                     dtype_num=64, worder=2) for ax in range(3)], axis=-1)
        acc_fine_grid = [-gradient(phi_fine, dx_fine, axis=ax) for ax in range(3)]
        A_fine = jnp.stack([gather(acc_fine_grid[ax], x_core_local, n_part_tot=n_part_local, res=RES_SUB_CORE,
                                   boxsize=boxsize_core, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        use_fine = core_mask if not force_coarse_only else jnp.zeros_like(core_mask)
        A_mid = jnp.where(use_fine[:, None], A_fine, A_coarse)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return x


def k_resolved_report(delta_a, delta_b, boxsize, label):
    """Per CLAUDE.md's own non-negotiable rule: never accept a real-space scalar (rel_rms-like) as
    the basis for an architectural verdict -- always check k-resolved r(k)/P_ratio too. Small toy
    mesh here (RES_SUB_CORE=24) so few k-bins, but still the right check before trusting/rejecting
    rel_core_density_diff alone."""
    n = delta_a.shape[0]
    dk = 2 * onp.pi / boxsize
    kfreq = onp.fft.fftfreq(n, d=1.0 / n) * dk
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    fa = onp.fft.fftn(delta_a)
    fb = onp.fft.fftn(delta_b)
    pa = (fa * onp.conj(fa)).real
    pb = (fb * onp.conj(fb)).real
    cross = (fa * onp.conj(fb)).real
    kbins = onp.arange(1, n // 2 + 1) * dk
    print(f"[{label}] k-resolved: k        1-r(k)      P_ratio")
    for klo, khi in zip(kbins[:-1], kbins[1:]):
        mask = (kmag >= klo) & (kmag < khi)
        if mask.sum() == 0:
            continue
        Pa, Pb, Cx = pa[mask].mean(), pb[mask].mean(), cross[mask].mean()
        r = Cx / onp.sqrt(Pa * Pb + 1e-300)
        p_ratio = Pa / (Pb + 1e-300)
        print(f"    k={0.5*(klo+khi):.4f}  1-r(k)={1-r:.4e}  P_ratio={p_ratio:.4f}  n_modes={int(mask.sum())}")


def report(pos_mixed, label):
    pos_mixed = onp.asarray(pos_mixed.reshape(-1, 3))
    mesh0_mixed = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
    delta_mixed_full = onp.asarray(scatter(mesh0_mixed, jnp.asarray(pos_mixed),
                                           n_part_local, res_local, boxsize_local, dtype_num=64, worder=2))
    delta_mixed_core = delta_mixed_full[BUF:BUF + RES_SUB_CORE, BUF:BUF + RES_SUB_CORE, BUF:BUF + RES_SUB_CORE]
    k_resolved_report(delta_mixed_core, delta_ref_core, boxsize_core, label)

    resid = delta_mixed_core - delta_ref_core
    ax_ = onp.arange(RES_SUB_CORE)
    dist = onp.minimum(ax_, RES_SUB_CORE - 1 - ax_)
    dist3 = onp.minimum(onp.minimum(dist[:, None, None] * onp.ones((1, RES_SUB_CORE, RES_SUB_CORE)),
                                    dist[None, :, None] * onp.ones((RES_SUB_CORE, 1, RES_SUB_CORE))),
                        dist[None, None, :] * onp.ones((RES_SUB_CORE, RES_SUB_CORE, 1)))
    print(f"\n[{label}] per-shell (distance from core's OWN edge) residual profile:")
    for d in range(0, RES_SUB_CORE // 2):
        mask = dist3 == d
        if mask.sum() == 0:
            continue
        print(f"  dist={d:>2}  mean(resid)={resid[mask].mean():>9.4f}  rms(resid)={onp.sqrt((resid[mask]**2).mean()):>9.4f}  "
             f"n_cells={int(mask.sum())}")

    rel_pos = onp.linalg.norm(pos_mixed - pos_ref) / onp.linalg.norm(pos_ref)
    rel_core_density = (onp.linalg.norm(delta_mixed_core - delta_ref_core) /
                        onp.linalg.norm(delta_ref_core))
    print(f"[{label}] rel_pos_diff (all local particles) = {rel_pos:.4e}")
    print(f"[{label}] rel_core_density_diff (core region only) = {rel_core_density:.4e}")
    return rel_pos, rel_core_density


if __name__ == "__main__":
    print("\n=== Round 3 diagnostic: fine-mesh relaxation passthrough (exact trajectory, no feedback) ===")
    run_mixed(fine_passthrough_check=True, warm_start=True, verbose=True)

    print("\n=== Round 2 diagnostic: coarse-mesh-alone (fine mesh disabled), F=1, warm-started ===")
    x_coarse_only = run_mixed(force_coarse_only=True, warm_start=True, verbose=True)
    report(x_coarse_only, "coarse-only, warm-started")

    print("\n=== Full mixed scheme (fine+coarse), F=1, warm-started (round 1 fix applied) ===")
    x_mixed = run_mixed(force_coarse_only=False, warm_start=True, verbose=True)
    report(x_mixed, "mixed, warm-started")

    print("\n(for context: these are DIFFERENT architectures from the reference -- NOT expected to")
    print(" match to machine precision like a pure refactor; the question is whether the difference")
    print(" is SMALL/sane, not exact agreement)")
