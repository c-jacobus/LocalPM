"""Open-boundary + buffer + 2LPT-ghost BullFrog chunk-runner: the production entry point for
running one chunk of a larger volume -- forward-only or gradient-based alike, via the exact same
code path (`jax.grad(run_chunk)` differentiates the same function `run_chunk` itself computes
with) -- per explicit user instruction: "ultimately, we should be using the exact same
infrastructure for everything, forward and gradient alike. HMC inference is the entire purpose of
this project, everything else is validation."

Promoted from `investigations/chunked_core.py` (see RESULTS.md for the full validation account:
byte-for-byte regression match against the three independent, previously-drifted investigation
lineages this consolidates, at two resolutions; a periodic-limit momentum-conservation check;
and a real, multi-chunk 2 Gpc/h volume assembled from native Abacus ICs matching real ground
truth to r(k)=1.0018 in the science band). `investigations/chunked_core.py` now re-exports this
module's own `run_chunk` for backward compatibility with existing investigation scripts/CLI
harnesses, rather than keeping a second copy of the implementation.

Architecture, briefly: a chunk's own core+buffer particles evolve under real N-body dynamics on a
LOCAL mesh (`res_local`), with a genuinely OPEN (non-periodic) boundary
(`operators.apply_laplacian_open_xyz`) fed by 2LPT-predicted ghost values from a (possibly
coarser, "ghost-mesh-decoupled") mesh spanning a larger volume (`res_ghost`). A particle-inflow
BC (`shell_width`) resupplies the outermost shell of the LOCAL mesh from its own 2LPT prediction
every step, offsetting the real, unavoidable missing-particle/outflow problem an open chunk with
finite-extent dynamics otherwise develops. Momentum is NOT expected to be exactly conserved for a
real (non-periodic) chunk -- see `run_chunk`'s own docstring and
`investigations/verify_chunk_momentum_periodic_limit.py` for why, and for the periodic-limit
check that IS the meaningful validation here.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import numpy as onp
import jax
import jax.numpy as jnp

scatter, gather = _optional('discodj.core.scatter_and_gather', 'scatter', 'gather')

from . import driver, forcesplit, kernelsplit, hyperbolic
from .operators import gradient, apply_laplacian, apply_laplacian_open_xyz
from .paint_gather import gather_multi
# HYPPM_FUSED_GATHER=1 (DEFAULT since 2026-10-20, user; 0 = the three DISCO-DJ gathers): the force as ONE 3-channel gather_multi
# call (the TSC block gather for worder 3; GRAVITY_SPLIT_RESULTS "TSC kernels") -- equal at float64 roundoff. The TSC sampling
# chain 60026989 started on the old path; its successors 60026990-94 start on this one.
import os as _os
_FUSED_GATHER = _os.environ.get("HYPPM_FUSED_GATHER", "1") == "1"
from .paint_gather import scatter_multi_scan
# HYPPM_PG_SCATTER=1 (2026-10-20): the unweighted deposits (initial, per-step local, single-slab 2LPT ghost) through
# paint_gather.scatter_multi_scan -- a chunked lax.scan with a hand-written VJP -- instead of DISCO-DJ's scatter, which under
# jax.jit embeds its index lists as constants (REALISTIC_HALO_MODEL 7.21: ~60 GB of host RAM at 256^3) and killed the compile
# of a 512^3 + 32 open chunk on a 57 GB host. Same density contrast: DISCO-DJ's scatter is counts * res^3 / n_part - 1.
_PG_SCATTER = _os.environ.get("HYPPM_PG_SCATTER", "1") == "1"
_STEP_BARRIER = _os.environ.get("HYPPM_STEP_BARRIER", "1") == "1"      # 2026-10-20: see the step loop


def _lattice(res, dx, dtype, anchor):
    """the unperturbed particle lattice q = i dx (DISCO-DJ's `dj.q` order: ij meshgrid, nodes at 0), (res^3, 3), generated
    in-graph and ANCHORED to the caller's data so XLA cannot hoist it as a constant (q_local / q_ghost_flat = None)."""
    i = jnp.arange(res, dtype=dtype) * dx
    q = jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), -1).reshape(-1, 3)
    return q + anchor.astype(dtype)


def _deposit(mesh0, pos, n_part, res, boxsize, dtype_num, worder, chunk_size):
    """the density contrast of the unit-weight particles `pos` on the periodic `res^3` mesh, as DISCO-DJ's scatter returns it."""
    if not _PG_SCATTER:
        return scatter(mesh0, pos, n_part, res, boxsize, dtype_num=dtype_num, worder=worder, chunk_size=chunk_size)
    cnt = scatter_multi_scan(pos, jnp.ones((pos.shape[0], 1), mesh0.dtype), res, boxsize, chunk_size, worder)[0]
    return cnt * (res ** 3 / n_part) - 1.0                  # mesh0 is zeros at every call site

__all__ = ["fine_range_to_coarse_idx", "fine_single_to_coarse_idx", "chunked_ghost_density",
          "build_ghost_idx", "run_chunk"]


def fine_range_to_coarse_idx(lo_fine, hi_fine, ghost_factor, res_ghost):
    """Maps a FINE-grid global index range [lo_fine, hi_fine) (may be negative/>=res, periodic)
    onto the coarser ghost mesh's own index array of the SAME length, via nearest-cell
    (integer-divide) lookup. `ghost_factor=1` reduces exactly to a plain periodic-wrap lookup."""
    fine_idx = onp.arange(lo_fine, hi_fine)
    ghost_idx = (fine_idx // ghost_factor) % res_ghost
    return jnp.asarray(ghost_idx)


def fine_single_to_coarse_idx(fine_idx_wrapped, ghost_factor, res_ghost):
    return int(fine_idx_wrapped // ghost_factor) % res_ghost


def chunked_ghost_density(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid, res_super,
                          boxsize_super, n_chunks_ghost, dtype=jnp.float64, chunk_size=None):
    """Computes the ghost mesh's own 2LPT-predicted density in `n_chunks_ghost` slices, to avoid
    materializing the full (n_part_full, 3) position sum (`q + D*gp + E*gm`) in one shot before
    `scatter()`'s own `chunk_size` ever gets a chance to help. Accumulates via `scatter()`'s
    UNNORMALIZED (`weight=`) code path (verified additive/linear in weight to ~1e-15 relative,
    project history) -- one call per chunk, normalizing ONCE at the end.

    A plain Python `for` loop, deliberately NOT `jax.lax.scan`: the scan rewrite was tried and
    found to make FORWARD-pass memory measurably WORSE at production scale (an extra mesh-sized
    ping-pong buffer XLA could not donate away), despite being numerically identical and
    correctly reducing backward-pass residual retention in isolation -- see
    `investigations/verify_chunked_ghost_density_scan.py` and RESULTS.md for the full account.
    Do not re-attempt scan for this function without re-verifying the forward-pass memory cost at
    the target `res_super` first.
    """
    n_part_full = q_full_flat.shape[0]
    assert n_part_full % n_chunks_ghost == 0, \
        f"n_chunks_ghost={n_chunks_ghost} must evenly divide n_part_full={n_part_full}"
    chunk_n = n_part_full // n_chunks_ghost
    mesh_accum = jnp.zeros((res_super,) * 3, dtype=dtype)
    w = jnp.ones((chunk_n, 1), dtype=dtype)
    for c in range(n_chunks_ghost):
        sl = slice(c * chunk_n, (c + 1) * chunk_n)
        x_2lpt_chunk = (q_full_flat[sl]
                       + D_mid * gp_full_flat[sl] + E_mid * gm_full_flat[sl])
        mesh_accum = scatter(mesh_accum, x_2lpt_chunk, chunk_n, res_super, boxsize_super,
                             dtype_num=(32 if dtype == jnp.float32 else 64), worder=2,
                             weight=w, chunk_size=chunk_size)
    rhomean = n_part_full / res_super ** 3
    return mesh_accum / rhomean - 1.0


def build_ghost_idx(lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, ghost_factor, res_ghost):
    """The ghost gather indices for one chunk, as JAX arrays -- pass to `run_chunk(ghost_idx=)`.

    Computing these OUTSIDE the trace is what allows a single compiled `run_chunk` to serve every
    chunk of a tiling: the per-chunk bounds then arrive as data rather than as trace constants.
    See the `ghost_idx` branch in `run_chunk` for the compile-count arithmetic this saves.
    """
    res_ghost_fine = res_ghost * ghost_factor
    sc = lambda v: jnp.asarray(fine_single_to_coarse_idx(v % res_ghost_fine, ghost_factor,
                                                         res_ghost))
    return (fine_range_to_coarse_idx(lo_x, hi_x, ghost_factor, res_ghost),
            fine_range_to_coarse_idx(lo_y, hi_y, ghost_factor, res_ghost),
            fine_range_to_coarse_idx(lo_z, hi_z, ghost_factor, res_ghost),
            sc(lo_x - 1), sc(hi_x), sc(lo_y - 1), sc(hi_y), sc(lo_z - 1), sc(hi_z))


def cosmo_step_scalars(cosmo, a_ini, schedule):
    """The cosmology-dependent numbers `run_chunk` uses, as float64 numpy arrays (host side, OUTSIDE any trace), for
    `run_chunk(..., cosmo_scalars=)`: exactly the values the default path computes from `cosmo` and the pre-resolved
    `schedule` (a `bullfrog.BullFrogSchedule`), so passing them is bit-identical at the same cosmology."""
    f = lambda v: float(onp.asarray(v))
    A, Dl = list(schedule.all_a), list(schedule.all_D)
    n_p = schedule.n_steps
    D_mid = [0.5 * (Dl[n] + Dl[n + 1]) for n in range(n_p)]
    out = dict(alpha=list(schedule.alpha), beta=list(schedule.beta), dd1=list(schedule.ddrift1), dd2=list(schedule.ddrift2),
               D_mid=D_mid, E_mid=[f(forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, d))) for d in D_mid],
               deta=[float(d) for d in schedule.deta_n],    # raw: run_chunk applies m_substep_multiplier itself
               gscale=[f(forcesplit.growth_D(cosmo, A[n + 1]) / forcesplit.growth_D(cosmo, A[n])) for n in range(n_p)],
               D_new=[Dl[n + 1] for n in range(n_p)], E_new=[f(forcesplit.growth_E(cosmo, A[n + 1])) for n in range(n_p)],
               dEdD_new=[f(cosmo.get_interpolated_property(A[n + 1], "a", "D2plusda") / cosmo.Dplusda(A[n + 1]))
                         for n in range(n_p)],
               D_ini=f(forcesplit.growth_D(cosmo, a_ini)), E_ini=f(forcesplit.growth_E(cosmo, a_ini)),
               dEdD_ini=f(cosmo.get_interpolated_property(a_ini, "a", "D2plusda") / cosmo.Dplusda(a_ini)))
    return {k: onp.asarray(v, onp.float64) for k, v in out.items()}


def run_chunk(
    cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local,
    q_ghost_flat, gp_ghost_flat, gm_ghost_flat,
    res_local, boxsize_local, dx_local,
    res_ghost, boxsize_ghost, dx_ghost,
    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
    a_ini, a_end, n_p, cs=1.0,
    shell_width=10, chunk_size_local=None, chunk_size_ghost=None, n_chunks_ghost=1,
    apply_correction=True, warm_start_predictor="growth_scaled",
    warmstart_step0=1000, warmstart_per_step=0,
    apply_zero_mode_projection=True, m_substep_multiplier=1, m_extra_time_multiplier=1,
    use_checkpoint=True, return_last_force=False, correction_coeffs=None,
    schedule=None, return_momentum=False, ghost_idx=None, tau=None, substep_unroll=1,
    dtype_num=64, collect_history=False, collect_from=0, cosmo_scalars=None, worder=2,
):
    """One chunk's own full BullFrog dynamics: open boundary + buffer + particle-inflow BC,
    ghost source on a (possibly coarser) decoupled mesh, every step wrapped in `jax.checkpoint`
    when `use_checkpoint=True` (set `False` to reproduce the plain eager forward pass exactly,
    for regression verification). Defaults are this project's own current RECOMMENDED settings
    for new, accuracy-sensitive production work (`apply_correction=True`,
    `warm_start_predictor="growth_scaled"`), not "off" placeholders -- this is the canonical
    entry point, not a diagnostic scratch function.

    Ghost-mesh-decoupling and same-resolution ghosts are both supported by the same code path:
    pass `res_ghost=res_local, boxsize_ghost=boxsize_local, dx_ghost=dx_local` (`ghost_factor=1`)
    for a same-resolution ghost mesh -- `fine_range_to_coarse_idx` reduces exactly to a plain
    periodic-wrap index lookup in that case.

    `return_momentum=True` returns the final per-particle momentum `pi` as a 5th element instead
    of the force -- what a redshift-space galaxy catalogue needs, since positions alone carry no
    velocity. Default `False` preserves the plain 4-tuple return for every existing caller.

    `tau` overrides the field solver's damping (default `None`: critical damping at the ghost
    box's fundamental, exactly as before). `schedule` may carry a FIXED `m_n` with
    `deta_n` at the CFL bound -- i.e. a substep count NOT equal to `Delta_eta_n/deta`; the
    field is then a fixed-depth relaxation per step rather than a true-time integration.

    `return_last_force=True` additionally returns the last executed step's own per-particle
    `A_mid` as a 5th element -- a pure diagnostic hook (default `False` preserves the plain
    4-tuple return). NOTE: for a genuinely open (non-periodic) chunk, `A_mid`'s own mean is NOT
    expected to vanish (unlike `kernelsplit.assert_momentum_conserved`'s periodic-box criterion)
    -- it is the real, physical net tidal pull this chunk's own boundary imports from outside it.
    See `investigations/verify_chunk_momentum_periodic_limit.py` for the periodic-limit check
    that IS the meaningful validation of this architecture's own force computation.
    """
    ghost_factor = int(round(dx_ghost / dx_local))
    # `worder` (SAMPLING_RESULTS 9.13): the mass-assignment order of EVERY deposit and the force gather of this chunk --
    # 2 = CIC (default, bit-identical to before), 3 = TSC. Deposit and gather share it (momentum conservation needs the
    # matched pair). TSC is C^1 in the particle positions, so the forward's gradient has no CIC kinks.
    assert worder in (2, 3) and (worder == 2 or n_chunks_ghost == 1), "worder 3 needs n_chunks_ghost == 1"
    assert abs(ghost_factor * dx_local - dx_ghost) < 1e-6, \
        f"dx_ghost={dx_ghost} must be an exact integer multiple of dx_local={dx_local}"

    k_f_ghost = 2 * onp.pi / boxsize_ghost
    # `tau=None` (default) is byte-for-byte the previous behaviour: critical damping at the
    # GHOST box's own fundamental. An explicit `tau` lets a caller damp at a different scale
    # (e.g. the local mesh's own lowest Dirichlet mode, `investigations/
    # option_a_tau_truncation.py`) without touching this default.
    tau = float(hyperbolic.critical_damping(cs, k_f_ghost)) if tau is None else float(tau)

    if apply_correction:
        # `refit_composite_ratio` builds its least-squares design with `jnp` and then calls
        # `onp.asarray` on it, so it CANNOT run inside a `jax.jit` trace -- every jnp op under an
        # active trace yields a tracer even on concrete inputs. That makes `apply_correction=True`
        # unusable for any jitted caller (e.g. field-level inference, where the whole chunk
        # forward is traced), which is a real latent limitation of this entry point, not a
        # property of the correction. `correction_coeffs` lets such a caller resolve the fit ONCE
        # outside the trace and hand the three Python floats in. Passing `None` (the default) is
        # byte-for-byte the previous behaviour.
        if correction_coeffs is None:
            c0, c1, c2 = kernelsplit.refit_composite_ratio(res_local, boxsize_local)
            c0, c1, c2 = float(c0), float(c1), float(c2)
        else:
            c0, c1, c2 = (float(v) for v in correction_coeffs)
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    # `dtype_num=32` runs the whole chunk in single precision. This was hardcoded to float64, so
    # a caller passing float32 inputs silently got a float64 result (measured: the substep
    # recursion is bandwidth-bound and 2.2x faster at float32, so that hardcoding was costing a
    # real factor). Default 64 keeps every existing caller bit-identical.
    dtype = jnp.float32 if int(dtype_num) == 32 else jnp.float64
    dn = int(dtype_num)
    # Cosmology-table scalars (`growth_D`, `growth_E`) come back as float64 JAX arrays, which are
    # STRONGLY typed and promote anything they multiply -- that is what silently turned a float32
    # chunk back into float64 one step in. `_c` coerces them, and is deliberately the identity at
    # float64 so the default path keeps weak Python floats and stays bit-identical.
    _c = (lambda v: jnp.asarray(v, dtype=dtype)) if dn == 32 else (lambda v: v)
    n_part_local = grad_phi_ini_local.shape[0]                     # q_local may be None (the lattice, generated)
    n_part_ghost_full = gp_ghost_flat.shape[0]
    _ql = (lambda a: q_local) if q_local is not None else (lambda a: _lattice(res_local, dx_local, dtype, a))
    _qg = (lambda a: q_ghost_flat) if q_ghost_flat is not None else (lambda a: _lattice(res_ghost, dx_ghost, dtype, a))
    assert q_ghost_flat is not None or n_chunks_ghost == 1, "q_ghost_flat=None needs n_chunks_ghost == 1"

    # `schedule` may be a pre-resolved `hyppm.bullfrog.BullFrogSchedule`. That is the ONLY way
    # this function can be `jax.jit`-traced: `driver.bullfrog_schedule` calls `onp.asarray` on a
    # `jnp` result and `driver.conformal_time_increments`' output is passed to `int()`, both of
    # which are fine under `jax.grad` (which traces only the differentiated arguments, leaving
    # these concrete) and both of which raise under an active `jit` trace, where every `jnp` op
    # yields a tracer. Resolving outside the trace and passing the result in removes that, which
    # is what makes `pmap` available to a chunk loop built on this function. `None` resolves
    # internally exactly as before.
    if schedule is None:
        schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_p, dtype_num=64)
        _d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
        _sched_alpha = [float(v) for v in schedule["alpha"]]
        _sched_beta = [float(v) for v in schedule["beta"]]
        _sched_dd1 = [float(v) for v in schedule["ddrift1"]]
        _sched_dd2 = [float(v) for v in schedule["ddrift2"]]
        _all_D = [float(v) for v in schedule["all_D"]]
        _all_a = [float(v) for v in schedule["all_a"]]
        _deta_max = float(hyperbolic.max_stable_deta(dx_local, cs, safety=0.9))
        _m_n = [max(int(onp.round(d / _deta_max)), 4) for d in _d_etas]
        _deta_n = [(float(d) / m if dn == 32 else d / m) for d, m in zip(_d_etas, _m_n)]
    else:
        _sched_alpha, _sched_beta = list(schedule.alpha), list(schedule.beta)
        _sched_dd1, _sched_dd2 = list(schedule.ddrift1), list(schedule.ddrift2)
        _all_D, _all_a = list(schedule.all_D), list(schedule.all_a)
        _d_etas = onp.asarray([m * d for m, d in zip(schedule.m_n, schedule.deta_n)])
        _m_n = list(schedule.m_n)
        _deta_n = ([float(v) for v in schedule.deta_n] if dn == 32 else list(schedule.deta_n))
    # `cosmo_scalars` (REALISTIC_HALO_MODEL.md 7.27; default None = every value below comes from `cosmo` and the
    # schedule, unchanged): a dict of the cosmology-dependent numbers as ARRAYS (`cosmo_step_scalars` builds it), so
    # the cosmology is DATA to a traced caller -- a new Omega_m changes values, not the compiled program. The
    # substep counts m_n stay static (shapes); everything else that depends on the cosmology is in the table.
    CSC = cosmo_scalars
    if CSC is not None:
        x0 = _ql(0.0 * grad_phi_ini_local[0, 0]) + forcesplit.psi_2lpt(CSC["D_ini"], CSC["E_ini"], grad_phi_ini_local, grad_inv_mu2_local)
        pi0 = grad_phi_ini_local + CSC["dEdD_ini"] * grad_inv_mu2_local
    else:
        x0, pi0 = driver.initial_state(cosmo, _ql(0.0 * grad_phi_ini_local[0, 0]), grad_phi_ini_local, grad_inv_mu2_local, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    shape_local = (res_local,) * 3
    kernel_local = driver.precompute_poisson_kernel(shape_local, boxsize_local, dtype_num=dn)
    kernel_ghost = driver.precompute_poisson_kernel((res_ghost,) * 3, boxsize_ghost, dtype_num=dn)
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = _deposit(mesh0_local, x0, n_part_local, res_local, boxsize_local, dn, worder, chunk_size_local)
    phi0 = driver.fft_poisson_solve_precomputed(delta0, kernel_local).astype(dtype)
    phi_prev0 = phi0

    if ghost_idx is not None:
        # Supplied by the caller, so `lo_*`/`hi_*` never reach the trace as Python constants.
        # THIS IS WHAT LETS ONE COMPILED FUNCTION SERVE EVERY CHUNK. The bounds enter this
        # function ONLY here, and only to build gather indices -- they are data, not shapes. When
        # they are baked in as statics, N chunks that are geometrically identical (same
        # `res_local`, same everything) still produce N separate XLA traces purely because their
        # origins differ, multiplying every compile by the chunk count. In the continuous-`s`
        # anneal that was 12 stops x 8 chunks x 2 (forward + gradient) = 192 compiles where 24
        # suffice. Pass `build_ghost_idx(...)`'s output to collapse them.
        (idx_x, idx_y, idx_z, idx_x_lo, idx_x_hi,
         idx_y_lo, idx_y_hi, idx_z_lo, idx_z_hi) = ghost_idx
    else:
        idx_x = fine_range_to_coarse_idx(lo_x, hi_x, ghost_factor, res_ghost)
        idx_y = fine_range_to_coarse_idx(lo_y, hi_y, ghost_factor, res_ghost)
        idx_z = fine_range_to_coarse_idx(lo_z, hi_z, ghost_factor, res_ghost)
        res_ghost_fine = res_ghost * ghost_factor
        idx_x_lo = fine_single_to_coarse_idx((lo_x - 1) % res_ghost_fine, ghost_factor, res_ghost)
        idx_x_hi = fine_single_to_coarse_idx(hi_x % res_ghost_fine, ghost_factor, res_ghost)
        idx_y_lo = fine_single_to_coarse_idx((lo_y - 1) % res_ghost_fine, ghost_factor, res_ghost)
        idx_y_hi = fine_single_to_coarse_idx(hi_y % res_ghost_fine, ghost_factor, res_ghost)
        idx_z_lo = fine_single_to_coarse_idx((lo_z - 1) % res_ghost_fine, ghost_factor, res_ghost)
        idx_z_hi = fine_single_to_coarse_idx(hi_z % res_ghost_fine, ghost_factor, res_ghost)

    if shell_width > 0:
        shell_lo = shell_width * dx_local
        shell_hi = (res_local - shell_width) * dx_local
        _q0 = _ql(0.0 * grad_phi_ini_local[0, 0])
        in_shell = jnp.any((_q0 < shell_lo) | (_q0 >= shell_hi), axis=-1)
        del _q0
    else:
        in_shell = None

    def make_step(n):
        alpha_n, beta_n = _sched_alpha[n], _sched_beta[n]
        ddrift1_n, ddrift2_n = _sched_dd1[n], _sched_dd2[n]
        if CSC is not None:
            alpha_n, beta_n = CSC["alpha"][n].astype(dtype), CSC["beta"][n].astype(dtype)
            ddrift1_n, ddrift2_n = CSC["dd1"][n].astype(dtype), CSC["dd2"][n].astype(dtype)
        D_mid = 0.5 * (_all_D[n] + _all_D[n + 1])
        # `growth_E` returns a float64 JAX scalar from the cosmology tables. Left as-is it
        # PROMOTES every product it enters (the 2LPT ghost displacement, the local one), so a
        # float32 chunk ends up scattering float64 positions onto a float32 mesh -- which is
        # where `dtype_num=32` first fails. Cast both growth factors to the working precision.
        if CSC is not None:
            E_mid, D_mid = CSC["E_mid"][n].astype(dtype), CSC["D_mid"][n].astype(dtype)
        else:
            E_mid = _c(forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid)))
            D_mid = _c(D_mid)
        m_n_val, deta_n_val = _m_n[n], _deta_n[n]
        if CSC is not None:
            deta_n_val = CSC["deta"][n].astype(dtype)
        # m_substep_multiplier: holds elapsed time m_n_val*deta_n_val FIXED while refining the
        # discretization (tests numerical convergence at fixed duration). m_extra_time_multiplier:
        # scales m_n_val alone, genuinely extending relaxation time (tests whether the field would
        # relax further given more of it). Both default to 1 (exact no-op).
        m_n_val = m_n_val * m_substep_multiplier
        deta_n_val = deta_n_val / m_substep_multiplier
        m_n_val = m_n_val * m_extra_time_multiplier
        extra = warmstart_step0 if n == 0 else warmstart_per_step

        def step(x, pi, phi, phi_prev, gp_flat, gm_flat, gpl, gml):
            if _STEP_BARRIER:
                # the ghost 2LPT deposit and its Poisson solve depend only on (gp_flat, gm_flat) and this step's growth
                # factors, NOT on the evolving particles, so XLA computed all 12 steps' ghost positions (n_ghost x 3 each),
                # deposits and FFT solves up front and kept them (the forward's 46 GiB, ~100 GB of the backward at a 576^3
                # chunk). One barrier over ALL the step's inputs ties every computation of the step to the previous step.
                x, pi, phi, phi_prev, gp_flat, gm_flat, gpl, gml = jax.lax.optimization_barrier(
                    (x, pi, phi, phi_prev, gp_flat, gm_flat, gpl, gml))
            phi_l, phi_prev_l = phi, phi_prev
            if warm_start_predictor == "growth_scaled":
                a_n, a_prev = _all_a[n + 1], _all_a[n]
                gscale = (CSC["gscale"][n].astype(dtype) if CSC is not None else
                          _c(forcesplit.growth_D(cosmo, a_n) / forcesplit.growth_D(cosmo, a_prev)))
                phi_l = phi_l * gscale
                phi_prev_l = phi_prev_l * gscale
            elif warm_start_predictor is not None:
                raise ValueError(f"unknown warm_start_predictor: {warm_start_predictor!r}")

            x_mid = x + ddrift1_n * pi
            mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
            delta_actual = _deposit(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local, dn, worder,
                                    chunk_size_local)

            if n_chunks_ghost > 1:
                # Nested jax.checkpoint around JUST this sub-computation: recompute instead of
                # retain, specifically for backward -- see chunked_ghost_density's own docstring
                # and RESULTS.md for the full memory-wall account this addresses (and its limits).
                def _ghost_density_fn(q_, gp_, gm_, D_, E_):
                    return chunked_ghost_density(q_, gp_, gm_, D_, E_, res_ghost, boxsize_ghost,
                                                 n_chunks_ghost, dtype=dtype,
                                                 chunk_size=chunk_size_ghost)
                delta_2lpt_ghost = jax.checkpoint(_ghost_density_fn)(q_ghost_flat, gp_flat,
                                                                     gm_flat, D_mid, E_mid)
            else:
                x_2lpt_ghost_full = _qg(0.0 * gp_flat[0, 0]) + forcesplit.psi_2lpt(D_mid, E_mid, gp_flat, gm_flat)
                mesh0_ghost = jnp.zeros((res_ghost,) * 3, dtype=dtype)
                delta_2lpt_ghost = _deposit(mesh0_ghost, x_2lpt_ghost_full, n_part_ghost_full, res_ghost,
                                            boxsize_ghost, dn, worder, chunk_size_ghost)
            phi_for_ghosts = driver.fft_poisson_solve_precomputed(delta_2lpt_ghost, kernel_ghost)
            ghosts = {
                "x_lo": phi_for_ghosts[idx_x_lo][idx_y][:, idx_z],
                "x_hi": phi_for_ghosts[idx_x_hi][idx_y][:, idx_z],
                "y_lo": phi_for_ghosts[idx_x][:, idx_y_lo][:, idx_z],
                "y_hi": phi_for_ghosts[idx_x][:, idx_y_hi][:, idx_z],
                "z_lo": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_z_lo],
                "z_hi": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_z_hi],
            }

            delta_res_frozen = (delta_actual - jnp.mean(delta_actual)) if apply_zero_mode_projection \
                else delta_actual

            def substep_body(carry, _):
                phi_c, phi_prev_c = carry
                lphi = apply_laplacian_open_xyz(phi_c, dx_local, ghosts)
                num = (2.0 * phi_c - (1.0 - 0.5 * tau * deta_n_val) * phi_prev_c
                      + cs ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
                phi_next = num / (1.0 + 0.5 * tau * deta_n_val)
                return (phi_next, phi_c), None

            # `substep_unroll` > 1 trades compile time and live buffers for fewer scan-iteration
            # boundaries. The monolithic `driver.field_subcycle` takes `unroll=8` by default for
            # this reason; this loop had no unroll at all. It is a pure scheduling change -- the
            # recursion is identical -- so the default stays 1 (bit-identical to every existing
            # caller) and a caller opts in.
            phi_ws, phi_prev_ws = phi_l, phi_prev_l
            _ur = {} if substep_unroll == 1 else {"unroll": substep_unroll}
            if extra > 0:
                (phi_ws, phi_prev_ws), _ = jax.lax.scan(substep_body, (phi_l, phi_prev_l), None,
                                                        length=extra, **_ur)
            (phi_c, phi_prev_c), _ = jax.lax.scan(substep_body, (phi_ws, phi_prev_ws), None,
                                                  length=m_n_val, **_ur)

            if apply_correction:
                Ls = apply_laplacian(delta_res_frozen, dx_local)
                phi_corrected = c0 * phi_c + c1 * delta_res_frozen + c2 * Ls
            else:
                phi_corrected = phi_c
            acc_grid = [-gradient(phi_corrected, dx_local, axis=ax) for ax in range(3)]
            if _FUSED_GATHER:
                # one 3-channel gather (paint_gather.gather_multi: the TSC block kernel for worder 3) instead of three
                # one-channel DISCO-DJ gathers; equal to them at float64 roundoff (values 5e-15, gradients <= 7e-12)
                A_mid = gather_multi(jnp.stack(acc_grid), x_mid, res_local, boxsize_local, chunk_size_local, worder)
            else:
                A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                          boxsize=boxsize_local, dtype_num=dn, worder=worder,
                                          chunk_size=chunk_size_local)
                                  for ax in range(3)], axis=-1)

            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1

            if in_shell is not None:
                if CSC is not None:
                    D_new, E_new = CSC["D_new"][n].astype(dtype), CSC["E_new"][n].astype(dtype)
                    dEdD_new = CSC["dEdD_new"][n].astype(dtype)
                else:
                    D_new = _all_D[n + 1]
                    a_new = _all_a[n + 1]
                    E_new = _c(forcesplit.growth_E(cosmo, a_new))
                    dEdD_new = _c(cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                                  / cosmo.Dplusda(a_new))
                    D_new = _c(D_new)
                x_2lpt_local_new = (_ql(0.0 * gpl[0, 0])
                                   + forcesplit.psi_2lpt(D_new, E_new, gpl, gml))
                pi_2lpt_local_new = gpl + dEdD_new * gml
                x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
                pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)

            # the differentiated 2LPT inputs PASS THROUGH (2026-10-20): each step's VJP then adds its contribution to a
            # running cotangent instead of XLA deferring 12 steps' (n, 3) contributions to one add at the end (~60 GB at
            # a 576^3 chunk: the run_chunk backward's peak)
            return x1, pi1, phi_c, phi_prev_c, A_mid, gp_flat, gm_flat, gpl, gml
        return jax.checkpoint(step) if use_checkpoint else step

    x, pi, phi, phi_prev = x0, pi0, phi0, phi_prev0
    A_mid_last = None
    # `collect_history=True` keeps every step boundary's (x, pi). A LIGHTCONE needs it: each
    # particle is observed at the epoch its own comoving distance crosses the shrinking shell, so
    # the final state alone is not the observable. Stacking (n_p+1, N, 3) rather than re-running
    # the chunk once per output epoch, which would cost a multiple of the whole solve.
    # `collect_from` keeps only the LATE boundaries. For a lightcone in a box much smaller than
    # the horizon, the shell radius only enters the box in the last few steps, so retaining the
    # early snapshots is pure memory cost -- they can never be selected.
    hist_x = [x] if (collect_history and collect_from <= 0) else ([] if collect_history else None)
    hist_pi = [pi] if (collect_history and collect_from <= 0) else ([] if collect_history else None)
    gpg, gmg, gpl, gml = gp_ghost_flat, gm_ghost_flat, grad_phi_ini_local, grad_inv_mu2_local
    # HYPPM_CKPT_SEG: auto (default) = segments of 3 steps for local chunks of 384^3 and up (a 512^3 + 24 / 32 chunk needs it to
    # fit one 80 GB A100: 58 GiB vs ~93), none below (it costs +13.5% forward + gradient at 192^3, where memory is not tight);
    # an integer forces (0 / 1 = off)
    _sg = _os.environ.get("HYPPM_CKPT_SEG", "auto")
    seg = ((3 if res_local >= 384 else 0) if _sg == "auto" else int(_sg)) if (use_checkpoint and not collect_history) else 0
    if seg > 1:
        # HYPPM_CKPT_SEG=k (2026-10-20): checkpoint SEGMENTS of k steps around the per-step checkpoints, so the backward
        # stores only the segment boundaries' state and recomputes one segment at a time (one extra forward)
        def make_seg(n0, n1):
            fns = [make_step(n) for n in range(n0, n1)]

            def run_seg(c):
                for f_ in fns:
                    c = f_(*c[:4], *c[5:])
                return c
            return jax.checkpoint(run_seg)
        c = (x, pi, phi, phi_prev, None, gpg, gmg, gpl, gml)
        for n0 in range(0, n_p, seg):
            c = make_seg(n0, min(n0 + seg, n_p))(c)
        x, pi, phi, phi_prev, A_mid_last = c[:5]
    else:
        for n in range(n_p):
            step_fn = make_step(n)
            x, pi, phi, phi_prev, A_mid_last, gpg, gmg, gpl, gml = step_fn(x, pi, phi, phi_prev, gpg, gmg, gpl, gml)
            if collect_history and (n + 1) >= collect_from:
                hist_x.append(x)
                hist_pi.append(pi)

    if collect_history:
        return (jnp.stack([h.reshape(-1, 3) for h in hist_x]),
                jnp.stack([h.reshape(-1, 3) for h in hist_pi]),
                n_part_local, boxsize_local, res_local)

    if return_momentum:
        # Additive diagnostic hook, like `return_last_force`. Needed because a redshift-space
        # galaxy catalogue requires each tracer's own line-of-sight VELOCITY, and positions alone
        # cannot supply it. NOTE the time variable: BullFrog integrates in the growth factor `D`,
        # so `pi = dx/dD`, NOT a velocity -- the redshift-space displacement is `f(a) D(a) pi`
        # (see `investigations/chunk_infer_galaxy_render.rsd_factor`, which derives this and
        # validates it against Kaiser).
        return x.reshape(-1, 3), n_part_local, boxsize_local, res_local, pi.reshape(-1, 3)
    if return_last_force:
        return x.reshape(-1, 3), n_part_local, boxsize_local, res_local, A_mid_last
    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local
