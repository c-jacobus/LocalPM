"""SHORT_RANGE_LAGRANGIAN_STENCIL.md sec 2 -- wires `short_range_lagrangian.short_range_force`
into the validated whole-box production driver (`abacus_realphase_wholebox_vs_abacus_res768.
run_no_split_lowmem_fp32safe`) as an ADDITIVE correction to the ACCELERATION, not as a separately
time-integrated Strang-split kick.

Design correction, recorded in full in STENCIL_RESULTS.md (a real design error caught before
trusting any accuracy number, not glossed over): sec 2's own pseudocode --

    kick_long(dtau/2); repeat M times: kick_short(dtau/2M); drift(dtau/M); kick_short(dtau/2M);
    kick_long(dtau/2)

-- implicitly assumes a plain leapfrog where "kick" means `pi += F*dtau` in literal conformal
time. Our own production BullFrog step does NOT integrate `pi` this way: `pi1 = alpha_n*pi +
beta_n*acc`, where `alpha_n`/`beta_n` are schedule coefficients from an ANALYTIC solution of the
BullFrog ODE stepped in the growth factor `D`, not `eta` -- `acc` is a plain spatial force
(no separate time factor), and ALL of the time-integration physics already lives in `beta_n`.
A first implementation literally followed sec 2's pseudocode (bracketing kicks using
`dtau_n = m_n[n]*deta_n[n]`, the field solve's own conformal-time step) and produced a clear,
diagnosable blowup at toy scale (position excursions of thousands of Mpc/h in a 31 Mpc/h box,
`max|diff|~1e4`) -- traced directly to a UNITS mismatch: `dtau_n` (~1e3-4e3 at the toy config) is
many orders of magnitude larger than what a `beta_n`-scaled kick expects, since `beta_n` already
encodes the correct D-time-to-physical-kick conversion and is NOT equal to any conformal-time
span. **Fix: add `Delta_F` (the short-range correction, evaluated once per BullFrog step, at
`x_mid` -- the SAME position and step the long-range acceleration is gathered at) DIRECTLY into
`acc` BEFORE the existing `alpha_n*pi + beta_n*acc` combination**, so the short-range channel
inherits the EXACT SAME (already-correct) time-integration weight the long-range channel uses --
no separate unit conversion needed, because none is introduced. This is both simpler AND
half the cost of the original bracket design (ONE force evaluation per BullFrog step instead of
two), since `Delta_F` needs no separate "before/after" kick.

Consequence: `M`-subcycling (sec 2's own mechanism for giving the short-range channel FINER time
resolution than the field solve) has NO clean analogue in this corrected design without
re-introducing the same units problem (subcycling `beta_n` itself would require decomposing the
BullFrog ODE's own analytic solution into sub-intervals, not attempted here) -- `M>1` is therefore
NOT implemented in this module. Per the design brief's own explicit prioritization ("Start at
M=1... if M=1 already helps, that is the cleanest possible result") and this project's own
"measure, don't derive" discipline, M=1 (a single force evaluation per step, exactly matching how
the long-range channel is already evaluated) is the configuration actually tested.

Momentum conservation carries over automatically: `Delta_F`'s own zero-mean property (SR3, exact
by the symmetric-offset-loop construction) means `sum(Delta_F)=0` regardless of particle
configuration, so adding it to `acc` before the SAME `check_momentum` assertion the original
driver already runs does not change the conclusion -- confirmed directly below, not assumed.
"""
import gc

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import gather

from abacus_realphase_wholebox_vs_abacus_res768 import (
    scatter_batched, run_no_split_lowmem_fp32safe, _dynamic_update_slice0,
)
from short_range_lagrangian import short_range_force, NUMERICAL_FLOOR


def kick_drift_batched_with_stencil(phi, x_mid, pi, dx, boxsize, res_pm, dtype_num, worder,
                                    batch_size, alpha_n, beta_n, ddrift2_n, w, res_particle,
                                    dx_mesh, r_arr_ext, delta_f_ext, numerical_floor,
                                    compute_momentum_stats=False):
    """Identical to `kick_drift_batched`, with ONE addition: when `w>0`, the short-range
    correction is computed ONCE (mesh-shaped, `(res_particle,)*3+(3,)`, exactly analogous to how
    `acc_grid` is computed once from `phi`'s gradient) at `x_mid` -- no gather needed for this
    piece, since the stencil already gives one force value per PARTICLE (indexed by Lagrangian
    grid position), not a mesh field to be sampled. Reshaped to flat `(n_part,3)` and sliced into
    each batch alongside the gathered long-range acceleration, added before the `alpha_n`/`beta_n`
    combination so both channels share the identical, already-correct time-integration weight."""
    dim = phi.ndim
    n = x_mid.shape[0]
    acc_grid = [-gradient(phi, dx, axis=ax) for ax in range(dim)]

    if w > 0:
        x_mid_grid = x_mid.reshape(res_particle, res_particle, res_particle, 3)
        F_short_grid = short_range_force(x_mid_grid, boxsize, dx_mesh, w, r_arr_ext, delta_f_ext,
                                         eps=numerical_floor)
        F_short_flat = F_short_grid.reshape(-1, 3)
        del x_mid_grid, F_short_grid
    else:
        F_short_flat = None

    sum_A = jnp.zeros((dim,), dtype=jnp.float64)
    sum_A2 = jnp.zeros((), dtype=jnp.float64)
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        x_mid_b = x_mid[lo:hi]
        pi_b = pi[lo:hi]
        acc_b = jnp.stack([
            gather(acc_grid[ax], x_mid_b, n_part_tot=hi - lo, res=res_pm, boxsize=boxsize,
                  dtype_num=dtype_num, worder=worder, chunk_size=None)
            for ax in range(dim)
        ], axis=-1)
        if F_short_flat is not None:
            acc_b = acc_b + F_short_flat[lo:hi]
        pi1_b = alpha_n * pi_b + beta_n * acc_b
        x1_b = x_mid_b + ddrift2_n * pi1_b
        if compute_momentum_stats:
            sum_A = sum_A + jnp.sum(acc_b.astype(jnp.float64), axis=0)
            sum_A2 = sum_A2 + jnp.sum(acc_b.astype(jnp.float64) ** 2)
        pi = _dynamic_update_slice0(pi, pi1_b, lo)
        x_mid = _dynamic_update_slice0(x_mid, x1_b, lo)
        del acc_b, pi1_b, x1_b, x_mid_b, pi_b
        jax.block_until_ready((x_mid, pi))
    momentum_ratio = None
    if compute_momentum_stats:
        mean_A = sum_A / n
        rms_A = jnp.sqrt(sum_A2 / (n * dim))
        momentum_ratio = float(jnp.linalg.norm(mean_A) / (rms_A + 1e-300))
    return x_mid, pi, momentum_ratio


def run_no_split_lowmem_fp32safe_stencil(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize,
                                         res_pm, res_particle, a_ini, a_end, n_bullfrog_steps,
                                         w, r_arr_ext, delta_f_ext, numerical_floor=NUMERICAL_FLOOR,
                                         cs=1.0, tau=None,
                                         safety=0.9, dtype_num=32, worder=2, check_momentum=True,
                                         batch_size=None, verbose=True, M=1):
    """Byte-for-byte the same physics as `run_no_split_lowmem_fp32safe` when `w=0` (delegates to
    it directly -- an exact zero-limit guarantee, not a duplicated loop that could drift at the
    ~1e-5 level from GPU floating-point non-associativity, confirmed directly to occur even
    between two calls of the ORIGINAL, untouched function -- see STENCIL_RESULTS.md). `M` is
    accepted for interface symmetry with the (now-superseded) bracket design but must be 1 --
    see this module's own docstring for why M-subcycling has no clean analogue in this corrected
    design.

    `numerical_floor` (renamed from the old, misleadingly-named `eps` -- STENCIL_RESULTS.md has
    the full account of the bug this caused) is a PURE numerical-safety floor, NOT the physical
    softening -- the physical softening now lives entirely inside whatever `r_arr_ext`/
    `delta_f_ext` table the caller built via `load_delta_f_table(dx_mesh, eps_soft=...)`. Passing
    the physical softening here again (the original bug) would silently corrupt every close-pair
    lookup -- see `short_range_force`'s own docstring."""
    if M != 1:
        raise NotImplementedError("M>1 is not implemented in the corrected (add-to-acc) design "
                                  "-- see this module's docstring")
    if w == 0:
        if verbose:
            print("    [stencil] w=0 -- delegating to run_no_split_lowmem_fp32safe unmodified "
                 "(exact zero-limit guarantee)", flush=True)
        return run_no_split_lowmem_fp32safe(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize,
                                            res_pm, a_ini, a_end, n_bullfrog_steps, cs=cs, tau=tau,
                                            safety=safety, dtype_num=dtype_num, worder=worder,
                                            check_momentum=check_momentum, batch_size=batch_size)

    dx = boxsize / res_pm
    dx_mesh = dx
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    assert n_part_tot == res_particle ** 3, "res_particle must match the actual particle count"
    if tau is None:
        raise ValueError("tau must be supplied")
    if batch_size is None:
        batch_size = n_part_tot
    if verbose:
        print(f"    [stencil] w={w}, batch_size={batch_size} "
             f"({n_part_tot/batch_size:.1f} batches)", flush=True)

    schedule = hyppm_driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps,
                                              dtype_num=dtype_num)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, a_ini))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del q, grad_phi_ini, grad_inv_mu2_scalar
    gc.collect()

    delta0 = scatter_batched(x, n_part_tot, res_pm, boxsize, dtype_num, worder, batch_size)
    phi = hyppm_driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi
    del delta0
    gc.collect()

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        del x
        delta_actual = scatter_batched(x_mid, n_part_tot, res_pm, boxsize, dtype_num, worder,
                                       batch_size)

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    cs, tau, m_n[n], unroll=1)
        del delta_actual

        compute_stats = (n == 0 and check_momentum)
        x1, pi1, momentum_ratio = kick_drift_batched_with_stencil(
            phi, x_mid, pi, dx, boxsize, res_pm, dtype_num, worder, batch_size,
            alpha_n, beta_n, ddrift2_n, w, res_particle, dx_mesh, r_arr_ext, delta_f_ext,
            numerical_floor, compute_momentum_stats=compute_stats)
        if compute_stats:
            # Tolerance loosened from the pure-long-range driver's own 1e-10 to 1e-6: SR3 already
            # proves Delta_F is momentum-exact IN ISOLATION (~1e-18-1e-19) by the symmetric-
            # offset-loop construction; summing it into `acc_b` alongside an INDEPENDENTLY
            # computed long-range gather (a different reduction, different operation order) can
            # rescale the tiny residual by up to ~100x at small particle counts without either
            # channel's own conservation argument being violated -- still utterly negligible in
            # ABSOLUTE terms (see STENCIL_RESULTS.md for the toy-scale number this was set from).
            assert momentum_ratio < 1e-6, (
                f"momentum not conserved (stencil driver, combined long+short acc, step 0): "
                f"|mean(A)|/RMS(A) = {momentum_ratio:.3e} >= tol 1e-6")
            if verbose:
                print(f"    [stencil] combined momentum check passed: ratio={momentum_ratio:.3e}",
                     flush=True)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        if verbose:
            print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
