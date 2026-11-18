"""BullFrog outer loop with a subcycled hyperbolic residual field solve (DESIGN.md sec 4, 5).

The outer loop over BullFrog steps is a plain Python loop: there are only
O(10) steps, and each needs a different (but statically known at trace time)
number of field substeps, so the outer loop cannot itself be a single
jax.lax.scan. The inner loop over m_n field substeps IS a jax.lax.scan, per
DESIGN.md sec 4.

Every function here that takes a `cosmo` argument requires
`cosmo.compute_timetables(...)` (equivalently DiscoDJ's `with_timetables()`)
to have already been called -- growth/time lookups raise KeyError otherwise.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import numpy as onp
import jax
import jax.numpy as jnp

DKDPiIntegrator = _optional('discodj.nbody.steppers.dkd_pi_integrator', 'DKDPiIntegrator')
inv_laplace_kernel = _optional('discodj.core.kernels', 'inv_laplace_kernel')
get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')
scatter = _optional('discodj.core.scatter_and_gather', 'scatter')

from . import hyperbolic
from .forcesplit import growth_D, growth_E, a_of_D, psi_2lpt, total_acceleration, residual_density
from .operators import apply_laplacian

__all__ = [
    "HUBBLE_DISTANCE", "bullfrog_schedule", "bullfrog_schedule_segments", "conformal_time_increments", "subcycle_counts",
    "initial_state", "fft_poisson_solve", "field_subcycle",
    "bullfrog_kick_forward", "bullfrog_kick_inverse", "run", "run_kernelsplit",
    "run_kernelsplit_screened", "run_kernelsplit_matched", "run_kernelsplit_telescoped",
    "run_no_split",
]

HUBBLE_DISTANCE = 2997.92458  # c / (100 km/s/Mpc), in Mpc/h -- independent of h


def bullfrog_schedule(cosmo, a_ini, a_end, n_steps, dtype_num=64):
    """BullFrog's (alpha, beta, ddrift1, ddrift2) weights and the D/a grid at step boundaries.

    Reuses DISCO-DJ's DKDPiIntegrator.bullfrog() UNMODIFIED (DESIGN.md sec 3)
    -- these are the global-scalar-per-step weights, not rederived here.

    :return: dict with "alpha", "beta", "ddrift1", "ddrift2" (n_steps,) each,
        and "all_a", "all_D" (n_steps + 1,) step-boundary grids (numpy).
    """
    if type(cosmo).__module__.startswith("diffpm"):          # the DiffPM cosmology object: DiffPM's own coefficients (diffpm/bullfrog.py)
        from diffpm import bullfrog as _dbf
        return _dbf.schedule(cosmo, a_ini, a_end, n_steps)
    time_dict = {"time_var": "D", "a_ini": a_ini, "a_end": a_end, "n_steps": n_steps}
    stepper = DKDPiIntegrator(cosmo=cosmo, time_dict=time_dict, integrator_name="bullfrog",
                             use_diffrax=False, dtype_num=dtype_num)
    args = stepper.get_integrator_args()
    all_a, all_D = stepper.all_a_and_internal
    return {**args, "all_a": onp.asarray(all_a), "all_D": onp.asarray(all_D)}


def bullfrog_schedule_segments(cosmo, segments, dtype_num=64):
    """A piecewise-uniform-in-D BullFrog schedule: segments = [(a_0, a_1, k_1), (a_1, a_2, k_2), ...], each an ordinary
    `bullfrog_schedule` (DISCO-DJ's weights UNMODIFIED), concatenated. Exact because every step's weights depend only on
    its own boundaries (alpha, beta, the D-midpoint drift split); one segment IS `bullfrog_schedule`. (2026-10-15: an
    explicit-node route through DISCO-DJ's array time_var was rejected -- it splits drifts at the midpoint in step index,
    not in D, and returns the step index as all_D.)"""
    parts = [bullfrog_schedule(cosmo, a0, a1, k, dtype_num) for a0, a1, k in segments]
    out = {key: onp.concatenate([onp.asarray(p_[key]) for p_ in parts]) for key in ("alpha", "beta", "ddrift1", "ddrift2")}
    for key in ("all_a", "all_D"):
        out[key] = onp.concatenate([onp.asarray(parts[0][key])] + [onp.asarray(p_[key])[1:] for p_ in parts[1:]])
    return out


def conformal_time_increments(cosmo, a_nodes, n_sub=4096):
    """Delta-eta (h^-1 Mpc, c = 1) between consecutive scale factors in a_nodes.

    Standard conformal time, d(eta) = (c/H0) da / (a^2 E(a)). This is
    deliberately NOT DISCO-DJ's internal "superconformal time" (a
    differently-defined time variable used only for the growth-ODE/BullFrog
    bookkeeping -- its integrand is 1/(E(a) a^3), not the physical
    1/(E(a) a^2); see Cosmology.compute_superconft). Using it here would
    silently mis-set the field solve's CFL. See DESIGN.md sec 5.

    :param cosmo: DISCO-DJ Cosmology with timetables computed
    :param a_nodes: increasing 1D array of scale factors (e.g. BullFrog step boundaries)
    :param n_sub: quadrature points per sub-interval
    :return: numpy array, length len(a_nodes) - 1, Delta-eta per interval (h^-1 Mpc)
    """
    a_nodes = onp.asarray(a_nodes)
    d_etas = onp.empty(len(a_nodes) - 1)
    for i in range(len(a_nodes) - 1):
        a_sub = onp.linspace(a_nodes[i], a_nodes[i + 1], n_sub)
        integrand = 1.0 / (a_sub ** 2 * onp.asarray(cosmo.E(a_sub)))
        d_etas[i] = HUBBLE_DISTANCE * onp.trapezoid(integrand, a_sub)
    return d_etas


def subcycle_counts(cosmo, all_a, dx, cs, safety=0.9, min_m=4):
    """Per-BullFrog-step field-substep count m_n (DESIGN.md sec 5, "clock mismatch").

    BullFrog steps uniformly in D; the field solve's CFL is uniform in eta.
    m_n = round(Delta_eta_n / deta_max_stable), asserted >= min_m -- fails
    loudly (DESIGN.md sec 5) rather than silently violating the CFL.

    :return: (m_n: list of Python ints, deta_n: numpy array of actual field substep sizes)
    """
    d_etas = conformal_time_increments(cosmo, all_a)
    deta_max = float(hyperbolic.max_stable_deta(dx, cs, safety=safety))
    m_n = onp.round(d_etas / deta_max).astype(int)
    if onp.any(m_n < min_m):
        raise ValueError(f"Subcycle count fell below {min_m} (got {m_n.tolist()}); increase n_bullfrog_steps "
                         f"or decrease cs/resolution.")
    deta_actual = d_etas / m_n
    return m_n.tolist(), deta_actual


def initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini):
    """2LPT initial positions and Pi = dPsi/dD momenta at a_ini (flat particle ordering).

    :return: (x0, pi0), each flat (n_part_tot, dim)
    """
    D_i = growth_D(cosmo, a_ini)
    E_i = growth_E(cosmo, a_ini)
    dEdD_i = cosmo.get_interpolated_property(a_ini, "a", "D2plusda") / cosmo.Dplusda(a_ini)
    x0 = q + psi_2lpt(D_i, E_i, grad_phi_ini, grad_inv_mu2)
    pi0 = grad_phi_ini + dEdD_i * grad_inv_mu2
    return x0, pi0


def fft_poisson_solve(delta, boxsize):
    """One-off FFT solve of grad^2 phi = delta.

    The ONLY sanctioned use of an FFT anywhere in the hyperbolic solve path:
    the initial warm start for phi^0 (DESIGN.md sec 5), avoiding a
    full-amplitude transient. DISCO-DJ's Poisson kernel/grid helpers are used
    unmodified (DESIGN.md sec 3); Gates C and E separately use the same
    reference solve for comparison.
    """
    dtype_num = 64 if delta.dtype == jnp.float64 else 32
    k_vecs = get_fourier_grid(delta.shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    fdelta = jnp.fft.rfftn(delta)
    fphi = inv_laplace_kernel(k_vecs, order=0, with_jax=True) * fdelta
    return jnp.fft.irfftn(fphi, s=delta.shape)


def precompute_poisson_kernel(shape, boxsize, dtype_num=64):
    """Precompute `fft_poisson_solve`'s own Poisson kernel once, as a plain constant array.

    `get_fourier_grid`/`inv_laplace_kernel` depend only on `shape`/`boxsize`, never on the
    density being solved for -- rebuilding them every call inside a region that is both called
    once per BullFrog step AND re-executed on every `jax.checkpoint` backward-pass recompute is
    pure redundant work. At large `shape` (e.g. a decoupled ghost mesh, res_ghost=576) this is not
    just wasted compute: it is what caused a gradient-only OOM inside `get_fourier_grid`/
    `inv_laplace_kernel` (absent in the forward pass alone, since checkpoint's recompute adds a
    second live copy on top of whatever else backward already needs resident). Precomputing once
    outside any checkpointed closure and passing the result into `fft_poisson_solve_precomputed`
    removes that redundant reconstruction from every recompute. `stop_gradient` is a no-op on the
    actual gradient (the kernel has no dependence on any differentiated input) but tells XLA this
    is opaque constant data, not a subgraph to re-derive residuals for.
    """
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    return jax.lax.stop_gradient(inv_laplace_kernel(k_vecs, order=0, with_jax=True))


def fft_poisson_solve_precomputed(delta, kernel):
    """Same computation as `fft_poisson_solve`, given an already-built kernel
    (`precompute_poisson_kernel`) instead of rebuilding it from `boxsize` on every call."""
    fdelta = jnp.fft.rfftn(delta)
    fphi = kernel * fdelta
    return jnp.fft.irfftn(fphi, s=delta.shape)


def field_subcycle(phi, phi_prev, delta_res, dx, deta, cs, tau, m, inverse=False, unroll=8):
    """Run m field substeps with a frozen source (DESIGN.md sec 4: recomputed once per BullFrog step).

    `delta_res`'s own zero-mode projection is computed ONCE here rather than by `hyperbolic.step`/
    `step_inverse` on every substep -- `delta_res` is frozen for the whole call, so this is a
    pure, exact no-op (verified: `investigations/test_hoisted_zero_mode.py`, 0.0 relative
    difference), not an approximation. Combined with `unroll` (also verified to change nothing
    mathematically at any value tested), this gave a real 1.83x END-TO-END speedup at production
    resolution (RESULTS.md, "field_subcycle is now the pipeline's own bottleneck") -- `m` is in
    the thousands at production resolution (CFL-bound, ~1/dx), so a reduction paid once instead of
    `m` times is a large saving once `field_subcycle` dominates the pipeline's own wall time
    (measured 99.7% of it at RES_PM=512, up from 32% at the smaller RES_PM=192 fiducial config --
    substep count scales with resolution, so this fix matters more the finer the mesh).

    :param inverse: if True, apply hyperbolic.step_inverse m times instead
        (used by Gate D to undo a forward field_subcycle call with the same arguments)
    :param unroll: jax.lax.scan's own unroll factor (default 8 -- this project's own measured
        sweet spot; returns diminish sharply past this point, e.g. 1.813x at 8 vs 1.833x at 16).
        A pure compile/scheduling choice: verified to change nothing about the computed result at
        every value tested.
    :return: (phi, phi_prev) after m (inverse) substeps
    """
    delta_res_projected = delta_res - jnp.mean(delta_res)
    step_fn = hyperbolic.step_inverse_no_projection if inverse else hyperbolic.step_no_projection

    def body(carry, _):
        a, b = carry
        return step_fn(a, b, delta_res_projected, dx, deta, cs, tau), None

    (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m, unroll=unroll)
    return phi, phi_prev


def bullfrog_kick_forward(x0, pi0, q, D_mid, E_mid, grad_phi_ini, grad_inv_mu2, phi_res, dx, boxsize, res_pm,
                          alpha, beta, ddrift1, ddrift2, dtype_num=64, worder=2):
    """One BullFrog drift-kick-drift step (DISCO-DJ's DriftKickDrift.step, reimplemented directly
    so the force can be the split total_acceleration rather than DISCO-DJ's own FFT force).
    """
    x_mid = x0 + ddrift1 * pi0
    A_mid = total_acceleration(x_mid, q, D_mid, E_mid, grad_phi_ini, grad_inv_mu2, phi_res, dx, boxsize, res_pm,
                              dtype_num=dtype_num, worder=worder)
    pi1 = alpha * pi0 + beta * A_mid
    x1 = x_mid + ddrift2 * pi1
    return x1, pi1


def bullfrog_kick_inverse(x1, pi1, q, D_mid, E_mid, grad_phi_ini, grad_inv_mu2, phi_res, dx, boxsize, res_pm,
                          alpha, beta, ddrift1, ddrift2, dtype_num=64, worder=2):
    """Exact inverse of bullfrog_kick_forward (DESIGN.md Gate D)."""
    x_mid = x1 - ddrift2 * pi1
    A_mid = total_acceleration(x_mid, q, D_mid, E_mid, grad_phi_ini, grad_inv_mu2, phi_res, dx, boxsize, res_pm,
                              dtype_num=dtype_num, worder=worder)
    pi0 = (pi1 - beta * A_mid) / alpha
    x0 = x_mid - ddrift1 * pi0
    return x0, pi0


def run(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end, n_bullfrog_steps,
       cs, k_split=None, tau=None, safety=0.9, dtype_num=64, worder=2, collect_all=False,
       force_kernels=None):
    """Run the full split-force BullFrog integration with a subcycled hyperbolic residual solve.

    :param cosmo: DISCO-DJ Cosmology with timetables already computed
    :param q: Lagrangian grid, flat (n_part_tot, dim)
    :param grad_phi_ini, grad_inv_mu2: time-independent 2LPT kernels used for the INITIAL CONDITIONS,
        flat (n_part_tot, dim)
    :param boxsize: box size (Mpc/h)
    :param res_pm: field-mesh resolution per dimension (may be coarser than the particle grid)
    :param a_ini, a_end: scale-factor range
    :param n_bullfrog_steps: number of BullFrog (outer) steps N_p
    :param cs: hyperbolic solver wave speed
    :param k_split: sets the default critical damping tau = 2 cs k_split (ignored if tau is given)
    :param tau: damping coefficient; None => critical damping (k_split required then);
        0. for the undamped ablation (DESIGN.md sec 5)
    :param safety: CFL safety factor
    :param dtype_num: 32 or 64 (DESIGN.md: use 64 for gates)
    :param worder: mass-assignment order (2 = CIC)
    :param collect_all: if True, also return a per-step (a, pos, pi) history
    :param force_kernels: (grad_phi_ini, grad_inv_mu2) to use for the FORCE / residual-density
        source instead of the kernels used for the initial conditions. None (default): use the
        same kernels as the ICs -- the production split scheme. Pass all-zero-shaped kernels here
        to run the "unsplit hyperbolic, no analytic long-range force" ablation from realistic 2LPT
        ICs (DESIGN.md Gate B) without duplicating this loop.
    :return: dict with final "pos", "pi", "a", and (if collect_all) "history"
    """
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    force_phi_ini, force_mu2 = force_kernels if force_kernels is not None else (grad_phi_ini, grad_inv_mu2)

    if tau is None:
        if k_split is None:
            raise ValueError("Must supply either tau or k_split (to set critical damping).")
        tau = float(hyperbolic.critical_damping(cs, k_split))

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)

    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    delta_res_0 = residual_density(x, q, growth_D(cosmo, a_ini), growth_E(cosmo, a_ini),
                                   force_phi_ini, force_mu2, boxsize, res_pm,
                                   dtype_num=dtype_num, worder=worder)
    phi = fft_poisson_solve(delta_res_0, boxsize).astype(dtype)
    phi_prev = phi

    history = [] if collect_all else None

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        a_mid = float(a_of_D(cosmo, D_mid))
        E_mid = growth_E(cosmo, a_mid)

        x_mid = x + ddrift1_n * pi
        delta_res = residual_density(x_mid, q, D_mid, E_mid, force_phi_ini, force_mu2,
                                     boxsize, res_pm, dtype_num=dtype_num, worder=worder)

        phi, phi_prev = field_subcycle(phi, phi_prev, delta_res, dx, deta_n[n], cs, tau, m_n[n])

        x, pi = bullfrog_kick_forward(x, pi, q, D_mid, E_mid, force_phi_ini, force_mu2, phi, dx,
                                      boxsize, res_pm, alpha_n, beta_n, ddrift1_n, ddrift2_n,
                                      dtype_num=dtype_num, worder=worder)

        if collect_all:
            history.append({"a": float(schedule["all_a"][n + 1]), "pos": x, "pi": pi})

    out = {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
    if collect_all:
        out["history"] = history
    return out


def run_kernelsplit_screened(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                             n_bullfrog_steps, mu, cs=1.0, tau=None, n_sub=64,
                             safety=0.9, dtype_num=64, worder=2, collect_all=False):
    """Same BullFrog loop as `run_kernelsplit`, but with the lambda_disc-consistent SCREENED
    kernel (`kernelsplit.screened_split_kernels`/`long_range_force_screened`) instead of the
    Gaussian one -- validated (RESULTS.md, "P2-C") to reduce both phase and amplitude mismatch vs
    DISCO-DJ's reference: 1-r(k) at k<0.75 drops from 0.0077 (Gaussian) to 0.0050, |P_ratio-1| from
    0.233 to 0.196. mu is the screening mass (mu=1/(4dx) matches rs=4dx's cutoff scale). n_sub
    defaults to 64 (the point P2-B found the screened relaxation to have converged, vs the
    Gaussian kernel's much slower, still-improving-at-128 convergence).

    :param mu: screening mass (1/Mpc*h) -- e.g. 1/(4*boxsize/res_pm)
    :param n_sub: fixed relaxation substep count (default 64, see above; NOT auto-derived from
        `default_n_sub`, which is calibrated to the Gaussian kernel's r_cut convention)
    :return: dict with final "pos", "pi", "a", and (if collect_all) "history"
    """
    from . import kernelsplit

    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        tau = float(hyperbolic.critical_damping(cs, mu))
    deta = float(hyperbolic.max_stable_deta(dx, cs, safety=safety))

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    history = [] if collect_all else None

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        A_long = kernelsplit.long_range_force_screened(delta_actual, boxsize, dx, mu, x_mid, res_pm,
                                                       n_part_tot, dtype_num=dtype_num, worder=worder)
        phi_short, phi_short_prev = kernelsplit.short_range_relaxation(
            phi_short, phi_short_prev, delta_actual, dx, deta, cs, tau, n_sub, mu=mu)
        A_short = kernelsplit.short_range_acceleration(phi_short, x_mid, dx, boxsize, res_pm,
                                                       dtype_num=dtype_num, worder=worder)
        A_mid = A_long + A_short

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

        if collect_all:
            history.append({"a": float(schedule["all_a"][n + 1]), "pos": x, "pi": pi})

    out = {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
    if collect_all:
        out["history"] = history
    return out


def run_kernelsplit_matched(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                            n_bullfrog_steps, mu, cs=1.0, tau=None, n_sub=64,
                            safety=0.9, dtype_num=64, worder=2, collect_all=False,
                            check_momentum=True):
    """PRODUCTION DEFAULT (RESULTS.md, "eleventh session") -- same as `run_kernelsplit_screened`,
    but the long channel uses `kernelsplit.long_range_force_matched` (D1_symbol gradient, matching
    the short channel's own local operator exactly) instead of an order-4 spectral gradient. This
    is what a "split error vs discretization systematic" decomposition showed to be essentially
    exact: the split itself contributes 1-r ~ 1e-8-1e-10 and P_ratio error 0.037% at every k range
    (vs a monolithic reference sharing the same discretization) -- the completeness floor. The
    much larger remaining gap against DISCO-DJ's own spectral-gradient reference (1-r ~ 0.003-0.02,
    P_ratio ~ 0.14-0.24 depending on k range) is a separate, bounded FD-vs-spectral-gradient
    discretization systematic, not a defect in this split -- see RESULTS.md for the full
    decomposition. `run_kernelsplit_screened` (order-4 spectral long-channel gradient) is kept
    for reference/comparison, not recommended for new work.

    :param check_momentum: if True (default), assert momentum conservation on the first step's
        force via `kernelsplit.assert_momentum_conserved` -- cheap, and this is exactly the check
        that caught the (parked) staggered-gradient Fix 2A's defect.
    :return: dict with final "pos", "pi", "a", and (if collect_all) "history"
    """
    from . import kernelsplit

    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        tau = float(hyperbolic.critical_damping(cs, mu))
    deta = float(hyperbolic.max_stable_deta(dx, cs, safety=safety))

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    history = [] if collect_all else None

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        A_long = kernelsplit.long_range_force_matched(delta_actual, boxsize, dx, mu, x_mid, res_pm,
                                                      n_part_tot, dtype_num=dtype_num, worder=worder)
        phi_short, phi_short_prev = kernelsplit.short_range_relaxation(
            phi_short, phi_short_prev, delta_actual, dx, deta, cs, tau, n_sub, mu=mu)
        A_short = kernelsplit.short_range_acceleration(phi_short, x_mid, dx, boxsize, res_pm,
                                                       dtype_num=dtype_num, worder=worder)
        A_mid = A_long + A_short

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_kernelsplit_matched, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

        if collect_all:
            history.append({"a": float(schedule["all_a"][n + 1]), "pos": x, "pi": pi})

    out = {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
    if collect_all:
        out["history"] = history
    return out


def run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                 n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                 dtype_num=64, worder=2, collect_all=False, check_momentum=True,
                 n_sub_override=None, apply_correction=False, warm_start_predictor=None):
    """NO FORCE SPLIT AT ALL (RESULTS.md, "fourteenth session" -- a strategic reset of this whole
    program's direction). Every open problem in `kernelsplit.py` (aliasing, restriction,
    prolongation, telescoping, the FIR cost) descends from one choice: cs << c, adopted to reduce
    field-substep count, which made the hyperbolic solver's own retardation error large enough at
    low k to force a long-range/short-range split in the first place. At cs=c that retardation
    error is negligible everywhere above the box fundamental -- confirmed empirically (not just
    from the naive formula), via a decoupled field-only test
    (`investigations/cs_equals_c_retardation_test.py`): measured error ~1.2e-3 at k=k_F down to
    ~1e-5 by k~0.1 (tau=0), and still only ~2.7e-2 down to ~2.4e-4 with tau=2c*k_F (the light
    damping this function uses by default, needed to control the source-interpolation transient
    below -- NOT because retardation itself is a problem at cs=c). This is nowhere close to the
    ~0.1-1 retardation error the project's usual cs=c/10..c/100 range has at the same k, which is
    WHY the split existed. With no split: no analytic 2LPT force in the dynamics, no coarse
    meshes, no restriction/prolongation adjoint bookkeeping, no telescoping bands -- just
    `hyperbolic.step` sourced by the actual CIC-deposited density, and a LOCAL gradient
    (`kernelsplit.short_range_acceleration`'s own operator) for the only force channel there is.

    Momentum-conserving by the same mechanism as the short channel already relied on (symmetric
    discrete Laplacian, antisymmetric D1 gradient, deposit/gather adjoint at ONE resolution -- no
    restriction operator to break the adjoint pairing this time).

    Cost, per the field solve's own CFL: `m_n ~ eta_total / max_stable_deta(dx, cs=1)`. At the
    fiducial config (N=256, boxsize=1000, res_pm=192, z_ini=49->z=0), `eta_total=8270` (verified
    directly from this project's own cosmology module, NOT assumed) and `max_stable_deta=2.71`,
    giving ~3056 total substeps across the whole run (more than a first back-of-envelope estimate
    of ~2300 assumed -- verify against your own cosmology rather than trusting either number
    blindly). Still cheap in absolute terms: an SpMV at this resolution moves tens of MB, so the
    total cost is a small multiple of the current split's own force budget, not a new bottleneck.

    Known, NOT YET FIXED open problem: `delta_actual` is still frozen for the WHOLE BullFrog step's
    `m_n[n]` substeps (same frozen-source convention `field_subcycle`/the order-based split's `run`
    already use) -- at cs=c/30 this was fine because the short-range channel's own n_sub was small
    and locally scoped; here m_n[n] can be large (CFL-set, ~500 substeps per BullFrog step), so a
    density frozen that long is a real, unquantified transient risk. The fix (linear interpolation
    of delta in D between bracketing BullFrog-step deposits, not yet implemented here) is the next
    step if this baseline (frozen source) shows a problem in Gate E3-style validation; this
    function deliberately ships the SIMPLER baseline first so that transient's actual size can be
    measured rather than assumed.

    :param cs: hyperbolic wave speed, default 1.0 (=c in these units) -- the whole point of this
        function; do not lower it without also reintroducing a split
    :param tau: damping; None => critical_damping(cs, k_split_hint). Default caller should pass
        k_split_hint=2/boxsize*pi (~2*k_F) or similar per the source-interpolation-transient
        argument above, not a k_split tied to any force-split scale (there is none here)
    :param n_sub_override: if given, use this FIXED substep count per BullFrog step instead of the
        CFL-derived `subcycle_counts` value -- deliberately allowed to go BELOW the nominal CFL
        floor (RESULTS.md, "fifteenth session": the N_sub scan that determines whether a warm-
        started, non-relaxed-to-convergence field solve still tracks the true dynamics, which is
        the actual question for whether a finite, USEFUL ghost width exists for domain
        decomposition -- the frozen-source config validated in Gate E4 relaxes fully to the
        elliptic solution every step, at N_sub~509, and doesn't by itself answer this)
    :param apply_correction: if True, replace the plain local-gradient force with a corrected one,
        `-D1[c0*phi + c1*delta_actual + c2*apply_laplacian(delta_actual, dx)]`, `(c0, c1, c2)` from
        `kernelsplit.refit_composite_ratio(res_pm, boxsize)`. This targets the ordinary FD-vs-
        spectral-gradient (`u*cot(u)`) discretization systematic every finite-difference PM force
        carries (CLAUDE.md, "eighteenth session" correction and its "thirty-first session"
        refit) -- a real, verified accuracy win in the k<0.1 science band (P_ratio deviation
        ~27% smaller at the fiducial RES_PM=192 than the uncorrected force, at negligible extra
        cost: one extra Laplacian stencil application on the already-computed source per BullFrog
        step, reusing `delta_actual`). Default `False` PRESERVES EXISTING BEHAVIOR EXACTLY --
        this project's own history has dozens of investigation scripts treating `run_no_split`'s
        UNCORRECTED output as a stable reference/baseline for their own separate comparisons
        (float32 accuracy, jit-wrapping regression checks, chunked-scatter equality checks, etc.);
        flipping the default would silently change what all of those are comparing against. Gate
        E4 (`tests/test_e4_no_split.py`) deliberately calls this with the default OFF: E4 tests a
        different, EXACT claim (does the hyperbolic stepper reproduce the elliptic solve of its
        OWN matched discrete operators, i.e. `lambda_disc`-based) that the correction deliberately
        departs from on purpose (moving toward the TRUE spectral answer, away from the matched-
        operator one) -- testing E4 with the correction on would be testing the wrong claim, not
        exercising a regression. `apply_correction=True` is the RECOMMENDED setting for new,
        accuracy-sensitive production work (see `investigations/run_no_split_production.py` for a
        version that ALSO adds `jax.jit`-wrapping, a separate, use-case-conditional efficiency
        change not included here).
    :param warm_start_predictor: `None` (default) or `"growth_scaled"`. `None` preserves the
        original behavior exactly (`phi`/`phi_prev` carried across BullFrog steps unmodified --
        this IS already "recycling," `MOVING_MESH_IMPLEMENTATION.md`'s predictor #1, so this
        parameter only adds the GENUINELY new lever, predictor #2). `"growth_scaled"` rescales
        BOTH carries by `D(a_n)/D(a_prev)` (H-13) immediately before each step's own field solve --
        exactly removes the linear-growth component of the inter-step change, leaving only the
        nonlinear residual for the truncated substep budget to correct. Verified
        (`MOVING_MESH_RESULTS.md`, Track A §6.1): at the fiducial config this is a strict
        improvement even at the FULL CFL-required substep budget (`max(1-r)`: `2.4e-7 -> 1.2e-8`,
        ~21x; `max|P_ratio-1|`: `7.0e-4 -> 1.4e-4`, ~5x, both against the same matched-operator
        monolithic reference Gate E4 uses) at zero extra cost (two scalar multiplies on already-
        resident arrays) -- i.e. `run_no_split`'s own previously-quoted `2.4e-7` accuracy floor was
        partly solver-limited, not architecture-limited. It ALSO lets the substep budget be cut in
        half (`budget_frac=0.5`) while still clearing Gate E4's own tolerance, which plain
        recycling cannot do (already fails at `0.5x`). One honest exception: at very aggressive
        truncation (`budget_frac<=0.1`) the phase/correlation metric (`1-r`) can cross over and
        become WORSE than plain recycling, though amplitude accuracy (`P_ratio`) stays better
        throughout every budget tested -- not yet fully understood, flagged not hidden. Default
        `None` preserves existing behavior exactly (verified bit-identical, see the promotion
        checklist in `MOVING_MESH_RESULTS.md`); `"growth_scaled"` is the RECOMMENDED setting for
        new work, same status as `apply_correction=True`.
    :return: dict with final "pos", "pi", "a", and (if collect_all) "history"
    """
    from . import kernelsplit

    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        if k_split_hint is None:
            raise ValueError("Must supply either tau or k_split_hint (to set critical damping).")
        tau = float(hyperbolic.critical_damping(cs, k_split_hint))

    if apply_correction:
        c0, c1, c2 = kernelsplit.refit_composite_ratio(res_pm, boxsize)

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    if n_sub_override is None:
        m_n, deta_n = subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    else:
        d_etas = conformal_time_increments(cosmo, schedule["all_a"])
        m_n = [int(n_sub_override)] * n_bullfrog_steps
        deta_n = onp.asarray(d_etas) / n_sub_override

    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
    phi = fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi

    history = [] if collect_all else None

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        if warm_start_predictor == "growth_scaled":
            a_n = float(schedule["all_a"][n + 1])
            a_prev = float(schedule["all_a"][n])
            gscale = growth_D(cosmo, a_n) / growth_D(cosmo, a_prev)
            phi = phi * gscale
            phi_prev = phi_prev * gscale
        elif warm_start_predictor is not None:
            raise ValueError(f"unknown warm_start_predictor: {warm_start_predictor!r}")

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        phi, phi_prev = field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])

        if apply_correction:
            phi_force = c0 * phi + c1 * delta_actual + c2 * apply_laplacian(delta_actual, dx)
        else:
            phi_force = phi
        A_mid = kernelsplit.short_range_acceleration(phi_force, x_mid, dx, boxsize, res_pm,
                                                     dtype_num=dtype_num, worder=worder)

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_no_split, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

        if collect_all:
            history.append({"a": float(schedule["all_a"][n + 1]), "pos": x, "pi": pi})

    out = {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
    if collect_all:
        out["history"] = history
    return out


def run_kernelsplit_telescoped(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                               n_bullfrog_steps, mu_1, mu_0, factor_a=4, factor_b=4, half_width=24,
                               cs=1.0, tau=None, n_sub=64, safety=0.9, dtype_num=64, worder=2,
                               collect_all=False, check_momentum=True):
    """Coarse-mesh long channel (RESULTS.md, "thirteenth session"): same BullFrog loop as
    `run_kernelsplit_matched`, but the long channel uses
    `kernelsplit.long_range_force_telescoped` -- two telescoping bands, each solved on its own
    coarse mesh (coarsened `factor_a` then further `factor_b` from the fine force mesh), fed by a
    cheap LOCAL (windowed-sinc) density restriction instead of an independent CIC deposit per band
    or a fine-mesh FFT. NO FFT ever runs on the fine (res_pm) mesh for this channel.

    Momentum-conserving to machine precision (verified `|mean(A)|/RMS(A)` ~ 1e-17, matching
    `run_kernelsplit_matched`) via `long_range_force_telescoped`'s adjoint-prolongation gather --
    see `kernelsplit.prolongate`'s docstring for why a naive direct-coarse-mesh gather would NOT
    conserve momentum. Field-level agreement with `run_kernelsplit_matched` on a static snapshot is
    comparable to the standalone static aliasing-budget tests (rel_err ~0.08-0.29 below Band_A's
    own mesh Nyquist, degrading toward it as expected). **Not yet the production default**: this is
    the first full BullFrog-dynamics run of this path (as opposed to a single-snapshot static
    force comparison) -- treat results here as the initial E3-style validation, not a
    long-established config.

    :param mu_1: short/long split boundary, same convention as `run_kernelsplit_matched`'s `mu`
    :param mu_0: intermediate telescoping boundary between the two bands (0 < mu_0 < mu_1)
    :param factor_a: coarsening factor from the fine force mesh to Band_A's mesh
    :param factor_b: further coarsening factor from Band_A's mesh to Band_B's mesh
    :param half_width: windowed-sinc restriction/prolongation half-width (see
        `attic.telescoped_long_channel.local_restrict`); 24 was validated at factor 4
    :return: dict with final "pos", "pi", "a", and (if collect_all) "history"
    """
    from . import kernelsplit
    from .attic import telescoped_long_channel

    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        tau = float(hyperbolic.critical_damping(cs, mu_1))
    deta = float(hyperbolic.max_stable_deta(dx, cs, safety=safety))

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    history = [] if collect_all else None

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        A_long = telescoped_long_channel.long_range_force_telescoped(
            delta_actual, boxsize, mu_1, mu_0, factor_a, factor_b, half_width, x_mid, res_pm,
            n_part_tot, dtype_num=dtype_num, worder=worder)
        phi_short, phi_short_prev = kernelsplit.short_range_relaxation(
            phi_short, phi_short_prev, delta_actual, dx, deta, cs, tau, n_sub, mu=mu_1)
        A_short = kernelsplit.short_range_acceleration(phi_short, x_mid, dx, boxsize, res_pm,
                                                       dtype_num=dtype_num, worder=worder)
        A_mid = A_long + A_short

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_kernelsplit_telescoped, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

        if collect_all:
            history.append({"a": float(schedule["all_a"][n + 1]), "pos": x, "pi": pi})

    out = {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
    if collect_all:
        out["history"] = history
    return out


def run_kernelsplit(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                    n_bullfrog_steps, rs, cs=1.0, tau=None, n_sub=None, r_cut_factor=4.5,
                    safety=0.9, dtype_num=64, worder=2, collect_all=False):
    """Run the full range-split BullFrog integration: long-range FFT + short-range local
    relaxation (`kernelsplit.py`), ADDING TO (not replacing) `run`'s analytic-2LPT +
    hyperbolic-residual scheme -- see kernelsplit.py's module docstring and RESULTS.md ("sixth
    session") for why this scheme replaced the original one after the order-based split was found
    not to telescope (an O(1), z=0 mismatch that no numerical tuning of the original scheme could
    close, but that this range-based split reduces by ~60x in 1-r(k) at k<0.75).

    2LPT is still used to set the INITIAL positions/momenta at a_ini (`initial_state`,
    unchanged) -- a standard, separate choice from what force drives the subsequent evolution.

    :param rs: long-range smoothing scale (Mpc/h); short-range cutoff r_cut = r_cut_factor * rs
    :param cs: short-range relaxation wave speed. The result is insensitive to this (see
        RESULTS.md's elliptic-limit and finite-cs-scan ablations, which showed the analogous
        parameter in the original scheme had zero effect on accuracy) -- a finite value is needed
        only to set the CFL-stable substep size via `hyperbolic.max_stable_deta`.
    :param tau: short-range channel damping; None => kernelsplit.default_tau(cs, rs)
    :param n_sub: short-range relaxation substep count (fixed per BullFrog step, NOT tied to the
        step's own Delta-eta); None => kernelsplit.default_n_sub(dx, rs, r_cut_factor)
    :param safety: CFL safety factor for the relaxation's own substep size
    :return: dict with final "pos", "pi", "a", and (if collect_all) "history"
    """
    from . import kernelsplit

    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        tau = float(kernelsplit.default_tau(cs, rs))
    if n_sub is None:
        n_sub = kernelsplit.default_n_sub(dx, rs, r_cut_factor=r_cut_factor)
    deta = float(hyperbolic.max_stable_deta(dx, cs, safety=safety))

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    history = [] if collect_all else None

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        A_long = kernelsplit.long_range_force(delta_actual, boxsize, rs, x_mid, res_pm, n_part_tot,
                                              dtype_num=dtype_num, worder=worder)
        delta_short = kernelsplit.short_range_source(delta_actual, boxsize, rs, dtype_num=dtype_num)
        phi_short, phi_short_prev = kernelsplit.short_range_relaxation(
            phi_short, phi_short_prev, delta_short, dx, deta, cs, tau, n_sub)
        A_short = kernelsplit.short_range_acceleration(phi_short, x_mid, dx, boxsize, res_pm,
                                                       dtype_num=dtype_num, worder=worder)
        A_mid = A_long + A_short

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

        if collect_all:
            history.append({"a": float(schedule["all_a"][n + 1]), "pos": x, "pi": pi})

    out = {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
    if collect_all:
        out["history"] = history
    return out
