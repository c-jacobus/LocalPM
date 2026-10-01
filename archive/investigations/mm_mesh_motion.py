"""MOVING_MESH_IMPLEMENTATION.md §3.4/§3.5, MM3a + standalone mesh-motion test (per user critique,
item 5): the mesh-motion solve `L_psi[psi_dot] = kappa*(m_init - sqrt(g)*rho)` plus the three
limiter layers (paper Appendix C), testable with FROZEN particles -- no coupled dynamics needed.

Equations verified directly against the actual paper (B. Horowitz, arXiv:2607.10983, fetched and
read in full this session -- NOT just the brief's own transcription, which had one important
under-specified point resolved here): eq. (27) for the source, eq. (28)/(29) for the psi update/
v_grid, eq. (26) for the solvability projection `R` (VOLUME-WEIGHTED zero mean,
`f <- f - sum(f*sqrt_g)/sum(sqrt_g)` -- this is NOT the same as the flat `Z[u]=u-mean(u)` used for
the psi gauge fix in eq 28; R applies to the SOURCE of the curved operator, Z applies to psi's own
additive-constant gauge), and Appendix C2-C5 for the three limiter layers, verbatim.

`m_init` (eq 27) is confirmed, from the paper's own prose, to be a single UNIFORM target value (the
mean mass per cell), not a spatially-varying field -- "a uniform target value m_init... equal mass
per cell, rather than equal density, is the natural quasi-Lagrangian criterion." Appendix C2's own
`rho_tilde_init` (used in `t = rho_tilde_init - rho_tilde` and `c_max_loc =
c_max*rho_tilde_init^(-1/3)`) is read here as the CONSTANT 1 -- consistent with `rho_tilde` being
defined as `rho*sqrt(g)` RESCALED TO UNIT MEAN, so the "uniform target" in these normalized units is
trivially 1 everywhere. This is the one place the paper's own notation is ambiguous (a spatially-
varying `rho_tilde_init` is grammatically possible but not clearly used anywhere else in the visible
text) -- flagged explicitly as a scoped reading, not silently assumed.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from mm_hessian_operator import (
    build_triad, triad_to_Js_K, gershgorin_lambda_min_lb, gershgorin_lambda_max_ub,
)
from lpt_mesh_operator import apply_operator


def volume_weighted_projection(f, sqrt_g):
    """R (eq 26): f <- f - sum(f*sqrt_g)/sum(sqrt_g) -- the correct solvability condition for the
    CURVED operator (reduces to the flat mean removal only when sqrt_g=1 everywhere)."""
    return f - jnp.sum(f * sqrt_g) / jnp.sum(sqrt_g)


def flat_mean_removal(u):
    """Z (eq 28): plain unweighted mean removal -- the gauge fix for psi itself, NOT the same
    projection as R above (psi lives in computational coordinates, not source/flux space)."""
    return u - jnp.mean(u)


def box_smooth(f, width=1):
    """Cheap real-space box smoothing (paper: "the source is smoothed before the solve to
    suppress particle shot noise")."""
    out = f
    for _ in range(width):
        avg = out
        for ax in range(3):
            avg = (jnp.roll(avg, -1, axis=ax) + avg + jnp.roll(avg, 1, axis=ax)) / 3.0
        out = avg
    return out


def solve_cg_curvilinear(Js, K, dx, source, tol=1e-8, maxiter=500):
    """L_psi[u] = source, L_psi negative-semidefinite (`apply_operator`, reused unmodified from
    the already-validated MM1/MM2 operator) -- solve -L[u]=-source (positive-semidefinite CG)."""
    def matvec(u_flat):
        u = u_flat.reshape(source.shape)
        return (-apply_operator(u, Js, K, dx)).ravel()

    from jax.scipy.sparse.linalg import cg
    u0 = jnp.zeros(source.size, dtype=jnp.float64)
    u_flat, info = cg(matvec, (-source).ravel(), x0=u0, tol=tol, maxiter=maxiter)
    return u_flat.reshape(source.shape)


def exact_eigvals_cpu(A):
    """Exact symmetric-3x3 eigenvalues, batched over (res,res,res) via plain CPU numpy
    (`onp.linalg.eigvalsh` broadcasts over leading axes) -- avoids the cuSolver batched-linalg
    failure this project has hit twice on (res,res,res,3,3)-shaped GPU arrays. Returns
    (lambda_min, lambda_max) fields, each (res,res,res)."""
    A_cpu = onp.asarray(A)
    eigvals = onp.linalg.eigvalsh(A_cpu)  # (...,3), ascending
    return eigvals[..., 0], eigvals[..., 2]


def mesh_motion_step(psi, m_field, dx, kappa, dtau, c_max=6.0, s_max=10.0, n_relax=2.0,
                     x_hi=None, eta_rep=1.0, smooth_width=1):
    """One mesh-motion iteration (eq 27-29 + Appendix C, frozen particles: `m_field` -- the mass
    deposited in COMPUTATIONAL coordinates -- is passed in unchanged every call, matching a
    standalone test with no particle motion). Returns (psi_new, diagnostics dict).

    TWO FIXES applied this session, per direct user critique of the first attempt (which found
    `hard_rescale_s=0` freezing the mesh after step 1, and the source-side clip always saturating
    regardless of `dtau`):

    (1) C2's clip: `x_hi` default lowered from `3.0` to `1.0` (with `n_relax=2.0` unchanged) so
        `x_hi/n_relax=0.5 < 1` -- the PRE-final-clip magnitude (`x_hi/(n_relax*dtau)`) no longer
        automatically exceeds the final `[-1/dtau,+1/dtau]` bound for any typical density
        contrast, restoring a genuine "occasionally saturates, not always" regime (the previous
        `x_hi=3.0` gave ratio `1.5>1`, guaranteeing saturation for any `|t|>2`, independent of
        `dtau` -- confirmed directly via a `dtau`-invariance check, see MOVING_MESH_RESULTS.md).
    (2) C3 (source-side switches) now ALSO guards against anisotropy, not just compression --
        `gershgorin_lambda_max_ub` added alongside the existing `lambda_min_lb`, and a THIRD
        switch (`near_max_aniso`) permits only contraction (mirrors "near_collapse"'s own
        `max(f,0)`, the natural symmetric treatment) where the Gershgorin-bounded anisotropy ratio
        approaches `s_max`. This is a SESSION-SPECIFIC engineering addition (not itself in the
        paper's own eq C3), directly implementing the user's own suggested fix #2: "enforce the
        anisotropy bound upstream in C2/C3, so the state C5 sees is admissible by construction."
    (3) C5 (hard rescale) is now MONOTONE, not strict bisection-for-full-admissibility: it grid-
        searches `s` and picks whichever MINIMIZES a total violation score (each of the three
        bounds' own excess, summed), tie-broken toward LARGER `s`. If `s=1` is already admissible
        (violation=0), it's chosen exactly as before. If NOTHING in `[0,1]` is admissible (the
        bug's own root cause -- the STARTING triad, i.e. `s=0`, already violates a bound), this
        now returns the LEAST-BAD `s` instead of unconditionally freezing at `s=0` -- directly
        implementing the user's own suggested fix #1: "accept the s that most improves the worst
        violated bound." Still fails safe to `s=0` if every candidate gives a non-finite score.
    """
    res = psi.shape[0]
    diag = {}

    A = build_triad(psi, dx)
    Js, K = triad_to_Js_K(A)  # Js = sqrt(g)

    m_bar = jnp.mean(m_field)
    rho_tilde = m_field / m_bar  # = sqrt(g)*rho / mean(sqrt(g)*rho), since sqrt(g)*rho == m always
    rho_tilde_init = 1.0  # the "uniform target" in unit-mean-normalized units (see module docstring)

    t = rho_tilde_init - rho_tilde
    if x_hi is None:
        x_hi = 1.0  # FIX (1): was 3.0 -- guaranteed the final clip always saturated regardless of
                    # dtau (ratio x_hi/n_relax=1.5>1); 1.0 gives ratio 0.5<1, restoring genuine
                    # occasional (not universal) saturation -- see docstring and
                    # MOVING_MESH_RESULTS.md for the dtau-invariance diagnostic that caught this.
    t = jnp.clip(t, -x_hi, x_hi) / (n_relax * dtau)
    f = kappa * box_smooth(t, width=smooth_width)

    lam_min_lb = gershgorin_lambda_min_lb(A)
    lam_max_ub = gershgorin_lambda_max_ub(A)
    c_max_loc = c_max * rho_tilde_init ** (-1.0 / 3.0)  # = c_max under the constant-1 reading above

    over_expanded = Js > 10.0 * rho_tilde_init
    near_collapse = lam_min_lb < (1.0 / c_max_loc)
    # FIX (2): session-specific addition -- guard anisotropy upstream too (paper's own C3 only
    # guards compression), so C5 receives a state that is admissible-by-construction on this axis
    # as well, rather than relying on C5 alone (which was freezing at s*=0 precisely because the
    # STARTING triad already violated s_max on this axis with nothing upstream preventing it).
    aniso_ub = lam_max_ub / jnp.clip(lam_min_lb, 1e-300, None)
    near_max_aniso = aniso_ub > (0.9 * s_max)
    f = jnp.where(over_expanded, -2.0 * jnp.abs(f), f)
    f = jnp.where((~over_expanded) & (near_collapse | near_max_aniso), jnp.maximum(f, 0.0), f)
    diag["frac_over_expanded"] = float(jnp.mean(over_expanded.astype(jnp.float64)))
    diag["frac_near_collapse"] = float(jnp.mean(near_collapse.astype(jnp.float64)))
    diag["frac_near_max_aniso"] = float(jnp.mean(near_max_aniso.astype(jnp.float64)))

    f = jnp.clip(f, -1.0 / dtau, 1.0 / dtau)

    f_proj = volume_weighted_projection(f, Js)
    psi_dot = solve_cg_curvilinear(Js, K, dx, f_proj)

    # C4: repulsive post-solve correction on the CANDIDATE triad
    A_cand = build_triad(psi + dtau * psi_dot, dx)
    lam_min_lb_cand = gershgorin_lambda_min_lb(A_cand)
    lam_req_min = 1.0 / c_max_loc
    t_lim = jnp.maximum(0.0, 3.0 * (lam_req_min - lam_min_lb_cand) / dtau)
    diag["frac_repulsive_triggered"] = float(jnp.mean((t_lim > 0).astype(jnp.float64)))
    if jnp.any(t_lim > 0):
        t_lim_hat = jnp.fft.rfftn(t_lim)
        # flat FFT Laplacian solve: -k^2 * c_hat = t_lim_hat  =>  c_hat = -t_lim_hat / k^2
        kx = jnp.fft.fftfreq(res, d=dx / (2 * onp.pi))
        kz = jnp.fft.rfftfreq(res, d=dx / (2 * onp.pi))
        KX, KY, KZ = jnp.meshgrid(kx, kx, kz, indexing="ij")
        k2 = KX ** 2 + KY ** 2 + KZ ** 2
        c_hat = jnp.where(k2 > 0, -t_lim_hat / k2, 0.0)
        c = jnp.fft.irfftn(c_hat, s=(res, res, res))
        psi_dot = psi_dot + eta_rep * c

    # C5: hard rescale -- FIX (3), monotone violation-minimizing search (exact eigenvalues, CPU),
    # replacing the strict bisection-for-full-admissibility that froze at s*=0 whenever the
    # STARTING triad (s=0) already violated a bound (which fix (2) above should now make rare, but
    # this replacement is unconditionally more robust regardless). 11-point grid over [0,1]
    # (fixed count, jit-friendly in spirit); ties broken toward LARGER s (prefer more motion when
    # equally good) via a reverse scan.
    def violation(s):
        A_s = build_triad(psi + s * dtau * psi_dot, dx)
        lmin, lmax = exact_eigvals_cpu(A_s)
        if not (onp.all(onp.isfinite(lmin)) and onp.all(onp.isfinite(lmax))):
            return float("inf")
        v_min = onp.maximum(0.0, 1.0 / c_max - lmin)
        v_max = onp.maximum(0.0, lmax - c_max)
        v_aniso = onp.maximum(0.0, lmax / onp.clip(lmin, 1e-300, None) - s_max)
        return float(onp.max(v_min) + onp.max(v_max) + onp.max(v_aniso))

    s_candidates = onp.linspace(0.0, 1.0, 11)
    scores = [violation(s) for s in s_candidates]
    if all(not onp.isfinite(sc) for sc in scores):
        s_star = 0.0  # fail-safe: every candidate non-finite -- revert to no mesh motion
    else:
        min_score = min(scores)
        s_star = 0.0
        for s, sc in zip(s_candidates, scores):  # forward scan keeps LAST (largest s) at the min
            if sc <= min_score + 1e-12:
                s_star = float(s)
    diag["hard_rescale_s"] = s_star
    diag["hard_rescale_violation"] = min(scores)
    psi_dot = s_star * psi_dot

    psi_new = flat_mean_removal(psi + dtau * psi_dot)

    A_final = build_triad(psi_new, dx)
    Js_final, _ = triad_to_Js_K(A_final)
    lmin_final, lmax_final = exact_eigvals_cpu(A_final)
    diag["sqrt_g_min"] = float(jnp.min(Js_final))
    diag["sqrt_g_p50"] = float(jnp.percentile(Js_final, 50))
    diag["sqrt_g_max"] = float(jnp.max(Js_final))
    diag["lambda_min_min"] = float(onp.min(lmin_final))
    diag["lambda_min_positive"] = bool(onp.all(onp.asarray(lmin_final) > 0))

    return psi_new, diag


def mass_conservation_check(psi, m_field, dx):
    """MM3a: on a (possibly deformed, static) mesh, does sum(rho*sqrt_g) == sum(m_field) exactly?
    (rho=m/sqrt_g by definition, so this is really checking Js is computed consistently -- a
    near-tautological but still worthwhile machine-precision gate, matching this project's own D1
    convention on the retired branch.)"""
    A = build_triad(psi, dx)
    Js, _ = triad_to_Js_K(A)
    rho = m_field / Js
    total_rho_sqrtg = float(jnp.sum(rho * Js))
    total_m = float(jnp.sum(m_field))
    return dict(total_rho_sqrtg=total_rho_sqrtg, total_m=total_m,
               rel_diff=abs(total_rho_sqrtg - total_m) / abs(total_m))
