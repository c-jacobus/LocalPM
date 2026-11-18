"""Joint (field, theta) geometry for field-level inference with global parameters (REALISTIC_HALO_MODEL.md 7.28-7.29).

THE PROBLEM (7.28, measured on the 128^3 open box, HEFT + FoG, theta = Omega_m at fixed sigma_8). The joint posterior
p(s, theta | d) is a narrow TILTED VALLEY: at fixed phases s, theta is pinned (sigma(Om | s) ~ 0.002-0.003; U(Om) at
relaxed phases has its minimum at whatever Om they were relaxed at), while along the valley -- theta moving WITH a
coordinated phase change -- the posterior is ~5x wider (sigma ~ 0.010) and the profile falls by 1e4-4e4 over 0.1 in Om.
HMC with a block-diagonal mass and theta-only moves (interweaving) can only inch along it; while the phases are
unrelaxed the local tilt also points theta the wrong way (the truth-free chains drifted to the prior edge).

THE GEOMETRY FIX (nothing held fixed; ONE joint posterior). Sample (s', theta) with

    s = s' + sum_p C_p (theta_p - theta_ref_p)

C_p the phase direction of the valley per unit theta_p (the conditional minimiser's drift, ds*/dtheta_p). A linear map
with unit Jacobian: the target density is EXACTLY the same posterior in new coordinates -- neither the likelihood nor the
prior changes. Moving theta at fixed s' carries the phases along the valley, so theta's step is set by the PROFILE
curvature, not the conditional one. Gradients by the chain rule:
    dU/ds'      = dU/ds
    dU/dtheta_p = dU/dtheta_p |_s + < C_p , dU/ds >
(`Sheared.grad`; `check_gradients` validates both against finite differences of the sheared U).

C BY CONJUGATE GRADIENTS (`gauss_newton_ops`, `cg_shear`; the production path). C_p = -H_ss^-1 H_s,theta_p with the
GAUSS-NEWTON blocks: J v by a central difference of the forward (exact within a CIC linear piece), J^T by the adjoint, the
prior Hessian exact. Dot test (7.29): asymmetry 1e-5..1e-3 at FD steps 1e-3..1e-5 (the FD HVP of the gradient was 8-38%).
PCG with 1/(1+F) converges to ~3e-3..9e-3 in 200 iterations at TYPICAL states. Compute it at a typical state (a Wiener CR
or a chain state), never at a zero-centred MAP: unprotected phase optimisation from the Wiener start forms single-cell
spikes (s 16.7 sigma, delta_L 79) where the forward is not differentiable and CG meets p.Hp = -7e17.
EMPIRICAL C (`empirical_shear`; superseded, kept for reference). Differences of warm-started relaxations at theta +- d.
It FAILS (7.29): the valley is the badly conditioned direction, which a few hundred L-BFGS iterations do not resolve, so C
captures only the fast-relaxing response (rms ~0.1 per unit Om; theta curvature unchanged by the shear).

BURN-IN (`relax`, `laplace_draw`). theta is NEVER optimised: the joint MODE over (s, theta) is not the marginal -- in
the 7.29 test a joint L-BFGS walked Omega_m from the truth to the prior edge, driven by the Jacobian -sum a log R (-5612
from 0.3175 to 0.205) with the fit overfitted (chi^2 0.954 per cell): the classic reason a hyperparameter must be sampled,
not jointly maximised. The phases alone are relaxed at the starting theta (no tempering, no taper, no draw-centred prior:
each of those changed the theta balance in 7.28), then a draw from the Gaussian approximation, s' += M^-1/2 xi (M the
k-diagonal mass ~ 1 + F): prior-dominated modes get the prior's full power back, data-dominated modes a small
fluctuation. theta is sampled from the first trajectory. (`lbfgs` with move_theta=True remains as a diagnostic.)

UPGRADE PATH (in order of expected value; each keeps the posterior unchanged):
  1. DONE (7.29): C by CG with the Gauss-Newton product (above). Remaining refinement: J v by FORWARD MODE through a
     plain-JAX checkpointed CIC in run_chunk (7.26's deposit) instead of the forward finite difference -- removes the
     eps choice and the residual kink sensitivity; same interface.
  2. A theta-DEPENDENT shear when the valley curves: s = s' + f(theta) with f interpolating the relaxed phases on a few
     theta anchors. The map (s', theta) -> (s, theta) is block-triangular with identity diagonal blocks, so ANY smooth
     f(theta) keeps the Jacobian exactly 1: a curved valley costs nothing in correctness, only the anchors' relaxations.
  3. A DENSE theta-theta mass (P x P) once P > 1 (bias coefficients, FoG (f_s, sigma_1), Omega_m, sigma_8 correlate with
     each other as well as with s). NOT from the local Schur complement H_tt - H_ts H_ss^-1 H_st: for Omega_m it is ~0 +- 1e4
     of H_tt ~ 3e5 (7.29) -- a small difference of large numbers, and ~97% of theta's information is absorbable by the
     phases. Learn it from the chain's own theta covariance during adaptation (floor at the prior / a posterior scale).
  4. Refresh C during the WARM-UP ONLY, then freeze it. NEVER re-solve C from the current state during sampling: the next
     kernel then depends on the state and the posterior is no longer invariant (7.31: refreshes throughout shifted the toy
     marginal -5.7 MC sigma and pushed the 128^3 chains to the prior wall; with C fixed the toy matched its exact marginal
     to +0.1 sigma). A theta-dependent C (2.) is legitimate because it is a FIXED map, chosen before sampling.
GENERAL PARAMETER VECTOR. Everything here takes theta as a length-P vector and C as a list of P fields; a harness only
supplies `value_and_grad_s(s, theta)` and `U(s, theta)` (see `JointPosterior`). For bias / FoG parameters that enter only
the tracer (not the dynamics), dU/dtheta|_s is available by autodiff instead of finite differences -- pass `grad_theta`.
"""
import time

import numpy as onp
import jax
import jax.numpy as jnp


class JointPosterior:
    """the interface a harness supplies. theta is a numpy vector of length P.
    U(s, theta) -> float (inf outside bounds); value_and_grad_s(s, theta) -> (float, field);
    optional grad_theta(s, theta) -> numpy (P,) (else central finite differences with steps h)."""

    def __init__(self, U, value_and_grad_s, lo, hi, h, grad_theta=None):
        self.U, self.value_and_grad_s = U, value_and_grad_s
        self.lo, self.hi, self.h = (onp.atleast_1d(onp.asarray(v, float)) for v in (lo, hi, h))
        self._gt = grad_theta

    def grad_theta(self, s, th):
        if self._gt is not None:
            return onp.asarray(self._gt(s, th), float)
        g = onp.zeros(len(th))
        for p in range(len(th)):
            e = onp.zeros(len(th)); e[p] = self.h[p]
            g[p] = (self.U(s, th + e) - self.U(s, th - e)) / (2 * self.h[p])
        return g

    def inside(self, th, margin=4.0):
        return bool(onp.all(th > self.lo + margin * self.h) and onp.all(th < self.hi - margin * self.h))


class Sheared:
    """(s', theta) coordinates, s = s' + sum_p C_p (theta_p - theta_ref_p). Unit Jacobian: same posterior."""

    def __init__(self, post, C, th_ref):
        self.post, self.C, self.th_ref = post, [jnp.asarray(c) for c in C], onp.asarray(th_ref, float)

    def shift(self, th):
        d = onp.asarray(th, float) - self.th_ref
        return sum(float(d[p]) * self.C[p] for p in range(len(self.C)))

    def to_phys(self, sp, th):
        return sp + self.shift(th)

    def from_phys(self, s, th):
        return s - self.shift(th)

    def U(self, sp, th):
        return self.post.U(self.to_phys(sp, th), th)

    def grad(self, sp, th):
        """(U, dU/ds', dU/dtheta) by the chain rule."""
        s = self.to_phys(sp, th)
        u, gs = self.post.value_and_grad_s(s, th)
        gt = self.post.grad_theta(s, th) + onp.array([float(jnp.vdot(c, gs)) for c in self.C])
        return float(u), gs, gt


def kfilter(x, f, shape):
    return jnp.fft.irfftn(jnp.fft.rfftn(x) * f, s=shape)


def lbfgs(fg, x0, th0, precond, n_iter, inside=None, move_theta=True, hist=10, log=None, every=50, tag="", callback=None):
    """L-BFGS on a (field, theta) pair. fg(x, th) -> (f, g_x, g_th). precond(g_x, g_th) -> the initial inverse-Hessian
    product (k-diagonal mass for the field, 1/m_theta per parameter). move_theta=False optimises the field only.
    Armijo backtracking; history reset on a non-descent direction. Returns (x, th, f, trace)."""
    dot = lambda a, b: float(jnp.vdot(a[0], b[0])) + float(onp.dot(a[1], b[1]))
    mask = 1.0 if move_theta else 0.0
    t0 = time.time()
    x, th = x0, onp.asarray(th0, float).copy()
    f0, gx, gt = fg(x, th); gt = gt * mask
    S, Y, trace = [], [], [(0, float(f0), th.copy())]
    for k in range(n_iter):
        q = (gx, gt); al = []
        for sv, yv in reversed(list(zip(S, Y))):
            rho = 1.0 / dot(yv, sv); a = rho * dot(sv, q); al.append((rho, a, sv, yv))
            q = (q[0] - a * yv[0], q[1] - a * yv[1])
        r = precond(*q)
        if S:
            sc = dot(S[-1], Y[-1]) / dot(Y[-1], precond(*Y[-1])); r = (r[0] * sc, r[1] * sc)
        for rho, a, sv, yv in reversed(al):
            b = rho * dot(yv, r); r = (r[0] + (a - b) * sv[0], r[1] + (a - b) * sv[1])
        d = (-r[0], -r[1] * mask); slope = dot((gx, gt), d)
        if slope >= 0:
            S, Y = [], []
            d = precond(-gx, -gt); d = (d[0], d[1] * mask); slope = dot((gx, gt), d)
        t = 1.0
        for _ in range(30):
            thn = th + t * d[1]
            if inside is None or inside(thn):
                f1, gx1, gt1 = fg(x + t * d[0], thn); gt1 = gt1 * mask
                if f1 <= f0 + 1e-4 * t * slope:
                    break
            t *= 0.5
        else:
            if log:
                log(f"[lbfgs{tag}] line search failed at iteration {k}")
            break
        S.append((t * d[0], t * d[1])); Y.append((gx1 - gx, gt1 - gt))
        if dot(S[-1], Y[-1]) <= 0:
            S.pop(); Y.pop()
        S, Y = S[-hist:], Y[-hist:]
        x, th, f0, gx, gt = x + t * d[0], thn, f1, gx1, gt1
        if callback is not None:                       # (iteration, field, f): e.g. a score checkpoint (SAMPLING_RESULTS 9.91)
            if callback(k + 1, x, f0) is True:         # 9.117: a callback returning True stops early (convergence test); None = continue
                trace.append((k + 1, float(f0), th.copy()))
                if log:
                    log(f"[lbfgs{tag}] stopped by the callback at it {k + 1}, f {f0:.1f}")
                break
        if (k + 1) % every == 0 or k == n_iter - 1:
            trace.append((k + 1, float(f0), th.copy()))
            if log:
                log(f"[lbfgs{tag}] it {k + 1} f {f0:.1f} theta {' '.join(f'{v:.4f}' for v in th)} step {t:.3g}  "
                    f"({time.time() - t0:.0f}s)")
    return x, th, float(f0), trace


def relax(post, s0, th, Mk, shape, n_iter, log=None, tag=""):
    """the phases' conditional optimum at fixed theta (true posterior), from s0."""
    def fg(x, th_):
        u, g = post.value_and_grad_s(x, th_)
        return float(u), g, onp.zeros(len(th_))
    pre = lambda gx, gt: (kfilter(gx, 1.0 / Mk, shape), gt)
    x, _, f, tr = lbfgs(fg, s0, th, pre, n_iter, move_theta=False, log=log, tag=tag)
    return x, f, tr


def empirical_shear(post, s_star, th, deltas, Mk, shape, n_iter, log=None, filt=None):
    """C_p = [s*(th + d_p e_p) - s*(th - d_p e_p)] / (2 d_p), both relaxations warm-started from s_star (relaxed at th).
    `filt` (rfft-shaped, optional): applied to each C_p. Use F / (1 + F): the valley lives in the DATA-constrained modes,
    and the raw difference of two unconverged, path-dependent relaxations is dominated by k ~ 0.3-0.5 noise that makes the
    sheared U jagged in theta (finite differences inconsistent across steps; 7.29 smoke). Returns (C list, diagnostics)."""
    th = onp.asarray(th, float); C, diag = [], []
    for p, dp in enumerate(onp.atleast_1d(deltas)):
        e = onp.zeros(len(th)); e[p] = dp
        sp_, fp, _ = relax(post, s_star, th + e, Mk, shape, n_iter, log=log, tag=f" C{p}+")
        sm_, fm, _ = relax(post, s_star, th - e, Mk, shape, n_iter, log=log, tag=f" C{p}-")
        c = (sp_ - sm_) / (2 * dp)
        if filt is not None:
            c = kfilter(c, filt, shape)
        C.append(c)
        diag.append(dict(p=p, delta=float(dp), U_plus=fp, U_minus=fm, rms_c=float(jnp.sqrt(jnp.mean(c * c)))))
    return C, diag


def theta_mass(shr, sp, th, h=None):
    """the theta-theta curvature of U in the SHEARED coordinates at fixed s' (central second differences; the dense P x P
    matrix, symmetrised, eigenvalues floored at 1). Compared with the unsheared one it measures what the shear bought."""
    h = shr.post.h if h is None else onp.atleast_1d(h)
    P = len(th); H = onp.zeros((P, P)); u0 = shr.U(sp, th)
    for i in range(P):
        for j in range(i, P):
            ei = onp.zeros(P); ei[i] = h[i]; ej = onp.zeros(P); ej[j] = h[j]
            if i == j:
                H[i, i] = (shr.U(sp, th + ei) - 2 * u0 + shr.U(sp, th - ei)) / h[i] ** 2
            else:
                H[i, j] = H[j, i] = (shr.U(sp, th + ei + ej) - shr.U(sp, th + ei - ej) - shr.U(sp, th - ei + ej)
                                     + shr.U(sp, th - ei - ej)) / (4 * h[i] * h[j])
    w, V = onp.linalg.eigh(H)
    return (V * onp.maximum(w, 1.0)) @ V.T, H


def laplace_draw(sp, Mk, shape, key):
    """s' + M^-1/2 xi: a draw from the Gaussian approximation about a burn-in endpoint (k-diagonal M ~ 1 + F)."""
    xi = jax.random.normal(key, shape)
    return sp + kfilter(xi, 1.0 / jnp.sqrt(Mk), shape)


def check_gradients(shr, sp, th, hs=(1e-4, 1e-5), seed=7, log=print):
    """dU/ds' along a random unit-variance direction and dU/dtheta_p against central differences of the SHEARED U; also
    the chain-rule split. Returns a list of records."""
    u, gs, gt = shr.grad(sp, th)
    v = jnp.asarray(onp.random.default_rng(seed).standard_normal(sp.shape))
    an = float(jnp.vdot(gs, v)); rec = []
    for h in hs:
        fd = (shr.U(sp + h * v, th) - shr.U(sp - h * v, th)) / (2 * h)
        rec.append(dict(kind="s'", h=h, fd=fd, adjoint=an, rel=abs(fd - an) / abs(fd)))
        log(f"[check] dU/ds' along v: FD (h={h:g}) {fd:.6e} chain rule {an:.6e} rel {abs(fd - an) / abs(fd):.2e}")
    for p in range(len(th)):
        for h in (2 * shr.post.h[p], shr.post.h[p], 0.5 * shr.post.h[p]):
            e = onp.zeros(len(th)); e[p] = h
            fd = (shr.U(sp, th + e) - shr.U(sp, th - e)) / (2 * h)
            rec.append(dict(kind=f"theta{p}", h=float(h), fd=fd, chain=float(gt[p]), rel=abs(fd - gt[p]) / max(abs(fd), 1e-30)))
            log(f"[check] dU/dtheta{p}: FD (h={h:g}) {fd:+.6e} chain rule {gt[p]:+.6e} rel {abs(fd - gt[p]) / max(abs(fd), 1e-30):.2e}")
    return rec


# ------------------------------------------------------------------------------ exact C by conjugate gradients (7.29)
def gauss_newton_ops(forward, s, prior_hess, d_prior_grad_dtheta, d_forward_dtheta, ninv, P, eps=1e-4, resid_op=None):
    """the Gauss-Newton blocks of U = 0.5 |K s|^2 + 0.5 ninv |g(s, theta) - d|^2 + (theta-only terms) at (s, theta):
        H_ss v      = prior_hess(v) + ninv J^T (J v)
        H_s,theta_p = d_prior_grad_dtheta(p) + ninv J^T (dg/dtheta_p)
    J v by a CENTRAL finite difference of the forward (piecewise linear in s for a CIC forward: exact within a linear
    piece); J^T by the exact adjoint (jax.vjp). Dropping the residual x (second derivative of g) term is what makes the
    product symmetric (and positive): the finite-difference HVP of the full gradient was 8-38% asymmetric (7.27) because
    that term carries the CIC kinks. `resid_op` (symmetric PSD, optional): the likelihood's metric on the residual, e.g. a
    band-limiting taper (7.33: U = 0.5 n <r, R r>, R = embed -> irfft(T rfft(.)) -> extract); identity if None. forward(s) -> g; d_forward_dtheta(p) -> dg/dtheta_p; prior_hess(v) -> K^2 v;
    d_prior_grad_dtheta(p) -> d(K^2 s)/dtheta_p. Returns (Hv, H_s_theta list)."""
    g0, vjp = jax.vjp(forward, s)

    def Jv(v):
        sc = float(jnp.sqrt(jnp.mean(v * v))) or 1.0
        return (forward(s + (eps / sc) * v) - forward(s - (eps / sc) * v)) * (sc / (2 * eps))

    Rop = resid_op if resid_op is not None else (lambda r: r)

    def Hv(v):
        return prior_hess(v) + ninv * vjp(Rop(Jv(v)))[0]
    Hst = [d_prior_grad_dtheta(p) + ninv * vjp(Rop(d_forward_dtheta(p)))[0] for p in range(P)]
    return Hv, Hst


def dot_test(Hv, shape, seeds=(11, 12), log=print):
    """symmetry of a linear operator: <u, H v> vs <v, H u> for two random fields; also <u, H u> > 0."""
    u = jnp.asarray(onp.random.default_rng(seeds[0]).standard_normal(shape))
    v = jnp.asarray(onp.random.default_rng(seeds[1]).standard_normal(shape))
    Hu, Hv_ = Hv(u), Hv(v)
    a, b = float(jnp.vdot(u, Hv_)), float(jnp.vdot(v, Hu))
    uu, vv = float(jnp.vdot(u, Hu)), float(jnp.vdot(v, Hv_))
    rel = abs(a - b) / onp.sqrt(abs(uu * vv))
    if log:
        log(f"[cg] dot test: <u,Hv> {a:.6e} <v,Hu> {b:.6e} rel asym {rel:.2e}; <u,Hu> {uu:.4e} <v,Hv> {vv:.4e}")
    return dict(uHv=a, vHu=b, rel_asym=rel, uHu=uu, vHv=vv)


def cg_solve(Hv, b, precond, tol=1e-3, max_iter=200, log=None, tag=""):
    """preconditioned CG for H x = b (H symmetric positive definite). Returns (x, iterations, relative residual, trace)."""
    x = jnp.zeros_like(b); r = b; z = precond(r); p = z; rz = float(jnp.vdot(r, z)); bn = float(jnp.linalg.norm(b))
    trace = []
    rel = 1.0
    for it in range(max_iter):
        Hp = Hv(p); pHp = float(jnp.vdot(p, Hp))
        if pHp <= 0:
            if log:
                log(f"[cg{tag}] non-positive curvature p.Hp = {pHp:.3e} at iteration {it}; stopping")
            break
        al = rz / pHp
        x = x + al * p; r = r - al * Hp
        rel = float(jnp.linalg.norm(r)) / bn; trace.append(rel)
        if log and ((it + 1) % 10 == 0 or rel < tol):
            log(f"[cg{tag}] iteration {it + 1}: relative residual {rel:.3e}")
        if rel < tol:
            break
        z = precond(r); rz1 = float(jnp.vdot(r, z)); p = z + (rz1 / rz) * p; rz = rz1
    return x, it + 1, rel, trace


def cg_shear(Hv, Hst, precond, tol=1e-3, max_iter=200, log=None):
    """C_p = -H_ss^-1 H_s,theta_p for every parameter (upgrade 1 of the module docstring). Returns (C list, diagnostics)."""
    C, diag = [], []
    for p, b in enumerate(Hst):
        x, n, rel, tr = cg_solve(Hv, -b, precond, tol=tol, max_iter=max_iter, log=log, tag=f" C{p}")
        C.append(x); diag.append(dict(p=p, iterations=n, rel_residual=rel, rms_c=float(jnp.sqrt(jnp.mean(x * x)))))
    return C, diag

