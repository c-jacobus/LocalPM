"""PHASE_INFERENCE.md P3.1 -- noiseless closure MAP fit, with the ROOT CAUSE of the v1-v8 stall
fixed.

THE BUG (found by a direct, decisive test, `p3_1_v10_conj_test.py`, after four preconditioner
variants all diverged in ways no conditioning problem can explain): `x_hat` is a COMPLEX array,
and `jax.grad` of a real-valued function of a complex input returns the CONJUGATE Wirtinger
derivative. Verified empirically here, not taken from any doc: FD of `df/da` matches `+Re(g)` to
ratio `1.0000` and FD of `df/db` matches `Im(g)` to ratio `-1.0000`, at every probed mode. So the
true real gradient, as a complex number, is `conj(g)` -- and the steepest-DESCENT direction is
`-conj(g)`, NOT `-g`.

Every optimizer in this program (v1-v4 Adam, v5-v8 preconditioned) used `x - lr*g`, which descends
correctly on the REAL parts and ASCENDS on the IMAGINARY parts. In whitened rfft space roughly
half the degrees of freedom are imaginary parts, which is why it looked like "descends ~30
iterations, then rises monotonically" (the real half dominates while far from the optimum, then
the imaginary half's growing error takes over) -- reproduced identically across every variant,
because a preconditioner rescales a step but cannot fix its direction.

Measured directly at the warm-start point: `f(x - lr*g)` INCREASES at every `lr` tested
(`+4.3e-3`, `+4.3e-2`, `+4.4e-1`), while `f(x - lr*conj(g))` DECREASES (`-2.8e-2`, `-2.8e-1`,
`-2.8e0`). NOTE a subtlety worth keeping: the PRECONDITIONED naive direction `g/mass` happened to
have a NEGATIVE directional derivative at that particular point (`-215`, matching its own analytic
prediction `-Re(sum(g*d))` to 0.999), i.e. a single directional-derivative check there would have
given a FALSE PASS -- the naive direction's slope is `-Re(sum(g^2/mass))`, whose sign is not
guaranteed and flips as the optimizer moves, whereas `conj(g)/mass` gives `-sum(|g|^2/mass) < 0`,
guaranteed for ANY positive mass. That sign-flipping is the stall.

WHY THE P1.1 GATE DID NOT CATCH IT: P1.1 validates gradient COMPONENTS against finite differences,
determining the best-matching sign convention PER PROBE. Assembling those signed components into a
descent DIRECTION is a separate step that was never gated. This file's `assert_descent_direction`
is that missing gate, and it runs on every invocation.

Preconditioner: the shell-wise Fisher probe measured in `heft_p3_1_v6_shell_fisher_probe.py` at
`s_hat=s_hat_true` (eps-scan-verified: identical to 5 significant figures over a 100x eps range,
so it is genuine local curvature, not an FD artifact). At zero residual (`d_target =
forward(s_hat_true)` exactly) the Hessian of `-loglik` IS exactly the Gauss-Newton/Fisher matrix
`J^T J / noise_var`, so it rescales EXACTLY as `1/noise_var` -- letting the one measurement made
at `noise_var_ref` be reused at any other declared noise level with no re-probing.

Step control: Armijo backtracking in plain eager Python -- deliberately NOT `optax`'s own line
search, which wraps the objective in `jax.lax.cond` and hits this program's own Obstacle 1
(`driver.bullfrog_schedule` calls `onp.asarray()` on a traced value under an enclosing trace).
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}

# Shell-wise Fisher measured in heft_p3_1_v6_shell_fisher_probe.py at s_hat_true, at the
# reference noise level NOISE_FRAC_REF (see below). Random-phase (Rademacher) probe values; the
# coherent-probe variant agrees to ~3 digits at both extreme shells, so the choice does not matter.
_FISHER_K_CENTERS = onp.sqrt(
    onp.array([0.0314, 0.0407, 0.0528, 0.0685, 0.0889, 0.1153, 0.1496, 0.1940]) *
    onp.array([0.0407, 0.0528, 0.0685, 0.0889, 0.1153, 0.1496, 0.1940, 0.2516]))
_FISHER_VALS_REF = onp.array([1.2835e2, 3.8040e1, 3.9654e1, 2.9021e1, 8.9031e0, 3.6796e0,
                              9.6393e-1, 2.8465e-1])
NOISE_FRAC_REF = 1.0   # the Var(d_target) fraction the Fisher above was measured at


def rAcosdphi_by_kshell(s_hat, s_true, kmag, k_edges):
    """sec 3.1's three channels, aggregated within each k-shell BEFORE ratioing (this project's
    own standing rule)."""
    out = []
    kmag_np = onp.asarray(kmag)
    sh_all, st_all = onp.asarray(s_hat), onp.asarray(s_true)
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag_np >= lo) & (kmag_np < hi)
        if mask.sum() == 0:
            continue
        sh, st = sh_all[mask], st_all[mask]
        den_r = onp.sqrt(onp.sum(onp.abs(sh) ** 2) * onp.sum(onp.abs(st) ** 2))
        r = onp.sum(onp.real(sh * onp.conj(st))) / den_r if den_r > 0 else onp.nan
        A = onp.sqrt(onp.sum(onp.abs(sh) ** 2) / onp.sum(onp.abs(st) ** 2))
        den_c = onp.sum(onp.abs(sh) * onp.abs(st))
        num_c = onp.sum(onp.abs(sh) * onp.abs(st) *
                        onp.cos(onp.angle(sh) - onp.angle(st)))
        cosdphi = num_c / den_c if den_c > 0 else onp.nan
        out.append((lo, hi, int(mask.sum()), r, A, cosdphi))
    return out


def assert_descent_direction(f, x, g, mass_hat, label=""):
    """THE GATE P1.1 DID NOT COVER: a component-wise-correct gradient does not imply the assembled
    step is a descent direction. Checks the ANALYTIC directional derivative of the actual step
    (`-conj(g)/mass`) against a finite difference of the objective along it, and that it is
    negative. `df ~ -lr*Re(sum(g*d))` for a step `x -> x - lr*d`, given JAX's conjugate-Wirtinger
    convention (verified empirically, see module docstring)."""
    d = jnp.conj(g) / mass_hat
    slope_pred = -float(jnp.real(jnp.sum(g * d)))          # = -sum(|g|^2/mass) < 0 identically
    f0 = float(f(x))
    # SELF-CALIBRATED probe step (this program's own P1.1 eps lesson, applied to the slope probe
    # rather than to a gradient component): a FIXED probe step is not safe across problems whose
    # stiffness varies by orders of magnitude with the declared noise level. Scale the probe so the
    # PREDICTED change is a small, fixed fraction of |f0| -- then walk it down, since the
    # directional derivative is a limit as lr->0 and any single step can sit outside the linear
    # regime. (Caught in practice: at noise_frac=1e-8 a fixed lr=1e-4 probe reported a POSITIVE
    # slope for an analytically-guaranteed-negative direction -- a false alarm from overshoot, not
    # a direction error.)
    lr_base = 1e-6 * max(abs(f0), 1.0) / max(abs(slope_pred), 1e-300)
    best = None
    for scale in [1.0, 1e-1, 1e-2, 1e-3]:
        lr = lr_base * scale
        slope_meas = (float(f(x - lr * d)) - f0) / lr
        ratio = slope_meas / slope_pred if slope_pred != 0 else float("nan")
        if best is None or abs(ratio - 1.0) < abs(best[2] - 1.0):
            best = (lr, slope_meas, ratio)
        if 0.9 < ratio < 1.1:
            break
    lr, slope_meas, ratio = best
    ok = (slope_pred < 0) and (0.9 < ratio < 1.1)
    print(f"  [descent gate{label}] predicted slope={slope_pred:+.6e}  measured={slope_meas:+.6e}"
          f"  ratio={ratio:.4f}  (probe lr={lr:.2e})  {'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise AssertionError("step is not a verified descent direction")
    return d


def backtracking_step(f, x, f0, d, slope, lr0, c=1e-4, max_halvings=12):
    """Armijo backtracking. Returns (x_new, f_new, lr_used); lr_used=0.0 signals failure (no
    sufficient decrease found even at lr0/2^max_halvings)."""
    lr = lr0
    for _ in range(max_halvings):
        x_try = x - lr * d
        f_try = float(f(x_try))
        if onp.isfinite(f_try) and f_try <= f0 + c * lr * slope:
            return x_try, f_try, lr
        lr *= 0.5
    return x, f0, 0.0


def build_mass_for_config(loglik_x, x_true, kmag, k_edges, res, boxsize, eps_fd=1e-2, seed=42):
    """Measure the shell-wise likelihood Fisher AT THE CURRENT CONFIG and build `mass = 1 + F(k)`.

    `_FISHER_VALS_REF` below is hardcoded for the original RES=16/BOXSIZE=200 test box; using it at
    any other resolution silently produces a meaningless preconditioner. This measures it instead,
    with the same Rademacher/Hutchinson probe (`v = +-1/sqrt(n)` on the shell, central FD), so the
    whole script family is resolution-portable. Costs 2 gradient evaluations per shell."""
    import time as _time
    prng = onp.random.default_rng(seed)
    kmag_np = onp.asarray(kmag)
    grad_ll = jax.grad(loglik_x)
    centers, vals = [], []
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag_np >= lo) & (kmag_np < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        v_np = onp.zeros(kmag_np.shape)
        v_np[mask] = prng.choice([-1.0, 1.0], size=n) / onp.sqrt(n)
        v = jnp.asarray(v_np, dtype=jnp.float64)
        t0 = _time.time()
        gp = grad_ll(x_true + eps_fd * v)
        gm = grad_ll(x_true - eps_fd * v)
        F = -float(jnp.sum(v * jnp.real(gp - gm))) / (2 * eps_fd)
        centers.append(float(onp.sqrt(lo * hi)))
        vals.append(max(F, 0.0))
        print(f"    [mass] shell k=[{lo:.4f},{hi:.4f}) n={n:6d}  F={F:12.4e}  "
              f"({_time.time()-t0:.1f}s)", flush=True)
    return build_mass_hat(onp.asarray(centers), onp.asarray(vals), res, boxsize)


def summarize_r(tbl):
    """Three numbers, because one is misleading. `r_mean` is the UNWEIGHTED mean over k-shells
    (what earlier logs in this program called `mean_r(k)`) -- it counts a 13-mode shell equally
    with a 797-mode one, so it over-weights low k relative to mode count. `r_modew` weights each
    shell by its own mode count. `r_min` is the WORST shell, which is what the gate actually tests
    (the gate requires EVERY shell to pass, so a mean can look healthy while a shell fails).
    Always quote the per-shell table for an actual claim; these are progress trackers."""
    rs = onp.array([row[3] for row in tbl])
    ns = onp.array([row[2] for row in tbl], dtype=float)
    return float(rs.mean()), float((rs * ns).sum() / ns.sum()), float(rs.min())


def _ip(u, v):
    """The REAL inner product on the (a,b) parameterization, written for complex arrays:
    <u,v> = sum(Re(u)Re(v) + Im(u)Im(v)) = Re(sum(conj(u)*v)). Everything below (L-BFGS curvature
    pairs, Armijo slopes) must use THIS, not a complex `sum(u*v)` -- getting that wrong is the
    same class of error as the conj bug this file exists to fix."""
    return float(jnp.real(jnp.sum(jnp.conj(u) * v)))


def _jit_vg(vg):
    """JIT_NOTE_B: see `heft_p3_1_hmc_realistic.py` -- 33x at RES=64, zero accuracy cost. Callers
    pass an already-built `value_and_grad`; wrapping it here would double-trace, so this helper
    exists only to document where the win comes from and is not applied automatically."""
    return vg


def run_map_lbfgs(f, val_and_grad, x0, mass_hat, s_hat_true, x_hat_to_s_hat, kmag, k_edges,
                  n_iters, m_hist=10, lr_init=1.0, label="", on_iter=None):
    """Preconditioned L-BFGS (two-loop recursion), hand-written so it stays in EAGER Python --
    `optax.lbfgs` cannot be used here because its own line search wraps the objective in
    `jax.lax.cond`, which trips this program's Obstacle 1 (`driver.bullfrog_schedule` calls
    `onp.asarray()` on a traced value under any enclosing trace).

    Works entirely with the TRUE gradient `G = conj(g)` (see module docstring) in the real inner
    product `_ip`, so the complex array is just a container for the real (a,b) vector space.
    `H0 = 1/mass_hat` (the shell-wise Fisher diagonal) is the initial inverse-Hessian estimate --
    exactly where a diagonal preconditioner belongs in L-BFGS; the stored curvature pairs then
    supply the OFF-DIAGONAL structure a diagonal preconditioner structurally cannot represent,
    which is what limited the plain preconditioned-descent convergence RATE."""
    x = x0
    f_cur = float(f(x))
    _, g = val_and_grad(x)
    G = jnp.conj(g)
    s_hist, y_hist, rho_hist = [], [], []
    lr0 = lr_init
    t0 = time.time()
    print(f"  start: loss={f_cur:.6e}", flush=True)
    for it in range(n_iters):
        # --- two-loop recursion: z ~ H_inv @ G ---
        q = G
        alphas = []
        for s_i, y_i, rho_i in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = rho_i * _ip(s_i, q)
            q = q - a_i * y_i
            alphas.append(a_i)
        z = q / mass_hat
        if y_hist:
            # Gamma scaling, in its CORRECT form for a non-identity H0. The textbook
            # `gamma = <s,y>/<y,y>` assumes `H0 = I`; with `H0 = diag(1/mass)` already carrying
            # real curvature information, that formula mis-scales the step by whatever factor the
            # diagonal already supplies (here up to ~1e6). The generalization is
            # `gamma = <s,y> / <y, H0 y>`, which reduces to the textbook form at H0=I and to
            # ~1 when H0 is already a good inverse-Hessian estimate.
            y_l, s_l = y_hist[-1], s_hist[-1]
            denom = _ip(y_l, y_l / mass_hat)
            gamma = _ip(s_l, y_l) / denom if denom > 0 else 1.0
            if gamma > 0:
                z = z * gamma
        for (s_i, y_i, rho_i), a_i in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_i = rho_i * _ip(y_i, z)
            z = z + s_i * (a_i - b_i)

        slope = -_ip(G, z)
        if slope >= 0:   # history has gone bad (nonconvexity); reset to preconditioned steepest
            s_hist, y_hist, rho_hist = [], [], []
            z = G / mass_hat
            slope = -_ip(G, z)

        x_new, f_new, lr_used = backtracking_step(f, x, f_cur, z, slope, lr0)
        if lr_used == 0.0:
            print(f"  it={it:4d}  line search failed (converged or stuck); stopping", flush=True)
            break
        _, g_new = val_and_grad(x_new)
        G_new = jnp.conj(g_new)

        s_vec = x_new - x
        y_vec = G_new - G
        sy = _ip(s_vec, y_vec)
        if sy > 1e-12 * onp.sqrt(max(_ip(s_vec, s_vec) * _ip(y_vec, y_vec), 1e-300)):
            s_hist.append(s_vec); y_hist.append(y_vec); rho_hist.append(1.0 / sy)
            if len(s_hist) > m_hist:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)

        x, f_cur, G = x_new, f_new, G_new
        if on_iter is not None:      # optional snapshot hook (additive; None => no behaviour change)
            on_iter(it, x, f_cur)
        # Quasi-Newton convention: ALWAYS try the UNIT step first. (Growing lr0 across iterations,
        # as plain preconditioned descent does, is wrong here -- a correctly-scaled L-BFGS
        # direction already has the Newton magnitude built in, so starting the line search above 1
        # systematically oversteps into nonconvex territory and poisons the curvature pairs.)
        lr0 = 1.0
        if it % 10 == 0 or it == n_iters - 1:
            tbl = rAcosdphi_by_kshell(x_hat_to_s_hat(x), s_hat_true, kmag, k_edges)
            r_mean, r_modew, r_min = summarize_r(tbl)
            print(f"  it={it:4d}  loss={f_cur:12.6e}  r[unw]={r_mean:.6f} r[modew]={r_modew:.6f}"
                  f" r[worst]={r_min:.6f}  lr={lr_used:.3e}  |hist|={len(s_hist)}"
                  f"  ({time.time()-t0:.1f}s)", flush=True)
    return x


def _hvp_fd(val_and_grad, x, v, eps_unit=1e-2):
    """Hessian-vector product of the objective via central FD on the TRUE gradient `conj(g)`.

    Exact forward-mode (`jax.jvp`) is unavailable here -- DISCO-DJ's `scatter` is `custom_vjp`-only
    (CLAUDE.md records this) -- but FD-HVP is not a compromise at this config: the eps-scan run for
    the shell-Fisher probe found the measured curvature identical to 5 significant figures across a
    100x range of eps (3e-2 down to 3e-4), i.e. genuinely quadratic local behaviour with no FD
    artifact. The probe is applied to a UNIT-normalized direction so a single eps is valid
    regardless of |v| (the same self-calibration principle as the descent gate)."""
    nv = float(jnp.sqrt(jnp.real(jnp.sum(jnp.conj(v) * v))))
    if nv == 0.0:
        return v * 0.0
    u = v / nv
    _, gp = val_and_grad(x + eps_unit * u)
    _, gm = val_and_grad(x - eps_unit * u)
    return (jnp.conj(gp) - jnp.conj(gm)) / (2.0 * eps_unit) * nv


def run_map_newton_cg(f, val_and_grad, x0, mass_hat, s_hat_true, x_hat_to_s_hat, kmag, k_edges,
                      n_iters, max_cg=25, label=""):
    """Inexact Newton-CG (Steihaug-style truncation on negative curvature), preconditioned by the
    shell-wise Fisher diagonal.

    WHY this is the right tool here, not just another optimizer to try: at a small declared noise
    the posterior is likelihood-dominated, and the likelihood is a NONLINEAR LEAST-SQUARES problem
    whose residual is EXACTLY ZERO at the solution (`d_target = forward(s_hat_true)` by
    construction). For zero-residual NLS the Gauss-Newton/Newton Hessian is an excellent model of
    the objective and Newton's method converges quadratically -- whereas L-BFGS, which builds
    curvature from only the last `m` steps, is structurally limited when the condition number is
    ~1e8 (measured: `mass(k)` spans that range at noise_frac=1e-6). The diagonal Fisher, which is
    exactly `diag(J^T J)/noise_var`, is the natural CG preconditioner; CG then supplies the
    OFF-DIAGONAL structure of `J^T J` that no diagonal can represent."""
    x = x0
    f_cur = float(f(x))
    t0 = time.time()
    print(f"  start: loss={f_cur:.6e}", flush=True)
    for it in range(n_iters):
        _, g = val_and_grad(x)
        G = jnp.conj(g)                       # true gradient
        # --- preconditioned CG solving  H z = G,  so the step is x - lr*z (the SAME convention as
        # run_map_lbfgs and backtracking_step; solving for `p` in `H p = -G` instead invites an
        # inverted descent test, which is exactly the sign slip this comment exists to prevent) ---
        z_sol = G * 0.0
        resid = G
        y = resid / mass_hat
        d = y
        rz = _ip(resid, y)
        rz0 = rz
        n_hvp = 0
        for _ in range(max_cg):
            Hd = _hvp_fd(val_and_grad, x, d)
            n_hvp += 1
            dHd = _ip(d, Hd)
            if dHd <= 0:                      # negative curvature -> truncate (Steihaug)
                if n_hvp == 1:
                    z_sol = G / mass_hat      # fall back to the preconditioned gradient step
                break
            alpha = rz / dHd
            z_sol = z_sol + alpha * d
            resid = resid - alpha * Hd
            y = resid / mass_hat
            rz_new = _ip(resid, y)
            if rz_new <= 1e-8 * rz0:          # CG converged for this Newton step
                break
            d = y + (rz_new / rz) * d
            rz = rz_new
        slope = -_ip(G, z_sol)
        if slope >= 0:                        # not a descent direction -> preconditioned gradient
            z_sol = G / mass_hat
            slope = -_ip(G, z_sol)
        x_new, f_new, lr_used = backtracking_step(f, x, f_cur, z_sol, slope, 1.0)
        if lr_used == 0.0:
            print(f"  it={it:4d}  line search failed (converged or stuck); stopping", flush=True)
            break
        x, f_cur = x_new, f_new
        if it % 2 == 0 or it == n_iters - 1:
            tbl = rAcosdphi_by_kshell(x_hat_to_s_hat(x), s_hat_true, kmag, k_edges)
            r_mean, r_modew, r_min = summarize_r(tbl)
            print(f"  it={it:4d}  loss={f_cur:12.6e}  r[unw]={r_mean:.6f} r[modew]={r_modew:.6f}"
                  f" r[worst]={r_min:.6f}  lr={lr_used:.3e}  n_cg={n_hvp}"
                  f"  ({time.time()-t0:.1f}s)", flush=True)
    return x


def run_map(f, val_and_grad, x0, mass_hat, s_hat_true, x_hat_to_s_hat, kmag, k_edges,
            n_iters, lr_init=1.0, label=""):
    x = x0
    f_cur = float(f(x))
    lr0 = lr_init
    t0 = time.time()
    print(f"  start: loss={f_cur:.6e}", flush=True)
    for it in range(n_iters):
        _, g = val_and_grad(x)
        d = jnp.conj(g) / mass_hat                       # THE FIX: conj(g), not g
        slope = -float(jnp.real(jnp.sum(g * d)))
        x_new, f_new, lr_used = backtracking_step(f, x, f_cur, d, slope, lr0)
        if lr_used == 0.0:
            print(f"  it={it:4d}  line search failed (converged or stuck); stopping", flush=True)
            break
        x, f_cur = x_new, f_new
        lr0 = min(lr_used * 2.0, 4.0)                    # grow back toward larger steps
        if it % 10 == 0 or it == n_iters - 1:
            tbl = rAcosdphi_by_kshell(x_hat_to_s_hat(x), s_hat_true, kmag, k_edges)
            r_mean = onp.mean([row[3] for row in tbl])
            print(f"  it={it:4d}  loss={f_cur:12.6e}  mean_r(k)={r_mean:.6f}  lr={lr_used:.3e}"
                  f"  ({time.time()-t0:.1f}s)", flush=True)
    return x


def gate_table(x, x_hat_to_s_hat, s_hat_true, kmag, k_edges, label):
    print(f"\n--- {label}: per-k-shell r(k), A(k), cosdphi(k) ---", flush=True)
    tbl = rAcosdphi_by_kshell(x_hat_to_s_hat(x), s_hat_true, kmag, k_edges)
    print(f"{'k_lo':>8} {'k_hi':>8} {'n_modes':>9} {'r(k)':>12} {'A(k)':>12} {'cosdphi(k)':>12}",
          flush=True)
    all_pass = True
    for (lo, hi, n, r, A, cosdphi) in tbl:
        ok = (r > 0.999) and (abs(A - 1.0) < 1e-3) and (abs(cosdphi - 1.0) < 1e-3)
        all_pass = all_pass and ok
        print(f"{lo:8.4f} {hi:8.4f} {n:9d} {r:12.6f} {A:12.6f} {cosdphi:12.6f}  "
              f"{'OK' if ok else 'FAIL'}", flush=True)
    print(f"GATE (r>0.999, |A-1|<1e-3, |cosdphi-1|<1e-3): {'PASS' if all_pass else 'FAIL'}",
          flush=True)
    return all_pass


def main():
    import sys
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    # "cold" = fresh prior draw (the honest P3.1 recovery test); "warm" = truth + N(0,PERT^2)
    # (a CLOSURE test: does MAP return to the truth it was generated from, given a nearby start?)
    start_mode = sys.argv[3] if len(sys.argv) > 3 else "cold"
    pert_scale = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3

    print(f"=== P3.1 MAP fit (RES={RES}, BOXSIZE={BOXSIZE}, noise_frac={noise_frac:.1e}, "
          f"n_iters={n_iters}, start={start_mode}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s_hat_to_x_hat, x_hat_to_s_hat, log_prior_whitened, draw_prior_s_hat = build_whitening_heft(
        RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)
    d_target = jax.lax.stop_gradient(forward(s_hat_true))
    var_d = float(jnp.var(d_target))
    noise_var = var_d * noise_frac + 1e-12
    log_likelihood = make_loglik(forward, d_target, noise_var)

    def neg_log_post_x(x_hat):
        return -(log_prior_whitened(x_hat) + log_likelihood(x_hat_to_s_hat(x_hat)))

    val_and_grad = jax.value_and_grad(neg_log_post_x)

    # Fisher rescales EXACTLY as 1/noise_var: at zero residual the Hessian of -loglik is the
    # Gauss-Newton term J^T J / noise_var (the second-derivative-of-model term is multiplied by
    # resid = 0, so it vanishes identically) -- so one measurement serves every noise level.
    fisher_scaled = _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / noise_var
    mass_hat = build_mass_hat(_FISHER_K_CENTERS, fisher_scaled, RES, BOXSIZE)
    print(f"mass(k) range: [{float(jnp.min(mass_hat)):.4e}, {float(jnp.max(mass_hat)):.4e}]",
          flush=True)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    x_cold = s_hat_to_x_hat(draw_prior_s_hat(rng))   # fresh prior draw -- the honest P3.1 test
    if start_mode == "warm":
        x_hat_true = s_hat_to_x_hat(s_hat_true)
        pert = (onp.random.default_rng(1).normal(size=x_hat_true.shape) +
                1j * onp.random.default_rng(2).normal(size=x_hat_true.shape)) * pert_scale
        x_start = x_hat_true + jnp.asarray(pert)
    else:
        x_start = x_cold

    print("\n--- descent-direction gate (the check P1.1 never covered) ---", flush=True)
    _, g0 = val_and_grad(x_start)
    assert_descent_direction(neg_log_post_x, x_start, g0, mass_hat, label=f", {start_mode} start")

    gate_table(x_start, x_hat_to_s_hat, s_hat_true, kmag, k_edges, f"{start_mode.upper()} START")

    optimizer_name = sys.argv[5] if len(sys.argv) > 5 else "lbfgs"
    runner = {"lbfgs": run_map_lbfgs, "newtoncg": run_map_newton_cg}.get(optimizer_name, run_map)

    if optimizer_name == "anneal":
        # Continuation/homotopy in the declared noise level. The MAP problem at the target
        # noise_frac is extremely stiff (mass(k) spans ~1e8 at 1e-6), but it is WELL-CONDITIONED at
        # large noise -- and the solution moves continuously as the noise shrinks. So solve the
        # easy problem first and hand each stage's solution to the next as a warm start. Each
        # stage rebuilds BOTH the likelihood and the Fisher-scaled preconditioner for its own
        # noise level (the Fisher rescales exactly as 1/noise_var, so this costs no re-probing).
        stages = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, noise_frac]
        iters_per_stage = max(n_iters // len(stages), 20)
        x_final = x_start
        for stage_frac in stages:
            nv = var_d * stage_frac + 1e-12
            ll_stage = make_loglik(forward, d_target, nv)

            def nlp_stage(x_hat, _ll=ll_stage):
                return -(log_prior_whitened(x_hat) + _ll(x_hat_to_s_hat(x_hat)))

            vg_stage = jax.value_and_grad(nlp_stage)
            mass_stage = build_mass_hat(
                _FISHER_K_CENTERS,
                _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / nv, RES, BOXSIZE)
            print(f"\n--- anneal stage noise_frac={stage_frac:.1e} "
                  f"(mass max={float(jnp.max(mass_stage)):.3e}) ---", flush=True)
            x_final = run_map_lbfgs(nlp_stage, vg_stage, x_final, mass_stage, s_hat_true,
                                    x_hat_to_s_hat, kmag, k_edges, iters_per_stage,
                                    label=f"anneal{stage_frac:.0e}")
            gate_table(x_final, x_hat_to_s_hat, s_hat_true, kmag, k_edges,
                       f"after stage {stage_frac:.1e}")
    else:
        print(f"\n--- {start_mode.upper()} start optimization ({optimizer_name}) ---", flush=True)
        x_final = runner(neg_log_post_x, val_and_grad, x_start, mass_hat, s_hat_true,
                         x_hat_to_s_hat, kmag, k_edges, n_iters, label=start_mode)
    gate_table(x_final, x_hat_to_s_hat, s_hat_true, kmag, k_edges, f"{start_mode.upper()} final")

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
