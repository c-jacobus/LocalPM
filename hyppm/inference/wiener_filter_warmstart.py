"""Exact linear Wiener filter (PCG solve of the normal equations), ported from
`~/ATLAS/cg_wiener/cg_wiener/{operators,solver}.py`'s own validated Tier-2 DESI machinery, per
explicit user request: "using this Wiener filtering method as a warm start" for the Abacus
field-level HMC chain.

ATLAS's own problem (DESI galaxy catalogs) needs a survey mask, an angular/radial noise map, and a
bias*growth "gain" rescale per radial shell -- none of that applies here. This is the SIMPLEST
possible specialization of their own operator: a single periodic box, UNIFORM noise (no mask, no
spatially-varying depth), a single scalar gain (cosmological growth only, no galaxy bias). The
underlying math is identical, just with `ninv_grid` a constant array and `f` a scalar:

  A = I + S^(1/2) o ( Ninv . ( S^(1/2) o . ) )   (cg_wiener_design.md Sec 1.4, ATLAS's own
      `operators.WienerOperator`)
  b = S^(1/2)(raw_rhs),  raw_rhs = Ninv_tot * d_tilde,  d_tilde = d/f
  solve A x = b via PCG (mean-noise-preconditioned), delta_wf = S^(1/2)(x)

`S(k)` here is EXACTLY this project's own `sampler_premise_posterior.build_p_target_grid`'s target
grid (a=1-normalized linear P(k), the SAME one `whitened_fourier_coords.build_whitening`'s prior
already assumes) -- guaranteed self-consistent with the HMC chain's own prior by construction,
since both call the identical function at the identical (res, boxsize).

`f` (the "gain"): the observed field `d` here is the RAW (unbiased) final-time density contrast at
`a_end`, and the reconstruction target is `delta_ini_bare` (this project's own a=1/unit-growth
convention -- `driver.initial_state` multiplies by `D(a_ini)` internally, so `delta_ini_bare` is
already normalized the same way `build_p_target_grid`'s own `evaluate_linear_ps(1.0, k)` is). At
LEADING (linear) order, `delta(a_end) ~= D(a_end) * delta_ini_bare`, so `f = D(a_end)` -- this is
the direct analogue of ATLAS's own `f = b1 * D(z_obs)`, just without the bias factor.

Verified before use (`verify_wiener_filter` below, run as __main__): (1) a null-data sanity check
(`d=0` recovers `delta_wf=0` exactly); (2) `A` is symmetric (`<x,Ay> == <Ax,y>` for random x,y) and
positive-definite (as designed); (3) an infinite-SNR limit (`ninv_scalar` huge) makes
`delta_wf -> d/f` (the noise term dominates, the filter should just return the rescaled data); (4)
a zero-SNR limit (`ninv_scalar` tiny) makes `delta_wf -> 0` (pure prior, no data pulled in). All
four checked on a small grid before trusting this on the real 1 Gpc/h chunk.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def _rfft_multiply_irfft(x, grid, real_shape):
    xk = jnp.fft.rfftn(x)
    return jnp.fft.irfftn(xk * grid, s=real_shape)


def build_wiener_operator(S_grid, ninv_scalar, real_shape):
    """A = I + S^(1/2) o (ninv_scalar . (S^(1/2) o .)), and its mean-noise preconditioner
    M^-1(k) = 1/(1+S(k)*ninv_scalar) -- `ninv_scalar` is uniform over the whole box (no mask), the
    degenerate case of ATLAS's own `MeanNoisePreconditioner.nbar` (which reduces to exactly this
    scalar when `ninv_grid` is itself already uniform)."""
    sqrtS_grid = jnp.sqrt(jnp.maximum(S_grid, 0.0))

    def sqrtS(x):
        return _rfft_multiply_irfft(x, sqrtS_grid, real_shape)

    def A(x):
        y = sqrtS(x)
        y = y * ninv_scalar
        y = sqrtS(y)
        return x + y

    Minv_grid = 1.0 / (1.0 + S_grid * ninv_scalar)

    def M_inv(x):
        return _rfft_multiply_irfft(x, Minv_grid, real_shape)

    return A, M_inv, sqrtS


def pcg_solve(A, b, M_inv=None, x0=None, tol=1.0e-5, max_iter=500, verbose=True):
    """Textbook PCG -- ATLAS's own `solver.pcg_solve`, ported directly (dropped the
    zarr-checkpoint/JSONL-logging machinery, not needed at this grid size; kept the same
    x0=None "materialize x=alpha*p on the first update" convention)."""
    if M_inv is None:
        M_inv = lambda r: r  # noqa: E731

    def vdot(a, b_):
        return float(jnp.sum(a * b_))

    def norm(a):
        return float(jnp.sqrt(vdot(a, a)))

    b_norm = norm(b)
    if b_norm == 0.0:
        # A(0)=0 for this linear operator, so a genuinely zero RHS has the exact solution x=0 --
        # return it directly rather than falling through into the loop, where the first alpha =
        # rz_old/pAp = 0/0 would be NaN (both x0=None and the b_norm=1.0 fallback below exist so
        # normal, nonzero-b calls are unaffected; this guard only fires for the degenerate case).
        if verbose:
            print("[wiener pcg] b==0 exactly -> returning x=0 (degenerate RHS)", flush=True)
        return (jnp.zeros_like(b) if x0 is None else x0), True, 0, 0.0
    x = x0
    r = b if x0 is None else b - A(x)
    z = M_inv(r)
    p = z
    rz_old = vdot(r, z)
    resid0 = norm(r) / b_norm
    if verbose:
        print(f"[wiener pcg] iter 0  resid={resid0:.3e}", flush=True)

    converged = False
    it = 0
    for it in range(max_iter):
        Ap = A(p)
        pAp = vdot(p, Ap)
        alpha = rz_old / pAp
        x = alpha * p if x is None else x + alpha * p
        r = r - alpha * Ap
        resid = norm(r) / b_norm
        if resid < tol:
            converged = True
            it += 1
            break
        z = M_inv(r)
        rz_new = vdot(r, z)
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new
        if verbose and ((it + 1) % 20 == 0):
            print(f"[wiener pcg] iter {it+1}  resid={resid:.3e}", flush=True)

    if verbose:
        print(f"[wiener pcg] {'converged' if converged else 'stopped'} at iter {it}  "
             f"resid={resid:.3e}", flush=True)
    return x, converged, it, resid


def solve_wiener_filter(d_obs, S_grid, ninv_scalar, gain, res, boxsize, tol=1.0e-5, max_iter=500,
                        verbose=True):
    """The full pipeline: real data `d_obs` (observed final-time density contrast) -> Wiener-
    filtered posterior-mean estimate of `delta_ini_bare`. `S_grid`/`gain` as in this module's own
    docstring; `ninv_scalar` is `1/Var(d_obs)` for the RAW (un-rescaled) data `d_obs` -- matching
    ATLAS's own `alpha*N_ran` role, NOT yet the operator's own `ninv_tilde`. Per ATLAS's
    `fields.compute_tracer_statistics` (`ninv_tilde_c = f_c*f_c*alpha*N_ran_c`), the operator and
    the RHS both need `ninv_tilde = gain^2 * ninv_scalar` -- applying `ninv_scalar` directly (this
    function's own first-draft bug, caught on review before ever running it) silently mis-scales
    the prior/data balance by `gain^2`."""
    real_shape = (res, res, res)
    ninv_tilde = gain ** 2 * ninv_scalar
    A, M_inv, sqrtS = build_wiener_operator(S_grid, ninv_tilde, real_shape)
    d_tilde = d_obs / gain
    raw_rhs = ninv_tilde * d_tilde
    b = sqrtS(raw_rhs)
    x, converged, n_iter, resid = pcg_solve(A, b, M_inv=M_inv, tol=tol, max_iter=max_iter,
                                            verbose=verbose)
    delta_wf = sqrtS(x)
    return delta_wf, dict(converged=converged, n_iter=n_iter, resid=resid)


def verify_wiener_filter():
    from hyppm.inference.sampler_premise_posterior import build_p_target_grid

    res, boxsize = 32, 200.0
    S_grid, _ = build_p_target_grid(res, boxsize)
    S_grid = jnp.where(jnp.isfinite(S_grid), S_grid, 0.0)
    real_shape = (res, res, res)
    key = jax.random.PRNGKey(0)

    # (1) null data -> delta_wf = 0 exactly
    d0 = jnp.zeros(real_shape, dtype=jnp.float64)
    delta_wf0, info0 = solve_wiener_filter(d0, S_grid, ninv_scalar=1.0, gain=1.0, res=res,
                                           boxsize=boxsize, verbose=False)
    ok1 = float(jnp.max(jnp.abs(delta_wf0))) < 1e-10
    print(f"[verify] (1) null data -> delta_wf==0: max|delta_wf|={float(jnp.max(jnp.abs(delta_wf0))):.3e}  "
         f"{'PASS' if ok1 else 'FAIL'}", flush=True)

    # (2) A symmetric + PD on random vectors
    A, M_inv, sqrtS = build_wiener_operator(S_grid, ninv_scalar=2.0, real_shape=real_shape)
    kx, ky = jax.random.split(key)
    x_r = jax.random.normal(kx, real_shape, dtype=jnp.float64)
    y_r = jax.random.normal(ky, real_shape, dtype=jnp.float64)
    lhs = float(jnp.sum(x_r * A(y_r)))
    rhs = float(jnp.sum(A(x_r) * y_r))
    sym_rel = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    pd = float(jnp.sum(x_r * A(x_r))) > 0
    ok2 = sym_rel < 1e-8 and pd
    print(f"[verify] (2) A symmetric (rel diff={sym_rel:.3e}), PD={pd}  {'PASS' if ok2 else 'FAIL'}",
         flush=True)

    # (3) infinite-SNR limit: delta_wf -> d/gain, MEAN-SUBTRACTED. S_grid(k=0)=0 (this project's own
    # "k=0 is an excluded/improper mode" convention, matching build_p_target_grid/
    # whitened_fourier_coords exactly) forces delta_wf's own k=0 mode to exactly 0 REGARDLESS of
    # ninv_scalar -- in Fourier space this operator is diagonal (ninv is a uniform scalar here, so
    # it commutes with the FFT), delta_wf_hat(k) = S(k)*ninv_tilde/(1+S(k)*ninv_tilde) * d_tilde_hat(k),
    # which -> 1 for every k>0 as ninv_tilde->inf but stays exactly 0 at k=0 where S(0)=0. A random
    # test field's own real-space mean is not exactly zero, so comparing against the RAW target
    # (first attempt, caught on running this) always fails at the ~(mean/rms)^2 level -- not a bug,
    # a direct consequence of the same k=0 exclusion this project relies on elsewhere. Compare
    # against the mean-subtracted target instead.
    d_test = jax.random.normal(key, real_shape, dtype=jnp.float64) * 0.1
    gain = 1.7
    delta_wf_hi, _ = solve_wiener_filter(d_test, S_grid, ninv_scalar=1.0e8, gain=gain, res=res,
                                         boxsize=boxsize, tol=1e-9, max_iter=2000, verbose=False)
    target = d_test / gain
    target_meansub = target - jnp.mean(target)
    rel_hi = float(jnp.linalg.norm(delta_wf_hi - target_meansub) / jnp.linalg.norm(target_meansub))
    ok3 = rel_hi < 1e-3
    print(f"[verify] (3) infinite-SNR -> delta_wf~=d/gain (mean-subtracted): rel diff={rel_hi:.3e}  "
         f"{'PASS' if ok3 else 'FAIL'}", flush=True)

    # (4) zero-SNR limit: delta_wf -> 0
    delta_wf_lo, _ = solve_wiener_filter(d_test, S_grid, ninv_scalar=1.0e-10, gain=gain, res=res,
                                         boxsize=boxsize, tol=1e-9, max_iter=500, verbose=False)
    ok4 = float(jnp.max(jnp.abs(delta_wf_lo))) < 1e-4
    print(f"[verify] (4) zero-SNR -> delta_wf~=0: max|delta_wf|={float(jnp.max(jnp.abs(delta_wf_lo))):.3e}  "
         f"{'PASS' if ok4 else 'FAIL'}", flush=True)

    ok = ok1 and ok2 and ok3 and ok4
    print(f"[verify] {'ALL PASS' if ok else 'SOME FAILED'}", flush=True)
    assert ok, "wiener filter port does not match its own designed limits -- do not trust it"


if __name__ == "__main__":
    verify_wiener_filter()
    print("DONE", flush=True)
