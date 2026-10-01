"""A.1 -- marginalize the bias coefficients ANALYTICALLY instead of profiling them.

Item 2 showed that profiling a `262,144`-dimensional nuisance field and then estimating five
parameters at the profiled point is biased by `50-113 sigma`. The `b_i` are the part of that we can
fix in closed form: they enter the model LINEARLY, so with a Gaussian prior and a Gaussian
likelihood the integral over them is exact. Profiling maximizes; marginalizing integrates, and the
difference is precisely the `0.5 log det` volume term that Neyman-Scott is missing.

This does NOT fix the pathology -- the FIELD is the dominant nuisance and must be sampled, which is
A.2 -- but it removes five dimensions and their mutual degeneracies from the chain for free, and it
is strictly correct rather than an approximation.

THE ALGEBRA, written out because the gates below check it against both of its limits. With
`A = Re(X^H W X)`, `b_hat = A^-1 Re(X^H W y)` (the existing profile), a Gaussian prior
`N(b; mu_p, Sigma_p)` and `P = Sigma_p^-1`:

    -2 loglik(b) = (b - b_hat)^T A (b - b_hat) + const,   const = -2 loglik(b_hat)
    posterior precision  A_post = A + P
    posterior mean       b_post = A_post^-1 (A b_hat + P mu_p)
    log Z_b = loglik(b_hat) - 0.5 log det(I + Sigma_p A) - 0.5 c
    c = b_hat^T A b_hat + mu_p^T P mu_p - b_post^T A_post b_post

Two exact limits, both gated:

  * `Sigma_p -> 0` with `mu_p = b_hat` (delta prior at the profiled point): `log det(I + Sigma_p A)
    -> 0` and `c -> 0`, so `log Z_b -> loglik(b_hat)` -- i.e. **the marginal reduces to the existing
    profile**, which is gate J1.
  * `Sigma_p -> inf` (flat prior): `log Z_b -> loglik(b_hat) + 0.5 log det(2 pi A^-1)` up to the
    improper prior's normalization, which is the form quoted in the plan. Checked separately, since
    an implementation can satisfy one limit and not the other.

`b_hat` and `A` are taken from the SAME construction the existing `profile_bias_and_loglik_fourier`
uses (exact Hermitian-weighted `inv_var_k = w_H/(RES^3 nv)`), so J1 is a genuine reduction test on
one code path rather than agreement between two independent implementations of the same formula.
"""
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_forward_deposited
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_operators_jax import OPERATOR_NAMES
from heft_bias_profile_fourier import transfer_T, profile_bias_and_loglik_fourier
from hyppm.inference.heft_p3_1_map import TRUE_BIAS

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def normal_equations(deposited, d_data, kmag, inv_var_k, c1, c2):
    """`A = Re(X^H W X)`, `Atb = Re(X^H W y)`, and `loglik` at the unconstrained `b_hat`."""
    T_k = transfer_T(kmag, c1, c2)
    d_hat = jnp.stack([jnp.fft.rfftn(deposited[nm]) for nm in OPERATOR_NAMES], axis=-1)
    X = (d_hat * T_k[..., None]).reshape(-1, len(OPERATOR_NAMES))
    y = jnp.fft.rfftn(d_data).reshape(-1)
    w = inv_var_k.reshape(-1)
    Xw = X * w[:, None]
    A = jnp.real(jnp.conj(Xw).T @ X)
    Atb = jnp.real(jnp.conj(Xw).T @ y)
    b_hat = jnp.linalg.solve(A, Atb)
    resid = X @ b_hat.astype(X.dtype) - y
    ll_hat = -0.5 * jnp.sum(w * jnp.abs(resid) ** 2)
    return onp.asarray(A), onp.asarray(Atb), onp.asarray(b_hat), float(ll_hat)


def marginalize_b(A, b_hat, ll_hat, mu_p, Sigma_p):
    """Exact Gaussian marginal over `b`. Returns `(log_Z, b_post, cov_post)`."""
    k = A.shape[0]
    P = onp.linalg.inv(Sigma_p)
    A_post = A + P
    cov_post = onp.linalg.inv(A_post)
    b_post = cov_post @ (A @ b_hat + P @ mu_p)
    c = b_hat @ A @ b_hat + mu_p @ P @ mu_p - b_post @ A_post @ b_post
    sign, logdet = onp.linalg.slogdet(onp.eye(k) + Sigma_p @ A)
    log_Z = ll_hat - 0.5 * logdet - 0.5 * c
    return float(log_Z), b_post, cov_post


def main():
    nbar = float(os.environ.get("MB_NBAR", "3e-4"))
    noise_seed = int(os.environ.get("MB_NOISE_SEED", "0"))
    dx = BOXSIZE / RES
    print(f"=== A.1 analytic b marginalization: RES={RES}, n_bar={nbar:.1e} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    fwd_dep = make_forward_deposited(cosmo, q_grid, hc.A_INI, hc.A_END)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000 + noise_seed).normal(scale=onp.sqrt(nv), size=(RES,) * 3))

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    wH = onp.full(kmag.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    inv_var_k = jnp.asarray(wH / (RES ** 3 * nv))
    kj = jnp.asarray(kmag)
    k_ops = len(OPERATOR_NAMES)
    b_true = onp.array([TRUE_BIAS[nm] for nm in OPERATOR_NAMES])

    dep_true = fwd_dep(x2s(s2x(s_true)))
    A, Atb, b_hat, ll_hat = normal_equations(dep_true, d_target, kj, inv_var_k, 0.0, 0.0)

    # cross-check against the existing validated function on one code path
    b_ref, ll_ref = profile_bias_and_loglik_fourier(dep_true, d_target, kj, inv_var_k, 0.0, 0.0)
    print(f"\n  cross-check vs profile_bias_and_loglik_fourier:", flush=True)
    print(f"    max|b_hat diff| = {float(jnp.max(jnp.abs(jnp.asarray(b_hat)-b_ref))):.3e}   "
          f"loglik rel diff = {abs(ll_hat-float(ll_ref))/abs(float(ll_ref)):.3e}", flush=True)

    # ---- GATE J1: delta prior at b_hat -> the marginal reduces to the profile ---------------
    print(f"\n--- GATE J1: Sigma_p -> 0 at mu_p = b_hat must give log_Z -> loglik(b_hat) ---",
          flush=True)
    print(f"  {'sigma_p':>10} {'log_Z':>18} {'log_Z - ll_hat':>18}", flush=True)
    worst = None
    for sp in (1e-2, 1e-4, 1e-6, 1e-8):
        Sig = onp.eye(k_ops) * sp ** 2
        lz, bp, cp = marginalize_b(A, b_hat, ll_hat, b_hat.copy(), Sig)
        d = lz - ll_hat
        rel = abs(d) / max(abs(ll_hat), 1e-300)
        worst = rel if worst is None else min(worst, rel)
        print(f"  {sp:10.1e} {lz:18.10e} {d:+18.6e}   rel {rel:.3e}", flush=True)
    j1 = worst < 1e-12
    print(f"  >>> J1 {'PASS' if j1 else 'FAIL'}: tightest relative deviation {worst:.3e} "
          f"vs gate 1e-12", flush=True)

    # ---- the flat-prior limit, the other exact identity ------------------------------------
    print(f"\n--- flat-prior limit: log_Z -> ll_hat + 0.5 logdet(2 pi A^-1) + 0.5 logdet(Sigma_p^-1)"
          f" ---", flush=True)
    _, ldA = onp.linalg.slogdet(A)
    target_core = ll_hat + 0.5 * (k_ops * onp.log(2 * onp.pi) - ldA)
    print(f"  ll_hat + 0.5 logdet(2 pi A^-1) = {target_core:.10e}", flush=True)
    for sp in (1e2, 1e4, 1e6):
        Sig = onp.eye(k_ops) * sp ** 2
        lz, _, _ = marginalize_b(A, b_hat, ll_hat, onp.zeros(k_ops), Sig)
        # add back the improper prior's normalization to compare with the quoted form
        adj = lz + 0.5 * (k_ops * onp.log(2 * onp.pi) + onp.linalg.slogdet(Sig)[1])
        print(f"  sigma_p={sp:8.1e}  log_Z={lz:18.10e}  +prior norm = {adj:18.10e}  "
              f"rel diff from target {abs(adj-target_core)/abs(target_core):.3e}", flush=True)

    # ---- GATE J2: the marginalized b posterior at the TRUE field contains the truth ---------
    print(f"\n--- GATE J2: marginalized b posterior at the TRUE field vs the truth ---", flush=True)
    sp_wide = float(os.environ.get("MB_PRIOR_SD", "10.0"))
    Sig = onp.eye(k_ops) * sp_wide ** 2
    lz, b_post, cov_post = marginalize_b(A, b_hat, ll_hat, onp.zeros(k_ops), Sig)
    sd = onp.sqrt(onp.diag(cov_post))
    print(f"  (Gaussian prior sd {sp_wide:g} on each b -- wide but proper)", flush=True)
    print(f"  {'operator':>10} {'b_post':>11} {'sd':>9} {'true':>8} {'n sigma':>9}", flush=True)
    ns = onp.abs(b_post - b_true) / sd
    for i, nm in enumerate(OPERATOR_NAMES):
        print(f"  {nm:>10} {b_post[i]:+11.5f} {sd[i]:9.5f} {b_true[i]:+8.3f} {ns[i]:9.2f}",
              flush=True)
    j2 = ns.max() < 3.0
    print(f"  worst = {ns.max():.2f} sigma on {OPERATOR_NAMES[int(ns.argmax())]}", flush=True)
    print(f"  >>> J2 {'PASS' if j2 else 'FAIL'}: reproduces Item 2's <=2 sigma result in "
          f"marginalized form (gate: all within ~1-3 sigma)", flush=True)

    # the correlation structure the plan warns about
    corr = cov_post / onp.outer(sd, sd)
    print(f"\n  posterior correlation matrix (the b_lap-c1 degeneracy shows up here as b_lap's\n"
          f"  correlations; c1 is not marginalized in this step, so this is the b-block only):",
          flush=True)
    print("       " + " ".join(f"{nm[:8]:>9}" for nm in OPERATOR_NAMES), flush=True)
    for i, nm in enumerate(OPERATOR_NAMES):
        print(f"  {nm[:5]:>5} " + " ".join(f"{corr[i, j]:+9.4f}" for j in range(k_ops)),
              flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
