"""A k-DEPENDENT tracer noise model, and the likelihood that uses it.

Why this is now on the critical path. This track's central quantitative result is that phase
retention is governed by the likelihood Fisher per real degree of freedom, and that `F(k) = 1` --
where the likelihood stops dominating the whitened prior's unit curvature -- is the
phase-recoverability ceiling. `F ∝ 1/noise_var` is verified exact over a `1161x` noise span, so
**the ceiling is a property of the NOISE MODEL, not of the forward model.** Everything measured so
far used pure Poisson shot noise, `Var(delta) = 1/(n_bar dx^3)`, i.e. a WHITE `P_eps = 1/n_bar`.
Real tracers are not Poisson: EFT-of-LSS tracer stochasticity carries higher-derivative terms,

        P_eps(k) = P_eps0 + P_eps2 * k^2 + O(k^4)

and both coefficients depart from Poisson for real samples -- `P_eps0 < 1/n_bar` is physical for
massive haloes (exclusion suppresses large-scale stochasticity), and `P_eps2` is fitted rather than
predicted. This module makes the code able to represent either sign, so that when values arrive
nothing but a number changes.

**MEASURED RESULT, which reverses the motivation this file was written under** (see the corrected
conclusion in `main()`): the `F(k)=1` ceiling's LOCATION is ROBUST to the noise model, because
`F(k)` is steep (measured `d lnF/d lnk = -6.31` at the crossing, so `k_cross ~ A^(1/6.31)` under a
uniform noise rescale `A`) and because the crossing sits at `k ~ 0.39` where `(k/k_ref)^2 ~ 0.15`
makes an order-unity `P_eps2` only a ~15% perturbation. A `2x` amplitude error moves the ceiling
`11%`; the `P_eps2` sign ambiguity moves it `~1%`. What the noise model DOES set is per-shell
FIDELITY near the ceiling (a `2x` noise error costs shell 4 `27%` of its retained amplitude). So
`k_max ~ 0.386 h/Mpc` at LRG density is quotable now and does NOT block on a fitted stochasticity
model -- the stochasticity ask is about reconstruction quality, not about reach.

THE LIKELIHOOD. For real-space white noise the existing form is `-0.5*sum_x resid^2 / noise_var`
with `noise_var = P_eps/dx^3`. The correct k-dependent generalization is

        loglik = -0.5 * sum_x  resid(x) * irfftn( rfftn(resid) * invnv(k) )(x),
        invnv(k) = dx^3 / P_eps(k)

which is EXACT rather than an approximation, and needs no explicit Hermitian weight array: by
Plancherel, `sum_x f g = (1/N) sum_{full k} F_k^* G_k`, so with `G_k = F_k * invnv(k)` and `invnv`
real this is `(1/N) sum_{full k} |F_k|^2 invnv(k)` -- the full-`k` sum is taken implicitly by the
`irfftn`, so the `weight = 2 except the kz in {0, Nyquist} planes` bookkeeping that this track had
to get right for the PRIOR is handled here by construction. (That bookkeeping is exactly where an
earlier HMC projection bug lived -- those planes hold Hermitian PAIRS, not self-conjugate modes --
so avoiding a hand-rolled weight array is deliberate, not lazy.)

Verified in `main()`: for constant `P_eps` this reproduces `make_loglik` to machine precision, and
its GRADIENT too (a value-only check would not catch a mis-weighted `irfftn` in the adjoint).
"""
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import TRUE_BIAS


def p_eps_of_k(kmag, n_bar, alpha0=1.0, p_eps2=0.0, k_ref=1.0):
    """`P_eps(k) = alpha0/n_bar + p_eps2 * (k/k_ref)^2 / n_bar`, in `(Mpc/h)^3`.

    Parametrized so every coefficient is a PURE NUMBER relative to Poisson:
      `alpha0 = 1`  -> exactly Poisson at `k -> 0`;  `< 1` is exclusion-suppressed (physical for
                       massive haloes);  `> 1` is super-Poissonian.
      `p_eps2`      -> the higher-derivative coefficient in the SAME Poisson units. POSITIVE means
                       noise GROWS with `k` and the `F(k)=1` ceiling moves DOWN; NEGATIVE means it
                       falls and the ceiling moves UP. `k_ref = 1 h/Mpc` unless stated otherwise.
    Clipped below at a small positive multiple of Poisson so a large negative `p_eps2` cannot make
    the variance non-positive inside the band -- if that clip ever binds, the parameters are
    outside the range where this expansion is valid and the run should be rejected, not rescued.
    """
    p = (alpha0 + p_eps2 * (onp.asarray(kmag) / k_ref) ** 2) / n_bar
    floor = 1e-3 / n_bar
    n_clip = int((p < floor).sum())
    return onp.maximum(p, floor), n_clip


def make_loglik_pnoise(forward, d_target, p_eps, boxsize, res):
    """Gaussian likelihood with a k-dependent noise power `p_eps` (an rfft-shaped array)."""
    dx = boxsize / res
    invnv = jnp.asarray(dx ** 3 / onp.asarray(p_eps))

    def loglik(s_hat):
        resid = forward(s_hat) - d_target
        w = jnp.fft.irfftn(jnp.fft.rfftn(resid) * invnv, s=(res, res, res))
        return -0.5 * jnp.sum(resid * w)

    return loglik


def main():
    n_bar = float(os.environ.get("PN_NBAR", "3e-4"))
    print(f"=== k-dependent noise model, RES={RES}, BOXSIZE={BOXSIZE}, n_bar={n_bar:.1e} ===",
          flush=True)
    dx = BOXSIZE / RES
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = jax.lax.stop_gradient(forward(s_true))
    x_true = s2x(s_true)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))

    # ---- GATE: constant P_eps must reproduce the existing white-noise likelihood exactly ----
    p_const, _ = p_eps_of_k(kmag, n_bar, alpha0=1.0, p_eps2=0.0)
    nv_white = 1.0 / (n_bar * dx ** 3)
    ll_new = make_loglik_pnoise(forward, d_target, p_const, BOXSIZE, RES)
    ll_old = make_loglik(forward, d_target, nv_white)
    rng = onp.random.default_rng(5)
    x_probe = x_true + jnp.asarray(0.3 * (rng.normal(size=x_true.shape)
                                          + 1j * rng.normal(size=x_true.shape)))
    for nm, xp in (("at truth", x_true), ("at a displaced point", x_probe)):
        a, b = float(ll_new(x2s(xp))), float(ll_old(x2s(xp)))
        rel = abs(a - b) / max(abs(b), 1e-300)
        print(f"  [gate] value {nm}: new={a:.12e}  old={b:.12e}  rel={rel:.3e}", flush=True)
    ga = jnp.conj(jax.grad(lambda x: ll_new(x2s(x)))(x_probe))
    gb = jnp.conj(jax.grad(lambda x: ll_old(x2s(x)))(x_probe))
    grel = float(jnp.linalg.norm(ga - gb) / jnp.linalg.norm(gb))
    print(f"  [gate] GRADIENT rel diff = {grel:.3e}   (a value-only check would miss a "
          f"mis-weighted adjoint)", flush=True)
    ok = grel < 1e-12
    print(f"  >>> regression gate {'PASS' if ok else 'FAIL'}", flush=True)

    # ---- what P_eps2's sign does to the F(k)=1 ceiling, at fixed alpha0 --------------------
    # Uses the verified `F ∝ 1/noise_var` scaling: F_new(k) = F_white(k) * P_white / P_eps(k),
    # with F_white(k) taken from this config's own measured shell values (a probe would give the
    # same answer at 100x the cost, and the scaling is exact at zero residual).
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    F_LRG = [2.1176e3, 4.2602e2, 4.8142e1, 1.6706e0, 2.1098e-2]   # measured, white P_eps, n_bar=3e-4
    kc = onp.array([onp.sqrt(k_edges[i] * k_edges[i + 1]) for i in range(5)])
    print(f"\n  effect of P_eps2's SIGN on the F(k)=1 ceiling (alpha0=1, k_ref=1 h/Mpc):",
          flush=True)
    print(f"  {'p_eps2':>9} {'k_cross (h/Mpc)':>16} {'vs white':>10}  note", flush=True)
    base = None
    for p2 in (-0.5, -0.2, -0.05, 0.0, 0.05, 0.2, 0.5, 2.0):
        Fk = onp.array(F_LRG) * (1.0 / n_bar) / ((1.0 + p2 * kc ** 2) / n_bar)
        Fk = onp.where(onp.isfinite(Fk) & (Fk > 0), Fk, 1e-30)
        kx = None
        for i in range(4):
            if Fk[i] >= 1.0 > Fk[i + 1]:
                lf = onp.log(Fk[i + 1] / Fk[i]) / onp.log(kc[i + 1] / kc[i])
                kx = kc[i] * (1.0 / Fk[i]) ** (1.0 / lf) if lf != 0 else kc[i]
                break
        if p2 == 0.0:
            base = kx
        rel = f"{kx/base:9.3f}x" if (kx and base) else "       --"
        note = "noise falls with k -> ceiling UP" if p2 < 0 else (
            "Poisson" if p2 == 0 else "noise grows with k -> ceiling DOWN")
        print(f"  {p2:9.2f} {(f'{kx:.4f}' if kx else 'no crossing'):>16} {rel:>10}  {note}",
              flush=True)
    # ---- CORRECTION to this file's own first conclusion, from its own numbers ------------
    # The first version of this script asserted the ceiling "moves by a factor of a few across a
    # plausible |p_eps2| <~ 0.5". The scan above CONTRADICTS that: the ceiling moves by 1.2%
    # (0.3811 -> 0.3918). Two measured facts explain it and both are worth keeping:
    #   1. the ceiling sits at k ~ 0.386, where (k/k_ref)^2 ~ 0.15, so a k^2 coefficient of order
    #      unity in Poisson units is only a ~15% perturbation to P_eps THERE, not an O(1) one;
    #   2. `F(k)` is STEEP -- the measured `d lnF/d lnk` at the crossing is -6.31 -- so the
    #      crossing location scales as `A^(1/6.31)` under a uniform noise rescale `A`. Verified
    #      against this track's own independent n_bar sweep: 500x more noise predicts a 2.68x
    #      ceiling shift and the sweep measured 2.98x.
    sl = onp.diff(onp.log(onp.array(F_LRG))) / onp.diff(onp.log(kc))
    print(f"\n  measured d lnF/d lnk by shell pair: {['%.2f' % v for v in sl]}", flush=True)
    print(f"  slope at the F=1 crossing = {sl[-1]:.2f}  ->  k_cross ~ A^(1/{abs(sl[-1]):.2f}) "
          f"under a uniform noise rescale A", flush=True)
    print(f"  {'noise x A':>10} {'k_cross':>10} {'vs A=1':>9}", flush=True)
    for A in (0.5, 1.0, 2.0, 10.0, 100.0):
        Fk = onp.array(F_LRG) / A
        kx = None
        for i in range(4):
            if Fk[i] >= 1.0 > Fk[i + 1]:
                lf = onp.log(Fk[i + 1] / Fk[i]) / onp.log(kc[i + 1] / kc[i])
                kx = kc[i] * (1.0 / Fk[i]) ** (1.0 / lf)
                break
        print(f"  {A:10.2f} {kx:10.4f} {kx/0.3858:8.3f}x", flush=True)
    print(f"\n  >>> CORRECTED CONCLUSION. The ceiling's LOCATION is ROBUST to the noise model:\n"
          f"      a 2x error in the stochasticity amplitude moves it 11%, a 10x error 44%, and the\n"
          f"      P_eps2 sign ambiguity ~1%. So `k_cross ~ 0.386 h/Mpc` at LRG density is quotable\n"
          f"      NOW and does not wait on a fitted stochasticity model.\n"
          f"      What the noise model DOES set is per-shell FIDELITY near the ceiling: a 2x noise\n"
          f"      error moves shell 4's retained amplitude F/(1+F) from 0.626 to 0.455 (-27%).\n"
          f"      So ask for the stochasticity parameters to get the RECONSTRUCTION QUALITY right,\n"
          f"      not to get the reach number right -- those are different asks with different\n"
          f"      urgency, and only the second one was on the critical path.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
