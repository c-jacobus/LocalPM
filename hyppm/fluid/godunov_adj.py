"""Hand-written adjoint of the Godunov sweep (MUSCL-Hancock + HLLC + dual energy). 2026-11-21. FLUID_RESULTS sec 10.

The sweep (godunov.sweep_lean) is a chain of POINTWISE blocks joined by STENCIL shifts along the sweep axis:

    B1  U -> W                      primitives (rho, v_n, v_t1, v_t2, P, s), dual-energy pressure, floors        (per cell)
        dl = W - S+ W,  dr = S- W - W                                                                           (stencil)
    B2  (W, dl, dr) -> (L, Rm)      limiter, Hancock predictor, face extrapolation, floors                       (per cell)
        R = S- Rm                                                                                               (stencil)
    B3  (L, R) -> F                 HLLC flux (upwind side of the contact first, one star state)                 (per face)
        dF = F - S+ F                                                                                           (stencil)
    B4  (U, dF) -> U'               conservative update + entropy re-sync                                       (per cell)

(S+ f = roll(f, +1), S- f = roll(f, -1) along the axis.) The adjoint is written by hand in that order -- transposes of the
shifts explicitly (S+^T = S-), nothing kept from the forward pass but the INPUT state; each block's local Jacobian is applied
with jax.vjp of that block alone (an elementwise function, so its transpose fuses into a few kernels and its residuals live only
inside one block). Exactly the gradient of sweep_lean (gated to float64 roundoff); what changes is memory and kernel count.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from . import godunov as gd


_POW = [lambda x, g: x ** g]                                    # replaced by exp(g log x) inside Pallas kernels (x >= floors > 0)


def _pw(x, g):
    return _POW[0](x, g)


def _roll(f, sh, ax):
    return jnp.roll(f, sh, axis=ax)


def _b1(U, a, hp):
    g = hp.gamma
    rho = jnp.maximum(U[0], gd.RHO_MIN)
    vel = [U[1] / rho, U[2] / rho, U[3] / rho]
    ke = 0.5 * rho * (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
    eint = U[4] - ke
    if hp.dual_energy:
        P = jnp.where(eint > gd.ETA1 * U[4], (g - 1.0) * eint, jnp.maximum(U[5] / rho, 0.0) * _pw(rho, g))
    else:
        P = (g - 1.0) * eint
    P = jnp.maximum(P, gd.P_MIN)
    n, t1, t2 = (i - 1 for i in gd._PERM[a])
    return (rho, vel[n], vel[t1], vel[t2], P, P / _pw(rho, g))


def _b2(W, dl, dr, lam, hp):
    g = hp.gamma
    D = [gd._limit(dl[i], dr[i], hp.limiter, W[i]) for i in range(6)]
    r_, u_ = W[0], W[1]
    h = 0.5 * lam
    Wc = [W[0] - h * (u_ * D[0] + r_ * D[1]),
          W[1] - h * (u_ * D[1] + D[4] / r_),
          W[2] - h * (u_ * D[2]),
          W[3] - h * (u_ * D[3]),
          W[4] - h * (g * W[4] * D[1] + u_ * D[4]),
          W[5] - h * (u_ * D[5])]
    L = [Wc[i] + 0.5 * D[i] for i in range(6)]
    Rm = [Wc[i] - 0.5 * D[i] for i in range(6)]
    for X in (L, Rm):                                            # floors are pointwise, so they commute with the shift
        X[0] = jnp.maximum(X[0], gd.RHO_MIN)
        X[4] = jnp.maximum(X[4], gd.P_MIN)
    return tuple(L), tuple(Rm)


def _b3(L, R, hp):
    g = hp.gamma
    rL, uL, pL = L[0], L[1], L[4]
    rR, uR, pR = R[0], R[1], R[4]
    cL, cR = jnp.sqrt(g * pL / rL), jnp.sqrt(g * pR / rR)
    SL = jnp.minimum(uL - cL, uR - cR)
    SR = jnp.maximum(uL + cL, uR + cR)
    tol = 1e-4 * (cL + cR + jnp.abs(uL) + jnp.abs(uR))
    den = rL * (SL - uL) - rR * (SR - uR)
    Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / gd._clamp(den, tol * (rL + rR))
    left = Ss >= 0
    K = [jnp.where(left, L[i], R[i]) for i in range(6)]
    SK = jnp.where(left, SL, SR)
    rK, uK, t1K, t2K, pK, sK = K
    EK = pK / (g - 1) + 0.5 * rK * (uK ** 2 + t1K ** 2 + t2K ** 2)
    mK = rK * uK
    FK = [mK, mK * uK + pK, mK * t1K, mK * t2K, (EK + pK) * uK, mK * sK]
    UK = [rK, mK, rK * t1K, rK * t2K, EK, rK * sK]
    f = rK * (SK - uK) / gd._clamp(SK - Ss, tol)
    Us = [f, f * Ss, f * t1K, f * t2K, f * (EK / rK + (Ss - uK) * (Ss + pK / (rK * gd._clamp(SK - uK, tol)))), f * sK]
    sup = (SL >= 0) | (SR <= 0)
    return tuple(jnp.where(sup, FK[i], FK[i] + SK * (Us[i] - UK[i])) for i in range(6))


def _b4(U, dF, lam, a, hp):
    g = hp.gamma
    rows = gd._PERM[a]
    new = [U[0] - lam * dF[0], None, None, None, U[4] - lam * dF[4], U[5] - lam * dF[5]]
    new[rows[0]] = U[rows[0]] - lam * dF[1]
    new[rows[1]] = U[rows[1]] - lam * dF[2]
    new[rows[2]] = U[rows[2]] - lam * dF[3]
    if hp.dual_energy:
        r2 = jnp.maximum(new[0], gd.RHO_MIN)
        ke2 = 0.5 * (new[1] ** 2 + new[2] ** 2 + new[3] ** 2) / r2
        e2 = new[4] - ke2
        trust = e2 > gd.ETA1 * new[4]
        P2 = jnp.maximum(jnp.where(trust, (g - 1.0) * e2, jnp.maximum(new[5] / r2, 0.0) * _pw(r2, g)), gd.P_MIN)
        new[5] = r2 * (P2 / _pw(r2, g))
        new[4] = jnp.where(trust, new[4], ke2 + P2 / (g - 1))
    return jnp.stack(new)


def _b4_list(U, dF, lam, a, hp):
    g = hp.gamma
    rows = gd._PERM[a]
    new = [U[0] - lam * dF[0], None, None, None, U[4] - lam * dF[4], U[5] - lam * dF[5]]
    new[rows[0]] = U[rows[0]] - lam * dF[1]
    new[rows[1]] = U[rows[1]] - lam * dF[2]
    new[rows[2]] = U[rows[2]] - lam * dF[3]
    if hp.dual_energy:
        r2 = jnp.maximum(new[0], gd.RHO_MIN)
        ke2 = 0.5 * (new[1] ** 2 + new[2] ** 2 + new[3] ** 2) / r2
        e2 = new[4] - ke2
        trust = e2 > gd.ETA1 * new[4]
        P2 = jnp.maximum(jnp.where(trust, (g - 1.0) * e2, jnp.maximum(new[5] / r2, 0.0) * _pw(r2, g)), gd.P_MIN)
        new[5] = r2 * (P2 / _pw(r2, g))
        new[4] = jnp.where(trust, new[4], ke2 + P2 / (g - 1))
    return tuple(new)


def _forward(U, dt, a, hp):
    lam = dt / hp.dx
    W = _b1(U, a, hp)
    dl = tuple(w - _roll(w, 1, a) for w in W)
    dr = tuple(_roll(w, -1, a) - w for w in W)
    L, Rm = _b2(W, dl, dr, lam, hp)
    R = tuple(_roll(r, -1, a) for r in Rm)
    F = _b3(L, R, hp)
    dF = tuple(f - _roll(f, 1, a) for f in F)
    return _b4(U, dF, lam, a, hp)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def sweep_adj(U, dt, a, hp):
    """= godunov.sweep_lean(U, dt, a, hp), with the hand-written reverse pass below."""
    return _forward(U, dt, a, hp)


def _fwd(U, dt, a, hp):
    return _forward(U, dt, a, hp), (U, dt)


def _bwd(a, hp, res, gout):
    U, dt = res
    lam = dt / hp.dx
    W, vjp1 = jax.vjp(lambda U_: _b1(U_, a, hp), U)
    dl = tuple(w - _roll(w, 1, a) for w in W)
    dr = tuple(_roll(w, -1, a) - w for w in W)
    (L, Rm), vjp2 = jax.vjp(lambda W_, dl_, dr_: _b2(W_, dl_, dr_, lam, hp), W, dl, dr)
    R = tuple(_roll(r, -1, a) for r in Rm)
    F, vjp3 = jax.vjp(lambda L_, R_: _b3(L_, R_, hp), L, R)
    dF = tuple(f - _roll(f, 1, a) for f in F)
    _, vjp4 = jax.vjp(lambda U_, dF_: _b4(U_, dF_, lam, a, hp), U, dF)
    gU4, gdF = vjp4(gout)
    gF = tuple(d - _roll(d, -1, a) for d in gdF)                 # (I - S+)^T = I - S-
    gL, gR = vjp3(gF)
    gRm = tuple(_roll(r, 1, a) for r in gR)                      # S-^T = S+
    gW, gdl, gdr = vjp2((gL, gRm))
    gW = tuple(gW[i] + gdl[i] - _roll(gdl[i], -1, a) + _roll(gdr[i], 1, a) - gdr[i] for i in range(6))
    (gU1,) = vjp1(gW)
    return gU1 + gU4, jnp.zeros_like(dt)


sweep_adj.defvjp(_fwd, _bwd)


# ------------------------------------------------------------------ stencil-local form: one pointwise function of 5 shifted states

def _G(Um2, Um1, U0, Up1, Up2, lam, a, hp):
    """new state of cell i from U at i-2 .. i+2 (each (6, ...)): both face fluxes computed locally (each face twice across
    neighbouring cells -- in registers, against one read of the state)."""
    W = [_b1(u, a, hp) for u in (Um2, Um1, U0, Up1, Up2)]       # cells i-2 .. i+2

    def faces(j):                                               # (L, Rm) of cell j (index into W, 1..3)
        dl = tuple(W[j][v] - W[j - 1][v] for v in range(6))
        dr = tuple(W[j + 1][v] - W[j][v] for v in range(6))
        return _b2(W[j], dl, dr, lam, hp)

    Lm1, _ = faces(1)                                            # cell i-1: its right-face state L
    L0, Rm0 = faces(2)                                           # cell i: left-face state Rm (= R of face i-1/2), right L
    _, Rmp1 = faces(3)                                           # cell i+1: its left-face state
    Fm = _b3(Lm1, Rm0, hp)                                       # face i - 1/2
    Fp = _b3(L0, Rmp1, hp)                                       # face i + 1/2
    dF = tuple(Fp[v] - Fm[v] for v in range(6))
    return _b4(U0, dF, lam, a, hp)


def _shifts(U, a):
    ax = a + 1
    return (jnp.roll(U, 2, axis=ax), jnp.roll(U, 1, axis=ax), U, jnp.roll(U, -1, axis=ax), jnp.roll(U, -2, axis=ax))


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def sweep_local(U, dt, a, hp):
    """= sweep_lean, written as one pointwise function of the 5 shifted states (fusable into one kernel); hand-written adjoint:
    one pointwise VJP of _G, then the shifted cotangents rolled back and summed (shift^T = opposite shift)."""
    return _G(*_shifts(U, a), dt / hp.dx, a, hp)


def _lfwd(U, dt, a, hp):
    return sweep_local(U, dt, a, hp), (U, dt)


def _lbwd(a, hp, res, gout):
    U, dt = res
    lam = dt / hp.dx
    _, vjp = jax.vjp(lambda *S: _G(*S, lam, a, hp), *_shifts(U, a))
    gm2, gm1, g0, gp1, gp2 = vjp(gout)
    ax = a + 1
    gU = g0 + jnp.roll(gm1, -1, axis=ax) + jnp.roll(gm2, -2, axis=ax) + jnp.roll(gp1, 1, axis=ax) + jnp.roll(gp2, 2, axis=ax)
    return gU, jnp.zeros_like(dt)


sweep_local.defvjp(_lfwd, _lbwd)
