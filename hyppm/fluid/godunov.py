"""Godunov grid hydrodynamics on the static mesh: MUSCL-Hancock + HLLC, dimensionally split (Strang), dual energy. 2026-11-21.

Option A of documentation/FLUID_RESULTS.md sec 7, upgraded to a Riemann solver after option D (PM hydro) lost to DiffHydro at
shock fronts (sec 8). Same method class as DiffHydro (arXiv:2512.13403: unsplit MUSCL + HLLC + RK2), chosen differently for
speed: DIMENSIONALLY SPLIT MUSCL-Hancock does one flux evaluation per axis sweep at a per-axis Courant number ~0.8, against
unsplit RK2's two evaluations at 0.4 over the SUM of the axes -- ~2.5x fewer flux evaluations per unit time.

State: U = (rho, rho v_x, rho v_y, rho v_z, E, rho s), shape (6, *mesh), periodic; s = P / rho^gamma is the entropy (dual energy:
cold, high-Mach flow takes P from s where the thermal energy is < ETA1 of the total -- the E - KE cancellation is noise there --
and s is re-synchronised from E everywhere E is trusted, so shocks raise it).

Sweep along axis a (Toro ch. 14):
  primitives W = (rho, v_n, v_t1, v_t2, P, s); limited slopes (van Leer by default, "mc", "minmod");
  Hancock half-step predictor in primitive form; HLLC flux (Davis wave speeds, as DiffHydro); s advected with the mass flux
  (upwind in the contact speed); conservative update.
Step: sweeps x, y, z with dt, then z, y, x with dt (a Strang pair = 2 dt, second order). `run` is a scan over pairs with the
two-level (sqrt) checkpoint of pmhydro, so gradients store ~2 sqrt(n) states.
Positivity: rho and P floored (RHO_MIN, P_MIN) at the primitive conversion only; every division is guarded so the gradient is
finite at the floors.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

RHO_MIN = 1e-10
P_MIN = 1e-14
ETA1 = 1e-3            # use the entropy pressure where (E - KE) < ETA1 * E
LEAN = True            # strang_pair uses sweep_lean (fused-friendly rewrite, equal to roundoff); False = the reference `sweep`
SWEEP_ADJ = True       # strang_pair uses godunov_adj.sweep_adj = sweep_lean with the HAND-WRITTEN reverse pass (sec 10)
SWEEP_PALLAS = "auto"  # "auto": the Pallas (Triton) forward + hand-written reverse kernels (godunov_pallas.sweep_pallas) when the
                       # backend is a GPU and the state float32 -- 4x / 3x faster forward / gradient per sweep at 256^3 (sec 10);
                       # "0" never, "1" always


class GodunovParams(NamedTuple):
    shape: tuple
    dx: float
    gamma: float = 5.0 / 3.0
    limiter: str = "vanleer"
    dual_energy: bool = True


SLOPE_REL = 1e-6       # slopes below SLOPE_REL x |value| are roundoff: treated as zero by every limiter (sec 10: otherwise the
                       # limiter's kink sits exactly where float32 roundoff lands, and two exact implementations of the SAME
                       # gradient disagree by O(1) -- XLA and the Pallas kernel did, in cold gas, P ~ 1e-6, dl ~ 1e-13)


def _limit(dl, dr, kind, scale=None):
    if scale is not None:
        tiny = SLOPE_REL * jnp.abs(scale)
        dl = jnp.where(jnp.abs(dl) > tiny, dl, 0.0)
        dr = jnp.where(jnp.abs(dr) > tiny, dr, 0.0)
    if kind == "minmod":
        return jnp.where(dl * dr > 0, jnp.sign(dl) * jnp.minimum(jnp.abs(dl), jnp.abs(dr)), 0.0)
    if kind == "mc":
        return jnp.where(dl * dr > 0, jnp.sign(dl) * jnp.minimum(jnp.minimum(2 * jnp.abs(dl), 2 * jnp.abs(dr)),
                                                                 0.5 * jnp.abs(dl + dr)), 0.0)
    prod = dl * dr                                               # van Leer: 2 dl dr / (dl + dr) where same sign
    den = dl + dr
    ok = prod > 1e-30   # not > 0: its derivative has 1 / den^2, which UNDERFLOWS in float32 for |dl|, |dr| ~ 1e-20 (prod > 0
                        # still) -> inf -> NaN gradients (FLUID_RESULTS sec 9); prod > 1e-30 keeps den^2 >= 4e-30 (normal)
    return jnp.where(ok, 2.0 * prod / jnp.where(ok, den, 1.0), 0.0)


def prim(U, hp: GodunovParams):
    """conservative -> primitive (rho, vx, vy, vz, P, s) with floors and the dual-energy pressure choice."""
    g = hp.gamma
    rho = jnp.maximum(U[0], RHO_MIN)
    v = U[1:4] / rho
    ke = 0.5 * rho * jnp.sum(v ** 2, 0)
    eint = U[4] - ke
    s = U[5] / rho
    if hp.dual_energy:
        PE = (g - 1.0) * eint
        PS = jnp.maximum(s, 0.0) * rho ** g
        P = jnp.where(eint > ETA1 * U[4], PE, PS)
    else:
        P = (g - 1.0) * eint
    P = jnp.maximum(P, P_MIN)
    return rho, v, P, P / rho ** g


def cons(rho, v, P, s, hp: GodunovParams):
    return jnp.concatenate([rho[None], rho[None] * v, (P / (hp.gamma - 1.0) + 0.5 * rho * jnp.sum(v ** 2, 0))[None],
                            (rho * s)[None]])


def from_primitive(rho, v, P, hp: GodunovParams):
    return cons(rho, v, P, P / rho ** hp.gamma, hp)


def _clamp(d, tol):
    """d with |d| >= tol (sign kept): keeps the UNSELECTED branches of the HLLC `where` finite, so their zero cotangent never
    meets an infinite local derivative (0 * inf = NaN was the float32 gradient failure, FLUID_RESULTS sec 9)."""
    return jnp.where(jnp.abs(d) > tol, d, jnp.where(d >= 0, tol, -tol))


def _hllc(WL, WR, g):
    """WL, WR = (rho, vn, vt1, vt2, P, s) at the faces -> flux of (rho, m_n, m_t1, m_t2, E, rho s)."""
    rL, uL, t1L, t2L, pL, sL_ = WL
    rR, uR, t1R, t2R, pR, sR_ = WR
    cL = jnp.sqrt(g * pL / rL)
    cR = jnp.sqrt(g * pR / rR)
    EL = pL / (g - 1) + 0.5 * rL * (uL ** 2 + t1L ** 2 + t2L ** 2)
    ER = pR / (g - 1) + 0.5 * rR * (uR ** 2 + t1R ** 2 + t2R ** 2)
    SL = jnp.minimum(uL - cL, uR - cR)
    SR = jnp.maximum(uL + cL, uR + cR)
    tol = 1e-4 * (cL + cR + jnp.abs(uL) + jnp.abs(uR))           # speed scale of this face
    den = rL * (SL - uL) - rR * (SR - uR)                         # <= -(rL cL + rR cR) < 0
    Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / _clamp(den, tol * (rL + rR))

    def flux(r, u, t1, t2, p, E, s):
        m = r * u
        return jnp.stack([m, m * u + p, m * t1, m * t2, (E + p) * u, m * s])

    def ustate(r, u, t1, t2, p, E, s):
        return jnp.stack([r, r * u, r * t1, r * t2, E, r * s])

    def star(r, u, t1, t2, p, E, s, S):
        f = r * (S - u) / _clamp(S - Ss, tol)
        return jnp.stack([f, f * Ss, f * t1, f * t2, f * (E / r + (Ss - u) * (Ss + p / (r * _clamp(S - u, tol)))), f * s])

    FL = flux(rL, uL, t1L, t2L, pL, EL, sL_)
    FR = flux(rR, uR, t1R, t2R, pR, ER, sR_)
    FsL = FL + SL * (star(rL, uL, t1L, t2L, pL, EL, sL_, SL) - ustate(rL, uL, t1L, t2L, pL, EL, sL_))
    FsR = FR + SR * (star(rR, uR, t1R, t2R, pR, ER, sR_, SR) - ustate(rR, uR, t1R, t2R, pR, ER, sR_))
    return jnp.where(SL >= 0, FL, jnp.where(Ss >= 0, FsL, jnp.where(SR > 0, FsR, FR)))


_PERM = {0: (1, 2, 3), 1: (2, 3, 1), 2: (3, 1, 2)}            # (normal, t1, t2) momentum rows for each sweep axis


def sweep(U, dt, a, hp: GodunovParams):
    """one MUSCL-Hancock + HLLC update of U along axis a (array axis a + 1 of U; a of the fields)."""
    g = hp.gamma
    lam = dt / hp.dx
    rho, v, P, s = prim(U, hp)
    n, t1, t2 = (i - 1 for i in _PERM[a])
    W = jnp.stack([rho, v[n], v[t1], v[t2], P, s])
    dl = W - jnp.roll(W, 1, axis=a + 1)
    dr = jnp.roll(W, -1, axis=a + 1) - W
    D = _limit(dl, dr, hp.limiter, W)
    r_, u_, P_ = W[0], W[1], W[4]
    # Hancock predictor: W -= (lam / 2) A(W) D   (primitive Euler Jacobian along the normal)
    pred = jnp.stack([u_ * D[0] + r_ * D[1],
                      u_ * D[1] + D[4] / r_,
                      u_ * D[2],
                      u_ * D[3],
                      g * P_ * D[1] + u_ * D[4],
                      u_ * D[5]])
    Wc = W - 0.5 * lam * pred
    WLf = Wc + 0.5 * D                                           # state at face i + 1/2 from cell i
    WRf = jnp.roll(Wc - 0.5 * D, -1, axis=a + 1)                 # ... from cell i + 1
    WLf = WLf.at[0].set(jnp.maximum(WLf[0], RHO_MIN)).at[4].set(jnp.maximum(WLf[4], P_MIN))
    WRf = WRf.at[0].set(jnp.maximum(WRf[0], RHO_MIN)).at[4].set(jnp.maximum(WRf[4], P_MIN))
    F = _hllc(WLf, WRf, g)                                       # rows (rho, m_n, m_t1, m_t2, E, rho s)
    dF = F - jnp.roll(F, 1, axis=a + 1)
    upd = jnp.zeros_like(U)
    upd = upd.at[0].set(dF[0]).at[_PERM[a][0]].set(dF[1]).at[_PERM[a][1]].set(dF[2]).at[_PERM[a][2]].set(dF[3])
    upd = upd.at[4].set(dF[4]).at[5].set(dF[5])
    U = U - lam * upd
    if hp.dual_energy:                                           # re-sync the entropy where the energy is trusted
        rho2, v2, P2, s2 = prim(U, hp)
        U = U.at[5].set(rho2 * s2)
        eint = U[4] - 0.5 * rho2 * jnp.sum(v2 ** 2, 0)
        U = U.at[4].set(jnp.where(eint > ETA1 * U[4], U[4], 0.5 * rho2 * jnp.sum(v2 ** 2, 0) + P2 / (g - 1)))
    return U


def sweep_lean(U, dt, a, hp: GodunovParams):
    """`sweep` rewritten for XLA fusion (same mathematics, equal to roundoff -- gated in FLUID_RESULTS sec 9): primitives as
    separate arrays (no stacking), an HLLC that selects the upwind side of the contact FIRST and builds one star state (one
    flux vector instead of four), the entropy re-sync inline from the updated variables (no second primitive pass), one stack
    at the end."""
    g = hp.gamma
    lam = dt / hp.dx
    ax = a
    rho = jnp.maximum(U[0], RHO_MIN)
    m = [U[1], U[2], U[3]]
    vel = [mi / rho for mi in m]
    ke = 0.5 * rho * (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
    eint = U[4] - ke
    if hp.dual_energy:
        P = jnp.where(eint > ETA1 * U[4], (g - 1.0) * eint, jnp.maximum(U[5] / rho, 0.0) * rho ** g)
    else:
        P = (g - 1.0) * eint
    P = jnp.maximum(P, P_MIN)
    s = P / rho ** g
    n, t1, t2 = (i - 1 for i in _PERM[a])
    W = [rho, vel[n], vel[t1], vel[t2], P, s]
    roll = lambda f, sh: jnp.roll(f, sh, axis=ax)
    D = [_limit(w - roll(w, 1), roll(w, -1) - w, hp.limiter, w) for w in W]
    r_, u_ = W[0], W[1]
    h = 0.5 * lam
    Wc = [W[0] - h * (u_ * D[0] + r_ * D[1]),
          W[1] - h * (u_ * D[1] + D[4] / r_),
          W[2] - h * (u_ * D[2]),
          W[3] - h * (u_ * D[3]),
          W[4] - h * (g * W[4] * D[1] + u_ * D[4]),
          W[5] - h * (u_ * D[5])]
    L = [Wc[i] + 0.5 * D[i] for i in range(6)]
    R = [roll(Wc[i] - 0.5 * D[i], -1) for i in range(6)]
    L[0] = jnp.maximum(L[0], RHO_MIN); R[0] = jnp.maximum(R[0], RHO_MIN)
    L[4] = jnp.maximum(L[4], P_MIN); R[4] = jnp.maximum(R[4], P_MIN)
    rL, uL, pL = L[0], L[1], L[4]
    rR, uR, pR = R[0], R[1], R[4]
    cL, cR = jnp.sqrt(g * pL / rL), jnp.sqrt(g * pR / rR)
    SL = jnp.minimum(uL - cL, uR - cR)
    SR = jnp.maximum(uL + cL, uR + cR)
    tol = 1e-4 * (cL + cR + jnp.abs(uL) + jnp.abs(uR))
    den = rL * (SL - uL) - rR * (SR - uR)
    Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / _clamp(den, tol * (rL + rR))
    left = Ss >= 0
    K = [jnp.where(left, L[i], R[i]) for i in range(6)]
    SK = jnp.where(left, SL, SR)
    rK, uK, t1K, t2K, pK, sK = K
    EK = pK / (g - 1) + 0.5 * rK * (uK ** 2 + t1K ** 2 + t2K ** 2)
    mK = rK * uK
    FK = [mK, mK * uK + pK, mK * t1K, mK * t2K, (EK + pK) * uK, mK * sK]
    UK = [rK, mK, rK * t1K, rK * t2K, EK, rK * sK]
    f = rK * (SK - uK) / _clamp(SK - Ss, tol)
    Us = [f, f * Ss, f * t1K, f * t2K, f * (EK / rK + (Ss - uK) * (Ss + pK / (rK * _clamp(SK - uK, tol)))), f * sK]
    sup = (SL >= 0) | (SR <= 0)                                  # supersonic: the upwind side's own flux
    F = [jnp.where(sup, FK[i], FK[i] + SK * (Us[i] - UK[i])) for i in range(6)]
    dF = [Fi - roll(Fi, 1) for Fi in F]
    rows = _PERM[a]
    new = [U[0] - lam * dF[0], None, None, None, U[4] - lam * dF[4], U[5] - lam * dF[5]]
    new[rows[0]] = U[rows[0]] - lam * dF[1]
    new[rows[1]] = U[rows[1]] - lam * dF[2]
    new[rows[2]] = U[rows[2]] - lam * dF[3]
    if hp.dual_energy:                                           # inline re-sync (same rule as prim() + sweep's old block)
        r2 = jnp.maximum(new[0], RHO_MIN)
        ke2 = 0.5 * (new[1] ** 2 + new[2] ** 2 + new[3] ** 2) / r2
        e2 = new[4] - ke2
        trust = e2 > ETA1 * new[4]
        P2 = jnp.maximum(jnp.where(trust, (g - 1.0) * e2, jnp.maximum(new[5] / r2, 0.0) * r2 ** g), P_MIN)
        new[5] = r2 * (P2 / r2 ** g)
        new[4] = jnp.where(trust, new[4], ke2 + P2 / (g - 1))
    return jnp.stack(new)


def strang_pair(U, dt, hp: GodunovParams, remat_sweeps=True):
    """x y z then z y x, each with dt: advances 2 dt, second order. remat_sweeps: checkpoint every sweep, so a reverse pass holds
    one sweep's intermediates at a time instead of six (the 256^3 gradient needed a 55 GiB block without it)."""
    use_pallas = SWEEP_PALLAS == "1" or (SWEEP_PALLAS == "auto" and jax.default_backend() == "gpu" and U.dtype == jnp.float32)
    if use_pallas:
        from .godunov_pallas import sweep_pallas
        sw = sweep_pallas
    elif SWEEP_ADJ:
        from .godunov_adj import sweep_adj                       # custom VJP: keeps only its input, no per-sweep remat needed
        sw = sweep_adj
    else:
        base = sweep_lean if LEAN else sweep
        sw = jax.checkpoint(base, static_argnums=(2, 3)) if remat_sweeps else base
    for a in (0, 1, 2):
        if hp.shape[a] > 1:
            U = sw(U, dt, a, hp)
    for a in (2, 1, 0):
        if hp.shape[a] > 1:
            U = sw(U, dt, a, hp)
    return U


def max_signal(U, hp: GodunovParams):
    rho, v, P, _ = prim(U, hp)
    c = jnp.sqrt(hp.gamma * P / rho)
    return jnp.max(jnp.max(jnp.abs(v), 0) + c)


def cfl_dt(U, hp: GodunovParams, cfl=0.8):
    return float(cfl * hp.dx / float(max_signal(U, hp)))


def run(U, dts, hp: GodunovParams, checkpoint="sqrt"):
    """dts: per Strang PAIR, each pair advances 2 dt. Returns (U, Courant number per pair). sqrt checkpointing as pmhydro."""
    dts = jnp.asarray(dts, U.dtype)

    def step(U, dt):
        cour = jax.lax.stop_gradient(dt * max_signal(U, hp) / hp.dx)
        return strang_pair(U, dt, hp), cour

    if checkpoint == "sqrt":
        n = int(dts.shape[0])
        B = max(1, int(math.ceil(math.sqrt(n))))
        K = -(-n // B)
        dtb = jnp.concatenate([dts, jnp.zeros((K * B - n,), dts.dtype)]).reshape(K, B)
        inner = jax.checkpoint(step)

        @jax.checkpoint
        def block(U, row):
            return jax.lax.scan(inner, U, row)

        U, cour = jax.lax.scan(block, U, dtb)
        return U, cour.reshape(-1)[:n]
    body = jax.checkpoint(step) if checkpoint else step
    return jax.lax.scan(body, U, dts)
