"""Radiative cooling + photo-heating of the primordial gas (opt-in, FluidSubgrid.cooling). 2026-11-21. FLUID_RESULTS sec 14.

Rates: Katz, Weinberg & Hernquist (1996, KWH96) Table 1 (H, He; collisional excitation / ionisation, recombination, dielectronic,
free-free) in ionisation equilibrium with an optional photo-ionising background (KWH96 eqs. 33-38), plus Compton cooling off the
CMB (applied analytically per step). Y = 0.24, no metals.

The equilibrium is tabulated ONCE on the host (numpy) on a (Gamma_12, n_H, T) grid -- Gamma_12 = Gamma_HI / 1e-12 s^-1, with the
other species' rates in FIXED ratios to it (an HM12-like spectral shape, approximate, below) -- as log10 of the heating and cooling
rates per n_H^2. The per-cell Gamma comes from the caller: a homogeneous UVB amplitude Gamma_UVB(z) inside ionised regions
(reionization.py's bubble field), or the convolution radiative transfer of reionization.py.

Integration (per BullFrog step, operator-split after the kick): implicit Euler in the specific energy over the step's cosmic time,
    u1 = u0 + dt (H(n, T1) - C(n, T1)) / rho_b,
solved by bisection in log T (robust for any stiffness: a step much longer than t_cool lands on the equilibrium) followed by ONE
Newton step from the bisection root with the root's gradient stopped -- the implicit-function-theorem gradient, so the result is
differentiable in (rho, u0, Gamma) although bisection itself is not.

Floor: a Jeans pressure floor (Truelove et al. 1997) T >= T_J = G rho_tot (N_J dx_phys)^2 mu m_p / (gamma pi k_B), rho_tot =
rho_gas / f_b, so cooled gas cannot collapse below N_J cells -- the grid analogue of an effective equation of state. At dx = 0.1
Mpc/h comoving it binds at T ~ 1e5 K x (1 + delta) / 1000 for N_J = 1 at z = 0: this mesh cannot hold galaxies, only cooled halo
gas down to its own Jeans scale.
"""
from __future__ import annotations

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name
import numpy as onp

KB, MP, G_CGS = 1.380649e-16, 1.67262e-24, 6.674e-8
EV = 1.602177e-12
Y_HE = 0.24
X_H = 1.0 - Y_HE
YRATIO = Y_HE / (4.0 * X_H)
MU = 0.59                                        # same fixed mu as cosmo_gas (T <-> e conversion), documented approximation
# UVB spectral shape, approximately Haardt & Madau (2012) at z ~ 2-3: rates relative to Gamma_HI, mean photo-electron energies
G_HEI_RATIO, G_HEII_RATIO = 0.6, 0.007
E_HI, E_HEI, E_HEII = 3.0 * EV, 5.0 * EV, 12.0 * EV
# Gamma_HI / 1e-12 s^-1 of the post-reionization UVB vs z (approximately HM12 / Faucher-Giguere 2009)
UVB_Z = onp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 20.0])
UVB_G12 = onp.array([0.023, 0.30, 0.85, 0.86, 0.68, 0.47, 0.23, 0.10, 0.10])

LOG_T = onp.linspace(1.0, 9.0, 161)
LOG_N = onp.linspace(-9.0, 3.0, 61)
LOG_G = onp.concatenate([[-6.0], onp.linspace(-4.0, 1.5, 23)])   # -6 ~ no background


def uvb_gamma12(z):
    return onp.interp(z, UVB_Z, UVB_G12)


def _rates(T):
    T5 = onp.sqrt(T / 1e5)
    t3 = (T / 1e3) ** -0.2 / (1.0 + (T / 1e6) ** 0.7)
    r = dict(
        aHp=8.40e-11 / onp.sqrt(T) * t3, aHep=1.50e-10 * T ** -0.6353,
        ad=1.9e-3 * T ** -1.5 * onp.exp(-470000.0 / T) * (1.0 + 0.3 * onp.exp(-94000.0 / T)),
        aHepp=3.36e-10 / onp.sqrt(T) * t3,
        gH0=5.85e-11 * onp.sqrt(T) * onp.exp(-157809.1 / T) / (1 + T5),
        gHe0=2.38e-11 * onp.sqrt(T) * onp.exp(-285335.4 / T) / (1 + T5),
        gHep=5.68e-12 * onp.sqrt(T) * onp.exp(-631515.0 / T) / (1 + T5))
    return r, T5, t3


def equilibrium(nH, T, g12, n_iter=200):
    """KWH96 eqs. 33-38: species densities (cm^-3) and net rates (erg cm^-3 s^-1). Arrays broadcast."""
    r, T5, t3 = _rates(T)
    gHI = g12 * 1e-12
    gHeI, gHeII = G_HEI_RATIO * gHI, G_HEII_RATIO * gHI
    ne = nH * 1.0
    for _ in range(n_iter):
        ne_s = onp.maximum(ne, 1e-30 * nH)
        nH0 = nH * r["aHp"] / (r["aHp"] + r["gH0"] + gHI / ne_s)
        nHp = nH - nH0
        with onp.errstate(divide="ignore", over="ignore"):
            a = onp.minimum((r["aHep"] + r["ad"]) / (r["gHe0"] + gHeI / ne_s), 1e200)
            b = onp.minimum((r["gHep"] + gHeII / ne_s) / r["aHepp"], 1e200)
        nHep = YRATIO * nH / (1.0 + a + b)
        nHe0, nHepp = nHep * a, nHep * b
        ne_new = nHp + nHep + 2.0 * nHepp
        ne = 0.5 * ne + 0.5 * ne_new
    gff = 1.1 + 0.34 * onp.exp(-(5.5 - onp.log10(T)) ** 2 / 3.0)
    cool = (7.50e-19 * onp.exp(-118348.0 / T) / (1 + T5) * ne * nH0
            + 5.54e-17 * T ** -0.397 * onp.exp(-473638.0 / T) / (1 + T5) * ne * nHep
            + 1.27e-21 * onp.sqrt(T) * onp.exp(-157809.1 / T) / (1 + T5) * ne * nH0
            + 9.38e-22 * onp.sqrt(T) * onp.exp(-285335.4 / T) / (1 + T5) * ne * nHe0
            + 4.95e-22 * onp.sqrt(T) * onp.exp(-631515.0 / T) / (1 + T5) * ne * nHep
            + 8.70e-27 * onp.sqrt(T) * t3 * ne * nHp
            + 1.55e-26 * T ** 0.3647 * ne * nHep
            + 3.48e-26 * onp.sqrt(T) * t3 * ne * nHepp
            + 1.24e-13 * T ** -1.5 * onp.exp(-470000.0 / T) * (1 + 0.3 * onp.exp(-94000.0 / T)) * ne * nHep
            + 1.42e-27 * gff * onp.sqrt(T) * (nHp + nHep + 4.0 * nHepp) * ne)
    heat = nH0 * gHI * E_HI + nHe0 * gHeI * E_HEI + nHep * gHeII * E_HEII
    return dict(nH0=nH0, nHp=nHp, nHe0=nHe0, nHep=nHep, nHepp=nHepp, ne=ne, cool=cool, heat=heat)


@functools.lru_cache(maxsize=1)
def table():
    """(log10 heat / nH^2, log10 cool / nH^2, ne / nH) on (LOG_G, LOG_N, LOG_T); cached on the host."""
    G, N, T = onp.meshgrid(10 ** LOG_G, 10 ** LOG_N, 10 ** LOG_T, indexing="ij")
    G = onp.where(G <= 1.0001e-6, 0.0, G)
    e = equilibrium(N, T, G)
    lh = onp.log10(onp.maximum(e["heat"], 1e-300) / N ** 2)
    lc = onp.log10(onp.maximum(e["cool"], 1e-300) / N ** 2)
    return lh.astype(onp.float32), lc.astype(onp.float32), (e["ne"] / N).astype(onp.float32)


def _interp3(tab, lg, ln, lt):
    """trilinear interpolation, clamped at the table edges."""
    # LOG_G is non-uniform in its first interval: use searchsorted for it
    gax = jnp.asarray(LOG_G, lt.dtype)
    lg = jnp.clip(lg, LOG_G[0], LOG_G[-1])
    ig = jnp.clip(jnp.searchsorted(gax, lg, side="right") - 1, 0, len(LOG_G) - 2)
    fg = (lg - gax[ig]) / (gax[ig + 1] - gax[ig])

    def uni(v, ax):
        v = jnp.clip(v, ax[0], ax[-1])
        s = (v - ax[0]) / (ax[1] - ax[0])
        i = jnp.clip(jnp.floor(s).astype(jnp.int32), 0, len(ax) - 2)
        return i, s - i
    i_n, fn = uni(ln, LOG_N)
    i_t, ft = uni(lt, LOG_T)
    t = jnp.asarray(tab, lt.dtype)
    acc = 0.0
    for a, wa in ((0, 1 - fg), (1, fg)):
        for b, wb in ((0, 1 - fn), (1, fn)):
            for c, wc in ((0, 1 - ft), (1, ft)):
                acc = acc + wa * wb * wc * t[ig + a, i_n + b, i_t + c]
    return acc


class CoolConsts(NamedTuple):
    dt_s: float              # cosmic time of the step, s
    nH_mean: float           # physical mean hydrogen density of the gas at a_mid, cm^-3 (x rho for the cell)
    T_cmb: float
    z: float
    u_per_T: float           # erg/g per K: u = u_per_T T
    tj_coef: float           # Jeans floor: T_J = tj_coef * rho (gas contrast)


def cool_consts(a, dt_yr, omega_b, h, omega_m, dx_comov, n_j=1.0, gamma=5.0 / 3.0):
    rho_b = omega_b * 1.87847e-29 * h ** 2 * a ** -3
    rho_tot = omega_m * 1.87847e-29 * h ** 2 * a ** -3
    L = n_j * dx_comov * a / h * 3.0857e24
    tj = G_CGS * rho_tot * L ** 2 * MU * MP / (gamma * math.pi * KB)          # per unit (1 + delta_tot) ~ (1 + delta_gas)
    return CoolConsts(dt_yr * 3.15576e7, X_H * rho_b / MP, 2.7255 / a, 1.0 / a - 1.0, KB / ((gamma - 1.0) * MU * MP), tj)


COOL_NBIS = 18      # sec 19: bisection iterations before the IFT Newton step (bracket <= 8.5 dex -> 3e-5 dex, then Newton squares the
                    # error); was 36. Gated against the 36-iteration solver (investigations/cooling_opt_gate.py)


@functools.lru_cache(maxsize=1)
def table_stacked():
    """(heat, cool, n_e) stacked per (G, N, T) node, flat (G * N * T, 3): ONE gather per interpolation corner instead of three."""
    lh, lc, ne = table()
    return onp.stack([lh, lc, ne], -1).reshape(-1, 3)


def _prep_gn(lg, ln, dtype):
    """the T-independent part of the trilinear interpolation (Gamma, n_H axes): 4 corner base indices and weights, computed ONCE per
    solve -- only T changes between bisection iterations (sec 19)."""
    gax = jnp.asarray(LOG_G, dtype)
    lg = jnp.clip(lg, LOG_G[0], LOG_G[-1])
    ig = jnp.clip(jnp.searchsorted(gax, lg, side="right") - 1, 0, len(LOG_G) - 2)
    fg = (lg - gax[ig]) / (gax[ig + 1] - gax[ig])
    v = jnp.clip(ln, LOG_N[0], LOG_N[-1])
    sn = (v - LOG_N[0]) / (LOG_N[1] - LOG_N[0])
    i_n = jnp.clip(jnp.floor(sn).astype(jnp.int32), 0, len(LOG_N) - 2)
    fn = sn - i_n
    NN, NT = len(LOG_N), len(LOG_T)
    corners = []
    for a, wa in ((0, 1 - fg), (1, fg)):
        for b, wb in ((0, 1 - fn), (1, fn)):
            corners.append((((ig + a) * NN + (i_n + b)) * NT, wa * wb))
    return corners


def _interp_t(corners, lt, tab):
    v = jnp.clip(lt, LOG_T[0], LOG_T[-1])
    st = (v - LOG_T[0]) / (LOG_T[1] - LOG_T[0])
    i_t = jnp.clip(jnp.floor(st).astype(jnp.int32), 0, len(LOG_T) - 2)
    ft = (st - i_t)[..., None]
    acc = 0.0
    for base, w in corners:
        acc = acc + w[..., None] * ((1 - ft) * tab[base + i_t] + ft * tab[base + i_t + 1])
    return acc[..., 0], acc[..., 1], acc[..., 2]


def _net_prep(rho, g12, cc: CoolConsts):
    nH = cc.nH_mean * rho
    lg, ln = jnp.log10(jnp.maximum(g12, 1e-6)), jnp.log10(nH)
    return _prep_gn(lg, ln, rho.dtype), ln + math.log10(X_H / MP)


def _net_from(prep, T, cc: CoolConsts):
    corners, lpm = prep
    lh, lc, ne = _interp_t(corners, jnp.log10(T), jnp.asarray(table_stacked(), T.dtype))
    comp = 5.41e-36 * ne * (X_H / MP) * (T - cc.T_cmb) * (1.0 + cc.z) ** 4
    return 10.0 ** (lh + lpm) - 10.0 ** (lc + lpm) - comp


def net_rate(rho, T, g12, cc: CoolConsts):
    """du/dt [erg / g / s] at gas contrast rho, temperature T, Gamma_12 (stacked-table path, sec 19)."""
    return _net_from(_net_prep(rho, g12, cc), T, cc)


def net_rate_ref(rho, T, g12, cc: CoolConsts):
    """the original three-table evaluation (kept for the sec 19 gate)."""
    lh, lc, nen = table()
    nH = cc.nH_mean * rho
    lg, ln, lt = jnp.log10(jnp.maximum(g12, 1e-6)), jnp.log10(nH), jnp.log10(T)
    # per unit mass: rate / rho_b = (rate / nH^2) nH X_H / m_p, assembled in log10 (nH^2 rate products underflow float32)
    lpm = ln + math.log10(X_H / MP)
    H = 10.0 ** (_interp3(lh, lg, ln, lt) + lpm)
    C = 10.0 ** (_interp3(lc, lg, ln, lt) + lpm)
    comp = 5.41e-36 * _interp3(nen, lg, ln, lt) * (X_H / MP) * (T - cc.T_cmb) * (1.0 + cc.z) ** 4
    return H - C - comp


COOL_NEWTON = 0       # sec 19.5: > 0 = that many safeguarded Newton iterations in the fused kernel instead of the bisection
COOL_PALLAS = "auto"   # sec 19.5: fused bisection kernel (cooling_pallas.py); auto = on for float32 on a GPU, "0" = the XLA loop


def _use_pallas(T):
    return COOL_PALLAS == "1" or (COOL_PALLAS == "auto" and T.dtype == jnp.float32 and jax.default_backend() == "gpu")


def cool_step(rho, T0, g12, cc: CoolConsts, n_bisect=None, t_floor=1.0, n_sub=4):
    """temperature after the step: n_sub implicit-Euler sub-steps (each bisection + one IFT Newton step; one step over a whole
    BullFrog step stops early on stiff tails and under-heats photo-ionised gas, gate S1). Jeans floor applied on the result."""
    cs = cc._replace(dt_s=cc.dt_s / n_sub)
    n_bisect = COOL_NBIS if n_bisect is None else n_bisect
    T = T0
    for _ in range(n_sub):
        T = jnp.maximum(_implicit(rho, T, g12, cs, n_bisect), t_floor)
    return jnp.maximum(T, cc.tj_coef * rho)


def _implicit(rho, T0, g12, cc, n_bisect):
    u0 = cc.u_per_T * T0
    prep_live = _net_prep(rho, g12, cc)                                        # live: differentiable in rho, Gamma

    def g(lt):
        T = 10.0 ** lt
        return cc.u_per_T * T - u0 - cc.dt_s * _net_from(prep_live, T, cc)

    rho_s, T0_s, g_s = jax.lax.stop_gradient((rho, T0, g12))
    if _use_pallas(T0):                                                        # sec 19.5: fused bisection kernel
        from . import cooling_pallas as cp
        lt_r = checkpoint_name(jax.lax.stop_gradient(cp.root(rho_s, g_s, T0_s, cc, n_bisect, newton=COOL_NEWTON)), "cool_root")
        gv, dg = jax.jvp(g, (lt_r,), (jnp.ones_like(lt_r),))
        return 10.0 ** (lt_r - gv / jax.lax.stop_gradient(jnp.where(jnp.abs(dg) > 0, dg, 1.0)))
    prep_s = jax.lax.stop_gradient(_net_prep(rho_s, g_s, cc))                 # hoisted out of the bisection (sec 19)
    lo = jnp.full_like(T0, 1.0)
    hi = jnp.maximum(jnp.log10(jnp.maximum(T0_s, 10.0)) + 0.5, 9.0)

    def gs(lt):
        T = 10.0 ** lt
        return cc.u_per_T * T - cc.u_per_T * T0_s - cc.dt_s * _net_from(prep_s, T, cc)

    def body(_, lh_):
        l, h_ = lh_
        m = 0.5 * (l + h_)
        pos = gs(m) > 0
        return jnp.where(pos, l, m), jnp.where(pos, m, h_)
    lo, hi = jax.lax.fori_loop(0, n_bisect, body, (lo, hi))
    # named (sec 19): a step checkpoint with save_only_these_names("cool_root") keeps the root instead of re-running the bisection
    lt_r = checkpoint_name(jax.lax.stop_gradient(0.5 * (lo + hi)), "cool_root")
    # one Newton step with live inputs: d lt*/d theta = -(dg/dtheta) / (dg/dlt) at the root (implicit function theorem)
    gv, dg = jax.jvp(g, (lt_r,), (jnp.ones_like(lt_r),))
    lt1 = lt_r - gv / jax.lax.stop_gradient(jnp.where(jnp.abs(dg) > 0, dg, 1.0))
    return 10.0 ** lt1
