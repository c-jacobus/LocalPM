"""Exact reference solutions for the shock tests (numpy / scipy only).

sod_exact(x, t, left, right, gamma, x0)  Toro's exact Riemann solver (Newton for p*), sampled at points x -> rho, v, P.
SedovExact(gamma)                         3-D spherical point blast: self-similar ODEs integrated inward from the strong-shock jump,
                                          xi0 from the energy integral; .profile(r, t, E, rho0) -> rho, v, P; .radius(t, E, rho0).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp, trapezoid


# ------------------------------------------------------------------ Riemann (Toro ch. 4)

def _fK(p, rho, P, gamma):
    c = np.sqrt(gamma * P / rho)
    if p > P:
        A, B = 2 / ((gamma + 1) * rho), (gamma - 1) / (gamma + 1) * P
        f = (p - P) * np.sqrt(A / (p + B))
        df = np.sqrt(A / (B + p)) * (1 - (p - P) / (2 * (B + p)))
    else:
        f = 2 * c / (gamma - 1) * ((p / P) ** ((gamma - 1) / (2 * gamma)) - 1)
        df = 1 / (rho * c) * (p / P) ** (-(gamma + 1) / (2 * gamma))
    return f, df


def sod_exact(x, t, left=(1.0, 0.0, 1.0), right=(0.125, 0.0, 0.1), gamma=1.4, x0=0.5):
    rl, ul, pl = left
    rr, ur, pr = right
    cl, cr = np.sqrt(gamma * pl / rl), np.sqrt(gamma * pr / rr)
    p = 0.5 * (pl + pr)
    for _ in range(100):
        fl, dfl = _fK(p, rl, pl, gamma)
        fr, dfr = _fK(p, rr, pr, gamma)
        dp = (fl + fr + ur - ul) / (dfl + dfr)
        p = max(p - dp, 1e-12)
        if abs(dp) < 1e-14 * p:
            break
    fl, _ = _fK(p, rl, pl, gamma)
    fr, _ = _fK(p, rr, pr, gamma)
    us = 0.5 * (ul + ur) + 0.5 * (fr - fl)
    g = gamma
    s = (np.asarray(x, float) - x0) / max(t, 1e-300)
    rho, v, P = np.empty_like(s), np.empty_like(s), np.empty_like(s)
    for i, si in enumerate(s):
        if si <= us:                                             # left of the contact
            if p > pl:                                           # left shock
                SL = ul - cl * np.sqrt((g + 1) / (2 * g) * p / pl + (g - 1) / (2 * g))
                if si <= SL:
                    rho[i], v[i], P[i] = rl, ul, pl
                else:
                    rho[i] = rl * ((p / pl + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pl + 1)); v[i], P[i] = us, p
            else:                                                # left rarefaction
                SHL, cs = ul - cl, cl * (p / pl) ** ((g - 1) / (2 * g))
                STL = us - cs
                if si <= SHL:
                    rho[i], v[i], P[i] = rl, ul, pl
                elif si > STL:
                    rho[i], v[i], P[i] = rl * (p / pl) ** (1 / g), us, p
                else:
                    v[i] = 2 / (g + 1) * (cl + (g - 1) / 2 * ul + si)
                    c = 2 / (g + 1) * (cl + (g - 1) / 2 * (ul - si))
                    rho[i] = rl * (c / cl) ** (2 / (g - 1)); P[i] = pl * (c / cl) ** (2 * g / (g - 1))
        else:                                                    # right of the contact
            if p > pr:                                           # right shock
                SR = ur + cr * np.sqrt((g + 1) / (2 * g) * p / pr + (g - 1) / (2 * g))
                if si >= SR:
                    rho[i], v[i], P[i] = rr, ur, pr
                else:
                    rho[i] = rr * ((p / pr + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pr + 1)); v[i], P[i] = us, p
            else:
                SHR, cs = ur + cr, cr * (p / pr) ** ((g - 1) / (2 * g))
                STR = us + cs
                if si >= SHR:
                    rho[i], v[i], P[i] = rr, ur, pr
                elif si < STR:
                    rho[i], v[i], P[i] = rr * (p / pr) ** (1 / g), us, p
                else:
                    v[i] = 2 / (g + 1) * (-cr + (g - 1) / 2 * ur + si)
                    c = 2 / (g + 1) * (cr - (g - 1) / 2 * (ur - si))
                    rho[i] = rr * (c / cr) ** (2 / (g - 1)); P[i] = pr * (c / cr) ** (2 * g / (g - 1))
    return rho, v, P, dict(p_star=p, u_star=us)


# ------------------------------------------------------------------ Sedov-Taylor (nu = 3)

class SedovExact:
    """v = Rdot f(l), rho = rho0 g(l), P = rho0 Rdot^2 h(l), l = r / R, R = xi0 (E t^2 / rho0)^(1/5), Rdot = 2 R / (5 t)."""

    def __init__(self, gamma=1.4, l_min=1e-4):
        G = gamma
        self.gamma = G

        def rhs(l, y):
            f, g, h = y
            d = f - l
            A = d - G * h / (g * d)
            fp = (1.5 * f - 3 * h / (g * d) + 2 * G * h * f / (l * g * d)) / A
            gp = (-2 * f * g / l - g * fp) / d
            hp = h * (3 / d + G * gp / g)
            return [fp, gp, hp]

        y0 = [2 / (G + 1), (G + 1) / (G - 1), 2 / (G + 1)]
        sol = solve_ivp(rhs, (1.0, l_min), y0, rtol=1e-10, atol=1e-13, dense_output=True, method="LSODA")
        self.sol = sol
        l = np.linspace(l_min, 1.0, 20001)
        f, g, h = sol.sol(l)
        I = trapezoid((0.5 * g * f ** 2 + h / (G - 1)) * l ** 2, l)
        self.xi0 = float((25.0 / (16 * np.pi * I)) ** 0.2)

    def radius(self, t, E=1.0, rho0=1.0):
        return self.xi0 * (E * t ** 2 / rho0) ** 0.2

    def profile(self, r, t, E=1.0, rho0=1.0, P0=0.0):
        R = self.radius(t, E, rho0)
        Rd = 0.4 * R / t
        l = np.asarray(r, float) / R
        inside = l < 1.0
        lc = np.clip(l, self.sol.t.min(), 1.0)
        f, g, h = (a.reshape(l.shape) for a in self.sol.sol(lc.ravel()))   # dense output takes 1-D input
        rho = np.where(inside, rho0 * g, rho0)
        v = np.where(inside, Rd * f, 0.0)
        P = np.where(inside, rho0 * Rd ** 2 * h, P0)
        return rho, v, P


if __name__ == "__main__":
    for G in (1.4, 5.0 / 3.0):
        print(f"gamma {G:.4f}: Sedov xi0 = {SedovExact(G).xi0:.5f}  (literature 3-D: 1.033 for 1.4, 1.152 for 5/3)")
    r, v, P, info = sod_exact(np.array([0.3, 0.6, 0.8, 0.9]), 0.2)
    print("Sod t = 0.2:", info, "rho", r)                       # Toro test 1: p* = 0.30313, u* = 0.92745
