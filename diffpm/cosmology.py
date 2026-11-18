"""Background cosmology and growth for DiffPM (no DISCO-DJ, no JAX: host-side float64 tables built once per cosmology).

Conventions (documentation/DIFFPM_DESIGN.md sec 2; the same as the model has used so far, so values are interchangeable):
  * lengths in Mpc/h, H0 = 100 h km/s/Mpc, c / H0 = 2997.92458 Mpc/h; a = 1 today;
  * E(a) = H(a) / H0,  E^2 = Omega_m a^-3 + Omega_r a^-4 + Omega_k a^-2 + Omega_de f_de(a),  Omega_de = 1 - Omega_m - Omega_r - Omega_k;
  * linear growth D1 normalised to D1(a = 1) = 1 ("unit growth": the IC fields are stored at a = 1);
  * second-order growth D2 with the sign for which D2 -> -(3/7) D1^2 in matter domination, i.e. x = q + D1 psi_1 + D2 psi_2 with the
    BARE psi_2 (CLAUDE.md "2LPT kernels": psi_2 without the -3/7);
  * growth equations in x = ln a (primes d / dx), scale-independent:
        D1'' + (2 + dlnE/dx) D1' - 3/2 Omega_m(a) mu(a) D1 = 0
        D2'' + (2 + dlnE/dx) D2' - 3/2 Omega_m(a) mu(a) D2 = -3/2 Omega_m(a) mu(a) D1^2
    Omega_m(a) = Omega_m a^-3 / E^2, mu(a) = G_eff / G (1 in GR), started deep in matter domination on the growing mode.

Extension points (v1 ships LCDM and CPL w0-wa; everything else plugs in here without touching the solver):
  * `register_dark_energy(name, f_de, w)`: a dark-energy model is its density ratio f_de(a, p) = rho_de(a) / rho_de(1) and its
    equation of state w(a, p) (used for dlnE/dx); CosmoParams.de_model selects it, CosmoParams.extra carries its parameters;
  * `register_growth_modifier(name, mu)`: mu(a, p) for scale-INDEPENDENT modified growth (CosmoParams.growth_model);
  * scale-dependent growth (massive neutrinos, f(R)) does NOT fit a single D(a): CosmoParams.m_nu must be 0 in v1, and such a model
    would enter through the power-spectrum table at the start epoch plus a k-dependent growth, not through this class.

The object mirrors the small part of DISCO-DJ's cosmology API the model uses (E, Dplus, Dplusda, get_interpolated_property with
keys "a", "Dplus", "Dplusda", "D2plus", "D2plusda", compute_timetables), so the existing engine can take it unchanged.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline

C_OVER_H0 = 2997.92458           # Mpc/h

_DE, _MU = {}, {}


def register_dark_energy(name, f_de, w):
    """f_de(a, params) = rho_de(a) / rho_de(a = 1);  w(a, params) = its equation of state (d ln f_de / d ln a = -3 (1 + w))."""
    _DE[name] = (f_de, w)


def register_growth_modifier(name, mu):
    """mu(a, params) = G_eff / G multiplying the growth source (scale independent)."""
    _MU[name] = mu


register_dark_energy("lcdm", lambda a, p: np.ones_like(np.asarray(a, float)), lambda a, p: -np.ones_like(np.asarray(a, float)))
register_dark_energy("cpl", lambda a, p: np.asarray(a, float) ** (-3.0 * (1.0 + p.w0 + p.wa)) * np.exp(-3.0 * p.wa * (1.0 - np.asarray(a, float))),
                     lambda a, p: p.w0 + p.wa * (1.0 - np.asarray(a, float)))
register_growth_modifier("gr", lambda a, p: np.ones_like(np.asarray(a, float)))


@dataclass(frozen=True)
class CosmoParams:
    """The parameter set (frozen, hashable, JSON round-trip). Give sigma8 OR A_s (the amplitude the power-spectrum table is normalised
    to: diffpm.power). Omega_m is the TOTAL matter density (cdm + baryons [+ massive neutrinos, not in v1])."""
    h: float
    Omega_m: float
    Omega_b: float
    n_s: float
    sigma8: float | None = None
    A_s: float | None = None
    Omega_k: float = 0.0
    Omega_r: float = 0.0          # radiation in the BACKGROUND; v1 growth start assumes matter domination: keep 0 unless a_start >> a_eq
    w0: float = -1.0
    wa: float = 0.0
    m_nu: float = 0.0             # reserved: must be 0 in v1 (scale-dependent growth)
    de_model: str = "auto"        # "auto": lcdm if (w0, wa) == (-1, 0) else cpl; or a registered name
    growth_model: str = "gr"
    extra: tuple = ()             # ((key, value), ...) parameters of registered exotic models (hashable)

    def __post_init__(self):
        assert (self.sigma8 is None) != (self.A_s is None), "give exactly one of sigma8 / A_s"
        assert self.m_nu == 0.0, "massive neutrinos (scale-dependent growth) are not in DiffPM v1"
        assert self.de_name in _DE, f"dark-energy model {self.de_name!r} is not registered"
        assert self.growth_model in _MU, f"growth model {self.growth_model!r} is not registered"

    @property
    def de_name(self):
        if self.de_model != "auto":
            return self.de_model
        return "lcdm" if (self.w0 == -1.0 and self.wa == 0.0) else "cpl"

    @property
    def Omega_c(self):
        return self.Omega_m - self.Omega_b

    @property
    def Omega_de(self):
        return 1.0 - self.Omega_m - self.Omega_r - self.Omega_k

    def get(self, key, default=None):
        return dict(self.extra).get(key, default)

    def to_dict(self):
        d = dataclasses.asdict(self)
        d["extra"] = dict(self.extra)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["extra"] = tuple(sorted(dict(d.get("extra", {})).items()))
        return cls(**d)

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True)


QUIJOTE_FIDUCIAL = CosmoParams(h=0.6711, Omega_m=0.3175, Omega_b=0.049, n_s=0.9624, sigma8=0.834)


class Cosmology:
    """Background + growth tables of one CosmoParams. Build once (host, ~0.1 s); every method takes scalars or arrays of a."""

    KEYS = ("a", "Dplus", "Dplusda", "D2plus", "D2plusda", "E", "chi", "growth_rate")

    def __init__(self, params: CosmoParams, a_min=1e-4, a_max=1.25, n_table=4096, rtol=1e-11):
        self.params = params
        self._fde, self._w = _DE[params.de_name]
        self._mu = _MU[params.growth_model]
        self.timetables = None
        self.compute_timetables(a_min, a_max, n_table, rtol)

    # ---- background
    def E2(self, a):
        a = np.asarray(a, float)
        p = self.params
        return p.Omega_m * a ** -3 + p.Omega_r * a ** -4 + p.Omega_k * a ** -2 + p.Omega_de * self._fde(a, p)

    def E(self, a):
        return np.sqrt(self.E2(a))

    def dlnE_dlna(self, a):
        a = np.asarray(a, float)
        p = self.params
        d = (-3.0 * p.Omega_m * a ** -3 - 4.0 * p.Omega_r * a ** -4 - 2.0 * p.Omega_k * a ** -2
             - 3.0 * (1.0 + self._w(a, p)) * p.Omega_de * self._fde(a, p))
        return 0.5 * d / self.E2(a)

    def Omega_m_of_a(self, a):
        a = np.asarray(a, float)
        return self.params.Omega_m * a ** -3 / self.E2(a)

    def w(self, a):
        return self._w(np.asarray(a, float), self.params)

    # ---- growth + distance tables
    def compute_timetables(self, a_min=1e-4, a_max=1.25, n_table=4096, rtol=1e-11):
        p = self.params
        x0, x1 = np.log(a_min), np.log(a_max)

        def rhs(x, y):
            a = np.exp(x)
            fr = 2.0 + self.dlnE_dlna(a)
            src = 1.5 * self.Omega_m_of_a(a) * self._mu(a, p)
            D, Dp, D2, D2p, chi = y
            return [Dp, -fr * Dp + src * D, D2p, -fr * D2p + src * D2 - src * D * D, -C_OVER_H0 / (a * self.E(a))]
        y0 = [a_min, a_min, -3.0 / 7.0 * a_min ** 2, -6.0 / 7.0 * a_min ** 2, 0.0]      # matter-era growing mode
        xs = np.linspace(x0, x1, n_table)
        sol = solve_ivp(rhs, (x0, x1), y0, method="DOP853", t_eval=xs, rtol=rtol, atol=1e-30)
        assert sol.success, sol.message
        a = np.exp(xs)
        D, Dp, D2, D2p, chi = sol.y
        i1 = np.searchsorted(a, 1.0)
        # normalise at a = 1 from a local Hermite fit (a = 1 is not a table node in general)
        norm = float(CubicHermiteSpline(xs, D, Dp)(0.0))
        chi1 = float(CubicHermiteSpline(xs, chi, -C_OVER_H0 / (a * self.E(a)))(0.0))
        D, Dp, D2, D2p = D / norm, Dp / norm, D2 / norm ** 2, D2p / norm ** 2
        chi = chi - chi1                                              # comoving distance to a: chi(1) = 0, > 0 in the past
        self.timetables = dict(a=a, lna=xs, Dplus=D, Dplusda=Dp / a, D2plus=D2, D2plusda=D2p / a, E=self.E(a), chi=chi,
                               growth_rate=Dp / D, growth_norm=norm)
        dchi = -C_OVER_H0 / (a * self.E(a))
        src = 1.5 * self.Omega_m_of_a(a) * self._mu(a, p)
        fr = 2.0 + self.dlnE_dlna(a)
        self._s = dict(Dplus=CubicHermiteSpline(xs, D, Dp), D2plus=CubicHermiteSpline(xs, D2, D2p), chi=CubicHermiteSpline(xs, chi, dchi),
                       Dp=CubicHermiteSpline(xs, Dp, -fr * Dp + src * D), D2p=CubicHermiteSpline(xs, D2p, -fr * D2p + src * D2 - src * D * D))
        self._a_of_D = CubicHermiteSpline(D, xs, 1.0 / Dp)            # ln a as a function of D (monotonic)
        self.a_min, self.a_max = float(a[0]), float(a[-1])
        return self.timetables

    def _x(self, a):
        a = np.asarray(a, float)
        assert np.all((a >= self.a_min) & (a <= self.a_max)), ("a outside the growth table", float(np.min(a)), float(np.max(a)))
        return np.log(a)

    def Dplus(self, a):
        return self._s["Dplus"](self._x(a))

    def Dplusda(self, a):
        return self._s["Dp"](self._x(a)) / np.asarray(a, float)

    def D2plus(self, a):
        return self._s["D2plus"](self._x(a))

    def D2plusda(self, a):
        return self._s["D2p"](self._x(a)) / np.asarray(a, float)

    def growth_rate(self, a):
        x = self._x(a)
        return self._s["Dp"](x) / self._s["Dplus"](x)

    def comoving_distance(self, a):
        """chi(a) in Mpc/h (curvature not applied: the transverse distance for Omega_k != 0 is the caller's)."""
        return self._s["chi"](self._x(a))

    def a_of_D(self, D):
        return np.exp(self._a_of_D(np.asarray(D, float)))

    Dplus_to_a = a_of_D

    def dD2_dD(self, a):
        """d D2 / d D1 at a: the second-order momentum coefficient of the 2LPT start and of BullFrog."""
        x = self._x(a)
        return self._s["D2p"](x) / self._s["Dp"](x)

    def get_interpolated_property(self, x, xkey, ykey):
        """DISCO-DJ-style lookup: the table column `ykey` at `xkey` = x. xkey in ("a", "Dplus"); ykey in KEYS."""
        a = np.asarray(x, float) if xkey == "a" else self.a_of_D(x) if xkey == "Dplus" else None
        assert a is not None, f"xkey {xkey!r}"
        f = dict(a=lambda a_: a_, Dplus=self.Dplus, Dplusda=self.Dplusda, D2plus=self.D2plus, D2plusda=self.D2plusda, E=self.E,
                 chi=self.comoving_distance, growth_rate=self.growth_rate)
        assert ykey in f, f"ykey {ykey!r} not in {self.KEYS}"
        return f[ykey](a)

    def lightcone_tables(self, a_lo, a_hi=1.0, n=6000):
        """the (a, D, r, a D') table the lightcone crossing interpolates on (geometric in a, as the engine's)."""
        a = np.geomspace(a_lo, a_hi, n)
        return dict(a=a, D=self.Dplus(a), r=self.comoving_distance(a), aDp=a * self.Dplusda(a), D1=1.0)
