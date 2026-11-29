"""Gaussian prior on the sub-grid parameters for marginalising over hydro-model misspecification (FLUID_RESULTS sec 17).

Built from per-code best fits (CAMELS TNG / SIMBA / Astrid at the resolution of use) in the fit coordinates u (ln for positive
parameters, linear otherwise; subgrid_model.LOG_PARAMS):

    mean  = the codes' mean best fit
    cov   = kappa x S_codes  +  diag(floor^2)

S_codes is the codes' sample covariance (rank <= n_codes - 1: three codes span at most a plane), kappa inflates it so every code sits
well inside (default 2: each code at Mahalanobis distance <~ 1.2 in the plane it spans), and the floor keeps every OTHER direction
open at a physically motivated width (the codes do not sample those directions, so the prior must not pin them -- a degenerate
prior would hard-code the three codes' particular choices as truth).

    pr = SubgridPrior.from_fits(fits, keys)       # fits: {code: {"best_u": {...}}}
    pr.logpdf(u_dict) ; pr.sample(rng, n) ; pr.mahalanobis(u_dict) ; pr.save(path) / SubgridPrior.load(path)
"""
from __future__ import annotations

import json
import math

import numpy as onp

# floor widths in u: log-parameters 0.7 (a factor 2), linear ones by scale
FLOOR = dict(sn_kin_frac=0.15, log10_m_kin=0.3, agn_heat_level=0.5, wind_therm_level=0.5, eps_z_slope=0.3)
LOG_FLOOR = 0.7


class SubgridPrior:
    def __init__(self, keys, mean, cov, meta=None):
        self.keys = list(keys)
        self.mean = onp.asarray(mean, float)
        self.cov = onp.asarray(cov, float)
        self.icov = onp.linalg.inv(self.cov)
        self.L = onp.linalg.cholesky(self.cov)
        self.logdet = float(onp.linalg.slogdet(self.cov)[1])
        self.meta = meta or {}

    @classmethod
    def from_fits(cls, fits, keys, kappa=2.0, floor=None):
        from .subgrid_model import LOG_PARAMS
        codes = [c for c in fits if all(k in fits[c]["best_u"] for k in keys)]
        U = onp.array([[fits[c]["best_u"][k] for k in keys] for c in codes])
        mean = U.mean(0)
        S = onp.cov(U.T, ddof=1) if len(codes) > 1 else onp.zeros((len(keys),) * 2)
        fl = onp.array([(floor or {}).get(k, LOG_FLOOR if k in LOG_PARAMS else FLOOR.get(k, 0.3)) for k in keys])
        cov = kappa * S + onp.diag(fl ** 2)
        return cls(keys, mean, cov, meta=dict(codes=codes, kappa=kappa, floor=fl.tolist()))

    def vec(self, u):
        return onp.array([float(u[k]) for k in self.keys])

    def mahalanobis(self, u):
        d = self.vec(u) - self.mean
        return float(math.sqrt(d @ self.icov @ d))

    def logpdf(self, u):
        """works on dicts of floats or of jax scalars (differentiable)."""
        import jax.numpy as jnp
        d = jnp.stack([jnp.asarray(u[k]) for k in self.keys]) - jnp.asarray(self.mean)
        return -0.5 * d @ jnp.asarray(self.icov) @ d - 0.5 * (self.logdet + len(self.keys) * math.log(2 * math.pi))

    def sample(self, rng, n):
        z = rng.standard_normal((n, len(self.keys)))
        X = self.mean + z @ self.L.T
        return [dict(zip(self.keys, x)) for x in X]

    def marginal_sigma(self):
        return dict(zip(self.keys, onp.sqrt(onp.diag(self.cov)).tolist()))

    def save(self, path):
        json.dump(dict(keys=self.keys, mean=self.mean.tolist(), cov=self.cov.tolist(), meta=self.meta), open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["keys"], d["mean"], d["cov"], d.get("meta"))
