"""Differentiable sub-grid model wrapper: a CAMELS-geometry gas + DM forward whose sub-grid parameters theta are traced, and the
summary statistics used to fit / marginalise them. FLUID_RESULTS sec 16.

theta is in LOG space for positive parameters (`LOG_PARAMS`) and linear for the rest (`LIN_PARAMS`): every fit and every prior is
on these coordinates. The structure (which channels exist, modes, switches) is the static FeedbackParams `fp`; theta overrides
its numeric values (feedback.THETA_KEYS). The Courant substep schedule is resolved ONCE at the fiducial theta (host pass) and held
fixed: the forward is then a smooth function of theta (sec 16 gates).

    m = Model(n=64, n_steps=16, fp=..., dtype=...)        # builds ICs (TNG CV_0 phases, Fourier-truncated) and the schedule
    out = m.forward(theta)                                 # dict: fields + differentiable m_star / m_bh totals
    s = m.summaries(out)                                   # log band powers (total / gas / pressure) + scalars
"""
from __future__ import annotations

import math
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

LOG_PARAMS = ("eps_star", "eps_sn", "f_bh", "eps_rf", "eps_kin", "dT_kin", "dT_kin_sn", "delta_star", "delta_agn", "dT_sn", "dT_agn",
              "vir_heat")
LIN_PARAMS = ("sn_kin_frac", "log10_m_kin", "eps_z_slope", "agn_heat_level", "wind_therm_level", "pgd_g")
RUNDIR = "/pscratch/sd/c/cjacobus/hyppm_runs/camels_tng"
BOX = 25.0
A_INI = 0.02
GAMMA = 5.0 / 3.0


def to_theta(u: dict):
    """unconstrained coordinates -> physical parameter dict (exp for LOG_PARAMS)."""
    return {k: (jnp.exp(v) if k in LOG_PARAMS else v) for k, v in u.items()}


def to_u(theta: dict):
    return {k: (math.log(v) if k in LOG_PARAMS else float(v)) for k, v in theta.items()}


def fourier_truncate(f, n):
    """exact Fourier truncation of a periodic n0^3 field to n^3 (the CLAUDE.md rule for comparing meshes); Nyquist planes zeroed."""
    n0 = f.shape[0]
    if n == n0:
        return f
    F = onp.fft.rfftn(f)
    h = n // 2
    idx = onp.r_[0:h, n0 - h:n0]
    G = F[idx][:, idx][:, :, :h + 1]
    G[h, :, :] = 0; G[:, h, :] = 0; G[:, :, h] = 0
    return onp.fft.irfftn(G, s=(n,) * 3) * (n / n0) ** 3


def cosmo():
    import camels_tng_bench as cb  # noqa (investigations on sys.path)
    return cb.cosmo()


class Model:
    def __init__(self, n=64, n_steps=16, fp=None, dtype=jnp.float64, theta0=None, lim="minmod", grad_order=4, cfl=0.8, force_r=1):
        """force_r = 2: gravity on a 2x finer mesh than the gas (n_gas = n, particles n^3, force mesh (2n)^3), the gas tracing the DM's
        sub-cell shape on it (cosmo_gas gas_src = "dmtrace") -- the production 2x force mesh's structure (sec 17)."""
        from diffpm import bullfrog as bf
        from hyppm.fluid import cosmo_gas as cg, godunov as gd, pressureless as pl, ics as fics, feedback as fbm
        self.cg, self.gd, self.pl, self.fbm = cg, gd, pl, fbm
        C, P = cosmo()
        self.C, self.P = C, P
        self.n, self.dx = n, BOX / n
        self.force_r = force_r
        self.fshape, self.fdx = (n * force_r,) * 3, BOX / (n * force_r)
        self.gsrc = "dmtrace" if force_r > 1 else "pc"
        self.fp = fp
        self.lim = lim
        pl.GRAD_ORDER = grad_order
        dL = onp.load(os.path.join(RUNDIR, os.environ.get("SM_IC", "dL_unit_256.npy"))).astype(onp.float64)   # SM_IC: FLUID_RESULTS sec 21
                                                                                                         # (CAMELS 1P = seed 67: dL_unit_256_1P.npy)
        dL = fourier_truncate(dL, n)
        psi1, psi2 = fics.lpt2(dL, self.dx)
        D0, D20, dD20 = bf.initial_momentum_coeff(C, A_INI)
        x0, p0 = fics.particles_2lpt(psi1, psi2, self.dx, D0, D20, dD20)
        self.x0, self.p0 = jnp.asarray(x0, dtype), jnp.asarray(p0, dtype)
        shape = (n,) * 3
        self.shape = shape
        self.hp = gd.GodunovParams(shape=shape, dx=self.dx, gamma=GAMMA, limiter=lim)
        self.eh0 = float(cg.ehat_from_T(C, 10.0 * (A_INI / 0.1) ** -2, A_INI, GAMMA))
        self.U0 = self.gas_from_particles(self.x0, self.p0)
        self.fbar = P.Omega_b / P.Omega_m
        fp_sched = fp if theta0 is None else fp._replace(**{k: float(v) for k, v in theta0.items()})
        self.sched, _ = cg.resolve_substeps(C, A_INI, 1.0, n_steps, self.fdx, self.fshape, f_gas=self.fbar, x0=self.x0, pi0=self.p0,
                                            U0=self.U0, limiter=lim, feedback=fp_sched, omega_b=P.Omega_b, h=P.h, cfl=cfl,
                                            gas_r=force_r, gas_src=self.gsrc)
        self.fbc = None
        if fp is not None:
            self.fbc = fbm.step_consts(C, self.sched, cg.conv, fp=fp, dx_cells_mpc=self.dx, n_cells=n)

    def gas_from_particles(self, x, p):
        """the gas initial state built from the particle ICs (differentiable): CIC density and momentum, adiabatic 10 K IGM."""
        pl, gd = self.pl, self.gd
        rho0 = pl.density_contrast_particles(x, self.shape, self.dx) + 1.0
        mom0 = pl.cic_deposit(x, p, self.shape, self.dx) * (self.n ** 3 / x.shape[0])
        return gd.from_primitive(rho0, mom0 / rho0[None], (GAMMA - 1) * self.eh0 * rho0 ** GAMMA, self.hp)

    def forward(self, theta=None, x0=None, p0=None, U0=None):
        cg = self.cg
        o = cg.run(self.sched, self.fdx, self.fshape, gas_r=self.force_r, gas_src=self.gsrc, f_gas=self.fbar, x0=self.x0 if x0 is None else x0,
                   pi0=self.p0 if p0 is None else p0, U0=self.U0 if U0 is None else U0, limiter=self.lim, feedback=self.fp,
                   fb_consts=self.fbc, omega_b=self.P.Omega_b, h=self.P.h, theta=theta)
        rho, v, Pg, _ = self.gd.prim(o["U"], self.hp)
        dm = self.pl.density_contrast_particles(o["x"], self.shape, self.dx) + 1.0
        out = dict(dm=dm, gas=rho, P=Pg, mom=o["U"][1:4], courant=jax.lax.stop_gradient(jnp.max(o["courant"])))
        if self.fp is not None:
            out["m_star"] = jnp.sum(o["feedback"]["m_star"])
            out["m_bh"] = jnp.sum(o["feedback"]["m_bh"])
        return out

    def band_edges(self, kmax=None):
        kf = 2 * math.pi / BOX
        kn = math.pi / self.dx
        kmax = kmax or 0.5 * kn
        return onp.geomspace(2 * kf, kmax, 7)

    def band_power(self, f, edges):
        """band-averaged power of a real field (aggregate |F|^2 per band FIRST, then normalise: the k-resolved rule)."""
        n = f.shape[0]
        F = jnp.fft.rfftn(f - jnp.mean(f))
        kx = 2 * math.pi * onp.fft.fftfreq(n, self.dx)
        kz = 2 * math.pi * onp.fft.rfftfreq(n, self.dx)
        kk = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
        wz = onp.ones(kz.size); wz[1:] = 2.0
        if n % 2 == 0:
            wz[-1] = 1.0
        w = onp.broadcast_to(wz[None, None, :], kk.shape)
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (kk >= a) & (kk < b)
            out.append(jnp.sum(jnp.where(m, w * jnp.abs(F) ** 2, 0.0)) / max(float((w * m).sum()), 1.0))
        return jnp.stack(out) * (BOX ** 3 / float(n) ** 6)

    def summaries(self, out, edges=None):
        edges = self.band_edges() if edges is None else edges
        tot = (1 - self.fbar) * out["dm"] + self.fbar * out["gas"]
        s = dict(logP_tot=jnp.log(self.band_power(tot, edges)), logP_gas=jnp.log(self.band_power(out["gas"], edges)),
                 logP_press=jnp.log(self.band_power(out["P"], edges)), log_mean_press=jnp.log(jnp.mean(out["P"])))
        if "m_star" in out:
            s["log_m_star"] = jnp.log(out["m_star"] + 1.0)
            s["log_m_bh"] = jnp.log(out["m_bh"] + 1.0)
        return s
