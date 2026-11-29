"""Gradient gates of the differentiable sub-grid model (FLUID_RESULTS sec 16): AD vs central finite differences of a generic
summary functional, per sub-grid parameter and along initial-state directions, float64, through the FULL model (Godunov gas + DM,
cooling + UVB, thermal + kinetic SN, BH accretion in haloes, thermal / kinetic AGN with the host-mass switch).

L(u) = sum_j r_j s_j(u): s = the fit summaries (log band powers of total / gas / pressure, log mean pressure, log stellar and BH
mass), r fixed random weights -- a generic direction in summary space, so a gradient bug in any one summary cannot cancel.

usage: python gas_grad_gates.py [MODE ...]   (MODE: mean | soft; env GG_N (64), GG_STEPS (16), GG_H (1e-3))
-> results/gate_gas_grad.json
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax
import jax.numpy as jnp
import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hyppm.fluid import feedback as fbm, subgrid_model as sm  # noqa: E402

OUT = os.path.join(ROOT, "results", "gate_gas_grad.json")
PARAMS = ("eps_star", "eps_z_slope", "delta_star", "eps_sn", "sn_kin_frac", "dT_kin_sn", "f_bh", "eps_rf", "eps_kin", "dT_kin",
          "log10_m_kin")


def fiducial(mode):
    return fbm.FeedbackParams(mode=mode, sf_model="thresh", eps_star=0.064, eps_z_slope=2.0, delta_star=200.0, delta_agn=3000.0,
                              cooling=True, uvb="uniform", eps_sn=2.0, sn_kin_frac=0.3, dT_kin_sn=1e7, f_bh=4e-3, eps_rf=1e-4,
                              eps_kin=1e-3, agn=True, agn_switch=True, dT_kin=3e7, log10_m_kin=11.8, tau=0.05,
                              agn_heat_level=float(os.environ.get("GG_HEAT", 0.0)),
                              wind_therm_level=float(os.environ.get("GG_WTHERM", 0.0)),
                              vir_heat=float(os.environ.get("GG_VIR", 0.0)))


def main(modes):
    n, steps, h = int(os.environ.get("GG_N", 64)), int(os.environ.get("GG_STEPS", 16)), float(os.environ.get("GG_H", 1e-3))
    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for mode in modes:
        fp = fiducial(mode)
        t0 = time.time()
        m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=jnp.float64)
        print(f"[grad] {mode}: n {n} steps {steps} n_sub {m.sched.n_sub} (schedule {time.time() - t0:.0f} s)", flush=True)
        params = PARAMS + (("agn_heat_level",) if fp.agn_heat_level > 0 else ()) + (("wind_therm_level",) if fp.wind_therm_level > 0 else ()) + (("vir_heat",) if fp.vir_heat > 0 else ())
        u0 = sm.to_u({k: getattr(fp, k) for k in params})
        u0 = {k: jnp.asarray(v, jnp.float64) for k, v in u0.items()}
        s0 = m.summaries(m.forward(sm.to_theta(u0)))
        rng = onp.random.default_rng(1)
        r = {k: jnp.asarray(rng.standard_normal(onp.shape(v))) for k, v in s0.items()}
        print("[grad] fiducial summaries: " + "; ".join(f"{k} {onp.round(onp.asarray(v), 3).tolist()}" for k, v in s0.items()), flush=True)
        # initial-state directions. "IC (x, p -> gas)": particles' positions AND momenta perturbed, the gas built from them inside the
        # graph -- the direction an inference moves along. (An independent 1% perturbation of the six gas variables was the first
        # version: it flips the dual-energy branch of the cold 10 K IGM, a by-design discontinuity, and FD then disagrees by 6-25%.)
        vU = jnp.asarray(rng.standard_normal(m.p0.shape)) * 1e-2 * jnp.std(m.p0)   # particle momenta, 1% of their rms
        vx = jnp.asarray(rng.standard_normal(m.x0.shape)) * 1e-2 * m.dx            # particle positions, 1% of a cell

        def L(u, eU, ex):
            x, p = m.x0 + ex * vx, m.p0 + eU * vU
            s = m.summaries(m.forward(sm.to_theta(u), x0=x, p0=p, U0=m.gas_from_particles(x, p)))
            return sum(jnp.sum(r[k] * s[k]) for k in s)
        Lj = jax.jit(L)
        gj = jax.jit(jax.grad(L, argnums=(0, 1, 2)))
        t0 = time.time()
        L0 = float(Lj(u0, 0.0, 0.0)); t_f = time.time() - t0
        t0 = time.time()
        gu, gU, gx = gj(u0, 0.0, 0.0); jax.block_until_ready(gu); t_g = time.time() - t0
        res = {}
        for k in params:
            up = dict(u0); up[k] = u0[k] + h
            dn = dict(u0); dn[k] = u0[k] - h
            fd = (float(Lj(up, 0.0, 0.0)) - float(Lj(dn, 0.0, 0.0))) / (2 * h)
            ad = float(gu[k])
            res[k] = dict(ad=ad, fd=fd, rel=abs(ad - fd) / max(abs(fd), abs(ad), 1e-12))
            print(f"[grad] {mode} d L / d {k:12s} AD {ad:+.6e}  FD {fd:+.6e}  rel {res[k]['rel']:.2e}", flush=True)
        for name, g, a in (("IC p0 (+gas)", gU, "eU"), ("IC x0 (+gas)", gx, "ex")):
            hh = 1e-3
            kw = lambda e: dict(eU=e, ex=0.0) if a == "eU" else dict(eU=0.0, ex=e)
            fd = (float(Lj(u0, **kw(hh))) - float(Lj(u0, **kw(-hh)))) / (2 * hh)
            res[name] = dict(ad=float(g), fd=fd, rel=abs(float(g) - fd) / max(abs(fd), 1e-12))
            print(f"[grad] {mode} d L / d {name:12s} AD {float(g):+.6e}  FD {fd:+.6e}  rel {res[name]['rel']:.2e}", flush=True)
        worst = max(v["rel"] for v in res.values())
        rec[f"{mode}_n{n}_s{steps}" + (f"_heat{fp.agn_heat_level:g}" if fp.agn_heat_level > 0 else "")
            + (f"_wtherm{fp.wind_therm_level:g}" if fp.wind_therm_level > 0 else "")
            + (f"_vir{fp.vir_heat:g}" if fp.vir_heat > 0 else "")] = dict(L0=L0, h=h, t_forward_s=t_f, t_grad_s=t_g, n_sub=list(m.sched.n_sub), checks=res,
                                            worst_rel=worst, summaries={k: onp.asarray(v).tolist() for k, v in s0.items()})
        print(f"[grad] {mode}: worst rel {worst:.2e}; forward (incl. compile) {t_f:.1f} s, gradient (incl. compile) {t_g:.1f} s", flush=True)
        json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main(sys.argv[1:] or ["mean"])
