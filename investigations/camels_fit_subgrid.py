"""Gradient-based fit of the sub-grid parameters to each CAMELS suite (TNG, SIMBA, Astrid; shared CV_0 ICs). FLUID_RESULTS sec 16.

One differentiable forward per iteration (hyppm/fluid/subgrid_model.py, mean-mode feedback, 128^3 by default); Adam on the
unconstrained coordinates u (log for positive parameters). Loss = sum of squared log-residuals / sigma^2 over:
  S(k)       log[P_tot(theta) / P_tot(ours, no feedback)] - log[P_tot / P_DMO](suite)            (our N-body deficit cancels)
  gas(k)     log[P_gas(theta) / P_gas(suite)] - log T_N(k),   T_N = P_dm(ours, no fb) / P_DMO(suite) (our measured N-body deficit)
  press(k)   log[P_press(theta) / P_press(suite)] - log T_N(k)  (fluctuation power of P / <P>)
  <P>        log mean pressure, ours vs suite (absolute, dimensional)
  rho_*, rho_BH  log, sigma 0.3 dex
k bands: 6 log bands from 2 k_f to 4 h/Mpc; sigma(k) = 0.05 (model-error floor). The Courant schedule is re-resolved whenever a
forward's max Courant number exceeds 0.9 (theta moves by orders of magnitude during a fit).

usage: python camels_fit_subgrid.py SUITE [N_ITER]   (env CF_N 128, CF_STEPS 24, CF_LR 0.15)
-> results/gate_camels_fit.json (per suite: trajectory, best theta, residuals), log to RUNDIR/fit_<suite>.log
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camels_tng_bench as cb  # noqa: E402
from hyppm.fluid import feedback as fbm, subgrid_model as sm  # noqa: E402

OUT = os.path.join(ROOT, "results", "gate_camels_fit.json")
ABS = os.environ.get("CF_ABS", "0") == "1"     # sec 17: absolute comparison (no N-body-deficit division, no no-feedback baseline) -- for fits
                                               # where a gravity nuisance (pgd_g) is free to correct that deficit itself
FIT = ("eps_star", "eps_sn", "sn_kin_frac", "dT_kin_sn", "f_bh", "eps_rf", "eps_kin", "dT_kin", "log10_m_kin")
H, VOL = 0.6711, (25 / 0.6711) ** 3


def fiducial():
    return fbm.FeedbackParams(mode="mean", sf_model="thresh", eps_star=0.064, eps_z_slope=2.0, delta_star=200.0, delta_agn=3000.0,
                              cooling=True, uvb="uniform", eps_sn=2.0, sn_kin_frac=0.3, dT_kin_sn=1e7, f_bh=4e-3, eps_rf=1e-4,
                              eps_kin=1e-3, agn=True, agn_switch=True, dT_kin=3e7, log10_m_kin=11.8,
                              agn_heat_level=float(os.environ.get("CF_HEAT", 0.0)),
                              wind_therm_level=float(os.environ.get("CF_WTHERM", 0.0)),
                              vir_heat=float(os.environ.get("CF_VIR", 0.0)),
                              pgd_g=float(os.environ.get("CF_PGD", 0.0)))


def targets(suite, m):
    """suite band powers on our mesh (exact Fourier truncation of the 256^3 deposits), and absolute scalars."""
    t = onp.load(os.path.join(cb.RUNDIR, cb.SUITES[suite][2]))
    n = m.n
    tr = lambda f: sm.fourier_truncate(f / f.mean(), n)
    tot = tr(t["gas"] + t["dm"] + t["stars"])
    gas = tr(t["gas"])
    pr = t["Pu"] if "Pu" in t.files else t["gas"] * t["T_mw"]          # mu-free thermal pressure (sec 16)
    # mean pressure in OUR units (P_hat = rho e_hat (gamma - 1), rho = 1 + delta_gas, at z = 0): T -> e_hat with mu 0.59
    from hyppm.fluid import cosmo_gas as cg
    ehat_per_T = float(cg.ehat_from_T(m.C, 1.0, 1.0)) * (sm.GAMMA - 1)
    if "Pu" in t.files:                                                       # mu-free: (gamma - 1) <rho u> / <rho>, u in (km/s)^2 -> D units
        mean_p = (sm.GAMMA - 1) * float(t["Pu"].mean() / t["gas"].mean()) / float(cg.conv(m.C, 1.0))
    else:
        mean_p = float((t["gas"] / t["gas"].mean() * t["T_mw"]).mean()) * ehat_per_T
    pr = tr(pr)
    dmo = tr(t["dmo"])
    e = m.band_edges(kmax=4.0)
    bp = lambda f: onp.asarray(m.band_power(jnp.asarray(f), e))
    return dict(P_tot=bp(tot), P_dmo=bp(dmo), P_gas=bp(gas), P_press=bp(pr), mean_p=mean_p,
                rho_star=float(t["m_star"]) * 1e10 / H / VOL, rho_bh=float(t["m_bh"]) * 1e10 / H / VOL, edges=e)


def _save_rec(tag, n, steps, best, traj, e, TN, T):
    if best[1] is None:
        return None
    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    rec[tag] = dict(n=n, steps=steps, best_L=best[0], best_u=best[1],
                    best_theta={k: (math.exp(v) if k in sm.LOG_PARAMS else v) for k, v in best[1].items()},
                    best_resid=best[2], traj=traj, bands=onp.sqrt(e[:-1] * e[1:]).tolist(), TN=TN.tolist(),
                    targets={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in T.items()})
    json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
    return rec


def main(suite, n_iter):
    n, steps, lr = int(os.environ.get("CF_N", 128)), int(os.environ.get("CF_STEPS", 24)), float(os.environ.get("CF_LR", 0.15))
    dtype = jnp.float32
    fp = fiducial()
    t0 = time.time()
    base = sm.Model(n=n, n_steps=steps, fp=None, dtype=dtype)                 # our no-feedback baseline (theta-independent)
    ob = base.forward()
    e = base.band_edges(kmax=4.0)
    tot0 = (1 - base.fbar) * ob["dm"] + base.fbar * ob["gas"]
    P_tot0 = onp.asarray(base.band_power(tot0, e))
    P_dm0 = onp.asarray(base.band_power(ob["dm"], e))
    T = targets(suite, base)
    TN = P_dm0 / T["P_dmo"]                                                    # our N-body's measured deficit vs the suite's DMO
    log = lambda *a: print(f"[fit {suite}]", *a, flush=True)
    log(f"n {n} steps {steps}; baseline built ({time.time() - t0:.0f} s); bands {onp.round(onp.sqrt(e[:-1] * e[1:]), 2).tolist()}; "
        f"our N-body / DMO {onp.round(TN, 3).tolist()}; suite S {onp.round(T['P_tot'] / T['P_dmo'], 3).tolist()}; "
        f"rho_* {T['rho_star']:.3g} rho_BH {T['rho_bh']:.3g} <P> {T['mean_p']:.3g}")
    fit = FIT + (("agn_heat_level",) if fp.agn_heat_level > 0 else ()) + (("wind_therm_level",) if fp.wind_therm_level > 0 else ()) + (("vir_heat",) if fp.vir_heat > 0 else ()) + (("pgd_g",) if fp.pgd_g > 0 else ())
    u = {k: jnp.asarray(v, dtype) for k, v in sm.to_u({k: getattr(fp, k) for k in fit}).items()}
    if os.environ.get("CF_INIT"):                                             # warm start from a previous best fit (same n)
        prev = json.load(open(OUT))[os.environ["CF_INIT"]]["best_u"]
        u.update({k: jnp.asarray(v, dtype) for k, v in prev.items() if k in u})
    tag = suite + os.environ.get("CF_TAG", "")
    m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=dtype, cfl=float(os.environ.get("CF_CFL", 0.6)))
    sig, sig_s = 0.05, 0.3 * math.log(10)

    def resid(u, m):
        out = m.forward(sm.to_theta(u))
        tot = (1 - m.fbar) * out["dm"] + m.fbar * out["gas"]
        P_tot = m.band_power(tot, e)
        g = out["gas"]
        pr = out["P"] / jnp.mean(out["P"])
        r = dict(S=((jnp.log(P_tot / T["P_tot"])) if ABS else (jnp.log(P_tot / P_tot0) - jnp.log(T["P_tot"] / T["P_dmo"]))) / sig,
                 gas=(jnp.log(m.band_power(g, e) / T["P_gas"]) - (0.0 if ABS else jnp.log(TN))) / sig,
                 press=(jnp.log(m.band_power(pr, e) / T["P_press"]) - (0.0 if ABS else jnp.log(TN))) / sig,
                 mean_p=(jnp.log(jnp.mean(out["P"]) / T["mean_p"])) / sig_s,
                 star=(jnp.log(out["m_star"] / VOL / T["rho_star"])) / sig_s,
                 bh=(jnp.log(out["m_bh"] / VOL / T["rho_bh"])) / sig_s)
        return r, out

    def loss(u, m):
        r, out = resid(u, m)
        return 0.5 * sum(jnp.sum(v ** 2) for v in r.values()), (r, out["courant"])

    def compile_for(m):
        return jax.jit(jax.value_and_grad(lambda u: loss(u, m), has_aux=True))
    vg = compile_for(m)
    b1, b2, epsA = 0.9, 0.999, 1e-8
    mo = {k: jnp.zeros_like(v) for k, v in u.items()}
    ve = {k: jnp.zeros_like(v) for k, v in u.items()}
    traj, best = [], (float("inf"), None, None)
    for it in range(1, n_iter + 1):
        t1 = time.time()
        (L, (r, cour)), g = vg(u)
        L = float(L)
        bad = (not math.isfinite(L)) or any(not bool(jnp.isfinite(v)) for v in g.values()) or float(cour) > 0.9
        if bad:
            log(f"it {it}: loss {L:.3g}, max Courant {float(cour):.2f} -> re-resolving the schedule at the current theta")
            m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=dtype, cfl=float(os.environ.get("CF_CFL", 0.6)), theta0=sm.to_theta(u)); vg = compile_for(m)
            continue
        if L < best[0]:
            best = (L, {k: float(v) for k, v in u.items()}, {k: onp.asarray(v).tolist() for k, v in r.items()})
        traj.append(dict(it=it, L=L, u={k: float(v) for k, v in u.items()}, chi2={k: float(jnp.sum(v ** 2)) for k, v in r.items()}))
        _save_rec(tag, n, steps, best, traj, e, TN, T)                          # every iteration: a fit cut short still counts
        log(f"it {it:3d} L {L:9.2f} | " + " ".join(f"{k} {float(jnp.sum(v ** 2)):.1f}" for k, v in r.items())
            + " | " + " ".join(f"{k}={float(sm.to_theta({k: u[k]})[k]):.3g}" for k in fit) + f" | {time.time() - t1:.1f} s")
        for k in u:
            mo[k] = b1 * mo[k] + (1 - b1) * g[k]
            ve[k] = b2 * ve[k] + (1 - b2) * g[k] ** 2
            u[k] = u[k] - lr * (mo[k] / (1 - b1 ** it)) / (jnp.sqrt(ve[k] / (1 - b2 ** it)) + epsA)
        u["sn_kin_frac"] = jnp.clip(u["sn_kin_frac"], 0.0, 1.0)
        if it % 10 == 0:                                                        # keep the substep schedule valid as theta moves
            m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=dtype, cfl=float(os.environ.get("CF_CFL", 0.6)), theta0=sm.to_theta(u)); vg = compile_for(m)
    if best[1] is None:
        log("no finite iterate"); return
    rec = _save_rec(tag, n, steps, best, traj, e, TN, T)
    log(f"best L {best[0]:.2f}: " + " ".join(f"{k}={v:.4g}" for k, v in rec[tag]["best_theta"].items()))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30)
