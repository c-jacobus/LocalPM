"""Gates for the stochastic thermal feedback (hyppm/fluid/feedback.py). FLUID_RESULTS sec 12.

FB1  energy bookkeeping: one injection on a random 32^3 gas state -- sum(dE) = the reported injected energy (every mode, float64),
     and "mean" injects exactly the budget.
FB2  the stochastic mode is unbiased: injected energy over 200 seeds vs the budget, within 3 binomial standard errors.
FB3  gradients of the coupled DM + gas run with feedback ("mean", "soft") w.r.t. eps_* and the IC momenta vs central FD (float64).
usage: JAX_PLATFORMS=cpu python gas_feedback_gates.py FB1|FB2|FB3   -> results/gate_gas_feedback.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "gate_gas_feedback.json")


def _save(key, rec):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = rec
    json.dump(d, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)


def _state(n=32, seed=0):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.fluid import godunov as gd
    rng = onp.random.default_rng(seed)
    rho = jnp.asarray(onp.exp(1.5 * rng.standard_normal((n,) * 3)))          # log-normal: many dense cells
    v = jnp.asarray(3.0 * rng.standard_normal((3,) + (n,) * 3))
    P = jnp.asarray(1e-4 * rho ** (5 / 3))
    hp = gd.GodunovParams(shape=(n,) * 3, dx=500.0 / n, gamma=5 / 3)
    return gd.from_primitive(rho, v, P, hp), hp


def _consts(dx, fp):
    from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
    from diffpm.power import PowerSpectrum
    from hyppm.fluid import cosmo_gas as cg, feedback as fbm
    cosmo = Cosmology(QUIJOTE_FIDUCIAL)
    pk = PowerSpectrum.load(os.path.join(ROOT, "diffpm", "data", "pk_quijote_fiducial_camb_cb.npz"))
    sched = cg.make_schedule(cosmo, 0.1, 1.0, 8, 1)
    return cosmo, fbm.step_consts(cosmo, sched, cg.conv, dx=dx, fp=fp, pk=pk)


def fb1():
    import jax.numpy as jnp
    from hyppm.fluid import feedback as fbm
    U, hp = _state()
    rec = {}
    for mode in ("mean", "stochastic", "soft"):
        fp = fbm.FeedbackParams(mode=mode, eps_star=0.03)
        cosmo, fbc = _consts(hp.dx, fp)
        P = cosmo.params
        U1, dg = fbm.inject(U, 5, fbc[5], fp, hp.dx, P.Omega_b, P.h)
        dE = float(jnp.sum(U1[4] - U[4]))
        rep = float(dg["dE_hat_total"])
        r = dict(dE_sum=dE, dE_reported=rep, rel=abs(dE - rep) / max(abs(rep), 1e-300),
                 E_sn_inj_over_budget=float(dg["E_sn_injected"] / dg["E_sn_budget"]),
                 E_agn_inj_over_budget=float(dg["E_agn_injected"] / dg["E_agn_budget"]),
                 n_sn=float(dg["n_sn_events"]), n_agn=float(dg["n_agn_events"]), mass_unchanged=bool(jnp.all(U1[0] == U[0])))
        rec[mode] = r
        print(f"[FB1] {mode:10s}", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    # soft: unbiased over draws (checked in FB2 for both stochastic and soft)
    rec["pass"] = bool(all(v["rel"] < 1e-10 and v["mass_unchanged"] for v in rec.values())
                       and abs(rec["mean"]["E_sn_inj_over_budget"] - 1) < 1e-10 and abs(rec["mean"]["E_agn_inj_over_budget"] - 1) < 1e-10)
    print("[FB1] pass", rec["pass"])
    _save("FB1_bookkeeping", rec)


def fb2(n_seeds=200, mode="stochastic"):
    import jax
    import jax.numpy as jnp
    from hyppm.fluid import feedback as fbm
    U, hp = _state()
    fp0 = fbm.FeedbackParams(mode=mode, eps_star=0.03)
    cosmo, fbc = _consts(hp.dx, fp0)
    P = cosmo.params
    f = jax.jit(lambda s: fbm.inject(U, 5, fbc[5], fp0._replace(seed=s), hp.dx, P.Omega_b, P.h)[1])
    sn = onp.array([float(f(s)["E_sn_injected"]) for s in range(n_seeds)])
    ag = onp.array([float(f(s)["E_agn_injected"]) for s in range(n_seeds)])
    d0 = f(0)
    rec = {}
    for name, x, budget in (("sn", sn, float(d0["E_sn_budget"])), ("agn", ag, float(d0["E_agn_budget"]))):
        se = x.std(ddof=1) / onp.sqrt(len(x))
        pull = (x.mean() - budget) / se
        rec[name] = dict(mean_injected=x.mean(), budget=budget, ratio=x.mean() / budget, pull_sigma=pull)
        print(f"[FB2] {mode} {name}: mean injected / budget = {x.mean() / budget:.4f}  pull {pull:+.2f} sigma over {n_seeds} seeds", flush=True)
    rec["pass"] = bool(all(abs(rec[k]["pull_sigma"]) < 3 for k in ("sn", "agn")))
    print("[FB2] pass", rec["pass"])
    _save(f"FB2_unbiased_{mode}", rec)


def fb3():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import gas_cosmo_gates as gcg
    from hyppm.fluid import cosmo_gas as cg, feedback as fbm, pressureless as pl
    gcg.BOX = 200.0
    S = gcg._setup(16, f64=True, T_ini=1e4)
    P = S["cosmo"].params
    sched = cg.make_schedule(S["cosmo"], 0.1, 1.0, 4, 2)
    rng = onp.random.default_rng(3)
    w = jnp.asarray(rng.standard_normal(S["shape"]))
    rec = {}
    for mode in ("mean", "soft"):
        fp = fbm.FeedbackParams(mode=mode, eps_star=0.03, tau=0.2)
        fbc = fbm.step_consts(S["cosmo"], sched, cg.conv, dx=S["dx"], fp=fp,
                              pk=__import__("diffpm.power", fromlist=["x"]).PowerSpectrum.load(
                                  os.path.join(ROOT, "diffpm", "data", "pk_quijote_fiducial_camb_cb.npz")))

        def loss(eps, p):
            o = cg.run(sched, S["dx"], S["shape"], f_gas=S["fb"], x0=S["x0"], pi0=p, U0=S["U0"],
                       feedback=fp._replace(eps_star=eps), fb_consts=fbc, omega_b=P.Omega_b, h=P.h)
            return jnp.sum(w * o["U"][4]) + jnp.sum(w * o["U"][0])

        ge, gp = jax.jit(jax.grad(loss, argnums=(0, 1)))(0.03, S["p0"])
        dp = jnp.asarray(rng.standard_normal(S["p0"].shape)) * 0.01
        ad = float(ge * 0.003 + jnp.sum(gp * dp))
        lj = jax.jit(loss)
        rows = []
        for e in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            fd = (float(lj(0.03 + e * 0.003, S["p0"] + e * dp)) - float(lj(0.03 - e * 0.003, S["p0"] - e * dp))) / (2 * e)
            rows.append(dict(eps=e, rel=abs(fd - ad) / abs(ad)))
            print(f"[FB3] {mode}: eps {e:g} rel {rows[-1]['rel']:.2e}", flush=True)
        rec[mode] = dict(rows=rows, dU_deps_star=float(ge), pass_=bool(min(r["rel"] for r in rows) < 1e-5))
    rec["pass"] = bool(all(rec[m]["pass_"] for m in ("mean", "soft")))
    print("[FB3] pass", rec["pass"])
    _save("FB3_gradients", rec)


if __name__ == "__main__":
    dict(FB1=fb1, FB2=fb2, FB2soft=lambda: fb2(mode="soft"), FB3=fb3)[sys.argv[1]]()
