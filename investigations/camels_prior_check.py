"""Build the sub-grid prior from the per-code fits and test it by prior-predictive coverage (FLUID_RESULTS sec 17).

Prior: hyppm/fluid/subgrid_prior.SubgridPrior.from_fits over the fits named on the command line (one per code), saved to
results/camels_subgrid_prior.json. Coverage: N draws, ONE conservative Courant schedule (resolved at the componentwise most energetic draw:
every draw's substep need is <= it), a 256^3 forward per draw; for every code, the fraction of its observables (S(k), gas and pressure
power after our N-body deficit, the four phase fractions) inside the draws' 5-95% envelope.

usage: python camels_prior_check.py TAG_TNG TAG_SIMBA TAG_ASTRID [N_DRAWS]   -> results/gate_camels_prior.json, code-comp/camels_prior_coverage.*
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import jax.numpy as jnp
import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camels_fit_subgrid as cf  # noqa: E402
import camels_phase_shocks as ps  # noqa: E402
from hyppm.fluid import subgrid_model as sm, subgrid_prior as sp, cosmo_gas as cg  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "gate_camels_prior.json")
PRIOR = os.path.join(ROOT, "results", "camels_subgrid_prior.json")
CODES = ("TNG", "SIMBA", "Astrid")


def main(tags, n_draws):
    fits_all = json.load(open(cf.OUT))
    fits = {c: fits_all[t] for c, t in zip(CODES, tags)}
    keys = sorted(set.intersection(*[set(f["best_u"]) for f in fits.values()]), key=lambda k: list(fits["TNG"]["best_u"]).index(k))
    pr = sp.SubgridPrior.from_fits(fits, keys)
    pr.meta["fits"] = dict(zip(CODES, tags))
    pr.save(PRIOR)
    print("[prior] keys", keys)
    print("[prior] mean theta " + " ".join(f"{k}={float(sm.to_theta({k: v})[k]):.3g}" for k, v in zip(keys, pr.mean)), flush=True)
    print("[prior] marginal sigma (u) " + " ".join(f"{k} {v:.2f}" for k, v in pr.marginal_sigma().items()), flush=True)
    for c in CODES:
        print(f"[prior] Mahalanobis distance of the {c} fit: {pr.mahalanobis(fits[c]['best_u']):.2f}", flush=True)
    rng = onp.random.default_rng(7)
    draws = pr.sample(rng, n_draws)
    for d in draws:
        if "sn_kin_frac" in d:
            d["sn_kin_frac"] = float(onp.clip(d["sn_kin_frac"], 0.0, 1.0))
    cons = {k: max(d[k] for d in draws) for k in keys}                       # most energetic in every coordinate
    cons["log10_m_kin"] = min(d["log10_m_kin"] for d in draws) if "log10_m_kin" in keys else None
    cons = {k: v for k, v in cons.items() if v is not None}
    n, steps = int(os.environ.get("CF_N", 256)), int(os.environ.get("CF_STEPS", 24))
    fp = cf.fiducial()._replace(**{k: (1.0 if k in ("agn_heat_level", "wind_therm_level", "vir_heat", "pgd_g") else getattr(cf.fiducial(), k))
                                   for k in keys if k in ("agn_heat_level", "wind_therm_level", "vir_heat", "pgd_g")})
    t0 = time.time()
    base = sm.Model(n=n, n_steps=steps, fp=None, dtype=jnp.float32)
    ob = base.forward()
    e = base.band_edges(kmax=4.0)
    P_tot0 = onp.asarray(base.band_power((1 - base.fbar) * ob["dm"] + base.fbar * ob["gas"], e))
    P_dm0 = onp.asarray(base.band_power(ob["dm"], e))
    th_cons = sm.to_theta({k: jnp.asarray(v, jnp.float32) for k, v in cons.items()})
    m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=jnp.float32, cfl=0.45, theta0=th_cons)
    print(f"[prior] conservative schedule n_sub {m.sched.n_sub} ({time.time() - t0:.0f} s)", flush=True)
    import jax
    fwd = jax.jit(lambda th: m.forward(th))
    conv1 = float(cg.conv(m.C, 1.0))
    obs = []
    for i, d in enumerate(draws):
        t1 = time.time()
        out = fwd(sm.to_theta({k: jnp.asarray(v, jnp.float32) for k, v in d.items()}))
        tot = (1 - m.fbar) * out["dm"] + m.fbar * out["gas"]
        rho = onp.asarray(out["gas"], float); T = onp.asarray(out["P"], float) / rho * conv1 * 0.59 / 8.2544e-3
        rs, Ts, _ = ps._prep(rho, rho * T, onp.zeros((3,) + rho.shape))          # the codes' phases use the same smoothing
        ph = ps.phases(rs, Ts)
        o = dict(S=onp.asarray(m.band_power(tot, e)) / P_tot0, gas=onp.asarray(m.band_power(out["gas"], e)),
                 press=onp.asarray(m.band_power(out["P"] / jnp.mean(out["P"]), e)), courant=float(out["courant"]),
                 **{f"ph_{k}": v for k, v in ph.items()})
        obs.append(o)
        print(f"[prior] draw {i}: courant {o['courant']:.2f}; S(k=3.4) {o['S'][-1]:.3f}; hot {ph['hot']:.4f} diffuse {ph['diffuse']:.3f} "
              f"({time.time() - t1:.0f} s)", flush=True)
    rec = dict(keys=keys, tags=dict(zip(CODES, tags)), mahalanobis={c: pr.mahalanobis(fits[c]["best_u"]) for c in CODES},
               draws=[{k: float(v) for k, v in d.items()} for d in draws], coverage={}, envelopes={})
    for c in CODES:
        T_ = cf.targets(c, base)
        TN = P_dm0 / T_["P_dmo"]
        code_rho, code_T, _ = ps.load_code(c)
        tgt = dict(S=T_["P_tot"] / T_["P_dmo"], gas=T_["P_gas"] * TN, press=T_["P_press"] * TN,
                   **{f"ph_{k}": v for k, v in ps.phases(code_rho, code_T).items()})
        inside, total = 0, 0
        env = {}
        for q, tv in tgt.items():
            arr = onp.array([o[q] for o in obs])
            lo, hi = onp.percentile(arr, 5, axis=0), onp.percentile(arr, 95, axis=0)
            ok = (onp.atleast_1d(tv) >= lo) & (onp.atleast_1d(tv) <= hi)
            inside += int(ok.sum()); total += ok.size
            env[q] = dict(lo=onp.atleast_1d(lo).tolist(), hi=onp.atleast_1d(hi).tolist(), target=onp.atleast_1d(tv).tolist(),
                          inside=ok.tolist())
        rec["coverage"][c] = inside / total
        rec["envelopes"][c] = env
        print(f"[prior] {c}: {inside}/{total} observables inside the draws' 5-95% envelope ({100 * inside / total:.0f}%); outside: "
              + ", ".join(f"{q}[{j}]" for q, v in env.items() for j, b in enumerate(v["inside"]) if not b), flush=True)
    rec["bands"] = onp.sqrt(e[:-1] * e[1:]).tolist()
    json.dump(rec, open(OUT, "w"), indent=1)
    fig(rec)


def fig(rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    k = onp.asarray(rec["bands"])
    cols = {"TNG": "#1f4e9c", "SIMBA": "#b2182b", "Astrid": "#2a7f3f"}
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.3), layout="constrained")
    for j, q in enumerate(("S", "gas", "press")):
        env = rec["envelopes"]["TNG"][q]
        ax[j].fill_between(k, env["lo"], env["hi"], color="0.8", lw=0, label="prior 5-95%")
        for c, col in cols.items():
            ax[j].plot(k, rec["envelopes"][c][q]["target"], "o", c=col, ms=3, label=c)
        ax[j].set_xscale("log"); ax[j].set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
        from matplotlib.ticker import NullFormatter
        ax[j].set_xticks([0.6, 1, 2, 3]); ax[j].set_xticklabels([r"$0.6$", r"$1$", r"$2$", r"$3$"]); ax[j].xaxis.set_minor_formatter(NullFormatter())
        if q != "S":
            ax[j].set_yscale("log")
    ax[0].set_ylabel(r"$S(k)$"); ax[1].set_ylabel(r"$P_{\rm gas}\ (\times T_N)$"); ax[2].set_ylabel(r"$P_{P}\ (\times T_N)$")
    ax[0].legend(frameon=False, fontsize=6)
    phs = ("ph_diffuse", "ph_whim", "ph_hot")
    x = onp.arange(len(phs))
    env = rec["envelopes"]["TNG"]
    ax[3].bar(x, [env[p]["hi"][0] - env[p]["lo"][0] for p in phs], bottom=[env[p]["lo"][0] for p in phs], color="0.8", width=0.6)
    for c, col in cols.items():
        ax[3].plot(x, [rec["envelopes"][c][p]["target"][0] for p in phs], "o", c=col, ms=3)
    ax[3].set_xticks(x); ax[3].set_xticklabels([r"diffuse", r"WHIM", r"hot"], fontsize=7); ax[3].set_yscale("log"); ax[3].set_ylabel(r"gas mass fraction")
    out = os.path.join(ROOT, "code-comp", "camels_prior_coverage")
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)
    print("->", out + ".{pdf,png}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[:3], int(a[3]) if len(a) > 3 else 12)
