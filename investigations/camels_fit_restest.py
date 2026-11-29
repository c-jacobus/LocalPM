"""Resolution transfer of the per-suite sub-grid fits (FLUID_RESULTS sec 16): the 128^3 best-fit theta re-evaluated forward-only at a finer
mesh (default 256^3, the suites' own particle spacing) with the SAME residual definitions as the fit (each mesh with its own no-feedback
baseline and its own measured N-body deficit T_N). A residual that shrinks with resolution is our gravity's resolution; one that does
not is physics the sub-grid model lacks.

usage: python camels_fit_restest.py [SUITE ...]   (env CR_N 256, CR_STEPS 24) -> results/gate_camels_fit_restest.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import jax.numpy as jnp
import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camels_fit_subgrid as cf  # noqa: E402
from hyppm.fluid import subgrid_model as sm  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "gate_camels_fit_restest.json")


def main(suites):
    fits = json.load(open(cf.OUT))
    suites = suites or [s for s in ("TNG", "SIMBA", "Astrid") if s in fits]
    n, steps = int(os.environ.get("CR_N", 256)), int(os.environ.get("CR_STEPS", 24))
    t0 = time.time()
    base = sm.Model(n=n, n_steps=steps, fp=None, dtype=jnp.float32)
    ob = base.forward()
    e = base.band_edges(kmax=4.0)
    P_tot0 = onp.asarray(base.band_power((1 - base.fbar) * ob["dm"] + base.fbar * ob["gas"], e))
    P_dm0 = onp.asarray(base.band_power(ob["dm"], e))
    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    print(f"[res n{n}] baseline {time.time() - t0:.0f} s", flush=True)
    for s in suites:
        t0 = time.time()
        u = {k: jnp.asarray(v, jnp.float32) for k, v in fits[s]["best_u"].items()}
        m = sm.Model(n=n, n_steps=steps, fp=cf.fiducial(), dtype=jnp.float32, cfl=0.6, theta0=sm.to_theta(u))
        out = m.forward(sm.to_theta(u))
        T = cf.targets(s, base)
        TN = P_dm0 / T["P_dmo"]
        tot = (1 - m.fbar) * out["dm"] + m.fbar * out["gas"]
        pr = out["P"] / jnp.mean(out["P"])
        r = dict(S=onp.log(onp.asarray(m.band_power(tot, e)) / P_tot0) - onp.log(T["P_tot"] / T["P_dmo"]),
                 gas=onp.log(onp.asarray(m.band_power(out["gas"], e)) / T["P_gas"]) - onp.log(TN),
                 press=onp.log(onp.asarray(m.band_power(pr, e)) / T["P_press"]) - onp.log(TN),
                 press_TN2=onp.log(onp.asarray(m.band_power(pr, e)) / T["P_press"]) - 2 * onp.log(TN),
                 mean_p=float(onp.log(float(jnp.mean(out["P"])) / T["mean_p"])),
                 star=float(onp.log(float(out["m_star"]) / cf.VOL / T["rho_star"])),
                 bh=float(onp.log(float(out["m_bh"]) / cf.VOL / T["rho_bh"])))
        rec[f"{s}_n{n}"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} | dict(TN=TN.tolist())
        print(f"[res n{n} {s}] T_N {onp.round(TN, 3).tolist()} ({time.time() - t0:.0f} s)", flush=True)
        for k, v in r.items():
            print(f"      {k:9s} log-residual {onp.round(onp.atleast_1d(v), 3).tolist()}", flush=True)
        json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
