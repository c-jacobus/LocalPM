"""Full z = 0 fields of our model at a fitted theta (or with feedback off), for phase diagrams / shock statistics / slices against the CAMELS
codes (FLUID_RESULTS sec 17). Same geometry and mean-mode model as the fits (subgrid_model.Model).

usage: python camels_fit_fields.py TAG [TAG ...]   TAG = a key of results/gate_camels_fit.json, or "nofb"
       (env CF_N 256, CF_STEPS 24, CF_CFL 0.45, CF_HEAT/CF_WTHERM as the fit that produced TAG)
-> RUNDIR/fitfields_<TAG>.npz : gas (1 + delta_gas), T [K], Pu (thermal energy density, mean-normalised like the truth's Pu / <gas>),
   dm (1 + delta_dm), mom (3, n, n, n) gas momentum in D units (for the velocity divergence of the shock finder)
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
from hyppm.fluid import subgrid_model as sm, cosmo_gas as cg  # noqa: E402

KB_OVER_MP, MU = 8.2544e-3, 0.59


def main(tags):
    fits = json.load(open(cf.OUT))
    n, steps = int(os.environ.get("CF_N", 256)), int(os.environ.get("CF_STEPS", 24))
    cfl = float(os.environ.get("CF_CFL", 0.45))
    for tag in tags:
        t0 = time.time()
        if tag == "nofb":
            m = sm.Model(n=n, n_steps=steps, fp=None, dtype=jnp.float32)
            out = m.forward()
        else:
            u = {k: jnp.asarray(v, jnp.float32) for k, v in fits[tag]["best_u"].items()}
            fp = cf.fiducial()
            if "agn_heat_level" in u:
                fp = fp._replace(agn_heat_level=max(float(u["agn_heat_level"]), 1e-3))
            if "wind_therm_level" in u:
                fp = fp._replace(wind_therm_level=max(float(u["wind_therm_level"]), 1e-3))
            if "pgd_g" in u:
                fp = fp._replace(pgd_g=max(float(u["pgd_g"]), 1e-6))
            if "vir_heat" in u:
                fp = fp._replace(vir_heat=max(float(sm.to_theta({"vir_heat": u["vir_heat"]})["vir_heat"]), 1e-6))
            th = sm.to_theta(u)
            m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=jnp.float32, cfl=cfl, theta0=th)
            out = m.forward(th)
        rho = onp.asarray(out["gas"], onp.float64)
        P = onp.asarray(out["P"], onp.float64)
        conv1 = float(cg.conv(m.C, 1.0))
        T = P / rho * conv1 * MU / KB_OVER_MP
        dm = onp.asarray(out["dm"], onp.float64)
        mom = onp.asarray(out["mom"], onp.float32)
        Pu = P / (sm.GAMMA - 1)                                    # rho e_hat: proportional to the truth's sum m u per cell
        onp.savez(os.path.join(cf.sm.RUNDIR, f"fitfields_{tag}.npz"), gas=rho.astype(onp.float32), T=T.astype(onp.float32),
                  Pu=Pu.astype(onp.float32), dm=dm.astype(onp.float32), mom=mom)
        print(f"[fields {tag}] n {n}: T_mw {(rho * T).sum() / rho.sum():.3g} K, f(T>1e5) {rho[T > 1e5].sum() / rho.sum():.3f}, "
              f"f(T>1e7) {rho[T > 1e7].sum() / rho.sum():.4f}, max 1+d {rho.max():.3g} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
