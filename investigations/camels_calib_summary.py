"""Calibration observables of our CAMELS TNG CV_0 runs vs TNG (FLUID_RESULTS sec 15): stellar and black-hole mass densities, the
kinetic share of the AGN budget, the star-formation history (TNG's from its stellar formation times), the IGM temperature.
Spectra (S(k), gas, pressure) come from `camels_tng_bench.py compare`.

usage: python camels_calib_summary.py TAG [TAG ...]   -> results/gate_camels_calib.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNDIR = "/pscratch/sd/c/cjacobus/hyppm_runs/camels_tng"
OUT = os.path.join(ROOT, "results", "gate_camels_calib.json")
H, BOX = 0.6711, 25.0
VOL = (BOX / H) ** 3


def tng_sfh(zbins):
    t = onp.load(os.path.join(RUNDIR, "truth_tng_cv0.npz"))
    z = 1.0 / t["sft"] - 1.0
    m = t["sm"] * 1e10 / H                                     # current mass (return-loss ignored: same convention both sides)
    return onp.histogram(z, zbins, weights=m)[0] / VOL, float(t["m_bh"] * 1e10 / H / VOL), float(t["m_star"] * 1e10 / H / VOL)


def main(tags):
    zb = onp.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
    sfh_t, rbh_t, rs_t = tng_sfh(zb)
    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    print(f"[TNG] rho_* {rs_t:.3g}  rho_BH {rbh_t:.3g} M_sun/Mpc^3; stellar mass formed per z-bin {zb.tolist()}: "
          + " ".join(f"{x:.3g}" for x in sfh_t))
    for tag in tags:
        d = onp.load(os.path.join(RUNDIR, f"ours_{tag}.npz"))
        z = 1.0 / d["fb_a_mid"] - 1.0
        ms = d["fb_m_star"].astype(onp.float64)
        sfh = onp.histogram(z, zb, weights=ms)[0] / VOL
        rbh = float(d["fb_m_bh"].astype(onp.float64).sum() / VOL) if "fb_m_bh" in d else float("nan")
        fk = d["fb_f_kin_agn"] if "fb_f_kin_agn" in d else None
        rho = d["gas_rho"] / d["gas_rho"].mean()
        T = d["gas_T"]
        igm = float(onp.median(T[(rho > 0.8) & (rho < 1.25)]))
        r = dict(rho_star=float(ms.sum() / 0.73 / VOL), rho_star_formed=float(ms.sum() / VOL), rho_bh=rbh,
                 sfh_over_tng=(sfh / sfh_t).tolist(), T_igm_median=igm,
                 f_kin_agn_z0=float(fk[-1]) if fk is not None else None)
        rec[tag] = r
        print(f"[{tag}] rho_* formed {r['rho_star_formed']:.3g} (TNG {rs_t:.3g} alive); rho_BH {rbh:.3g} (TNG {rbh_t:.3g}); "
              f"SFH/TNG per z-bin " + " ".join(f"{x:.2f}" for x in r["sfh_over_tng"]) +
              f"; T_IGM {igm:.3g} K (TNG 1.3e4)" + (f"; kinetic AGN share z=0 {r['f_kin_agn_z0']:.2f}, z~2 "
                                                     f"{float(fk[onp.argmin(abs(z - 2))]):.2f}" if fk is not None else ""), flush=True)
    json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
