"""Multi-simulation comparison on the shared CAMELS CV_0 initial conditions (IllustrisTNG, SIMBA, Astrid: same 2LPTic seed). FLUID_RESULTS
sec 16.

For each suite: its own matter suppression S(k) = P_tot / P_DMO (vs ITS OWN dark-matter-only twin), its gas and pressure power relative
to TNG's, the field-level cross-correlations between suites, and absolute scalars (stellar / BH mass density, T_IGM). For each of our
runs (TAGs): S_ours(k) = P_tot / P_tot(our no-feedback run), gas / pressure power and r(k) against each suite. The spread between the
suites is the size of the model misspecification any marginalised sub-grid parameters must cover.

usage: python camels_multisim.py [TAG ...]   -> results/gate_camels_multisim.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camels_tng_bench as cb  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "gate_camels_multisim.json")
KS = (0.5, 1, 2, 4, 8)


def _suite(name):
    t = onp.load(os.path.join(cb.RUNDIR, cb.SUITES[name][2]))
    tot = t["gas"] + t["dm"] + t["stars"]
    n = lambda f: f / f.mean()
    press = t["gas"] * t["T_mw"]
    h = 0.6711; vol = (25 / h) ** 3
    rho = n(t["gas"]); T = t["T_mw"]
    igm = float(onp.median(T[(rho > 0.8) & (rho < 1.25) & (T > 0)]))
    return dict(tot=n(tot), dmo=n(t["dmo"]), gas=n(t["gas"]), press=n(press), rho_star=float(t["m_star"]) * 1e10 / h / vol,
                rho_bh=float(t["m_bh"]) * 1e10 / h / vol, T_igm=igm)


def _bands(sp):
    return {k: [float(v) for v in vals] for k, vals in cb._band(sp, KS).items()}


def main(tags):
    C, P = cb.cosmo()
    fbar = P.Omega_b / P.Omega_m
    S = {s: _suite(s) for s in cb.SUITES}
    rec = dict(suites={}, cross={}, ours={})
    for s, d in S.items():
        sk = cb._pk(d["dmo"] - 1, d["tot"] - 1)
        rec["suites"][s] = dict(S=_bands(sk), rho_star=d["rho_star"], rho_bh=d["rho_bh"], T_igm=d["T_igm"])
        print(f"[{s:6s}] S(k) " + " ".join(f"k={a}: {b[0]:.3f}" for a, b in cb._band(sk, KS).items())
              + f" | rho_* {d['rho_star']:.3g} rho_BH {d['rho_bh']:.3g} T_IGM {d['T_igm']:.3g}", flush=True)
    for s in ("SIMBA", "Astrid"):
        for q in ("gas", "press", "dmo"):
            sp = cb._pk(S["TNG"][q] - 1, S[s][q] - 1)
            rec["cross"][f"{s}_vs_TNG_{q}"] = _bands(sp)
            print(f"[{s} vs TNG] {q:5s} P ratio / r: " + " ".join(f"k={a}: {b[0]:.3f}/{b[1]:.4f}" for a, b in cb._band(sp, KS).items()),
                  flush=True)
    base = onp.load(os.path.join(cb.RUNDIR, "ours_nofb.npz"))
    dm0 = cb._cic(base["dm_pos"]); dm0 = dm0 / dm0.mean()
    tot0 = (1 - fbar) * dm0 + fbar * base["gas_rho"] / base["gas_rho"].mean()
    for tag in tags:
        d = onp.load(os.path.join(cb.RUNDIR, f"ours_{tag}.npz"))
        dm = cb._cic(d["dm_pos"]); dm = dm / dm.mean()
        g = d["gas_rho"] / d["gas_rho"].mean()
        tot = (1 - fbar) * dm + fbar * g
        pr = d["gas_rho"] * d["gas_T"]; pr = pr / pr.mean()
        r = dict(S=_bands(cb._pk(tot0 - 1, tot - 1)))
        print(f"[ours {tag}] S_ours " + " ".join(f"k={a}: {b[0]:.3f}" for a, b in cb._band(cb._pk(tot0 - 1, tot - 1), KS).items()),
              flush=True)
        for s in cb.SUITES:
            gs, ps = cb._pk(S[s]["gas"] - 1, g - 1), cb._pk(S[s]["press"] - 1, pr - 1)
            r[s] = dict(gas=_bands(gs), press=_bands(ps))
            print(f"      vs {s:6s} gas P/r " + " ".join(f"{b[0]:.2f}/{b[1]:.3f}" for b in cb._band(gs, KS).values())
                  + " | press P/r " + " ".join(f"{b[0]:.2f}/{b[1]:.3f}" for b in cb._band(ps, KS).values()), flush=True)
        rec["ours"][tag] = r
    json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
