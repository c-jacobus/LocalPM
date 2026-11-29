"""Feedback runs vs no feedback (identical ICs): matter / gas / DM power suppression, baryon fraction in collapsed cells,
temperatures, and the star-formation history against Madau & Dickinson (2014). FLUID_RESULTS sec 12.

usage: python gas_feedback_analysis.py [RES]   (needs the gas_refbench `ours` runs: baseline + *_fb* variants)
-> results/gate_gas_feedback.json (key analysis_res{RES}), figures/gas_feedback_{pk,sfrd}_res{RES}.{pdf,png}
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RUNDIR = "/pscratch/sd/c/cjacobus/hyppm_runs/gasbench"
OUT = os.path.join(ROOT, "results", "gate_gas_feedback.json")
BOX = 500.0


def _fields(path, res):
    import gas_refbench as gb
    d = onp.load(path)
    dm = gb._cic(d["dm_pos"], res); dm = dm / dm.mean()
    g = onp.asarray(d["gas_rho"], float); g = g / g.mean()
    return d, dm, g


def main(res):
    import fluid_gates as fg
    from diffpm.cosmology import QUIJOTE_FIDUCIAL as P
    from hyppm.fluid import feedback as fbm
    from gas_refbench import _tstats
    fbar = P.Omega_b / P.Omega_m
    dx = BOX / res
    base_path = os.path.join(RUNDIR, f"ours_res{res}_gasr1_pc_minmod_grad4.npz")
    _, dm0, g0 = _fields(base_path, res)
    tot0 = (1 - fbar) * dm0 + fbar * g0
    runs = sorted(p for p in glob.glob(os.path.join(RUNDIR, f"ours_res{res}_gasr1_pc_minmod_grad4_fb*.npz")) if "eps0.047" in p)
    rec = dict(res=res, baseline=os.path.basename(base_path), runs={})
    curves = {}
    for p in runs:
        name = os.path.basename(p)[:-4].split("grad4_")[1]
        d, dm, g = _fields(p, res)
        tot = (1 - fbar) * dm + fbar * g
        sp = {k: fg._pk_cross(a - 1, b - 1, dx) for k, (a, b) in dict(total=(tot0, tot), gas=(g0, g), dm=(dm0, dm)).items()}
        # baryon fraction in collapsed cells (total contrast > 100): gas mass / total mass, in units of the cosmic fraction
        coll = tot > 100
        coll0 = tot0 > 100
        fb_coll = float((fbar * g[coll]).sum() / tot[coll].sum() / fbar) if coll.any() else float("nan")
        fb_coll0 = float((fbar * g0[coll0]).sum() / tot0[coll0].sum() / fbar)
        st = _tstats(onp.asarray(d["gas_T"]).ravel(), onp.asarray(d["gas_rho"]).ravel())
        vol = (BOX / P.h) ** 3
        sfr = d["fb_m_star"] / d["fb_dt_yr"] / vol
        zz = 1 / d["fb_a_mid"] - 1
        r = dict(T=st, baryon_frac_collapsed=fb_coll, baryon_frac_collapsed_nofb=fb_coll0,
                 m_star_Msun_per_Mpc3=float(d["fb_m_star"].sum() / vol), sfrd=sfr.tolist(), z=zz.tolist(),
                 sfrd_over_md14=(sfr / fbm.madau_dickinson(zz)).tolist(),
                 E_sn_1e50=float(d["fb_E_sn_injected"].sum()), E_agn_1e50=float(d["fb_E_agn_injected"].sum()) if "fb_E_agn_injected" in d else 0.0,
                 n_sn=float(d["fb_n_sn_events"].sum()), n_agn=float(d["fb_n_agn_events"].sum()) if "fb_n_agn_events" in d else 0.0,
                 t_forward=float(d["t_forward"]),
                 spectra={k: {a: onp.asarray(b).tolist() for a, b in v.items()} for k, v in sp.items()})
        rec["runs"][name] = r
        curves[name] = (sp, zz, sfr)
        sel = sorted({int(onp.argmin(abs(sp["total"]["k"] - q))) for q in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)})
        print(f"[fbA] {name}")
        for k in ("total", "gas", "dm"):
            print(f"      P_{k:5s} fb/nofb: " + " ".join(f"k={sp[k]['k'][i]:.2f} {sp[k]['ratio'][i]:.4f}" for i in sel), flush=True)
        print(f"      baryon fraction in cells with 1+delta_tot > 100: {fb_coll:.3f} of cosmic (no feedback {fb_coll0:.3f}); "
              f"T_mw {st['T_mw']:.3g} K, f(T>1e5) {st['f_gt_1e5']:.3f}, f(T>1e7) {st['f_gt_1e7']:.3f}; stars {r['m_star_Msun_per_Mpc3']:.3g} "
              f"M_sun/Mpc^3; SFRD/MD14 " + " ".join(f"{x:.2f}" for x in r["sfrd_over_md14"]) +
              f"; events SN {r['n_sn']:.0f} AGN {r['n_agn']:.0f}; forward {r['t_forward']:.2f} s", flush=True)
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[f"analysis_res{res}"] = rec
    json.dump(d, open(OUT + ".tmp", "w"), indent=1, default=float); os.replace(OUT + ".tmp", OUT)
    _figs(curves, res, fbm)


def _figs(curves, res, fbm):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    lab = lambda n: n.replace("fbstochastic", "stochastic").replace("fbmean", "mean").replace("_eps0.047", "").replace(
        "_m10-11.5", "").replace("_noagn", ", SN only").replace("_", " ")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True, layout="constrained")
    for name, (sp, _, _) in curves.items():
        for a, k in zip(ax, ("total", "gas", "dm")):
            a.semilogx(sp[k]["k"], sp[k]["ratio"], lw=1.0, label=lab(name))
    for a, t in zip(ax, (r"matter", r"gas", r"DM")):
        a.axhline(1, c="k", lw=0.5); a.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); a.set_title(t)
    ax[0].set_ylabel(r"$P_{\rm fb}/P_{\rm no\,fb}$"); ax[0].legend(frameon=False, fontsize=6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "figures", f"gas_feedback_pk_res{res}.{ext}"), dpi=200)
    fig, a = plt.subplots(figsize=(3.4, 2.6), layout="constrained")
    zz = onp.linspace(0, 8, 200)
    a.semilogy(zz, fbm.madau_dickinson(zz), "k--", lw=0.8, label=r"Madau and Dickinson (2014)")
    for name, (_, z, s) in curves.items():
        a.semilogy(z, s, "o-", ms=3, lw=0.9, label=lab(name))
    a.set_xlabel(r"$z$"); a.set_ylabel(r"$\dot\rho_*\ [M_\odot\,{\rm yr^{-1}\,Mpc^{-3}}]$"); a.legend(frameon=False, fontsize=6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "figures", f"gas_feedback_sfrd_res{res}.{ext}"), dpi=200)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 256)
