"""SAMPLING_RESULTS 9.76 figure: HEFT with a potential-based LOS dispersion vs FoG kernels, on 9.74's corrected forward.
(a) at the truth: field-level out-of-sample gain vs P(k) gain for every variant, by family; (b) the test boxes' residual power / shot noise;
(c, d) sigma_8 and Omega_m profile pulls at the P(k) and field level for the profiled variants.   -> figures/heft_virial_profiles.{png,pdf}"""
import json
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S
RES = Path(__file__).resolve().parents[1] / "results"; FIG = Path(__file__).resolve().parents[1] / "figures"
G = json.load(open(RES / "heft_virial_grid_k0.3.json")); T = json.load(open(RES / "heft_virial_theta_k0.3.json"))
META = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/heft_virial/meta.npz"); KC = META["KC"]
FAM = [("none", "no FoG", S.MUTED, "x"), ("mix", "Gaussian mixture", S.SERIES[1], "s"), ("k951", r"9.51 kernel ($\delta_L$-conditioned)", S.SERIES[4], "D"),
       ("vir", r"$\alpha\sqrt{D_R/3}$", S.SERIES[0], "o"), ("thr", r"$\alpha\sqrt{(D_4-D_0)_+/3}$", S.SERIES[2], "o"), ("thr2", r"$\alpha\sqrt{(D_2-D_0)_+/3}$", S.SERIES[3], "o"),
       ("band", "PGD band potential", S.SERIES[5], "^"), ("pgdvir", "PGD + band width", S.SERIES[5], "v"), ("pow", "power of depth", "#999999", ".")]
fam_of = lambda vn: vn.split("_")[0]
S.use_prd_style(0.85)
fig, ax = plt.subplots(2, 2, figsize=(11, 9))
a = ax[0, 0]; V = G["variants"]; ref = V["mix_s10_f0.2"]
for f, lab, col, mk in FAM:
    xs = [V[v]["pk_chi2"] - ref["pk_chi2"] for v in V if fam_of(v) == f]; ys = [V[v]["field"]["iso"]["U"] - ref["field"]["iso"]["U"] for v in V if fam_of(v) == f]
    if xs:
        a.scatter(xs, onp.array(ys) / 1e3, s=28, color=col, marker=mk, label=lab, zorder=3)
a.axhline(0, color=S.GRID, lw=1); a.axvline(0, color=S.GRID, lw=1); a.set_xlim(-160, 400); a.set_ylim(-11, 12)
a.set_xlabel(r"$\Delta\chi^2_{P(k)}$ at the truth (12 boxes)"); a.set_ylabel(r"$\Delta(-\ln L)_{\rm field}$ / $10^3$ (7 test boxes)")
a.legend(fontsize=8, loc="upper left"); a.text(0.97, 0.04, "(a)  vs the production mixture, $k\\leq0.3$", transform=a.transAxes, ha="right", fontsize=10)
a = ax[0, 1]
for vn, lab, col in (("none", "no FoG", S.MUTED), ("mix_s10_f0.2", "mixture (production)", S.SERIES[1]), ("k951_free", "9.51 kernel, free-chain values", S.SERIES[4]),
                     ("thr2_d45_a0.8", r"threshold, $D_2>45$, $\alpha$ 0.8", S.SERIES[3]), ("thr_d90_a0.75", r"threshold, $D_4>90$, $\alpha$ 0.75", S.SERIES[2]), ("vir_R2_a0.6_f1", r"$0.6\sqrt{D_2/3}$, all", S.SERIES[0])):
    rho = onp.array(V[vn]["field"]["iso"]["rho"]); a.plot(KC, rho, color=col, lw=1.8, label=lab)
a.set_xlim(0.0, 0.31); a.set_ylim(0.58, 0.72); a.set_xlabel(r"$k$ [$h$/Mpc]"); a.set_ylabel(r"$P_{\rm err}/P_{\rm shot}$ (test boxes)")
a.legend(fontsize=8, loc="upper right"); a.text(0.03, 0.04, "(b)", transform=a.transAxes, fontsize=10)
KEEP = ["none", "mix_s10_f0.2", "mix_s8_f0.2", "k951_stackB", "k951_suite", "k951_free", "thr_d60_a0.6", "thr_d90_a0.75", "thr2_d45_a0.8", "vir_R2_a0.6_f1", "band_a0.8_f1", "pgdvir_a0.8"]
PROF = {v: T["profiles"][v] for v in KEEP}
AP = json.load(open(RES / "heft_virial_alphaprof.json"))["thr D_4_k0.3"]; PROF["thr D_4, alpha profiled"] = {"pk_s8": AP["pk_s8"], "pk_om": AP["pk_om"], "fi_s8": AP["field_iso_s8"], "fi_om": AP["field_iso_om"], "fa_s8": None, "fa_om": None}
RL = json.load(open(RES / "heft_virial_theta_k0.3_real.json"))["profiles"]["none"]; PROF["REAL space, no RSD"] = RL
T = dict(T, profiles=PROF)
PV = [v for v in T["profiles"]]; yy = onp.arange(len(PV))[::-1]
for j, (par, lab) in enumerate((("s8", r"$\sigma_8$"), ("om", r"$\Omega_m$"))):
    a = ax[1, j]
    for off, key, col, nm in ((-0.22, "pk", S.SERIES[0], "P(k), 12 boxes"), (0.0, "fi", S.SERIES[1], "field, iso noise"), (0.22, "fa", S.SERIES[2], "field, aniso noise")):
        for y_, vn in zip(yy, PV):
            d = T["profiles"][vn].get(f"{key}_{par}")
            if d is not None:
                a.errorbar(d["pull"], y_ + off, xerr=1.0, fmt="o", ms=4, color=col, mfc="white" if d["edge"] else col, lw=1.2, label=nm if vn == PV[0] else None)
    a.axvline(0, color=S.INK, lw=0.8); a.axvspan(-1, 1, color=S.GRID, alpha=0.5, lw=0)
    a.set_yticks(yy); a.set_yticklabels(PV if j == 0 else [""] * len(PV), fontsize=8); a.set_xlabel(f"pull of {lab}, (min $-$ truth)/$\\sigma$"); a.set_xlim(-17, 33)
    a.text(0.03, 0.97, f"({'cd'[j]})", transform=a.transAxes, va="top", fontsize=10)
    if j == 0:
        a.legend(fontsize=8, loc="lower left")
fig.tight_layout(); FIG.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"heft_virial_profiles.{ext}", dpi=150)
print("-> figures/heft_virial_profiles.{png,pdf}")
