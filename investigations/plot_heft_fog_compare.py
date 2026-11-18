"""SAMPLING_RESULTS 9.118 (user, 2026-11-13: "field level and shot-noise-adjusted T/r(k) comparison of the potential-boosted FoG vs the old kernel").
HEFT galaxies in redshift space at matched ICs (4 Abacus boxes, their own phases), 512^3/Gpc, 1x mesh, 12 steps from 2LPT at a = 0.1 (the calibrated
dynamics of both): the potential-width LOS dispersion (cosmo3_gal_env.sh heft: D0 60, alpha 0.6, R 4 cells) against the old Gaussian-mixture FoG kernel
(heftmix: f_s 0.30, sigma 7 Mpc/h). Free coefficients refitted per model on k <= 0.3 and k <= 0.4 (heft_res_convergence.py). Raw T = sqrt(P_m / P_d),
r = P_x / sqrt(P_m P_d); stochasticity-corrected T_det, r_det with P_det = P_d - N, N = the measured HOD floor (hod_floor.py, 9.89), for all mu and for
mu < 0.5 / >= 0.5 (LOS = axis 2); and the post-fit residual power of each model.
    python plot_heft_fog_compare.py   -> figures/heft_fog_compare.{png,pdf}, results/heft_fog_compare.json"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S   # noqa: E402
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_resconv"); ROOT = Path(__file__).resolve().parents[1]; BOXES = ["3000", "3001", "3002", "3003"]
MOD = {"potential width (default)": dict(np.load(D / "conf_N256_np12_fogheft.npz")), "Gaussian-mixture kernel (old)": dict(np.load(D / "conf_N256_np12_fogheftmix.npz"))}
k = next(iter(MOD.values()))["k"]
FL = json.load(open(ROOT / "results" / "hod_floor_sat.json")); FB = ["0.02-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4"]; BE = [0.0, 0.1, 0.2, 0.3, 0.41]
fband = np.array([np.mean([FL[b][x]["Perr_over_Pshot"] for b in FL]) for x in FB]); NOISE = fband[np.clip(np.searchsorted(BE, k, side="right") - 1, 0, 3)] * 500.0 ** 3 / 37500.0
bands = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]; bm = lambda v: [float(np.nanmean(v[(k >= a) & (k < b)])) for a, b in bands]


def stats(c, kfit, mu=""):
    g = lambda q: np.mean([c[f"g{q}_{mu}{b}_k{kfit:g}"] for b in BOXES], 0)
    Pm, Pd, Px = g("Pm"), g("Pd"), g("Px"); Pdet = Pd - NOISE
    out = dict(T=np.sqrt(Pm / Pd), r=Px / np.sqrt(Pm * Pd), T_det=np.sqrt(Pm / Pdet), r_det=Px / np.sqrt(Pm * Pdet))
    if not mu:
        out["resid"] = np.mean([c[f"gPr_{b}_k{kfit:g}"] for b in BOXES], 0) / Pd
    return out


res = {}
for kfit in (0.3, 0.4):
    print(f"\ncoefficients fitted on k <= {kfit}; k bands {bands}")
    for mu, lab in (("", "all mu"), ("mu0_", "mu < 0.5"), ("mu1_", "mu >= 0.5")):
        for name, c in MOD.items():
            st = stats(c, kfit, mu); row = {q: bm(v) for q, v in st.items()}; res[f"k{kfit:g} {lab} {name}"] = row
            g = lambda v: " ".join(f"{x:.3f}" for x in v)
            print(f"  {lab:9s} {name:30s} | T_det {g(row['T_det'])} | r_det {g(row['r_det'])} | raw r {g(row['r'])}" + (f" | resid/data {g(row['resid'])}" if "resid" in row else ""))
    a, b = (stats(c, kfit) for c in MOD.values())
    print(f"  residual power, old kernel / potential width: " + " ".join(f"{x:.3f}" for x in bm(b["resid"] / a["resid"])))
    res[f"k{kfit:g} resid ratio old/potential"] = bm(b["resid"] / a["resid"])
json.dump(dict(bands=bands, floor_fraction=fband.tolist(), rows=res), open(ROOT / "results" / "heft_fog_compare.json", "w"), indent=1)
S.use_prd_style(0.85); fig, ax = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True); col = {"potential width (default)": S.SERIES[0], "Gaussian-mixture kernel (old)": S.SERIES[1]}
for j, (mu, lab) in enumerate((("", r"all $\mu$"), ("mu0_", r"$\mu<0.5$ (transverse)"), ("mu1_", r"$\mu\geq0.5$ (along the line of sight)"))):
    for name, c in MOD.items():
        st = stats(c, 0.4, mu)
        ax[0, j].plot(k, st["T_det"], color=col[name], lw=1.8, label=name); ax[0, j].plot(k, st["T"], color=col[name], lw=0.9, ls=":")
        ax[1, j].plot(k, st["r_det"], color=col[name], lw=1.8, label=name); ax[1, j].plot(k, st["r"], color=col[name], lw=0.9, ls=":")
    ax[0, j].set_title(lab); ax[0, j].axhline(1, color=S.INK, lw=0.6); ax[1, j].axhline(1, color=S.INK, lw=0.6); ax[1, j].set_xlabel(r"$k$ [$h$/Mpc]")
    for a_ in ax[:, j]:
        a_.axvline(0.3, color=S.INK, lw=0.5, ls=":"); a_.set_xlim(0, 0.41)
ax[0, 0].set_ylabel(r"$T_{\rm det}$ (solid), raw $T$ (dotted)"); ax[1, 0].set_ylabel(r"$r_{\rm det}$ (solid), raw $r$ (dotted)"); ax[0, 0].legend(fontsize=8)
ax[0, 0].set_ylim(0.7, 1.1); [a_.set_ylim(0.7, 1.1) for a_ in ax[0]]; [a_.set_ylim(0.75, 1.01) for a_ in ax[1]]
fig.suptitle("HEFT redshift-space galaxies vs Abacus at matched ICs (4 boxes, 512$^3$/Gpc, 12 steps; coefficients fitted to $k\\leq0.4$)\n"
             "potential-width LOS dispersion "
             "vs the old FoG kernel; solid = HOD stochasticity removed (measured floor)", fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"heft_fog_compare.{e}", dpi=140)
print("-> figures/heft_fog_compare.{png,pdf}, results/heft_fog_compare.json")
