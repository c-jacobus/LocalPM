"""SAMPLING_RESULTS 9.118 (user, 2026-11-13: "another T/r(k, mu) figure showing no FoG, kernel, and potential-boosted"). HEFT redshift-space galaxies vs the
Abacus HOD galaxies at matched ICs (4 boxes), 512^3/Gpc, 12 steps, coefficients fitted per model to k <= 0.4: no LOS dispersion, the old Gaussian-mixture
FoG kernel (f_s 0.30, sigma 7 Mpc/h) and the potential-boosted width (D0 60, alpha 0.6). T(k, mu) = sqrt(P_m / P_d), r = P_x / sqrt(P_m P_d) in four mu
bins (LOS = axis 2); solid = the HOD stochasticity removed (P_det = P_d - N, N the measured floor, hod_floor.py), dotted = raw.
    python plot_heft_fog_kmu.py   -> figures/heft_fog_kmu.{png,pdf}, results/heft_fog_kmu.json"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S   # noqa: E402
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_resconv"); ROOT = Path(__file__).resolve().parents[1]; BOXES = ["3000", "3001", "3002", "3003"]
MOD = [("no LOS dispersion", "none", S.SERIES[3]), ("Gaussian-mixture kernel (old)", "mix", S.SERIES[1]), ("potential-boosted width (default)", "pot", S.SERIES[0])]
C = {t: dict(np.load(D / f"conf_N256_np12_fogmu_{t}.npz")) for _, t, _ in MOD}; k = C["pot"]["k"]; MUE = C["pot"]["mu_edges"]; NMU = len(MUE) - 1
FL = json.load(open(ROOT / "results" / "hod_floor_sat.json")); FB = ["0.02-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4"]; BE = [0.0, 0.1, 0.2, 0.3, 0.41]
NOISE = np.array([np.mean([FL[b][x]["Perr_over_Pshot"] for b in FL]) for x in FB])[np.clip(np.searchsorted(BE, k, side="right") - 1, 0, 3)] * 500.0 ** 3 / 37500.0
bands = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]; bm = lambda v: [float(np.nanmean(v[(k >= a) & (k < b)])) for a, b in bands]


def st(c, j):
    g = lambda q: np.mean([c[f"g{q}_mu{j}_{b}_k0.4"] for b in BOXES], 0)
    Pm, Pd, Px = g("Pm"), g("Pd"), g("Px"); Pdet = Pd - NOISE
    return dict(T=np.sqrt(Pm / Pd), r=Px / np.sqrt(Pm * Pd), T_det=np.sqrt(Pm / Pdet), r_det=Px / np.sqrt(Pm * Pdet))


res = {}
print(f"k bands {bands}; mu bins {[f'{a:.2f}-{min(b, 1):.2f}' for a, b in zip(MUE[:-1], MUE[1:])]}")
for j in range(NMU):
    for lab, t, _ in MOD:
        s_ = st(C[t], j); row = {q: bm(v) for q, v in s_.items()}; res[f"mu{j} {t}"] = row
        g = lambda v: " ".join(f"{x:.3f}" for x in v)
        print(f"  mu {MUE[j]:.2f}-{min(MUE[j + 1], 1):.2f} {lab:34s} | T_det {g(row['T_det'])} | r_det {g(row['r_det'])}")
json.dump(dict(bands=bands, mu_edges=[float(m) for m in MUE], rows=res), open(ROOT / "results" / "heft_fog_kmu.json", "w"), indent=1)
S.use_prd_style(0.85); fig, ax = plt.subplots(2, NMU, figsize=(4.2 * NMU, 7.4), sharex=True, sharey="row")
for j in range(NMU):
    for lab, t, col in MOD:
        s_ = st(C[t], j)
        ls_ = (0, (5, 2)) if t == "none" else "-"
        ax[0, j].plot(k, s_["T_det"], color=col, lw=1.9, ls=ls_, label=lab); ax[0, j].plot(k, s_["T"], color=col, lw=0.9, ls=":")
        ax[1, j].plot(k, s_["r_det"], color=col, lw=1.9, ls=ls_, label=lab); ax[1, j].plot(k, s_["r"], color=col, lw=0.9, ls=":")
    ax[0, j].set_title(rf"${MUE[j]:.2f}\leq\mu<{min(MUE[j + 1], 1):.2f}$"); ax[1, j].set_xlabel(r"$k$ [$h$/Mpc]")
    for a_ in ax[:, j]:
        a_.axhline(1, color=S.INK, lw=0.6); a_.axvline(0.3, color=S.INK, lw=0.5, ls=":"); a_.set_xlim(0, 0.41)
ax[0, 0].set_ylabel(r"$T(k,\mu)$"); ax[1, 0].set_ylabel(r"$r(k,\mu)$")
ax[0, 0].set_ylim(0.6, 1.15); ax[1, 0].set_ylim(0.7, 1.005); ax[0, NMU - 1].legend(fontsize=8, loc="lower left")
fig.suptitle("HEFT redshift-space galaxies vs Abacus at matched ICs (4 boxes, 512$^3$/Gpc, 12 steps, coefficients fitted to $k\\leq0.4$):\n"
             "no line-of-sight dispersion vs the old FoG kernel vs the potential-boosted width, by $\\mu$ (LOS = $\\mu\\to1$); "
             "thick: HOD stochasticity removed, dotted: raw", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.93))
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"heft_fog_kmu.{e}", dpi=140)
print("-> figures/heft_fog_kmu.{png,pdf}, results/heft_fog_kmu.json")
