"""The PROFILE likelihood of one self-mock (SAMPLING_RESULTS 9.126): U_min(theta) = min over phases of [|s|^2 / 2 + chi^2(s, theta) / 2], one
parameter varied at a time (the others at the fiducial), each point a phase MAP warm-started from the saved fiducial MAP + 60 L-BFGS iterations
(runs $R/cosmo3_sbi_prof/p_<j>_<m>, made with SB_P0 / SB_WARM). Row 1: U_min - U_min(fiducial). Row 2: its slope = the MAP score dU/dtheta_j,
against 0 (where the profile likelihood peaks) and against the simulations' mean MAP score at the truth (band = its scatter over data sets,
from the bank): the unbiased estimate is where the data's score crosses THAT, not zero.
    python plot_cosmo3_sbi_profile.py SIM BANK   -> figures/cosmo3_sbi_profile_<SIM>.png, results/cosmo3_sbi_profile_<SIM>.json"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SIM, BANK = int(sys.argv[1]), sys.argv[2]; sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402
from hyppm.plotting.style import use_prd_style, SERIES, MUTED   # noqa: E402
use_prd_style()
P0 = np.array([0.14302696453119998, 3.0366466285505247, 0.6736, 1.24808]); W = np.array([0.06, 0.9, 0.24, 0.45]); NM = [r"$\omega_m$", r"$\ln 10^{10}A_s$", r"$h$", r"$b_1$"]
quad = lambda Z: np.stack([np.ones(len(Z))] + [Z[:, i] for i in range(4)] + [Z[:, i] * Z[:, j] for i in range(4) for j in range(i, 4)], 1)
its, P, s8, T, U, pk, _ = F.load(BANK); S = T[:, -1, :4]; Z = (P - P0) / W; r = np.sqrt((Z ** 2).sum(1)); o = np.argsort(r)[:int(0.6 * len(P))]
beta = np.linalg.lstsq(quad(Z[o]), S[o], rcond=None)[0]; oj = np.argsort(r)[:int(0.3 * len(P))]; a = beta[0]; sdJ = (S[oj] - quad(Z[oj]) @ beta).std(0)
ids = sum([[int(f.stem.split('_')[1]) for f in sorted((F.R / f'cosmo3_sbi_{q}').glob('t_*.npz'))] for q in BANK.split('@')[0].split('+')], []); pos = ids.index(SIM)
Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; tp = F.crossfit(np.c_[np.log(np.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]], P, quad=False); adj, w = F.abc_one(F.crossfit(np.c_[T[:, -1], tp], P, quad=True), Y, pos)
pm = w @ adj; ps = np.sqrt(w @ (adj - pm) ** 2); out = dict(sim=SIM, truth=P[pos].tolist(), mean_score_at_truth=a.tolist(), score_sd=sdJ.tolist(), sbi_mean=pm[:4].tolist(), sbi_sd=ps[:4].tolist())
fig, ax = plt.subplots(2, 4, figsize=(13, 6.8), sharex="col")
for j in range(4):
    X, Um, Sc, U30 = [], [], [], []
    for m in range(7):
        z = np.load(F.R / f"cosmo3_sbi_prof/p_{j}_{m}" / f"t_{SIM:05d}.npz"); X.append(float(np.loadtxt(F.R / "cosmo3_sbi_prof/points.txt", dtype=str)[7 * j + m][2].split(",")[j])); Um.append(z["U"][-1]); U30.append(z["U"][-2]); Sc.append(z["t"][-1][j])
    X, Um, Sc, U30 = map(np.array, (X, Um, Sc, U30)); U0 = np.interp(P0[j], X, Um); cross = np.interp(a[j], Sc, X) if Sc[0] < Sc[-1] else np.interp(a[j], Sc[::-1], X[::-1])
    out[f"param{j}"] = dict(theta=X.tolist(), U=Um.tolist(), score=Sc.tolist(), dU_last30=(U30 - Um).tolist(), crossing=float(cross))
    print(f"{NM[j]:18s} truth {P[pos, j]:.4f}; profile U falls by {Um.max() - Um.min():.0f} across the box (min at theta = {X[np.argmin(Um)]:.4f}, a box edge: {np.argmin(Um) in (0, 6)}); score at the fiducial {np.interp(P0[j], X, Sc):.0f}"
          f" = {np.interp(P0[j], X, Sc) / sdJ[j]:+.0f} sd from 0, {(np.interp(P0[j], X, Sc) - a[j]) / sdJ[j]:+.1f} sd from the simulations' mean; crossing of the mean score at {cross:.4f} ({(cross - P[pos, j]) / ps[j]:+.1f} SBI sd from the truth); MAP drift over the last 30 its {np.abs(U30 - Um).max():.0f}")
    for k in range(2):
        ax[k, j].axvspan(pm[j] - ps[j], pm[j] + ps[j], color=SERIES[2], alpha=0.18, lw=0, label="SBI posterior $\\pm1\\sigma$ (unknown phases)" if j == 0 else None); ax[k, j].axvline(P[pos, j], color="k", ls=":", lw=1.2, label="truth" if j == 0 else None)
    ax[0, j].plot(X, Um - U0, "o-", color=SERIES[0], label="profile: $U_{\\min}(\\theta)-U_{\\min}$(fiducial)" if j == 0 else None); ax[0, j].set_title(NM[j])
    ax[1, j].plot(X, Sc, "o-", color=SERIES[0], label="data's MAP score $dU_{\\min}/d\\theta$" if j == 0 else None); ax[1, j].axhline(0, color=MUTED, lw=1, label="0: where the profile likelihood peaks" if j == 0 else None)
    ax[1, j].axhspan(a[j] - sdJ[j], a[j] + sdJ[j], color=SERIES[1], alpha=0.35, lw=0); ax[1, j].axhline(a[j], color=SERIES[1], lw=1.2, label="simulations' mean MAP score at the truth ($\\pm$ scatter)" if j == 0 else None); ax[1, j].set_xlabel(NM[j])
ax[0, 0].set_ylabel(r"$\Delta U_{\min}=-\Delta\ln\mathcal{L}_{\rm profile}$", fontsize=11); ax[1, 0].set_ylabel(r"MAP score $dU_{\min}/d\theta$", fontsize=11)
for a_ in ax.ravel():
    a_.tick_params(labelsize=9); a_.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
h0, l0 = ax[0, 0].get_legend_handles_labels(); h1, l1 = ax[1, 0].get_legend_handles_labels(); hl = dict(zip(l0 + l1, h0 + h1))
fig.legend(hl.values(), hl.keys(), frameon=False, fontsize=9, loc="lower center", ncol=3)
fig.suptitle(f"Profile likelihood over the phases, self-mock {SIM} (128$^3$, 500 Mpc/$h$, $k\\leq0.3$): one parameter varied, others at the fiducial", fontsize=11); fig.tight_layout(rect=(0, 0.09, 1, 1))
root = Path(__file__).resolve().parents[1]; f = root / "figures" / f"cosmo3_sbi_profile_{SIM}.png"; fig.savefig(f, dpi=160); (root / "results" / f"cosmo3_sbi_profile_{SIM}.json").write_text(json.dumps(out, indent=1)); print("->", f)
