"""SAMPLING_RESULTS 9.66: the fixed-phase chi^2 profiles -- Delta chi^2 to the truth along the Omega_m-h line (fixed omega_m) and the sigma_8 line,
per tracer (calibrated HEFT kernel, S3 ladder, mixture) and per bin width (1 / 2 / 4 k_f for the HEFT kernel), joint coefficients.
    python cosmo3_pk_fixedscan_plot.py      -> figures/cosmo3_pk_fixedscan_profiles.{png,pdf}
"""
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as ST
ST.use_prd_style()
R = Path("/global/u1/c/cjacobus/LocalPM/results"); FIG = Path("/global/u1/c/cjacobus/LocalPM/figures")
OM = np.array([0.295, 0.305, 0.31522, 0.325, 0.335]); S8 = np.array([0.78, 0.795, 0.8079, 0.82, 0.835])
def prof(tag, k):
    f = R / f"cosmo3_pk_fixedscan_{tag}_joint_k{k}.json"
    if not f.exists():
        return None
    d = json.load(open(f)); c = {kk: sum(v) for kk, v in d["chi2"].items()}; t = c["truth"]
    return np.array([c["om295"], c["om305"], t, c["om325"], c["om335"]]) - t, np.array([c["s878"], c["s8795"], t, c["s882"], c["s8835"]]) - t
series = [("fogf", "HEFT, calibrated kernel (2 $k_f$ bins)", ST.SERIES[0], "-"), ("fogf_dkf1", "HEFT, calibrated kernel (1 $k_f$)", ST.SERIES[0], ":"),
          ("fogf_dkf4", "HEFT, calibrated kernel (4 $k_f$)", ST.SERIES[0], "--"), ("s3", "S3 ladder (2 $k_f$)", ST.SERIES[2], "-"),
          ("s3_dkf1", "S3 ladder (1 $k_f$)", ST.SERIES[2], ":"), ("s3_dkf4", "S3 ladder (4 $k_f$)", ST.SERIES[2], "--"), ("fog", "HEFT, mixture kernel (2 $k_f$)", ST.SERIES[1], "-")]
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.6))
for i, k in enumerate(("0.3", "0.2")):
    for tag, lab, col, ls in series:
        p = prof(tag, k)
        if p is None:
            continue
        ax[i, 0].plot(OM, p[0], ls, color=col, lw=1.6, marker="o", ms=3, label=lab if i == 0 else None)
        ax[i, 1].plot(S8, p[1], ls, color=col, lw=1.6, marker="o", ms=3)
    for j, (x0, nm) in enumerate(((0.31522, r"$\Omega_m$ (at fixed $\omega_m$)"), (0.8079, r"$\sigma_8$"))):
        a = ax[i, j]; a.axvline(x0, color=ST.MUTED, lw=0.8, ls=":"); a.axhline(0, color=ST.MUTED, lw=0.8, ls=":")
        a.set_ylim(-30, 80)
        if j == 0:
            a.set_ylabel(r"$\Delta\chi^2$ to the truth")
        if i == 1:
            a.set_xlabel(nm)
    ax[i, 0].text(0.03, 0.95, "(" + "abcd"[2 * i] + f")  $k_{{\\max}} = {k}$", transform=ax[i, 0].transAxes, va="top", fontsize=10); ax[i, 1].text(0.03, 0.95, "(" + "abcd"[2 * i + 1] + f")  $k_{{\\max}} = {k}$", transform=ax[i, 1].transAxes, va="top", fontsize=10)
ax[0, 0].legend(fontsize=7, loc="upper right", handlelength=2.2, bbox_to_anchor=(1.0, 0.86))
fig.subplots_adjust(left=0.11, right=0.985, bottom=0.1, top=0.985, wspace=0.32, hspace=0.12)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"cosmo3_pk_fixedscan_profiles.{ext}", dpi=200 if ext == "png" else None); print(f"-> figures/cosmo3_pk_fixedscan_profiles.{ext}")
