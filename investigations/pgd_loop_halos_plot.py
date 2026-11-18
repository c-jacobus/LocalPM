"""figures/pgd_loop_xv_halos.{png,pdf} from results/pgd_loop_halos.json (pgd_loop_halos.py): per-particle displacement error and halo
abundance vs the in-loop PGD alpha (positions + velocity, steps 7-12), Quijote fiducial #0 z = 0."""
import json
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[1]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"0": "#0b0b0b", "0.005": "#9ec5f4", "0.01": "#6da7ec", "0.015": "#3987e5", "0.02": "#256abf", "0.03": "#104281"}
rec = json.load(open(REPO / "results" / "pgd_loop_halos.json"))
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, ax = plt.subplots(2, 2, figsize=(10.5, 8.2), gridspec_kw=dict(hspace=0.3, wspace=0.25))
eb = onp.linspace(-2, 1.5, 71); ec = 10 ** (0.5 * (eb[:-1] + eb[1:]))
envs = list(next(iter(rec["runs"].values()))["err"].keys())[1:]
me = onp.array(rec["m_edges"]); mc = onp.sqrt(me[:-1] * me[1:]); hT = onp.array(rec["hmf_truth"], float)
so_c = [onp.sqrt(lo * hi) if hi < 1e16 else 1.7e15 for lo, hi in rec["so_bins"]]
for a, r in rec["runs"].items():
    c = COL[a]; lab = "production (no PGD)" if a == "0" else f"$\\alpha$ = {a}"
    h = onp.array(r["err_hist"], float); ax[0, 0].plot(ec, h / h.sum(), color=c, lw=1.8, label=lab)
    ax[0, 1].plot(range(len(envs)), [r["err"][k]["median"] for k in envs], "o-", color=c, lw=1.8, ms=4)
    ax[0, 1].plot(range(len(envs)), [r["err"][k]["p90"] for k in envs], "s:", color=c, lw=1.2, ms=3)
    hm = onp.array(r["hmf"], float); ok = hT > 0
    ax[1, 0].plot(mc[ok], hm[ok] / hT[ok], "o-", color=c, lw=1.8, ms=4)
    ax[1, 1].plot(so_c, list(r["so"].values()), "o-", color=c, lw=1.8, ms=4)
ax[0, 0].set_xscale("log"); ax[0, 0].set_xlabel("per-particle error |x - x$_{\\rm Gadget}$|  [Mpc/h]"); ax[0, 0].set_ylabel("fraction of particles")
ax[0, 0].legend(fontsize=8.5, frameon=False, loc="upper left")
ax[0, 1].set_xticks(range(len(envs))); ax[0, 1].set_xticklabels(["field", "haloes\n1e13-1e14", "haloes\n1e14-1e15", "haloes\n>1e15"])
ax[0, 1].set_ylabel("error [Mpc/h]: median (solid), 90th pct (dotted)"); ax[0, 1].set_xlabel("environment in the TRUTH")
for a in ax[1]:
    a.set_xscale("log"); a.axhline(1, color=INK2, lw=0.8); a.set_xlabel("halo mass  [M$_\\odot$/h]")
ax[1, 0].set_ylabel("FoF HMF: n$_{\\rm model}$ / n$_{\\rm Gadget}$"); ax[1, 0].set_ylim(0, 1.6)
ax[1, 1].set_ylabel("mass inside the truth R$_{200m}$: model / Gadget (median)"); ax[1, 1].set_ylim(0, 1.6)
for a, t in zip(ax.ravel(), ("(a) error distribution", "(b) error by environment", "(c) FoF halo mass function", "(d) SO mass at the truth haloes")):
    a.grid(True, color=GRID, lw=0.6); a.set_title(t, fontsize=10, loc="left")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.suptitle("PGD in the loop (positions + velocity, steps 7-12) vs alpha: particles and haloes against Quijote fiducial #0, z = 0", fontsize=10.5, x=0.01, ha="left")
for ext in ("png", "pdf"):
    out = REPO / "figures" / f"pgd_loop_xv_halos.{ext}"; fig.savefig(out, dpi=160 if ext == "png" else None, bbox_inches="tight"); print("wrote", out)
