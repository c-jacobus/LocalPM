"""SAMPLING_RESULTS 9.26: the joint (Omega_m, phases) posteriors from TRUTH-FREE chains only (WF-CR starts at a prior-drawn Omega_m;
user 2026-10-28: "we will use truth-free only from now on"), split forward, periodic 128^3 / 250 Mpc/h. Burn-in: the first
max(100, 30%) post-release trajectories (the approach from the start value). Traces, per-seed posteriors, offsets.
    python plot_omega_truthfree.py figures/omega_truthfree_926.png results/omega_truthfree_926.json"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omega_chain_diag import tau_int  # noqa: E402

OM_TRUE = 0.3175
RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
# seed colours fixed per seed across figures (omega_multiseed_924: 0 blue, 2 aqua, 3 yellow, 4 magenta); validated per panel
COL = {0: "#2a78d6", 2: "#1baf7a", 3: "#eda100", 4: "#e87ba4", 5: "#008300", 6: "#e34948"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
SETS = {"HEFT + FoG": [(2, "msh_s2", 0), (3, "msh_s3", 0), (4, "msh_s4", 0)],
        "S3": [(0, "jt128s3split", 0), (5, "mss3_s5", 0), (6, "mss3_s6", 0)]}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), gridspec_kw=dict(width_ratios=[1.5, 1.1, 0.9]))
xg = onp.linspace(0.27, 0.41, 400)
out = {}
for row, (tr, chains) in enumerate(SETS.items()):
    aT, aP, aO = ax[row]
    rows = []
    for sd, tag, c in chains:
        h = json.loads(str(onp.load(RUNS / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz", allow_pickle=True)["hist"]))
        i0 = next(i for i, r in enumerate(h) if r["om"] != h[0]["om"])
        om = onp.array([r["om"] for r in h[i0:]]); nb = max(100, int(0.3 * len(om)))
        x = om[nb:]; t = tau_int(x); ess = len(x) / t
        r = dict(tracer=tr, seed=sd, tag=tag, chain=c, start=float(h[0]["om"]), n_post=len(om), burn=nb, n=len(x), mean=float(x.mean()),
                 sd=float(x.std()), tau=t, ess=ess, se=float(x.std() / onp.sqrt(ess)), halves=[float(x[:len(x) // 2].mean()), float(x[len(x) // 2:].mean())])
        rows.append(r)
        aT.axvspan(0, nb, color=GRID, alpha=0.25, lw=0)                 # each chain's own burn-in (overlapping spans)
        aT.plot(om, color=COL[sd], lw=0.9)
        aT.annotate(f"seed {sd}", (len(om), om[-30:].mean()), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
        bw = 1.06 * x.std() * len(x) ** -0.2 * 2.5
        kde = onp.exp(-0.5 * ((xg[:, None] - x[None]) / bw) ** 2).sum(1); kde /= onp.trapezoid(kde, xg)
        aP.plot(xg, kde, color=COL[sd], lw=2)
        pk = onp.interp(r["mean"], xg, kde)
        aP.plot([r["mean"]], [pk], "o", color=COL[sd], ms=8, mec="white", mew=2)
        left = r["mean"] < OM_TRUE                                      # labels left of the truth line go left (no collisions)
        aP.annotate(f"seed {sd}: {r['mean']:.3f}", (r["mean"], pk), xytext=(-6 if left else 6, 3), textcoords="offset points",
                    fontsize=8, color=INK, ha="right" if left else "left")
    out[tr] = rows
    aT.axhline(OM_TRUE, color=INK, lw=1.0, ls=":")
    aT.text(2, 0.403, "burn-in (shaded: first max(100, 30%))", color=MUTED, fontsize=7.5)
    aT.set_ylim(0.255, 0.41); aT.set_xlabel("trajectories since release"); aT.set_ylabel(r"$\Omega_m$")
    aT.set_title(f"{tr}: truth-free chains (WF-CR start at a prior draw)", fontsize=9, color=INK, loc="left")
    aP.axvline(OM_TRUE, color=INK, lw=1.0, ls=":")
    aP.text(OM_TRUE - 0.001, 0.02 * aP.get_ylim()[1], "truth 0.3175 ", color=MUTED, fontsize=8, ha="right", va="bottom")
    aP.set_xlabel(r"$\Omega_m$"); aP.set_ylabel("density"); aP.set_yticklabels([])
    aP.set_title("posterior after burn-in", fontsize=9, color=INK, loc="left")
    # offsets: thin bar = posterior sd, thick = sd / sqrt(ESS)
    for j, r in enumerate(rows):
        y = len(rows) - 1 - j
        aO.plot([r["mean"] - r["sd"] - OM_TRUE, r["mean"] + r["sd"] - OM_TRUE], [y, y], color=COL[r["seed"]], lw=1.2)
        aO.plot([r["mean"] - r["se"] - OM_TRUE, r["mean"] + r["se"] - OM_TRUE], [y, y], color=COL[r["seed"]], lw=4, solid_capstyle="round")
        aO.plot([r["mean"] - OM_TRUE], [y], "o", color=COL[r["seed"]], ms=8, mec="white", mew=2)
        aO.annotate(f"{r['mean'] - OM_TRUE:+.3f}  (ESS {r['ess']:.0f})", (r["mean"] - OM_TRUE, y), xytext=(0, 8), textcoords="offset points",
                    fontsize=8, color=INK, ha="center")
    aO.axvline(0, color=INK, lw=1.0, ls=":")
    aO.set_yticks(range(len(rows))); aO.set_yticklabels([f"seed {r['seed']}" for r in rows[::-1]]); aO.set_ylim(-0.6, len(rows) - 0.3)
    aO.set_xlim(-0.04, 0.06); aO.set_xlabel(r"$\Omega_m - \Omega_{m,\rm true}$"); aO.grid(axis="y", visible=False)
    aO.set_title("offset: thin = posterior sd, thick = sd/sqrt(ESS)", fontsize=9, color=INK, loc="left")
fig.suptitle(r"Joint ($\Omega_m$, phases) HMC, truth-free chains only -- split forward, periodic 128$^3$ / 250 Mpc/h, partial coordinates "
             "(SAMPLING_RESULTS 9.26)", fontsize=10, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.965))
fig.savefig(sys.argv[1], dpi=140, facecolor="white")
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
for tr, rows in out.items():
    for r in rows:
        print(f"{tr:10s} seed {r['seed']} ({r['tag']} c{r['chain']}, start {r['start']:.4f}): post {r['n_post']} burn {r['burn']} -> "
              f"{r['mean']:.4f} +- {r['sd']:.4f}  offset {r['mean'] - OM_TRUE:+.4f}  se {r['se']:.4f}  tau {r['tau']:.0f} ESS {r['ess']:.0f}  "
              f"halves {r['halves'][0]:.4f}/{r['halves'][1]:.4f}")
