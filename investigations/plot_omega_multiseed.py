"""SAMPLING_RESULTS 9.24 figure: the multi-seed joint (Omega_m, phases) chains on the split forward -- Omega_m traces, per-seed
posteriors, offset vs the mock's realised low-k power, and the band-power / r(k) diagnostic of omega_chain_diag.py.
    python plot_omega_multiseed.py results/omega_chain_diag_924.json figures/omega_multiseed_924.png"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OM_TRUE = 0.3175
COL = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a", 3: "#eda100", 4: "#e87ba4"}     # dataviz categorical slots 1-5 (validated)
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
d = json.load(open(sys.argv[1]))
EDGES = d["bands"]; BC = [0.05, 0.15, 0.25, 0.35, 0.5, 0.8]
BL = ["<0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.6", ">0.6"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
(aT, aP, aO), (aW, aR, aC) = ax

chains = [c for c in d["chains"] if c["n_post"] > 20]
# HEFT only for the seed comparison (seed 0 S3 chains drawn thin, grey-labelled)
for c in chains:
    h = json.loads(str(onp.load(RUNS / f"omega_hmc_{c['tag']}" / f"chain{c['chain']}" / "state.npz", allow_pickle=True)["hist"]))
    i0 = next(i for i, r in enumerate(h) if r["om"] != h[0]["om"])
    c["trace"] = onp.array([r["om"] for r in h[i0:]])
heft = [c for c in chains if c["tag"].startswith(("msh", "jt128h"))]
s3 = [c for c in chains if c["tag"].startswith(("jt128s3", "mss3"))]

# (a) traces
for c in heft:
    aT.plot(c["trace"], color=COL[c["seed"]], lw=1.0 if c["chain"] == 3 else 0.8, ls="-" if c["chain"] == 3 else (0, (3, 2)), alpha=0.9)
for s in sorted({c["seed"] for c in heft}):
    lst = max((c for c in heft if c["seed"] == s), key=lambda c: len(c["trace"]))
    n = min(len(lst["trace"]), 1000)
    aT.annotate(f"seed {s}", (n, lst["trace"][n - 40:n].mean()), xytext=(4, {3: 6, 4: -6}.get(s, 0)), textcoords="offset points", color=INK, fontsize=8, va="center")
aT.axhline(OM_TRUE, color=INK, lw=1.0, ls=":")
aT.set_xlim(0, 1080); aT.set_xlabel("trajectories since release"); aT.set_ylabel(r"$\Omega_m$")
aT.set_title("HEFT chains (solid: truth start, dashed: WF-CR start at 0.271)", fontsize=9, color=INK, loc="left")

# (b) posteriors per seed (pooled chains, first 100 post-release trajectories dropped)
xg = onp.linspace(0.27, 0.40, 400)
for s in sorted({c["seed"] for c in heft}):
    x = onp.concatenate([c["trace"][100:] for c in heft if c["seed"] == s])
    bw = 1.06 * x.std() * len(x) ** -0.2 * 2.5                           # widened: correlated samples (tau 35-100)
    kde = onp.exp(-0.5 * ((xg[:, None] - x[None]) / bw) ** 2).sum(1); kde /= onp.trapezoid(kde, xg)
    aP.plot(xg, kde, color=COL[s], lw=2)
    m = x.mean(); aP.plot([m], [onp.interp(m, xg, kde)], "o", color=COL[s], ms=8, mec="white", mew=2)
    aP.annotate(f"seed {s}: {m:.3f}", (m, onp.interp(m, xg, kde)), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
aP.axvline(OM_TRUE, color=INK, lw=1.0, ls=":"); aP.text(OM_TRUE - 0.001, 0.02 * aP.get_ylim()[1], "truth 0.3175 ", color=MUTED, fontsize=8, va="bottom", ha="right")
aP.set_xlabel(r"$\Omega_m$"); aP.set_ylabel("density"); aP.set_yticklabels([])
aP.set_title("posteriors (HEFT, chains pooled per seed)", fontsize=9, color=INK, loc="left")

# (c) offset vs realised k < 0.1 power of the TRUTH (prior units)
for s in sorted({c["seed"] for c in heft}):
    cs = [c for c in heft if c["seed"] == s]
    x = onp.concatenate([c["trace"][100:] for c in cs]); ess = sum(c["ess"] for c in cs)
    p0 = cs[0]["truth_pow_vs_prior"][0]
    aO.errorbar(p0, x.mean() - OM_TRUE, yerr=x.std() / onp.sqrt(ess), fmt="o", color=COL[s], ms=8, mec="white", mew=2, elinewidth=1.2, capsize=0)
    aO.annotate(f"seed {s}", (p0, x.mean() - OM_TRUE), xytext=(7, 3), textcoords="offset points", fontsize=8, color=INK)
aO.axhline(0, color=INK, lw=1.0, ls=":")
aO.set_xlabel(r"truth's realised power / prior,  $k<0.1$"); aO.set_ylabel(r"posterior mean $-\ \Omega_{m,\rm true}$")
aO.set_title("offset vs the mock's large-scale power (bars: sd / sqrt(ESS))", fontsize=9, color=INK, loc="left")

# (d)-(f) band diagnostics: mean over post-release snapshots (>= 50 trajectories after release), truth-start HEFT chains
def snapmean(c, key):
    rows = [r[key] for r in c["snaps"] if r["it"] >= c["release_it"] + 50]
    return onp.mean(rows, 0), onp.std(rows, 0)
xo = onp.linspace(-0.012, 0.012, 5)
for j, s in enumerate(sorted({c["seed"] for c in heft})):
    c = [c for c in heft if c["seed"] == s and c["chain"] == 3][0]
    for a_, key in ((aW, "pow_vs_prior"), (aR, "pow_vs_truth"), (aC, "r")):
        m, sd = snapmean(c, key)
        xb = onp.array(BC) * (1 + 4 * xo[j])
        a_.errorbar(xb, m, yerr=sd, fmt="-o", color=COL[s], ms=4.5, lw=1.5, elinewidth=0.8, capsize=0, label=f"seed {s}")
    aW.plot(onp.array(BC) * (1 + 4 * xo[j]), c["truth_pow_vs_prior"], "x", color=COL[s], ms=6, mew=1.5)
for a_ in (aW, aR, aC):
    a_.set_xscale("log"); a_.set_xticks(BC); a_.set_xticklabels(BL, fontsize=8); a_.minorticks_off(); a_.set_xlabel(r"$k$ band [h/Mpc]")
aW.axhline(1, color=INK, lw=1.0, ls=":"); aR.axhline(1, color=INK, lw=1.0, ls=":")
aW.set_ylabel(r"state $|\delta_L|^2$ / prior $P(k;\Omega_m^{\rm state})$")
aW.set_title("state power vs prior at its own Omega_m (o)  |  truth vs prior (x)", fontsize=9, color=INK, loc="left")
aR.set_ylabel(r"state $|\delta_L|^2$ / truth $|\delta_L|^2$"); aR.set_title("state power vs the truth's realised power", fontsize=9, color=INK, loc="left")
aC.set_ylabel(r"$r(k)$ with the true $\delta_L$"); aC.set_ylim(-0.05, 1.02); aC.set_title("cross-correlation with the truth", fontsize=9, color=INK, loc="left")
aC.legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle(r"Joint ($\Omega_m$, phases) HMC, split forward, periodic 128$^3$ / 250 Mpc/h, HEFT + FoG, partial coordinates  "
             r"(SAMPLING_RESULTS 9.24; seed 0 = jt128hsplit, seeds 1-4 = msh_s*)", fontsize=10, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.965))
fig.savefig(sys.argv[2], dpi=140, facecolor="white")
print("wrote", sys.argv[2])
# table to stdout
for s in sorted({c["seed"] for c in heft}):
    cs = [c for c in heft if c["seed"] == s]; x = onp.concatenate([c["trace"][100:] for c in cs]); ess = sum(c["ess"] for c in cs)
    print(f"seed {s}: Om {x.mean():.4f} sd {x.std():.4f} se {x.std()/onp.sqrt(ess):.4f} offset {x.mean()-OM_TRUE:+.4f} "
          f"truth P/prior " + " ".join(f"{v:.3f}" for v in cs[0]["truth_pow_vs_prior"]))
for c in s3:
    print(f"S3 seed {c['seed']} chain {c['chain']}: Om {c['trace'][100:].mean():.4f} sd {c['trace'][100:].std():.4f}")
