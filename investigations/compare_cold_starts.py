"""Convergence of two COLD-START chains that differ only in their initial guess.

Same mock, same Option A schedule, same shell-Fisher-preconditioned L-BFGS, same RSD and
systematics; the only difference is which prior draw the chain starts from (`CR_SEED_START`).
Two chains agreeing shell-by-shell is evidence the anneal's endpoint is a property of the
posterior and the schedule, not of where the walk began.

Encoding follows the ordered/categorical split: the six k-shells are ORDERED, so they take a
sequential single-hue ramp (light = largest scale, dark = smallest); the two CHAINS are two
identities, so they take a CVD-safe blue/orange pair in panel 1 and a linestyle (solid/dashed) in
panels 2-3 -- identity is never carried by colour alone. One measure per axis, no dual axes.
"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "font.size": 9, "axes.labelsize": 10, "legend.frameon": False,
})
INK, MUTED = "#1a1a1a", "#6b6b6b"
CHAIN_C = ["#1f5fa9", "#d1730a"]        # blue / orange: the classic CVD-safe identity pair
CHAIN_LS = ["-", "--"]


def load(tag):
    p = RUNS / f"rsd_smooth_{tag}" / "history.json"
    if not p.exists():
        return None
    return json.load(open(p))


def main():
    tags = sys.argv[1:] or ["prod256", "cold21"]
    labels = [f"seed {t.replace('cold','')}" if t.startswith("cold") else "seed 7 (archived)"
              for t in tags]
    runs = [(t, l, load(t)) for t, l in zip(tags, labels)]
    runs = [(t, l, h) for t, l, h in runs if h]
    if len(runs) < 2:
        raise SystemExit(f"need two histories; found {[t for t,_,_ in runs]}")
    ke = runs[0][2]["k_edges"]
    nsh = len(runs[0][2]["history"][0]["cos"])
    shell_c = plt.cm.viridis(onp.linspace(0.08, 0.86, nsh))[:, :3]
    kc = [0.5 * (ke[i] + ke[i + 1]) for i in range(nsh)]

    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=150)

    # 1. loss -- two identities, so two hues + legend
    for i, (t, lab, h) in enumerate(runs):
        H = h["history"]
        # the two chains land on top of each other to 4 decimals, so a plain overplot hides one
        # of them entirely: draw the first thick and pale, the second thin and dashed over it.
        kw = dict(lw=3.4, alpha=0.40) if i == 0 else dict(lw=1.3, ls="--")
        ax[0].semilogy([e["it"] for e in H], [e["loss"] for e in H],
                       color=CHAIN_C[i], label=lab, **kw)
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel(r"$-\log$ posterior")
    ax[0].set_title("objective (rises at each stop: the band admits more modes)",
                fontsize=8.5, color=INK)
    ax[0].legend(fontsize=8.5, loc="upper right")

    # 2. cos(dphi) per shell vs iteration -- shell = sequential ramp, chain = linestyle
    for i, (t, lab, h) in enumerate(runs):
        H = h["history"]
        for sh in range(nsh - 1):          # drop the last shell (always ~0, adds no information)
            kw = dict(lw=3.2, alpha=0.35) if i == 0 else dict(lw=1.3, ls="--")
            ax[1].plot([e["it"] for e in H], [e["cos"][sh] for e in H],
                       color=shell_c[sh],
                       label=(rf"$k\in[{ke[sh]:.3f},{ke[sh+1]:.3f})$" if i == 0 else None), **kw)
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel(r"$\cos(\Delta\phi)$")
    ax[1].set_ylim(-0.08, 1.02)
    ax[1].axhline(0, color=MUTED, lw=0.6)
    ax[1].set_title("initial-field phase agreement, by shell", fontsize=10, color=INK)
    h1, l1 = ax[1].get_legend_handles_labels()
    h1 += [plt.Line2D([], [], color=MUTED, lw=3.2, alpha=0.35),
           plt.Line2D([], [], color=MUTED, lw=1.3, ls="--")]
    l1 += [runs[0][1], runs[1][1]]
    ax[1].legend(h1, l1, fontsize=6.4, loc="center left", ncol=1)

    # 3. converged state per shell -- the two chains overlaid
    for i, (t, lab, h) in enumerate(runs):
        last = h["history"][-1]
        ax[2].plot(kc, last["cos"], CHAIN_LS[i], color=CHAIN_C[i], marker="o", ms=4.5,
                   lw=1.8, label=rf"{lab}: $\cos(\Delta\phi)$")
        ax[2].plot(kc, last["A"], CHAIN_LS[i], color=CHAIN_C[i], marker="s", ms=4.0,
                   lw=1.2, alpha=0.55, label=rf"{lab}: $A=\sqrt{{P_{{\rm fit}}/P_{{\rm true}}}}$")
    ax[2].set_xscale("log"); ax[2].set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax[2].set_ylabel("converged value"); ax[2].set_ylim(-0.05, 1.15)
    ax[2].axhline(1.0, color=MUTED, lw=0.8, ls=":")
    ax[2].set_title("converged state", fontsize=10, color=INK)
    ax[2].legend(fontsize=7, loc="lower left")

    for a in ax:
        a.grid(alpha=0.18, lw=0.6)
        for sp in a.spines.values():
            sp.set_color(INK)
    fig.suptitle("two cold-start chains, identical in everything but the initial guess  "
                 r"($256^3$ / 1 $h^{-1}$Gpc, 8 open chunks of 500 Mpc/h, RSD + HEFT bias)",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = Path("../results/cold_start_convergence.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"    wrote {out}", flush=True)

    print("\n=== converged state (final iterate) ===")
    hdr = "  ".join(f"{ke[i]:.3f}-{ke[i+1]:.3f}" for i in range(nsh))
    print(f"    {'chain':<22} {hdr}")
    for t, lab, h in runs:
        last = h["history"][-1]
        print(f"    {lab:<22} " + "  ".join(f"{c:+.3f}      " for c in last["cos"])
              + f"   loss {last['loss']:.5e}")
        print(f"    {'  A':<22} " + "  ".join(f"{a:.3f}      " for a in last["A"]))
    d = [abs(runs[0][2]["history"][-1]["cos"][i] - runs[1][2]["history"][-1]["cos"][i])
         for i in range(nsh)]
    print(f"\n    max |Delta cos| between chains = {max(d):.4f}")


if __name__ == "__main__":
    main()
