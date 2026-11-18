"""REALISTIC_HALO_MODEL.md 7.33: posterior summary of the production-likelihood chains -- per chain and pooled Omega_m from
the samples (hist phase "sample"), R-hat across all chains and within each start group, ESS, and the trace / histogram
figure. numpy + matplotlib only.  python omega_prodlik_summary.py TAG_TRUTH TAG_FREE -> results/omega_prodlik_summary.{png,json}"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
import os
TITLE = os.environ.get("SUM_TITLE", "Joint ($\\Omega_m$, phases) HMC")
OUTN = os.environ.get("SUM_OUT", "omega_prodlik_summary")


def load(tag):
    out = []
    for c in range(8):
        f = R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz"
        if f.exists():
            h = json.loads(str(np.load(f, allow_pickle=True)["hist"]))
            om = np.array([x["om"] for x in h]); ph = np.array([x.get("phase") == "sample" for x in h])
            out.append((c, om, ph))
    return out


def tau(o):
    x = o - o.mean(); n = len(x)
    if n < 10:
        return float(n)
    ac = [np.dot(x[:-l], x[l:]) / np.dot(x, x) for l in range(1, min(200, n // 2))]
    cut = next((i for i, v in enumerate(ac) if v < 0.05), len(ac)); return 1 + 2 * sum(ac[:cut])


def rhat(P):
    n = min(len(p) for p in P); Q = [p[:n] for p in P]
    m = np.array([q.mean() for q in Q]); W = np.mean([q.var(ddof=1) for q in Q])
    return float(np.sqrt(((n - 1) / n * W + m.var(ddof=1)) / W))


def main(tt, tf):
    G = {"truth start": load(tt), "truth-free": load(tf)}
    rec = {}; allP = []
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
    col = {"truth start": "#2a78d6", "truth-free": "#d6402a"}
    bins = np.linspace(0.2, 0.45, 41)
    for k, cs in G.items():
        P = [o[ph] for _, o, ph in cs if ph.sum() > 10]
        allP += P
        for i, (c, o, ph) in enumerate(cs):
            ax[0].plot(np.arange(len(o)), o, color=col[k], lw=1.1, alpha=0.85, label=k if i == 0 else None)
            if ph.any():
                ax[0].axvline(np.argmax(ph), color=col[k], lw=0.6, ls=":", alpha=0.6)
        if P:
            A = np.concatenate(P); ess = sum(len(p) / tau(p) for p in P)
            rec[k] = dict(chains=[dict(chain=c, n_sample=int(ph.sum()), mean=float(o[ph].mean()) if ph.sum() else None,
                                       sd=float(o[ph].std()) if ph.sum() else None, start=float(o[0])) for c, o, ph in cs],
                          pooled_mean=float(A.mean()), pooled_sd=float(A.std()), ess=float(ess), rhat=rhat(P) if len(P) > 1 else None)
            ax[1].hist(A, bins=bins, histtype="step", lw=2, color=col[k], density=True,
                       label=f"{k}: {A.mean():.3f} $\\pm$ {A.std():.3f} (ESS {ess:.0f})")
    if len(allP) > 1:
        A = np.concatenate(allP)
        rec["all"] = dict(pooled_mean=float(A.mean()), pooled_sd=float(A.std()), rhat=rhat(allP), ess=float(sum(len(p) / tau(p) for p in allP)))
    for a in ax:
        a.grid(color="#e4e3df", lw=0.8); a.spines[["top", "right"]].set_visible(False)
    ax[0].axhline(0.3175, color="#0b0b0b", ls="--", lw=1.2); ax[0].set(xlabel="trajectory (dotted: first sample)", ylabel="$\\Omega_m$", ylim=(0.19, 0.46))
    ax[0].legend(frameon=False, fontsize=9)
    ax[1].axvline(0.3175, color="#0b0b0b", ls="--", lw=1.2, label="truth 0.3175")
    ax[1].set(xlabel="$\\Omega_m$ (samples)", ylabel="density"); ax[1].legend(frameon=False, fontsize=8.5)
    fig.suptitle(TITLE + ": truth-free chains from "
                 "prior draws vs truth start", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(RES / f"{OUTN}.png", dpi=150, facecolor="white")
    (RES / f"{OUTN}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
