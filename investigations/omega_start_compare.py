"""REALISTIC_HALO_MODEL.md 7.27: does the joint (Omega_m, phases) HMC forget its start? Truth-start chains vs TRUTH-FREE
chains (Omega_m a flat-prior draw per chain, phases the Wiener constrained realisation; OM_START=wfcr), same mock and
sampler. Panels: the post-warm-up Omega_m posteriors overlaid; every chain's full trace (truth-free from trajectory 0);
the Gelman-Rubin R-hat of the truth-free chains alone and of all chains pooled, against the trajectory count.
numpy + matplotlib only.
    python omega_start_compare.py TRUTH_TAG FREE_TAG [WARM_TRUTH WARM_FREE BURN_FREE]
        -> results/omega_hmc_start_compare_<FREE_TAG>.{png,pdf,json}
BURN_FREE (default = WARM_FREE): trajectories of the truth-free chains discarded before the posterior is taken."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"; C_T, C_F = "#2a78d6", "#d6402a"


def chains(tag):
    """per chain: (Omega_m trace, index of the first posterior sample -- the hist "phase" field of OM_MSL runs, else None)."""
    out = []
    for c in range(8):
        f = R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz"
        if f.exists():
            h = json.loads(str(np.load(f, allow_pickle=True)["hist"]))
            s0 = next((i for i, x in enumerate(h) if x.get("phase") == "sample"), None) if "phase" in h[0] else None
            out.append((np.array([x["om"] for x in h]), s0))
    return out


def rhat(P):
    P = [p for p in P if len(p) > 3]
    n = min(len(p) for p in P); P = [p[:n] for p in P]
    m = np.array([p.mean() for p in P]); W = np.mean([p.var(ddof=1) for p in P])
    return float(np.sqrt(((n - 1) / n * W + m.var(ddof=1)) / W))


def ess(P):
    tot = 0.0
    for o in P:
        x = o - o.mean(); ac = np.array([np.dot(x[:-l], x[l:]) / np.dot(x, x) for l in range(1, min(200, len(x) // 2))])
        cut = np.argmax(ac < 0.05) if (ac < 0.05).any() else len(ac); tot += len(o) / (1 + 2 * ac[:cut].sum())
    return float(tot)


def main(tt, ft, wt=50, wf=100, bf=None):
    bf = wf if bf is None else bf
    T_, F_ = chains(tt), chains(ft)
    T = [o for o, _ in T_]; F = [o for o, _ in F_]
    # truth-free burn: the chain's own first posterior sample when recorded (multiscale warm-up + frozen step), else bf
    bF = [b if b is not None else bf for _, b in F_]
    om_true = float(np.load(R / f"omega_hmc_{tt}" / "chain0" / "truth_slices.npz")["om"])
    PT = [o[wt:] for o in T]; PF = [o[b:] for o, b in zip(F, bF)]
    At, Af = np.concatenate(PT), np.concatenate(PF)
    # R-hat vs N: the truth-free chains (after the burn) alone, and with the truth-start chains (same post-burn length)
    Ns = np.unique(np.linspace(20, min(len(p) for p in PF), 25).astype(int)) if min(len(p) for p in PF) > 20 else np.array([])
    rf = [rhat([p[:n] for p in PF]) for n in Ns]
    ra = [rhat([p[:n] for p in PF] + [p[:n] for p in PT if len(p) >= n]) for n in Ns]
    rec = dict(truth_tag=tt, free_tag=ft, om_true=om_true, warm_truth=wt, warm_free=wf, burn_free=bF,
               free_starts=[float(o[0]) for o in F], free_lengths=[len(o) for o in F], truth_lengths=[len(o) for o in T],
               truth=dict(mean=float(At.mean()), sd=float(At.std()), rhat=rhat(PT), ess=ess(PT)),
               free=dict(mean=float(Af.mean()), sd=float(Af.std()), rhat=rhat(PF), ess=ess(PF)),
               rhat_all=rhat(PF + PT), rhat_vs_n=dict(n=Ns.tolist(), free=rf, all=ra))
    (RES / f"omega_hmc_start_compare_{ft}.json").write_text(json.dumps(rec, indent=1))
    for k in ("truth", "free"):
        r = rec[k]; print(f"{k:5s}: Om {r['mean']:.4f} +- {r['sd']:.4f}  R-hat {r['rhat']:.2f}  ESS {r['ess']:.0f}")
    print(f"truth-free starts {' '.join(f'{v:.3f}' for v in rec['free_starts'])}; R-hat all chains {rec['rhat_all']:.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw=dict(width_ratios=[1, 1.3, 0.9]))
    lo = min(At.min(), Af.min(), om_true) - 0.003; hi = max(At.max(), Af.max(), om_true) + 0.003
    bins = np.linspace(lo, hi, 45)
    ax[0].hist(At, bins=bins, histtype="step", lw=2.2, color=C_T, density=True,
               label=f"truth start: {At.mean():.4f} $\\pm$ {At.std():.4f} (R-hat {rec['truth']['rhat']:.2f})")
    ax[0].hist(Af, bins=bins, histtype="step", lw=2.2, color=C_F, density=True,
               label=f"truth-free: {Af.mean():.4f} $\\pm$ {Af.std():.4f} (R-hat {rec['free']['rhat']:.2f})")
    ax[0].axvline(om_true, color=INK, ls="--", lw=1.3, label=f"truth {om_true}")
    ax[0].set(xlabel="$\\Omega_m$", ylabel="posterior density (chains pooled)"); ax[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    for o in T:
        ax[1].plot(np.arange(len(o)), o, color=C_T, lw=0.9, alpha=0.45)
    for o in F:
        ax[1].plot(np.arange(len(o)), o, color=C_F, lw=1.2, alpha=0.85)
        ax[1].plot(0, o[0], "o", color=C_F, ms=5)
    ax[1].axhline(om_true, color=INK, ls="--", lw=1.2); ax[1].axvspan(0, max(bF), color=GRID, lw=0)
    ax[1].set(xlabel="trajectory", ylabel="$\\Omega_m$")
    ax[1].set_title("traces: truth-free (red; dots = prior-draw starts), truth start (blue); shaded = burn", fontsize=10, loc="left")
    if len(Ns):
        ax[2].plot(Ns, rf, color=C_F, lw=2, label="truth-free chains")
        ax[2].plot(Ns, ra, color=INK2, lw=2, ls="-.", label="all chains (both starts)")
    ax[2].axhline(1.1, color=INK, lw=1, ls=":"); ax[2].text(ax[2].get_xlim()[0], 1.11, " 1.1", fontsize=8, color=INK2)
    ax[2].set(xlabel="post-burn trajectories per chain", ylabel="R-hat ($\\Omega_m$)"); ax[2].legend(frameon=False, fontsize=8.5)
    for a in ax:
        a.grid(color=GRID, lw=0.8); a.spines[["top", "right"]].set_visible(False); a.tick_params(colors=INK2)
    fig.suptitle(f"Joint ($\\Omega_m$, phases) HMC: truth start ({tt}) vs truth-free start ({ft}: flat-prior $\\Omega_m$, "
                 f"Wiener CR phases) -- HEFT + FoG, $\\sigma_8$ fixed", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"omega_hmc_start_compare_{ft}.{ext}", dpi=150, facecolor="white")
    print(f"-> {RES / f'omega_hmc_start_compare_{ft}.png'}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], *(int(v) for v in a[3:6]))
