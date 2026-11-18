"""REALISTIC_HALO_MODEL.md 7.27: matched HEFT vs S3 joint (Omega_m, phases) posteriors on the small open box -- same mock
construction, sampler (partial + interweaving, L = 30), seeds and warm-up; truncated to a common trajectory count.
numpy + matplotlib only (runs without JAX).
    python omega_tracer_compare.py HEFT_TAG S3_TAG [N_WARM]   -> results/omega_hmc_heft_vs_s3.{png,pdf,json}"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"; OM_TRUE = 0.3175


def chains(tag):
    return [json.loads(str(np.load(R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz", allow_pickle=True)["hist"])) for c in range(4)]


def summary(H, N, w):
    P, taus = [], []
    for h in H:
        o = np.array([x["om"] for x in h[:N]])[w:]; P.append(o); x = o - o.mean()
        ac = np.array([np.dot(x[:-l], x[l:]) / np.dot(x, x) for l in range(1, min(200, len(x) // 2))])
        cut = np.argmax(ac < 0.05) if (ac < 0.05).any() else len(ac); taus.append(1 + 2 * ac[:cut].sum())
    m = np.array([p.mean() for p in P]); W = np.mean([p.var(ddof=1) for p in P]); n = len(P[0])
    Rh = float(np.sqrt(((n - 1) / n * W + m.var(ddof=1)) / W)); A = np.concatenate(P)
    return dict(N=N, mean=float(A.mean()), sd=float(A.std()), q16=float(np.percentile(A, 16)), q84=float(np.percentile(A, 84)),
                chain_means=m.tolist(), rhat=Rh, ess=float(sum(n / t for t in taus)), tau=[float(t) for t in taus],
                acc=float(np.mean([x["acc"] for h in H for x in h[w:N]])), sec_per_traj=float(np.mean([(h[N - 1]["t"] - h[w]["t"]) / (N - 1 - w) for h in H]))), P


def main(ht, st, w=50):
    Hh, Hs = chains(ht), chains(st)
    N = min(min(len(h) for h in Hh), min(len(h) for h in Hs))
    sh, Ph = summary(Hh, N, w); ss, Ps = summary(Hs, N, w)
    rec = dict(heft_tag=ht, s3_tag=st, n_warm=w, matched_N=N, om_true=OM_TRUE, heft=sh, s3=ss)
    (RES / "omega_hmc_heft_vs_s3.json").write_text(json.dumps(rec, indent=1))
    for nm, s in (("HEFT", sh), ("S3", ss)):
        print(f"{nm:5s} N={N}: Om {s['mean']:.4f} +- {s['sd']:.4f} (16-84% {s['q16']:.4f}-{s['q84']:.4f}); chain means "
              + " ".join(f"{v:.4f}" for v in s["chain_means"]) + f"; R-hat {s['rhat']:.2f}; ESS {s['ess']:.0f}; acc {s['acc']:.2f}; {s['sec_per_traj']:.1f} s/traj")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    bins = np.linspace(min(np.concatenate(Ph + Ps).min(), OM_TRUE) - 0.002, max(np.concatenate(Ph + Ps).max(), OM_TRUE) + 0.002, 45)
    for P, s, col, nm in ((Ph, sh, "#2a78d6", "HEFT + FoG"), (Ps, ss, "#eb6834", "collapse tracer (S3)")):
        ax[0].hist(np.concatenate(P), bins=bins, histtype="step", lw=2.2, color=col, density=True,
                   label=f"{nm}: {s['mean']:.4f} $\\pm$ {s['sd']:.4f}  (R-hat {s['rhat']:.2f}, ESS {s['ess']:.0f})")
    ax[0].axvline(OM_TRUE, color=INK, ls="--", lw=1.4, label=f"truth {OM_TRUE}")
    ax[0].set(xlabel="$\\Omega_m$", ylabel="posterior density (4 chains pooled)"); ax[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    for a, P, col, nm in ((ax[1], Ph, "#2a78d6", "HEFT + FoG"), (ax[2], Ps, "#eb6834", "collapse tracer (S3)")):
        for i, p in enumerate(P):
            a.plot(np.arange(w, w + len(p)), p, lw=1.1, color=col, alpha=0.35 + 0.15 * i)
        a.axhline(OM_TRUE, color=INK, ls="--", lw=1.2); a.set_ylim(bins[0], bins[-1])
        a.set(xlabel="trajectory", ylabel="$\\Omega_m$"); a.set_title(f"{nm}: the 4 chains' traces", fontsize=10.5, loc="left")
    for a in ax:
        a.grid(color=GRID, lw=0.8); a.spines[["top", "right"]].set_visible(False); a.tick_params(colors=INK2)
    fig.suptitle(f"Joint ($\\Omega_m$, phases) HMC from the truth, matched: {N} trajectories per chain, 4 chains each, warm-up {w} "
                 f"(open box 250 Mpc/h, footprint 125 Mpc/h, $\\sigma_8$ fixed, partial + interweaving, L = 30)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"omega_hmc_heft_vs_s3.{ext}", dpi=150, facecolor="white")
    print(f"-> {RES / 'omega_hmc_heft_vs_s3.png'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
