"""REALISTIC_HALO_MODEL.md 7.30: Omega_m traces and post-warm-up histograms of the joint-shear chains (truth start,
truth-free) against the unsheared truth-start reference. numpy + matplotlib only.
    python omega_shear_compare.py REF_TAG SHEAR_TRUTH_TAG SHEAR_FREE_TAG [WARM] -> results/omega_shear_compare.{png,json}"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
INK, GRID = "#0b0b0b", "#e4e3df"; COL = {"ref": "#8a8a8a", "sht": "#2a78d6", "shw": "#d6402a"}


def chains(tag):
    out = []
    for c in range(8):
        f = R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz"
        if f.exists():
            out.append((c, np.array([x["om"] for x in json.loads(str(np.load(f, allow_pickle=True)["hist"]))])))
    return out


def main(ref, sht, shw, warm=50):
    G = {"ref": chains(ref), "sht": chains(sht), "shw": chains(shw)}
    lab = {"ref": f"unsheared truth start ({ref})", "sht": f"sheared truth start ({sht})", "shw": f"sheared truth-free ({shw})"}
    rec = {}
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
    bins = np.linspace(0.2, 0.45, 51)
    for k, cs in G.items():
        post = np.concatenate([o[warm:] for _, o in cs if len(o) > warm]) if cs else np.array([])
        rec[k] = dict(tag={"ref": ref, "sht": sht, "shw": shw}[k], n_chains=len(cs), lengths=[len(o) for _, o in cs],
                      chain_means=[float(o[warm:].mean()) for _, o in cs if len(o) > warm],
                      mean=float(post.mean()) if len(post) else None, sd=float(post.std()) if len(post) else None)
        for i, (c, o) in enumerate(cs):
            ax[0].plot(np.arange(len(o)), o, color=COL[k], lw=1.1, alpha=0.8, label=lab[k] if i == 0 else None)
        if len(post):
            ax[1].hist(post, bins=bins, histtype="step", lw=2, color=COL[k], density=True,
                       label=f"{lab[k].split(' (')[0]}: {post.mean():.3f} $\\pm$ {post.std():.3f}")
    for a in ax:
        a.axvline if False else None
    ax[0].axhline(0.3175, color=INK, ls="--", lw=1.2); ax[0].axhline(0.45, color=INK, ls=":", lw=1); ax[0].axhline(0.2, color=INK, ls=":", lw=1)
    ax[0].set(xlabel="trajectory", ylabel="$\\Omega_m$", ylim=(0.19, 0.46)); ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[1].axvline(0.3175, color=INK, ls="--", lw=1.2, label="truth 0.3175")
    ax[1].set(xlabel="$\\Omega_m$ (after trajectory %d)" % warm, ylabel="density"); ax[1].legend(frameon=False, fontsize=8.5)
    for a in ax:
        a.grid(color=GRID, lw=0.8); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Joint ($\\Omega_m$, phases) HMC: the joint shear (7.30) vs the unsheared reference -- dotted: the flat prior's walls",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RES / "omega_shear_compare.png", dpi=150, facecolor="white")
    (RES / "omega_shear_compare.json").write_text(json.dumps(rec, indent=1))
    for k, r in rec.items():
        print(k, r)


if __name__ == "__main__":
    main(*sys.argv[1:4], *(int(v) for v in sys.argv[4:5]))
