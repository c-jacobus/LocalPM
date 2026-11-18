"""REALISTIC_HALO_MODEL.md 7.33-7.35: chain histories of the truth-free trials -- per run (row): Omega_m, U and step size per
trajectory for every truth-free chain (colour), the truth-start chains faint grey; vertical marks at each chain's release
(end of the Omega_m hold) and first counted sample. numpy + matplotlib only.
    python omega_chain_histories.py OUT 'LABEL:FREE_TAG:TRUTH_TAG' [...]   -> results/OUT.png"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
COLS = ["#2a78d6", "#d6402a", "#2a9d5c", "#9a4fd0", "#e08a1e", "#1aa3b8"]


def load(tag):
    out = []
    for c in range(8):
        f = R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True); h = json.loads(str(z["hist"])); da = json.loads(str(z["da"]))
            out.append(dict(c=c, om=np.array([x["om"] for x in h]), U=np.array([x["U"] for x in h]), eps=np.array([x["eps"] for x in h]),
                            acc=np.array([x["acc"] for x in h]), release=da.get("hold_until"),
                            first=next((i for i, x in enumerate(h) if x.get("phase") == "sample"), None)))
    return out


def main(out, specs):
    fig, ax = plt.subplots(len(specs), 3, figsize=(17, 3.9 * len(specs)), squeeze=False,
                           gridspec_kw=dict(width_ratios=[1.5, 1.2, 0.8]))
    for r, spec in enumerate(specs):
        label, tf, tt = spec.split(":")
        T, F = load(tt), load(tf)
        for ch in T:
            ax[r, 0].plot(ch["om"], color="#9b9b9b", lw=0.8, alpha=0.7); ax[r, 1].plot(ch["U"] / 1e3, color="#9b9b9b", lw=0.6, alpha=0.6)
        for i, ch in enumerate(F):
            col = COLS[i % len(COLS)]
            ax[r, 0].plot(ch["om"], color=col, lw=1.1, label=f"chain {ch['c']} (start {ch['om'][0]:.3f})")
            ax[r, 1].plot(ch["U"] / 1e3, color=col, lw=0.8)
            ax[r, 2].plot(ch["eps"], color=col, lw=0.9)
            for a in ax[r, :2]:
                if ch["release"]:
                    a.axvline(ch["release"], color=col, lw=0.7, ls="--", alpha=0.6)
                if ch["first"] is not None:
                    a.axvline(ch["first"], color=col, lw=0.7, ls=":", alpha=0.6)
        ax[r, 0].axhline(0.3175, color="#0b0b0b", ls="--", lw=1.1); ax[r, 0].set(ylim=(0.19, 0.46), ylabel="$\\Omega_m$")
        ax[r, 0].set_title(f"{label}: truth-free chains (colour), truth start (grey); dashed = release, dotted = first sample",
                           fontsize=9.5, loc="left")
        ax[r, 0].legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
        ax[r, 1].set(ylabel="U / 1e3"); ax[r, 1].set_title("U (the sampled target's energy)", fontsize=9.5, loc="left")
        ax[r, 2].set(ylabel="step", yscale="log"); ax[r, 2].set_title("leapfrog step", fontsize=9.5, loc="left")
        for a in ax[r]:
            a.grid(color="#e4e3df", lw=0.8); a.spines[["top", "right"]].set_visible(False); a.set_xlabel("trajectory")
        lo = np.percentile(np.concatenate([ch["U"] for ch in F + T]) / 1e3, 1); hi = np.percentile(np.concatenate([ch["U"] for ch in F + T]) / 1e3, 99.5)
        ax[r, 1].set_ylim(lo - 1, hi + 1)
    fig.tight_layout(); fig.savefig(RES / f"{out}.png", dpi=130, facecolor="white"); print(f"-> {RES / (out + '.png')}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
