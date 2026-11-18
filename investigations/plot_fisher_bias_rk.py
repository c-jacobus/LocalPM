"""REALISTIC_HALO_MODEL.md 7.26: the Level 1 linear-response reconstruction x = x0 + dx at the TRUE ICs (Abacus test
boxes, abacus_fisher_bias.py, exact J v): per k shell, from the saved A_bias and rms shift,
    r(k) = (1 + A) / sqrt(1 + 2A + rms^2),   P_rec / P_true = 1 + 2A + rms^2,
plus A_bias against the data-noise scatter. Mean over boxes, bars = box-to-box scatter / sqrt(N).
    python plot_fisher_bias_rk.py 3001,3003,3005,3009   -> results/abacus_fisher_bias_rk.{png,pdf,json}"""
import json
import sys
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TR = [("HEFT", "HEFT", "#2a78d6", "o"), ("HEFT_FoG", "HEFT + FoG kernel", "#eb6834", "s"), ("S3", "collapse tracer (S3)", "#1baf7a", "^")]
TG = [("sat", "satellite-rich target"), ("bgs", "BGS-like target")]


def main(phases):
    recs = {ph: json.loads((RES / f"abacus_fisher_bias_ph{ph}.json").read_text()) for ph in phases}
    ed = onp.array(next(iter(recs.values()))["edges"]); kc = 0.5 * (ed[:-1] + ed[1:])
    tgs = [t for t in TG if any(f"{t[0]}/S3" in r["runs"] or f"{t[0]}/HEFT" in r["runs"] for r in recs.values())]
    fig, axs = plt.subplots(len(tgs), 3, figsize=(15, 4.4 * len(tgs)), squeeze=False)
    out = {}
    for row, (tk, tlab) in enumerate(tgs):
        for mn, lab, col, mk in TR:
            key = f"{tk}/{mn}"
            have = [ph for ph in phases if key in recs[ph]["runs"]]
            if not have:
                continue
            A = onp.array([[s["A_bias"] for s in recs[ph]["runs"][key]["stats"]["all"][:-1]] for ph in have])
            rm = onp.array([[s["rms_shift"] for s in recs[ph]["runs"][key]["stats"]["all"][:-1]] for ph in have])
            sn = onp.array([[s["sigma_noise"] for s in recs[ph]["runs"][key]["stats"]["all"][:-1]] for ph in have])
            Pr = 1 + 2 * A + rm ** 2
            r = (1 + A) / onp.sqrt(Pr)
            sem = lambda v: v.std(0, ddof=1) / onp.sqrt(len(have)) if len(have) > 1 else onp.zeros(v.shape[1])
            cg = [min(recs[ph]["runs"][key]["cg"]) for ph in have]
            out[key] = dict(boxes=have, k=kc.tolist(), r=r.mean(0).tolist(), P_ratio=Pr.mean(0).tolist(),
                            A_bias=A.mean(0).tolist(), sigma_noise=sn.mean(0).tolist(), cg_best=cg)
            nm = f"{lab} ({len(have)} box{'es' if len(have) > 1 else ''})"
            for ax, y in zip(axs[row], (1 - r, Pr, A)):
                ax.errorbar(kc, y.mean(0), sem(y), color=col, marker=mk, ms=6, mec="white", mew=0.9, lw=2, capsize=0, label=nm)
        axs[row, 2].fill_between(kc, -sn.mean(0), sn.mean(0), color="0.85", lw=0, label="data-noise scatter (1 box)")
        for j, (yl, ttl) in enumerate(((r"$1 - r(k)$, reconstruction vs truth", "decorrelation"),
                                       (r"$P_{\rm rec}(k) / P_{\rm true}(k)$", "power"),
                                       (r"$A_{\rm bias}(k)$ = fractional IC amplitude shift", "amplitude shift"))):
            ax = axs[row, j]
            ax.set_xscale("log"); ax.grid(color=GRID, lw=0.8); ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylabel(yl, fontsize=9.5, color=INK2); ax.tick_params(colors=INK2, labelsize=9)
            ax.set_title(f"{tlab}: {ttl}", fontsize=10.5, color=INK, loc="left")
            ax.set_xlabel(r"$k$ [$h\,$Mpc$^{-1}$]", fontsize=9.5, color=INK2)
            if j:
                ax.axhline(1 if j == 1 else 0, color=INK2, lw=1)
        axs[row, 0].set_yscale("log")
        axs[row, 0].legend(frameon=False, fontsize=8.5)
        axs[row, 2].legend(frameon=False, fontsize=8)
    fig.suptitle("Level 1: the linearised MAP shift at the TRUE ICs caused by each tracer's misspecification "
                 "(Abacus test boxes, band k <= 0.4, Poisson noise)", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"abacus_fisher_bias_rk.{ext}", dpi=150, facecolor="white")
    (RES / "abacus_fisher_bias_rk.json").write_text(json.dumps(out, indent=1))
    print(f"-> {RES / 'abacus_fisher_bias_rk.png'}")


if __name__ == "__main__":
    main(sys.argv[1].split(","))
