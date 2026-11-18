"""Compact figure for abacus_evolved_ops.py fits: residual power and r(k) of the selected bases vs HEFT and the S3 ladder.

    python abacus_evolved_ops_plot.py TAG [spec]     reads results/abacus_tracer_val{TAG}.json -> figures/abacus_evolved_ops{TAG}.png
"""
import json
import sys
from pathlib import Path

import numpy as onp

ROOT = Path(__file__).resolve().parents[1]
TAG = sys.argv[1] if len(sys.argv) > 1 else "_evolved"
SP = sys.argv[2] if len(sys.argv) > 2 else "lam"
# the repo's categorical order (validated palette); HEFT in secondary ink, the S3 ladder in its house colour
SEL = [("HEFT", "HEFT (5 linear operators of delta_L)", "#52514e", "-"),
       ("S3: 3 hats x cen/sat + O_1", "S3 collapse ladder, own virial FoG (7)", "#1baf7a", "-"),
       (f"EVOLVED [{SP}]", "same 5 operators of the EVOLVED deformation tensor", "#2a78d6", "--"),
       (f"HEFT + s3 [{SP}]", "HEFT + s3 (3-axis collapse indicator of the evolved F) (6)", "#eb6834", "-"),
       (f"HEFT + om2 [{SP}]", "HEFT + Lagrangian vorticity |antisym F|^2 (6)", "#6250d6", "-"),
       (f"HEFT +4 [{SP}]", "HEFT + s3 + vorticity + I3 + 1/|J| (9)", "#eda100", "-"),
       (f"EVOLVED +4 [{SP}]", "evolved 5 + the same 4 (9)", "#e87ba4", "--")]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "font.size": 9})
    res = json.loads((ROOT / "results" / f"abacus_tracer_val{TAG}.json").read_text())
    ed = onp.array(res["edges"])
    kc = onp.sqrt(ed[:-1] * ed[1:])
    fig, ax = plt.subplots(3, 2, figsize=(11.5, 11), sharex=True)
    for c, (t, d) in enumerate(res["targets"].items()):
        base = onp.array(d["HEFT"]["Perr_over_Pshot"])
        for key, lab, col, ls in SEL:
            if key not in d:
                continue
            v = d[key]
            ax[0, c].semilogx(kc, v["Perr_over_Pshot"], ls, marker="o", ms=3.5, lw=2, color=col, label=lab)
            ax[1, c].semilogx(kc, onp.array(v["Perr_over_Pshot"]) / base, ls, marker="o", ms=3.5, lw=2, color=col)
            ax[2, c].semilogx(kc, v["r"], ls, marker="o", ms=3.5, lw=2, color=col)
        for a in ax[:, c]:
            a.axvline(res["K_FIT"], color="#e1e0d9", lw=1, ls="--")
        ax[1, c].axhline(1, color="#c3c2b7", lw=1)
        ax[0, c].set(title=f"target {t[2:]}: residual power on the test boxes", ylabel="P_err / P_shot")
        ax[1, c].set(ylabel="P_err / P_err(HEFT)")
        ax[2, c].set(xlabel="k [h/Mpc]", ylabel="r(k) model vs data")
        ax[0, c].legend(frameon=False, fontsize=7.5)
    same = res["train"] == res["test"]
    fig.suptitle(f"AbacusSummit z = 0.2 redshift space, true ICs, one forward: operators of the linear field vs of the evolved "
                 f"Lagrangian deformation tensor (filter '{SP}')\ncoefficients fit on {res['train']} at k <= {res['K_FIT']}, "
                 f"scored on {res['test']}" + (" (IN-SAMPLE)" if same else " (out of sample)"), fontsize=9.5)
    fig.tight_layout()
    out = ROOT / "figures" / (f"abacus_evolved_ops{TAG}.png" if SP == "lam" else f"abacus_evolved_ops{TAG}_{SP}.png")
    fig.savefig(out, dpi=140)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
