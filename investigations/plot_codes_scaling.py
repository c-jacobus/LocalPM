"""Volume scaling of the forward cost: our tiled mosaic at uniform 512 per Gpc/h vs codes that evolve one global (untiled) box
(2026-11-26, user: "Make a plot showing how our mosaic tiles scale at uniform 512 vs distributed codes without tiling. Plot log-log volume vs
time, from 1 Gpc^3 to 1000. extrapolate from timings we already have"). Companion of code-comp/codes_Tk_rk_matched_times_combined.

Inputs (all already measured; nothing is run here):
  results/codes_times_combined.json   per-Gpc^3 box costs at 512^3, z = 0, ICs excluded (GPU-s on one A100-80GB; CPU node-s on one Perlmutter node)
  results/bench_codes_sphere_r5.json  the R = 5 Gpc/h light cone run as periodic-tile ensembles (DISCO-DJ / pmwd / JaxPM), for reference only
Extrapolation rules (stated in the figure):
  ours (tiled): cost = (per-Gpc^3 tile cost) x V -- after the ICs a tile exchanges only the 2LPT long-range-source halo (constant per tile).
     Anchors: 1 Gpc^3 (one C = 512 tile, measured), 64 Gpc^3 (4-GPU harness, 64 tiles, measured 2.50 GPU-s per Gpc^3 forward), and the
     R = 5 Gpc/h light cone (720 tiles, measured 0.269 GPU-h; cheaper per volume than a box because tiles stop once their particles cross).
  untiled codes: measured 1 Gpc^3 cost x V x [log N(V) / log N(1)] (FFT / tree work, N = 512^3 V) -- PERFECT weak scaling, communication not
     charged: LOWER BOUNDS. RAMSES (multigrid AMR at fixed resolution) x V.
  DISCO-DJ / pmwd: single-device codes (no distributed mode): their measured 1 Gpc^3 point only.
  sCOLA: a TILED CPU code; linear from the paper's rates (arXiv:2610.26639: 4.6 CPU-s per 1e6 evolved particles per step, 10 steps, 2x mesh,
     oversimulation 1.59 for 192/16 tiles), not run.
    python plot_codes_scaling.py   -> code-comp/codes_scaling_volume.{pdf,png}, results/codes_scaling_volume.json
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hyppm.plotting.style import use_prd_style

use_prd_style()
REPO = Path(__file__).resolve().parents[1]
RED = "#c8102e"
T = json.load(open(REPO / "results" / "codes_times_combined.json"))
S = json.load(open(REPO / "results" / "bench_codes_sphere_r5.json"))
box = T["box_per_gpc3_s"]
V = np.geomspace(1.0, 1000.0, 200)
N1 = 512.0 ** 3
nlogn = np.log(N1 * V) / np.log(N1)
H = 3600.0
V_LC = 4.0 / 3.0 * np.pi * 5.0 ** 3                     # 523.6 Gpc^3

# PUBLISHED weak-scaling efficiencies (2026-11-26, user: "meanwhile fill in the plot with estimated numbers from their published results"):
# e_ref at a device ratio r_ref, extended LOG-LINEARLY in the device count: e(P) = max(0.2, 1 - (1 - e_ref) ln P / ln r_ref), P = devices
# (GPUs / CPU nodes) at the fixed per-device load of the measured 1 Gpc^3 box (512^3 per GPU or per node). Cost = c1 V nlogn(V) / e(P).
# Upper edge of each band = this; lower edge = perfect weak scaling (e = 1).
#   Gadget-4: Springel+ 2021 (arXiv:2010.03567) sec. 10.2 / Fig. 62: "a parallel efficiency of about 66% on 10^5 cores relative to carrying
#     out the calculation on a single core" w.r.t. N log N (high-z regime, 144^3 particles per core) -> per core e(c) = 1 - 0.34 log c / log 98304,
#     relative to one 128-core node: e(P) = e(128 P) / e(128).
#   RAMSES: DEUS (arXiv:1206.2838): ~90% from 74 to 4752 MPI tasks (x64) for the N-body / Poisson solver, 55-75% over a full run -> band
#     edge at 0.65 per x64 (full run).
#   FastPM, COLA: no published weak-scaling test; proxy = CUBEP3M's weak scaling 58% over x25 cores (Harnois-Deraps+ 2013, as quoted in the
#     Gadget-4 paper sec. 10.2). (FastPM's own STRONG scaling, Feng+ 2016 sec. 2.4: cost x1.45 for x64 cores.)
#   JaxPM: jaxDecomp's FFT weak scaling (Kabalan+ 2026, JOSS 11, 8852, Fig. 3, H100, 2^20 elements per GPU, float32; values READ OFF the
#     figure): 0.119 ms at 2 GPUs -> 0.388 ms at 256 (x3.26 vs x1.33 for N log N) = 0.41 per x128, applied to the WHOLE step (pessimistic: the
#     FFT is only part of a PM step and its local volume is 128x smaller than JaxPM's 512^3 per GPU, where bandwidth, not latency, dominates).
PUB = {"gadget4": dict(kind="cores"), "ramses": dict(e_ref=0.65, r_ref=64.0), "pm_proxy": dict(e_ref=0.58, r_ref=25.0),
       "jaxdecomp": dict(e_ref=0.41, r_ref=128.0)}


def eff(key, Pdev):
    Pdev = np.asarray(Pdev, float)
    if key is None:
        return np.ones_like(Pdev)
    if key == "gadget4":
        ec = lambda c: 1.0 - 0.34 * np.log(c) / np.log(98304.0)
        return np.maximum(0.2, ec(128.0 * Pdev) / ec(128.0))
    d = PUB[key]
    return np.maximum(0.2, 1.0 - (1.0 - d["e_ref"]) * np.log(Pdev) / np.log(d["r_ref"]))


# sCOLA per Gpc^3 (node-s at 128 cores per node)
scola = 4.6 * 10 * 1.59 * N1 / 1e6 / 128.0

# (label, per-Gpc^3 seconds, scaling, colour, linestyle, cpu, kind)
lines = [
    ("Ours, forward (tiled)", box["Ours (8)"]["forward"], "lin", RED, "-", False, "ours", None),
    ("Ours, gradient (tiled)", box["Ours (8)"]["gradient"], "lin", RED, (0, (5, 2)), False, "ours", None),
    ("JaxPM (64), forward", box["JaxPM (64)"]["forward"], "nlogn", "0.35", (0, (4.5, 2.5)), False, "dist", "jaxdecomp"),
    ("JaxPM (64), gradient", box["JaxPM (64)"]["gradient"], "nlogn", "0.35", (0, (1.5, 1.5)), False, "dist", "jaxdecomp"),
    ("FastPM (16)", box["FastPM (16)"]["forward"], "nlogn", "0.45", (0, (7, 2, 1.5, 2)), True, "dist", "pm_proxy"),
    ("COLA (20)", box["COLA (20, BORG-like)"]["forward"], "nlogn", "0.62", (0, (2.5, 2)), True, "dist", "pm_proxy"),
    ("RAMSES (AMR)", box["RAMSES (AMR)"]["forward"], "lin", "0.55", (0, (6, 1.5, 1.2, 1.5)), True, "dist", "ramses"),
    ("Gadget-4 (TreePM)", box["Gadget-4 (TreePM)"]["forward"], "nlogn", "0.0", (0, (3, 1.2)), True, "dist", "gadget4"),
    ("sCOLA (10), tiled*", scola, "lin", "0.70", (0, (8, 2, 1, 2, 1, 2)), True, "tiled_ext", None),
]
fig, (ax, axr) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.62))
rec = dict(volumes_gpc3=[1, 10, 100, 1000], rules="see docstring", lines={})
ends = []
for lab, c1, sc, col, ls, cpu, kind, ek in lines:
    f0 = (V if sc == "lin" else V * nlogn) * c1 / H                 # perfect weak scaling
    f = f0 / eff(ek, V)                                             # published efficiency (P = V devices)
    lw = 2.6 if kind == "ours" else 1.7
    if ek is not None:
        ax.fill_between(V, f0, f, color=col, alpha=0.10, lw=0, zorder=1)
        axr.fill_between(V, f0 / V * H, f / V * H, color=col, alpha=0.10, lw=0, zorder=1)
        ax.loglog(V, f0, color=col, ls=ls, lw=0.8, alpha=0.6, zorder=2)
        axr.semilogx(V, f0 / V * H, color=col, ls=ls, lw=0.8, alpha=0.6, zorder=2)
    ax.loglog(V, f, color=col, ls=ls, lw=lw, zorder=5 if kind == "ours" else 3)
    axr.semilogx(V, f / V * H, color=col, ls=ls, lw=lw, zorder=5 if kind == "ours" else 3)
    ax.plot([1.0], [c1 / H], marker="o", ms=5, color=col, zorder=6)
    ends.append((f[-1], lab + (" (CPU)" if cpu else ""), col))
    vv = np.array(rec["volumes_gpc3"], float)
    fac = vv if sc == "lin" else vv * np.log(N1 * vv) / np.log(N1)
    rec["lines"][lab] = dict(per_gpc3_s_at_1=c1, scaling=sc, cpu=cpu, efficiency_source=ek, hours_perfect=(fac * c1 / H).tolist(),
                             hours=(fac * c1 / H / eff(ek, vv)).tolist(), efficiency_at=eff(ek, vv).tolist(), measured_at=[1.0] if kind != "tiled_ext" else [])
# single-device codes: measured points only
for lab, k_, col, mk in (("DISCO-DJ (8)", "DISCO-DJ (8)", "0.15", "s"), ("pmwd (16)", "pmwd (16)", "0.50", "D")):
    for kind, fill in (("forward", True), ("gradient", False)):
        v_ = box[k_][kind] / H
        ax.plot([1.0], [v_], marker=mk, ms=6.5, color=col, mfc=col if fill else "white", mew=1.3, ls="none", zorder=6)
    rec["lines"][lab + " (single device)"] = dict(forward_s=box[k_]["forward"], gradient_s=box[k_]["gradient"])
# our measured multi-GPU anchors
h64 = 2.50 * 64 / H
lc_ours = T["lightcone_s"]["Ours (8)"]["uniform512"] / H
ax.plot([64.0], [h64], marker="o", ms=7, color=RED, zorder=7)
ax.plot([V_LC], [lc_ours], marker="*", ms=13, color=RED, mec="white", mew=0.6, zorder=7)
for k_, col, mk in (("DISCO-DJ|c512|n8", "0.15", "s"), ("pmwd|c384|n16", "0.50", "D"), ("JaxPM|c384|n64", "0.35", "^")):
    ax.plot([V_LC], [S[k_]["gpu_h"]], marker=mk, ms=6.5, color=col, mfc="white", mew=1.3, ls="none", zorder=6)
rec["measured_multi_gpu"] = dict(ours_64gpc3_harness_gpu_h=h64, ours_lightcone_r5_gpu_h=lc_ours,
                                 tiled_ensembles_lightcone_r5_gpu_h={k_: S[k_]["gpu_h"] for k_ in S})
# on-curve labels at the right edge, de-overlapped in log space
ends.sort(key=lambda e: e[0])
ly = []
for y, lab, col in ends:
    yl = np.log10(y)
    if ly and yl - ly[-1] < 0.30:
        yl = ly[-1] + 0.30
    ly.append(yl)
    ax.annotate(lab, xy=(1000.0, y), xytext=(1300.0, 10 ** yl), textcoords="data", fontsize=8.6, color=RED if col == RED else "0.15",
                va="center", ha="left", arrowprops=dict(arrowstyle="-", color=col, lw=0.8), annotation_clip=False)
ax.set_xlim(1.0, 1000.0)
ax.set_ylim(3e-4, 3e5)
ax.set_xlabel(r"volume $V\ [h^{-3}\,{\rm Gpc}^3]$ at $512$ particles per $h^{-1}$Gpc", fontsize=12)
ax.set_ylabel("forward cost  [GPU-h  or  CPU node-h]", fontsize=12)
axt = ax.twiny(); axt.set_xscale("log"); axt.set_xlim(ax.get_xlim())
tv = np.array([1, 2, 4, 6, 10]) ** 3.0
axt.set_xticks(tv); axt.set_xticklabels([f"{int(round(v ** (1 / 3)))}" for v in tv]); axt.minorticks_off()
axt.set_xlabel(r"box side $[h^{-1}{\rm Gpc}]$", fontsize=11)
ax.grid(which="major", color="0.88", lw=0.6, zorder=0)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], marker="o", color="0.3", ls="none", label="measured box, one device / node"),
                   Line2D([0], [0], marker="o", color=RED, ms=7, ls="none", label="ours, 64 tiles on 4 GPUs (measured)"),
                   Line2D([0], [0], marker="*", color=RED, ms=12, ls="none", label=r"ours, $R=5\,h^{-1}$Gpc light cone (measured)"),
                   Line2D([0], [0], marker="s", color="0.3", mfc="white", ls="none", label="DISCO-DJ / pmwd / JaxPM run as tile ensembles"),
                   Line2D([0], [0], marker="s", color="0.15", ls="none", label="DISCO-DJ (filled fwd, open grad), single GPU"),
                   Line2D([0], [0], marker="D", color="0.5", ls="none", label="pmwd (filled fwd, open grad), single GPU")],
          loc="upper left", fontsize=7.8, frameon=False)
ax.set_title(r"Total cost, uniform $512$ per $h^{-1}$Gpc, $z=0$, ICs excluded", fontsize=11, loc="left", pad=34)
axr.set_xlim(1.0, 1000.0); axr.set_yscale("log"); axr.set_ylim(1.0, 3e6)
axr.set_xlabel(r"volume $V\ [h^{-3}\,{\rm Gpc}^3]$", fontsize=12)
axr.set_ylabel(r"cost per $h^{-3}$Gpc$^3$  [GPU-s]", fontsize=12)
axr2 = axr.twinx(); axr2.set_yscale("log"); axr2.set_ylim(axr.get_ylim()); axr2.set_ylabel("[CPU node-s]", fontsize=12)
axr.plot([64.0], [2.50], marker="o", ms=7, color=RED, zorder=7)
axr.plot([V_LC], [lc_ours * H / V_LC], marker="*", ms=13, color=RED, mec="white", mew=0.6, zorder=7)
axr.grid(which="major", color="0.88", lw=0.6, zorder=0)
axr.legend(handles=[Line2D([0], [0], color=c_, ls=l_, lw=2.6 if k_ == "ours" else 1.7, label=n_ + (" (CPU)" if cpu_ else ""))
                    for n_, _, _, c_, l_, cpu_, k_, _e in lines], loc="upper left", fontsize=7.6, frameon=True,
           framealpha=0.9, edgecolor="none", ncol=2)
axr.set_title(r"Cost per unit volume (bands: perfect $\to$ published weak scaling)", fontsize=11, loc="left", pad=8)
fig.text(0.07, -0.05, "Ours and sCOLA tile the volume: after the ICs a tile exchanges only the 2LPT long-range-source halo, so the cost grows with V (ours measured: one tile at "
         r"1 Gpc$^3$, 64 tiles on 4 GPUs, the $R = 5\,h^{-1}$Gpc light cone;" "\n"
         r"multi-node weak scaling being measured). Untiled codes: measured 1 Gpc$^3$ box cost $\times\,V \log N(V)/\log N(1)$ (RAMSES $\times V$), divided by a PUBLISHED weak-scaling efficiency "
         "e(P), P = V devices,\n"
         "extended log-linearly beyond the published range and floored at 20% (reached by FastPM / COLA / JaxPM near the top of the range). Thin line = perfect scaling (lower bound), bold line = published efficiency; shading between. Sources: Gadget-4 66% at 1e5 cores "
         "(Springel+ 2021, sec. 10.2);\n"
         "RAMSES 65% per x64 ranks (DEUS, arXiv:1206.2838, full run; 90% for the Poisson solver alone); FastPM / COLA: CUBEP3M 58% per x25 cores (Harnois-Deraps+ 2013, as quoted by Springel+ 2021; "
         "no FastPM weak-scaling test published);\n"
         "JaxPM: jaxDecomp's FFT weak scaling, 41% per x128 GPUs (Kabalan+ 2026, Fig. 3, read off; tiny local volume, applied to the whole step: pessimistic). * sCOLA from the paper's rates "
         "(arXiv:2610.26639), not run.\n"
         "GPU-h on A100-80GB, CPU node-h on one 128-core Perlmutter node (same numeric axis). IC generation excluded for every code (ours: its global coarse IC stage is not shown).",
         fontsize=7.6, color="0.3", ha="left", va="top")
for ext in ("pdf", "png"):
    fig.savefig(REPO / "code-comp" / f"codes_scaling_volume.{ext}", dpi=170, bbox_inches="tight")
(REPO / "results" / "codes_scaling_volume.json").write_text(json.dumps(rec, indent=1))
print(json.dumps({k: [round(x, 3) for x in v["hours"]] for k, v in rec["lines"].items() if "hours" in v}, indent=1))
