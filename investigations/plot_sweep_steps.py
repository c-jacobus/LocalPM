"""Our model alone: step count {4, 8, 12, 16, 24} x force mesh {1x, 2x} x in-loop PGD {off, on} (2026-11-09, user: "perform a sweep on only our
model on Step count in [4,8,12,16,24], 1x and 2x Resolution, and with/without in-loop PGD"). Matched IC (Quijote fid. #0, 1 Gpc/h, 512^3,
z = 0), every field through the same CIC + deconvolution analysis as the code comparison (bench_codes_matched_ic.py rows sweep_np*_mf*_pgd*);
2LPT at a = 0.1; 2x = the pyramid short range; in-loop PGD = force form g 0.6 on the second half of the steps. Timing = N-body only per Gpc^3,
warm, one A100-80GB (results/bench_lc_nbody_only_sweep_*.json).
    python plot_sweep_steps.py -> figures/sweep_steps_mesh_pgd.{png,pdf}, results/sweep_steps_mesh_pgd.json"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hyppm.plotting import style as ST  # noqa: E402

runs = json.load(open(REPO / "results" / "bench_codes_matched_ic.json"))["runs"]
STEPS, MFS, PGDS = (4, 8, 12, 16, 24), (1, 2), ("off", "on")
FAM = {(1, "off"): ST.SERIES[0], (1, "on"): ST.SERIES[1], (2, "off"): ST.SERIES[5], (2, "on"): ST.SERIES[2]}
LAB = {(1, "off"): "1x", (1, "on"): "1x + in-loop PGD", (2, "off"): "2x", (2, "on"): "2x + in-loop PGD"}


def timing(n, m, p):
    f = REPO / "results" / f"bench_lc_nbody_only_sweep_np{n}_mf{m}_pgd{p}.json"
    if not f.exists():
        return None, None
    r = json.load(open(f))
    return r["per_gpc3_forward"], r["per_gpc3_gradient"]


def band(sh, lo, hi):
    """aggregate over shells inside [lo, hi): mean of the per-shell values weighted equally (the bench bands are the exact aggregates)."""
    return sh


rows = []
for n in STEPS:
    for m in MFS:
        for p in PGDS:
            t = f"sweep_np{n}_mf{m}_pgd{p}"
            if t not in runs:
                continue
            b = runs[t]["bands"]
            tf, tg = timing(n, m, p)
            rows.append(dict(tag=t, steps=n, mf=m, pgd=p, t_fwd=tf, t_grad=tg, evolved=runs[t].get("evolved"),
                             **{f"P_{k}": v["P_ratio_minus_1"] for k, v in b.items()}, **{f"omr_{k}": v["one_minus_r"] for k, v in b.items()}))
(REPO / "results" / "sweep_steps_mesh_pgd.json").write_text(json.dumps(rows, indent=1))

ST.use_prd_style(0.8)
fig = plt.figure(figsize=(14.0, 7.2))
gs = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.05), hspace=0.08, wspace=0.32)
ramp = lambda i: 0.35 + 0.65 * i / (len(STEPS) - 1)
for j, m in enumerate(MFS):
    aT, aR = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
    for p in PGDS:
        for i, n in enumerate(STEPS):
            t = f"sweep_np{n}_mf{m}_pgd{p}"
            if t not in runs:
                continue
            sh = onp.asarray(runs[t]["shells"])
            col = ST.tint(FAM[(m, p)], ramp(i))
            ls = "--" if p == "on" else "-"
            aT.plot(sh[:, 0], onp.sqrt(1 + sh[:, 1]), color=col, ls=ls, lw=1.5,
                    label=(f"{n} steps" if p == "off" else None))
            aR.plot(sh[:, 0], 1 - sh[:, 2], color=col, ls=ls, lw=1.5)
    for a in (aT, aR):
        a.set_xscale("log"); a.set_xlim(0.01, 1.6); a.axhline(1, color=ST.MUTED, lw=0.8)
    aT.axhspan(0.99, 1.01, color=ST.tint(ST.MUTED, 0.12), lw=0, zorder=0)
    aT.set_ylim(0.70, 1.03); aR.set_ylim(0.90, 1.003)
    aT.tick_params(labelbottom=False); aR.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    aT.set_title(f"{m}x force mesh (solid: no PGD, dashed: in-loop PGD)", fontsize=10)
    if j == 0:
        aT.set_ylabel(r"$T(k) = \sqrt{P/P_\mathrm{Quijote}}$"); aR.set_ylabel(r"$r(k)$")
        aT.legend(loc="lower left", fontsize=8, title="dark = more steps", title_fontsize=8)

# cost vs accuracy at k 0.3-0.5: gradient time per Gpc^3 vs |P - 1| and 1 - r
aP, aQ = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])
for (m, p), col in FAM.items():
    sel = [r for r in rows if r["mf"] == m and r["pgd"] == p and r["t_grad"] is not None]
    if not sel:
        continue
    x = [r["t_grad"] for r in sel]
    aP.plot(x, [100 * abs(r["P_0.3-0.5"]) for r in sel], "-o", color=col, ms=6, lw=1.6, label=LAB[(m, p)], mec="white", mew=1.0)
    aQ.plot(x, [r["omr_0.3-0.5"] for r in sel], "-o", color=col, ms=6, lw=1.6, mec="white", mew=1.0)
    for r in sel:
        aP.annotate(str(r["steps"]), (r["t_grad"], 100 * abs(r["P_0.3-0.5"])), textcoords="offset points", xytext=(4, 3), fontsize=7.5, color=ST.MUTED)
for a in (aP, aQ):
    a.set_xscale("log")
aP.set_yscale("log"); aQ.set_yscale("log")
aP.set_ylabel(r"$|P/P_\mathrm{Q} - 1|$ at $k$ 0.3-0.5 [%]"); aQ.set_ylabel(r"$1 - r$ at $k$ 0.3-0.5")
aP.tick_params(labelbottom=False); aQ.set_xlabel(r"N-body gradient, A100 s per Gpc$^3$")
aP.legend(fontsize=8, loc="upper right"); aP.set_title("cost vs accuracy (labels: steps)", fontsize=10)
fig.suptitle(r"Our model only: steps $\times$ force mesh $\times$ in-loop PGD, matched IC (Quijote fid. #0, 1 Gpc$/h$, $512^3$, $z = 0$)", fontsize=12, y=0.97)
(REPO / "figures").mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(REPO / "figures" / f"sweep_steps_mesh_pgd.{ext}", dpi=170, bbox_inches="tight")
print("wrote figures/sweep_steps_mesh_pgd.{png,pdf}:", len(rows), "configs")
