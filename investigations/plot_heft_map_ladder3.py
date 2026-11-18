"""SAMPLING_RESULTS 9.117: the phase-MAP ladder arms on one clock. For each arm the TARGET-stage U (512^3/Gpc, 2x mesh, 12 steps, k <= 0.4) above the
best final U of the box, against cumulative wall time since the start of the MAP (all earlier stages and process setups included); the band-annealed
direct arm D for contrast. Left: ph3001 arms; right: ph3013 (generality).
    python plot_heft_map_ladder3.py   -> figures/heft_map_ladder3.{png,pdf}"""
import json, sys
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S   # noqa: E402
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_mapladder3"); ROOT = Path(__file__).resolve().parents[1]
LAB = dict(B="B: coarse -> 512 1x/4, 1x/8, 2x/8 -> target (fixed its)", C="C: B smoothed (tapers, ramps, 4-6-8-10-12 steps)", D="D: band-annealed direct at the target",
           E="E: B without the coarse grids", F="F: B + convergence stopping", G="G: F + tempered band openings", H="H: F with the fewest builds (512 1x/8 -> target)",
           HG="HG: H + tempered band openings")


def curve(arm):
    d = R / arm
    if not (d / "g256_trace.json").exists():
        return None
    T = {g: json.load(open(d / f"g{g}_trace.json")) for g in (64, 128, 256) if (d / f"g{g}_trace.json").exists()}
    last = T[256]["stages"][-1]; pre = sum(T[g]["total_s"] for g in T if g != 256) + (T[256]["total_s"] - last["wall_s"] - last["build_s"])
    tr = onp.array([[t[4], t[3]] for t in T[256]["trace"] if t[0] == last["stage"] and t[1] == last["sub"]])
    t_start = min(t[4] for t in T[256]["trace"] if t[0] == last["stage"] and t[1] == last["sub"])
    return pre + (tr[:, 0] - t_start), tr[:, 1]


S.use_prd_style(0.85); fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for a_, arms, title in ((ax[0], ["D", "C", "E", "B", "F", "G", "H", "HG"], "ph3001"), (ax[1], ["B13", "H13", "HG13"], "ph3013")):
    cs = {k: curve(k) for k in arms}; cs = {k: v for k, v in cs.items() if v is not None}
    if not cs:
        continue
    ubest = min(v[1].min() for v in cs.values())
    for i, (k, (t, u)) in enumerate(cs.items()):
        a_.plot(t, u - ubest + 1, color=S.SERIES[i % len(S.SERIES)], lw=1.8, label=LAB.get(k.replace("13", ""), k) if title == "ph3001" else k)
        a_.plot(t[-1], u[-1] - ubest + 1, "o", color=S.SERIES[i % len(S.SERIES)], ms=4)
    a_.set_yscale("log"); a_.set_xlabel("wall time since the MAP started [s] (all stages and setups)"); a_.set_ylabel(r"target $U - U_{\rm best} + 1$")
    a_.axhline(1 + onp.sqrt(67000.0), color=S.INK, lw=0.7, ls=":"); a_.text(a_.get_xlim()[1] * 0.98, 1 + onp.sqrt(67000.0), r"$\sqrt{N_{\rm modes}}$", ha="right", va="bottom", fontsize=8)
    a_.set_title(title); a_.legend(fontsize=7)
fig.suptitle("Phase MAP at fixed cosmology, 512$^3$/Gpc 2x-mesh 12-step target ($k\\leq0.4$): ladders of cheap dynamics vs the direct solve", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"heft_map_ladder3.{e}", dpi=140)
print("-> figures/heft_map_ladder3.{png,pdf}")
