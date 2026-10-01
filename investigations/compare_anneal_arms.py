"""Three-arm comparison: flat control vs full anneal vs `k_max`-only anneal.

    sm_flat    s = N_MAX, k_max = K_TARGET            throughout   (control)
    sm_anneal  s ramps 2 -> N_MAX, k_max slaved to s               (full anneal)
    sm_konly   s = N_MAX, k_max path IDENTICAL to sm_anneal's      (band anneal only)

Two controlled contrasts, because each pair differs in exactly one thing:
    konly vs flat    -> what the BAND schedule buys
    anneal vs konly  -> what the STEP-COUNT ramp buys on top

WHY THIS REPORTS AGAINST WALL-CLOCK AND NOT ONLY ITERATION COUNT. The arms do not cost the same
per iteration and the differences run in opposite directions, so an iteration-indexed plot is not
a fair comparison of methods:
  * `sm_anneal` recompiles at each of 25 distinct `s` (50 XLA compiles) but runs a REDUCED
    substep budget at low `s` (`cs_of_s`, the verified `8/s` rule -- 4.0x at `s=2`);
  * `sm_konly` compiles TWICE for the whole run (one distinct `s`; opening the band is data, not
    a trace constant) but pays the FULL 4307-substep budget at every iteration;
  * both pay one extra gradient at every stop (the CG restart), which `sm_flat` never pays
    because its objective never moves.
Iteration count hides all three. Cumulative wall time is the honest x-axis.

`r(k)` comes from each run's own JSON history (all 60 iterations). `P_fit/P_true` needs the
`dL3d_*.npy` snapshots (every `CS_SNAP_EVERY`), and is reported because it is the statistic that
distinguishes a healthy MAP (shrinkage, `P < 1`) from prior arbitrage (`P > 1` where `r` is poor)
-- see PHASE_RESULTS 24.0/24.4.
"""
import json
import re
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_results/smooth")
TRUE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft/chunk_infer/dL_true_256.npy")
BOX = 1000.0
ARMS = [("sm_flat", "flat control  (s=8, k=0.6)", "0.35", "-"),
        ("sm_anneal", "full anneal  (s ramp + band)", "C3", "-"),
        ("sm_konly", r"band anneal only  ($k_{\max}$, s=8)", "C0", "-")]
# fixed bins -- never widened, so a drop cannot be a newly-admitted-mode artifact
EDGES = onp.array([2 * onp.pi / BOX, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60])


def load(tag):
    j = OUT / f"chunk_infer_{tag}.json"
    if not j.exists():
        return None
    return json.load(open(j))["history"]


def r_at(h, k_want):
    """r(k) at the JSON's own bin nearest `k_want`, per iteration, plus cumulative wall time."""
    k = onp.array(h[0]["k"])
    i = int(onp.argmin(onp.abs(k - k_want)))
    r = onp.array([e["r"][i] for e in h])
    t = onp.cumsum([e["wall"] for e in h]) / 60.0
    return k[i], r, t


def power_table(tag, kk, masks, PT):
    """P_fit/P_true per fixed bin, from the snapshots that exist."""
    d = OUT / f"chunk_infer_{tag}_frames"
    rows = []
    for p in sorted(d.glob("dL3d_*.npy")):
        it = int(re.search(r"dL3d_(\d+)", p.name).group(1))
        f = onp.load(p).astype(onp.float64)
        F = onp.fft.rfftn(f - f.mean())
        del f
        rows.append((it, [float(onp.sum(onp.abs(F[m]) ** 2)) / pt for m, pt in zip(masks, PT)]))
        del F
    return rows


def main():
    hs = {t: load(t) for t, _, _, _ in ARMS}
    have = [a for a in ARMS if hs[a[0]]]
    print(f"arms with results: {[a[0] for a in have]}", flush=True)

    print("\n=== TIME ===")
    print(f"    {'arm':<28} {'iters':>6} {'total':>9} {'mean/it':>9} {'median/it':>10}")
    for tag, lab, _, _ in have:
        w = onp.array([e["wall"] for e in hs[tag]])
        print(f"    {tag:<28} {len(w):>6} {w.sum()/60:>7.1f}m {w.mean():>8.1f}s {onp.median(w):>9.1f}s")

    # convergence vs iteration and vs wall-clock, at three fixed k
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharey="row")
    for c, kw in enumerate((0.02, 0.05, 0.10)):
        for tag, lab, col, ls in have:
            kk_, r, t = r_at(hs[tag], kw)
            axes[0, c].plot(onp.arange(len(r)), r, ls, color=col, lw=1.6,
                            label=lab if c == 0 else None)
            axes[1, c].plot(t, r, ls, color=col, lw=1.6)
        axes[0, c].set_title(rf"$k = {kk_:.4f}\,h\,\mathrm{{Mpc}}^{{-1}}$", fontsize=10)
        axes[1, c].set_xlabel("cumulative wall time [min]")
        axes[0, c].set_xlabel("iteration")
        for rr in (0, 1):
            axes[rr, c].axhline(0, color="k", lw=0.6, alpha=0.4)
            axes[rr, c].grid(alpha=0.25)
    axes[0, 0].set_ylabel(r"$r(k)$   (vs iteration)")
    axes[1, 0].set_ylabel(r"$r(k)$   (vs wall time)")
    axes[0, 0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle("anneal arms: convergence per iteration and per unit time  "
                 r"($256^3$, 1 $h^{-1}$Gpc, open BC)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = Path("../results/anneal_arms_convergence.png")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    print(f"\n    wrote {p}")

    # amplitude health, on fixed bins
    if TRUE.exists():
        t = onp.load(TRUE).astype(onp.float64)
        RES = t.shape[0]
        kf = 2 * onp.pi / BOX
        kx = onp.fft.fftfreq(RES, d=1.0 / RES) * kf
        kz = onp.fft.rfftfreq(RES, d=1.0 / RES) * kf
        kk = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
        T = onp.fft.rfftn(t - t.mean())
        del t
        masks = [(kk >= EDGES[i]) & (kk < EDGES[i + 1]) for i in range(len(EDGES) - 1)]
        PT = [float(onp.sum(onp.abs(T[m]) ** 2)) for m in masks]
        del T
        hdr = "  ".join(f"{EDGES[i]:.2f}-{EDGES[i+1]:.2f}" for i in range(len(EDGES) - 1))
        print(f"\n=== P_fit/P_true on FIXED bins ({hdr}) ===")
        print("    (healthy MAP shrinks: P<1 everywhere.  P>1 where r is poor = prior arbitrage)")
        for tag, lab, _, _ in have:
            print(f"\n  --- {tag} ---")
            for it, row in power_table(tag, kk, masks, PT):
                print(f"    it {it:3d}   " + " ".join(f"{v:7.3f}" for v in row), flush=True)


if __name__ == "__main__":
    main()
