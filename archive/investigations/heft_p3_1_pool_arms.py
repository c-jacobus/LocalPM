"""Pooled-basin coverage over an arbitrary set of chain arms, and whether it is DEPLOYABLE.

J4 showed basin identity is worth up to `4.14 sigma`; J5 showed a single-basin chain's error bars
are too small for the field-dominated parameters; J6's `k=2` pooled block showed pooling repairs
the width (`3.96 -> 1.02`). But that block pooled the reconstruction arm with the TRUTH arm, and an
estimator that needs the truth is a diagnostic, not a pipeline.

This generalizes the pooling to any set of arms so the DEPLOYABLE combinations can be evaluated:

    Var[b] = E_arm[Var[b|arm]] + Var_arm[E[b|arm]]        (law of total variance, one level up)

with the between-arm term carrying `k-1` dof. Arms are named by the tag their run wrote:

    t   truth-field start   (J5)  -- NOT deployable, needs the answer; the reference/best case
    r   reconstruction      (J6)  -- deployable
    m   recon -> MAP        (J7)  -- deployable

So `--arms r,m` is a real estimator and `--arms t,r,m` is not. Both are worth printing: the second
bounds what pooling could achieve if basin selection were solved, the first is what could ship.

Two things this reports beyond the pull width, because width alone can mislead here. The pooled
MEAN, since pooling inflates the interval without recentring -- an arm that is biased drags the
pooled centre and buys coverage only by widening. And the per-realization worst-parameter pull,
since a mean over realizations hides a single catastrophic one, which is exactly how a basin
failure presents.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as onp

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")
PATS = {"t": ("joint_summary_t*_s*.json", r"joint_summary_t(\d+)_s\d+\.json"),
        "r": ("joint_summary_r*.json",    r"joint_summary_r(\d+)\.json"),
        "m": ("joint_summary_m*.json",    r"joint_summary_m(\d+)\.json")}
DEPLOYABLE = {"r", "m"}
LABEL = {"t": "truth-field start (J5)", "r": "reconstruction (J6)", "m": "recon->MAP (J7)"}


def load(tag):
    pat, rex = PATS[tag]
    out = {}
    for f in sorted(glob.glob(os.path.join(LOGD, pat))):
        mm = re.search(rex, os.path.basename(f))
        if mm:
            out[int(mm.group(1))] = json.load(open(f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="r,m")
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for t in arms:
        if t not in PATS:
            print(f"unknown arm '{t}'; known: {sorted(PATS)}")
            return 1
    data = {t: load(t) for t in arms}
    common = sorted(set.intersection(*[set(d) for d in data.values()])) if data else []
    print(f"=== pooled-basin coverage over arms {arms} ===")
    for t in arms:
        print(f"  {t}: {len(data[t]):3d} realizations   {LABEL[t]}"
              f"{'' if t in DEPLOYABLE else '   [NOT deployable -- uses the truth]'}")
    dep = all(t in DEPLOYABLE for t in arms)
    print(f"  paired across all arms: {len(common)}")
    print(f"  >>> this combination is {'DEPLOYABLE -- a real estimator' if dep else 'a DIAGNOSTIC only (one arm needs the answer)'}")
    if len(common) < 3:
        print("  too few paired realizations for a verdict.")
        return 1

    ops = data[arms[0]][common[0]]["operators"]
    b_true = onp.array(data[arms[0]][common[0]]["b_true"])
    keep = [t for t in common if all(data[x][t]["equilibrated"] for x in arms)]
    print(f"  all-arms-equilibrated: {len(keep)}/{len(common)}")
    n = len(keep)
    B = onp.array([[data[x][t]["b_mean"] for x in arms] for t in keep])   # (n, k, 5)
    S = onp.array([[data[x][t]["sd_tot"] for x in arms] for t in keep])
    k = len(arms)
    b_pool = B.mean(axis=1)
    within = (S ** 2).mean(axis=1)
    between = B.var(axis=1, ddof=1) if k > 1 else onp.zeros_like(within)
    sd_pool = onp.sqrt(within + between)
    z_pool = (b_pool - b_true[None, :]) / sd_pool

    print(f"\n--- per-arm vs pooled (pull mean / pull width), N = {n} ---")
    print(f"  (width must be ~1; se(width) = {1/onp.sqrt(2*n):.3f}, se(mean) = {1/onp.sqrt(n):.3f})")
    hdr = f"  {'operator':>10}"
    for t in arms:
        hdr += f" | {t+' mean':>9} {t+' width':>9}"
    hdr += f" | {'POOL mean':>9} {'POOL width':>10} {'betw share':>10}"
    print(hdr)
    worst_pool_w = worst_pool_m = 0.0
    for i, nm in enumerate(ops):
        line = f"  {nm:>10}"
        for j, t in enumerate(arms):
            z = (B[:, j, i] - b_true[i]) / S[:, j, i]
            line += f" | {z.mean():+9.3f} {z.std(ddof=1):9.3f}"
        zw = float(z_pool[:, i].std(ddof=1)); zm = float(z_pool[:, i].mean())
        fb = float((between[:, i] / (within[:, i] + between[:, i])).mean())
        worst_pool_w = max(worst_pool_w, abs(zw - 1.0))
        worst_pool_m = max(worst_pool_m, abs(zm))
        line += f" | {zm:+9.3f} {zw:10.3f} {fb:10.2f}"
        print(line)

    print(f"\n--- fraction of realizations recovering ALL FIVE within 2 sigma ---")
    for j, t in enumerate(arms):
        zz = onp.abs((B[:, j, :] - b_true[None, :]) / S[:, j, :]).max(axis=1)
        print(f"  {t:>6} ({LABEL[t]:<24}): {float((zz < 2).mean()):.2f}")
    zp = onp.abs(z_pool).max(axis=1)
    print(f"  {'POOL':>6} {'':<26}: {float((zp < 2).mean()):.2f}   (3 sigma: {float((zp<3).mean()):.2f})")

    print(f"\n--- per-realization worst |pull| (a mean hides a single failure) ---")
    hdr2 = f"  {'seed':>5}" + "".join(f" {t:>8}" for t in arms) + f" {'POOL':>8}"
    print(hdr2)
    for r, t in enumerate(keep):
        row = f"  {t:>5}"
        for j in range(k):
            row += f" {onp.abs((B[r,j,:]-b_true)/S[r,j,:]).max():8.2f}"
        row += f" {zp[r]:8.2f}"
        print(row)

    se_w, se_m = 1/onp.sqrt(2*n), 1/onp.sqrt(n)
    ok = worst_pool_w < 3*se_w and worst_pool_m < 3*se_m
    print(f"\n  >>> pooled over {arms}: worst |width-1| = {worst_pool_w:.3f} (tol {3*se_w:.3f}), "
          f"worst |mean| = {worst_pool_m:.3f} (tol {3*se_m:.3f}) -> {'PASS' if ok else 'FAIL'}")
    if not ok and worst_pool_w < 3*se_w:
        print(f"      Width is fine and the CENTRE is not: pooling widened the interval enough to\n"
              f"      cover without recentring, so the bias of the worst arm survives. That is\n"
              f"      honest coverage at degraded precision, not a solved estimator.")
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
