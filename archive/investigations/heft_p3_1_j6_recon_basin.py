"""J6 -- is the reconstruction a RELIABLE basin-selection step, or was J4 one lucky realization?

J4 found that of three basins, only the reconstruction-initialized one recovers all five bias
coefficients (`<= 1.55 sigma`, against `6.35` and `9.33` for the ladder/basin-probe and the
MAP-descended-from-truth arms). That establishes a good basin exists and that the reconstruction
reached it ONCE. It does not establish that the reconstruction reaches it reliably, and those are
different claims -- the second is the one a pipeline needs.

**Design: paired, same seeds as J5.** Each J6 realization uses the SAME truth seed and the SAME
noise seed as its J5 counterpart, and differs only in the start:

  * J5 start: the realization's own TRUTH field, displaced. Requires knowing the answer, so it is
    not deployable -- it is the best case, the upper bound on what basin selection can buy.
  * J6 start: the RECONSTRUCTION alone (`build_wf_start` -> Zel'dovich -> `deposit_undisplaced`),
    displaced. Uses only the data. This is the deployable pipeline.

Pairing matters because realization scatter is large compared with the effect: `b_1`'s pull moves by
`~1` between realizations for reasons that have nothing to do with the start, so an unpaired
comparison of two independent seed sets would mostly measure noise. Paired, the same realization is
differenced against itself and the start is the only thing that varies.

**What each outcome means, decided before looking.**

  * Recon pulls match truth-start pulls realization by realization -> the reconstruction finds the
    same basin as the truth does, and the pipeline `reconstruct -> displace -> sample ->
    marginalize` is licensed with no MAP anywhere in it.
  * Recon pulls are systematically worse on the operators J4 flagged (`b_delta2`, `b_s2`) -> the
    reconstruction sometimes lands in a wrong basin, and basin selection needs something further
    (tempering across basins, or a ladder whose output is verified rather than assumed).
  * Recon pulls are worse on SOME realizations and fine on others -> the failure is realization-
    dependent, and the useful follow-up is what distinguishes them, not a global fix.

Reports the paired difference per parameter with its own standard error, plus the per-realization
worst-parameter table, since a mean over realizations can hide a single catastrophic one -- which is
exactly how a basin failure would present.
"""
import glob
import json
import os
import re
import sys

import numpy as onp

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def load(pat, key):
    out = {}
    for f in sorted(glob.glob(os.path.join(LOGD, pat))):
        m = re.search(key, os.path.basename(f))
        if not m:
            continue
        with open(f) as fh:
            r = json.load(fh)
        out[int(m.group(1))] = r
    return out


def main():
    recon = load("joint_summary_r*.json", r"joint_summary_r(\d+)\.json")
    truth = {t: r for t, r in load("joint_summary_t*_s*.json",
                                   r"joint_summary_t(\d+)_s\d+\.json").items() if t >= 1}
    common = sorted(set(recon) & set(truth))
    print(f"=== J6: reconstruction as basin selection, paired against J5's truth starts ===",
          flush=True)
    print(f"  recon realizations: {len(recon)}   truth-start realizations: {len(truth)}   "
          f"paired: {len(common)}", flush=True)
    if not common:
        print(f"  no paired realizations yet -- run j6_worker.sh over seeds J5 has completed.",
              flush=True)
        return 1

    ops = recon[common[0]]["operators"]
    b_true = onp.array(recon[common[0]]["b_true"])

    def pulls(rec):
        b = onp.array(rec["b_mean"]); sd = onp.array(rec["sd_tot"])
        return (b - b_true) / sd

    zr = onp.array([pulls(recon[t]) for t in common])
    zt = onp.array([pulls(truth[t]) for t in common])
    eqr = onp.array([recon[t]["equilibrated"] for t in common])
    eqt = onp.array([truth[t]["equilibrated"] for t in common])
    m = eqr & eqt
    print(f"  both-equilibrated: {int(m.sum())}/{len(common)}", flush=True)
    if int(m.sum()) < 2:
        print(f"  too few paired equilibrated realizations for a verdict.", flush=True)
        return 1

    print(f"\n--- per-realization WORST parameter |pull| (a mean would hide a single failure) ---",
          flush=True)
    print(f"  {'seed':>5} {'recon worst':>12} {'truth worst':>12} {'recon arg':>11} "
          f"{'truth arg':>11}", flush=True)
    for i, t in enumerate(common):
        if not m[i]:
            print(f"  {t:>5}   (not both equilibrated -- excluded)", flush=True)
            continue
        ir, it = int(onp.abs(zr[i]).argmax()), int(onp.abs(zt[i]).argmax())
        print(f"  {t:>5} {onp.abs(zr[i]).max():12.2f} {onp.abs(zt[i]).max():12.2f} "
              f"{ops[ir]:>11} {ops[it]:>11}", flush=True)

    print(f"\n--- paired difference in pull, per parameter (recon minus truth-start) ---",
          flush=True)
    print(f"  {'operator':>10} {'recon pull':>11} {'truth pull':>11} {'paired d':>10} "
          f"{'se(d)':>8} {'d/se':>7}", flush=True)
    nm_ = int(m.sum())
    for i, nm in enumerate(ops):
        d = zr[m, i] - zt[m, i]
        se = float(d.std(ddof=1) / onp.sqrt(nm_)) if nm_ > 1 else float("nan")
        print(f"  {nm:>10} {zr[m, i].mean():+11.3f} {zt[m, i].mean():+11.3f} "
              f"{d.mean():+10.3f} {se:8.3f} {d.mean()/se if se else float('nan'):7.2f}",
              flush=True)

    # PER-ARM PULL WIDTH. J5's partial read shows single-basin chains UNDER-COVER (widths `1.3-2.3`
    # against a fixed-truth calibration of `0.995-1.005`), so "does the recon start agree with the
    # truth start" is no longer the only question worth asking of these runs -- "is either arm
    # correctly calibrated" is now equally live, and it is free from the same arrays. A width near
    # `1` means that start's quoted error bars are honest; a width above `1` means they are too
    # small, and comparing the two arms says whether the choice of start affects calibration or
    # whether the under-coverage is a property of single-basin sampling regardless of where it
    # begins. The latter would point at basin MARGINALIZATION (pooling k chains) rather than basin
    # SELECTION as the necessary fix.
    print(f"\n--- per-arm calibration: pull mean and width across realizations ---", flush=True)
    print(f"  (width must be ~1; se(width) = 1/sqrt(2N) = "
          f"{1/onp.sqrt(2*nm_):.3f} at N = {nm_})", flush=True)
    print(f"  {'operator':>10} {'recon mean':>11} {'recon width':>12} {'truth mean':>11} "
          f"{'truth width':>12}", flush=True)
    for i, nm in enumerate(ops):
        wr = float(zr[m, i].std(ddof=1)) if nm_ > 1 else float("nan")
        wt = float(zt[m, i].std(ddof=1)) if nm_ > 1 else float("nan")
        print(f"  {nm:>10} {zr[m, i].mean():+11.3f} {wr:12.3f} {zt[m, i].mean():+11.3f} "
              f"{wt:12.3f}", flush=True)

    print(f"\n--- how often does each start recover ALL five within 2 sigma? ---", flush=True)
    fr = float((onp.abs(zr[m]).max(axis=1) < 2.0).mean())
    ft = float((onp.abs(zt[m]).max(axis=1) < 2.0).mean())
    print(f"  reconstruction start: {fr:.2f}   truth-field start: {ft:.2f}   "
          f"(N = {nm_})", flush=True)
    print(f"  and within 3 sigma:   "
          f"{float((onp.abs(zr[m]).max(axis=1) < 3.0).mean()):.2f}   "
          f"{float((onp.abs(zt[m]).max(axis=1) < 3.0).mean()):.2f}", flush=True)

    # ---- FREE BONUS: a k=2 POOLED-BASIN coverage test across all paired realizations ----------
    # J5's partial read shows single-basin chains under-cover, and pooling J4's three basins on ONE
    # realization reached `1.58 sigma` with no basin knowledge required. But that demo rested on a
    # 3-basin (2-dof) between-variance on a single realization. Here every paired realization
    # already HAS two chains from two different starts, so the same pooling can be evaluated across
    # all of them at zero extra compute -- a far better test of the mechanism than one realization.
    #
    #     Var_pooled = mean_arms(sd^2) + var_arms(mean)      [k = 2, so the between term has 1 dof]
    #
    # SCOPE, stated plainly: pooling the recon arm with the TRUTH arm is a diagnostic of whether
    # pooling repairs coverage, NOT a deployable estimator -- one of the two arms needs the answer.
    # A deployable version pools k chains from k DATA-derived starts. This bounds what that would
    # give and tests the mechanism; it does not stand in for it.
    print(f"\n--- k=2 pooled-basin coverage (recon + truth arms), a mechanism test, not an "
          f"estimator ---", flush=True)
    b_r = onp.array([recon[t]["b_mean"] for t in common])[m]
    b_t = onp.array([truth[t]["b_mean"] for t in common])[m]
    s_r = onp.array([recon[t]["sd_tot"] for t in common])[m]
    s_t = onp.array([truth[t]["sd_tot"] for t in common])[m]
    b_pool = 0.5 * (b_r + b_t)
    within = 0.5 * (s_r ** 2 + s_t ** 2)
    between = 0.5 * (b_r - b_t) ** 2          # unbiased var of 2 values about their mean, ddof=1
    sd_pool = onp.sqrt(within + between)
    z_pool = (b_pool - b_true[None, :]) / sd_pool
    print(f"  {'operator':>10} {'pool mean':>10} {'pool width':>11} | {'recon width':>12} "
          f"{'truth width':>12} | {'betw share':>11}", flush=True)
    for i, nm in enumerate(ops):
        wp = float(z_pool[:, i].std(ddof=1)) if nm_ > 1 else float("nan")
        wr = float(zr[m, i].std(ddof=1)) if nm_ > 1 else float("nan")
        wt = float(zt[m, i].std(ddof=1)) if nm_ > 1 else float("nan")
        fb = float((between[:, i] / (within[:, i] + between[:, i])).mean())
        print(f"  {nm:>10} {z_pool[:, i].mean():+10.3f} {wp:11.3f} | {wr:12.3f} {wt:12.3f} "
              f"| {fb:11.2f}", flush=True)
    wp_all = onp.array([float(z_pool[:, i].std(ddof=1)) for i in range(len(ops))]) if nm_ > 1 \
        else onp.full(len(ops), onp.nan)
    wr_all = onp.array([float(zr[m, i].std(ddof=1)) for i in range(len(ops))]) if nm_ > 1 \
        else onp.full(len(ops), onp.nan)
    print(f"  worst width: pooled {onp.nanmax(wp_all):.3f} vs single-arm(recon) "
          f"{onp.nanmax(wr_all):.3f}   (target 1, se = {1/onp.sqrt(2*nm_):.3f})", flush=True)
    print(f"  >>> pooling {'REPAIRS' if onp.nanmax(wp_all) < onp.nanmax(wr_all) else 'does NOT repair'}"
          f" the worst single-arm width. With k=2 the between term has 1 dof, so `sd_pool` is\n"
          f"      itself noisy and a width slightly BELOW 1 is expected from that alone -- read the\n"
          f"      direction and rough size, not the third digit.", flush=True)

    worst_d = max(abs(float((zr[m, i] - zt[m, i]).mean())) for i in range(len(ops)))
    print(f"\n  >>> worst paired pull shift {worst_d:.3f}. "
          f"{'The reconstruction matches the truth start' if worst_d < 0.5 else 'The reconstruction does NOT match the truth start'}"
          f" on this sample.", flush=True)
    print(f"      Read this together with the 2-sigma recovery fractions: a small mean shift with a\n"
          f"      low recovery fraction would mean both starts fail equally, which is a statement\n"
          f"      about the estimator, not about basin selection.", flush=True)
    onp.savez(os.path.join(LOGD, "j6_recon_basin.npz"), seeds=onp.array(common),
              z_recon=zr, z_truth=zt, equil=m, ops=onp.array(ops))
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
