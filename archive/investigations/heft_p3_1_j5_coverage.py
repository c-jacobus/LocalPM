"""J5 -- coverage of the marginalized bias posterior over N independent realizations.

The decisive test the critique named: a posterior that contains the truth on ONE realization proves
nothing, because the one realization can be lucky (or, as it turned out for `b_1` at seed 1000,
mildly unlucky). Coverage asks whether the quoted error bars are the RIGHT SIZE across many
realizations, and the statistic is the pull

    z_i = (b_i_est - b_i_true) / sd_i_est,

whose mean must be `0` and whose width must be `1`. A pull mean displaced from zero is a bias; a
pull width below `1` is over-coverage (error bars too large) and above `1` is under-coverage (error
bars too small, the dangerous direction).

Two things this reports that a bare pass/fail would hide.

*The variance split.* `sd_tot^2 = sd_betw^2 + sd_cond^2` by the law of total variance, and quoting
`sd_betw` alone is exactly the error that turned `b_1`'s `1.09 sigma` into a spurious `4.36 sigma`.
So this reports the pull under BOTH, side by side: if the between-only pull width comes out at ~4
while the total-variance pull width comes out at ~1, that is a direct, independent, N-realization
confirmation of the fix rather than a re-derivation of the same algebra.

*Equilibration per realization.* A chain that did not settle contributes a meaningless pull, and
averaging it in silently would be the fourth instance in this track of reading a transient as a
result. Every realization's `equilibrated` flag is carried through from its own drift test and the
table reports the failures separately instead of dropping or hiding them.

SCOPE, stated plainly. Each realization starts at its OWN truth field, displaced into the typical
set by the shell-selective displacement (which freezes shells 1-2, so the start is in the truth's
basin and verifiably stays there). This is therefore coverage CONDITIONAL on correct basin
identification -- it tests whether the marginalized estimator is calibrated once the right basin is
found, not whether a blind search finds it. That second question is J4's, and the two are
deliberately separate: mixing them would make a coverage failure uninterpretable between "the error
bars are wrong" and "the chain was in the wrong basin".

Usage: run the chains first (`run_j5.sh` drives the sampler over seeds), then this aggregates the
per-realization `joint_summary_t*_s*.json` files.
"""
import glob
import json
import os
import sys

import numpy as onp

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def main():
    pat = os.path.join(LOGD, "joint_summary_t*_s*.json")
    files = sorted(glob.glob(pat))
    # J4's own arms all sit at truth seed 0; J5's realizations are seeds >= 1. Keep them apart so a
    # J4 arm cannot be counted as a coverage realization.
    tmin = int(os.environ.get("J5_TRUTH_MIN", "1"))
    recs = []
    for f in files:
        with open(f) as fh:
            r = json.load(fh)
        if r["truth_seed"] >= tmin:
            recs.append(r)
    if not recs:
        print(f"no J5 realizations found matching {pat} with truth_seed >= {tmin}")
        return 1
    recs.sort(key=lambda r: (r["truth_seed"], r["noise_seed"]))
    ops = recs[0]["operators"]
    b_true = onp.array(recs[0]["b_true"])
    n = len(recs)
    print(f"=== J5 coverage: {n} realizations (truth_seed >= {tmin}) ===", flush=True)

    b = onp.array([r["b_mean"] for r in recs])
    sd_t = onp.array([r["sd_tot"] for r in recs])
    sd_b = onp.array([r["sd_betw"] for r in recs])
    eq = onp.array([r["equilibrated"] for r in recs])
    j3 = onp.array([r["j3"] for r in recs])
    acc = onp.array([r["acceptance"] for r in recs])

    # START-QUALITY GATES, read from each realization's own log. A realization whose displaced
    # start was NOT at the typical set, or whose shell-1 phase moved, contributes a pull from a
    # chain that began somewhere it should not have -- and averaging that in silently is the same
    # error class as averaging in an un-equilibrated chain. The `.json` summaries do not carry
    # these (they predate the check), so they are grepped from the logs and reported explicitly.
    import re as _re
    gates = {}
    for r in recs:
        lg = os.path.join(LOGD, f"j5_t{r['truth_seed']}.log")
        pri = sh1 = cov = None
        if os.path.exists(lg):
            t = open(lg).read()
            mp = _re.search(r"deviation ([\d.]+) vs tol ([\d.]+) -> (PASS|FAIL)", t)
            if mp:
                pri = (float(mp.group(1)), float(mp.group(2)), mp.group(3))
            ms = _re.search(r"GATE shell-1 frozen: max\|dphase\| = ([\d.eE+-]+) rad.*?-> (PASS|FAIL)", t)
            if ms:
                sh1 = (float(ms.group(1)), ms.group(2))
            mc = _re.search(r"coverage: (\d+) real dofs binned vs RES\^3 = (\d+) \((\w+)\)", t)
            if mc:
                cov = mc.group(3)
        gates[r["truth_seed"]] = (pri, sh1, cov)

    print(f"\n--- per-realization health ---", flush=True)
    print(f"  equilibrated: {int(eq.sum())}/{n}   J3 pass: {int(j3.sum())}/{n}   "
          f"acceptance {acc.min():.2f}-{acc.max():.2f} (mean {acc.mean():.2f})", flush=True)
    gp = [t for t, (pri, sh1, cov) in gates.items()
          if pri and pri[2] == "PASS" and sh1 and sh1[1] == "PASS" and cov == "EXACT"]
    gf = [t for t in gates if t not in gp]
    print(f"  start gates (prior power / shell-1 phase / dof coverage): {len(gp)}/{n} all-PASS",
          flush=True)
    if gf:
        print(f"  START-GATE FAILURES at truth seeds {sorted(gf)}:", flush=True)
        for t in sorted(gf):
            pri, sh1, cov = gates[t]
            print(f"    t{t}: prior={pri}  shell1={sh1}  coverage={cov}", flush=True)
        print(f"    These realizations' chains began somewhere they should not have. They are\n"
              f"    counted below only if also equilibrated -- inspect before trusting the pull.",
              flush=True)
    worst_dev = max((pri[0] / pri[1] for pri, _s, _c in gates.values() if pri), default=float("nan"))
    print(f"  worst prior-gate deviation across realizations: {worst_dev:.3f} x tolerance",
          flush=True)
    if not eq.all():
        bad = [f"t{r['truth_seed']}" for r, e in zip(recs, eq) if not e]
        print(f"  NOT equilibrated: {' '.join(bad)}  -- reported separately below, not dropped",
              flush=True)

    m = eq  # the equilibrated subset is the one the coverage claim is made on
    print(f"\n--- pull statistics on the {int(m.sum())} equilibrated realizations ---", flush=True)
    print(f"  (pull = (b_est - b_true)/sd; mean must be 0, width must be 1;", flush=True)
    print(f"   se(mean) = 1/sqrt(N) = {1/onp.sqrt(max(int(m.sum()),1)):.3f}, "
          f"se(width) = 1/sqrt(2N) = {1/onp.sqrt(2*max(int(m.sum()),1)):.3f})", flush=True)
    z_t = (b - b_true[None, :]) / sd_t
    z_b = (b - b_true[None, :]) / sd_b
    print(f"\n  {'operator':>10} {'b mean':>10} {'b scatter':>10} {'mean sd_tot':>11} "
          f"{'pull mean':>10} {'pull sd':>8} {'VERDICT':>16} | {'betw-only pull sd':>17}",
          flush=True)
    verdicts = {}
    for i, nm in enumerate(ops):
        zm = float(z_t[m, i].mean())
        zs = float(z_t[m, i].std(ddof=1)) if int(m.sum()) > 1 else float("nan")
        se_m = 1.0 / onp.sqrt(max(int(m.sum()), 1))
        se_s = 1.0 / onp.sqrt(2 * max(int(m.sum()), 1))
        biased = abs(zm) > 3 * se_m
        miscal = abs(zs - 1.0) > 3 * se_s
        v = "OK" if not (biased or miscal) else \
            ("BIASED" if biased and not miscal else
             ("UNDER-COVERS" if zs > 1 else "OVER-COVERS") + (" +BIASED" if biased else ""))
        verdicts[nm] = v
        print(f"  {nm:>10} {b[m, i].mean():+10.5f} {b[m, i].std():10.5f} {sd_t[m, i].mean():11.5f} "
              f"{zm:+10.3f} {zs:8.3f} {v:>16} | {float(z_b[m, i].std(ddof=1)) if int(m.sum()) > 1 else float('nan'):17.3f}",
              flush=True)

    print(f"\n  the between-only column is the discarded-conditional-variance bug measured over "
          f"{int(m.sum())}\n  realizations rather than argued: if it reads >> 1 while the "
          f"total-variance column reads ~1,\n  the fix is confirmed independently of the algebra.",
          flush=True)

    # a second, distribution-level check: the fraction inside +/-1 and +/-2 sigma
    print(f"\n--- empirical coverage of the quoted intervals ---", flush=True)
    print(f"  {'operator':>10} {'|z|<1':>8} {'(0.683)':>8} {'|z|<2':>8} {'(0.954)':>8}", flush=True)
    for i, nm in enumerate(ops):
        f1 = float((onp.abs(z_t[m, i]) < 1).mean())
        f2 = float((onp.abs(z_t[m, i]) < 2).mean())
        print(f"  {nm:>10} {f1:8.3f} {0.683:8.3f} {f2:8.3f} {0.954:8.3f}", flush=True)

    # MINIMUM-N GUARD. At small `N` this test has no power and would report PASS vacuously: with
    # `N=1` the pull sd is undefined and `se(mean) = 1.0`, so nothing can clear a 3-se bar and every
    # parameter reads "OK". Reporting that as a PASS would be the same error as reading an
    # un-equilibrated chain's posterior -- a statistic quoted before it means anything. So refuse a
    # verdict below `J5_NMIN` and say so.
    nmin = int(os.environ.get("J5_NMIN", "20"))
    ok = all(v == "OK" for v in verdicts.values())
    if int(m.sum()) < nmin:
        print(f"\n  >>> NO VERDICT: {int(m.sum())} equilibrated realizations is below the "
              f"minimum of {nmin}.", flush=True)
        print(f"      At this N the bars are {3/onp.sqrt(max(int(m.sum()),1)):.2f} (mean) and "
              f"{3/onp.sqrt(2*max(int(m.sum()),1)):.2f} (width) wide, so 'OK' would mean 'not yet\n"
              f"      measurable', not 'calibrated'. The table above is a progress read, not a "
              f"result.", flush=True)
    else:
        print(f"\n  >>> J5 {'PASS' if ok else 'FAIL'}: "
              f"{'all five parameters unbiased and correctly calibrated' if ok else 'see VERDICT column'}",
              flush=True)
        if not ok:
            print(f"      per-parameter: " + ", ".join(f"{k}={v}" for k, v in verdicts.items()),
                  flush=True)
    onp.savez(os.path.join(LOGD, "j5_coverage.npz"), b=b, sd_tot=sd_t, sd_betw=sd_b,
              b_true=b_true, equil=eq, ops=onp.array(ops))
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
