"""J4 -- do the marginalized parameter posteriors from DIFFERENT basins agree?

This is the gate that decides whether basin multimodality actually matters for the deliverable. The
document has already established that distinct local minima exist, separated by a `1528`-nat barrier
and up to `27` phase points, and that they survive at realistic tracer noise. J4 asks the only
question that matters downstream: once the field is marginalized rather than profiled, does it
still matter WHICH basin the chain was started in?

**Two different statistics, because "agree" is two different questions and they can disagree.**

*(a) Do the quoted credible intervals overlap?* `|b_A - b_B| / sqrt(sd_A^2 + sd_B^2)` with `sd` the
full marginal (both variance terms). This is the question a reader of the parameter table asks. It
is CONSERVATIVE here in a way worth stating: all chains share one data realization, so their
conditional variances `E[Var[b|x]]` are nearly a common constant rather than independent, and
including that common part in the denominator of a DIFFERENCE inflates it. So a small value of this
statistic is weak evidence of agreement.

*(b) Are the chains sampling the same distribution at all?* `|b_A - b_B|` against the Monte-Carlo
standard error of each mean, `sd_betw / sqrt(n_eff)`, with `n_eff` from the measured integrated
autocorrelation time of the chain's own `b` trace. This is the sharp test: two chains on the same
unimodal posterior must agree to within their MCMC error, and a difference of many standard errors
is direct evidence of two distinct modes.

Reporting (a) alone would let a genuinely multimodal posterior look fine; reporting (b) alone would
flag differences too small to matter for any quoted number. Both are printed, and the verdict names
which one it rests on.

`tau_int` uses the standard initial-positive-sequence estimator on the normalized autocovariance,
which is the same convention the sampler-premise work in this project used, so the numbers are
comparable across tracks.
"""
import glob
import json
import os
import sys

import numpy as onp

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def tau_int(x):
    """Integrated autocorrelation time, initial-positive-sequence truncation."""
    x = onp.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    if n < 8 or x.std() == 0:
        return 1.0, 1.0
    # unbiased-ish autocovariance via FFT
    nf = 1
    while nf < 2 * n:
        nf *= 2
    f = onp.fft.rfft(x, nf)
    ac = onp.fft.irfft(f * onp.conj(f), nf)[:n].real
    ac /= ac[0]
    t = 1.0
    for k in range(1, n):
        if ac[k] <= 0.0:
            break
        t += 2.0 * ac[k]
    t = max(t, 1.0)
    return float(t), float(max(n / t, 1.0))


def main():
    arms = os.environ.get("J4_ARMS", "LAD,TRUTHMAP,RECONMAP").split(",")
    tag = os.environ.get("J4_TAG", "t0_s0")
    # every J4 arm runs the SAME truth and noise seed and differs only in its start file, so the
    # per-arm arrays are distinguished by the log/npy prefix the driver used
    recs = {}
    # Parse each arm's OWN log. The three arms share one truth seed and one noise seed -- they
    # differ only in their start file -- so before `JS_TAG` existed they raced on a single set of
    # `.npy`/`.json` outputs and only the last writer survived. The per-arm logs are the reliable
    # record for those runs.
    import re
    for a in arms:
        log = os.path.join(LOGD, f"j4d_{a}.log")
        if not os.path.exists(log):
            print(f"missing {log}")
            continue
        txt = open(log).read()
        m = re.search(r"=== marginalized b posterior.*?\n(.*?)\n  variance split", txt, re.S)
        if not m:
            print(f"{a}: posterior table not found (chain may still be running)")
            continue
        rows = {}
        for line in m.group(1).strip().split("\n"):
            p = line.split()
            if len(p) >= 8 and p[0].startswith("O_"):
                rows[p[0]] = dict(mean=float(p[1]), sd_betw=float(p[2]),
                                  sd_cond=float(p[3]), sd_tot=float(p[4]),
                                  true=float(p[5]), nsig=float(p[6]))
        eq = "EQUILIBRATED: True" in txt
        j3 = ">>> J3 PASS" in txt
        acc = re.search(r"acceptance = ([\d.]+) \(all iters\), ([\d.]+) \(KEPT", txt)
        c = {k: (float(v), float(w)) for k, v, w in
             re.findall(r"  (c[12]): mean ([-+\d.]+) sd ([\d.]+)", txt)}
        recs[a] = dict(rows=rows, equil=eq, j3=j3,
                       acc_kept=float(acc.group(2)) if acc else float("nan"),
                       c=c)
        # the per-arm b trace, for n_eff
        bf = os.path.join(LOGD, f"joint_b_{tag}.npy")
        recs[a]["trace"] = onp.load(bf) if os.path.exists(bf) else None

    ok = [a for a in arms if a in recs and recs[a]["rows"]]
    if len(ok) < 2:
        print(f"\nonly {len(ok)} arm(s) complete -- J4 needs at least two. Wait for the chains.")
        return 1

    ops = list(recs[ok[0]]["rows"].keys())
    print(f"=== J4: parameter agreement across {len(ok)} basins ===", flush=True)
    print(f"\n--- per-arm health ---", flush=True)
    for a in ok:
        r = recs[a]
        print(f"  {a:>10}: equilibrated={r['equil']}  J3={r['j3']}  "
              f"kept-phase acceptance={r['acc_kept']:.3f}", flush=True)

    print(f"\n--- per-arm marginalized posteriors (sd = full marginal, both variance terms) ---",
          flush=True)
    hdr = f"  {'operator':>10} {'true':>7}"
    for a in ok:
        hdr += f" | {a[:10]:>19}"
    print(hdr, flush=True)
    for nm in ops:
        line = f"  {nm:>10} {recs[ok[0]]['rows'][nm]['true']:+7.3f}"
        for a in ok:
            d = recs[a]["rows"][nm]
            line += f" | {d['mean']:+8.5f}+/-{d['sd_tot']:.5f}"
        print(line, flush=True)

    # Distance from the TRUTH per arm. J4's stated question is whether the arms agree with each
    # other, but if they disagree the immediately useful follow-up is which of them is right --
    # and on a mock the truth is available, so there is no reason to leave that unmeasured.
    print(f"\n--- distance from the truth, per arm (n sigma on the full marginal) ---", flush=True)
    print(f"  {'operator':>10}" + "".join(f" {a[:10]:>11}" for a in ok), flush=True)
    worst_arm = {}
    for nm in ops:
        line = f"  {nm:>10}"
        for a in ok:
            d = recs[a]["rows"][nm]
            z = abs(d["mean"] - d["true"]) / d["sd_tot"]
            worst_arm[a] = max(worst_arm.get(a, 0.0), z)
            line += f" {z:11.2f}"
        print(line, flush=True)
    print(f"  {'WORST':>10}" + "".join(f" {worst_arm[a]:11.2f}" for a in ok), flush=True)
    best = min(ok, key=lambda a: worst_arm[a])
    print(f"  >>> best arm: {best} (worst parameter {worst_arm[best]:.2f} sigma); "
          f"worst arm: {max(ok, key=lambda a: worst_arm[a])} "
          f"({max(worst_arm.values()):.2f} sigma)", flush=True)

    print(f"\n--- (a) do the quoted intervals overlap?  |db|/sqrt(sd_A^2+sd_B^2) ---", flush=True)
    print(f"      (conservative: chains share one data realization, so sd_cond is common)",
          flush=True)
    pairs = [(ok[i], ok[j]) for i in range(len(ok)) for j in range(i + 1, len(ok))]
    print(f"  {'operator':>10}" + "".join(f" {p[0][:6]}/{p[1][:6]:>7}" for p in pairs), flush=True)
    worst_a = 0.0
    for nm in ops:
        line = f"  {nm:>10}"
        for a, bb in pairs:
            da = recs[a]["rows"][nm]; db = recs[bb]["rows"][nm]
            z = abs(da["mean"] - db["mean"]) / onp.sqrt(da["sd_tot"] ** 2 + db["sd_tot"] ** 2)
            worst_a = max(worst_a, z)
            line += f" {z:14.2f}"
        print(line, flush=True)
    print(f"  worst pairwise interval separation: {worst_a:.2f} sigma", flush=True)

    print(f"\n--- (b) are they the same distribution?  |db| / MCMC standard error ---", flush=True)
    tr = recs[ok[0]].get("trace")
    if tr is None:
        print(f"  (b trace not found at joint_b_{tag}.npy -- skipping the sharp test)", flush=True)
        neff = None
    else:
        print(f"  {'operator':>10} {'tau_int':>8} {'n_eff':>8} {'sem':>10}"
              + "".join(f" {p[0][:6]}/{p[1][:6]:>7}" for p in pairs), flush=True)
        worst_b = 0.0
        for i, nm in enumerate(ops):
            t, ne = tau_int(tr[:, i])
            sem = recs[ok[0]]["rows"][nm]["sd_betw"] / onp.sqrt(ne)
            line = f"  {nm:>10} {t:8.2f} {ne:8.1f} {sem:10.6f}"
            for a, bb in pairs:
                da = recs[a]["rows"][nm]; db = recs[bb]["rows"][nm]
                z = abs(da["mean"] - db["mean"]) / max(sem * onp.sqrt(2), 1e-300)
                worst_b = max(worst_b, z)
                line += f" {z:14.1f}"
            print(line, flush=True)
        print(f"  worst pairwise mean separation: {worst_b:.1f} standard errors", flush=True)
        print(f"  NOTE tau_int/n_eff are from ONE arm's trace and applied to all -- adequate for\n"
              f"       an order-of-magnitude read on the standard error, not a precise one.",
              flush=True)

    verdict = worst_a < 3.0
    print(f"\n  >>> J4 {'PASS' if verdict else 'FAIL'} on criterion (a): worst interval "
          f"separation {worst_a:.2f} vs gate 3.0", flush=True)
    print(f"      Criterion (a) is the one the gate rests on -- it is the question a reader of the\n"
          f"      parameter table actually asks. Criterion (b) is reported because it is the\n"
          f"      sharper test of multimodality, and a large (b) with a passing (a) means the\n"
          f"      basins are genuinely distinct but not distinct ENOUGH to move a quoted number.",
          flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
