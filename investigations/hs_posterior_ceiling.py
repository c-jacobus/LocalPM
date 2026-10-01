"""Sec 58.8: the ceiling that is actually a theorem, and the convergence test it hands you free.

For the posterior mean `m = E[x|d]` the tower property gives `<m x> = <m^2>`, so for ANY estimator
`xhat(d)`,

    r(xhat, x) = <xhat x> / sqrt(<xhat^2><x^2>) = <xhat m> / sqrt(<xhat^2><x^2>)
               <= sqrt(<m^2>/<x^2>) = r(m, x)                       (Cauchy-Schwarz)

The posterior mean maximises `r`. No Gaussianity, no quadratic approximation, no Fisher -- which is
what sec 58.6(b) demolished. Two consequences this file measures:

1. **`r(m,x) = rms(m)/rms(x) = A(m)`**: for a CONVERGED posterior mean, `r` and `A` coincide shell by
   shell. `|r - A|` is therefore a convergence diagnostic requiring no reference.
2. **`sqrt(r(mhat) A(mhat))` estimates the converged `r(m,x)` from a FINITE chain.** With
   `mhat = m + eta`, `eta` independent of `x` with zero mean, the cross term is unbiased
   (`<mhat x> = <m^2>`) while the amplitude is not (`<mhat^2> = <m^2> + <eta^2>`). Writing
   `P_m = <mhat x> = r(mhat) A(mhat) P_x` gives `r(m) = sqrt(P_m/P_x) = sqrt(r(mhat) A(mhat))`,
   EXACTLY, for any noise level -- which is why this is better than the n_eff-deconvolution of
   sec 58.7, whose r-correction used the (biased) amplitude on both sides.

Part 1 verifies both claims on a Gaussian problem whose answer is known in closed form; part 2
applies them to the chains and checks the bound `r(arm) <= r(m)` against every arm in secs 52-58.

usage: python hs_posterior_ceiling.py [SEED]
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
K_EDGES = np.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])


def shell_stats(a, b, w, m):
    """r, A of field a against truth b within mask m, aggregated BEFORE ratioing."""
    pa = float(np.sum(w[m] * np.abs(a[m]) ** 2))
    pb = float(np.sum(w[m] * np.abs(b[m]) ** 2))
    c = float(np.sum(w[m] * np.real(a[m] * np.conj(b[m]))))
    return (c / np.sqrt(pa * pb) if pa > 0 and pb > 0 else np.nan,
            np.sqrt(pa / pb) if pb > 0 else np.nan)


def toy_gate(n=200_000, seed=0):
    """x ~ N(0,1), d = x + noise(sigma). Posterior mean m = d/(1+sigma^2), known r = 1/sqrt(1+s^2).
    Then corrupt m with independent noise (a short chain's Monte Carlo error) and check that
    sqrt(r*A) recovers the exact answer while r alone does not."""
    rng = np.random.default_rng(seed)
    print("  TOY GATE (Gaussian, closed form)")
    print(f"    {'sigma':>7} {'eta':>6} {'r(m) exact':>11} {'r(mhat)':>9} {'A(mhat)':>9} "
          f"{'sqrt(rA)':>9} {'|r-A|':>7}")
    ok = True
    for sig in (0.5, 1.0, 2.0):
        x = rng.normal(size=n)
        m = (x + rng.normal(scale=sig, size=n)) / (1 + sig ** 2)
        exact = 1.0 / np.sqrt(1 + sig ** 2)
        for eta in (0.0, 0.3):
            mh = m + rng.normal(scale=eta, size=n)
            r = float(np.mean(mh * x) / np.sqrt(np.mean(mh ** 2) * np.mean(x ** 2)))
            A = float(np.sqrt(np.mean(mh ** 2) / np.mean(x ** 2)))
            est = np.sqrt(max(r * A, 0.0))
            ok &= abs(est - exact) < 0.01
            print(f"    {sig:7.2f} {eta:6.2f} {exact:11.4f} {r:9.4f} {A:9.4f} {est:9.4f}"
                  f" {abs(r - A):7.3f}")
    print("    GATE PASS: sqrt(rA) recovers the exact r(m) at every noise level"
          if ok else "    GATE FAIL")
    return ok


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if not toy_gate():
        return
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from discodj.core.grids import get_fourier_grid
    from hyppm.inference import heft_common as hc
    from hyppm.inference.heft_prior import build_whitening_heft
    from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
    from hyppm.tracer.hs_marginal_noise import FISHER

    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    truth = np.asarray(x2s(s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)))
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    run = FISHER[seed]

    groups = {}
    for pat, lab in (("band_hmc_[12].npz", "PILOT chains (45 its, no burn-in) -- stability check"),
                     ("band_hmc_11.npz", "one production chain alone (90 samples)"),
                     ("band_hmc_1[123].npz", "58.7 conditional (k>0.6 frozen), L=10"),
                     ("band_hmc_2*_free.npz", "unconditional (all modes sampled), L=40"),
                     ("band_hmc_2*_unitmass.npz", "unconditional, unit mass, L=40"),
                     ("band_hmc_3*_nbar3e3.npz", "unconditional, n_bar = 3e-3 (10x density), L=40")):
        fs = sorted((R / run).glob(pat))
        if fs:
            groups[lab] = fs
    out = {}
    for lab, fs in groups.items():
        acc, n_tot = None, 0
        for f in fs:
            z = np.load(f)
            n = int(z["n_mean"]) if "n_mean" in z else 1
            if n == 0:
                continue
            acc = z["mean"] * n if acc is None else acc + z["mean"] * n
            n_tot += n
        if acc is None:
            continue
        mh = np.asarray(x2s(jnp.asarray(acc / n_tot)))
        print(f"\n  {lab}   ({len(fs)} chains, {n_tot} samples)")
        print(f"    {'shell':>14} {'r(mhat)':>9} {'A(mhat)':>9} {'|r-A|':>7} "
              f"{'-> r(m) = sqrt(rA)':>20}")
        rows = []
        for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:]):
            m = (kmag >= lo) & (kmag < hi)
            r, A = shell_stats(mh, truth, wH, m)
            est = float(np.sqrt(max(r * A, 0.0)))
            rows.append(dict(k_lo=float(lo), k_hi=float(hi), r=r, A=A, r_mean=est))
            print(f"    {lo:.3f}-{hi:.3f} {r:9.3f} {A:9.3f} {abs(r - A):7.3f} {est:20.3f}")
        out[lab] = rows
        # the same estimator on the NARROW shells the ceiling figure uses
        fp = R / run / "fisher_narrow.json"
        if fp.exists():
            nr = []
            for row in json.load(open(fp))["shells"]:
                m = (kmag >= row["k_lo"]) & (kmag < row["k_hi"])
                r, A = shell_stats(mh, truth, wH, m)
                nr.append(dict(k_lo=row["k_lo"], k_hi=row["k_hi"], r=r, A=A,
                               r_mean=float(np.sqrt(max(r * A, 0.0))),
                               fisher_ceiling=row["ceiling"]))
            out[lab + " | narrow"] = nr
            # per-CHAIN spread on the narrow shells: sqrt(rA) is unbiased but not noiseless, and
            # at high k (small r, small A) the sampling noise is what makes arms appear to exceed
            # a theorem's bound. The spread across independent chains is the honest error bar.
            per = []
            for f in fs:
                z = np.load(f)
                if int(z.get("n_mean", 1)) == 0:
                    continue
                mc = np.asarray(x2s(jnp.asarray(z["mean"])))
                per.append([float(np.sqrt(max(np.prod(shell_stats(mc, truth, wH,
                            (kmag >= row["k_lo"]) & (kmag < row["k_hi"]))), 0.0)))
                            for row in json.load(open(fp))["shells"]])
            if len(per) > 1:
                pa = np.array(per)
                for i, row in enumerate(out[lab + " | narrow"]):
                    row["r_mean_lo"] = float(pa[:, i].min())
                    row["r_mean_hi"] = float(pa[:, i].max())

    # the bound: no estimator may beat the posterior mean. Checked against every arm on file.
    ref = out.get("unconditional (all modes sampled), L=40") or next(iter(out.values()))
    print(f"\n  THE BOUND  r(estimator) <= r(m), against {list(out)[-1] if out else '-'}:")
    print(f"    {'arm':>44} " + " ".join(f"{r['k_lo']:.3f}-{r['k_hi']:.3f}".rjust(12)
                                         for r in ref))
    print(f"    {'-> ceiling r(m)':>44} " + " ".join(f"{r['r_mean']:12.3f}" for r in ref))
    arms = json.load(open("/global/u1/c/cjacobus/LocalPM/results/"
                          "HS_FIXAMP_EVAL.json"))
    viol = []
    for key, v in sorted(arms.items()):
        if not key.startswith(f"seed{seed}|") or not isinstance(v, dict) or "ic_shells" not in v:
            continue
        rr = [s["r"] for s in v["ic_shells"]]
        if len(rr) != len(ref):
            continue
        bad = [i for i, (a, b) in enumerate(zip(rr, ref)) if a > b["r_mean"] + 0.02]
        if bad:
            viol.append((key.split("|")[1], [f"{rr[i]:.3f}>{ref[i]['r_mean']:.3f}" for i in bad]))
        print(f"    {key.split('|')[1][:44]:>44} " + " ".join(f"{x:12.3f}" for x in rr))
    print(f"\n    {len(viol)} arms exceed the measured ceiling by > 0.02"
          + ("" if not viol else ": " + "; ".join(f"{a} ({','.join(b)})" for a, b in viol)))
    json.dump(out, open("/global/u1/c/cjacobus/LocalPM/results/"
                        "HS_POSTERIOR_CEILING.json", "w"), indent=1)
    print("  wrote results/HS_POSTERIOR_CEILING.json")


if __name__ == "__main__":
    main()
