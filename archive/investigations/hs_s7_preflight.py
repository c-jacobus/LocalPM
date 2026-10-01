"""S7 preflight: the per-arm noise model, the Wiener ceiling, and the metrics' analytic limits.

S7 is a weekend run (a forward evaluation is ~100 s; a MAP anneal is hundreds of iterations), so
the pieces that must be RIGHT before launching are built and checked here rather than discovered
mid-run:

1. **The metrics, against their analytic limits.** `r`, `A` and `cos dphi` must all be exactly 1
   in the noiseless perfect-model limit, and the implementation is checked against that plus two
   controls (a pure amplitude rescale must move `A` and leave `cos dphi` alone; a pure phase
   rotation must do the reverse). This is the registered prediction of the whole S7 design -- that
   the amplitude channel carries a coherent transfer deficit and the phase channel does not -- so
   the estimator has to demonstrate that separation on data where the answer is known.

2. **The noise model, per arm.** Section 40 established that the lumped `P_err` double-counts:
   it already contains the target's own sampling noise, which is sub-Poissonian at `0.42x`. Each
   arm therefore needs `N(k) = 0.42 W^2(k)/n_bar + P_err_expected(k)` with its OWN
   `P_err_expected`, measured against the EXPECTED-field target. Sharing one noise model across
   arms is the asymmetric-arms error this project has already paid for once.

3. **The Wiener ceiling `r_W(k)` each arm can reach**, computed from the measured `P_target` rather
   than from quoted values. This bounds S7 before it is run: no reconstruction can beat it, and the
   gap between arms at `k = 0.4` is what S7b is asking about.

Env: HS_REAL (default 2), HS_BARRIER (default sc).
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from hyppm.inference import heft_common as hc
import heft_operators as hops
from hs_s2_headtohead import (rfft_c, kgrid, hermitian_weight, band_balanced_weight,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT)

REAL = int(os.environ.get("HS_REAL", 2))
BAR = os.environ.get("HS_BARRIER", "sc").lower()
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
LAM_SMOOTH = 1e-3


def log(m):
    print(m, flush=True)


def metrics(sh, s, ib, wb, nb, cnt):
    """r(k), A(k), cos dphi(k) -- the three channels, reported separately and never collapsed."""
    num = onp.bincount(ib, weights=wb*onp.real(sh*onp.conj(s)), minlength=nb)
    Ps = onp.bincount(ib, weights=wb*onp.abs(sh)**2, minlength=nb)
    Pt = onp.bincount(ib, weights=wb*onp.abs(s)**2, minlength=nb)
    r = num/onp.sqrt(onp.maximum(Ps*Pt, 1e-300))
    A = onp.sqrt(onp.maximum(Ps, 0)/onp.maximum(Pt, 1e-300))
    amp = onp.abs(sh)*onp.abs(s)
    cw = onp.bincount(ib, weights=wb*amp*onp.cos(onp.angle(sh)-onp.angle(s)), minlength=nb)
    aw = onp.bincount(ib, weights=wb*amp, minlength=nb)
    return r, A, cw/onp.maximum(aw, 1e-300)


def main():
    t0 = time.time()
    log(f"=== S7 preflight (seed {REAL}, barrier {BAR}) ===\n")
    kmag = kgrid(); wH = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2*onp.pi/BOX*0.999, onp.pi*RES/BOX*1.001, 25)
    kc = onp.sqrt(edges[:-1]*edges[1:]); nb = len(edges)-1
    idxb = onp.digitize(kmag.ravel(), edges)-1
    okb = (idxb >= 0) & (idxb < nb); ib = idxb[okb]; wb = wH.ravel()[okb]
    cnt = onp.bincount(ib, weights=wb, minlength=nb); norm = BOX**3/RES**6

    # ---------- 1. analytic limits ----------
    log("--- 1. metric analytic limits (the estimator must show the channel separation) ---")
    rng = onp.random.default_rng(0)
    s = (rng.normal(size=okb.sum()) + 1j*rng.normal(size=okb.sum()))
    tests = []
    r, A, c = metrics(s, s, ib, wb, nb, cnt)
    g = cnt > 0
    tests.append(("perfect model (s_hat = s)", float(onp.max(onp.abs(r[g]-1))),
                  float(onp.max(onp.abs(A[g]-1))), float(onp.max(onp.abs(c[g]-1)))))
    r, A, c = metrics(1.37*s, s, ib, wb, nb, cnt)
    tests.append(("pure amplitude rescale x1.37", float(onp.max(onp.abs(r[g]-1))),
                  float(onp.max(onp.abs(A[g]-1.37))), float(onp.max(onp.abs(c[g]-1)))))
    ph = onp.exp(1j*0.3)
    r, A, c = metrics(ph*s, s, ib, wb, nb, cnt)
    tests.append(("pure phase rotation 0.3 rad", float(onp.max(onp.abs(r[g]-onp.cos(0.3)))),
                  float(onp.max(onp.abs(A[g]-1))), float(onp.max(onp.abs(c[g]-onp.cos(0.3))))))
    log(f"  {'test':<30s} {'|r-exp|':>10s} {'|A-exp|':>10s} {'|cos-exp|':>11s}")
    ok1 = True
    for nm_, a, b, cc in tests:
        ok1 &= max(a, b, cc) < 1e-12
        log(f"  {nm_:<30s} {a:>10.2e} {b:>10.2e} {cc:>11.2e}")
    log(f"  -> r, A, cos dphi all exact in their known limits: {'PASS' if ok1 else '**FAIL**'}")
    log(f"  -> a pure amplitude rescale moves A only; a pure phase rotation moves r and cos only.")
    log(f"     The channels separate as the S7 design assumes.")
    del s

    # ---------- 2+3. per-arm noise model and Wiener ceiling ----------
    log(f"\n--- 2. per-arm noise model on the EXPECTED-field target ---")
    d1 = json.load(open(OUT / f"HS_P1_PERR_DECOMP_real{REAL}.json"))
    h2 = json.load(open(OUT / f"HS_H2_HOD_TARGET_real{REAL}.json"))
    nbar = h2["n_bar"]; Pn = 1.0/nbar
    W2 = onp.array(d1["W2"]); subP = 0.4225
    tag = f"_real{REAL}_raw_pwhessian" + ("" if BAR == "smt" else f"_{BAR}")
    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}.npz")
    heft = list(hops.OPERATOR_NAMES); coll = [f"C{l}" for l in CORE_LEVELS]
    ops = {n: rfft_c(z[f"H_{n}"]) for n in heft}
    ops.update({f"C{l}": rfft_c(z[f"C_{l}"]) for l in CORE_LEVELS})
    # the expected-field target, rebuilt by Push 1 and cached there via its P_err; recompute the
    # target field itself is expensive, so the per-arm fit uses the SAMPLED target's Gram and the
    # expected target's own P_err from Push 1 for H+C; for H and C1 the expected target is needed.
    # EVERY arm is measured against the SAME expected-field target. Mixing an expected-target
    # P_err for one arm with sampled-target P_err for the others is the asymmetric-arms error the
    # S7 design explicitly forbids, and it would bias the comparison the S7b gate rests on.
    ex = CACHE / f"hod_expected_real{REAL}.npy"
    if not ex.exists():
        log(f"  ** the expected-field target is not cached; run hs_p1_perr_decomposition.py "
            f"first **")
        return 2
    tgt = onp.load(ex).astype(onp.float64)
    log(f"  target: EXPECTED field (no Bernoulli/Poisson draw), std = {tgt.std():.4f}")
    tk = rfft_c(tgt).ravel()[okb]; del tgt
    wfit = band_balanced_weight(kmag, wH, edges)
    sel = (kmag > 0) & (kmag < K_FIT)
    fm = sel.ravel()[okb]; wf = wfit.ravel()[okb][fm]
    ARMS = {"H": (heft, ("O_1",)), "C1": (["O_1"]+coll, ("O_1",)),
            "H+C": (heft+coll, ("O_1",))}
    Ptgt = onp.bincount(ib, weights=wb*onp.abs(tk)**2, minlength=nb)/onp.maximum(cnt, 1)*norm
    res = {}
    log(f"\n  {'arm':<5s} {'k':>6s} {'P_err':>9s} {'0.42W2/n':>9s} {'N_tot':>9s} {'P_sig':>9s} "
        f"{'r_W':>7s}")
    for arm, (names, pin) in ARMS.items():
        F = [ops[n].ravel()[okb] for n in names]; N = len(names)
        A = onp.zeros((N, N)); Vv = onp.zeros(N)
        Gk = onp.zeros((nb, N, N)); Vk = onp.zeros((nb, N))
        for i in range(N):
            for j in range(i, N):
                pr = onp.real(F[i]*onp.conj(F[j]))
                A[i, j] = A[j, i] = float(onp.sum(wf*pr[fm]))
                gg = onp.bincount(ib, weights=wb*pr, minlength=nb)
                Gk[:, i, j] = gg; Gk[:, j, i] = gg; del pr
            pr = onp.real(F[i]*onp.conj(tk))
            Vv[i] = float(onp.sum(wf*pr[fm]))
            Vk[:, i] = onp.bincount(ib, weights=wb*pr, minlength=nb); del pr
        Sk = onp.bincount(ib, weights=wb*onp.abs(tk)**2, minlength=nb)
        ci = [names.index(c) for c in names if c.startswith("C")]
        Af = A.copy()
        if len(ci) > 2:
            D = onp.zeros((len(ci)-2, N))
            for rr_ in range(len(ci)-2):
                D[rr_, ci[rr_]] = 1.0; D[rr_, ci[rr_+1]] = -2.0; D[rr_, ci[rr_+2]] = 1.0
            Af = Af + LAM_SMOOTH*onp.trace(Af)/N*(D.T@D)
        io = names.index("O_1"); fr = [i for i in range(N) if i != io]
        b = onp.zeros(N); b[io] = 1.0
        b[fr] = onp.linalg.solve(Af[onp.ix_(fr, fr)], Vv[fr]-Af[onp.ix_(fr, [io])][:, 0])
        e = (onp.einsum("i,kij,j->k", b, Gk, b) - 2.0*(Vk@b) + Sk)/onp.maximum(cnt, 1)*norm
        Nk = subP*W2*Pn + e
        Psig = onp.maximum(Ptgt - subP*W2*Pn, 1e-30)
        rW = onp.sqrt(Psig/(Psig+Nk))
        res[arm] = dict(P_err=e.tolist(), N=Nk.tolist(), P_sig=Psig.tolist(), r_W=rW.tolist())
        for kk in (0.20, 0.40, 0.62):
            i = int(onp.argmin(abs(kc-kk)))
            log(f"  {arm:<5s} {kc[i]:>6.3f} {e[i]:>9.1f} {subP*W2[i]*Pn:>9.1f} {Nk[i]:>9.1f} "
                f"{Psig[i]:>9.1f} {rW[i]:>7.4f}")
        del F, Gk, Vk
    log(f"\n--- 3. the Wiener ceiling S7 cannot beat ---")
    log(f"  {'k':>6s}" + "".join(f"{a:>10s}" for a in ARMS))
    for kk in (0.20, 0.40, 0.62, 0.80):
        i = int(onp.argmin(abs(kc-kk)))
        log(f"  {kc[i]:>6.3f}" + "".join(f"{res[a]['r_W'][i]:>10.4f}" for a in ARMS))
    i4 = int(onp.argmin(abs(kc-0.40)))
    log(f"\n  At k = 0.40 the arms' ceilings differ by "
        f"{max(res[a]['r_W'][i4] for a in ARMS)-min(res[a]['r_W'][i4] for a in ARMS):.4f} in r_W "
        f"-- that is the size of the effect gate S7b is asking about.")
    chk = abs(res["H+C"]["P_err"][int(onp.argmin(abs(kc-0.358)))]
              - d1["P_err_expected"][int(onp.argmin(abs(kc-0.358)))])
    log(f"\n  cross-check: this run's H+C P_err at k=0.358 agrees with Push 1's to {chk:.2e}")
    log(f"  All three arms are measured against the SAME expected-field target, so the S7b")
    log(f"  comparison is symmetric.")

    json.dump(dict(k=kc.tolist(), arms=res, one_over_nbar=Pn, subpoisson=subP,
                   W2=W2.tolist(), P_target=Ptgt.tolist(), limits_pass=bool(ok1),
                   meta=dict(seed=REAL, barrier=BAR, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_S7_PREFLIGHT_real{REAL}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
