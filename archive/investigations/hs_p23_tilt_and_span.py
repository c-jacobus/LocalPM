"""Push 2 -- error-bar the completeness tilt.  Push 3 -- answer H4 without a fit.

**Push 2.** Section 37.2's per-level completeness is `0.750 ... 0.631 ... 1.359`, and section 38.2
identified it as what corrupts the mass-split HOD fit. But the shape is a U with a minimum at
level 9, not a monotone tilt, and the two endpoints are where the counts are smallest -- a
1 Gpc/h box holds only tens of haloes near `1e15`. Counts and Poisson errors are reported
alongside, so the question "is the 1.359 real or is it noise" is decided rather than assumed. If
levels 12-13 are noise-dominated, the real structure is a shallow dip from `0.75` to `0.63`, which
is a far more tractable defect than the full range suggests -- and it is the precondition section
38.2 set on whether a smooth two-parameter correction in `l` is defensible.

**Push 3.** Section 39's H4 test was inconclusive because `b_1` moved 4.17x while `J` moved 0.2% --
the added levels are nearly degenerate with `O_1`. But the question does not need a fit. Regress
`O_1` on the SPAN of the collapse levels and report `1 - R^2`: the fraction of the matter field the
ladder cannot reproduce. One linear solve on the Gram matrix, no coefficients to be degenerate.

  `1 - R^2` large -> `O_1` carries independent information and cannot be dropped.
  `1 - R^2` small -> `O_1` is nearly redundant, and the fact that dropping it makes the model worse
                     than HEFT alone is about that small residual -- a much sharper question.

Env: HS_REAL (default 2), HS_BARRIER (default sc).
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
from hyppm.tracer import halo_surrogate as hs
import jax.numpy as jnp
from hs_s2_headtohead import (rfft_c, kgrid, hermitian_weight, band_balanced_weight,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT)
from hs_c1_s1 import halo_table
from collapse_roc import M_P

REAL = int(os.environ.get("HS_REAL", 2))
BAR = os.environ.get("HS_BARRIER", "sc").lower()
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
V = BOX ** 3


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== Push 2 + Push 3 (seed {REAL}, barrier {BAR}) ===\n")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    tau = {l: float(onp.sqrt(pooled**2 + S_un[l])) for l in S_l}
    lad = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    lv = list(CORE_LEVELS)

    # ---------------- Push 2 ----------------
    log("--- Push 2: per-level completeness with counts and Poisson errors ---")
    tbl = halo_table(hs_seed.load_fof(REAL), 30)
    ll = sorted(masses); ed = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l]*masses[ll[i-1]]) if i > 0 else masses[l]/1.265
        hi = onp.sqrt(masses[l]*masses[ll[i+1]]) if i < len(ll)-1 else masses[l]*1.265
        ed[l] = (lo, hi)
    Ncnt = {l: int(((tbl["mass"] >= ed[l][0]) & (tbl["mass"] < ed[l][1])).sum()) for l in lv}
    dj = jnp.asarray(hs_seed.build_delta_L(REAL), dtype=jnp.float32)
    tot = hs.survival_totals(dj, lad, B, tau)
    n_mod = {}
    for L, p_l, _ in hs.first_crossing_iter(dj, lad, B, tau, tot):
        if L.index in lv:
            n_mod[L.index] = float(jnp.sum(p_l))*(8.0**L.n_dec)*M_P/(masses[L.index]*V)
        del p_l
    del dj, tot
    log(f"  {'l':>3s} {'M_l':>10s} {'N_halo':>8s} {'c = n_m/n_t':>13s} {'Poisson err':>12s} "
        f"{'sigma from 0.70':>15s}")
    rows = []
    for l in lv:
        nt = Ncnt[l]/V
        c = n_mod[l]/nt if nt > 0 else float("nan")
        err = c/onp.sqrt(max(Ncnt[l], 1))
        rows.append(dict(level=l, M=masses[l], N_halo=Ncnt[l], completeness=c, err=err))
        log(f"  {l:>3d} {masses[l]:>10.3e} {Ncnt[l]:>8d} {c:>13.3f} {err:>12.3f} "
            f"{(c-0.70)/err:>15.1f}")
    cc = onp.array([r["completeness"] for r in rows])
    ee = onp.array([r["err"] for r in rows])
    good = onp.array([r["N_halo"] >= 300 for r in rows])
    log(f"\n  levels with N_halo >= 300 (Poisson error < 6%): "
        f"{[rows[i]['level'] for i in range(len(rows)) if good[i]]}")
    log(f"  completeness over THOSE levels: {cc[good].min():.3f} - {cc[good].max():.3f}  "
        f"(range {cc[good].max()-cc[good].min():.3f})")
    log(f"  completeness over ALL levels:   {cc.min():.3f} - {cc.max():.3f}  "
        f"(range {cc.max()-cc.min():.3f})")
    noisy = [rows[i]['level'] for i in range(len(rows)) if not good[i]]
    log(f"  levels {noisy} are count-limited; their deviation from the trend is "
        f"{'CONSISTENT with Poisson' if all(abs(cc[i]-cc[good].mean())<3*ee[i] for i in range(len(rows)) if not good[i]) else 'NOT explained by Poisson'}")
    smooth = bool(cc[good].max()-cc[good].min() < 0.25)
    log(f"  => a smooth two-parameter correction in l is "
        f"{'DEFENSIBLE' if smooth else 'NOT defensible'} (sec 38.2's precondition)")

    # ---------------- Push 3 ----------------
    log(f"\n--- Push 3: how much of O_1 does the collapse ladder span? ---")
    tag = f"_real{REAL}_raw_pwhessian" + ("" if BAR == "smt" else f"_{BAR}")
    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}.npz")
    kmag = kgrid(); wH = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2*onp.pi/BOX*0.999, onp.pi*RES/BOX*1.001, 25)
    wfit = band_balanced_weight(kmag, wH, edges)
    sel = (kmag > 0) & (kmag < K_FIT)
    f = sel.ravel(); w = wfit.ravel()[f]
    o1 = rfft_c(z["H_O_1"]).ravel()[f]
    C = [rfft_c(z[f"C_{l}"]).ravel()[f] for l in lv]
    n = len(C)
    A = onp.zeros((n, n)); b = onp.zeros(n)
    for i in range(n):
        for j in range(i, n):
            A[i, j] = A[j, i] = float(onp.sum(w*onp.real(C[i]*onp.conj(C[j]))))
        b[i] = float(onp.sum(w*onp.real(C[i]*onp.conj(o1))))
    S = float(onp.sum(w*onp.abs(o1)**2))
    for nm_, sub in (("all 10 levels", list(range(n))),
                     ("levels 4-8 only", [i for i, l in enumerate(lv) if l <= 8]),
                     ("levels 9-13 only", [i for i, l in enumerate(lv) if l >= 9])):
        As = A[onp.ix_(sub, sub)]; bs = b[sub]
        x = onp.linalg.solve(As + 1e-12*onp.trace(As)/len(sub)*onp.eye(len(sub)), bs)
        R2 = float(bs @ x / S)
        log(f"  {nm_:<18s} R^2 = {R2:.6f}   1 - R^2 = {1-R2:.6f}")
        if nm_ == "all 10 levels":
            R2_all = R2
    log(f"\n  The collapse ladder spans {R2_all:.4%} of the matter field's weighted power;")
    log(f"  {1-R2_all:.4%} is independent of it.")
    if 1-R2_all < 0.02:
        v3 = (f"O_1 is NEARLY REDUNDANT ({1-R2_all:.2%} independent). Section 26's finding that "
              f"dropping it makes the model worse than HEFT alone is therefore about that small "
              f"residual -- a much sharper question than 'O_1 is load-bearing'.")
    else:
        v3 = (f"O_1 carries {1-R2_all:.1%} independent information and cannot be dropped; the "
              f"halo ladder genuinely does not span the matter field.")
    log(f"  VERDICT: {v3}")

    json.dump(dict(push2_rows=rows, completeness_good_range=[float(cc[good].min()),
                                                            float(cc[good].max())],
                   smooth_correction_defensible=smooth, noisy_levels=noisy,
                   push3_R2=R2_all, push3_one_minus_R2=1-R2_all, push3_verdict=v3,
                   meta=dict(seed=REAL, barrier=BAR, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_P23_TILT_SPAN_real{REAL}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
