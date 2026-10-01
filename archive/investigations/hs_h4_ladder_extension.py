"""H4 -- does `O_1` survive a longer ladder, or was it covering the truncated low-mass end?

`CORE_LEVELS` is 4..13, but the ladder has levels 3, 2, 1, 0, -1, -2 below that; they are ordinary
levels (levels 1-3 are undecimated) and are merely excluded. An HOD has no slot for a diffuse
matter field -- galaxies live in haloes -- yet section 26 measured that dropping `O_1` makes the
model WORSE than HEFT alone on the dense targets. So something is load-bearing, and the question is
what.

Watch `b_1` as the ladder lengthens:

  * `b_1 -> 0`  : `O_1` was covering mass below the ladder's floor. The HOD route needs a longer
                  ladder, not a bias term, and `O_1` can be dropped.
  * `b_1` stays : `O_1` supplies something the halo picture structurally cannot, and HOD-only is
                  blocked -- the honest answer would be HOD + one matter operator.

**`b_1` must be FREE for this test**, so `O_1` is NOT pinned here -- which departs from the C1
convention deliberately and costs the number-conservation anchor for the duration of the
diagnostic.

**The ceiling to read `b_1` against is not zero.** Roughly 40% of the matter at `z = 0` is not in
haloes above `1e12`, so no ladder of haloes can ever span `O_1` completely; a small residual `b_1`
tracking the diffuse fraction is consistent with the FIRST branch, not the second.

Levels below 4 are "marginal"/"subgrid" in S0.3 terms (`sigma/dx < 1`), with translation covariance
`1.1e-4` to `6.2e-3` against the core's `1.4e-5`. That cost is real and is reported alongside.

Env: HS_REAL (default 2), HS_BARRIER (default sc), HS_TARGET ("hod" | "T_HEFT").
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
import hs_s2_headtohead as H
from hs_s2_headtohead import (deposit, as_contrast, rfft_c, kgrid, hermitian_weight,
                              band_balanced_weight, RES, BOX, DX, LAM_FRAC, K_FIT, MOMENT)

REAL = int(os.environ.get("HS_REAL", 2))
BAR = os.environ.get("HS_BARRIER", "sc").lower()
TGT = os.environ.get("HS_TARGET", "hod")
EXTRA = [3, 2, 1, 0, -1, -2]
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
LAM_SMOOTH = 1e-3


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== H4: ladder extension, watching b_1 (seed {REAL}, barrier {BAR}, target {TGT}) ===\n")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    tau = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    lad = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    s03 = {int(r["level"]): float(r["rel_err"]) for r in s0["S0.3 translation covariance"]["rows"]}

    tag = f"_real{REAL}_raw_pwhessian" + ("" if BAR == "smt" else f"_{BAR}")
    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}.npz")
    heft = list(hops.OPERATOR_NAMES)
    ops = {n: rfft_c(z[f"H_{n}"]) for n in heft}
    ops.update({f"C{l}": rfft_c(z[f"C_{l}"]) for l in range(4, 14)})
    log(f"[cached] HEFT + collapse levels 4..13")

    # ---- build the EXTRA collapse operators, levels 3..-2 ----
    delta_L = hs_seed.build_delta_L(REAL)
    psi = hs_seed.load_psi(REAL)
    want = set(EXTRA)
    saved = H.CORE_LEVELS
    H.CORE_LEVELS = tuple(sorted(want))
    for idx, pos, w in H.collapse_site_iter(delta_L, psi, lad, B, tau):
        ops[f"C{idx}"] = rfft_c(as_contrast(deposit(pos, w)))
        del pos, w
    H.CORE_LEVELS = saved
    log(f"[built] collapse levels {sorted(want)} "
        f"(S0.3 rel err: " + ", ".join(f"{l}:{s03.get(l, float('nan')):.1e}" for l in EXTRA) + ")")

    if TGT == "hod":
        h2 = json.load(open(OUT / f"HS_H2_HOD_TARGET_real{REAL}.json"))
        t = onp.load(CACHE / f"hod_target_real{REAL}_nbar{h2['n_bar']:.1e}.npy").astype(onp.float64)
    else:
        from hs_s2_headtohead import build_targets
        t = build_targets(hs_seed.load_fof(REAL), psi)[TGT]["field"]
    tk = rfft_c(t); del t, delta_L, psi

    kmag = kgrid(); wH = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2*onp.pi/BOX*0.999, onp.pi*RES/BOX*1.001, 25)
    wfit = band_balanced_weight(kmag, wH, edges)
    sel = (kmag > 0) & (kmag < K_FIT)
    f = sel.ravel(); wf = wfit.ravel()[f]
    tf = tk.ravel()[f]; del tk

    log(f"\n  {'lowest level':>13s} {'n_op':>5s} {'b_1 (O_1)':>11s} {'|b_1| / |b_1(4)|':>17s} "
        f"{'J':>12s} {'cond':>10s}")
    rows = []
    b1_ref = None
    for lowest in [4] + EXTRA:
        lv = list(range(lowest, 14))
        names = heft + [f"C{l}" for l in lv]
        F = [ops[n].ravel()[f] for n in names]
        N = len(names)
        A = onp.zeros((N, N)); V = onp.zeros(N)
        for i in range(N):
            for j in range(i, N):
                A[i, j] = A[j, i] = float(onp.sum(wf*onp.real(F[i]*onp.conj(F[j]))))
            V[i] = float(onp.sum(wf*onp.real(F[i]*onp.conj(tf))))
        S = float(onp.sum(wf*onp.abs(tf)**2))
        del F
        # smoothness penalty on the collapse block, O_1 NOT pinned
        ci = [names.index(f"C{l}") for l in lv]
        Af = A.copy()
        if len(ci) > 2:
            D = onp.zeros((len(ci)-2, N))
            for r in range(len(ci)-2):
                D[r, ci[r]] = 1.0; D[r, ci[r+1]] = -2.0; D[r, ci[r+2]] = 1.0
            Af = Af + LAM_SMOOTH*onp.trace(Af)/N*(D.T@D)
        b = onp.linalg.solve(Af, V)
        J = float(b @ A @ b - 2.0*V @ b + S)
        b1 = float(b[names.index("O_1")])
        if b1_ref is None:
            b1_ref = b1
        cond = float(onp.linalg.cond(Af))
        rows.append(dict(lowest=lowest, n_op=N, b_1=b1, ratio=b1/b1_ref, J=J, cond=cond,
                         M_floor=masses[lowest]))
        log(f"  {lowest:>13d} {N:>5d} {b1:>11.4f} {b1/b1_ref:>17.4f} {J:>12.5e} {cond:>10.2e}")

    b1s = [r["b_1"] for r in rows]
    log(f"\n  b_1 goes {b1s[0]:.4f} -> {b1s[-1]:.4f} as the ladder extends from level 4 to "
        f"{EXTRA[-1]} (M floor {rows[0]['M_floor']:.2e} -> {rows[-1]['M_floor']:.2e})")
    frac = abs(b1s[-1]/b1s[0])
    log(f"  |b_1| retained = {frac:.3f}")
    log(f"\n  Reading against the ~40% diffuse-matter ceiling:")
    dJ = abs(rows[-1]["J"] - rows[0]["J"]) / rows[0]["J"]
    if dJ < 0.01 and (frac > 1.5 or frac < 0.67):
        verdict = (f"INCONCLUSIVE: extending the ladder changes J by only {dJ:.2%}, while b_1 "
                   f"moves by {frac:.2f}x -- the added levels are nearly DEGENERATE with O_1, so "
                   f"b_1 is not a determined quantity in the extended basis and must not be read "
                   f"as evidence either way. What the flat J does say is that O_1 is NOT merely "
                   f"standing in for missing low-mass levels: if it were, adding them would have "
                   f"improved the fit.")
    elif frac < 0.5:
        verdict = ("b_1 FALLS substantially -> O_1 was covering the truncated low-mass end; a "
                   "longer ladder replaces it and O_1 can be dropped")
    elif frac > 0.85:
        verdict = ("b_1 is essentially UNCHANGED -> O_1 supplies something no halo ladder spans; "
                   "HOD-only is structurally blocked, the honest form is HOD + one matter operator")
    else:
        verdict = ("b_1 falls PARTLY -> consistent with the diffuse fraction; O_1 is reducible "
                   "but not removable")
    log(f"  VERDICT: {verdict}")

    json.dump(dict(rows=rows, b1_retained=frac, verdict=verdict, target=TGT,
                   s03_rel_err={str(k): v for k, v in s03.items() if k in EXTRA},
                   meta=dict(seed=REAL, barrier=BAR, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_H4_LADDER_real{REAL}_{TGT}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
