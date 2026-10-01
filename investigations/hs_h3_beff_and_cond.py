"""H3 -- b_eff, and the C1 conditioning number under SC.

**H3.** The HOD's only route to a real systematic in phase inference is mass-dependent
incompleteness. The effective bias

    b_eff = sum_l N_gal(M_l) n_l b(M_l) / sum_l N_gal(M_l) n_l

is a RATIO, so a uniform incompleteness cancels exactly, top and bottom, and costs nothing; a
TILTED one does not. Computed with the model's own `n_l` and with the truth's, using a standard
`b(M)`. Under SMT the mass-function slope error was `+0.274`; under SC it is `+0.038` and `-0.017`
on the two seeds, both inside the `0.076` seed-scatter floor -- so the prediction is that the
incompleteness is now uniform to within what can be measured and `b_eff` agrees after one global
amplitude.

**Conditioning.** Section 35.2 refuted the claim that a flat barrier improves conditioning: `H+C`
goes `1.01e6 -> 1.23e6`. But that is `H+C`'s ABSOLUTE conditioning, not C1's relative advantage,
and section 36.3 measured the collapse-only basis at `cond = 3.4e3` under SC. So the
ill-conditioning plausibly lives in MIXING HEFT with the collapse ladder rather than in the ladder
itself. `cond(C1)` -- collapse plus `O_1` with `b_1` pinned -- is the number the sampler plan
actually rests on, and it is measured here rather than inherited from the SMT era.

`b(M)` is Tinker et al. (2010) for Delta = 200 rho_mean, a standard external fit, so neither the
model nor the truth can bias it.

Env: HS_REAL (default 2), HS_BARRIER (default sc).
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
from scipy.special import erf

import jax
jax.config.update("jax_enable_x64", True)

from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
from hs_s2_headtohead import (rfft_c, kgrid, hermitian_weight, band_balanced_weight,
                              RES, BOX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT)
from hs_c_sharp_scan import solve
from hs_c1_s1 import halo_table
from collapse_roc import M_P

REAL = int(os.environ.get("HS_REAL", 2))
BAR = os.environ.get("HS_BARRIER", "sc").lower()
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
V = BOX ** 3
DELTA_C = 1.686
LAM_SMOOTH = 1e-3


def log(m):
    print(m, flush=True)


def tinker_bias(M, sigma_M):
    """Tinker et al. (2010), Delta = 200 rho_mean. nu = delta_c / sigma(M)."""
    nu = DELTA_C / sigma_M
    y = onp.log10(200.0)
    A = 1.0 + 0.24 * y * onp.exp(-(4.0 / y) ** 4); a = 0.44 * y - 0.88
    B = 0.183; b = 1.5
    C = 0.019 + 0.107 * y + 0.19 * onp.exp(-(4.0 / y) ** 4); c = 2.4
    return 1.0 - A * nu ** a / (nu ** a + DELTA_C ** a) + B * nu ** b + C * nu ** c


def ngal(M, lM, sg, lM1, al, kp):
    nc = 0.5 * (1.0 + erf((onp.log10(M) - lM) / sg))
    M0 = kp * 10.0 ** lM
    return nc + onp.where(M > M0, nc * (onp.maximum(M - M0, 0.0) / 10.0 ** lM1) ** al, 0.0)


def main():
    t0 = time.time()
    log(f"=== H3 + conditioning (seed {REAL}, barrier {BAR}) ===\n")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    lv = list(CORE_LEVELS)
    Ml = onp.array([masses[l] for l in lv])
    sig_l = onp.array([onp.sqrt(S_l[l]) for l in lv])

    # ---------- H3: b_eff ----------
    s09 = json.load(open(OUT / f"HS_S09_COLLAPSED_FRACTION_real{REAL}.json"))
    # model n_l (as built, SC) and truth n_l, per level, from the S0.9 run's own level bins
    b1 = json.load(open(OUT / f"HS_B1_PERLEVEL_SIGMA_real{REAL}.json"))
    n_model = {r["level"]: r["n_perlevel"] if BAR != "sc" else None for r in b1["mass_function"]}
    # recompute model n_l under the CURRENT barrier directly from the cached operators' own sums
    # (S0.9 stores the totals, not per level) -- so instead use the mass-function arm from B1 if
    # SMT, else recompute from the ladder.
    from hyppm.tracer import halo_surrogate as hs
    import jax.numpy as jnp
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    tau = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    lad = hs.build_ladder(BOX / RES, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    dj = jnp.asarray(hs_seed.build_delta_L(REAL), dtype=jnp.float32)
    tot = hs.survival_totals(dj, lad, B, tau)
    n_mod = {}
    for L, p_l, _ in hs.first_crossing_iter(dj, lad, B, tau, tot):
        if L.index in lv:
            n_mod[L.index] = float(jnp.sum(p_l)) * (8.0 ** L.n_dec) * M_P / (masses[L.index] * V)
        del p_l
    del dj, tot

    tbl = halo_table(hs_seed.load_fof(REAL), 30)
    ll = sorted(masses); ed = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l]*masses[ll[i-1]]) if i > 0 else masses[l]/1.265
        hi = onp.sqrt(masses[l]*masses[ll[i+1]]) if i < len(ll)-1 else masses[l]*1.265
        ed[l] = (lo, hi)
    n_tru = {l: int(((tbl["mass"] >= ed[l][0]) & (tbl["mass"] < ed[l][1])).sum())/V for l in lv}

    sealed = json.load(open(OUT / f"HS_H2_SEALED_TRUTH_real{REAL}.json"))
    Ng = ngal(Ml, sealed["log_M_min"], sealed["sigma_logM"], sealed["log_M1"],
              sealed["alpha"], sealed["kappa"])
    bM = tinker_bias(Ml, sig_l)
    nm = onp.array([n_mod[l] for l in lv]); nt = onp.array([n_tru[l] for l in lv])
    beff_m = float((Ng*nm*bM).sum() / max((Ng*nm).sum(), 1e-300))
    beff_t = float((Ng*nt*bM).sum() / max((Ng*nt).sum(), 1e-300))
    log(f"  {'l':>3s} {'M_l':>10s} {'N_gal':>8s} {'b(M)':>7s} {'n_model':>11s} {'n_truth':>11s} "
        f"{'n_m/n_t':>8s}")
    for i, l in enumerate(lv):
        log(f"  {l:>3d} {Ml[i]:>10.3e} {Ng[i]:>8.3f} {bM[i]:>7.3f} {nm[i]:>11.4e} "
            f"{nt[i]:>11.4e} {nm[i]/max(nt[i],1e-300):>8.3f}")
    log(f"\n  b_eff(model) = {beff_m:.5f}")
    log(f"  b_eff(truth) = {beff_t:.5f}")
    log(f"  ratio        = {beff_m/beff_t:.5f}   ({100*(beff_m/beff_t-1):+.2f}%)")
    dseed = 0.004
    ok3 = abs(beff_m/beff_t - 1) <= dseed
    log(f"  GATE H3 (|ratio-1| <= Delta_seed = {dseed}): {'PASS' if ok3 else 'FAIL'}")
    log(f"  (a UNIFORM incompleteness cancels in this ratio exactly; what is measured here is")
    log(f"   only the TILT that survives it)")

    # ---------- conditioning: C1 under SC ----------
    log(f"\n--- conditioning under {BAR}: which basis carries the ill-conditioning? ---")
    tag = f"_real{REAL}_raw_pwhessian" + ("" if BAR == "smt" else f"_{BAR}")
    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}.npz")
    heft = list(hops.OPERATOR_NAMES); coll = [f"C{l}" for l in lv]
    allnames = heft + coll
    ops = {n: rfft_c(z[f"H_{n}"]) for n in heft}
    ops.update({f"C{l}": rfft_c(z[f"C_{l}"]) for l in lv})
    kmag = kgrid(); wH = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2*onp.pi/BOX*0.999, onp.pi*RES/BOX*1.001, 25)
    wfit = band_balanced_weight(kmag, wH, edges)
    sel = (kmag > 0) & (kmag < K_FIT)
    f = sel.ravel(); wf = wfit.ravel()[f]
    F = [ops[n].ravel()[f] for n in allnames]
    N = len(allnames)
    A = onp.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            v = float(onp.sum(wf*onp.real(F[i]*onp.conj(F[j])))); A[i, j] = A[j, i] = v
    del F, ops
    ARMS = {"H": (heft, ("O_1",)), "C0": (coll, ()), "C1": (["O_1"]+coll, ("O_1",)),
            "C2": (["O_1", "O_s2"]+coll, ("O_1",)), "H+C": (allnames, ("O_1",))}
    log(f"  {'arm':<5s} {'n_op':>5s} {'cond':>11s}")
    conds = {}
    for nm_, (use, pin) in ARMS.items():
        free = [x for x in use if x not in pin]
        ii = [allnames.index(x) for x in free]
        Af = A[onp.ix_(ii, ii)]
        sm = [x for x in free if x.startswith("C")]
        if sm:
            idx = [free.index(x) for x in sm]
            D = onp.zeros((max(len(idx)-2, 0), len(free)))
            for r in range(len(idx)-2):
                D[r, idx[r]] = 1.0; D[r, idx[r+1]] = -2.0; D[r, idx[r+2]] = 1.0
            Af = Af + LAM_SMOOTH*onp.trace(Af)/max(len(free), 1)*(D.T@D)
        c = float(onp.linalg.cond(Af)); conds[nm_] = c
        log(f"  {nm_:<5s} {len(use):>5d} {c:>11.3e}")
    log(f"\n  cond(H+C)/cond(C1) = {conds['H+C']/conds['C1']:.1f}x   "
        f"(the SMT-era figure was 450x)")
    log(f"  => the ill-conditioning lives in "
        f"{'MIXING HEFT with the ladder' if conds['C0'] < 0.1*conds['H+C'] else 'the ladder itself'}")

    json.dump(dict(beff_model=beff_m, beff_truth=beff_t, beff_ratio=beff_m/beff_t,
                   gate_H3=bool(ok3), n_model={str(k): v for k, v in n_mod.items()},
                   n_truth={str(k): v for k, v in n_tru.items()},
                   cond=conds, cond_ratio_HC_over_C1=conds['H+C']/conds['C1'],
                   meta=dict(seed=REAL, barrier=BAR, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_H3_BEFF_COND_real{REAL}_{BAR}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
