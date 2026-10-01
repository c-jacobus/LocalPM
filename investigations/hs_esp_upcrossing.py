"""Replace the survival product with a correlated-steps UP-CROSSING rate (and, with the peak
weight in `p`, excursion-set peaks).

Section 28 showed the survival-product bracket straddles the truth in both slope and collapsed
mass fraction, so it is one mechanism -- but the truth sits at DIFFERENT places in the bracket for
the two quantities (0.28 in `f_coll`, 0.73-1.02 in slope), so no interpolation between the limits
can match both. The fix is to stop approximating the survival product and compute the
first-crossing rate that correlated steps actually give.

For a trajectory that is differentiable in `S` -- which a Gaussian-filtered cascade gives and a
sharp-k one does not -- the first-crossing rate in the up-crossing approximation is

    f(S) dS = dS * Integral_{B'}^{inf} d(dd) (dd - B') p(delta = B, dd ; S),      dd = d delta/dS

i.e. the rate at which trajectories cross the barrier UPWARD. There is no survival product and no
independence assumption anywhere in it.

On the grid, per Lagrangian cell, with the barrier carrying its own measured scatter `tau_l`:

    p_l(q) = DeltaS_l * N(delta_l(q) - B_l ; tau_l) * max(dd_l(q) - B'_l, 0)

The Gaussian factor IS the smeared `delta = B` condition (the barrier scatter is exactly what
smears it), `dd_l` is `d delta / dS` by finite difference ACROSS LEVELS -- which the ladder already
provides -- and `B'_l = dB/dS` likewise. Dimensions check: `[1/delta] * [delta/S] * [S]` is
dimensionless, as a probability must be.

**The analytic limit is checked FIRST and the grid formula is never trusted before it passes.**
For a bivariate Gaussian `(delta, dd)` with `<delta^2> = S`, `<delta dd> = 1/2` (which follows from
`d<delta^2>/dS = 1`) and `<dd^2> = Sigma`, the integral above has a closed form:

    f = N(B; 0, sqrt(S)) * [ sig * phi(z) + (mu - B') * Phi((mu - B')/sig) ]
    mu = B/(2S),   sig^2 = Sigma - 1/(4S),   z = (B' - mu)/sig

so the numerical rate is validated against that on synthetic data where `S` and `Sigma` are known,
before it is applied to the real field.

Env: HS_REAL (default 2), HS_LMIN (default 3), HS_PEAK (1 = ESP, multiply by the peak weight).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.stats import norm as jnorm
from scipy.stats import norm as snorm

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import hs_seed
from collapse_roc import M_P
from hs_c1_s1 import halo_table

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
DX = BOX / RES
N_MIN = int(os.environ.get("HS_NMIN", 30))
L_MIN = int(os.environ.get("HS_LMIN", 3))
L_MAX = 13
USE_PEAK = bool(int(os.environ.get("HS_PEAK", "1")))
REAL = hs_seed.get_real()
SEEDTAG = hs_seed.seed_tag(REAL)
FDTYPE = jnp.float64
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def upcross_analytic(B, Bp, S, Sigma):
    """Closed form of the up-crossing integral for a bivariate Gaussian (delta, dd)."""
    mu = B / (2.0 * S)
    var = Sigma - 1.0 / (4.0 * S)
    sig = onp.sqrt(onp.maximum(var, 1e-300))
    a = (mu - Bp) / sig
    return snorm.pdf(B, 0.0, onp.sqrt(S)) * (sig * snorm.pdf(a) + (mu - Bp) * snorm.cdf(a))


def upcross_numeric(delta, dd, B, Bp, tau):
    """The grid formula, per cell, WITHOUT the DeltaS factor (added by the caller)."""
    return jnorm.pdf(delta - B, 0.0, tau) * jnp.maximum(dd - Bp, 0.0)


def analytic_limit_check():
    """Does the grid formula reproduce the closed form on synthetic Gaussian data?"""
    log("--- analytic limit: grid formula vs the closed-form up-crossing integral ---")
    rng = onp.random.default_rng(0)
    n = 4_000_000
    worst = 0.0
    log(f"  {'S':>6s} {'Sigma':>7s} {'B':>6s} {'B_prime':>8s} {'analytic':>12s} "
        f"{'numeric':>12s} {'rel':>9s}")
    for S, Sigma, B, Bp in ((1.0, 0.40, 1.686, 0.0), (0.5, 0.90, 1.686, -0.20),
                            (2.0, 0.20, 1.500, 0.05), (1.4, 0.35, 1.900, -0.10)):
        cov = onp.array([[S, 0.5], [0.5, Sigma]])
        x = rng.multivariate_normal([0.0, 0.0], cov, size=n)
        d, ddv = x[:, 0], x[:, 1]
        # tau -> 0 recovers the delta function; a narrow Gaussian estimates it by kernel density
        tau = 0.02 * onp.sqrt(S)
        num = float(onp.mean(onp.asarray(upcross_numeric(jnp.asarray(d), jnp.asarray(ddv),
                                                         B, Bp, tau))))
        ana = float(upcross_analytic(B, Bp, S, Sigma))
        rel = abs(num - ana) / ana
        worst = max(worst, rel)
        log(f"  {S:>6.2f} {Sigma:>7.2f} {B:>6.3f} {Bp:>8.2f} {ana:>12.5e} {num:>12.5e} "
            f"{rel:>9.2e}")
        del x, d, ddv
    ok = worst < 0.02
    log(f"  worst relative deviation {worst:.3e} over 4e6 samples "
        f"(Monte-Carlo floor ~{1/onp.sqrt(n):.1e})  {'PASS' if ok else '**FAIL**'}")
    return ok, worst


def main():
    t0 = time.time()
    log(f"=== ESP / up-crossing first-crossing rate (seed={SEEDTAG}, "
        f"peak weight {'ON (ESP)' if USE_PEAK else 'OFF (up-crossing only)'}) ===\n")
    ok, worst = analytic_limit_check()
    if not ok:
        log("\nanalytic limit FAILED -- the grid formula is not the up-crossing rate; stopping "
            "before it touches real data.")
        return 1

    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    b1 = json.load(open(OUT / f"HS_B1_PERLEVEL_SIGMA_{SEEDTAG}.json"))
    sig_l = {int(k): float(v) for k, v in b1["sigma_of_l"].items()}
    ladder = hs.build_ladder(DX, RES)
    order = [lv.index for lv in ladder.levels]
    Bsmt = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    levels = list(range(L_MIN, L_MAX + 1))
    V, N_TOT = BOX ** 3, RES ** 3

    log(f"\n--- barrier and its S-derivative (SMT, untuned) ---")
    log(f"  {'l':>3s} {'S_l':>8s} {'B_l':>8s} {'dB/dS':>9s} {'DeltaS':>8s} {'tau_l':>8s}")
    Bp, dS = {}, {}
    for l in levels:
        lo, hi = l - 1, l + 1
        if lo in S_l and hi in S_l:
            Bp[l] = (Bsmt[lo] - Bsmt[hi]) / (S_l[lo] - S_l[hi])
            dS[l] = abs(S_l[lo] - S_l[hi]) / 2.0
        else:
            o = hi if lo not in S_l else lo
            Bp[l] = (Bsmt[l] - Bsmt[o]) / (S_l[l] - S_l[o])
            dS[l] = abs(S_l[l] - S_l[o])
        log(f"  {l:>3d} {S_l[l]:>8.4f} {Bsmt[l]:>8.4f} {Bp[l]:>9.4f} {dS[l]:>8.4f} "
            f"{sig_l[l]:>8.4f}")

    # cascade: keep delta per level on the FINE grid (prolonging decimated levels) so the
    # S-derivative can be taken across the decimation boundary without a grid mismatch
    delta_L = hs_seed.build_delta_L(REAL)
    dj = jnp.asarray(delta_L, dtype=FDTYPE)
    dl_fine = {}
    out = dj
    for lv in ladder.levels:
        out = hs.smooth_passes(out, lv.a, lv.n_pass)
        if L_MIN - 1 <= lv.index <= L_MAX + 1:
            dl_fine[lv.index] = onp.asarray(out if not lv.n_dec else hs.prolong(out, lv.n_dec))
        if lv.decimate_after:
            out = hs.decimate(out)
    del out
    log(f"\n[cascade] delta stored on the fine grid for levels "
        f"{min(dl_fine)}..{max(dl_fine)} ({sum(v.nbytes for v in dl_fine.values())/2**30:.1f} GiB)")

    tbl = halo_table(hs_seed.load_fof(REAL), N_MIN)
    ll = sorted(masses); edges = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l]*masses[ll[i-1]]) if i > 0 else masses[l]/1.265
        hi = onp.sqrt(masses[l]*masses[ll[i+1]]) if i < len(ll)-1 else masses[l]*1.265
        edges[l] = (lo, hi)
    n_fof = {l: int(((tbl["mass"] >= edges[l][0]) & (tbl["mass"] < edges[l][1])).sum())/V
             for l in levels}
    M_LO, M_HI = edges[L_MIN][0], edges[L_MAX][1]
    sel_t = (tbl["mass"] >= M_LO) & (tbl["mass"] < M_HI)
    f_true = float(tbl["mass"][sel_t].sum()) / (N_TOT * M_P)

    log(f"\n--- mass function, up-crossing rate ---")
    log(f"  {'l':>3s} {'M_l':>10s} {'n_FoF':>11s} {'n_upcross':>11s} {'ratio':>7s}")
    psum, rows = 0.0, []
    for l in levels:
        lo, hi = l - 1, l + 1
        if lo in dl_fine and hi in dl_fine:
            dd = (dl_fine[lo] - dl_fine[hi]) / (S_l[lo] - S_l[hi])
        else:
            o = hi if lo not in dl_fine else lo
            dd = (dl_fine[l] - dl_fine[o]) / (S_l[l] - S_l[o])
        p = upcross_numeric(jnp.asarray(dl_fine[l]), jnp.asarray(dd), Bsmt[l], Bp[l],
                            sig_l[l]) * dS[l]
        if USE_PEAK:
            p = p * hs.peak_weight(jnp.asarray(dl_fine[l]), DX, mode="hessian")
        s = float(jnp.sum(p))
        psum += s
        n = s * M_P / (masses[l] * V)
        rows.append(dict(level=l, M=masses[l], n_fof=n_fof[l], n=n,
                         ratio=n/n_fof[l] if n_fof[l] > 0 else float("nan")))
        log(f"  {l:>3d} {masses[l]:>10.3e} {n_fof[l]:>11.4e} {n:>11.4e} {rows[-1]['ratio']:>7.3f}")
        del p, dd

    f_coll = psum / N_TOT
    ntot = sum(r["n"] for r in rows)
    ntrue = sum(n_fof[l] for l in levels)
    dln = onp.array([onp.log(edges[l][1]/edges[l][0]) for l in levels])
    Ms = onp.array([masses[l] for l in levels])
    def slope(y):
        y = onp.asarray(y)/dln; g = y > 0
        return float(onp.polyfit(onp.log(Ms[g]), onp.log(y[g]), 1)[0])
    sl_t, sl_m = slope([n_fof[l] for l in levels]), slope([r["n"] for r in rows])
    worst_r = max(abs(r["ratio"]-1) for r in rows if r["n_fof"] > 0)

    log(f"\n--- against the truth, and against the survival-product arms ---")
    log(f"  {'quantity':<22s} {'truth':>10s} {'up-crossing':>12s} {'ratio':>8s}")
    log(f"  {'f_coll':<22s} {f_true:>10.5f} {f_coll:>12.5f} {f_coll/f_true:>8.3f}")
    log(f"  {'n_tot':<22s} {ntrue:>10.4e} {ntot:>12.4e} {ntot/ntrue:>8.3f}")
    log(f"  {'dln n/dlnM':<22s} {sl_t:>10.3f} {sl_m:>12.3f} {'':>8s}")
    log(f"  {'worst |ratio-1|':<22s} {'-':>10s} {worst_r:>12.3f} "
        f"  gate B (<=0.10): {'PASS' if worst_r <= 0.10 else 'FAIL'}")

    json.dump(dict(rows=rows, f_coll=f_coll, f_true=f_true, f_ratio=f_coll/f_true,
                   n_tot=ntot, n_true=ntrue, n_ratio=ntot/ntrue,
                   slope_model=sl_m, slope_truth=sl_t, worst_ratio=worst_r,
                   use_peak=USE_PEAK, analytic_limit_worst=worst,
                   meta=dict(seed=SEEDTAG, levels=levels, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_ESP_UPCROSS_{SEEDTAG}{'_peak' if USE_PEAK else ''}.json", "w"),
              indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
