"""H0 follow-up -- if a free monotone barrier cannot reach f_coll = 1, is tau the next lever?

H0's registered prediction: "If CAL cannot reach f_coll ~ 1 with a monotone barrier, the deficit is
not in B_l and the next candidate is tau_l -- report which." CAL reached 0.852 with beta driven to
zero (i.e. it spent its freedom flattening the barrier toward a constant) and failed the gate. So
this scans the remaining gate parameter.

`f_coll = mean_q [1 - prod_l (1 - g_l)]` with `g_l = Phi((delta_l - B_l)/tau_l)`, so a wider `tau`
raises `g` in the tail and therefore raises `f_coll`. The question is whether it can reach 1
without wrecking the slope -- `tau` also controls how sharply levels separate, so it is not a free
amplitude knob.

Scans a global multiplier on `tau_l` at three barriers (SMT, SC, CAL), reporting `f_coll` and
slope together so the trade is visible rather than a single number being quoted.
"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import hs_h0_cal_barrier as H0
from hyppm.tracer import halo_surrogate as hs; from hyppm.inference import heft_common as hc; import hs_seed

OUT = Path(__file__).resolve().parent.parent / "results"
SEED = int(os.environ.get("HS_REAL", 2))
MULTS = [float(x) for x in os.environ.get("HS_TAU_MULT", "1,1.5,2,3,4,6").split(",")]


def main():
    t0 = time.time()
    print(f"=== H0b: tau scan at three barriers (seed {SEED}) ===\n", flush=True)
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{H0.RES}_model_exact.json"))["C1"]["sigma_B"])
    tau0 = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    levels = list(range(H0.L_MIN, H0.L_MAX + 1))
    order = [l for l in sorted(S_l) if l >= H0.L_MIN]
    V = H0.BOX ** 3
    cal = json.load(open(OUT / f"HS_H0_CAL_fit2_eval1.json"))["cal"]

    lad, store = H0.load_levels(SEED, order)
    n_t, f_t, ed = H0.truth(SEED, masses, levels)
    sl_t = H0.slope(n_t, masses, ed, levels)
    print(f"[truth] f_coll = {f_t:.5f}, slope = {sl_t:.3f}\n", flush=True)

    BARS = (("SMT", 0.707, 0.485, 0.615),
            ("SC",  1.0, 0.0, 1.0),
            ("CAL", cal["a"], cal["beta"], cal["gamma"]))
    print(f"  {'barrier':<6s} {'tau x':>6s} {'f_coll':>9s} {'/truth':>8s} {'slope':>8s} "
          f"{'slope err':>10s} {'worst|r-1|':>11s}", flush=True)
    rows = []
    for nm, a, b, g in BARS:
        for m in MULTS:
            tau = {l: tau0[l] * m for l in tau0}
            n, f, fg, _ = H0.model(store, order, S_l, tau, masses, levels, V, a, b, g)
            sl = H0.slope(n, masses, ed, levels)
            w = max(abs(n[l]/n_t[l]-1) for l in levels if n_t[l] > 0)
            rows.append(dict(barrier=nm, tau_mult=m, f_coll=f, f_ratio=f/f_t, slope=sl,
                             slope_err=sl-sl_t, worst=w))
            print(f"  {nm:<6s} {m:>6.1f} {f:>9.5f} {f/f_t:>8.3f} {sl:>8.3f} {sl-sl_t:>+10.3f} "
                  f"{w:>11.3f}", flush=True)
        print(flush=True)

    best = min(rows, key=lambda r: abs(r["f_ratio"]-1) + abs(r["slope_err"]))
    print(f"  closest joint point: {best['barrier']} at tau x{best['tau_mult']:.1f} -> "
          f"f_coll {best['f_ratio']:.3f}, slope err {best['slope_err']:+.3f}, "
          f"worst |r-1| {best['worst']:.3f}")
    ok = abs(best["f_ratio"]-1) <= 0.15 and abs(best["slope_err"]) <= 0.10
    print(f"  does ANY (barrier, tau) point clear H0's bar?  {'YES' if ok else 'NO'}")
    json.dump(dict(rows=rows, f_true=f_t, slope_true=sl_t, best=best, any_pass=bool(ok),
                   meta=dict(seed=SEED, mults=MULTS, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_H0B_TAUSCAN_real{SEED}.json", "w"), indent=2, default=float)
    print(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
