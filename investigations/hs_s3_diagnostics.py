"""LAGRANGIAN_HALO_SURROGATE.md v3 -- stage S3 (mass function and labelling diagnostics).

Not an off-ramp: S3 exists to say WHY S1/S2 came out the way they did, and its S3.4 result is the
explicit TRIGGER for the labelling variants (V-norm, V-dil) in v3 sec 12.

* S3.1 mass function `n_l = sum_q p_l(q) m_p / (M_l V)` against the FoF mass function integrated
  over each level's own bin. Gates: SMT untuned within 25% for levels 4-13; CAL (fit on seed A,
  evaluated on seed B) within 10% -- the CAL arm needs the second seed's PM run and is not
  attempted here.
* S3.2 per-particle labels: expected `sum_l p_l log M_l / sum_l p_l` against the log true host
  mass, for every FoF member and separately at proto-halo centres. This is the Sheth-Mo-Tormen
  (2001) test; large per-particle scatter and much smaller at centres is the EXPECTED answer, not
  a failure. No gate.
* S3.4 halo weight scatter: `W_h = sum_{i in members} sum_l b_l p_l(q_i)`, `CV^2` at fixed mass.
  Uncorrelated weight scatter inflates the effective shot noise by `(1 + CV^2)`.
  **`CV^2 > 0.2` in any core mass bin, together with S2b missed or marginal, is the trigger.**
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

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
from collapse_roc import build_fof_catalog, M_P
from hs_c1_s1 import build_delta_L, halo_table

RES = int(os.environ.get("HS_RES", 512))
BOX = hc.BOXSIZE
DX = BOX / RES
CORE_LEVELS = tuple(range(4, 14))
FDTYPE = jnp.float32 if os.environ.get("HS_DTYPE", "32") == "32" else jnp.float64
MOMENT = os.environ.get("HS_MOMENT", "exact")
VNORM = bool(int(os.environ.get("HS_VNORM", "0")))
OUT = Path(__file__).resolve().parent.parent / "results"
MASS_BINS = [(1e13, 3e13), (3e13, 1e14), (1e14, 1e17)]
RESULTS = {}


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== v3 S3 diagnostics (RES={RES}, dx={DX:.4f}) ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    sigma_B = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_{MOMENT}.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}

    delta_L = jnp.asarray(build_delta_L(), dtype=FDTYPE)
    group_id = build_fof_catalog()
    tbl = halo_table(group_id, 30)
    mem = tbl["members"]
    mi, mj, mk = onp.unravel_index(mem, (RES, RES, RES))
    V = BOX ** 3

    totals = hs.survival_totals(delta_L, ladder, B, tau)
    p_sum_box = {}
    p_mem = {}
    for lv, p_l, _ in hs.first_crossing_iter(delta_L, ladder, B, tau, totals):
        if lv.index not in CORE_LEVELS:
            continue
        if VNORM:
            dxl = ladder.dx_at(lv.n_dec)
            c_l = hs.smooth_to_sigma(p_l, lv.sigma, dxl)
            p_l = hs.vnorm_weight(p_l, c_l, lv.sigma, dxl)
            del c_l
        f = 2 ** lv.n_dec
        p_sum_box[lv.index] = float(jnp.sum(p_l)) * (8.0 ** lv.n_dec)
        p_mem[lv.index] = onp.asarray(p_l)[mi // f, mj // f, mk // f] / (8.0 ** lv.n_dec)

    # ---- S3.1 mass function ----
    log("\n--- S3.1 mass function: model vs FoF, per level bin ---")
    edges = {}
    ls = sorted(masses)
    for i, l in enumerate(ls):
        lo = onp.sqrt(masses[l] * masses[ls[i - 1]]) if i > 0 else masses[l] / 1.265
        hi = onp.sqrt(masses[l] * masses[ls[i + 1]]) if i < len(ls) - 1 else masses[l] * 1.265
        edges[l] = (lo, hi)
    rows = []
    worst = 0.0
    log(f"  {'l':>3s} {'M_l':>10s} {'bin lo-hi':>21s} {'n_model':>11s} {'n_FoF':>11s} {'ratio':>8s}")
    for l in CORE_LEVELS:
        lo, hi = edges[l]
        n_model = p_sum_box[l] * M_P / (masses[l] * V)
        n_fof = int(((tbl["mass"] >= lo) & (tbl["mass"] < hi)).sum()) / V
        ratio = n_model / n_fof if n_fof > 0 else onp.nan
        rows.append(dict(level=l, M=masses[l], bin=[lo, hi], n_model=n_model, n_fof=n_fof,
                         ratio=ratio))
        if onp.isfinite(ratio):
            worst = max(worst, abs(ratio - 1.0))
        log(f"  {l:>3d} {masses[l]:10.3e} {lo:9.2e}-{hi:9.2e} {n_model:11.4e} {n_fof:11.4e} "
            f"{ratio:8.3f}")
    ok31 = worst <= 0.25
    log(f"  worst |ratio - 1| = {worst:.3f}  (gate: SMT untuned within 25%)  "
        f"{'PASS' if ok31 else '**FAIL**'}")
    RESULTS["S3.1"] = dict(rows=rows, worst=worst, passed=bool(ok31))

    # ---- S3.2 per-particle labels ----
    log("\n--- S3.2 per-particle mass labels (Sheth-Mo-Tormen 2001 test; no gate) ---")
    w_tot = sum(p_mem[l] for l in CORE_LEVELS)
    lg = sum(p_mem[l] * onp.log10(masses[l]) for l in CORE_LEVELS)
    safe = onp.where(w_tot > 0, w_tot, 1.0)
    lab = onp.where(w_tot > 0, lg / safe, onp.nan)
    rep = onp.repeat(onp.arange(tbl["n_halo"]), onp.diff(tbl["offsets"]))
    true_lg = onp.log10(tbl["mass"])[rep]
    s32 = []
    for lo, hi in MASS_BINS:
        sel = (tbl["mass"][rep] >= lo) & (tbl["mass"][rep] < hi) & onp.isfinite(lab) & (w_tot > 0)
        if sel.sum() < 10:
            continue
        d = lab[sel] - true_lg[sel]
        s32.append(dict(m_lo=lo, m_hi=hi, n=int(sel.sum()), bias=float(d.mean()),
                        scatter=float(d.std())))
        log(f"  {lo:.0e}-{hi:.0e}: bias {d.mean():+.4f} dex, scatter {d.std():.4f} dex "
            f"({int(sel.sum())} members)")
    RESULTS["S3.2"] = dict(rows=s32)

    # ---- S3.4 halo weight scatter ----
    log("\n--- S3.4 halo weight scatter CV^2 (the TRIGGER for the labelling variants) ---")
    try:
        s2 = json.load(open(OUT / f"HS_B0_S2_res{RES}_lam0.5_{MOMENT}"
                            f"{'_vnorm' if VNORM else ''}.json"))
        b_l = {int(k[1:]): v for k, v in
               s2["results"]["T_HEFT"]["configs"]["H+C"]["b"].items() if k.startswith("C")}
        src = "S2 fit (T_HEFT, H+C)"
    except (FileNotFoundError, KeyError):
        b_l = {l: 1.0 for l in CORE_LEVELS}
        src = "unit coefficients (S2 fit not available)"
    log(f"  b_l from: {src}")
    W = sum(b_l.get(l, 0.0) * p_mem[l] for l in CORE_LEVELS)
    W_h = onp.add.reduceat(W, tbl["offsets"][:-1])
    s34 = []
    trig = False
    for lo, hi in MASS_BINS:
        sel = (tbl["mass"] >= lo) & (tbl["mass"] < hi)
        if sel.sum() < 10:
            continue
        v = W_h[sel]
        cv2 = float(v.var() / max(v.mean() ** 2, 1e-300))
        s34.append(dict(m_lo=lo, m_hi=hi, n_halo=int(sel.sum()), mean_W=float(v.mean()),
                        CV2=cv2, shot_inflation=1.0 + cv2))
        trig = trig or cv2 > 0.2
        log(f"  {lo:.0e}-{hi:.0e}: <W_h> = {v.mean():.4f}, CV^2 = {cv2:.4f}  "
            f"-> effective shot noise x{1+cv2:.3f}")
    log(f"  TRIGGER (CV^2 > 0.2 in any core bin): {'YES' if trig else 'no'}")
    RESULTS["S3.4"] = dict(rows=s34, trigger=bool(trig), b_source=src)

    RESULTS["_meta"] = dict(res=RES, dx=DX, sigma_B=sigma_B, levels=list(CORE_LEVELS),
                           wall_seconds=time.time() - t0)
    path = OUT / f"HS_S3_res{RES}_{MOMENT}{'_vnorm' if VNORM else ''}.json"
    with open(path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    log(f"\n=== S3 done in {time.time()-t0:.1f}s | wrote {path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
