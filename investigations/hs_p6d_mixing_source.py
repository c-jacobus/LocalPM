"""What sets the level-to-mass mapping width, if concentrating weight on peaks does not?

`hs_p6c_mixing_peakweight.py` found the production peak weight narrows the mapping only from
0.430 to 0.375 dex, and that sharpening it 8x changes nothing (0.375-0.377 over sharp 0.25-2) while
discarding 42-59% of the weight. So the width is not "weight spread over the proto-halo patch":
the peakiest cells alone still map onto a 0.375 dex spread of host masses.

Two candidate sources remain, and they separate cleanly in one pass:

  (a) EACH CELL'S OWN first-crossing distribution is spread over adjacent levels. `p_l` is a
      probability over levels with gate width `tau_l^2 = sigma_B^2 + S_unres,l`, so even a
      perfectly-identified proto-halo centre contributes weight to a band of labels. Measured as
      the p-weighted std of `log M_l` WITHIN each cell, averaged over in-halo cells.
  (b) Cells of one level genuinely sit in halos of different mass. Measured by assigning each
      cell to its SINGLE most-probable level (argmax) and repeating 42.2's histogram. This removes
      (a) entirely and leaves only (b).

If (a) is large and the argmax mapping is narrow, the width is the stochastic barrier's own spread
over levels -- a property of `tau`, which is MEASURED (sec 34, C1) rather than free, and which no
site or weight choice can remove. If the argmax mapping is still wide, it is (b).

Production weight throughout (`p_l * peak_weight(delta_l, sharp=1)`), SC barrier, FoF `b = 0.2`.
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import hs_seed
from hs_c1_s1 import halo_table

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
DX = BOX / RES
REAL = int(os.environ.get("HS_REAL", 2))
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== source of the mapping width (seed {REAL}) ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    tau = {l: float(onp.sqrt(pooled**2 + S_un[l])) for l in S_l}
    lad = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    lv = list(range(4, 14))
    spacing = float(onp.log10(masses[5] / masses[4]))

    gid = hs_seed.load_fof(REAL)
    tbl = halo_table(gid, 30)
    host = onp.zeros(RES**3, dtype=onp.float32)
    host[tbl["members"]] = onp.repeat(tbl["mass"], onp.diff(tbl["offsets"])).astype(onp.float32)
    inhalo = host > 0
    lhost = onp.where(inhalo, onp.log10(onp.maximum(host, 1.0)), 0.0).astype(onp.float64)
    del gid, host, tbl

    N = RES ** 3
    W0 = onp.zeros(N); W1 = onp.zeros(N); W2 = onp.zeros(N)
    best_w = onp.zeros(N); best_l = onp.full(N, -1, dtype=onp.int16)
    dj = jnp.asarray(hs_seed.build_delta_L(REAL), dtype=jnp.float32)
    tot = hs.survival_totals(dj, lad, B, tau)
    for L, p_l, d_l in hs.first_crossing_iter(dj, lad, B, tau, tot):
        if L.index not in lv:
            del p_l, d_l
            continue
        dxl = lad.dx_at(L.n_dec)
        p64 = (p_l * hs.peak_weight(d_l, dxl, mode="hessian", sharp=1.0)).astype(jnp.float64)
        w = onp.asarray(p64 if not L.n_dec else hs.prolong(p64, L.n_dec) / (8.0 ** L.n_dec)).ravel()
        m = onp.log10(masses[L.index])
        W0 += w; W1 += w * m; W2 += w * m * m
        up = w > best_w
        best_w[up] = w[up]; best_l[up] = L.index
        log(f"  level {L.index:>2d} accumulated, {time.time()-t0:.0f}s")
        del p_l, d_l, p64, w
    del dj, tot

    # (a) the within-cell spread of labels
    sel = inhalo & (W0 > 0)
    mu = W1[sel] / W0[sel]
    var = onp.maximum(W2[sel] / W0[sel] - mu ** 2, 0.0)
    within = float(onp.sqrt((W0[sel] * var).sum() / W0[sel].sum()))
    within_rms_of_std = float((W0[sel] * onp.sqrt(var)).sum() / W0[sel].sum())
    log(f"\n(a) within-cell spread of level labels (weight-averaged over in-halo cells):")
    log(f"    rms {within:.3f} dex,  mean std {within_rms_of_std:.3f} dex   "
        f"(level spacing {spacing:.3f})")

    # (b) argmax assignment: each cell to its single most probable level
    ed = onp.arange(12.8, 15.9, 0.10)
    cen = 0.5 * (ed[:-1] + ed[1:])
    rows = []
    log(f"\n(b) mapping with each cell assigned to its ARGMAX level only:")
    log(f"  {'l':>3s} {'log M_l':>8s} {'<log M>':>8s} {'offset':>8s} {'width':>7s} {'w/spacing':>9s}")
    for l in lv:
        c = (best_l == l) & inhalo
        h, _ = onp.histogram(lhost[c], bins=ed, weights=W0[c])
        t = max(h.sum(), 1e-30)
        mm = float((h * cen).sum() / t)
        sd = float(onp.sqrt((h * (cen - mm) ** 2).sum() / t))
        lm = float(onp.log10(masses[l]))
        rows.append(dict(level=l, logM_l=lm, mean_logM=mm, offset=mm - lm, width=sd))
        log(f"  {l:>3d} {lm:>8.3f} {mm:>8.3f} {mm-lm:>+8.3f} {sd:>7.3f} {sd/spacing:>9.2f}")
    wa = onp.array([r["width"] for r in rows])
    log(f"\n  argmax mapping width: mean {wa.mean():.3f}, range {wa.min():.3f}-{wa.max():.3f} dex")

    p = OUT / f"HS_P6D_MIXING_SOURCE_real{REAL}.json"
    json.dump(dict(within_cell_rms=within, within_cell_mean_std=within_rms_of_std,
                   argmax_rows=rows, argmax_mean_width=float(wa.mean()), spacing_dex=spacing,
                   soft_mean_width_prod=0.375,
                   meta=dict(seed=REAL, weight="p_l*peak_weight(sharp=1)",
                             wall_seconds=time.time() - t0)), open(p, "w"), indent=1)
    log(f"\n=== done in {time.time()-t0:.0f}s | wrote {p} ===")


if __name__ == "__main__":
    sys.exit(main())
