"""The level-to-mass mapping width of the operator that is ACTUALLY fitted, across peak sharpness.

Section 42.2 measured the mapping width at 0.40-0.50 dex and section 42.4 concluded from it that
"the mapping width is close to what this construction can do". That measurement
(`hs_p6b_level_mixing.py`) weights each Lagrangian cell by its BARE first-crossing probability
`p_l`. The production operator does not deposit `p_l`: it deposits `p_l * peak_weight(delta_l)`
(`hs_s2_headtohead.collapse_site_iter`, `HS_PEAKW=hessian`), and the peak weight exists precisely
to move weight off filament ridges and onto proto-halo peaks -- i.e. to narrow exactly this
mapping. So 42.2 is the mixing width of an operator that is not the one being fitted, and 42.4's
"already at its optimum" rests on a sharpness optimum chosen by FREE-coefficient `P_err` (sec 24),
which is the instrument that cannot transfer to an HOD-constrained fit.

This measures the mapping with the production peak weight applied, at each sharpness, in one pass:
same Lagrangian cells, same FoF `b = 0.2` host masses, same histogram as 42.2. The `bare` arm must
reproduce 42.2's table, and is checked against its JSON.

Why the peak SHARPNESS and not the centroid, which is the lever this was first proposed for: the
centroid conventions change only the deposit POSITION (`collapse_site_iter` builds `pos` from
`raw`/`v1`/`v2` and leaves `w` untouched), so a mapping defined over which Lagrangian cells carry
weight is invariant to the centroid BY CONSTRUCTION; and sec 4.5 separately measured that the
mean-shift walks sites AWAY from the proto-halo's own Lagrangian centre (1.59-1.77x worse). The peak
weight is the component that changes which cells carry weight.

Env: HS_REAL (default 2), HS_SHARPS (default "0.25,0.5,1,2,4").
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
SHARPS = [float(s) for s in os.environ.get("HS_SHARPS", "0.25,0.5,1,2,4").split(",")]
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def stats(w, inhalo, lhost, ed, cen, logM_l):
    wi = w[inhalo]
    h, _ = onp.histogram(lhost[inhalo], bins=ed, weights=wi)
    tot = max(h.sum(), 1e-30)
    mu = float((h * cen).sum() / tot)
    sd = float(onp.sqrt((h * (cen - mu) ** 2).sum() / tot))
    return dict(w_in_halos=float(wi.sum() / max(w.sum(), 1e-30)), mean_logM=mu,
                offset=mu - logM_l, width=sd, w_total=float(w.sum()))


def main():
    t0 = time.time()
    log(f"=== mapping width with the production peak weight (seed {REAL}, sharps {SHARPS}) ===")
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
    lhost = onp.where(inhalo, onp.log10(onp.maximum(host, 1.0)), 0.0)
    del gid, host, tbl

    dj = jnp.asarray(hs_seed.build_delta_L(REAL), dtype=jnp.float32)
    tot = hs.survival_totals(dj, lad, B, tau)
    ed = onp.arange(12.8, 15.9, 0.10)
    cen = 0.5 * (ed[:-1] + ed[1:])
    arms = ["bare"] + [f"s{s:g}" for s in SHARPS]
    res = {a: [] for a in arms}
    for L, p_l, d_l in hs.first_crossing_iter(dj, lad, B, tau, tot):
        if L.index not in lv:
            del p_l, d_l
            continue
        dxl = lad.dx_at(L.n_dec)
        logM_l = float(onp.log10(masses[L.index]))
        for a in arms:
            if a == "bare":
                p_use = p_l
            else:
                # exactly collapse_site_iter's production path: weight at the level's own grid
                p_use = p_l * hs.peak_weight(d_l, dxl, mode="hessian", sharp=float(a[1:]))
            p64 = p_use.astype(jnp.float64)
            w = onp.asarray(p64 if not L.n_dec else hs.prolong(p64, L.n_dec) / (8.0 ** L.n_dec)).ravel()
            r = stats(w, inhalo, lhost, ed, cen, logM_l)
            r["level"] = L.index
            r["logM_l"] = logM_l
            res[a].append(r)
            del p_use, p64, w
        log(f"  level {L.index:>2d}  " + "  ".join(
            f"{a}:{res[a][-1]['width']:.3f}/{res[a][-1]['offset']:+.3f}" for a in arms))
        del p_l, d_l
    del dj, tot

    # verification: the bare arm IS section 42.2
    ref = OUT / f"HS_P6B_LEVEL_MIXING_real{REAL}.json"
    if ref.exists():
        old = {r["level"]: r for r in json.load(open(ref))["rows"]}
        dw = max(abs(r["width"] - old[r["level"]]["width"]) for r in res["bare"] if r["level"] in old)
        do = max(abs(r["offset"] - old[r["level"]]["offset"]) for r in res["bare"] if r["level"] in old)
        log(f"\n[verify] bare arm vs sec 42.2: max |d width| {dw:.2e}, max |d offset| {do:.2e}")

    log(f"\n  level spacing = {spacing:.4f} dex")
    log(f"  {'arm':>6s} {'mean width':>11s} {'max width':>10s} {'width/spacing':>14s} "
        f"{'offset range':>16s} {'label range -> true range':>28s} {'weight kept':>12s}")
    summ = {}
    bare_tot = onp.array([r["w_total"] for r in res["bare"]])
    for a in arms:
        wd = onp.array([r["width"] for r in res[a]])
        of = onp.array([r["offset"] for r in res[a]])
        mu = onp.array([r["mean_logM"] for r in res[a]])
        lab = onp.array([r["logM_l"] for r in res[a]])
        kept = onp.array([r["w_total"] for r in res[a]]) / bare_tot
        compress = float((mu.max() - mu.min()) / (lab.max() - lab.min()))
        summ[a] = dict(mean_width=float(wd.mean()), max_width=float(wd.max()),
                       width_over_spacing=float(wd.mean() / spacing),
                       offset_min=float(of.min()), offset_max=float(of.max()),
                       compression=compress, weight_kept=kept.tolist())
        log(f"  {a:>6s} {wd.mean():>11.3f} {wd.max():>10.3f} {wd.mean()/spacing:>14.2f} "
            f"{of.min():>+7.3f}..{of.max():>+6.3f} {'':>4s}"
            f"{lab.max()-lab.min():.2f} -> {mu.max()-mu.min():.2f} dex ({compress:.2f}) "
            f"{kept.min():>6.3f}-{kept.max():.3f}")

    p = OUT / f"HS_P6C_MIXING_PEAKW_real{REAL}.json"
    json.dump(dict(rows=res, summary=summ, spacing_dex=spacing, sharps=SHARPS,
                   meta=dict(seed=REAL, wall_seconds=time.time() - t0)), open(p, "w"), indent=1)
    log(f"\n=== done in {time.time()-t0:.0f}s | wrote {p} ===")


if __name__ == "__main__":
    sys.exit(main())
