"""Why the completeness correction does not fix the mass-split HOD fit: level MIXING.

Push 6 divided the measured per-level completeness out of the coefficients and the mass-split HOD
fit barely moved (`log M_min` offset `+0.179 -> +0.132` dex; `log M_1`, `alpha`, `kappa` still
pinned; `J(truth)/J(fit)` `1.2595 -> 1.2546`). The reason is the caveat attached to the correction
when it was proposed: dividing an abundance rescales an operator's AMPLITUDE and does not change
WHICH SITES received weight.

So the question is how cleanly a level's weight maps onto haloes of that level's own mass. This
measures it directly: for each level, histogram the TRUE host halo mass of every Lagrangian cell,
weighted by that cell's own `p_l`. The result is the mixing matrix `P(log M_true | level)`, and
its width against the ladder's own level spacing says whether levels are separable at all.

The ladder's spacing is `sigma_{l+1}/sigma_l = 1.6^(1/3)` in smoothing, which is `0.214` dex in
mass. Section 27's D2 measured the per-object mass scatter at proto-halo centres as `0.118-0.168`
dex. If the mixing width is comparable to the spacing, adjacent levels overlap substantially and
no per-level rescale can unmix them.

Env: HS_REAL (default 2), HS_BARRIER (default sc).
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
from collapse_roc import M_P

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
DX = BOX / RES
REAL = int(os.environ.get("HS_REAL", 2))
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== Push 6b: level mixing, P(log M_true | level) (seed {REAL}) ===\n")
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

    spacing = onp.log10(masses[5]/masses[4])
    log(f"[ladder] level spacing = {spacing:.4f} dex in mass")

    # true host mass per Lagrangian cell (0 where the cell is not in a halo >= 30 particles)
    gid = hs_seed.load_fof(REAL)
    tbl = halo_table(gid, 30)
    host = onp.zeros(RES**3, dtype=onp.float32)
    host[tbl["members"]] = onp.repeat(tbl["mass"], onp.diff(tbl["offsets"])).astype(onp.float32)
    inhalo = host > 0
    log(f"[truth] {inhalo.sum()/inhalo.size:.1%} of cells are in a halo >= 30 particles")
    lhost = onp.where(inhalo, onp.log10(onp.maximum(host, 1.0)), 0.0)
    del gid, host

    dj = jnp.asarray(hs_seed.build_delta_L(REAL), dtype=jnp.float32)
    tot = hs.survival_totals(dj, lad, B, tau)
    ed = onp.arange(12.8, 15.9, 0.10)
    cen = 0.5*(ed[:-1]+ed[1:])
    rows = []
    log(f"\n  {'l':>3s} {'log M_l':>8s} {'w in halos':>11s} {'<log M>':>9s} {'offset':>8s} "
        f"{'rms width':>10s} {'width/spacing':>14s}")
    M_mix = {}
    for L, p_l, _ in hs.first_crossing_iter(dj, lad, B, tau, tot):
        if L.index not in lv:
            del p_l
            continue
        w = onp.asarray(p_l if not L.n_dec else hs.prolong(p_l, L.n_dec)/(8.0**L.n_dec)).ravel()
        wi = w[inhalo]; li = lhost[inhalo]
        h, _ = onp.histogram(li, bins=ed, weights=wi)
        frac = float(wi.sum()/w.sum())
        mu = float((h*cen).sum()/max(h.sum(), 1e-30))
        sd = float(onp.sqrt((h*(cen-mu)**2).sum()/max(h.sum(), 1e-30)))
        M_mix[L.index] = (h/max(h.sum(), 1e-30)).tolist()
        rows.append(dict(level=L.index, logM_l=float(onp.log10(masses[L.index])),
                         w_in_halos=frac, mean_logM=mu, offset=mu-onp.log10(masses[L.index]),
                         width=sd, width_over_spacing=sd/spacing))
        log(f"  {L.index:>3d} {onp.log10(masses[L.index]):>8.3f} {frac:>11.3f} {mu:>9.3f} "
            f"{mu-onp.log10(masses[L.index]):>+8.3f} {sd:>10.3f} {sd/spacing:>14.2f}")
        del p_l, w, wi, li
    del dj, tot

    wid = onp.array([r["width"] for r in rows])
    off = onp.array([r["offset"] for r in rows])
    log(f"\n  mixing width {wid.min():.3f} - {wid.max():.3f} dex against a level spacing of "
        f"{spacing:.3f} dex")
    log(f"  i.e. each level's weight is spread over {wid.mean()/spacing:.1f} levels on average")
    log(f"  mean-mass offset from the level's own label: {off.min():+.3f} to {off.max():+.3f} dex")
    frac_in = onp.array([r["w_in_halos"] for r in rows])
    log(f"  fraction of each level's weight landing in ANY resolved halo: "
        f"{frac_in.min():.3f} - {frac_in.max():.3f}")
    verdict = ("levels are STRONGLY MIXED -- a per-level rescale cannot unmix them, which is why "
               "the completeness correction did not move the HOD fit"
               if wid.mean() > 0.7*spacing else
               "levels are reasonably separated; mixing is not the explanation")
    log(f"\n  VERDICT: {verdict}")

    json.dump(dict(rows=rows, spacing_dex=float(spacing), mixing_matrix=M_mix,
                   bin_centres=cen.tolist(), verdict=verdict,
                   meta=dict(seed=REAL, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_P6B_LEVEL_MIXING_real{REAL}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
