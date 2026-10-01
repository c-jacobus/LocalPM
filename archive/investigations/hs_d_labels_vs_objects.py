"""Experiment D -- do the mass labels correspond to real objects?

A soft-labelled field can have the right abundance and the wrong haloes, and nothing measured so
far separates those. This decides whether "add a velocity dispersion per mass" (section 20) rests
on anything.

Three measurements, ordered so the decisive one does not depend on the fragile one:

  D3 (the H&P test, and the one that matters) -- the expected label
     `<log10 M>(q) = sum_l p_l log10 M_l / sum_l p_l` evaluated per FoF MEMBER PARTICLE, and
     again at each halo's own proto-halo CENTRE (its Lagrangian COM), both against the true host
     mass. Large per-particle scatter with much smaller scatter at centres is the expected and
     healthy answer. If the centre-only scatter is NOT much better, the labels are not tracking
     objects.
  D2 -- the same centre measurement read as a halo-by-halo mass scatter, `log10 M_pred` against
     `log10 M_FoF`, in dex. PINOCCHIO's published comparison is 20-40% in mass, i.e. ~0.08-0.15
     dex; the gate here is <= 0.3 dex.
  D1 -- completeness and purity per mass bin, against a catalogue built by an explicitly
     NON-DIFFERENTIABLE peak-find, at matching radii 1 and 2 Mpc/h.

**The catalogue in D1 is a DIAGNOSTIC ONLY.** It is built by a discrete peak-find, it is not
importable into the forward model, and nothing in it touches a gradient path. It exists to answer
"do the labels track objects", not to be used. The forward model's velocity-dispersion
construction (section 20) is analytic and needs no object identification -- that is the whole
point of measuring this rather than building a catalogue into the model.

Env: HS_REAL (default 2), HS_NMIN (default 30), HS_D1 (1 to run the catalogue arm, default 1).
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
from scipy import ndimage
from scipy.spatial import cKDTree

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import hs_seed
from hs_c1_s1 import halo_table, periodic_mean

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
DX = BOX / RES
N_MIN = int(os.environ.get("HS_NMIN", 30))
CORE = tuple(range(4, 14))
REAL = hs_seed.get_real()
SEEDTAG = hs_seed.seed_tag(REAL)
FDTYPE = jnp.float64          # float64: this is a gate
DO_D1 = bool(int(os.environ.get("HS_D1", "1")))
# Catalogue mesh. It must be FINE ENOUGH that the peak positions can be resolved to better than
# the matching radius: a peak pinned to a cell centre carries a quantization error of up to half
# the cell diagonal, and at RES_CAT=256 (dx=3.91) that is 3.39 Mpc/h -- larger than BOTH matching
# radii, which makes a match geometrically impossible and drives completeness to ~0 for reasons
# that have nothing to do with the model. At RES_CAT=512 it is 1.69 Mpc/h, still too coarse for
# the 1 Mpc/h radius on its own, so peak positions are refined to a weight-weighted centroid of
# the 3x3x3 neighbourhood below.
RES_CAT = 512
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== Experiment D: labels vs objects (seed={SEEDTAG}, float64) ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    sigma_B = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_un[l])) for l in S_l}

    delta_L = hs_seed.build_delta_L(REAL)
    psi = hs_seed.load_psi(REAL)
    tbl = halo_table(hs_seed.load_fof(REAL), N_MIN)
    mem, off = tbl["members"], tbl["offsets"]
    n_h = tbl["n_halo"]
    log(f"[FoF] {n_h} halos >= {N_MIN} members, {mem.size} member particles")

    q_mem = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
    q_com = periodic_mean(q_mem, onp.ones(mem.size), off, BOX)
    com_idx = onp.clip(onp.round(q_com / DX).astype(onp.int64), 0, RES - 1)
    mem_ijk = onp.unravel_index(mem, (RES, RES, RES))

    # accumulate  sum_l p_l  and  sum_l p_l log10 M_l  at member particles and at COMs
    num_m = onp.zeros(mem.size); den_m = onp.zeros(mem.size)
    num_c = onp.zeros(n_h); den_c = onp.zeros(n_h)
    wsum = None
    msum = None
    dj = jnp.asarray(delta_L, dtype=FDTYPE)
    totals = hs.survival_totals(dj, ladder, B, tau)
    for lv, p_l, d_l in hs.first_crossing_iter(dj, ladder, B, tau, totals):
        if lv.index not in CORE:
            continue
        w = p_l * hs.peak_weight(d_l, ladder.dx_at(lv.n_dec), mode="hessian")
        wf = w if not lv.n_dec else hs.prolong(w, lv.n_dec) / (8.0 ** lv.n_dec)
        wn = onp.asarray(wf)
        lm = onp.log10(masses[lv.index])
        num_m += wn[mem_ijk] * lm; den_m += wn[mem_ijk]
        num_c += wn[com_idx[:, 0], com_idx[:, 1], com_idx[:, 2]] * lm
        den_c += wn[com_idx[:, 0], com_idx[:, 1], com_idx[:, 2]]
        wsum = wn if wsum is None else wsum + wn
        msum = wn * masses[lv.index] if msum is None else msum + wn * masses[lv.index]
        del w, wf, wn
    log(f"[labels] accumulated over levels {CORE[0]}-{CORE[-1]}")

    logM_true_h = onp.log10(tbl["mass"])
    logM_true_m = onp.repeat(logM_true_h, onp.diff(off))
    ok_m = den_m > 1e-12
    ok_c = den_c > 1e-12
    pred_m = onp.where(ok_m, num_m / onp.where(ok_m, den_m, 1), onp.nan)
    pred_c = onp.where(ok_c, num_c / onp.where(ok_c, den_c, 1), onp.nan)
    log(f"[coverage] member particles with weight: {ok_m.mean():.3f}; "
        f"halo centres with weight: {ok_c.mean():.3f}")

    BINS = [(1e13, 3e13), (3e13, 1e14), (1e14, 3e14), (3e14, 1e17)]
    log(f"\n--- D3 / D2: expected label vs true host mass (dex) ---")
    log(f"{'mass bin':>22s} {'n_part':>9s} {'per-particle':>21s} {'n_halo':>7s} "
        f"{'at proto-halo centre':>22s}")
    log(f"{'':>22s} {'':>9s} {'bias':>10s} {'scatter':>10s} {'':>7s} {'bias':>10s} {'scatter':>10s}")
    rows = []
    for lo, hi in BINS:
        sm = ok_m & (logM_true_m >= onp.log10(lo)) & (logM_true_m < onp.log10(hi))
        sc = ok_c & (logM_true_h >= onp.log10(lo)) & (logM_true_h < onp.log10(hi))
        if sm.sum() < 50 or sc.sum() < 20:
            continue
        dm = pred_m[sm] - logM_true_m[sm]
        dc = pred_c[sc] - logM_true_h[sc]
        rows.append(dict(m_lo=lo, m_hi=hi, n_part=int(sm.sum()), n_halo=int(sc.sum()),
                         bias_part=float(dm.mean()), scatter_part=float(dm.std(ddof=1)),
                         bias_cen=float(dc.mean()), scatter_cen=float(dc.std(ddof=1))))
        log(f"{lo:>10.1e}-{hi:<10.1e} {sm.sum():>9d} {dm.mean():>+10.4f} {dm.std(ddof=1):>10.4f} "
            f"{sc.sum():>7d} {dc.mean():>+10.4f} {dc.std(ddof=1):>10.4f}")
    sp = onp.array([r["scatter_part"] for r in rows])
    sc_ = onp.array([r["scatter_cen"] for r in rows])
    log(f"\n  per-particle scatter {sp.min():.3f}-{sp.max():.3f} dex | "
        f"at centres {sc_.min():.3f}-{sc_.max():.3f} dex | "
        f"improvement factor {onp.mean(sp/sc_):.2f}x")
    d2_pass = bool(sc_.max() <= 0.30)
    log(f"  GATE D2 (centre scatter <= 0.30 dex): {'PASS' if d2_pass else 'FAIL'} "
        f"(worst {sc_.max():.3f})")

    res = dict(D3_rows=rows, d2_pass=d2_pass, worst_centre_scatter=float(sc_.max()),
               improvement=float(onp.mean(sp / sc_)))

    # ---- D1: a diagnostic, explicitly non-differentiable catalogue ----
    if DO_D1:
        log(f"\n--- D1: completeness / purity against a peak-find catalogue (diagnostic) ---")
        from hs_s2_headtohead import deposit
        q1 = onp.arange(RES) * DX
        pos = onp.empty((RES, RES, RES, 3))
        for i in range(3):
            sh = [1, 1, 1]; sh[i] = RES
            pos[..., i] = (q1.reshape(sh) + psi[..., i]) % BOX
        # The field to peak-find on is sum_l p_l w_peak, whose sum over a halo's own Lagrangian
        # cells times m_p IS a mass -- NOT sum_l p_l M_l, which has units of (mass x mass / m_p)
        # and cannot be binned against a halo mass at all.
        wfield = onp.asarray(deposit(pos.reshape(-1, 3), wsum.reshape(-1), res=RES_CAT))
        del pos
        mx = ndimage.maximum_filter(wfield, size=3, mode="wrap")
        peaks = (wfield == mx) & (wfield > onp.percentile(wfield[wfield > 0], 50.0))
        pi_, pj, pk = onp.nonzero(peaks)
        dxc = BOX / RES_CAT
        # sub-cell position: weight-weighted centroid of the 3x3x3 neighbourhood, so the position
        # is not pinned to a cell centre (see the RES_CAT comment)
        off3 = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
        wtot = onp.zeros(pi_.size)
        cen = onp.zeros((pi_.size, 3))
        for (a, b, c) in off3:
            w = wfield[(pi_ + a) % RES_CAT, (pj + b) % RES_CAT, (pk + c) % RES_CAT]
            wtot += w
            cen += w[:, None] * onp.array([a, b, c])[None, :]
        pxyz = (onp.stack([pi_, pj, pk], axis=-1) + cen / onp.maximum(wtot, 1e-30)[:, None] + 0.5)
        pxyz = (pxyz * dxc) % BOX
        pm = wtot * hc.M_P if hasattr(hc, "M_P") else wtot * 6.5619e11   # m_p x collapsed cells
        log(f"  {pm.size} peaks on a {RES_CAT}^3 mesh (dx={dxc:.2f} Mpc/h), "
            f"sub-cell centroided; M_pred {onp.percentile(pm,50):.2e} median")

        # the true halo Eulerian centres to match against
        x_mem = (q_mem + psi.reshape(-1, 3)[mem]) % BOX
        x_com = periodic_mean(x_mem, onp.ones(mem.size), off, BOX)
        del x_mem
        tree = cKDTree(pxyz, boxsize=BOX)
        for rad in (1.0, 2.0):
            log(f"\n  matching radius {rad} Mpc/h")
            log(f"{'mass bin':>22s} {'n_true':>8s} {'completeness':>13s} {'n_pred':>8s} "
                f"{'purity':>8s}")
            crows = []
            for lo, hi in BINS:
                st = (tbl["mass"] >= lo) & (tbl["mass"] < hi)
                if st.sum() < 20:
                    continue
                d, _ = tree.query(x_com[st], k=1, distance_upper_bound=rad)
                comp = float(onp.mean(onp.isfinite(d)))
                sp_ = (pm >= lo) & (pm < hi)
                if sp_.sum() > 0:
                    t2 = cKDTree(x_com, boxsize=BOX)
                    d2, _ = t2.query(pxyz[sp_], k=1, distance_upper_bound=rad)
                    pur = float(onp.mean(onp.isfinite(d2)))
                else:
                    pur = float("nan")
                crows.append(dict(m_lo=lo, m_hi=hi, n_true=int(st.sum()),
                                  completeness=comp, n_pred=int(sp_.sum()), purity=pur))
                log(f"{lo:>10.1e}-{hi:<10.1e} {st.sum():>8d} {comp:>13.3f} {sp_.sum():>8d} "
                    f"{pur:>8.3f}")
            res[f"D1_r{rad:g}"] = crows
            big = [c for c in crows if c["m_lo"] >= 3e13]
            if big:
                cmin = min(c["completeness"] for c in big)
                log(f"  GATE D1 (completeness >= 0.70 above 3e13): "
                    f"{'PASS' if cmin >= 0.70 else 'FAIL'} (worst {cmin:.3f})")
                res[f"D1_r{rad:g}_pass"] = bool(cmin >= 0.70)

    res["meta"] = dict(seed=SEEDTAG, n_min=N_MIN, res_cat=RES_CAT,
                       wall_seconds=time.time() - t0)
    json.dump(res, open(OUT / f"HS_D_LABELS_{SEEDTAG}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
