"""LAGRANGIAN_HALO_SURROGATE v3 -- can the centroid be fixed at all?

Two measurements in one pass, both aimed at the S1 failure that secs 4.2-4.5 localised to
`dq_l`'s DESTINATION (the step size and sign are right; the `(I+G)` transport is right; the
mean-shift simply walks to the wrong place).

**1. The mean-shift bandwidth scan -- the decisive one.** v3 sec 3.5 forms `c_l = [p_l]_l` with
the LEVEL's own kernel, so the bandwidth that defines the mass also sets what "local mode" means.
Nothing requires that. Scanning the bandwidth as a multiple of `sigma_l` asks the sharp question:

  * if the centre error falls MONOTONICALLY as `bw -> 0`, the scan is just interpolating towards
    "no correction at all" (`bw = 0` IS the RAW comparator), and the centroid machinery earns
    nothing at any bandwidth -- v3 sec 10's own removal condition, now established for the whole
    family rather than for one setting;
  * if there is an INTERIOR optimum below RAW's own error, the construction is sound and only
    the bandwidth was wrong.

Read the shape, not the best point: an optimum at the smallest bandwidth tested is the first case
wearing the second's clothes.

**2. The neighbour-blending test.** Sec 4.5's leading hypothesis is that the local maximum of
`[p_l]_l` at `sigma_l = 2.2-9.0` Mpc/h is a blend of several proto-haloes rather than this one.
That predicts V2's per-halo centre error should grow with LOCAL HALO DENSITY at fixed mass.
Measured here directly, as a correlation and as a binned table, since a prediction that specific
is worth confirming rather than leaving as the plausible story.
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
from scipy.spatial import cKDTree

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
from collapse_roc import build_fof_catalog, M_P
from hs_c1_s1 import build_delta_L, load_psi, halo_table, periodic_mean, per_halo_sum

RES = 512
BOX = hc.BOXSIZE
DX = BOX / RES
CORE_LEVELS = tuple(range(4, 14))
FDTYPE = jnp.float32
BW_LIST = tuple(float(v) for v in os.environ.get("HS_BW", "0.25,0.5,0.75,1.0,1.5").split(","))
R_NEIGH = float(os.environ.get("HS_RNEIGH", 5.0))     # Mpc/h, local-density aperture
MASS_BINS = [(1e13, 3e13), (3e13, 1e14), (1e14, 1e17)]
OUT = Path(__file__).resolve().parent.parent / "results"
RESULTS = {}


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== S1 bandwidth scan + neighbour-blending test (bw = {BW_LIST}) ===")
    log(f"    devices: {jax.devices()}")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    sigma_B = float(json.load(open(OUT / "HS_C1_S1_res512_model_exact.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_smt([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}

    delta_L = build_delta_L()
    psi = load_psi()
    group_id = build_fof_catalog()
    tbl = halo_table(group_id, 30)
    mem = tbl["members"]
    n_mem = mem.size
    mi, mj, mk = onp.unravel_index(mem, (RES, RES, RES))
    q_mem = onp.stack((mi, mj, mk), axis=-1) * DX
    ones = onp.ones(n_mem)
    psi_mem = psi.reshape(-1, 3)[mem]
    psi_true_mem = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy", mmap_mode="r").reshape(-1, 3)[
        mem].astype(onp.float64)
    x_fof = periodic_mean((q_mem + psi_true_mem) % BOX, ones, tbl["offsets"], BOX)
    log(f"[FoF] {tbl['n_halo']} haloes, {n_mem} members")

    dL = jnp.asarray(delta_L, dtype=FDTYPE)
    totals = hs.survival_totals(dL, ladder, B, tau)
    psi_iters = [hs.cascade_iter(jnp.asarray(psi[..., a], dtype=FDTYPE), ladder) for a in range(3)]
    acc = {bw: onp.zeros((n_mem, 3)) for bw in BW_LIST}
    acc["RAW"] = onp.zeros((n_mem, 3))
    acc["V1"] = onp.zeros((n_mem, 3))
    w_tot = onp.zeros(n_mem)

    for lv, p_l, _ in hs.first_crossing_iter(dL, ladder, B, tau, totals):
        psi_l = [next(it)[1] for it in psi_iters]
        if lv.index not in CORE_LEVELS:
            continue
        t = time.time()
        dxl = ladder.dx_at(lv.n_dec)
        f = 2 ** lv.n_dec
        gi, gj, gk = mi // f, mj // f, mk // f
        w = onp.asarray(p_l)[gi, gj, gk] / (8.0 ** lv.n_dec)
        for i in range(3):
            acc["V1"][:, i] += w * onp.asarray(psi_l[i])[gi, gj, gk]
        acc["RAW"] += w[:, None] * psi_mem
        for bw in BW_LIST:
            dq = []
            for ax in range(3):
                c_l, m_ax = hs._exact_first_moment_axis(p_l, bw * lv.sigma, dxl, ax)
                dq.append(jnp.where(c_l > 0, m_ax / jnp.where(c_l > 0, c_l + 1e-12, 1.0), 0.0))
                del c_l, m_ax
            for i in range(3):
                xi = psi_l[i] + dq[i] + sum(hs._central_diff(psi_l[i], dxl, j) * dq[j]
                                            for j in range(3))
                acc[bw][:, i] += w * onp.asarray(xi)[gi, gj, gk]
                del xi
            del dq
        w_tot += w
        log(f"  level {lv.index:>2d} (sigma={lv.sigma:5.3f}): {time.time()-t:.1f}s "
            f"for {len(BW_LIST)} bandwidths")

    safe = onp.where(w_tot > 0, w_tot, 1.0)
    w_h = per_halo_sum(w_tot, tbl["offsets"])
    good = w_h > 0

    def centre_err(name):
        x_mem = (q_mem + acc[name] / safe[:, None]) % BOX
        x_pred = periodic_mean(x_mem, w_tot, tbl["offsets"], BOX)
        return onp.sqrt((hc.wrap_pm_diff(x_pred - x_fof, BOX) ** 2).sum(1))

    err = {k: centre_err(k) for k in list(BW_LIST) + ["RAW", "V1"]}

    log(f"\n  S1.1 centre error, 3D rms [Mpc/h] -- does ANY bandwidth beat RAW?")
    hdr = "  mass bin              " + "".join(f"{f'bw={bw:g}':>10s}" for bw in BW_LIST) \
        + f"{'RAW':>10s}{'V1':>10s}"
    log(hdr)
    rows = []
    for lo, hi in MASS_BINS:
        sel = good & (tbl["mass"] >= lo) & (tbl["mass"] < hi)
        vals = {k: float(onp.sqrt((err[k][sel] ** 2).mean())) for k in err}
        rows.append(dict(m_lo=lo, m_hi=hi, n_halo=int(sel.sum()),
                         **{str(k): v for k, v in vals.items()}))
        log(f"  {lo:.0e}-{hi:.0e} ({int(sel.sum()):>6d})  "
            + "".join(f"{vals[bw]:10.3f}" for bw in BW_LIST)
            + f"{vals['RAW']:10.3f}{vals['V1']:10.3f}")
    best_beats = any(min(r[str(bw)] for bw in BW_LIST) < r["RAW"] for r in rows)
    monotone = all(rows[i][str(BW_LIST[0])] < rows[i][str(BW_LIST[-1])] for i in range(len(rows)))
    log(f"\n  any bandwidth beats RAW in any bin: {'YES' if best_beats else 'NO'}")
    log(f"  error falls monotonically towards bw -> 0 (i.e. towards no correction): "
        f"{'YES' if monotone else 'no'}")
    RESULTS["bandwidth_scan"] = dict(rows=rows, bw_list=list(BW_LIST),
                                     any_beats_raw=bool(best_beats))

    # ---------------- neighbour-blending test ----------------
    log(f"\n  neighbour-blending test: V2 (bw=1) centre error vs local halo density "
        f"(R = {R_NEIGH:g} Mpc/h)")
    com_all = periodic_mean((q_mem + psi_true_mem) % BOX, ones, tbl["offsets"], BOX)
    tree = cKDTree(com_all % BOX, boxsize=BOX)
    n_neigh = onp.array([len(v) for v in tree.query_ball_point(com_all % BOX, R_NEIGH)]) - 1
    e1 = err[1.0] if 1.0 in err else err[BW_LIST[-1]]
    blend = []
    for lo, hi in MASS_BINS:
        sel = good & (tbl["mass"] >= lo) & (tbl["mass"] < hi)
        nn, ee = n_neigh[sel], e1[sel]
        rho = float(onp.corrcoef(nn, ee)[0, 1]) if sel.sum() > 10 else onp.nan
        qs = onp.quantile(nn, [0.0, 0.5, 0.9, 1.0])
        tab = []
        for a_, b_ in ((qs[0], qs[1]), (qs[1], qs[2]), (qs[2], qs[3] + 1)):
            m = sel & (n_neigh >= a_) & (n_neigh <= b_)
            if m.sum() > 10:
                tab.append(dict(n_lo=float(a_), n_hi=float(b_), n_halo=int(m.sum()),
                                err=float(onp.sqrt((e1[m] ** 2).mean()))))
        blend.append(dict(m_lo=lo, m_hi=hi, corr=rho, bins=tab))
        log(f"  {lo:.0e}-{hi:.0e}: corr(n_neigh, err) = {rho:+.4f} | "
            + " | ".join(f"n={t['n_lo']:.0f}-{t['n_hi']:.0f}: {t['err']:.3f}" for t in tab))
    RESULTS["blending"] = dict(rows=blend, R_neigh=R_NEIGH)

    RESULTS["_meta"] = dict(res=RES, dx=DX, sigma_B=sigma_B, wall_seconds=time.time() - t0)
    path = OUT / "HS_S1_BANDWIDTH_SCAN_res512.json"
    with open(path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
