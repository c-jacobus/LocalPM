"""LAGRANGIAN_HALO_SURROGATE v3 -- does a PEAK condition fix the centroid?

AMENDMENT to v3 sec 3.5, opened by measurement (secs 4.2-4.5 of the results file): the mean-shift
correctly walks to the local maximum of `[p_l]_l`, and that maximum is a filament ridge rather
than the proto-halo. `p_l` is a THRESHOLD statistic, high wherever `delta_l > B_l`, which is a
connected ridge region; a proto-halo is a PEAK.

`halo_surrogate.peak_weight` supplies the missing condition from the three SYMMETRIC invariants
of the Hessian of `delta_l` (never eigenvalues), gated with the same probit the rest of the model
uses. Its analytic limit is checked first, on synthetic structures: at the centre of an isolated
peak / an infinite ridge / a sheet it returns `1.00 / 0.50 / 0.25` -- exactly one factor of a
half per degenerate curvature direction, which is what Sylvester's criterion predicts and what
makes it a ridge-vs-peak discriminant rather than a density one. (`mode="lap"`, using
`-lap(delta_l)` alone, returns `1.00 / 1.00 / 1.00`: no discrimination whatever, since the
Laplacian is positive at the centre of all three. Kept in the code as the control that shows the
full Hessian is doing the work.)

It is applied to the CENTROID ONLY -- the field the mean-shift walks on -- so `p_l` itself, the
deposit weight, and the S0.6 closure identity are untouched.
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
from collapse_roc import build_fof_catalog
from hs_c1_s1 import build_delta_L, load_psi, halo_table, periodic_mean, per_halo_sum

RES = 512
BOX = hc.BOXSIZE
DX = BOX / RES
CORE_LEVELS = tuple(range(4, 14))
FDTYPE = jnp.float32
MASS_BINS = [(1e13, 3e13), (3e13, 1e14), (1e14, 1e17)]
OUT = Path(__file__).resolve().parent.parent / "results"
RESULTS = {}

# (label, bandwidth multiple of sigma_l, peak mode or None, probit sharpness)
ARMS = [
    ("V2",              1.0, None,      1.0),
    ("V2+peak",         1.0, "hessian", 1.0),
    ("V2+peak(sh0.4)",  1.0, "hessian", 0.4),
    ("V2+peak,bw0.5",   0.5, "hessian", 1.0),
    ("V2+lap(control)", 1.0, "lap",     1.0),
]


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log("=== S1: does a peak condition fix the centroid? ===")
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
    psi_true = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy", mmap_mode="r").reshape(-1, 3)[
        mem].astype(onp.float64)
    x_fof = periodic_mean((q_mem + psi_true) % BOX, ones, tbl["offsets"], BOX)

    dL = jnp.asarray(delta_L, dtype=FDTYPE)
    totals = hs.survival_totals(dL, ladder, B, tau)
    psi_iters = [hs.cascade_iter(jnp.asarray(psi[..., a], dtype=FDTYPE), ladder) for a in range(3)]
    names = [a[0] for a in ARMS] + ["RAW", "V1"]
    acc = {k: onp.zeros((n_mem, 3)) for k in names}
    w_tot = onp.zeros(n_mem)
    pw_stats = {}

    for lv, p_l, d_l in hs.first_crossing_iter(dL, ladder, B, tau, totals):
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
        cache = {}
        for label, bw, mode, sharp in ARMS:
            if mode is None:
                src = p_l
            else:
                key = (mode, sharp)
                if key not in cache:
                    cache[key] = hs.peak_weight(d_l, dxl, mode=mode, sharp=sharp)
                src = p_l * cache[key]
            dq = []
            for ax in range(3):
                c_l, m_ax = hs._exact_first_moment_axis(src, bw * lv.sigma, dxl, ax)
                dq.append(jnp.where(c_l > 0, m_ax / jnp.where(c_l > 0, c_l + 1e-12, 1.0), 0.0))
                del c_l, m_ax
            for i in range(3):
                xi = psi_l[i] + dq[i] + sum(hs._central_diff(psi_l[i], dxl, j) * dq[j]
                                            for j in range(3))
                acc[label][:, i] += w * onp.asarray(xi)[gi, gj, gk]
                del xi
            del dq
        if cache:
            k0 = ("hessian", 1.0)
            if k0 in cache:
                pw = cache[k0]
                hot = onp.asarray(p_l) > 0.05
                pw_stats[lv.index] = dict(
                    mean_all=float(jnp.mean(pw)),
                    mean_where_p_high=float(onp.asarray(pw)[hot].mean()) if hot.any() else None)
        del cache
        w_tot += w
        log(f"  level {lv.index:>2d} (sigma={lv.sigma:5.3f}): {time.time()-t:.1f}s "
            f"for {len(ARMS)} arms")

    safe = onp.where(w_tot > 0, w_tot, 1.0)
    w_h = per_halo_sum(w_tot, tbl["offsets"])
    good = w_h > 0

    def centre_err(name):
        x_mem = (q_mem + acc[name] / safe[:, None]) % BOX
        x_pred = periodic_mean(x_mem, w_tot, tbl["offsets"], BOX)
        return onp.sqrt((hc.wrap_pm_diff(x_pred - x_fof, BOX) ** 2).sum(1))

    err = {k: centre_err(k) for k in names}
    log("\n  peak weight, mean over the box / mean where p_l > 0.05, per level:")
    for l in sorted(pw_stats):
        st = pw_stats[l]
        log(f"    level {l:>2d}: {st['mean_all']:.4f} / "
            f"{st['mean_where_p_high']:.4f}" if st["mean_where_p_high"] is not None else "")

    log("\n  S1.1 centre error, 3D rms [Mpc/h]")
    log("  mass bin              " + "".join(f"{n:>17s}" for n in names))
    rows = []
    for lo, hi in MASS_BINS:
        sel = good & (tbl["mass"] >= lo) & (tbl["mass"] < hi)
        vals = {k: float(onp.sqrt((err[k][sel] ** 2).mean())) for k in names}
        rows.append(dict(m_lo=lo, m_hi=hi, n_halo=int(sel.sum()), **vals))
        log(f"  {lo:.0e}-{hi:.0e} ({int(sel.sum()):>6d})  "
            + "".join(f"{vals[n]:17.3f}" for n in names))
    beats = {n: all(r[n] < r["RAW"] for r in rows) for n in names if n not in ("RAW", "V1")}
    log("\n  beats RAW in EVERY mass bin (v3 sec 10's own removal condition):")
    for n, v in beats.items():
        log(f"    {n:<18s} {'YES' if v else 'no'}")
    RESULTS["arms"] = dict(rows=rows, beats_raw=beats,
                           arms=[dict(label=a[0], bw=a[1], mode=a[2], sharp=a[3]) for a in ARMS],
                           peak_weight_stats={str(k): v for k, v in pw_stats.items()})
    RESULTS["_meta"] = dict(res=RES, dx=DX, sigma_B=sigma_B, wall_seconds=time.time() - t0)
    path = OUT / "HS_S1_PEAK_res512.json"
    with open(path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
