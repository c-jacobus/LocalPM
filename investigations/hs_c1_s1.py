"""LAGRANGIAN_HALO_SURROGATE.md v3 -- stage C1 (barrier scatter) and stage S1 (position accuracy,
DECIDING GATE 1 of 2).

C1 measures `sigma_B` from the data rather than tuning it (v3 sec 8): for every FoF halo with >=30
members, the Lagrangian centre of mass of its members, the level `l*` whose `M_l` is nearest the
halo mass, and `delta_l*` there. `sigma_B` is the pooled standard deviation.

S1 (v3 sec 10) is the test v1 lacked and it decides the k-reach claim. FoF membership is used as
TRUTH ONLY -- it never enters the model. Comparators, all scored by the same code on the same
halos: RAW (`q + Psi`), V1 (`q + Psi_l`, no centroid), V2 (`x_l` of sec 3.5). V2x2 (two mean-shift
iterations) is a listed VARIANT, not baseline (v3 sec 3.5 fixes the step gain at 1 and sec 12 opens
it only on an S3 trigger); a faithful second iteration needs the weight re-evaluated at the
shifted position, i.e. an interpolation, so it is deferred rather than approximated here.
ORACLE and PINOCCHIO are quoted literature/record numbers.

Run at the production HEFT configuration (`heft_common`: 512^3 in 1 Gpc/h, dx = 1.953125), which
is where the FoF catalog lives.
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

RES = int(os.environ.get("HS_RES", 512))
BOX = hc.BOXSIZE
DX = BOX / RES
N_MIN_C1 = int(os.environ.get("HS_NMIN", 30))
MOMENT = os.environ.get("HS_MOMENT", "exact")
VNORM = bool(int(os.environ.get("HS_VNORM", "0")))
PSI_SOURCE = os.environ.get("HS_PSI", "model")     # "model" (hyppm PM) | "floor" (Quijote's own)
# S1's FIELD arithmetic runs in float32 by default. The project's float64 convention is about
# GATES (S0/C2 are identities and stay float64); S1 is a position measurement whose own bound is
# 0.5 Mpc/h in a 1000 Mpc/h box, i.e. 5e-4 relative, against float32's 1e-7. At 512^3 a single
# float64 mesh field is 1.07 GiB and the per-level working set is ~30 GiB, which does not fit;
# `HS_DTYPE=64` runs the same code in float64 at a smaller RES for a direct check.
FDTYPE = jnp.float32 if os.environ.get("HS_DTYPE", "32") == "32" else jnp.float64
CORE_LEVELS = tuple(range(4, 14))
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
CACHE.mkdir(parents=True, exist_ok=True)
MODEL_POS = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/a2_cic_control_pos_respm768.npy")
MASS_BINS = [(1e13, 3e13), (3e13, 1e14), (1e14, 1e17)]

RESULTS = {}


def log(msg):
    print(msg, flush=True)


def build_delta_L():
    """`delta_L = -div(Psi_lin)` at z=0, the project's own convention and sign
    (`heft_h3_fit.build_delta_L`, whose sign was itself fixed by the measured Eulerian bias)."""
    gp = hc.load_gp_grid().astype(onp.float64)
    k1 = 2.0 * onp.pi * onp.fft.fftfreq(RES, d=DX)
    kx, ky, kz = k1.reshape(-1, 1, 1), k1.reshape(1, -1, 1), k1.reshape(1, 1, -1)
    fk = [onp.fft.fftn(gp[..., a]) for a in range(3)]
    div_k = 1j * kx * fk[0] + 1j * ky * fk[1] + 1j * kz * fk[2]
    return -onp.real(onp.fft.ifftn(div_k))


def load_psi():
    """The PM displacement `Psi`, Lagrangian-indexed, periodic-difference-wrapped.

    Built one component at a time: `q` at 512^3 in float64 is 3.2 GiB and is needed only to
    subtract a per-axis ramp, so materialising the full lattice is pure waste."""
    if PSI_SOURCE == "floor":
        return onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    pos = onp.load(MODEL_POS).astype(onp.float64).reshape(RES, RES, RES, 3)
    q1 = onp.arange(RES) * DX
    for a in range(3):
        shape = [1, 1, 1]
        shape[a] = RES
        pos[..., a] = onp.asarray(hc.wrap_pm_diff(pos[..., a] - q1.reshape(shape), BOX))
    return pos


def halo_table(group_id, n_min):
    """Per-halo: member count, mass, Lagrangian COM (periodic circular mean), Eulerian FoF centre
    (also a periodic circular mean, matching `heft_h3_fit.build_halo_com`'s convention), and the
    flat member indices, packed as a CSR-style (offsets, indices) pair."""
    n_groups = int(group_id.max()) + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    keep = counts >= n_min
    new_id = -onp.ones(n_groups, dtype=onp.int64)
    new_id[keep] = onp.arange(int(keep.sum()))
    gid = new_id[group_id]
    sel = gid >= 0
    idx_flat = onp.flatnonzero(sel)
    g = gid[sel]
    order = onp.argsort(g, kind="stable")
    idx_sorted = idx_flat[order]
    g_sorted = g[order]
    n_halo = int(keep.sum())
    offsets = onp.zeros(n_halo + 1, dtype=onp.int64)
    onp.cumsum(onp.bincount(g_sorted, minlength=n_halo), out=offsets[1:])
    return dict(n_halo=n_halo, counts=counts[keep], mass=counts[keep] * M_P,
                offsets=offsets, members=idx_sorted)


def periodic_mean(coords, weights, offsets, box):
    """Weighted circular mean per halo, via `add.reduceat` on the sorted member list."""
    theta = 2.0 * onp.pi * coords / box
    w = weights[:, None]
    c = onp.add.reduceat(w * onp.cos(theta), offsets[:-1], axis=0)
    s = onp.add.reduceat(w * onp.sin(theta), offsets[:-1], axis=0)
    ang = onp.arctan2(s, c)
    return (ang % (2.0 * onp.pi)) * box / (2.0 * onp.pi)


def per_halo_sum(values, offsets):
    return onp.add.reduceat(values, offsets[:-1], axis=0)


def main():
    t0 = time.time()
    log(f"=== v3 C1 + S1 (RES={RES}, BOX={BOX:.0f}, dx={DX:.6f}, moment={MOMENT}, "
        f"Psi={PSI_SOURCE}) ===")
    log(f"    devices: {jax.devices()}")

    meta = json.load(open(OUT / f"HS_S0_GATES_res128.json"))["_meta"]
    ladder = hs.build_ladder(DX, RES)
    masses = {int(k): v for k, v in meta["masses"].items()}
    S_unres = {int(k): v for k, v in meta["S_unres"].items()}
    log(f"[ladder] {len(ladder.levels)} levels, decimation after "
        f"{[lv.index for lv in ladder.levels if lv.decimate_after]}; masses/S_unres reused from "
        f"the C2 table (both are pure functions of the ladder and P_lin, not of RES)")

    delta_L = build_delta_L()
    log(f"[delta_L] std = {delta_L.std():.4f}, mean = {delta_L.mean():+.3e}")
    group_id = build_fof_catalog()
    tbl = halo_table(group_id, N_MIN_C1)
    log(f"[FoF] {tbl['n_halo']} halos with >= {N_MIN_C1} members "
        f"({tbl['members'].size} member particles, "
        f"{100*tbl['members'].size/RES**3:.2f}% of the box); "
        f"mass {tbl['mass'].min():.2e} - {tbl['mass'].max():.2e}")

    q1 = onp.arange(RES) * DX
    q_mem = onp.stack(onp.unravel_index(tbl["members"], (RES, RES, RES)), axis=-1) * DX
    ones = onp.ones(tbl["members"].size)
    q_com = periodic_mean(q_mem, ones, tbl["offsets"], BOX)

    # ---------------------------------------------------------------------------------------
    # C1 -- barrier scatter
    # ---------------------------------------------------------------------------------------
    log("\n--- C1: barrier scatter (sigma_B measured, never tuned) ---")
    l_list = sorted(masses)
    m_arr = onp.array([masses[l] for l in l_list])
    l_star = onp.array(l_list)[onp.argmin(
        onp.abs(onp.log(tbl["mass"])[:, None] - onp.log(m_arr)[None, :]), axis=1)]
    com_idx = onp.clip(onp.round(q_com / DX).astype(onp.int64), 0, RES - 1)
    delta_at_com = {}
    dj = jnp.asarray(delta_L)
    for lv, dl in hs.cascade_iter(dj, ladder):
        if lv.index not in set(l_star.tolist()):
            continue
        f = 2 ** lv.n_dec
        ci = com_idx // f
        delta_at_com[lv.index] = onp.asarray(dl)[ci[:, 0], ci[:, 1], ci[:, 2]]
    d_star = onp.array([delta_at_com[l][i] for i, l in enumerate(l_star)])
    c1_rows = []
    pooled_num, pooled_den = 0.0, 0
    for lo, hi in MASS_BINS:
        sel = (tbl["mass"] >= lo) & (tbl["mass"] < hi)
        if sel.sum() < 2:
            continue
        v = d_star[sel]
        S_here = float(onp.mean([S_unres[int(l)] for l in l_star[sel]]))
        c1_rows.append(dict(m_lo=lo, m_hi=hi, n_halo=int(sel.sum()), mean_delta=float(v.mean()),
                            std_delta=float(v.std(ddof=1)),
                            mean_over_delta_c=float(v.mean() / hs.DELTA_C),
                            mean_S_unres=S_here, B_SC=hs.DELTA_C))
        pooled_num += (sel.sum() - 1) * v.var(ddof=1)
        pooled_den += sel.sum() - 1
    sigma_B = float(onp.sqrt(pooled_num / pooled_den))
    ok_c1 = 0.15 <= sigma_B <= 0.6
    log(f"  mass bin            n_halo   mean(delta_l*)  std   mean/delta_c")
    for r in c1_rows:
        log(f"  {r['m_lo']:.0e} - {r['m_hi']:.0e}   {r['n_halo']:>7d}   {r['mean_delta']:+.4f}   "
            f"{r['std_delta']:.4f}   {r['mean_over_delta_c']:.4f}")
    log(f"  POOLED sigma_B = {sigma_B:.4f}  ({sigma_B/hs.DELTA_C:.4f} in units of delta_c)"
        f"  [sanity range 0.15-0.6]  {'PASS' if ok_c1 else '**FAIL**'}")
    RESULTS["C1"] = dict(sigma_B=sigma_B, sigma_B_over_delta_c=sigma_B / hs.DELTA_C,
                         rows=c1_rows, passed=bool(ok_c1), n_min=N_MIN_C1)

    # ---------------------------------------------------------------------------------------
    # S1 -- position accuracy
    # ---------------------------------------------------------------------------------------
    log(f"\n--- S1: position accuracy, core levels {CORE_LEVELS[0]}-{CORE_LEVELS[-1]}, "
        f"SMT barrier, sigma_B = {sigma_B:.4f} ---")
    # `S_l` comes from the C2 table -- a pure function of the ladder and P_lin, not of RES
    c2 = json.load(open(OUT / "HS_S0_GATES_res128.json"))["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}

    psi = load_psi()
    log(f"[Psi] source={PSI_SOURCE}, rms = {onp.sqrt((psi**2).sum(-1).mean()):.4f} Mpc/h")
    psi_mem = psi.reshape(-1, 3)[tbl["members"]]
    # `x_FoF` is the halo's OWN centre in the simulation that defined it -- Quijote's real z=0
    # positions -- NOT the model's own advection of the same member set. Building it from the
    # model `Psi` makes RAW differ from the reference only by the `p` weighting, so RAW scores
    # near zero by construction and the whole comparator ladder is meaningless. Kept alongside as
    # `x_fof_model` purely to report how large that weighting effect is on its own.
    psi_true_mem = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy", mmap_mode="r").reshape(-1, 3)[
        tbl["members"]].astype(onp.float64)
    x_fof = periodic_mean((q_mem + psi_true_mem) % BOX, ones, tbl["offsets"], BOX)
    x_fof_model = periodic_mean((q_mem + psi_mem) % BOX, ones, tbl["offsets"], BOX)
    d_ref = hc.wrap_pm_diff(x_fof_model - x_fof, BOX)
    log(f"[reference] |model-advected halo centre - true FoF centre| 3D rms = "
        f"{onp.sqrt((d_ref**2).sum(1).mean()):.4f} Mpc/h  "
        f"(this is the PM displacement error the comparators inherit, and it is the floor RAW "
        f"cannot beat)")

    dL_j = jnp.asarray(delta_L, dtype=FDTYPE)
    totals = hs.survival_totals(dL_j, ladder, B, tau)
    psi_iters = [hs.cascade_iter(jnp.asarray(psi[..., a], dtype=FDTYPE), ladder)
                 for a in range(3)]
    mem = tbl["members"]
    n_mem = mem.size
    # V2_noG isolates the `(I + G_l)` transport: same `dq_l`, deposited WITHOUT the Jacobian
    # factor. At a collapsing region `dPsi/dq` is strongly compressive, so `I + G` can shrink the
    # correction or flip its sign (v3 App. A.3 quotes ~0.44 I for LINEAR theory at collapse; the
    # full PM displacement is not bounded by that). This separates "the transport is wrong" from
    # "the centroid it is transporting is wrong".
    # LAG strips the advection out entirely: the p-weighted mean of `q_i + dq_l(q_i)` against the
    # halo's own LAGRANGIAN centre of mass. If the mean-shift finds the right Lagrangian centre,
    # the S1 failure is in the advection/transport; if it does not, the failure is in `p_l`/`c_l`
    # itself and no amount of better transport can fix it. With `(I+G)` already exonerated by
    # V2_noG, this is the test that localises what is left.
    acc = {k: onp.zeros((n_mem, 3)) for k in ("RAW", "V1", "V2", "V2_noG")}
    acc_lag = onp.zeros((n_mem, 3))
    w_tot = onp.zeros(n_mem)
    w_by_level = {}
    q_mem_j = q_mem
    mi, mj, mk = onp.unravel_index(mem, (RES, RES, RES))

    for lv, p_l, _ in hs.first_crossing_iter(dL_j, ladder, B, tau, totals):
        psi_l = [next(it)[1] for it in psi_iters]        # never stacked: that is a 4th mesh copy
        if lv.index not in CORE_LEVELS:
            continue
        tl = time.time()
        dxl = ladder.dx_at(lv.n_dec)
        f = 2 ** lv.n_dec
        gi, gj, gk = mi // f, mj // f, mk // f
        # `dq` one AXIS at a time: the exact first moment carries one extra field per axis, and
        # holding all three plus `c` plus the psi cascades is what exhausted the device.
        dq = []
        c_keep = None
        for ax in range(3):
            c_l, m_ax = hs._exact_first_moment_axis(p_l, lv.sigma, dxl, ax) \
                if MOMENT == "exact" else (None, None)
            if MOMENT == "exact":
                dq.append(jnp.where(c_l > 0, m_ax / jnp.where(c_l > 0, c_l + 1e-12, 1.0), 0.0))
                c_keep = c_l
                del c_l, m_ax
            else:
                c_l = hs.smooth_to_sigma(p_l, lv.sigma, dxl)
                g = hs._central_diff(c_l, dxl, ax)
                dq.append(jnp.where(c_l > 0, lv.sigma ** 2 * g
                                    / jnp.where(c_l > 0, c_l + 1e-12, 1.0), 0.0))
                c_keep = c_l
                del c_l, g
        # V-norm (v3 sec 12) reweights the DEPOSIT/label weight by the level's own core count;
        # `c_l` is already formed by the mean-shift, so it costs nothing extra.
        p_use = hs.vnorm_weight(p_l, c_keep, lv.sigma, dxl) if VNORM else p_l
        w = onp.asarray(p_use)[gi, gj, gk] / (8.0 ** lv.n_dec)
        for i in range(3):
            xi = psi_l[i] + dq[i] + sum(hs._central_diff(psi_l[i], dxl, j) * dq[j]
                                        for j in range(3))
            acc["V2"][:, i] += w * onp.asarray(xi)[gi, gj, gk]
            acc["V2_noG"][:, i] += w * onp.asarray(psi_l[i] + dq[i])[gi, gj, gk]
            acc["V1"][:, i] += w * onp.asarray(psi_l[i])[gi, gj, gk]
            acc_lag[:, i] += w * onp.asarray(dq[i])[gi, gj, gk]
            del xi
        del dq
        acc["RAW"] += w[:, None] * psi_mem
        w_tot += w
        w_by_level[lv.index] = float(w.sum())
        log(f"  level {lv.index:>2d} (sigma={lv.sigma:5.3f}, M={masses[lv.index]:.2e}): "
            f"sum w over members = {w.sum():.4e}, {time.time()-tl:.1f}s")

    safe_w = onp.where(w_tot > 0, w_tot, 1.0)
    log(f"[S1.3] labelled fraction sum_i w_i / N_members = {w_tot.sum()/n_mem:.4f}")

    s1_rows = []
    for name in ("RAW", "V1", "V2", "V2_noG"):
        # each member's own predicted Eulerian position, weight-averaged over levels
        x_mem = (q_mem_j + acc[name] / safe_w[:, None]) % BOX
        w_h = per_halo_sum(w_tot, tbl["offsets"])
        good = w_h > 0
        x_pred = periodic_mean(x_mem, w_tot, tbl["offsets"], BOX)
        d = hc.wrap_pm_diff(x_pred - x_fof, BOX)
        # member scatter about the halo's own weighted mean
        rep = onp.repeat(onp.arange(tbl["n_halo"]), onp.diff(tbl["offsets"]))
        dm = hc.wrap_pm_diff(x_mem - x_pred[rep], BOX)
        scat2 = per_halo_sum(w_tot[:, None] * dm ** 2, tbl["offsets"]).sum(1) / onp.where(
            w_h > 0, w_h, 1.0)
        for lo, hi in MASS_BINS:
            sel = good & (tbl["mass"] >= lo) & (tbl["mass"] < hi)
            if sel.sum() < 2:
                continue
            centre = float(onp.sqrt((d[sel] ** 2).sum(1).mean()))
            scatter = float(onp.sqrt(scat2[sel].mean()))
            s1_rows.append(dict(variant=name, m_lo=lo, m_hi=hi, n_halo=int(sel.sum()),
                                centre_err=centre, member_scatter=scatter))

    log("\n  S1.1 centre error / S1.2 member scatter, 3D rms [Mpc/h]")
    log(f"  {'mass bin':<20s} " + "".join(f"{v:>18s}" for v in ("RAW", "V1", "V2", "V2_noG")))
    gates = {(1e13, 3e13): (0.5, 0.8), (3e13, 1e14): (0.5, 1.0), (1e14, 1e17): (0.5, 1.5)}
    ok_s1 = True
    for lo, hi in MASS_BINS:
        cells = []
        for name in ("RAW", "V1", "V2", "V2_noG"):
            r = [x for x in s1_rows if x["variant"] == name and x["m_lo"] == lo]
            cells.append(f"{r[0]['centre_err']:7.3f}/{r[0]['member_scatter']:7.3f}" if r
                         else "        n/a       ")
        log(f"  {lo:.0e}-{hi:.0e} ({[x for x in s1_rows if x['m_lo']==lo][0]['n_halo']:>6d})  "
            + "".join(f"{c:>18s}" for c in cells))
        r2 = [x for x in s1_rows if x["variant"] == "V2" and x["m_lo"] == lo]
        if r2:
            gc, gs = gates[(lo, hi)]
            beats = all(r2[0]["centre_err"] <= [x for x in s1_rows
                                                if x["variant"] == v and x["m_lo"] == lo][0]["centre_err"]
                        for v in ("RAW", "V1"))
            ok_s1 = ok_s1 and r2[0]["centre_err"] <= gc and r2[0]["member_scatter"] <= gs and beats
    # LAG: Lagrangian-only centroid against the halo's own Lagrangian COM
    q_lag = (q_mem + acc_lag / safe_w[:, None]) % BOX
    x_lag = periodic_mean(q_lag, w_tot, tbl["offsets"], BOX)
    q_raw = periodic_mean(q_mem, w_tot, tbl["offsets"], BOX)
    lag_rows = []
    log("\n  Lagrangian-only check: p-weighted centroid vs the halo's own Lagrangian COM [Mpc/h]")
    for lo, hi in MASS_BINS:
        selm = (tbl["mass"] >= lo) & (tbl["mass"] < hi)
        d_lag = hc.wrap_pm_diff(x_lag[selm] - q_com[selm], BOX)
        d_raw = hc.wrap_pm_diff(q_raw[selm] - q_com[selm], BOX)
        e_lag = float(onp.sqrt((d_lag ** 2).sum(1).mean()))
        e_raw = float(onp.sqrt((d_raw ** 2).sum(1).mean()))
        lag_rows.append(dict(m_lo=lo, m_hi=hi, lag_err=e_lag, noshift_err=e_raw))
        log(f"    {lo:.0e}-{hi:.0e}:  q + dq  {e_lag:7.3f}   vs  q alone (no shift)  "
            f"{e_raw:7.3f}   -> mean-shift {'HELPS' if e_lag < e_raw else 'HURTS'} "
            f"({e_raw/max(e_lag,1e-9):.2f}x)")
    RESULTS["S1_lagrangian"] = lag_rows
    log(f"\n  GATE S1 (V2: centre <= 0.5 everywhere, scatter <= 0.8/1.0/1.5, and V2 beats RAW and "
        f"V1 in every bin): {'PASS' if ok_s1 else '**FAIL**'}")
    log(f"  reference: ORACLE (catalog COM collapse) 0.164 Mpc/h; PINOCCHIO 1-2 Mpc/h (quoted)")

    RESULTS["S1"] = dict(rows=s1_rows, labelled_fraction=float(w_tot.sum() / n_mem),
                         weight_by_level=w_by_level, passed=bool(ok_s1), moment=MOMENT,
                         psi_source=PSI_SOURCE, core_levels=list(CORE_LEVELS))
    RESULTS["_meta"] = dict(res=RES, boxsize=BOX, dx=DX, n_min=N_MIN_C1, sigma_B=sigma_B,
                            n_halo=tbl["n_halo"], n_members=int(n_mem),
                            wall_seconds=time.time() - t0)
    path = OUT / f"HS_C1_S1_res{RES}_{PSI_SOURCE}_{MOMENT}{'_vnorm' if VNORM else ''}.json"
    with open(path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    log(f"\n=== C1 {'PASS' if ok_c1 else 'FAIL'} | S1 {'PASS' if ok_s1 else 'FAIL'} | "
        f"{time.time()-t0:.1f}s | wrote {path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
