"""Per-halo density profiles and velocity distributions vs Quijote HR (2026-11-22, user: "Test the per-halo velocity distributions and
particle density profiles, for massive halos and on average"; P3M_HALO_CORRECTION_DESIGN.md sec 15).

Inputs: lattice-indexed (n, n, n, 6) crops of the SAME Lagrangian particles (the [0, 512)^3 lattice crop of HR sim 0 = the QH_SUB=0:2
[0, 500)^3 Mpc/h origin cube): the truth (halo_truth_extract.py: x, v km/s) and each model arm (quijote_hr_matched_forward.py
QH_SAVE_STATE: x, pi in BullFrog's D-time momentum; v = 100 a^2 E(a) dD/da pi km/s at a = 1, i.e. 100 D'(1) pi -- the same factor the
lightcone's RSD shift uses, CHECKED here against the truth before anything else).

  1. ABSOLUTE velocity check: per-particle velocities (km/s) of every arm vs the truth's, Lagrangian-block averaged (bulk flows, 8 lattice
     cells = 7.8 Mpc/h): rms, regression slope, correlation. A wrong conversion shows as a slope != 1 here.
  2. FoF (b = 0.2 dx, >= 15 particles) of every arm on 8 Eulerian sub-cubes of 200 Mpc/h covering [50, 450)^3 (6 Mpc/h pads, haloes kept by
     centre): 50 Mpc/h inside the crop's faces, so every halo there is built from crop particles in truth and model alike.
  3. Truth haloes >= 1e13 matched to model haloes by position (within R200m of the truth halo, closest in log mass, as pp_host_completeness).
  4. Per matched pair, around each run's own shrinking-sphere centre, ALL particles (not only FoF members): rho(r) / rho_mean in shells of
     r / R_t (R_t = R200m of the truth FoF mass, the same physical shells for truth and model), the bulk velocity and 3-D dispersion inside
     R_t, v_r(r), sigma(r), and the distribution of (v - v_bulk) components inside R_t.
  Reported per truth mass bin (stacks: per-shell mean of rho / rho_t, median sigma ratio, bulk offset vs sigma) and for the 10 most massive
  truth haloes one by one.
    python halo_profiles_hr.py truth=PATH 1x32=PATH 2x32=PATH pp32=PATH     -> results/halo_profiles_hr.json, figures/halo_profiles_hr.{pdf,png}
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
BOX, RES = 1000.0, 1024
DX = BOX / RES
OM, H0P = 0.1755, (0.06681, 0.7737, 0.8849, 0.6641)            # HR sim 0: Omega_m, Omega_b, h, n_s, sigma_8
RHO_M = OM * 2.77536627e11
M_P = RHO_M * DX ** 3
LO_E, HI_E, SUBL, PAD = 50.0, 450.0, 200.0, 6.0
N_MIN = 15
M_BINS = [(1e13, 3e13), (3e13, 1e14), (1e14, 3e14), (3e14, 1e16)]
R_EDGES = onp.geomspace(0.05, 3.0, 16)                          # in R_t
V_EDGES = onp.linspace(-4.0, 4.0, 41)                           # (v - v_bulk) component / sigma_1D of the truth


def v_factor():
    import jax
    jax.config.update("jax_enable_x64", True)
    import diffpm
    c = diffpm.Cosmology(diffpm.CosmoParams(h=H0P[1], Omega_m=OM, Omega_b=H0P[0], n_s=H0P[2], sigma8=H0P[3]))
    return float(100.0 * c.E(1.0) * c.Dplusda(1.0))             # v = a^2 H(a) dD/da pi at a = 1, H in km/s / (Mpc/h)


def load(path, kind, fac):
    A = onp.load(path, mmap_mode="r")
    if A.shape[0] == RES:                                        # a model QH_SAVE_STATE file: the full lattice, crop [0, 512)
        A = A[:512, :512, :512]
    n = A.shape[0]
    a = onp.ascontiguousarray(A).reshape(-1, 6).astype(onp.float64)
    q = (onp.stack(onp.meshgrid(*[onp.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * DX
    x = q + onp.mod(a[:, :3] - q + 0.5 * BOX, BOX) - 0.5 * BOX     # unwrapped (the crop sits at the box's origin corner)
    v = a[:, 3:] * (1.0 if kind == "truth" else fac)
    return x, v, n


def fof(pos, b):
    tree = cKDTree(pos)
    pr = tree.query_pairs(r=b, output_type="ndarray")
    g = coo_matrix((onp.ones(len(pr), onp.int8), (pr[:, 0], pr[:, 1])), shape=(len(pos), len(pos)))
    _, gid = connected_components(g, directed=False)
    return gid


def catalogue(x):
    cen, cnt = [], []
    for i0 in range(2):
        for j0 in range(2):
            for k0 in range(2):
                lo = onp.array([LO_E + i0 * SUBL, LO_E + j0 * SUBL, LO_E + k0 * SUBL])
                sel = onp.nonzero(onp.all((x >= lo - PAD) & (x < lo + SUBL + PAD), 1))[0]
                gid = fof(x[sel], 0.2 * DX)
                c = onp.bincount(gid)
                big = onp.nonzero(c >= N_MIN)[0]
                order = onp.argsort(gid, kind="stable"); st = onp.searchsorted(gid[order], big)
                for g_, s_ in zip(big, st):
                    mem = sel[order[s_:s_ + c[g_]]]
                    ce = x[mem].mean(0)
                    if onp.all((ce >= lo) & (ce < lo + SUBL)):
                        cen.append(ce); cnt.append(c[g_])
    return onp.asarray(cen), onp.asarray(cnt)


def r200(m):
    return (m / (200.0 * RHO_M * 4.0 / 3.0 * onp.pi)) ** (1 / 3)


def shrink(tree, x, c0, R):
    c = c0.copy()
    r = R
    for _ in range(12):
        idx = tree.query_ball_point(c, r)
        if len(idx) < 20:
            break
        c = x[idx].mean(0)
        r *= 0.8
    return c


def halo_stats(tree, x, v, c, Rt):
    idx = onp.asarray(tree.query_ball_point(c, R_EDGES[-1] * Rt), int)
    d = x[idx] - c
    r = onp.sqrt((d * d).sum(1)) / Rt
    vol = 4.0 / 3.0 * onp.pi * (R_EDGES[1:] ** 3 - R_EDGES[:-1] ** 3) * Rt ** 3
    cnt = onp.histogram(r, R_EDGES)[0]
    inside = r < 1.0
    vb = v[idx][inside].mean(0)
    dv = v[idx] - vb
    sig = float(onp.sqrt((dv[inside] ** 2).sum(1).mean()))
    rh = d / onp.maximum(r[:, None] * Rt, 1e-9)
    vr = (dv * rh).sum(1)
    sh = onp.digitize(r, R_EDGES) - 1
    vr_p = onp.array([vr[sh == i].mean() if (sh == i).sum() > 5 else onp.nan for i in range(len(R_EDGES) - 1)])
    sg_p = onp.array([onp.sqrt((dv[sh == i] ** 2).sum(1).mean()) if (sh == i).sum() > 5 else onp.nan for i in range(len(R_EDGES) - 1)])
    return dict(rho=cnt * M_P / vol / RHO_M, n_in=int(inside.sum()), vb=vb, sigma=sig, vr=vr_p, sg=sg_p, dv_in=dv[inside])


def main():
    paths = dict(a.split("=", 1) for a in sys.argv[1:])
    fac = v_factor()
    print(f"[hp] v = {fac:.4f} km/s per unit pi (100 E(1) D'(1))", flush=True)
    runs = {}
    for nm, p in paths.items():
        t = time.time()
        x, v, n = load(p, "truth" if nm.startswith("truth") else "model", fac)
        runs[nm] = (x, v)
        print(f"[hp] {nm}: {len(x)} particles ({n}^3 lattice crop), v rms {onp.sqrt((v ** 2).sum(1).mean()):.1f} km/s, {time.time() - t:.0f} s", flush=True)
    xt, vt = runs["truth"]
    # ---- 1. absolute velocity calibration: Lagrangian-block bulk flows
    n = round(len(xt) ** (1 / 3)); b = 8
    blk = lambda a: a.reshape(n // b, b, n // b, b, n // b, b, 3).mean((1, 3, 5)).reshape(-1, 3)
    vt_b = blk(vt)
    rec = dict(v_factor=fac, velocity_check={}, arms={})
    for nm, (x, v) in runs.items():
        if nm == "truth":
            continue
        vb = blk(v)
        slope = float((vb * vt_b).sum() / (vt_b * vt_b).sum())
        corr = float((vb * vt_b).sum() / onp.sqrt((vb * vb).sum() * (vt_b * vt_b).sum()))
        rec["velocity_check"][nm] = dict(rms_model=float(onp.sqrt((vb ** 2).sum(1).mean())), rms_truth=float(onp.sqrt((vt_b ** 2).sum(1).mean())),
                                         slope=slope, corr=corr, rms_particle_model=float(onp.sqrt((v ** 2).sum(1).mean())),
                                         rms_particle_truth=float(onp.sqrt((vt ** 2).sum(1).mean())))
        print(f"[hp] velocity check {nm}: 7.8 Mpc/h Lagrangian-block bulk flows rms {rec['velocity_check'][nm]['rms_model']:.1f} vs truth "
              f"{rec['velocity_check'][nm]['rms_truth']:.1f} km/s, slope {slope:.4f}, corr {corr:.5f}; per-particle rms "
              f"{rec['velocity_check'][nm]['rms_particle_model']:.1f} vs {rec['velocity_check'][nm]['rms_particle_truth']:.1f}", flush=True)
    # ---- 2. catalogues
    cats, trees = {}, {}
    for nm, (x, v) in runs.items():
        t = time.time()
        cats[nm] = catalogue(x)
        trees[nm] = cKDTree(x)
        c, m = cats[nm][0], cats[nm][1] * M_P
        print(f"[hp] {nm}: {len(c)} FoF haloes >= {N_MIN} in [50, 450)^3; >= 1e13 {(m >= 1e13).sum()}, >= 1e14 {(m >= 1e14).sum()}, max "
              f"{m.max():.3e} ({time.time() - t:.0f} s)", flush=True)
    ct, nt = cats["truth"]
    mt = nt * M_P
    sel = onp.nonzero(mt >= 1e13)[0]
    top = sel[onp.argsort(mt[sel])[::-1][:10]]
    St = {}
    for i in sel:
        Rt = r200(mt[i])
        c = shrink(trees["truth"], xt, ct[i], Rt)
        St[i] = (c, Rt, halo_stats(trees["truth"], xt, vt, c, Rt))
    for nm, (x, v) in runs.items():
        if nm == "truth":
            continue
        cm, nm_ = cats[nm]
        mm = nm_ * M_P
        tm_ = cKDTree(cm)
        pairs = {}
        for i in sel:
            Rt = r200(mt[i])
            cand = tm_.query_ball_point(ct[i], Rt)
            if not cand:
                continue
            j = cand[int(onp.argmin(onp.abs(onp.log10(mm[cand] / mt[i]))))]
            c = shrink(trees[nm], x, cm[j], Rt)
            pairs[i] = (j, c, halo_stats(trees[nm], x, v, c, Rt))
        arm = dict(bins={}, top=[])
        for lo, hi in M_BINS:
            ii = [i for i in sel if lo <= mt[i] < hi]
            mi = [i for i in ii if i in pairs]
            if not ii:
                continue
            # aggregate first, then the ratio (per-halo ratios average 0 / 0 shells of small haloes in as zeros)
            rho_r = (onp.sum([pairs[i][2]["rho"] for i in mi], 0) / onp.maximum(onp.sum([St[i][2]["rho"] for i in mi], 0), 1e-30)) if mi else None
            rho_t = onp.mean([St[i][2]["rho"] for i in ii], 0); rho_m = onp.mean([pairs[i][2]["rho"] for i in mi], 0) if mi else None
            sr = onp.array([pairs[i][2]["sigma"] / St[i][2]["sigma"] for i in mi])
            dvb = onp.array([onp.linalg.norm(pairs[i][2]["vb"] - St[i][2]["vb"]) / St[i][2]["sigma"] for i in mi])
            mr = onp.array([nm_[pairs[i][0]] / nt[i] for i in mi])
            # stacked velocity distribution: components of (v - v_bulk) inside R_t, in units of each TRUTH halo's sigma_1D
            hv_t = onp.mean([onp.histogram(St[i][2]["dv_in"].ravel() / (St[i][2]["sigma"] / onp.sqrt(3)), V_EDGES, density=True)[0] for i in mi], 0)
            hv_m = onp.mean([onp.histogram(pairs[i][2]["dv_in"].ravel() / (St[i][2]["sigma"] / onp.sqrt(3)), V_EDGES, density=True)[0] for i in mi], 0)
            kurt = lambda a: float(((a - a.mean()) ** 4).mean() / a.var() ** 2 - 3)
            kt = onp.median([kurt(St[i][2]["dv_in"].ravel()) for i in mi]); km = onp.median([kurt(pairs[i][2]["dv_in"].ravel()) for i in mi])
            vr_t = onp.nanmean([St[i][2]["vr"] / St[i][2]["sigma"] for i in mi], 0); vr_m = onp.nanmean([pairs[i][2]["vr"] / St[i][2]["sigma"] for i in mi], 0)
            sg_t = onp.nanmean([St[i][2]["sg"] / St[i][2]["sigma"] for i in mi], 0); sg_m = onp.nanmean([pairs[i][2]["sg"] / St[i][2]["sigma"] for i in mi], 0)
            key = f"{lo:.0e}-{hi:.0e}"
            arm["bins"][key] = dict(n_truth=len(ii), n_matched=len(mi), mass_ratio_median=float(onp.median(mr)) if mi else None,
                                    sigma_ratio_median=float(onp.median(sr)) if mi else None,
                                    sigma_ratio_p16_p84=[float(onp.percentile(sr, 16)), float(onp.percentile(sr, 84))] if mi else None,
                                    sigma_truth_median_kms=float(onp.median([St[i][2]["sigma"] for i in ii])),
                                    bulk_offset_over_sigma_median=float(onp.median(dvb)) if mi else None,
                                    vel_kurtosis_truth_median=float(kt), vel_kurtosis_model_median=float(km),
                                    rho_ratio_mean_per_shell=rho_r.tolist() if rho_r is not None else None,
                                    rho_truth_stack=rho_t.tolist(), rho_model_stack=rho_m.tolist() if rho_m is not None else None,
                                    vel_hist_truth=hv_t.tolist(), vel_hist_model=hv_m.tolist(),
                                    vr_over_sigma_truth=vr_t.tolist(), vr_over_sigma_model=vr_m.tolist(),
                                    sigma_r_over_sigma_truth=sg_t.tolist(), sigma_r_over_sigma_model=sg_m.tolist())
            b_ = arm["bins"][key]
            print(f"[hp] {nm} [{key}]: matched {len(mi)}/{len(ii)}; mass ratio {b_['mass_ratio_median']:.3f}; sigma_v ratio {b_['sigma_ratio_median']:.3f} "
                  f"({b_['sigma_ratio_p16_p84'][0]:.3f}-{b_['sigma_ratio_p16_p84'][1]:.3f}; truth sigma {b_['sigma_truth_median_kms']:.0f} km/s); "
                  f"bulk offset / sigma {b_['bulk_offset_over_sigma_median']:.3f}; kurtosis {kt:+.2f} vs {km:+.2f}; rho_m / rho_t at r/R_t "
                  + " ".join(f"{r_:.2f}:{q_:.3f}" for r_, q_ in zip(onp.sqrt(R_EDGES[1:] * R_EDGES[:-1])[::3], rho_r[::3])), flush=True)
        for i in top:
            if i not in pairs:
                arm["top"].append(dict(m_truth=float(mt[i]), matched=False)); continue
            j, c, s = pairs[i]
            st_ = St[i][2]
            arm["top"].append(dict(m_truth=float(mt[i]), m_model=float(nm_[j] * M_P), matched=True, sigma_truth=st_["sigma"], sigma_model=s["sigma"],
                                   centre_offset_over_R=float(onp.linalg.norm(c - St[i][0]) / St[i][1]),
                                   bulk_offset_kms=float(onp.linalg.norm(s["vb"] - st_["vb"])),
                                   rho_ratio=(s["rho"] / onp.maximum(st_["rho"], 1e-30)).tolist()))
            print(f"[hp] {nm} top: M_t {mt[i]:.2e} M_m {nm_[j] * M_P:.2e}; sigma {st_['sigma']:.0f} vs {s['sigma']:.0f} km/s; centre offset "
                  f"{arm['top'][-1]['centre_offset_over_R']:.3f} R_t; bulk offset {arm['top'][-1]['bulk_offset_kms']:.0f} km/s; rho ratio at 0.1/0.3/1 R_t "
                  + " ".join(f"{onp.interp(onp.log(r_), onp.log(onp.sqrt(R_EDGES[1:] * R_EDGES[:-1])), arm['top'][-1]['rho_ratio']):.2f}" for r_ in (0.1, 0.3, 1.0)), flush=True)
        rec["arms"][nm] = arm
    rec["r_centres_over_Rt"] = onp.sqrt(R_EDGES[1:] * R_EDGES[:-1]).tolist()
    rec["v_centres_over_sigma1d"] = (0.5 * (V_EDGES[1:] + V_EDGES[:-1])).tolist()
    rec["meta"] = dict(region=[LO_E, HI_E], m_p=M_P, b=0.2, n_min=N_MIN, softening_note="P3M eps 0.15 dx = 0.146 Mpc/h; mesh dx 0.977 / MF")
    (REPO / "results" / f"halo_profiles_hr{__import__('os').environ.get('HP_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
    print("[hp] wrote results/halo_profiles_hr.json", flush=True)


if __name__ == "__main__":
    main()
