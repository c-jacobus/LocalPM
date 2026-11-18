"""Tracer calibration against ABACUS at any grid spacing (2026-11-17, DIFFPM plan item 4): the production forward in snapshot mode at
the TRUE Abacus phases, its tracer channels fitted to an Abacus galaxy catalogue inside the ATLAS LRG cluster cube.

Follows the established recipe (SNAPSHOT_HALO_MAP.md; snapshot_halo_map.py `data`, snapshot_halo_post.py `eps_true`), generalised in
the spacing and freed of the inference driver:
  geometry   the 750 Mpc/h periodic box of 3 x 3 x 3 tiles around the 500 Mpc/h cube (125 Mpc/h margins), driver (x, y, z) = Abacus
             (x, z, y), line of sight = driver y (SN_LOS = 1), z = 0.5 (SN_A = 2/3); tiles C = 128 at 512 per Gpc/h, 64 at 256.
  true ICs   Abacus's own linear field (dL_super_true.npy, dx 1.953) cropped to the box, Fourier-truncated to the tier, and turned into
             the model's white noise by inverting the model's OWN IC map (its isotropic response K(k) measured from two draws) -- whatever
             physics / kernels the model is built with. Round trip and eps std are printed (absolute checks).
  data       the catalogue NGP-assigned to the model's nodes at THIS spacing (not regridded: node cells of different spacings do not
             nest), N / (n_bar dx^3) inside the cube footprint, 0 outside; at 512 per Gpc/h it must equal the existing data file.
  fit        both sides masked by the footprint, then the modes k <= k_max of the whole box: least squares for the channel
             coefficients (the same linear operation on model and data, so the mask's mode coupling is in both). Reported per k_max
             with the model-vs-data power ratio and 1 - r per band, and the residual power in units of the Poisson level.

    save  (GPU)   LH_TRACER=heft|ladder ... python abacus_tracer_calib_tier.py save <name>      (CH_DX sets the tier)
    fit   (host)  python abacus_tracer_calib_tier.py fit <name> [<name of a second basis to append> ...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUT = Path(os.environ.get("ATC_OUT", str(RUNS / "diffpm_ideas" / "abacus_calib")))
OUT.mkdir(parents=True, exist_ok=True)
ATL = "/pscratch/sd/c/cjacobus/atlas/cg_wiener"
L_FULL, DXC = 2000.0, 2000.0 / 512
CUBE_O = (278, 433, 183)
MARGIN, BOX, CUBE = 125.0, 750.0, 500.0
DX0 = 1000.0 / 512
os.environ.setdefault("SN_A", str(2.0 / 3.0))
os.environ.setdefault("SN_LOS", "1")
os.environ.setdefault("LH_NCH", "3")
os.environ.setdefault("LH_NZ", "3")
os.environ.setdefault("LH_IC", "fftfree")
SAMPLE = os.environ.get("ATC_SAMPLE", "lrg")
CATALOGUES = dict(lrg=(f"{ATL}/nbody_box_rsd/lrg_z0.500_halos.npz", 3.019e-4),
                  satrich=(f"{ATL}/nbody_box_rsd_satrich/satrich_z0.500_galaxies.npz", 3.0e-4))    # centrals + NFW satellites (f_sat ~0.3)


def truncate(f, n):
    if f.shape[0] == n:
        return f
    A = onp.fft.rfftn(f)
    h = n // 2
    B = onp.concatenate([onp.concatenate([A[:h, :h, :h + 1], A[:h, -h:, :h + 1]], 1),
                         onp.concatenate([A[-h:, :h, :h + 1], A[-h:, -h:, :h + 1]], 1)], 0)
    return onp.fft.irfftn(B, s=(n,) * 3, axes=(0, 1, 2)) * (n / f.shape[0]) ** 3


def make_data(dx, sample=SAMPLE):
    """snapshot_halo_map.data() for the whole cube (3 x 3 x 3), at spacing dx: (N / lambda in the footprint, footprint mask, meta)."""
    path, nbar = CATALOGUES[sample]
    path = os.environ.get("SN_SAMPLE_NPZ", path); nbar = float(os.environ.get("SN_NBAR", nbar))
    Hh = onp.load(path)
    x, v = Hh["x"].astype(onp.float64), Hh["v"].astype(onp.float64)
    z, Om = 1.0 / float(os.environ["SN_A"]) - 1.0, (0.12 + 0.0006442 + 0.02237) / 0.6736 ** 2
    Ez = float(onp.sqrt(Om * (1 + z) ** 3 + 1 - Om))
    s = x + L_FULL / 2
    s[:, 2] = (s[:, 2] + v[:, 2] * (1 + z) / (100.0 * Ez)) % L_FULL
    s = s % L_FULL
    O = onp.asarray(CUBE_O) * DXC
    vc = onp.floor(((s - O) % L_FULL) / DXC).astype(int)
    inc = onp.all((vc >= 0) & (vc < 128), axis=1)                       # ATLAS's own cube membership
    N_ = int(round(BOX / dx))
    y0 = O[1] + 250.0 - 0.5 * N_ * dx
    insl = ((s[:, 1] - y0) % L_FULL) < N_ * dx
    sel = inc & insl
    org = onp.array([O[0] - MARGIN, O[2] - MARGIN, y0])
    pd = onp.stack([s[sel, 0], s[sel, 2], s[sel, 1]], 1)
    idx = onp.floor(((pd - org) % L_FULL) / dx + 0.5).astype(int) % N_   # NGP onto the model's nodes at i dx
    Nc = onp.zeros((N_,) * 3, onp.float64)
    onp.add.at(Nc, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
    m0, nc = int(round(MARGIN / dx)), int(round(CUBE / dx))
    z0c = int(round((O[1] - y0) / dx))
    fp = onp.zeros((N_,) * 3, bool)
    fp[m0:m0 + nc, m0:m0 + nc, z0c:z0c + nc] = True
    lam = nbar * dx ** 3
    return onp.where(fp, Nc / lam, 0.0), fp, dict(sample=sample, nbar=nbar, lam=lam, n_sel=int(sel.sum()), n_in_footprint=int(Nc[fp].sum()),
                                                  mean_in_fp=float(Nc[fp].mean() / lam), footprint_fraction=float(fp.mean()))


def save(name):
    import jax
    jax.config.update("jax_enable_x64", True)
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    from hyppm import physics as PH
    dx = LH.DX
    N = int(round(BOX / dx))
    C = N // 3
    B = int(os.environ.get("GATE_B", 16 if abs(dx - DX0) < 1e-9 else 8))
    shape = (N, N, N)
    assert LH.NCH == 3 and LH.NZA == 3 and C * 3 == N, (LH.NCH, LH.NZA, C, N)
    Mdl = LH.build(C, B, 0, frame=SH.SlabFrame(shape, 0, shape[0], FIC.e1_for(B, LH.M.GHOST) + FIC.HF))
    tag = f"{name}_n{int(round(1000 / dx))}"
    # ---- the model's own IC response and the true noise
    k1 = 2 * onp.pi * onp.fft.fftfreq(N, dx); k3 = 2 * onp.pi * onp.fft.rfftfreq(N, dx)
    km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    eb = onp.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 60); ib = onp.clip(onp.digitize(km, eb) - 1, 0, 58)
    num = onp.zeros(59); den = onp.zeros(59)
    for sd in (11, 12):
        e = onp.random.default_rng(sd).standard_normal(shape).astype(onp.float32)
        d = onp.asarray(Mdl["ics"](e)[0], onp.float64)
        Eh, Dh = onp.fft.rfftn(e), onp.fft.rfftn(d)
        num += onp.bincount(ib.ravel(), (Dh * Eh.conj()).real.ravel(), 59); den += onp.bincount(ib.ravel(), (onp.abs(Eh) ** 2).ravel(), 59)
    Kk = onp.interp(km, onp.sqrt(eb[1:] * eb[:-1]), num / onp.maximum(den, 1e-30))
    sup = onp.load(RUNS / "abacus_lrg_cube_map_f2/dL_super_true.npy", mmap_mode="r")
    dt = truncate(onp.asarray(sup[64:448, 64:448, 64:448], onp.float64).transpose(0, 2, 1), N)       # (Abacus x, z, y) = driver; dx 1.953 -> the tier
    et = onp.fft.irfftn(onp.where(km > 0, onp.fft.rfftn(dt) / onp.where(Kk > 0, Kk, 1.0), 0.0), s=shape, axes=(0, 1, 2)).astype(onp.float32)
    d_back = onp.asarray(Mdl["ics"](et)[0], onp.float64)
    meta = dict(name=name, dx=dx, N=N, C=C, B=B, ghost=int(LH.M.GHOST), tracer=LH.TRACER_KIND, physics=PH.MODE, spectrum=PH.base_tag() if PH.diffpm_on() else "eh",
                a_snap=float(os.environ["SN_A"]), nchan=int(LH.NCHAN), ic_round_trip_corr=float(onp.corrcoef(d_back.ravel(), dt.ravel())[0, 1]),
                ic_std_ratio=float(d_back.std() / dt.std()), eps_true_std=float(et.std()), true_dL_std=float(dt.std()),
                levels=list(LH.M.LEVELS) if LH.TRACER_KIND == "ladder" else None)
    print(f"[atc] {tag}: IC round trip corr {meta['ic_round_trip_corr']:.5f}, std ratio {meta['ic_std_ratio']:.4f}; eps_true std {meta['eps_true_std']:.3f} "
          f"(prior 1); true delta_L std {meta['true_dL_std']:.3f}", flush=True)
    eps = jax.numpy.asarray(et)
    fogs = [None]
    if LH.TRACER_KIND == "heft":
        fogs = [float(v) for v in os.environ.get("ATC_FOG_ALPHAS", f"0,{LH.HEFT_FOG[1]:g}").split(",")]
        meta["fog_kind"] = "potential" if LH.FOG_POT else "mixture"
        meta["fog_d0"] = float(LH.FOG_D0)
    meta["fog"] = fogs
    for a in fogs:
        if a is not None:
            LH.HEFT_FOG[1] = a
        g, m = Mdl["forward"](eps, channels=True)
        g = onp.asarray(g, onp.float32)
        onp.save(OUT / f"chan_{tag}{'' if a is None else f'_fog{a:g}'}.npy", g)
        print(f"[atc] {tag} fog {a}: channels {g.shape}, means " + " ".join(f"{v:+.4f}" for v in g.reshape(g.shape[0], -1).mean(1, dtype=onp.float64)), flush=True)
    m = onp.asarray(m, onp.float64)
    onp.save(OUT / f"matter_{tag}.npy", m.astype(onp.float32))
    d = m / m.mean() - 1
    meta.update(matter_sigma=float(d.std()), matter_skew=float((d ** 3).mean() / d.std() ** 3), matter_max=float(d.max()))
    print(f"[atc] {tag}: evolved matter (z = 0.5) sigma {meta['matter_sigma']:.3f} skew {meta['matter_skew']:+.1f} max {meta['matter_max']:.0f}", flush=True)
    json.dump(meta, open(OUT / f"meta_{tag}.json", "w"), indent=1)


BANDS = ((0.01, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 0.4))


def fit(names, n=None):
    """names: one or more saved bases at the SAME tier (their channels are concatenated: e.g. `heft` then `s3lev` for mixed bases)."""
    n = int(os.environ.get("ATC_N", n or 512))
    metas = [json.load(open(OUT / f"meta_{nm}_n{n}.json")) for nm in names]
    dx, N = metas[0]["dx"], metas[0]["N"]
    data, fp, dmeta = make_data(dx)
    if n == 512 and SAMPLE == "lrg":                       # the regenerated data against the established file
        ref = onp.load("/pscratch/sd/c/cjacobus/snapshot_lrg_cluster_3x3x3_data.npy")
        dmeta["max_abs_diff_vs_existing_file"] = float(onp.abs(ref - data).max())
    print(f"[atc] data {SAMPLE} at dx {dx:g}: {dmeta}", flush=True)
    k1 = 2 * onp.pi * onp.fft.fftfreq(N, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(N, dx)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    M = fp.astype(onp.float64)
    F = lambda f: onp.fft.rfftn(M * onp.asarray(f, onp.float64))
    Dk = F(data)
    p_shot = M.sum() / dmeta["lam"]                        # Poisson level of the masked, unnormalised-FFT field: sum_cells M^2 / lambda
    masks = [(K >= lo) & (K < hi) for lo, hi in BANDS]
    rec = dict(sample=SAMPLE, n=n, data=dmeta, metas=metas, bands=[list(b) for b in BANDS], bases=[])
    # the channel library
    lib = {}
    for nm, me in zip(names, metas):
        if me["tracer"] == "heft":
            for a in me["fog"]:
                g = onp.load(OUT / f"chan_{nm}_n{n}_fog{a:g}.npy", mmap_mode="r")
                for j, on in enumerate(("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")):
                    lib[f"{on}@fog{a:g}"] = F(g[j])
        else:
            g = onp.load(OUT / f"chan_{nm}_n{n}.npy", mmap_mode="r")
            lv = me["levels"]
            nl = len(lv)
            if g.shape[0] == 2 * nl + 1:                   # one hat per level: centrals, satellites, matter
                for i, l in enumerate(lv):
                    lib[f"cen{l}"] = F(g[i]); lib[f"sat{l}"] = F(g[nl + i])
                lib["matter"] = F(g[2 * nl])
    print(f"[atc] channels: {' '.join(lib)}", flush=True)

    def run(label, keys, kmax):
        s = (K > 0) & (K <= kmax)
        w = onp.sqrt(wH[s])
        A = onp.stack([lib[k_][s] * w for k_ in keys], 1)
        y = Dk[s] * w
        A2, y2 = onp.concatenate([A.real, A.imag]), onp.concatenate([y.real, y.imag])
        c, *_ = onp.linalg.lstsq(A2, y2, rcond=None)
        # Poisson errors of the coefficients: noise power p_shot per (complex) mode -> variance p_shot / 2 per real component
        cov = onp.linalg.inv(A2.T @ A2) * (p_shot / 2.0)
        mod = sum(ci * lib[k_] for ci, k_ in zip(c, keys))
        bb = []
        for m_ in masks:
            pm, pd_, x = (wH[m_] * abs(mod[m_]) ** 2).sum(), (wH[m_] * abs(Dk[m_]) ** 2).sum(), (wH[m_] * (mod[m_] * Dk[m_].conj()).real).sum()
            nm_ = wH[m_].sum()
            bb.append(dict(C=float(x / pm), r=float(x / onp.sqrt(pm * pd_)), resid_over_shot=float((wH[m_] * abs(mod[m_] - Dk[m_]) ** 2).sum() / (nm_ * p_shot)),
                           data_over_shot=float(pd_ / (nm_ * p_shot))))
        rec["bases"].append(dict(label=label, keys=list(keys), k_max=kmax, c=c.tolist(), c_err=onp.sqrt(onp.diag(cov)).tolist(), bands=bb))
        print(f"[atc]   {label:46s} k<={kmax:g}  c " + " ".join(f"{v:+.3f}+-{e:.3f}" for v, e in zip(c, onp.sqrt(onp.diag(cov))))
              + "   resid/shot " + " ".join(f"{b['resid_over_shot']:.2f}" for b in bb) + "   r " + " ".join(f"{b['r']:.3f}" for b in bb), flush=True)

    print("[atc] bands " + " ".join(f"{lo:g}-{hi:g}" for lo, hi in BANDS) + "  (resid/shot = residual power / Poisson level: 1 = a perfect model; data/shot in the record)", flush=True)
    H5 = ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")
    fogs = sorted({k_.split("@fog")[1] for k_ in lib if "@fog" in k_}, key=float)
    levels = sorted(int(k_[3:]) for k_ in lib if k_.startswith("cen"))
    for kmax in (0.2, 0.3):
        for a in fogs:
            run(f"HEFT 5 operators, FoG alpha {a}", [f"{o}@fog{a}" for o in H5], kmax)
        if fogs:
            a0 = fogs[0]
            run(f"O_1 + O_delta (alpha {a0})", [f"O_1@fog{a0}", f"O_delta@fog{a0}"], kmax)
            run(f"O_1 + O_delta + O_lap (alpha {a0})", [f"O_1@fog{a0}", f"O_delta@fog{a0}", f"O_lap@fog{a0}"], kmax)
        if levels:
            hat = lambda sel: None
            run("matter alone", ["matter"], kmax)
            run(f"S3 centrals, all {len(levels)} levels + matter", [f"cen{l}" for l in levels] + ["matter"], kmax)
            top = levels[-5:] if len(levels) > 5 else levels
            lib["hat_top"] = sum(lib[f"cen{l}"] for l in top)
            lib["hat_all"] = sum(lib[f"cen{l}"] for l in levels)
            run(f"1 hat (levels {top[0]}-{top[-1]}) + matter", ["hat_top", "matter"], kmax)
            if len(levels) > 5:
                run(f"1 hat (all levels {levels[0]}-{levels[-1]}) + matter", ["hat_all", "matter"], kmax)
            if fogs:
                a0 = fogs[0]
                run(f"1 hat (levels {top[0]}-{top[-1]}) + O_1 + O_delta", ["hat_top", f"O_1@fog{a0}", f"O_delta@fog{a0}"], kmax)
                run(f"1 hat (levels {top[0]}-{top[-1]}) + O_1 + O_delta + O_lap", ["hat_top", f"O_1@fog{a0}", f"O_delta@fog{a0}", f"O_lap@fog{a0}"], kmax)
                run(f"1 hat (levels {top[0]}-{top[-1]}) + HEFT 5", ["hat_top"] + [f"{o}@fog{a0}" for o in H5], kmax)
    (REPO / "results" / f"abacus_tracer_calib_{SAMPLE}_n{n}_{'_'.join(names)}.json").write_text(json.dumps(rec, indent=1))


def fogscan(names, n=256, kmax=0.2):
    """the potential FoG's (D0, alpha) on Abacus: every saved HEFT run in `names` (one per D0, its ATC_FOG_ALPHAS), HEFT 5 operators
    refitted at each setting to BOTH samples; score = residual power / Poisson level in the four bands below k = 0.2 (and their mean
    over 0.05-0.2, where the fit is not dominated by the few largest modes)."""
    n = int(os.environ.get("ATC_N", n))
    metas = {nm: json.load(open(OUT / f"meta_{nm}_n{n}.json")) for nm in names}
    dx, N = metas[names[0]]["dx"], metas[names[0]]["N"]
    k1 = 2 * onp.pi * onp.fft.fftfreq(N, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(N, dx)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    masks = [(K >= lo) & (K < hi) for lo, hi in BANDS]
    s = (K > 0) & (K <= kmax)
    w = onp.sqrt(wH[s])
    rec = dict(n=n, k_max=kmax, bands=[list(b) for b in BANDS], rows=[], metas=metas)
    data = {}
    for smp in CATALOGUES:
        d, fp, dm = make_data(dx, smp)
        M = fp.astype(onp.float64)
        data[smp] = (onp.fft.rfftn(M * d), M, M.sum() / dm["lam"])
    for nm in names:
        me = metas[nm]
        for a in me["fog"]:
            g = onp.load(OUT / f"chan_{nm}_n{n}_fog{a:g}.npy", mmap_mode="r")
            for smp, (Dk, M, p_shot) in data.items():
                G = [onp.fft.rfftn(M * onp.asarray(g[j], onp.float64)) for j in range(5)]
                A = onp.stack([x[s] * w for x in G], 1)
                y = Dk[s] * w
                c = onp.linalg.lstsq(onp.concatenate([A.real, A.imag]), onp.concatenate([y.real, y.imag]), rcond=None)[0]
                mod = sum(ci * x for ci, x in zip(c, G))
                rs = [float((wH[m_] * abs(mod[m_] - Dk[m_]) ** 2).sum() / (wH[m_].sum() * p_shot)) for m_ in masks]
                rr = []
                for m_ in masks:
                    pm, pd_, x_ = (wH[m_] * abs(mod[m_]) ** 2).sum(), (wH[m_] * abs(Dk[m_]) ** 2).sum(), (wH[m_] * (mod[m_] * Dk[m_].conj()).real).sum()
                    rr.append(float(x_ / onp.sqrt(pm * pd_)))
                rec["rows"].append(dict(save=nm, d0=me["fog_d0"], ghost=me["ghost"], alpha=a, sample=smp, c=c.tolist(), resid_over_shot=rs, r=rr,
                                        score=float(onp.mean(rs[1:4]))))
                print(f"[atc] {smp:8s} D0 {me['fog_d0']:4g} alpha {a:4g} (G {me['ghost']}): resid/shot " + " ".join(f"{v:.3f}" for v in rs)
                      + f"   mean(0.05-0.2) {rec['rows'][-1]['score']:.4f}   c " + " ".join(f"{v:+.3f}" for v in c), flush=True)
    for smp in CATALOGUES:
        b = min((r for r in rec["rows"] if r["sample"] == smp), key=lambda r: r["score"])
        print(f"[atc] best for {smp}: D0 {b['d0']:g} alpha {b['alpha']:g}: mean resid/shot {b['score']:.4f}; c " + " ".join(f"{v:+.3f}" for v in b["c"]), flush=True)
    (REPO / "results" / f"abacus_tracer_calib_fogscan_n{n}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fogscan":
        fogscan(sys.argv[2:])
    elif sys.argv[1] == "save":
        save(sys.argv[2])
    elif sys.argv[1] == "data":
        d, fp, me = make_data(float(sys.argv[2]))
        print(me)
    else:
        fit(sys.argv[2:])
