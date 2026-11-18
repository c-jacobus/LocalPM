"""Forward test of a FoG mixture kernel for HEFT on AbacusSummit (the question after REALISTIC_HALO_MODEL.md 7.5).

Kernel (plane-parallel, LOS = z, applied to the combined HEFT field in Fourier -- validation only; production would use
the 3-node Gauss-Hermite LOS deposit S3 already has):

    K(k_par) = (1 - f_s) + f_s exp(-k_par^2 sigma^2 / 2)      K(0) = 1,  1 - f_s <= K <= 1,  IC-independent

Every model's coefficients are fit on TRAIN boxes (k <= K_FIT), scored and pictured on a TEST box; the fields are the
cached outputs of `abacus_tracer_validation.py build` (true Abacus ICs -> BullFrog PM -> redshift space, z = 0.2).
Models: HEFT (5 operators), HEFT + mixture FoG (5 linear + (f_s, sigma) on a grid, b profiled), the collapse tracer
S3 (3 hats x cen/sat + O_1, its own virial FoG). CPU only.

    JAX_PLATFORMS=cpu python abacus_fog_forward.py [TEST_PHASE]     -> results/abacus_fog_forward_{bgs,sat}_ph{P}.png, _ph{P}.json
    python abacus_fog_forward.py agg 3001,3003,3005,3009   -> results/abacus_fog_forward_agg.{json,png}
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV  # noqa: E402

TRAIN = ["3000", "3002", "3004", "3007", "3011"]
TEST = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "agg" else "3001"
K_FIT = 0.4
HEFT = ["H_O_1", "H_O_delta", "H_O_delta2", "H_O_s2", "H_O_lap"]
S3 = AV.models()["S3: 3 hats x cen/sat + O_1"]
SIGMAS = onp.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12])
FSATS = onp.round(onp.arange(0.0, 0.81, 0.05), 3)
SLAB = 20.0                                              # Mpc/h projected thickness (y), LOS = z vertical
ZOOM = (150.0, 150.0)                                    # zoom window size (x, z), Mpc/h
log = AV.log
RES, BOX, DX = AV.RES, AV.BOX, AV.DX


def need_fields():
    return sorted(set(HEFT) | {f for ch in S3 for f, _ in ch})


def kpar_kmag():
    kx, ky, kz = AV.kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    return onp.broadcast_to(onp.abs(kz), kmag.shape), kmag


def fourier_box(ph, names, kmax):
    """band-limited Fourier modes (delta_k / N) of the needed fields and both targets, plus k, k_par, weights."""
    z = onp.load(AV.OUT / f"ph{ph}.npz")
    kpar, kmag = kpar_kmag()
    sel = (kmag > 0) & (kmag <= kmax)
    wH = onp.full(RES // 2 + 1, 2.0)
    wH[0] = wH[-1] = 1.0
    F = dict(_k=kmag[sel], _kpar=kpar[sel], _w=onp.broadcast_to(wH[None, None, :], kmag.shape)[sel])
    s2 = lambda k: onp.sin(0.5 * k * DX) ** 2
    cic = lambda k: 1 - 2.0 / 3.0 * s2(k)
    kx, ky, kz = AV.kgrid()
    F["_cic"] = (cic(kx) * cic(ky) * cic(kz))[sel]
    for n in names + ["T_bgs", "T_sat"]:
        f = z[n].astype(onp.float64)
        if n.startswith("T_"):
            F[n + "_N"] = float(f.sum())
            f = f / f.mean() - 1.0
        F[n] = onp.fft.rfftn(f)[sel] / RES ** 3
    F["_meta"] = json.loads(str(z["meta"]))
    return F


def kernel(kpar, fs, sg):
    return (1.0 - fs) + fs * onp.exp(-0.5 * (kpar * sg) ** 2)


def lstsq(boxes, chans_of, t):
    """normal equations over the train boxes at k <= K_FIT; chans_of(F) -> list of channel mode arrays."""
    A = b = None
    for F in boxes:
        w = F["_w"] * (F["_k"] <= K_FIT)
        O = chans_of(F)
        M = onp.array([[(w * (oi * oj.conj()).real).sum() for oj in O] for oi in O])
        v = onp.array([(w * (oi * F[t].conj()).real).sum() for oi in O])
        A, b = (M, v) if A is None else (A + M, b + v)
    c = onp.linalg.solve(A + 1e-10 * onp.trace(A) / len(b) * onp.eye(len(b)), b)
    return c, float(sum((F["_w"] * (F["_k"] <= K_FIT) * abs(F[t]) ** 2).sum() for F in boxes) - c @ b)


def score(F, t, mdl):
    """test box: P_err / P_shot per shell, and in the 0.1-0.4 band split by |mu| (FoG lives at high mu)."""
    r = F[t] - mdl
    ps = F["_cic"] / F[t + "_N"]
    ib = onp.digitize(F["_k"], AV.EDGES) - 1
    ok = (ib >= 0) & (ib < len(AV.EDGES) - 1)
    bc = lambda v: onp.bincount(ib[ok], (F["_w"] * v)[ok], len(AV.EDGES) - 1)
    sums = dict(Pe=bc(abs(r) ** 2), Ps=bc(ps), X=bc((mdl * F[t].conj()).real), Pt=bc(abs(F[t]) ** 2),
                Pm=bc(abs(mdl) ** 2), Nm=bc(onp.ones_like(F["_k"])))
    out = dict(Perr_over_Pshot=(sums["Pe"] / sums["Ps"]).tolist(),
               r=(sums["X"] / onp.sqrt(sums["Pt"] * sums["Pm"])).tolist(), sums={k: v.tolist() for k, v in sums.items()})
    mu = F["_kpar"] / onp.maximum(F["_k"], 1e-12)
    band = (F["_k"] > 0.1) & (F["_k"] <= 0.4)
    for nm, m in (("mu_lt_0p5", mu < 0.5), ("mu_ge_0p5", mu >= 0.5)):
        s = band & m
        out["band_" + nm] = float((F["_w"] * abs(r) ** 2)[s].sum() / (F["_w"] * ps)[s].sum())
    s = band
    out["band_all"] = float((F["_w"] * abs(r) ** 2)[s].sum() / (F["_w"] * ps)[s].sum())
    return out


def abacus_matter_slab(ph, y0, y1):
    """Abacus's own z = 0.2 matter (3% A subsample, halo + field), real space, CIC on the 256^2 (x, z) grid of the
    slab y0 <= y < y1 -- projected, so the deposit is 2D CIC. Returns 1 + delta of the projected column."""
    from abacusnbody.data.read_abacus import read_asdf
    base = f"{AV.ABA}/small/AbacusSummit_small_c000_ph{ph}/halos/z{AV.Z:.3f}"
    pos = []
    for sub in ("halo_rv_A", "field_rv_A"):
        for fn in sorted(Path(base, sub).glob("*.asdf")):
            p = onp.asarray(read_asdf(str(fn), load=["pos"], verbose=False)["pos"], onp.float64)
            pos.append((p + 0.5 * BOX) % BOX)
    pos = onp.concatenate(pos)
    ntot = len(pos)
    m = (pos[:, 1] >= y0) & (pos[:, 1] < y1)
    p = pos[m]
    g = onp.zeros((RES, RES))
    u = p[:, 0] / DX - 0.5
    v = p[:, 2] / DX - 0.5
    iu, iv = onp.floor(u).astype(int), onp.floor(v).astype(int)
    fu, fv = u - iu, v - iv
    for du, wu in ((0, 1 - fu), (1, fu)):
        for dv, wv in ((0, 1 - fv), (1, fv)):
            onp.add.at(g, ((iu + du) % RES, (iv + dv) % RES), wu * wv)
    mean = ntot * (y1 - y0) / BOX / RES ** 2
    return g / mean, ntot


def main():
    t0 = time.time()
    names = need_fields()
    log(f"[fog] train {TRAIN} test {TEST}; K_FIT {K_FIT}; sigma grid {SIGMAS.tolist()}; f_s grid {FSATS.tolist()}")
    tr = [fourier_box(ph, names, K_FIT) for ph in TRAIN]
    te = fourier_box(TEST, names, 0.8)
    mt = te["_meta"]
    log(f"[fog] test ph{TEST} absolute checks: sigma_8 {mt['sigma8']:.4f} vs band-limited {mt['sigma8_expected']:.4f}; "
        f"evolved matter skew {mt['skew']:+.1f} (floor {mt['skew_floor']:.2f}); HOD f_sat bgs "
        f"{mt['hod_bgs']['f_sat']:.3f}, sat {mt['hod_sat']['f_sat']:.3f}  ({time.time() - t0:.0f}s)")
    assert 0.85 < mt["sigma8"] / mt["sigma8_expected"] < 1.15 and mt["skew"] > mt["skew_floor"]
    rec = dict(train=TRAIN, test=TEST, K_FIT=K_FIT, edges=AV.EDGES.tolist(), targets={})
    zt = onp.load(AV.OUT / f"ph{TEST}.npz")
    kpar_full, _ = kpar_kmag()
    j0, j1 = 0, int(round(SLAB / DX))
    y0, y1 = j0 * DX, j1 * DX
    dm, ntot = abacus_matter_slab(TEST, y0, y1)
    log(f"[fog] Abacus matter: {ntot} A-subsample particles; slab y in [{y0:.1f}, {y1:.1f}): projected 1+delta "
        f"mean {dm.mean():.3f}, max {dm.max():.1f}  ({time.time() - t0:.0f}s)")
    for tk in ("bgs", "sat"):
        t = "T_" + tk
        # ---- HEFT, no FoG
        cH, _ = lstsq(tr, lambda F: [F[n] for n in HEFT], t)
        # ---- HEFT + mixture kernel: profile b over the (f_s, sigma) grid
        grid = onp.full((len(FSATS), len(SIGMAS)), onp.nan)
        for i, fs in enumerate(FSATS):
            for j, sg in enumerate(SIGMAS):
                if fs == 0 and j > 0:
                    grid[i, j] = grid[0, 0]
                    continue
                grid[i, j] = lstsq(tr, lambda F: [kernel(F["_kpar"], fs, sg) * F[n] for n in HEFT], t)[1]
        i, j = onp.unravel_index(onp.nanargmin(grid), grid.shape)
        fs_b, sg_b = float(FSATS[i]), float(SIGMAS[j])
        cHF, _ = lstsq(tr, lambda F: [kernel(F["_kpar"], fs_b, sg_b) * F[n] for n in HEFT], t)
        # ---- collapse S3
        chan = lambda F, ch: sum(w * F[f] for f, w in ch)
        cS, _ = lstsq(tr, lambda F: [chan(F, ch) for ch in S3], t)
        # ---- score on the test box
        Kt = kernel(te["_kpar"], fs_b, sg_b)
        mods = {"HEFT": sum(c * te[n] for c, n in zip(cH, HEFT)),
                "HEFT + FoG kernel": Kt * sum(c * te[n] for c, n in zip(cHF, HEFT)),
                "collapse S3": sum(c * chan(te, ch) for c, ch in zip(cS, S3))}
        sc = {m: score(te, t, v) for m, v in mods.items()}
        rec["targets"][tk] = dict(hod=mt["hod_" + tk], fog=dict(f_s=fs_b, sigma=sg_b, grid=grid.tolist(),
                                  sigmas=SIGMAS.tolist(), fsats=FSATS.tolist()),
                                  coef=dict(HEFT=cH.tolist(), HEFT_FoG=cHF.tolist(), S3=cS.tolist()), score=sc)
        log(f"[fog] {tk}: best kernel f_s {fs_b:.2f}, sigma {sg_b:.1f} Mpc/h (HOD f_sat {mt['hod_' + tk]['f_sat']:.3f}); "
            f"train chi2 drop vs no FoG {1 - grid[i, j] / grid[0, 0]:.4f}")
        for m, s in sc.items():
            log(f"    {m:18s} P_err/P_shot 0.1-0.4: all {s['band_all']:.3f}  |mu|<0.5 {s['band_mu_lt_0p5']:.3f}  "
                f"|mu|>=0.5 {s['band_mu_ge_0p5']:.3f}\n{'':22s}r(k) " + " ".join(f"{v:.3f}" for v in s["r"]))
        # ---- real-space model galaxy fields on the test box (coefficients from train; all k)
        def real(cs, ns, K=None):
            fk = sum(c * onp.fft.rfftn(zt[n].astype(onp.float64)) for c, n in zip(cs, ns))
            fk[0, 0, 0] = 0.0
            if K is not None:
                fk = fk * K
            return onp.fft.irfftn(fk, s=(RES,) * 3)
        flds = {"HEFT (no FoG)": real(cH, HEFT), f"HEFT + FoG kernel (f_s {fs_b:.2f}, sigma {sg_b:g})":
                real(cHF, HEFT, kernel(kpar_full, fs_b, sg_b))}
        s3c, s3n = [], []
        for c, ch in zip(cS, S3):
            for f, w in ch:
                s3c.append(c * w); s3n.append(f)
        flds["collapse S3 (own virial FoG)"] = real(s3c, s3n)
        gal = zt[t].astype(onp.float64)
        gal = gal / gal.mean() - 1.0
        panels = [("Abacus matter (real space)", dm, "dm"), (f"Abacus {tk} galaxies (z-space)",
                  1 + gal[:, j0:j1, :].mean(1), "gal")]
        for nm, f in flds.items():
            log(f"    {nm}: negative cells {float((1 + f < 0).mean()):.4f}")
            panels.append((nm, 1 + f[:, j0:j1, :].mean(1), "gal"))
        figure(tk, panels, rec["targets"][tk], sc)
    (AV.RES_DIR / f"abacus_fog_forward_ph{TEST}.json").write_text(json.dumps(rec, indent=1))
    log(f"[fog] done ({time.time() - t0:.0f}s)")


def figure(tk, panels, info, sc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from hyppm.balance_cmaps import balance_blue, balance_red
    cmg, cmd = balance_blue().to_mpl(), balance_red().reversed().to_mpl()
    cmg.set_bad("k"); cmd.set_bad("k")
    n = len(panels)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 7.6), gridspec_kw=dict(height_ratios=[1, 1]))
    zx, zz = int(ZOOM[0] / DX), int(ZOOM[1] / DX)
    for c, (nm, f, kind) in enumerate(panels):
        cm, nrm = (cmd, LogNorm(0.1, 100)) if kind == "dm" else (cmg, LogNorm(0.1, 30))
        img = onp.where(f > 0, f, onp.nan).T
        for r, (sl, ext) in enumerate(((onp.s_[:, :], [0, BOX, 0, BOX]),
                                       (onp.s_[:zz, :zx], [0, zx * DX, 0, zz * DX]))):
            im = ax[r, c].imshow(img[sl], origin="lower", cmap=cm, norm=nrm, extent=ext, interpolation="nearest")
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[0, c].set_title(nm, fontsize=9)
        key = {"HEFT (no FoG)": "HEFT", "collapse S3 (own virial FoG)": "collapse S3"}.get(nm, "HEFT + FoG kernel"
                                                                                    if nm.startswith("HEFT + FoG") else None)
        if key:
            s = sc[key]
            ax[1, c].set_xlabel(f"P_err/P_shot (0.1<k<0.4): {s['band_all']:.3f}\n"
                                f"|mu|<0.5 {s['band_mu_lt_0p5']:.3f}   |mu|>=0.5 {s['band_mu_ge_0p5']:.3f}", fontsize=8)
        ax[0, c].add_patch(plt.Rectangle((0, 0), zx * DX, zz * DX, fill=False, ec="w", lw=0.8, ls="--"))
    ax[0, 0].set_ylabel("z (line of sight) ->", fontsize=9)
    ax[1, 0].set_ylabel(f"zoom {ZOOM[0]:.0f} x {ZOOM[1]:.0f} Mpc/h", fontsize=9)
    h = info["hod"]
    fig.suptitle(f"AbacusSummit ph{TEST} (test box, true ICs), z = 0.2, {tk} HOD (f_sat {h['f_sat']:.2f}, "
                 f"n = 3e-4): native 1.95 Mpc/h cells, {SLAB:.0f} Mpc/h slab, LOS vertical. Model coefficients fit "
                 f"on 5 other boxes at k <= {K_FIT}; galaxy panels show 1+delta (same LogNorm)", fontsize=9)
    fig.tight_layout()
    out = AV.RES_DIR / f"abacus_fog_forward_{tk}_ph{TEST}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log(f"[fog] -> {out}")


def agg(phases):
    """pool the test boxes: shell sums FIRST, then ratios (CLAUDE.md); per-box spread of r for the error bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = {ph: json.loads((AV.RES_DIR / f"abacus_fog_forward_ph{ph}.json").read_text()) for ph in phases}
    ed = onp.array(AV.EDGES)
    kc = 0.5 * (ed[:-1] + ed[1:])
    cols = {"HEFT": "#2a78d6", "HEFT + FoG kernel": "#eda100", "collapse S3": "#1baf7a"}
    out = dict(phases=phases, edges=ed.tolist(), targets={})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    for c, tk in enumerate(("bgs", "sat")):
        d = out["targets"][tk] = dict(fog={ph: [recs[ph]["targets"][tk]["fog"][k] for k in ("f_s", "sigma")] for ph in phases},
                                      f_sat_hod={ph: recs[ph]["targets"][tk]["hod"]["f_sat"] for ph in phases}, models={})
        tot = lambda m, q: sum(onp.array(recs[ph]["targets"][tk]["score"][m]["sums"][q]) for ph in phases)
        Pt, Ps = tot("HEFT", "Pt"), tot("HEFT", "Ps")
        ceil = onp.sqrt(onp.clip(1 - Ps / Pt, 0, None))
        d["r_poisson_ceiling"] = ceil.tolist()
        r0 = None
        for m in cols:
            r = tot(m, "X") / onp.sqrt(tot(m, "Pt") * tot(m, "Pm"))
            rb = onp.array([recs[ph]["targets"][tk]["score"][m]["r"] for ph in phases])
            band = {b: float(onp.mean([recs[ph]["targets"][tk]["score"][m][b] for ph in phases]))
                    for b in ("band_all", "band_mu_lt_0p5", "band_mu_ge_0p5")}
            d["models"][m] = dict(r=r.tolist(), r_box_std=rb.std(0, ddof=1).tolist(), r_boxes=rb.tolist(),
                                  Perr_over_Pshot=(tot(m, "Pe") / tot(m, "Ps")).tolist(), **band)
            err = rb.std(0, ddof=1) / onp.sqrt(len(phases))
            ax[0, c].errorbar(kc, r, err, fmt="-o", ms=4, lw=2, color=cols[m], label=m, capsize=2)
            if r0 is None:
                r0 = r
            q = (1 - r) / (1 - r0)
            qb = (1 - rb) / (1 - onp.array([recs[ph]["targets"][tk]["score"]["HEFT"]["r"] for ph in phases]))
            ax[1, c].errorbar(kc, q, qb.std(0, ddof=1) / onp.sqrt(len(phases)), fmt="-o", ms=4, lw=2, color=cols[m], capsize=2)
            log(f"[agg] {tk} {m:18s} r(k) " + " ".join(f"{v:.3f}" for v in r) + "\n" + " " * 33 + "(1-r)/(1-r_HEFT) "
                + " ".join(f"{v:.2f}" for v in q))
        log(f"[agg] {tk} Poisson ceiling   " + " ".join(f"{v:.3f}" for v in ceil))
        log(f"[agg] {tk} kernel (f_s, sigma) per box " + " ".join(f"{ph}:{v[0]:.2f},{v[1]:g}" for ph, v in d["fog"].items())
            + "; HOD f_sat " + " ".join(f"{v:.3f}" for v in d["f_sat_hod"].values()))
        ax[0, c].plot(kc, ceil, "k--", lw=1, label="Poisson reference sqrt(1 - P_shot/P_data) (NOT a bound: sub-Poisson tracers)")
        ax[0, c].axvline(K_FIT, color="0.8", lw=1, ls="--"); ax[1, c].axvline(K_FIT, color="0.8", lw=1, ls="--")
        ax[1, c].axhline(1, color="0.6", lw=1)
        ax[0, c].set(title=f"{tk} target: model-data r(k), {len(phases)} test boxes pooled", ylabel="r(k)")
        ax[1, c].set(xlabel="k [h/Mpc]", ylabel="(1 - r) / (1 - r$_{HEFT}$)")
        ax[0, c].legend(frameon=False, fontsize=8)
        for a in ax[:, c]:
            a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("AbacusSummit z = 0.2 redshift space, true ICs: coefficients fit on 5 train boxes (k <= 0.4), "
                 "scored on independent test boxes; error bars = box-to-box scatter / sqrt(N)", fontsize=10)
    fig.tight_layout()
    fig.savefig(AV.RES_DIR / "abacus_fog_forward_agg.png", dpi=140)
    (AV.RES_DIR / "abacus_fog_forward_agg.json").write_text(json.dumps(out, indent=1))
    log(f"[agg] -> {AV.RES_DIR / 'abacus_fog_forward_agg.png'}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "agg":
        agg(sys.argv[2].split(","))
    else:
        main()
