"""REALISTIC_HALO_MODEL.md 7.47: how different are the MAP matter fields of two tracers run on the SAME data with the SAME
method (snapshot MAPs, e.g. tcmp_s3 vs tcmp_heft), and is that difference large or small against each MAP's own error?
Both MAPs' evolved real-space matter (snapshot_halo_post.py `fields`) and the Abacus N-body truth, on the whole cube region
(the 3.906 lattice: snapshot_halo_post's (1/4, 1/2, 1/4) node averaging; driver (x, y, z) = Abacus (x, z, y)).
Per k shell (cross-power of the truth's two half-samples for P_tt, so its shot noise cancels):
    r_ab(k)                         correlation of the two MAPs
    P_(a-b) / P_tt                  power of the difference field, in units of the truth's power
    P_err,a / P_tt, P_err,b / P_tt  each MAP's error power, P_ff - 2 P_ft + P_tt (noise-free estimate)
and the same r_ab for the linear ICs (delta_L, model grid) against the true delta_L. One-point statistics of each field
(sigma, skewness, max delta: the absolute check). Slice figure: truth / MAP a / MAP b / (b - a), 7.8 Mpc/h Gaussian smoothed.
    SN_OUTP=... python snapshot_tracer_diff.py TAG_A,TAG_B LABEL_A,LABEL_B TRUEIC_TAG
        -> figures/snapshot_tracer_diff_<TAG_A>_vs_<TAG_B>.png, results/....json"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snapshot_halo_post as SP                           # noqa: E402  (constants and the cube geometry)
import cmocean                                           # noqa: E402

RUNS, RES, DX, DXC = SP.RUNS, SP.RESDIR, SP.DX, SP.DXC
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)   # figures here, data in results/ (user, 2026-10-23)
M0 = SP.META.get("cube_node_offset", 64)                 # the cube's first node in the box (0 for the 7.47 2x2x2 crop)
FPN = SP.META.get("footprint_nodes")                     # crop: the footprint's node range [lo, hi) per axis (None: the cube)
COL = {"a": "#2a78d6", "b": "#eb6834", "ab": "#0b0b0b"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
log = lambda *a: print(*a, flush=True)


def coarse(f):
    w = onp.array([0.25, 0.5, 0.25])
    def ax(a, axis):
        idx = M0 + 2 * onp.arange(128)
        return sum(wi * onp.take(a, (idx + o) % a.shape[axis], axis=axis) for o, wi in enumerate(w))
    return ax(ax(ax(f, 0), 1), 2)


def shells(shape, box, edges):
    kk = [2 * onp.pi * onp.fft.fftfreq(shape[i], box / shape[i]) for i in range(2)] + [2 * onp.pi * onp.fft.rfftfreq(shape[2], box / shape[2])]
    km = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
    idx = onp.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
    n = len(edges) - 1
    P = lambda A, B: onp.bincount(idx[ok], (w * (A * onp.conj(B)).real)[ok], n)
    kc = onp.bincount(idx[ok], (w * km)[ok], n) / onp.maximum(onp.bincount(idx[ok], w[ok], n), 1)
    return P, kc


def onept(d):
    s = d.std()
    return dict(sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()), min=float(d.min()))


def main(tags, labs, true_tag):
    ta, tb = tags.split(","); la, lb = labs.split(",")
    F = [onp.load(RUNS / f"snapshot_post_{t}" / "final_fields.npz") for t in (ta, tb)]
    ms = [f["m"].astype(onp.float64) for f in F]; ms = [m / m.mean() - 1 for m in ms]
    dls = [f["dL"].astype(onp.float64) for f in F]
    TF = onp.load(RUNS / f"snapshot_post_{true_tag}" / "truefwd_fields.npz")
    dlt = TF["dL"].astype(onp.float64); mt = TF["m"].astype(onp.float64); mt = mt / mt.mean() - 1
    rec = dict(tags=[ta, tb], labels=[la, lb], true_tag=true_tag, iterations=[int(f["it"]) for f in F])
    # absolute checks, model grid, whole box
    rec["onepoint_model_grid"] = {la: onept(ms[0]), lb: onept(ms[1]), "forward(true IC)": onept(mt)}
    for k_, v in rec["onepoint_model_grid"].items():
        log(f"[diff] {k_:20s} evolved delta: sigma {v['sigma']:.3f} skew {v['skew']:+.2f} max {v['max']:.1f}")
    # ---- matter on the cube (3.906 lattice) vs the Abacus truth
    cs = [coarse(m) for m in ms]
    if os.environ.get("TD_TRUTH"):                      # 7.48: abacus_cube_truth.py output on the model's own nodes (Abacus axes)
        T = onp.load(os.environ["TD_TRUTH"])
        tr1, tr2 = (coarse(T[k].transpose(0, 2, 1).astype(onp.float64)) for k in ("h1", "h2"))
    else:
        T = onp.load(RUNS / "abacus_lrg_cube_map" / "truth_cube.npz")
        tr1, tr2 = (T[k].transpose(0, 2, 1).astype(onp.float64) for k in ("h1", "h2"))
    edges = onp.array([0.013, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8])
    P, kc = shells(cs[0].shape, 128 * DXC, edges)
    A, B, T1, T2 = (onp.fft.rfftn(x) for x in (cs[0], cs[1], tr1, tr2))
    Ptt = P(T1, T2)
    Paa, Pbb, Pab = P(A, A), P(B, B), P(A, B)
    Pat, Pbt = 0.5 * (P(A, T1) + P(A, T2)), 0.5 * (P(B, T1) + P(B, T2))
    m = dict(k=kc.tolist(), r_ab=(Pab / onp.sqrt(Paa * Pbb)).tolist(),
             Pdiff_over_Ptt=((Paa + Pbb - 2 * Pab) / Ptt).tolist(),
             Perr_a_over_Ptt=((Paa - 2 * Pat + Ptt) / Ptt).tolist(), Perr_b_over_Ptt=((Pbb - 2 * Pbt + Ptt) / Ptt).tolist(),
             r_a=(Pat / onp.sqrt(Paa * Ptt)).tolist(), r_b=(Pbt / onp.sqrt(Pbb * Ptt)).tolist(),
             T_a=(Pat / Ptt).tolist(), T_b=(Pbt / Ptt).tolist(), A_ab=onp.sqrt(Pbb / Paa).tolist())
    rec["matter_cube"] = m
    # ---- real space, 7.8 Mpc/h smoothed, inside vs outside the footprint (a diagnostic, not an accuracy claim)
    if FPN:
        lo, hi = ((v - M0) // 2 for v in FPN)
        ER = int(os.environ.get("TD_ERODE", 0))           # score only cells >= ER coarse cells inside the footprint face
        lo, hi = lo + ER, hi - ER
        ins = onp.zeros(cs[0].shape, bool); ins[lo:hi, lo:hi, lo:hi] = True
        sa, sb, st_ = (gaussian_filter(x, 7.8 / DXC, mode="wrap") for x in (cs[0], cs[1], 0.5 * (tr1 + tr2)))
        cc = lambda x, y, k: float(onp.corrcoef(x[k], y[k])[0, 1])
        rec["realspace_R7.8"] = {nm: dict(r_ab=cc(sa, sb, k_), r_a=cc(sa, st_, k_), r_b=cc(sb, st_, k_))
                                 for nm, k_ in (("footprint", ins), ("outside", ~ins))}
        for nm, v in rec["realspace_R7.8"].items():
            log(f"[diff] real space R 7.8, {nm:9s}: r_ab {v['r_ab']:.3f}  r({la}, truth) {v['r_a']:.3f}  r({lb}, truth) {v['r_b']:.3f}")
        # k-resolved INSIDE the footprint without FFT-ing a crop: band-pass every field over the WHOLE periodic box (sharp
        # k shell), then the real-space second moments over the footprint cells. Outside, both MAPs carry the same seeded
        # prior draw (r_ab ~ 1 there by construction), so whole-box spectra measure the shared draw, not the tracers.
        be = onp.array([0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8])

        def bands(fields, n, box, inside):
            kk = [2 * onp.pi * onp.fft.fftfreq(n, box / n)] * 2 + [2 * onp.pi * onp.fft.rfftfreq(n, box / n)]
            km = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
            H = [onp.fft.rfftn(f) for f in fields]
            out = []
            for i in range(len(be) - 1):
                w = (km >= be[i]) & (km < be[i + 1])
                out.append([onp.fft.irfftn(h * w, s=(n,) * 3)[inside] for h in H])
            return out

        def stats(bl, two_truths):
            r = dict(k=onp.sqrt(be[1:] * be[:-1]).tolist(), r_ab=[], r_a=[], r_b=[], Pdiff_over_Ptt=[], Perr_a_over_Ptt=[],
                     Perr_b_over_Ptt=[], A_a=[], A_b=[])
            for f in bl:
                a, b = f[0], f[1]
                t1, t2 = (f[2], f[3]) if two_truths else (f[2], f[2])
                tt = float((t1 * t2).mean()); aa, bb = float((a * a).mean()), float((b * b).mean())
                at, bt = 0.5 * float((a * t1).mean() + (a * t2).mean()), 0.5 * float((b * t1).mean() + (b * t2).mean())
                r["r_ab"].append(float((a * b).mean()) / onp.sqrt(aa * bb)); r["r_a"].append(at / onp.sqrt(aa * tt))
                r["r_b"].append(bt / onp.sqrt(bb * tt)); r["Pdiff_over_Ptt"].append(float(((a - b) ** 2).mean()) / tt)
                r["Perr_a_over_Ptt"].append((aa - 2 * at + tt) / tt); r["Perr_b_over_Ptt"].append((bb - 2 * bt + tt) / tt)
                r["A_a"].append(onp.sqrt(aa / tt)); r["A_b"].append(onp.sqrt(bb / tt))
            return r
        rec["matter_footprint"] = stats(bands([cs[0], cs[1], tr1, tr2], 128, 128 * DXC, ins), True)
        cmt = coarse(mt)                                  # the ceiling: forward of the TRUE ICs, same estimator
        cl = stats(bands([cmt, cmt, tr1, tr2], 128, 128 * DXC, ins), True)
        rec["matter_footprint"]["r_truefwd"], rec["matter_footprint"]["A_truefwd"] = cl["r_a"], cl["A_a"]
        f0, f1 = M0 + 2 * lo, M0 + 2 * hi
        insm = onp.zeros(dls[0].shape, bool); insm[f0:f1, f0:f1, f0:f1] = True
        rec["ic_footprint"] = stats(bands([dls[0], dls[1], dlt], dls[0].shape[0], dls[0].shape[0] * DX, insm), False)
        f3_ = lambda v: " ".join(f"{x:6.3f}" for x in v)
        for key in ("matter_footprint", "ic_footprint"):
            v = rec[key]
            log(f"[diff] {key}: k        " + f3_(v["k"]))
            for q in ("r_ab", "r_a", "r_b", "r_truefwd", "Pdiff_over_Ptt", "Perr_a_over_Ptt", "Perr_b_over_Ptt", "A_a", "A_b"):
                if q not in v:
                    continue
                log(f"[diff] {key}: {q:15s} " + f3_(v[q]))
    # ---- linear ICs on the model grid (whole box) vs the true delta_L
    P2, kc2 = shells(dls[0].shape, dls[0].shape[0] * DX, onp.array([0.008, 0.025, 0.058, 0.093, 0.133, 0.18, 0.25, 0.305, 0.4, 0.5, 0.7]))
    LA, LB, LT = (onp.fft.rfftn(x) for x in (dls[0], dls[1], dlt))
    paa, pbb, ptt = P2(LA, LA), P2(LB, LB), P2(LT, LT)
    rec["ic_box"] = dict(k=kc2.tolist(), r_ab=(P2(LA, LB) / onp.sqrt(paa * pbb)).tolist(),
                         r_a=(P2(LA, LT) / onp.sqrt(paa * ptt)).tolist(), r_b=(P2(LB, LT) / onp.sqrt(pbb * ptt)).tolist(),
                         A_a=onp.sqrt(paa / ptt).tolist(), A_b=onp.sqrt(pbb / ptt).tolist())
    f3 = lambda v: " ".join(f"{x:6.3f}" for x in v)
    log("[diff] matter k      " + f3(kc)); log("[diff] r_ab          " + f3(m["r_ab"]))
    log("[diff] P_diff/P_tt   " + f3(m["Pdiff_over_Ptt"]))
    log(f"[diff] P_err/P_tt {la[:6]:6s} " + f3(m["Perr_a_over_Ptt"])); log(f"[diff] P_err/P_tt {lb[:6]:6s} " + f3(m["Perr_b_over_Ptt"]))
    log(f"[diff] r {la[:12]:12s}   " + f3(m["r_a"])); log(f"[diff] r {lb[:12]:12s}   " + f3(m["r_b"]))
    log("[diff] IC k          " + f3(kc2)); log("[diff] IC r_ab       " + f3(rec["ic_box"]["r_ab"]))
    log(f"[diff] IC r {la[:9]:9s}   " + f3(rec["ic_box"]["r_a"])); log(f"[diff] IC r {lb[:9]:9s}   " + f3(rec["ic_box"]["r_b"]))
    # ---- figure: slices (top) and k-resolved panels (bottom)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK})
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.32, wspace=0.28)
    sm = lambda f: gaussian_filter(f, 7.8 / DXC, mode="wrap")
    tm = 0.5 * (tr1 + tr2)
    iz = 64
    sl = [sm(x)[:, :, iz] for x in (tm, cs[0], cs[1])]
    vmax = float(onp.percentile(onp.abs(sl[0]), 99.5))
    ttl = ["Abacus N-body (truth)", f"MAP, {la}", f"MAP, {lb}", f"{lb} $-$ {la}"]
    ext = (0, 500, 0, 500)
    for j, img in enumerate(sl + [sl[2] - sl[1]]):
        a = fig.add_subplot(gs[0, j])
        im = a.imshow(img.T, origin="lower", extent=ext, cmap=cmocean.cm.balance, vmin=-vmax, vmax=vmax)
        a.set_title(ttl[j], fontsize=10); a.set_xlabel("x [Mpc/h]")
        if FPN:
            q0, q1 = ((v - M0) * DX for v in FPN)
            a.plot([q0, q1, q1, q0, q0], [q0, q0, q1, q1, q0], color=INK, lw=1.0, ls="--")
        if j == 0:
            a.set_ylabel("Abacus z (LOS) [Mpc/h]")
        else:
            a.set_yticklabels([])
    cb = fig.colorbar(im, ax=fig.axes[:4], fraction=0.015, pad=0.01); cb.set_label(r"$\delta_m$, 7.8 Mpc/h Gaussian", color=INK)
    ax1, ax2 = fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2:])
    if FPN:                                               # the footprint statistics (whole-box ones are the shared prior draw)
        m = dict(rec["matter_footprint"]); kc = onp.asarray(m["k"])
    ax1.plot(kc, m["r_a"], color=COL["a"], lw=2, marker="o", ms=5, mec="white", label=f"{la} vs truth")
    ax1.plot(kc, m["r_b"], color=COL["b"], lw=2, marker="s", ms=5, mec="white", label=f"{lb} vs truth")
    ax1.plot(kc, m["r_ab"], color=COL["ab"], lw=2, ls="--", marker="^", ms=5, mec="white", label=f"{la} vs {lb}")
    if "r_truefwd" in m:
        ax1.plot(kc, m["r_truefwd"], color=MUTED, lw=1.6, ls=":", label="forward of the true ICs (ceiling)")
    ax1.set_ylim(0, 1.02); ax1.set_ylabel(r"$r(k)$, evolved matter")
    ax2.plot(kc, m["Perr_a_over_Ptt"], color=COL["a"], lw=2, marker="o", ms=5, mec="white", label=f"error power, {la}")
    ax2.plot(kc, m["Perr_b_over_Ptt"], color=COL["b"], lw=2, marker="s", ms=5, mec="white", label=f"error power, {lb}")
    ax2.plot(kc, m["Pdiff_over_Ptt"], color=COL["ab"], lw=2, ls="--", marker="^", ms=5, mec="white", label=f"difference power, {lb} $-$ {la}")
    ax2.set_yscale("log"); ax2.set_ylabel(r"$P(k)\,/\,P_{\rm truth}(k)$")
    for a in (ax1, ax2):
        a.set_xscale("log"); a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=8.5, frameon=False)
    fig.suptitle(f"Same {os.environ.get('TD_SAMPLE', 'LRG')} data, same MAP method, two tracers: {la} vs {lb} " + ("(k-resolved: band-passed over the box, moments inside the 250 Mpc/h footprint, dashed)" if FPN else "(whole 500 Mpc/h cube)") + "; slice = cube layer 64",
                 fontsize=11, x=0.01, ha="left", color=INK)
    out = RES / (f"snapshot_tracer_diff_{ta}_vs_{tb}" + (f"_erode{ER}" if FPN and ER else ""))
    fig.savefig(FIG / (out.name + ".png"), dpi=140, bbox_inches="tight")
    Path(str(out) + ".json").write_text(json.dumps(rec, indent=1))
    log(f"[diff] -> {FIG / out.name}.png, {out}.json")


if __name__ == "__main__":
    main(*sys.argv[1:4])
