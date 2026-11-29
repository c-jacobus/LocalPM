"""FoF haloes with and without the pair correction, against Quijote (2026-11-19, user: "also show me FoF halos with and without";
P3M_HALO_CORRECTION_DESIGN.md sec 12). Top: a 150 x 150 x 20 Mpc/h slab around the most massive truth halo, the particles' projected
density in grey and every FoF halo (b = 0.2, >= 15 particles) whose centre lies in the slab as a circle of radius R_200m(M). Bottom:
the cumulative mass function n(>M) / truth and the matched-halo median mass ratio (pp_hmf.matched), per run.
Catalogues: pp_hmf.py fof512 <tag> <pos file> (cached in hyppm_runs/halo_collapse); truth = the HC2 cache (Quijote disp_z0.0).

    python pp_halo_slice.py <name> <label:tag> [<label:tag> ...]      tag = truth | a pp_hmf tag (positions pp_fast/pos_<tag minus ppfast_>.npy)
    -> code-comp/pp_halo_slice_<name>.{pdf,png}, results/pp_halo_slice_<name>.json
"""
import json
import sys
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
POS = Path("/pscratch/sd/c/cjacobus/hyppm_runs/pp_fast")
QDIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
BOX, RES = 1000.0, 512
DX = BOX / RES
OMEGA_M = 0.3175
RHO_M = 2.7754e11 * OMEGA_M
M_P = RHO_M * DX ** 3
N_MIN = 15
M_CUM = 10.0 ** onp.arange(12.9, 15.31, 0.1)


def positions(tag):
    if tag == "truth":
        d = onp.load(QDIR / "disp_z0.0.npy", mmap_mode="r")
        i = onp.arange(RES, dtype=onp.float32) * DX
        q = onp.stack(onp.meshgrid(i, i, i, indexing="ij"), -1)
        return onp.mod(q + onp.asarray(d, onp.float32), BOX).reshape(-1, 3)
    x = onp.load(POS / f"pos_{tag.replace('ppfast_', '')}.npy", mmap_mode="r")
    return onp.mod(onp.asarray(x[..., :3], onp.float32), BOX).reshape(-1, 3)


def catalogue(tag):
    gid = onp.load(CACHE / ("fof_group_id_quijote_true_res512_blink0.2.npy" if tag == "truth" else f"fof_group_id_pp_{tag}_res512_blink0.2.npy"))
    x = positions(tag)
    n = onp.bincount(gid)
    keep = n >= N_MIN
    sel = keep[gid]
    g, xs = gid[sel], x[sel].astype(onp.float64)
    _, first = onp.unique(g, return_index=True)
    ref = onp.zeros((len(n), 3)); ref[g[first]] = xs[first]
    dlt = xs - ref[g]
    dlt -= BOX * onp.round(dlt / BOX)                          # periodic: offsets from one member, wrapped
    cen = onp.stack([onp.bincount(g, weights=dlt[:, a], minlength=len(n)) for a in range(3)], -1) / onp.maximum(n, 1)[:, None] + ref
    cen = onp.mod(cen, BOX)
    ids = onp.nonzero(keep)[0]
    return dict(gid=gid, n=n, cen=cen[ids], m=n[ids] * M_P, x=x)


def matched_ratio(gt, gm, ct, cm):
    sel = ct[gt] >= N_MIN
    key = gt[sel].astype(onp.int64) * len(cm) + gm[sel]
    uk, cnt = onp.unique(key, return_counts=True)
    tg, mg = uk // len(cm), uk % len(cm)
    order = onp.lexsort((-cnt, tg))
    tg, mg = tg[order], mg[order]
    first = onp.r_[True, tg[1:] != tg[:-1]]
    return ct[tg[first]], cm[mg[first]]


def main():
    name = sys.argv[2 - 1 + 0] if False else sys.argv[1]
    runs = [a.split(":", 1) for a in sys.argv[2:]]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    plt.rcParams.update({"axes.labelsize": 12, "axes.titlesize": 11, "legend.fontsize": 9, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    RED = "#c8102e"
    cats = {}
    for lab, tag in runs:
        print("catalogue", tag, flush=True)
        cats[tag] = catalogue(tag)
    tr = cats.get("truth") or catalogue("truth")
    c0 = tr["cen"][onp.argmax(tr["m"])]
    half, slab = 75.0, 10.0
    lo = c0 - onp.array([half, half, slab])
    nc = len(runs)
    fig = plt.figure(figsize=(3.0 * nc, 6.6), dpi=250)
    gs = fig.add_gridspec(2, nc, height_ratios=(1.0, 0.85), hspace=0.32, wspace=0.08)
    out = dict(centre=c0.tolist(), slab=[2 * half, 2 * half, 2 * slab], n_min=N_MIN, m_p=M_P, runs={})
    greys = ["k", RED, RED, "#5b8bd9", "#5b8bd9", "0.4", "0.6", "#2a9d8f", "#e9c46a"]
    lss = ["-", "-", (0, (4, 2)), "-", (0, (4, 2)), "-", (0, (4, 2)), "-", (0, (4, 2))]
    gb = gs[1, :].subgridspec(1, 2, wspace=0.28)
    axc = fig.add_subplot(gb[0, 0])
    axm = fig.add_subplot(gb[0, 1])
    for i, (lab, tag) in enumerate(runs):
        C = cats[tag]
        ax = fig.add_subplot(gs[0, i])
        d = onp.mod(C["x"] - lo + BOX / 2, BOX) - BOX / 2           # slab frame, periodic
        s = (d[:, 0] >= 0) & (d[:, 0] < 2 * half) & (d[:, 1] >= 0) & (d[:, 1] < 2 * half) & (d[:, 2] >= 0) & (d[:, 2] < 2 * slab)
        H, _, _ = onp.histogram2d(d[s, 0], d[s, 1], bins=300, range=[[0, 2 * half], [0, 2 * half]])
        ax.imshow(onp.log10(1 + H.T), origin="lower", extent=[0, 2 * half, 0, 2 * half], cmap="Greys", vmin=0, vmax=onp.log10(1 + H.max()) * 0.9)
        dc = onp.mod(C["cen"] - lo + BOX / 2, BOX) - BOX / 2
        sc = (dc[:, 0] >= 0) & (dc[:, 0] < 2 * half) & (dc[:, 1] >= 0) & (dc[:, 1] < 2 * half) & (dc[:, 2] >= 0) & (dc[:, 2] < 2 * slab)
        r200 = (3 * C["m"][sc] / (4 * onp.pi * 200 * RHO_M)) ** (1 / 3)
        col = "k" if tag == "truth" else greys[i % len(greys)]
        for (px, py), rr in zip(dc[sc, :2], r200):
            ax.add_patch(Circle((px, py), rr, fill=False, lw=0.6, ec=RED if tag != "truth" else "#1f5fbf"))
        ax.set_xlim(0, 2 * half); ax.set_ylim(0, 2 * half); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{lab}\n{int(sc.sum())} haloes in slab", fontsize=9.5)
        # cumulative mass function and matched mass
        cum = onp.array([(C["m"] >= m).sum() for m in M_CUM], float)
        cum_t = onp.array([(tr["m"] >= m).sum() for m in M_CUM], float)
        rec = dict(n_halos=int(len(C["m"])), cum=cum.tolist())
        if tag != "truth":
            ok = cum_t > 20
            axc.semilogx(M_CUM[ok], cum[ok] / cum_t[ok], color=greys[i % len(greys)], ls=lss[i % len(lss)], lw=1.6, label=lab)
            nt, nm = matched_ratio(tr["gid"], C["gid"], tr["n"], C["n"])
            edges = onp.geomspace(N_MIN, 3000, 10)
            mid = onp.sqrt(edges[1:] * edges[:-1]) * M_P
            med = onp.array([onp.median(nm[(nt >= a) & (nt < b)] / nt[(nt >= a) & (nt < b)]) if ((nt >= a) & (nt < b)).sum() > 10 else onp.nan
                             for a, b in zip(edges[:-1], edges[1:])])
            axm.semilogx(mid, med, color=greys[i % len(greys)], ls=lss[i % len(lss)], lw=1.6, label=lab)
            rec.update(cum_ratio=(cum / onp.maximum(cum_t, 1)).tolist(), matched_m=mid.tolist(), matched_median_ratio=med.tolist())
        out["runs"][lab] = rec
    for ax, yl, t in ((axc, r"$n(>M)\,/\,n_{\rm Quijote}(>M)$", "Cumulative FoF mass function"),
                      (axm, r"median $M_{\rm model}/M_{\rm Quijote}$", "Matched-halo mass")):
        ax.axhline(1.0, color="k", alpha=0.35, lw=0.8)
        ax.set_xlabel(r"$M\ [h^{-1}M_\odot]$"); ax.set_ylabel(yl); ax.set_title(t, loc="left")
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axc.set_ylim(0, 1.2); axm.set_ylim(0, 1.2)
    axc.legend(loc="lower right", frameon=False, fontsize=8.5)
    for ext in ("pdf", "png"):
        plt.savefig(REPO / "code-comp" / f"pp_halo_slice_{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    (REPO / "results" / f"pp_halo_slice_{name}.json").write_text(json.dumps(out, indent=1))
    print("saved", REPO / "code-comp" / f"pp_halo_slice_{name}.png")


if __name__ == "__main__":
    main()
