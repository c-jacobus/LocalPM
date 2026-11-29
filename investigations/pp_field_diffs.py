"""Per-particle and per-halo differences against Quijote at the field level (2026-11-20, user: "chase down per-particle and per halo
differences at field level"; P3M_HALO_CORRECTION_DESIGN.md sec 13.2). Same particles (lattice-indexed: Quijote disp_z0 and the harness's
QH_SAVE_POS files), same FoF (b = 0.2, >= 15 particles, pp_hmf.py catalogues).

Per particle: |x_model - x_true| (periodic), split by the particle's TRUTH environment -- field (in no truth halo), haloes of N 15-45 /
45-152 / 152-456 / 456-1520 / > 1520 -- median, 84th percentile, fraction within 1 Mpc/h (the halo scale at 1e13).
Per halo (every truth halo >= 15 particles, matched to the model group holding the plurality of its particles):
  * mass ratio M_model / M_true: median and 16-84%;
  * centre offset |c_model - c_true| (centres of mass of the two groups) in units of the truth R_200m;
  * membership: overlap / N_true (completeness) and overlap / N_model (purity);
  * the truth halo's OWN particles in the model: their rms radius about their own centre over the truth value (r_rms ratio = collapse
    depth: < 1 too concentrated, > 1 puffed / not collapsed), and their centre's offset.
    python pp_field_diffs.py <name> <label:tag> [...]      tag = pp_hmf tag (positions pp_fast/pos_<tag minus ppfast_>.npy)
    -> results/pp_field_diffs_<name>.json, code-comp/pp_field_diffs_<name>.{pdf,png}
"""
import json
import sys
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pp_halo_slice as HS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BOX = HS.BOX
NB = [(15, 45), (45, 152), (152, 456), (456, 1520), (1520, 10 ** 9)]
NB_LAB = ["15-45", "45-152", "152-456", "456-1520", "$>$1520"]


def wrap(d):
    return d - BOX * onp.round(d / BOX)


def group_moments(gid, x, n, ids):
    """centre (periodic, about one member) and rms radius of the groups `ids` (sizes n)."""
    sel = onp.isin(gid, ids)
    g, xs = gid[sel], x[sel].astype(onp.float64)
    _, first = onp.unique(g, return_index=True)
    ref = onp.zeros((len(n), 3)); ref[g[first]] = xs[first]
    d = wrap(xs - ref[g])
    c = onp.stack([onp.bincount(g, weights=d[:, a], minlength=len(n)) for a in range(3)], -1) / onp.maximum(n, 1)[:, None]
    r2 = onp.bincount(g, weights=((d - c[g]) ** 2).sum(-1), minlength=len(n)) / onp.maximum(n, 1)
    return onp.mod(c + ref, BOX), onp.sqrt(r2)


def main():
    name = sys.argv[1]
    runs = [a.split(":", 1) for a in sys.argv[2:]]
    tr = HS.catalogue("truth")
    gt, nt_all, xt = tr["gid"], tr["n"], tr["x"]
    halo_t = nt_all >= HS.N_MIN
    ids_t = onp.nonzero(halo_t)[0]
    ct, rt = group_moments(gt, xt, nt_all, ids_t)
    R200 = (3 * nt_all * HS.M_P / (4 * onp.pi * 200 * HS.RHO_M)) ** (1 / 3)
    env = onp.full(len(gt), -1, onp.int8)                        # -1 field, else the truth halo's N bin
    ng = nt_all[gt]
    for b, (lo, hi) in enumerate(NB):
        env[(ng >= lo) & (ng < hi)] = b
    out = dict(n_min=HS.N_MIN, bins=NB_LAB, runs={})
    for lab, tag in runs:
        print("run", tag, flush=True)
        C = HS.catalogue(tag)
        gm, nm_all, xm = C["gid"], C["n"], C["x"]
        dx = onp.linalg.norm(wrap(xm.astype(onp.float64) - xt), axis=-1)
        rec = dict(particle={}, halo={})
        for b, nm_ in [(-1, "field")] + list(enumerate(NB_LAB)):
            s = env == b
            rec["particle"][nm_] = dict(n=int(s.sum()), median=float(onp.median(dx[s])), p84=float(onp.percentile(dx[s], 84)),
                                        frac_lt1=float((dx[s] < 1.0).mean()), rms=float(onp.sqrt((dx[s] ** 2).mean())))
        # matching: for every truth halo the plurality model group
        sel = halo_t[gt]
        key = gt[sel].astype(onp.int64) * len(nm_all) + gm[sel]
        uk, cnt = onp.unique(key, return_counts=True)
        tg, mg = uk // len(nm_all), uk % len(nm_all)
        order = onp.lexsort((-cnt, tg))
        tg, mg, cnt = tg[order], mg[order], cnt[order]
        first = onp.r_[True, tg[1:] != tg[:-1]]
        T, Mg, O = tg[first], mg[first], cnt[first]
        # model group moments for matched groups that are haloes; the truth halo's own particles in the model
        cm, _ = group_moments(gm, xm, nm_all, onp.unique(Mg[nm_all[Mg] >= HS.N_MIN]))
        cown, rown = group_moments(gt, xm, nt_all, ids_t)            # truth membership, model positions
        for b, (lo, hi) in enumerate(NB):
            s = (nt_all[T] >= lo) & (nt_all[T] < hi)
            ok = s & (nm_all[Mg] >= HS.N_MIN)
            mr = nm_all[Mg[s]] / nt_all[T[s]]
            off = onp.linalg.norm(wrap(cm[Mg[ok]] - ct[T[ok]]), axis=-1) / R200[T[ok]]
            offo = onp.linalg.norm(wrap(cown[T[s]] - ct[T[s]]), axis=-1) / R200[T[s]]
            rr = rown[T[s]] / onp.maximum(rt[T[s]], 1e-9)
            rec["halo"][NB_LAB[b]] = dict(
                n=int(s.sum()), mass_ratio_median=float(onp.median(mr)), mass_ratio_p16=float(onp.percentile(mr, 16)),
                mass_ratio_p84=float(onp.percentile(mr, 84)), found=float(ok.sum() / max(s.sum(), 1)),
                centre_offset_over_R200_median=float(onp.median(off)) if ok.any() else None,
                centre_offset_over_R200_p84=float(onp.percentile(off, 84)) if ok.any() else None,
                completeness_median=float(onp.median(O[s] / nt_all[T[s]])), purity_median=float(onp.median(O[ok] / nm_all[Mg[ok]])) if ok.any() else None,
                own_particles_centre_offset_over_R200_median=float(onp.median(offo)),
                own_particles_rms_radius_ratio_median=float(onp.median(rr)), own_particles_rms_radius_ratio_p16=float(onp.percentile(rr, 16)),
                own_particles_rms_radius_ratio_p84=float(onp.percentile(rr, 84)))
        out["runs"][lab] = rec
        P, H = rec["particle"], rec["halo"]
        print(f"  particles: |dx| median field {P['field']['median']:.2f} / haloes " + " ".join(f"{P[k]['median']:.2f}" for k in NB_LAB)
              + " Mpc/h; within 1 Mpc/h field " + f"{P['field']['frac_lt1']:.2f} / " + " ".join(f"{P[k]['frac_lt1']:.2f}" for k in NB_LAB), flush=True)
        for k in NB_LAB:
            h = H[k]
            print(f"  haloes N {k:>8s}: found {h['found']:.3f}, M ratio {h['mass_ratio_median']:.3f} [{h['mass_ratio_p16']:.2f}, {h['mass_ratio_p84']:.2f}], "
                  f"centre offset / R200 {h['centre_offset_over_R200_median']:.3f} (84% {h['centre_offset_over_R200_p84']:.2f}), completeness {h['completeness_median']:.2f}, "
                  f"purity {h['purity_median']:.2f}; own particles: r_rms ratio {h['own_particles_rms_radius_ratio_median']:.3f} "
                  f"[{h['own_particles_rms_radius_ratio_p16']:.2f}, {h['own_particles_rms_radius_ratio_p84']:.2f}], centre {h['own_particles_centre_offset_over_R200_median']:.3f}", flush=True)
    (REPO / "results" / f"pp_field_diffs_{name}.json").write_text(json.dumps(out, indent=1))
    plot(name, out)


def plot(name, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    plt.rcParams.update({"axes.labelsize": 12, "axes.titlesize": 11, "legend.fontsize": 8.5, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    cols = ["0.55", "#5b8bd9", "#c8102e", "#e07a1f", "0.2"]
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.9), dpi=250, gridspec_kw=dict(wspace=0.38))
    x = onp.arange(len(NB_LAB) + 1)
    xl = ["field"] + NB_LAB
    mnb = [onp.sqrt(lo * min(hi, 5000)) * HS.M_P for lo, hi in NB]
    for i, (lab, rec) in enumerate(out["runs"].items()):
        c = cols[i % len(cols)]
        P, H = rec["particle"], rec["halo"]
        ax[0].plot(x, [P[k]["median"] for k in ["field"] + NB_LAB], "o-", color=c, label=lab, ms=4)
        ax[0].plot(x, [P[k]["p84"] for k in ["field"] + NB_LAB], "o--", color=c, ms=2.5, lw=0.9)
        mr = [H[k]["mass_ratio_median"] for k in NB_LAB]
        ax[1].semilogx(mnb, mr, "o-", color=c, ms=4, label=lab)
        ax[1].fill_between(mnb, [H[k]["mass_ratio_p16"] for k in NB_LAB], [H[k]["mass_ratio_p84"] for k in NB_LAB], color=c, alpha=0.12, lw=0)
        ax[2].semilogx(mnb, [H[k]["centre_offset_over_R200_median"] for k in NB_LAB], "o-", color=c, ms=4)
        ax[2].semilogx(mnb, [H[k]["centre_offset_over_R200_p84"] for k in NB_LAB], "o--", color=c, ms=2.5, lw=0.9)
        ax[3].semilogx(mnb, [H[k]["own_particles_rms_radius_ratio_median"] for k in NB_LAB], "o-", color=c, ms=4)
        ax[3].fill_between(mnb, [H[k]["own_particles_rms_radius_ratio_p16"] for k in NB_LAB], [H[k]["own_particles_rms_radius_ratio_p84"] for k in NB_LAB],
                           color=c, alpha=0.12, lw=0)
    ax[0].set_xticks(x); ax[0].set_xticklabels(xl, rotation=35, fontsize=8.5)
    ax[0].set_ylabel(r"$|\mathbf{x}_{\rm model}-\mathbf{x}_{\rm Quijote}|\ [h^{-1}{\rm Mpc}]$"); ax[0].set_yscale("log")
    ax[0].set_title("Per particle (median; dashed 84%)", loc="left")
    ax[0].set_xlabel("truth environment (halo N)")
    ax[1].set_ylabel(r"$M_{\rm model}/M_{\rm Quijote}$"); ax[1].set_title("Matched halo mass (16-84%)", loc="left"); ax[1].axhline(1, color="k", alpha=0.35, lw=0.8)
    ax[2].set_ylabel(r"centre offset $/\,R_{200m}$"); ax[2].set_title("Halo centre (median; dashed 84%)", loc="left")
    ax[3].set_ylabel(r"$r_{\rm rms}$ ratio (truth members)"); ax[3].set_title("Collapse depth (16-84%)", loc="left"); ax[3].axhline(1, color="k", alpha=0.35, lw=0.8)
    for a in ax[1:]:
        a.set_xlabel(r"$M_{\rm Quijote}\ [h^{-1}M_\odot]$")
    for a in ax:
        a.tick_params(which="both", direction="in", top=True, right=True)
    ax[1].legend(loc="lower right", frameon=False)
    for ext in ("pdf", "png"):
        plt.savefig(REPO / "code-comp" / f"pp_field_diffs_{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    print("saved", REPO / "code-comp" / f"pp_field_diffs_{name}.png")


if __name__ == "__main__":
    main()
