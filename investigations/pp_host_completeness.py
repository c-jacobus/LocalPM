"""Host-halo completeness for DESI-like samples (2026-11-20, user: "figure out what it will take to get the halo population up to 100% for BGS
and LRG hosts on Quijote HR and on abacus"; P3M_HALO_CORRECTION_DESIGN.md sec 13.6).

Catalogues are matched by POSITION, so lattices of any resolution and other halo finders (Abacus CompaSO) compare on one footing. A truth
halo (mass M_t, centre c_t) is FOUND when a model halo (>= 15 particles) has its centre within 2 R_200m(M_t) of c_t; it is found WITH MASS
when the closest-in-log-mass such candidate also has |log10(M_m / M_t)| < log10(1.5). Reported per mass bin and above the host floors:
LRG / BGS-bright hosts M >= 1e13 (and >= 2e13), BGS_ANY hosts M >= 1.3e12 (log M_min 12.13; REALISTIC_HALO_MODEL), plus n(>M) / truth.

  python pp_host_completeness.py cat hrtruth <tag> [frac]                 HR sim 0 snapshot (Gadget, 1024^3) FoF in the cube; frac < 1 = a random
                                                                         subsample (linking length 0.2 of ITS mean spacing, mass N m_p / frac):
                                                                         the ceiling for a lattice with that particle mass
  python pp_host_completeness.py cat model <tag> <pos.npy> <box> <sim>   lattice-indexed model positions (res from the shape), FoF b = 0.2 dx
  python pp_host_completeness.py cat abacus <tag>                        AbacusSummit base c000 ph000 z = 0.2 CompaSO halo_info (N, x_L2com)
  python pp_host_completeness.py cmp <name> <truth tag> <label:tag> ...  -> results/pp_host_completeness_<name>.json, code-comp/..._<name>.{pdf,png}
Catalogues: /pscratch/sd/c/cjacobus/hyppm_runs/host_completeness/cat_<tag>.npz (cen, m, n, m_p, region).
"""
import glob
import os
import json
import sys
import time
from pathlib import Path

import numpy as onp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
CAT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/host_completeness")
RHO_CRIT = 2.77536627e11
OMEGA_M = {"hr0": 0.1755, "abacus": 0.31519, "abacus_sub": 0.31519}
# regions, in each run's own coordinates: HR sim 0 = the pp_hmf cube; Abacus = a (600 Mpc/h)^3 cube of the 2 Gpc/h box (model frame [0, 2000),
# Abacus's own frame [-1000, 1000): shift -1000)
REGION = {"hr0": (100.0, 300.0), "abacus": (700.0, 600.0), "abacus_sub": (760.0, 480.0)}   # abacus_sub: inside the 2048^3 QH_SUB=3:5 cube [750, 1250)^3
PAD = 4.0
N_MIN = 15
ABACUS = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000/halos/z0.200/halo_info"
M_EDGES = 10.0 ** onp.arange(11.8, 15.31, 0.2)
FLOORS = {"BGS_ANY hosts (>= 1.3e12)": 1.3e12, "LRG hosts (>= 1e13)": 1e13, "BGS-bright / LRG core (>= 2e13)": 2e13, ">= 1e14": 1e14}


def in_cube(p, lo, hi):
    return onp.all((p >= lo) & (p < hi), axis=1)


def fof(pos, b):
    t = time.time()
    tree = cKDTree(pos)
    pairs = tree.query_pairs(r=b, output_type="ndarray")
    del tree
    row, col = pairs[:, 0].astype(onp.int32), pairs[:, 1].astype(onp.int32)
    del pairs
    n = pos.shape[0]
    g = coo_matrix((onp.ones(len(row), dtype=onp.int8), (row, col)), shape=(n, n))
    del row, col
    _, gid = connected_components(g, directed=False)
    cnt = onp.bincount(gid)
    cen = onp.stack([onp.bincount(gid, weights=pos[:, a].astype(onp.float64), minlength=len(cnt)) for a in range(3)], 1) / cnt[:, None]
    print(f"  FoF {n} particles, b {b:.3f}: {(cnt >= N_MIN).sum()} groups >= {N_MIN}, {time.time() - t:.0f} s", flush=True)
    return cnt, cen


def save(tag, cen, n, m_p, x0, L):
    keep = (n >= N_MIN) & in_cube(cen, x0, x0 + L)
    CAT.mkdir(parents=True, exist_ok=True)
    onp.savez(CAT / f"cat_{tag}.npz", cen=cen[keep] - x0, m=n[keep] * m_p, n=n[keep], m_p=m_p, L=L, x0=x0)
    print(f"[{tag}] {keep.sum()} haloes in the ({L:.0f} Mpc/h)^3 cube, m_p {m_p:.3e}; >= 1e13: {(n[keep] * m_p >= 1e13).sum()}", flush=True)


def cat_hrtruth(tag, frac=1.0):
    import hdf5plugin  # noqa: F401
    import h5py
    x0, L = REGION["hr0"]
    lo, hi = x0 - PAD, x0 + L + PAD
    rng = onp.random.default_rng(7)
    parts = []
    for f in sorted(glob.glob("/pscratch/sd/c/cjacobus/Quijote/latin_hypercube_HR/0/snapdir_004/snap_004.*.hdf5")):
        with h5py.File(f, "r") as h:
            p = h["PartType1/Coordinates"][:] / 1000.0
        p = p[in_cube(p, lo, hi)].astype(onp.float32)
        if frac < 1:
            p = p[rng.uniform(size=len(p)) < frac]
        parts.append(p)
    pos = onp.concatenate(parts)
    dx = 1000.0 / 1024 / frac ** (1 / 3)
    n, cen = fof(pos, 0.2 * dx)
    save(tag, cen, n, OMEGA_M["hr0"] * RHO_CRIT * (1000.0 / 1024) ** 3 / frac, x0, L)


def cat_model(tag, path, box, sim):
    box = float(box)
    x = onp.load(path, mmap_mode="r")
    res = x.shape[0]
    dx = float(os.environ.get("HC_DX", box / res))             # HC_DX: a QH_SUB position file holds a sub-cube of a finer lattice
    x0, L = REGION[sim]
    lo, hi = x0 - PAD, x0 + L + PAD
    parts = []
    for i in range(0, res, 64):
        p = onp.mod(onp.ascontiguousarray(x[i:i + 64][..., :3]).reshape(-1, 3), box)
        parts.append(p[in_cube(p, lo, hi)].astype(onp.float32))
    pos = onp.concatenate(parts)
    n, cen = fof(pos, 0.2 * dx)
    save(tag, cen, n, OMEGA_M[sim] * RHO_CRIT * dx ** 3, x0, L)


def cat_abacus(tag):
    from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
    x0, L = REGION["abacus"]
    lo, hi = x0 - 1000.0, x0 - 1000.0 + L
    cens, ns = [], []
    m_p = None
    for f in sorted(glob.glob(f"{ABACUS}/halo_info_*.asdf")):
        c = CompaSOHaloCatalog(f, fields=["N", "x_L2com"], cleaned=False, subsamples=False)
        m_p = float(c.header["ParticleMassHMsun"])
        cen = onp.asarray(c.halos["x_L2com"], onp.float64)
        n = onp.asarray(c.halos["N"], onp.int64)
        k = in_cube(cen, lo, hi) & (n * m_p >= 3e11)
        cens.append(cen[k]); ns.append(n[k])
    cen = onp.concatenate(cens) - (x0 - 1000.0)
    n = onp.concatenate(ns)
    CAT.mkdir(parents=True, exist_ok=True)
    onp.savez(CAT / f"cat_{tag}.npz", cen=cen, m=n * m_p, n=n, m_p=m_p, L=L, x0=x0)
    print(f"[{tag}] {len(n)} CompaSO haloes >= 3e11 in the ({L:.0f} Mpc/h)^3 cube, m_p {m_p:.3e}; >= 1e13: {(n * m_p >= 1e13).sum()}", flush=True)


def load(tag):
    d = onp.load(CAT / f"cat_{tag}.npz")
    out = {k: d[k] for k in d.files}
    # HC_REGION="x0,L" (13.9): cut any catalogue to a sub-cube (model frame); catalogues without a stored origin are Abacus (700) or HR (100)
    if os.environ.get("HC_REGION"):
        x0n, Ln = (float(v) for v in os.environ["HC_REGION"].split(","))
        x0o = float(out.get("x0", 700.0 if ("ab" in tag) else 100.0))
        c = out["cen"] + x0o - x0n
        k = onp.all((c >= 0) & (c < Ln), axis=1)
        out = dict(out, cen=c[k], m=out["m"][k], n=out["n"][k], L=Ln, x0=x0n)
    # HC_WARREN=1 (2026-11-20, user: "for small < 64 particle count halos they tend to converge from above"): the Warren et al. 2006 FoF
    # finite-sampling correction N -> N (1 - N^-0.6) on every FoF catalogue (not on CompaSO): 20% at 15 particles, 8% at 64
    if os.environ.get("HC_WARREN", "0") == "1" and "abacus_truth" not in tag:
        n = out["n"].astype(float)
        out["m"] = out["m"] * (1.0 - n ** -0.6)
    return out


def compare(T, Mo, omega_m, n_req=N_MIN):
    r200 = (3 * T["m"] / (4 * onp.pi * 200 * omega_m * RHO_CRIT)) ** (1 / 3)
    tree = cKDTree(Mo["cen"])
    cand = tree.query_ball_point(T["cen"], 2.0 * r200)
    found = onp.zeros(len(T["m"]), bool); ratio = onp.full(len(T["m"]), onp.nan)
    for i, c in enumerate(cand):
        if c:
            lr = onp.log10(Mo["m"][c] / T["m"][i])
            ok = Mo["n"][c] >= n_req
            if ok.any():
                lr = onp.where(ok, lr, onp.inf)
                j = onp.argmin(onp.abs(lr))
                found[i] = True; ratio[i] = 10 ** lr[j]
    with_mass = found & (onp.abs(onp.log10(onp.where(found, ratio, 1.0))) < onp.log10(1.5))
    return found, with_mass, ratio


def cmp(name, ttag, runs):
    sim = "abacus" if "abacus" in ttag else "hr0"
    om = OMEGA_M[sim]
    T = load(ttag)
    out = dict(truth=ttag, region=REGION[sim], m_edges=M_EDGES.tolist(), n_truth=onp.histogram(T["m"], M_EDGES)[0].tolist(), runs={})
    for lab, tag in runs:
        Mo = load(tag)
        # HC_MSCALE (13.6): one fixed FoF(b = 0.2) -> other-finder mass conversion applied to every model (Abacus CompaSO: 1.36, the
        # matched median ratio of the best-converged run at >= 1e14, flat at 1.33-1.37 over 1e13-5e14)
        Mo["m"] = Mo["m"] / float(os.environ.get("HC_MSCALE", 1.0))
        f, fm, rat = compare(T, Mo, om)
        b = onp.digitize(T["m"], M_EDGES) - 1
        rec = dict(tag=tag, m_p=float(Mo["m_p"]), m_floor=float(N_MIN * Mo["m_p"]),
                   found=[float(f[b == i].mean()) if (b == i).sum() >= 10 else None for i in range(len(M_EDGES) - 1)],
                   found_mass=[float(fm[b == i].mean()) if (b == i).sum() >= 10 else None for i in range(len(M_EDGES) - 1)],
                   median_ratio=[float(onp.nanmedian(rat[(b == i) & f])) if ((b == i) & f).sum() >= 10 else None for i in range(len(M_EDGES) - 1)],
                   cum_ratio=[float((Mo["m"] >= m).sum() / max((T["m"] >= m).sum(), 1)) for m in M_EDGES], floors={})
        for fl, m0 in FLOORS.items():
            s = T["m"] >= m0
            rec["floors"][fl] = dict(n=int(s.sum()), found=float(f[s].mean()), found_mass=float(fm[s].mean()),
                                     n_ratio=float((Mo["m"] >= m0).sum() / max(s.sum(), 1)))
        # 13.8 item 5: the production-code standard -- the counterpart must hold >= 50 particles (Abacus / DESI target; HACC compares >= 100)
        f50, fm50, _ = compare(T, Mo, om, n_req=50)
        rec["m50"] = float(50 * Mo["m_p"])
        rec["floors50"] = {fl: dict(found=float(f50[T["m"] >= m0].mean()), found_mass=float(fm50[T["m"] >= m0].mean())) for fl, m0 in FLOORS.items()}
        out["runs"][lab] = rec
        print(f"{'':34s} >= 50 p (m50 {rec['m50']:.1e}): " + "; ".join(f"{fl.split(' (')[0]} found {v['found']:.3f} / w. mass {v['found_mass']:.3f}"
                                                         for fl, v in rec["floors50"].items()), flush=True)
        print(f"{lab:34s} m_p {Mo['m_p']:.2e}: " + "; ".join(f"{fl.split(' (')[0]} found {v['found']:.3f} / w. mass {v['found_mass']:.3f} / n {v['n_ratio']:.2f}"
                                                         for fl, v in rec["floors"].items()), flush=True)
    (REPO / "results" / f"pp_host_completeness_{name}.json").write_text(json.dumps(out, indent=1))
    plot(name, out)


def plot(name, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    plt.rcParams.update({"axes.labelsize": 12, "axes.titlesize": 11, "legend.fontsize": 8.5, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    me = onp.asarray(out["m_edges"]); mc = onp.sqrt(me[1:] * me[:-1])
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.1), dpi=250, gridspec_kw=dict(wspace=0.3))
    cols = ["0.55", "#5b8bd9", "#c8102e", "#e07a1f", "#2a9d8f", "0.15", "#8e44ad", "#b8860b"]
    for i, (lab, r) in enumerate(out["runs"].items()):
        c = cols[i % len(cols)]
        ls = (0, (1.5, 1.5)) if "ceiling" in lab else "-"
        for a, key in ((ax[0], "found"), (ax[1], "found_mass")):
            y = onp.array([onp.nan if v is None else v for v in r[key]], float)
            ok = mc >= r["m_floor"]
            a.semilogx(mc[ok], y[ok], color=c, ls=ls, lw=1.6, label=lab)
        y = onp.array(r["cum_ratio"], float)
        ok = (me >= r["m_floor"]) & (onp.cumsum(out["n_truth"][::-1])[::-1].tolist() + [0] > onp.zeros(len(me)))
        ax[2].semilogx(me[ok], y[ok], color=c, ls=ls, lw=1.6)
    for a in ax:
        a.axhline(1.0, color="k", alpha=0.35, lw=0.8)
        for m0 in (1.3e12, 1e13):
            a.axvline(m0, color="k", alpha=0.2, lw=0.8, ls=":")
        a.set_xlabel(r"$M_{\rm truth}\ [h^{-1}M_\odot]$"); a.tick_params(which="both", direction="in", top=True, right=True)
    ax[0].set_ylabel("fraction of truth haloes found"); ax[0].set_ylim(0, 1.05); ax[0].set_title("Found (centre within $2R_{200m}$)", loc="left")
    ax[1].set_ylabel("found with mass within 1.5x"); ax[1].set_ylim(0, 1.05); ax[1].set_title("Found with the right mass", loc="left")
    ax[2].set_ylabel(r"$n(>M)/n_{\rm truth}(>M)$"); ax[2].set_ylim(0, 1.4); ax[2].set_title("Cumulative abundance", loc="left")
    ax[0].legend(loc="lower right", frameon=False)
    for ext in ("pdf", "png"):
        plt.savefig(REPO / "code-comp" / f"pp_host_completeness_{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    print("saved", REPO / "code-comp" / f"pp_host_completeness_{name}.png")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cat":
        kind, tag = sys.argv[2], sys.argv[3]
        if kind == "hrtruth":
            cat_hrtruth(tag, float(sys.argv[4]) if len(sys.argv) > 4 else 1.0)
        elif kind == "model":
            cat_model(tag, sys.argv[4], sys.argv[5], sys.argv[6])
        elif kind == "abacus":
            cat_abacus(tag)
    elif mode == "cmp":
        cmp(sys.argv[2], sys.argv[3], [a.split(":", 1) for a in sys.argv[4:]])
