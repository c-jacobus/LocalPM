"""Figure for P3M_HALO_CORRECTION_DESIGN.md sec 10.9: FoF halo mass function of the Phase 0 pair correction and the record's 2x mesh
against Quijote, fid512 (dx = 1.95, full box) and HR sim 0 (dx = 0.98, (300 Mpc/h)^3 sub-volume), as the ratio of differential counts to
the truth per quarter-dex bin, plus the matched-halo mass ratio at fid512. Reads results/pp_hmf_{fid512,hr0}.json, writes figures/pp_hmf.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
BLK, GRY, BLU, ORG = "#1f1f1f", "#8a8982", "#2a78d6", "#eb6834"
STYLE = {   # tag -> (label, colour, linestyle, marker)
    "fid512_base": ("1x mesh, convf: production baseline", BLK, "-", "o"),
    "fid512_pp_m1_e0.6": ("pair corr. eps 0.6 Mpc/h, M = 1, halo window", BLU, "-", "o"),
    "fid512_pp_m4_e0.3": ("pair corr. eps 0.3 Mpc/h, M = 4, halo window", BLU, "--", "s"),
    "fid512_pp_m1_e0.6_none": ("pair corr. eps 0.6, M = 1, all pairs", BLU, ":", "^"),
    "fid512_mf2_local": ("2x mesh, 12 steps", ORG, "-", "o"),
    "fid512_mf2_np24_local": ("2x mesh, 24 steps", ORG, "--", "s"),
    "hr0_base": ("1x mesh, convf: production baseline", BLK, "-", "o"),
    "hr0_pp_m1_e0.3": ("pair corr. eps 0.3 Mpc/h, M = 1, halo window", BLU, "-", "o"),
    "hr0_mf2_np24_local": ("2x mesh, 24 steps", ORG, "--", "s"),
}


def ratio_curve(rec, truth, edges, n_min_mass):
    lo, hi = onp.asarray(edges[:-1]), onp.asarray(edges[1:])
    m = onp.sqrt(lo * hi)
    d, t = onp.asarray(rec["diff"], float), onp.asarray(truth["diff"], float)
    ok = (t >= 20) & (lo >= n_min_mass * 0.999)
    return m[ok], d[ok] / t[ok], t[ok]


fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6))
panels = []
for j, (fn, title, truth_key) in enumerate([("pp_hmf_fid512.json", "Quijote fiducial 512$^3$, dx = 1.95 Mpc/h, full box", "truth"),
                                             ("pp_hmf_hr0.json", "Quijote HR sim 0, dx = 0.98 Mpc/h, (300 Mpc/h)$^3$", "hr0_truth")]):
    p = R / fn
    if not p.exists():
        continue
    J = json.load(open(p))
    truth = J[truth_key] if truth_key in J else J["models"].get(truth_key)
    if truth is None:
        continue
    edges, mp, n_min = J["meta"]["m_edges"], J["meta"]["m_p"], J["meta"]["n_min"]
    ax = axes[j]
    for tag, rec in J["models"].items():
        if tag == truth_key or tag not in STYLE:
            continue
        lab, c, ls, mk = STYLE[tag]
        m, r, t = ratio_curve(rec, truth, edges, n_min * mp)
        err = r / onp.sqrt(t)
        ax.plot(m, r, color=c, ls=ls, marker=mk, lw=2.2 if c == BLK else 1.7, ms=4.5, mfc="white" if ls != "-" else c, mew=1.2, label=lab)
        ax.fill_between(m, r - err, r + err, color=c, alpha=0.10, lw=0)
    ax.axhline(1, color="#b5b4ad", lw=0.8)
    ax.axvline(n_min * mp, color="#b5b4ad", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_ylim(0.0, 1.3)
    ax.set_xlabel("FoF mass M  [Msun/h]  (b = 0.2; bins of 0.25 dex; dashed: the %d-particle floor)" % n_min)
    ax.set_ylabel("dn/dlnM  /  Quijote"); ax.set_title(title, fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    panels.append(fn)
# matched-halo mass ratio at fid512
p = R / "pp_hmf_fid512.json"
if p.exists():
    J = json.load(open(p)); mp = J["meta"]["m_p"]; ax = axes[2]
    for tag, rec in J["models"].items():
        if tag not in STYLE or "matched" not in rec:
            continue
        lab, c, ls, mk = STYLE[tag]
        m = [onp.sqrt(b["n_lo"] * min(b["n_hi"], 4560)) * mp for b in rec["matched"]]
        ax.plot(m, [b["median_mass_ratio"] for b in rec["matched"]], color=c, ls=ls, marker=mk, lw=2.2 if c == BLK else 1.7, ms=4.5,
                mfc="white" if ls != "-" else c, mew=1.2, label=lab)
        ax.plot(m, [b["frac_recovered"] for b in rec["matched"]], color=c, ls=ls, lw=0.9, alpha=0.5)
    ax.axhline(1, color="#b5b4ad", lw=0.8); ax.set_xscale("log"); ax.set_ylim(0.0, 1.3)
    ax.set_xlabel("Quijote FoF mass of the matched halo  [Msun/h]")
    ax.set_ylabel("median M$_{\\rm model}$ / M$_{\\rm Quijote}$ (thick);  fraction recovered (thin)")
    ax.set_title("fid512, same Lagrangian particles: the model group holding each truth halo", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
for ax in axes:
    ax.grid(True, which="major", color="#e6e5df", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.suptitle("FoF halo mass function: pair correction in collapsed regions vs the 2x force mesh, matched ICs vs Quijote, z = 0 (2026-10-30)", fontsize=10.5)
fig.tight_layout()
out = REPO / "figures" / "pp_hmf.png"
fig.savefig(out, dpi=140)
print("wrote", out, panels)
