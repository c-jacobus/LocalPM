"""What the SC barrier changed, and what it did not: the mass function, and P(k).

Left -- the halo mass function, as `n_model/n_FoF` per ladder level, under the retired SMT barrier
and under plain spherical collapse. SMT is calibrated against SPHERICAL-OVERDENSITY masses and is
being asked here for an FoF target, and the mismatch shows up as a slope: it under-produces the
common halos and over-produces the rare ones. SC has no fitted parameter at all. Poisson bars come
from the per-level FoF counts, so the two count-limited levels declare themselves rather than
quietly steering the eye.

Right -- the question the barrier change could plausibly have broken. `P_model/P_target` and `r(k)`
for the production H+C basis, SMT against SC, on both realizations. The target is a halo sample, so
its P carries shot noise the least-squares fit does not reproduce; the ABSOLUTE level of `P_ratio`
is that, not a model defect. What is being read here is the DIFFERENCE between the two barriers,
and the seed-to-seed spread is drawn alongside it as the scale that difference has to beat.

Colour is fixed per series from the CVD-validated Okabe-Ito subset used across this series, each
with its own dash pattern; identity never rests on hue alone.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 13,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 1.2, "savefig.facecolor": "white",
    "axes.facecolor": "white", "text.color": "black", "legend.frameon": False,
    "mathtext.fontset": "cm",
})
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
C_SMT, C_SC = "#0072B2", "#D55E00"
K_NYQ = onp.pi * 512 / 1000.0
K_F = 2 * onp.pi / 1000.0
K_FEW = 0.01256   # upper edge of the 8-mode bin


def pk(seed, suffix, cfg="H+C", tag="T_HEFT"):
    f = OUT / f"HS_B0_S2_res512_lam0.5_exact_real{seed}_raw_pwhessian{suffix}.json"
    c = json.load(open(f))["results"][tag]["configs"][cfg]
    k = onp.array(c["k"])
    T, r, Pt, Pe = (onp.array(c[x]) for x in ("T", "r", "P_target", "P_err"))
    # `P_model` is not stored, but `T = X/P_t` and `r = X/sqrt(P_t P_m)` (hs_s2_headtohead.spectra),
    # so `(T/r)^2 = P_m/P_t` exactly. Cross-checked against the independent route through P_err,
    # `P_m = P_err + (2T-1) P_t`, which shares no algebra with it.
    ratio = (T / r) ** 2
    alt = (Pe + (2.0 * T - 1.0) * Pt) / onp.maximum(Pt, 1e-300)
    m = onp.isfinite(ratio) & onp.isfinite(alt) & (k > K_F) & (k < K_NYQ)
    dev = float(onp.max(onp.abs(ratio[m] - alt[m]) / onp.maximum(ratio[m], 1e-30)))
    assert dev < 1e-10, f"P_model routes disagree by {dev:.2e}"
    return k, ratio, r


def main():
    fig = plt.figure(figsize=(15.6, 5.9))
    gs = fig.add_gridspec(1, 3, left=0.058, right=0.992, top=0.755, bottom=0.125, wspace=0.255)
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)]

    # ---------------- (a) mass function ----------------
    p2 = json.load(open(OUT / "HS_P23_TILT_SPAN_real2.json"))["push2_rows"]
    h3 = json.load(open(OUT / "HS_H3_BEFF_COND_real2_sc.json"))
    smt = {r["level"]: r["n_pooled"] for r in
           json.load(open(OUT / "HS_B1_PERLEVEL_SIGMA_real2.json"))["mass_function"]}
    lv = [r["level"] for r in p2]
    M = onp.array([r["M"] for r in p2])
    Nh = onp.array([r["N_halo"] for r in p2], dtype=float)
    n_t = onp.array([h3["n_truth"][str(l)] for l in lv])
    n_sc = onp.array([h3["n_model"][str(l)] for l in lv])
    n_sm = onp.array([smt[l] for l in lv])
    rel = 1.0 / onp.sqrt(onp.maximum(Nh, 1.0))          # Poisson on the FoF counts

    a = ax[0]
    a.fill_between([M.min() * 0.6, M.max() * 1.7], 0.9, 1.1, color="0.89", zorder=0, lw=0)
    a.axhline(1.0, color="0.45", lw=1.1, zorder=1)
    a.errorbar(M, n_sm / n_t, yerr=(n_sm / n_t) * rel, color=C_SMT, ls="--", lw=2.2,
               marker="s", ms=5, capsize=2.5, zorder=4, label="SMT (retired)")
    a.errorbar(M, n_sc / n_t, yerr=(n_sc / n_t) * rel, color=C_SC, ls="-", lw=2.7,
               marker="o", ms=5.5, capsize=2.5, zorder=5, label=r"SC, $B=\delta_c$ (adopted)")
    a.set_xscale("log")
    a.set_xlabel(r"$M\ [h^{-1}M_\odot]$")
    a.set_ylabel(r"$n_{\rm model}(M)\ /\ n_{\rm FoF}(M)$")
    a.set_xlim(M.min() * 0.6, M.max() * 1.7)
    a.set_ylim(0.0, 3.7)
    a.set_title("(a)  Mass function", loc="left", pad=6)
    a.legend(loc="upper left", fontsize=10.5)
    for i in (len(lv) - 2, len(lv) - 1):
        a.annotate(f"$N={int(Nh[i])}$", (M[i], (n_sm / n_t)[i]), textcoords="offset points",
                   xytext=(-5, 11), ha="right", fontsize=9, color="0.35")
    a.text(0.035, 0.735,
           "slope error\n$+0.274 \\rightarrow +0.038$\n\n"
           "$f_{\\rm coll}$  $0.560 \\rightarrow 0.771$\nof FoF($b\\!=\\!0.2$);  $0.916$ of\n"
           "a virial-matched truth",
           transform=a.transAxes, ha="left", va="top", fontsize=9.6, color="0.2",
           linespacing=1.5)

    # ---------------- (b), (c) P(k) and r(k) ----------------
    k, r2_sm, rk_sm = pk(2, "")
    _, r2_sc, rk_sc = pk(2, "_sc")
    _, r1_sm, rk1_sm = pk(1, "")
    _, r1_sc, rk1_sc = pk(1, "_sc")
    ok = (k > K_F) & (k < K_NYQ) & onp.isfinite(r2_sm) & onp.isfinite(r2_sc)
    dmax = float(onp.nanmax(onp.abs(r2_sc - r2_sm)[ok]))
    dseed = float(onp.nanmax(onp.abs(r2_sm - r1_sm)[ok]))
    dr = float(onp.nanmax(onp.abs(rk_sc - rk_sm)[ok]))
    drseed = float(onp.nanmax(onp.abs(rk_sm - rk1_sm)[ok]))

    for j, (v2s, v2c, v1s, ylab, ttl, ylim, dm, ds) in enumerate([
            (r2_sm, r2_sc, r1_sm, r"$P_{\rm model}/P_{\rm target}$",
             "(b)  Amplitude", (0.45, 1.26), dmax, dseed),
            (rk_sm, rk_sc, rk1_sm, r"$r(k)$",
             "(c)  Phase", (0.78, 1.015), dr, drseed)]):
        b = ax[1 + j]
        b.axvspan(K_F, K_FEW, color="0.90", zorder=0, lw=0)
        b.axhline(1.0, color="0.55", lw=1.0, ls=(0, (1, 2)), zorder=1)
        b.fill_between(k[ok], onp.minimum(v2s, v1s)[ok], onp.maximum(v2s, v1s)[ok],
                       color="#B8D4E8", lw=0, zorder=2, alpha=0.85,
                       label="same barrier, other seed")
        b.semilogx(k[ok], v2s[ok], color=C_SMT, ls="--", lw=2.3, zorder=4, label="SMT")
        b.semilogx(k[ok], v2c[ok], color=C_SC, ls="-", lw=2.7, zorder=5, label="SC")
        b.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
        b.set_ylabel(ylab)
        b.set_xlim(K_F * 0.95, K_NYQ * 1.05)
        b.set_ylim(*ylim)
        b.set_title(ttl, loc="left", pad=6)
        b.legend(loc="lower left", fontsize=10.5)
        b.text(0.97, 0.87 if j else 0.955,
               f"SC $-$ SMT: ${dm:.4f}$\nseed to seed: ${ds:.4f}$  (${ds/dm:.0f}\\times$)",
               transform=b.transAxes, ha="right", va="top", fontsize=9.8, color="0.2",
               linespacing=1.6)

    fig.suptitle("Spherical collapse fixes the mass function for free, and the two-point "
                 "statistics do not notice", fontsize=14.2, y=0.965)
    fig.text(0.058, 0.905,
             "SMT is fitted to spherical-overdensity masses and is being asked here for an FoF "
             "target; the mismatch is a slope, and deleting the fit deletes it. The same swap "
             "moves the amplitude by\nat most "
             f"{dmax:.3f} and the phase by {dr:.4f} over the whole band -- "
             f"{dseed/dmax:.0f}$\\times$ and {drseed/dr:.0f}$\\times$ smaller than the gap "
             "between two realizations of one configuration. $P_{\\rm ratio}<1$ throughout is "
             "the fit\ndeclining to reproduce the halo target's own shot noise, not a barrier "
             "effect. Band in (a) is $\\pm$10%; shading in (b, c) is the 6-8-mode bins; target is $M \\geq 3.3\\times10^{13}M_\\odot/h$, production H+C basis.",
             fontsize=10.4, color="0.28", linespacing=1.5, va="top")
    p = FIG / "hs_sc_hmf_and_pk.png"
    fig.savefig(p, dpi=175)
    plt.close(fig)
    print(f"wrote {p}")

    print("\n  k        P_r SMT    P_r SC     d(SC-SMT)   d(seed)     r SMT     r SC      dr")
    for kq in (0.02, 0.05, 0.1, 0.2, 0.4, 0.62, 0.8):
        i = int(onp.argmin(abs(k - kq)))
        print(f"  {k[i]:<8.3f} {r2_sm[i]:>9.4f} {r2_sc[i]:>9.4f} {r2_sc[i]-r2_sm[i]:>+11.4f} "
              f"{r1_sm[i]-r2_sm[i]:>+10.4f} {rk_sm[i]:>9.4f} {rk_sc[i]:>9.4f} "
              f"{rk_sc[i]-rk_sm[i]:>+9.4f}")
    print(f"\n  max|dP| SC-SMT={dmax:.5f}  seed={dseed:.5f} ({dseed/dmax:.1f}x)")
    print(f"  max|dr| SC-SMT={dr:.5f}  seed={drseed:.5f} ({drseed/dr:.1f}x)")
    print(f"  mass fn SMT: {(n_sm/n_t)[0]:.3f} -> {(n_sm/n_t)[-1]:.3f}")
    print(f"  mass fn SC : {(n_sc/n_t)[0]:.3f} -> {(n_sc/n_t)[-1]:.3f}")


if __name__ == "__main__":
    main()
