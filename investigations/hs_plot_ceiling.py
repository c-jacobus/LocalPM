"""Sec 58 figure: achieved initial-field r(k) and cos(dphi) in NARROW shells against the Fisher
ceiling sqrt(F/(1+F)), F measured on the same shells at the resampled endpoint
(`hs_fisher_narrow.py`). Shows at which k each scheme is below what the (diagonal, conditional)
information allows, instead of averaging it away in wide shells. Solid = seed 0, dotted = seed 1.

usage: python hs_plot_ceiling.py            (writes results/hs_fisher_ceiling.png and
                                             results/HS_FISHER_CEILING.json)
"""
import json
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
from hs_plot_statplots_style import COL, REF, FIG, OUT

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
FISHER = {0: "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6",
          1: "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_t1"}
ARMS = [("MAP (sec 53)", "hs_collapse_anneal_tslaved", COL[0]),
        ("all modes free, band to 0.6", "hs_collapse_anneal_tblur_kf0.6", COL[1]),
        ("sliding freeze, resampled", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6", COL[2]),
        ("oracle (truth start, true release)", "hs_collapse_anneal_tslavedfull_freezeslide1rsor_kf0.6", "k"),
        ("M = 4 draw-averaged gradient", "hs_collapse_anneal_tslavedfull_freezeslide1rsM4_kf0.6", COL[3]),
        ("k_pin capped at 0.6, band to 1.2", "hs_collapse_anneal_tslavedfull_freezeslide1rscap0.6_kf1.2", COL[4]),
        ("oracle, M = 4, 100 its", "hs_collapse_anneal_tslavedfull_freezeslide1rsM4or_kf0.6", "0.25"),
        ("oracle, M = 1, 100 its", "hs_collapse_anneal_tslavedfull_freezeslide1rsor_kf0.6_i100", "0.6"),
        ("resampled, M = 1, 100 its", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_i100", COL[1])]


def main():
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    out = {}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for seed, ls in ((0, "-"), (1, ":")):
        fp = R / FISHER[seed] / "fisher_narrow.json"
        if not fp.exists():
            continue
        sh = json.load(open(fp))["shells"]
        kc = np.array([np.sqrt(r["k_lo"] * r["k_hi"]) for r in sh])
        fisher_ceil = np.array([r["ceiling"] for r in sh])
        ax[0].plot(kc, fisher_ceil, color="0.7", ls=ls, lw=2.0, zorder=4)
        # The MEASURED ceiling: r(m,x) = sqrt(r(mhat) A(mhat)) from the chains (sec 58.8). This is
        # the one that is a theorem -- the Fisher curve above it is the demolished estimate, kept
        # for comparison because the two agree below k ~ 0.13 and diverge by 3x above k ~ 0.3.
        ceil, has_meas = fisher_ceil, False
        pcp = OUT / "HS_POSTERIOR_CEILING.json"
        if pcp.exists():
            pc = json.load(open(pcp))
            # prefer the CONVERGED unconditional chains (L=40, all modes sampled) over the
            # sec-58.7 conditional pilot, whose freeze biases the ceiling low (sec 58.9)
            key = (next((k for k in pc if "narrow" in k and "unconditional (all" in k), None)
                   or next((k for k in pc if "narrow" in k and "58.7" in k), None))
            if key and seed == 0:
                meas = np.array([r["r_mean"] for r in pc[key]])
                ok_m = meas > 0
                ax[0].plot(kc[ok_m], meas[ok_m], color="k", ls=ls, lw=2.6, zorder=6)
                if "r_mean_lo" in pc[key][0]:      # chain-to-chain spread, not a formal error bar
                    lo = np.array([r.get("r_mean_lo", np.nan) for r in pc[key]])
                    hi = np.array([r.get("r_mean_hi", np.nan) for r in pc[key]])
                    ax[0].fill_between(kc[ok_m], lo[ok_m], hi[ok_m], color="k", alpha=0.22,
                                       lw=0, zorder=3)
                ceil, has_meas = np.where(meas > 0, meas, np.nan), True
        truth = np.asarray(x2s(s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)))
        out[f"seed{seed}|ceiling"] = dict(k=kc.tolist(), ceiling=ceil.tolist(),
                                         F=[r["F"] for r in sh])
        for lab, d, c in ARMS:
            dd = d + ("" if seed == 0 else "_t1")
            if not (R / dd / "frames.npz").exists():
                continue
            s = np.asarray(x2s(jnp.asarray(np.load(R / dd / "frames.npz")["x_final"])))
            rr, cc = [], []
            for row in sh:
                m = (kmag >= row["k_lo"]) & (kmag < row["k_hi"])
                a, b, w = s[m], truth[m], wH[m]
                pa, pb = np.sum(w * np.abs(a) ** 2), np.sum(w * np.abs(b) ** 2)
                rr.append(float(np.sum(w * np.real(a * np.conj(b))) / np.sqrt(pa * pb)) if pa > 0 else np.nan)
                amp = np.abs(a) * np.abs(b) * w
                cc.append(float(np.sum(amp * np.cos(np.angle(a) - np.angle(b))) / np.sum(amp))
                          if np.sum(amp) > 0 else np.nan)
            ax[0].plot(kc, rr, color=c, ls=ls, lw=1.8)
            ok = np.nan_to_num(ceil) > 0.1   # meaningless where the data carry ~no information
            if has_meas:                     # never mix denominators between seeds
                ax[1].plot(kc[ok], np.array(rr)[ok] / ceil[ok], color=c, ls=ls, lw=1.8)
            out[f"seed{seed}|{lab}"] = dict(k=kc.tolist(), r=rr, cos=cc)
        # the POSTERIOR MEAN, if `hs_band_hmc.py` has run: the only estimator the ceiling is
        # actually a statement about (sec 58.6). Chains are pooled by their own sample counts.
        # 1[123] = the burn-in-aware production chains, not the short pilots
        chains = sorted((R / FISHER[seed]).glob("band_hmc_1[123].npz"))
        if chains:
            acc_m, acc_n = None, 0
            for f in chains:
                z = np.load(f)
                n = int(z["n_mean"]) if "n_mean" in z else 1
                acc_m = z["mean"] * n if acc_m is None else acc_m + z["mean"] * n
                acc_n += n
            s = np.asarray(x2s(jnp.asarray(acc_m / acc_n)))
            rr = []
            for row in sh:
                m = (kmag >= row["k_lo"]) & (kmag < row["k_hi"])
                a, b, w = s[m], truth[m], wH[m]
                pa, pb = np.sum(w * np.abs(a) ** 2), np.sum(w * np.abs(b) ** 2)
                rr.append(float(np.sum(w * np.real(a * np.conj(b))) / np.sqrt(pa * pb))
                          if pa > 0 else np.nan)
            ax[0].plot(kc, rr, color="crimson", ls=ls, lw=2.0)
            ok = np.nan_to_num(ceil) > 0.1
            if has_meas:
                ax[1].plot(kc[ok], np.array(rr)[ok] / ceil[ok], color="crimson", ls=ls, lw=2.0)
            out[f"seed{seed}|posterior mean (HMC, released band)"] = dict(
                k=kc.tolist(), r=rr, n_samples=acc_n, chains=[f.name for f in chains])
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel(r"$k\quad[h\,\mathrm{Mpc}^{-1}]$")
        a.set_xlim(0.025, 1.0)
        a.tick_params(which="both", direction="in", top=True, right=True)
        a.axhline(0, **REF)
    ax[0].set_ylabel(r"initial-field $r(k)$ with the truth")
    ax[0].set_ylim(-0.05, 1.03)
    ax[0].set_title(r"$r(k)$ vs the measured ceiling (black); Fisher (grey)", fontsize=11)
    ax[1].set_ylabel(r"$r\ /\ r(m,x)$")
    ax[1].set_ylim(-0.1, 1.3)
    ax[1].axhline(1, **REF)
    ax[1].set_title("fraction of the measured ceiling reached (seed 0)", fontsize=11)
    h = [Patch(color=c, label=lab) for lab, d, c in ARMS if any(k.endswith(lab) for k in out)]
    if any("posterior mean" in k for k in out):
        h += [Patch(color="crimson", label="posterior mean (HMC, raw, n_eff ~ 8)")]
    h += [Line2D([], [], color="k", lw=2.6, label=r"measured ceiling $r(m,x)=\sqrt{rA}$"),
          Line2D([], [], color="0.7", lw=2.0, label=r"Fisher $\sqrt{F/(1+F)}$ (superseded)"),
          Line2D([], [], color="0.3", ls="-", label="truth seed 0"),
          Line2D([], [], color="0.3", ls=":", label="truth seed 1")]
    ax[0].legend(handles=h, frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"hs_fisher_ceiling.{ext}", dpi=150)
    json.dump(out, open(OUT / "HS_FISHER_CEILING.json", "w"), indent=1)
    print(f"wrote {FIG / 'hs_fisher_ceiling.png'}")
    for key, v in out.items():
        if "ceiling" in key:
            continue
        print(f"  {key:52s} r/ceiling at k~0.16/0.21/0.27/0.32/0.37/0.42/0.47: " + " ".join(
            f"{r:.2f}/{c:.2f}" for r, c, kk in zip(v["r"], out[key.split('|')[0] + '|ceiling']['ceiling'], v["k"])
            if 0.14 < kk < 0.5))


if __name__ == "__main__":
    main()
