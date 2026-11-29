"""1024^3 mosaic at 32 steps vs Quijote HR sim 0 (1 Gpc/h, 1024^3 Gadget-III truth, z = 0): P3M vs the 2x mesh vs the 1x mesh (2026-11-21, user:
"Try a 1024 box mosaic at 32 steps and check vs quijoteHR, show HMF T/r(k) plots"; P3M_HALO_CORRECTION_DESIGN.md sec 14.6).
HMF: FoF b = 0.2 >= 15 particles in the (300 Mpc/h)^3 cube of each run and of the truth (pp_host_completeness.py catalogues), differential
ratio and the position-matched fraction found with mass within 1.5x; T(k) = sqrt(P / P_Q) and 1 - r(k) of each run's 1024^3 density (the
harness's analysis mesh, delta_model_*_1024.npy) against delta_true_1024, aggregated per k-bin.
    python plot_hr_p3m.py   -> figures/hr_p3m_1024.{pdf,png}, results/hr_p3m_1024.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pp_host_completeness as HC  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/0")
# label, catalogue tag, glob for the density, colour, line style
RUNS = [("1x / 32", "hr32_1x32", "b16_g16_np32_a0.05_convf_lp2_dpm_1024.npy", "0.55", "-"),
        ("2x / 32", "hr32_2x32", "*mf2_np32_a0.05_convf_lp2_dpm_1024.npy", "#5b8bd9", "-"),
        ("1x / 16 + P3M", "hr32_p3m16", "*np16_a0.05_convf_lp2_dpm_pplist_p3m*_1024.npy", "#c8102e", (0, (4, 2))),
        ("1x / 32 + P3M", "hr32_p3m32", "*np32_a0.05_convf_lp2_dpm_pplist_p3m*_1024.npy", "#c8102e", "-")]
EDGES = onp.geomspace(0.02, 3.2, 30)
M_EDGES = 10.0 ** onp.arange(11.8, 15.21, 0.2)


def spectra(a, b):
    n = a.shape[0]
    A, B = onp.fft.rfftn(a.astype(onp.float32)), onp.fft.rfftn(b.astype(onp.float32))
    k1 = (2 * onp.pi * onp.fft.fftfreq(n, 1000.0 / n)).astype(onp.float32); kz = (2 * onp.pi * onp.fft.rfftfreq(n, 1000.0 / n)).astype(onp.float32)
    paa = onp.zeros(len(EDGES) - 1); pbb = onp.zeros_like(paa); pab = onp.zeros_like(paa)
    for i0 in range(0, n, 64):                                   # slab-wise: a 1024^3 spectrum is 8.6 GB complex64
        K = onp.sqrt(k1[i0:i0 + 64, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
        w = onp.full(K.shape, 2.0, onp.float32); w[..., 0] = 1.0; w[..., -1] = 1.0
        idx = (onp.digitize(K, EDGES) - 1).ravel()
        ok = (idx >= 0) & (idx < len(EDGES) - 1)
        a_, b_ = A[i0:i0 + 64].ravel(), B[i0:i0 + 64].ravel()
        ww = w.ravel()
        paa += onp.bincount(idx[ok], weights=(ww * onp.abs(a_) ** 2)[ok], minlength=len(EDGES) - 1)
        pbb += onp.bincount(idx[ok], weights=(ww * onp.abs(b_) ** 2)[ok], minlength=len(EDGES) - 1)
        pab += onp.bincount(idx[ok], weights=(ww * (a_ * onp.conj(b_)).real)[ok], minlength=len(EDGES) - 1)
    return onp.sqrt(paa / pbb), pab / onp.sqrt(paa * pbb)


def main():
    global RUNS
    name, title = "hr_p3m_1024", r"Quijote HR sim 0, $1024^3$ in $1\,h^{-1}$Gpc, $z=0$; mosaic of 64 open $C=256$ tiles, 2LPT at $a=0.05$"
    if len(sys.argv) > 1:                # plot_hr_p3m.py <name> <runs.json>: [[label, catalogue tag, density file glob, colour, linestyle], ...]
        name = sys.argv[1]
        RUNS = [tuple(r[:4]) + ((tuple(r[4]) if isinstance(r[4], list) else r[4]),) for r in json.load(open(sys.argv[2]))]
        title = title + "; step spacing"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    plt.rcParams.update({"axes.labelsize": 12, "axes.titlesize": 11, "legend.fontsize": 8.5, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    T = HC.load("hr0_truth")
    tn = onp.histogram(T["m"], M_EDGES)[0].astype(float)
    mc = onp.sqrt(M_EDGES[1:] * M_EDGES[:-1]); kc = onp.sqrt(EDGES[1:] * EDGES[:-1])
    truth = onp.load(D / "delta_true_1024.npy", mmap_mode="r")
    fig, ax = plt.subplots(1, 4, figsize=(19.0, 4.2), dpi=250, gridspec_kw=dict(wspace=0.32))
    out = dict(k=kc.tolist(), m=mc.tolist(), runs={})
    times = {}
    for lab, ctag, pat, col, ls in RUNS:
        fs = sorted(glob.glob(str(D / ("delta_model_" + pat))))
        if not fs or not (HC.CAT / f"cat_{ctag}.npz").exists():
            print("missing", lab, fs[:1]); continue
        Mo = HC.load(ctag)
        mn = onp.histogram(Mo["m"], M_EDGES)[0].astype(float)
        f, fm, _ = HC.compare(T, Mo, HC.OMEGA_M["hr0"])
        b = onp.digitize(T["m"], M_EDGES) - 1
        fm_b = onp.array([fm[b == i].mean() if (b == i).sum() >= 20 else onp.nan for i in range(len(mc))])
        ok = (tn > 20) & (M_EDGES[:-1] >= 15 * Mo["m_p"])
        Tk, rk = spectra(onp.load(fs[0]), onp.asarray(truth))
        ax[0].semilogx(mc[ok], (mn / onp.maximum(tn, 1))[ok], color=col, ls=ls, lw=1.6, label=lab)
        ax[1].semilogx(mc[ok], fm_b[ok], color=col, ls=ls, lw=1.6)
        ax[2].semilogx(kc, Tk, color=col, ls=ls, lw=1.6)
        ax[3].loglog(kc, 1 - rk, color=col, ls=ls, lw=1.6)
        out["runs"][lab] = dict(file=Path(fs[0]).name, hmf_ratio=onp.where(ok, mn / onp.maximum(tn, 1), -1).tolist(),
                                found_with_mass=onp.nan_to_num(fm_b, nan=-1).tolist(), T=Tk.tolist(), one_minus_r=(1 - rk).tolist(),
                                found_with_mass_above={f"{m0:.0e}": float(fm[T["m"] >= m0].mean()) for m0 in (1.3e12, 1e13, 1e14)})
        print(lab, {k: round(v, 3) for k, v in out["runs"][lab]["found_with_mass_above"].items()}, flush=True)
    for a in ax[:3]:
        a.axhline(1, color="k", alpha=0.35, lw=0.8)
    ax[0].set_ylabel(r"$n_{\rm model}/n_{\rm Quijote\,HR}$ (differential)"); ax[0].set_ylim(0.4, 1.3); ax[0].set_title("FoF mass function", loc="left")
    ax[1].set_ylabel("found, mass within 1.5x"); ax[1].set_ylim(0.4, 1.05); ax[1].set_title("Matched haloes", loc="left")
    for a in ax[:2]:
        a.set_xlabel(r"$M\ [h^{-1}M_\odot]$")
    ax[2].set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); ax[2].set_ylabel(r"$T(k)=\sqrt{P/P_{\rm Quijote\,HR}}$"); ax[2].set_ylim(0.8, 1.02)
    ax[2].set_title("Transfer", loc="left")
    ax[3].set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); ax[3].set_ylabel(r"$1-r(k)$"); ax[3].set_title("Phases", loc="left")
    for a in ax:
        a.tick_params(which="both", direction="in", top=True, right=True)
    ax[0].legend(loc="lower right", frameon=False)
    fig.suptitle(title, y=1.03, fontsize=11)
    for ext in ("pdf", "png"):
        plt.savefig(REPO / "figures" / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    (REPO / "results" / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(f"saved figures/{name}.png")


if __name__ == "__main__":
    main()
