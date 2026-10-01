"""FFT vs FFT-free initial conditions, side by side, and the z=0 fields each one evolves to.

Data: the production benchmark (`fftfree_ic_production_bench.py`), one 1 Gpc/h chunk at 512^3,
both arms from the SAME white noise (PRNGKey 0), each evolved with `hyppm.chunked.run_chunk`
(open BC, 2LPT ghosts, N_P=8, f32) and painted with the collapse tracer + RSD along z.
Per arm: `dL` (linear delta at unit growth), `dmat` (TSC matter deposit at z=0, mean ~1),
`dgal` (RSD galaxy density at z=0).

Figure 1 (slices): rows delta_L / matter / galaxies, columns FFT | FFT-free | difference.
The difference column has its OWN colour scale (the arms agree to ~1e-4) and is labelled with its
rms relative to the field's own rms.
Figure 2 (Fourier): per field, P(k) of both arms, P_fftfree/P_fft - 1 and 1 - r, aggregated per
shell BEFORE the ratio (CLAUDE.md rule).

    python investigations/plot_fftfree_vs_fft_ic_z0.py
"""
import json
import os
import sys

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(__file__))
from hyppm.balance_cmaps import balance_blue, balance_red  # noqa: E402
from cmap import Colormap  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
})

SRC = "/pscratch/sd/c/cjacobus/hyppm_runs/ic_gates/production_bench"
OUT = "/global/u1/c/cjacobus/LocalPM/results"
BOX, N = 1000.0, 512
H = BOX / N
K_NYQ = onp.pi / H
K_BAND = 0.65 * K_NYQ           # the fine fit's band edge
K_SCI = 0.3                     # science band for the band-limited difference column
SLAB = 4                        # cells averaged in depth (7.8 Mpc/h)
Z0 = N // 2                     # slab start (the LOS axis is z = axis 2 for RSD)
DIFF_PCT = 99.9                 # difference colour scale: symmetric percentile

CM_DELTA = Colormap("cmocean:balance").to_mpl()
CM_DIFF = Colormap("cmocean:balance").to_mpl()
CM_DM = balance_red().reversed().to_mpl()
CM_GAL = balance_blue().to_mpl()

FIELDS = [
    ("dL", r"$\delta_L$ (IC, unit growth)"),
    ("dmat", r"matter $\delta$, $z=0$"),
    ("dgal", r"galaxies $\delta_g$ (RSD), $z=0$"),
]


def load(arm):
    z = onp.load(f"{SRC}/fields_{arm}_s0.npz")
    out = {}
    for key, _ in FIELDS:
        a = z[key].astype(onp.float64)
        out[key] = a if key == "dL" else a / a.mean() - 1.0
    return out


def slab(a):
    """Slab perpendicular to the LOS: average SLAB cells in z -> (x, y) image."""
    return a[:, :, Z0:Z0 + SLAB].mean(axis=2)


def kgrid():
    k1 = 2 * onp.pi * onp.fft.fftfreq(N, d=H)
    kz = 2 * onp.pi * onp.fft.rfftfreq(N, d=H)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = onp.full(K.shape, 2.0)
    w[..., 0] = 1.0
    w[..., -1] = 1.0
    return K, w


def shell_spectra(a, b, K, w, edges):
    """Shell-aggregated P_a, P_b, cross -> P(k) per arm, ratio and 1-r (aggregate, THEN ratio)."""
    fa, fb = onp.fft.rfftn(a), onp.fft.rfftn(b)
    idx = onp.digitize(K.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    idx, ww = idx[ok], w.ravel()[ok]
    fa, fb = fa.ravel()[ok], fb.ravel()[ok]
    nb = len(edges) - 1
    nm = onp.bincount(idx, ww, nb)
    Pa = onp.bincount(idx, ww * abs(fa) ** 2, nb)
    Pb = onp.bincount(idx, ww * abs(fb) ** 2, nb)
    X = onp.bincount(idx, ww * (fa * fb.conj()).real, nb)
    keep = nm > 0
    norm = H ** 3 / N ** 3          # |F|^2 -> P(k) in (Mpc/h)^3
    return dict(k=onp.sqrt(edges[:-1] * edges[1:])[keep], n_modes=nm[keep],
                P_fft=(Pb / nm * norm)[keep], P_fftfree=(Pa / nm * norm)[keep],
                ratio_m1=(Pa / Pb - 1)[keep], one_minus_r=(1 - X / onp.sqrt(Pa * Pb))[keep])


def lowpass(a, kmax):
    """Sharp-k low-pass (diagnostic only): the science-band part of a difference field."""
    K, _ = kgrid()
    f = onp.fft.rfftn(a)
    f[K > kmax] = 0
    f[0, 0, 0] = 0          # the DC offset is reported separately in the panel title
    return onp.fft.irfftn(f, s=a.shape)


def fig_slices(fft, ff):
    fig, axs = plt.subplots(3, 4, figsize=(20, 14.6), constrained_layout=True)
    ext = [0, BOX, 0, BOX]
    for i, (key, label) in enumerate(FIELDS):
        a, b = slab(fft[key]), slab(ff[key])
        d = b - a
        if key == "dL":
            v = onp.percentile(abs(a), 99.5)
            kw = dict(cmap=CM_DELTA, norm=TwoSlopeNorm(0, -v, v))
            cblab = r"$\delta_L$"
            show = lambda x: x
        else:
            lo, hi = onp.percentile(onp.log10(1 + a[a > -1]), [0.5, 99.8])
            lo = max(lo, -1.5)
            kw = dict(cmap=CM_DM if key == "dmat" else CM_GAL, vmin=lo, vmax=hi)
            cblab = r"$\log_{10}(1+\delta)$" if key == "dmat" else r"$\log_{10}(1+\delta_g)$"
            show = lambda x: onp.log10(onp.maximum(1 + x, 10 ** lo))
        for j, (img, title) in enumerate([(a, "FFT"), (b, "FFT-free")]):
            im = axs[i, j].imshow(show(img).T, origin="lower", extent=ext, **kw,
                                  interpolation="nearest")
            axs[i, j].set_title(f"{title}: {label}")
        fig.colorbar(im, ax=axs[i, :2], shrink=0.85, pad=0.01, label=cblab)
        vd = onp.percentile(abs(d), DIFF_PCT)
        imd = axs[i, 2].imshow(d.T, origin="lower", extent=ext, cmap=CM_DIFF,
                               norm=TwoSlopeNorm(0, -vd, vd), interpolation="nearest")
        rel = onp.sqrt(onp.mean(d ** 2) / onp.mean(a ** 2))
        axs[i, 2].set_title(f"FFT-free $-$ FFT, all $k$\nrms/field rms {rel:.1e}")
        fig.colorbar(imd, ax=axs[i, 2], shrink=0.85, pad=0.01,
                     label=r"$\Delta\delta$" if key != "dL" else r"$\Delta\delta_L$",
                     format="%.0e")
        dlp = slab(lowpass(ff[key] - fft[key], K_SCI))
        alp = slab(lowpass(fft[key], K_SCI))
        vl = onp.percentile(abs(dlp), DIFF_PCT)
        iml = axs[i, 3].imshow(dlp.T, origin="lower", extent=ext, cmap=CM_DIFF,
                               norm=TwoSlopeNorm(0, -vl, vl), interpolation="nearest")
        rel_l = onp.sqrt(onp.mean(dlp ** 2) / onp.mean(alp ** 2))
        dc = ff[key].mean() - fft[key].mean()
        axs[i, 3].set_title(f"difference, $0<k\\leq {K_SCI}$\nrms/field rms {rel_l:.1e}"
                            + (f", DC {dc:+.1e}" if key == "dL" else ""))
        fig.colorbar(iml, ax=axs[i, 3], shrink=0.85, pad=0.01, format="%.0e")
    for ax in axs.flat:
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_yticks([0, 250, 500, 750, 1000])
    for ax in axs[-1]:
        ax.set_xlabel(r"$x$ [Mpc/$h$]")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$y$ [Mpc/$h$]")
    fig.suptitle(f"FFT vs FFT-free ICs, 1 Gpc/$h$ chunk at $512^3$, same white noise; "
                 f"slab $z\\in[{Z0 * H:.0f},{(Z0 + SLAB) * H:.0f}]$ Mpc/$h$ "
                 f"(RSD along $z$, out of the page)", fontsize=15)
    p = f"{OUT}/fftfree_vs_fft_ic_z0_slices.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_fourier(stats, stats0=None):
    fig, axs = plt.subplots(3, 3, figsize=(15, 11), sharex=True, constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
    for j, (key, label) in enumerate(FIELDS):
        s = stats[key]
        ax = axs[0, j]
        ax.loglog(s["k"], s["P_fft"], "-", color="k", lw=2.2, label="FFT")
        ax.loglog(s["k"], s["P_fftfree"], "--", color="C3", lw=1.6, label="FFT-free")
        ax.set_title(label)
        ax.set_ylabel(r"$P(k)$ [(Mpc/$h$)$^3$]" if j == 0 else "")
        ax.legend(frameon=False)
        ax = axs[1, j]
        ax.semilogx(s["k"], 100 * s["ratio_m1"], "o-", color="C3", ms=3, lw=1.2,
                    label="FFT-free")
        if stats0 is not None:
            ax.semilogx(s["k"], 100 * stats0[key]["ratio_m1"], "s--", color="C1", ms=3, lw=1.0,
                        label="FFT-free, DC removed")
            ax.legend(frameon=False, fontsize=10, loc="lower left")
        ax.axhline(0, color="k", lw=0.8)
        for lim in (-0.1, 0.1):
            ax.axhline(lim, color="0.6", lw=0.8, ls=":")
        ax.set_ylabel(r"$P_{\rm free}/P_{\rm FFT}-1$ [%]" if j == 0 else "")
        if key == "dL":
            ax.set_yscale("symlog", linthresh=0.1, linscale=1.5)
        ax = axs[2, j]
        ax.loglog(s["k"], onp.maximum(s["one_minus_r"], 1e-12), "o-", color="C0", ms=3, lw=1.2)
        if stats0 is not None:
            ax.loglog(s["k"], onp.maximum(stats0[key]["one_minus_r"], 1e-12), "s--", color="C1",
                      ms=3, lw=1.0)
        ax.set_ylabel(r"$1-r(k)$" if j == 0 else "")
        ax.set_xlabel(r"$k$ [$h$/Mpc]")
        ax.set_ylim(1e-10, 1)
        for a in axs[:, j]:
            a.axvline(0.3, color="0.4", lw=0.9, ls="--")
            a.axvline(K_BAND, color="C2", lw=0.9, ls="-.")
            a.set_xlim(s["k"][0] * 0.9, K_NYQ * 1.02)
        axs[2, j].text(0.3, 0.97, r" $k=0.3$", transform=axs[2, j].get_xaxis_transform(),
                       va="top", ha="right", fontsize=11, color="0.3")
        axs[2, j].text(K_BAND, 0.80, r"fit band edge ",
                       transform=axs[2, j].get_xaxis_transform(), va="top", ha="right",
                       fontsize=11, color="C2")
    fig.suptitle("FFT-free vs FFT ICs: shell-aggregated power ratio and cross-correlation "
                 "(same white noise, same dynamics and painting)", fontsize=15)
    p = f"{OUT}/fftfree_vs_fft_ic_z0_fourier.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def main():
    fft, ff = load("fft"), load("fftfree")
    for key, _ in FIELDS:
        a = fft[key]
        m3 = ((a - a.mean()) ** 3).mean() / a.std() ** 3
        print(f"{key}: FFT sigma {a.std():.4f} skew {m3:.2f} max {a.max():.1f} | "
              f"FFT-free sigma {ff[key].std():.4f}", flush=True)
    print(fig_slices(fft, ff), flush=True)
    K, w = kgrid()
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, K_NYQ, 31)
    stats = {}
    for key, _ in FIELDS:
        stats[key] = shell_spectra(ff[key], fft[key], K, w, edges)
    stats0 = None
    if os.path.exists(f"{SRC}/fields_fftfree0_s0.npz"):
        ff0 = load("fftfree0")
        stats0 = {key: shell_spectra(ff0[key], fft[key], K, w, edges) for key, _ in FIELDS}
        for key, _ in FIELDS:
            print(f"DC-removed arm, {key}: mean-density ratio "
                  f"{ff0[key].mean() if key == 'dL' else 0:+.2e}; P-1 k<=0.3 "
                  f"max {abs(stats0[key]['ratio_m1'][stats0[key]['k'] <= 0.3]).max():.2e}")
        del ff0
    print(fig_fourier(stats, stats0), flush=True)
    summ = {}
    for key, _ in FIELDS:
        s = stats[key]
        for band, kmax in (("k<=0.3", 0.3), ("k<=0.65kNyq", K_BAND), ("all", 99)):
            m = s["k"] <= kmax
            summ[f"{key} {band}"] = dict(max_abs_ratio_m1=float(abs(s["ratio_m1"][m]).max()),
                                         max_one_minus_r=float(s["one_minus_r"][m].max()))
    print(json.dumps(summ, indent=1))
    with open(f"{OUT}/fftfree_vs_fft_ic_z0_summary.json", "w") as f:
        json.dump(dict(summary=summ, stats={k: {a: onp.asarray(b).tolist() for a, b in v.items()}
                                            for k, v in stats.items()}), f)


if __name__ == "__main__":
    main()
