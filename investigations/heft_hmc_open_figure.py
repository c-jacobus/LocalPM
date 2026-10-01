"""Figure for the OPEN-CHUNK windowed HMC (`heft_hmc_open.py`): is the unobserved region free at
every scale once it is far enough from the footprint?

Top row:    delta_L truth | posterior mean | posterior std | MAP (mid-plane slices, footprint outlined)
Middle row: delta_g^s truth in the footprint | posterior-predictive mean | the data | posterior mean
            of delta_L band-passed to the lowest shell (the "do the large scales move" panel)
Bottom row: (a) r(d) of the mean and the MAP with the truth per distance shell (native + smoothed);
            (b) rms(d)/rms_truth of the mean and posterior std / prior std per shell;
            (c) posterior std / prior std per k-band vs distance (from the saved samples);
            (d) the likelihood Fisher per shell for footprint / near / mid / far probes.

Usage: python3 heft_hmc_open_figure.py <run_dir> [tag]   -> results/heft_hmc_open_res<RES>_L<BOX><tag>.png
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

RUN = Path(sys.argv[1])
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
OUTDIR = Path(__file__).resolve().parent.parent / "results"
STRIDE = int(os.environ.get("FIG_STRIDE", 2))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.labelsize": 11, "legend.fontsize": 8, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "axes.linewidth": 1.0, "figure.facecolor": "white", "savefig.facecolor": "white",
})
BAND_COLORS = ["#7b1fa2", "#1b529a", "#1baf7a", "#eb6834", "#8d6e63"]


def kgrid(res, box):
    kf = 2 * onp.pi / box
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    return onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)


def dist_map(res, O, NC):
    i = onp.arange(res)
    inside = (i >= O) & (i < O + NC)
    depth = onp.where(inside, onp.minimum(i - O, O + NC - 1 - i), 0)
    out1 = onp.where(inside, 0, onp.minimum((O - i) % res, (i - (O + NC - 1)) % res))
    D = onp.meshgrid(depth, depth, depth, indexing="ij")
    Oo = onp.meshgrid(out1, out1, out1, indexing="ij")
    dout = onp.maximum(onp.maximum(Oo[0], Oo[1]), Oo[2])
    din = onp.minimum(onp.minimum(D[0], D[1]), D[2])
    return onp.where(dout > 0, dout, -(din + 1))


def shell_stats(x, r, dist, dvals):
    """Per distance shell: corr(x, r) and rms(x)/rms(r). Aggregate first, ratio after."""
    idx = dist.ravel() - dist.min()
    xx = onp.bincount(idx, weights=(x * x).ravel()); rr = onp.bincount(idx, weights=(r * r).ravel())
    xr = onp.bincount(idx, weights=(x * r).ravel()); n = onp.bincount(idx)
    keep = n > 0
    xx, rr, xr = xx[keep], rr[keep], xr[keep]
    return xr / onp.sqrt(onp.maximum(xx * rr, 1e-300)), onp.sqrt(xx / onp.maximum(rr, 1e-300))


def main():
    meta = json.loads((RUN / "meta.json").read_text())
    hist = json.loads((RUN / "history.json").read_text())
    res, box, dx = meta["res"], meta["boxsize"], meta["dx"]
    win, hm = meta["window"], meta["hmc"]
    O, NC, BUF = win["origin"], win["nc"], win["buf"]
    dist = dist_map(res, O, NC)
    dvals = onp.asarray(sorted(set(dist.ravel().tolist())))
    dmpc = dvals * dx
    kmag = kgrid(res, box)
    k_edges = onp.asarray(hist["k_edges"])
    bands = list(zip(k_edges[:-1], k_edges[1:]))
    F = hist["mass_shells"]
    ld = lambda n: onp.load(RUN / n).astype(onp.float64)
    dL_t, dL_m, dL_s, dL_map = ld("dL_true.npy"), ld("dL_mean.npy"), ld("dL_std.npy"), ld("dL_map.npy")
    late_t, late_m = ld("late_true.npy"), ld("late_mean.npy")
    n_warm = hist["n_warm"]
    files = sorted((RUN / "samples").glob("dL3d_*.npy"))
    sel = [f for f in files if int(f.stem.split("_")[1]) >= n_warm][::STRIDE]
    sm = lambda a: gaussian_filter(a, win.get("prof_smooth", 2.0), mode="wrap")

    # ---- per-band posterior std / prior std and r(mean, truth) vs distance, from the samples
    def band(a, lo, hi):
        ah = onp.fft.rfftn(a)
        return onp.fft.irfftn(onp.where((kmag >= lo) & (kmag < hi), ah, 0.0), s=(res,) * 3)
    idx = dist.ravel() - dist.min()
    nsh = onp.bincount(idx)
    keep = nsh > 0
    band_std, band_r, band_prior = [], [], []
    tb = {b: band(dL_t, *b) for b in bands}
    mb = {b: band(dL_m, *b) for b in bands}
    acc = {b: onp.zeros(len(nsh)) for b in bands}
    acc2 = {b: onp.zeros(len(nsh)) for b in bands}
    for f in sel:
        a = onp.load(f).astype(onp.float64)
        for b in bands:
            ab = band(a, *b).ravel()
            acc[b] += onp.bincount(idx, weights=ab, minlength=len(nsh))
            acc2[b] += onp.bincount(idx, weights=ab * ab, minlength=len(nsh))
    for b in bands:
        m1 = acc[b] / max(len(sel), 1) / onp.maximum(nsh, 1)
        m2 = acc2[b] / max(len(sel), 1) / onp.maximum(nsh, 1)
        var_post = onp.maximum(m2 - m1 ** 2, 0.0)
        pr = onp.bincount(idx, weights=tb[b].ravel() ** 2, minlength=len(nsh)) / onp.maximum(nsh, 1)
        band_std.append(onp.sqrt(var_post[keep] / onp.maximum(pr[keep], 1e-300)))
        band_r.append(shell_stats(mb[b], tb[b], dist, dvals)[0])

    # ---- figure
    W, H = 15.6, 15.0
    fig = plt.figure(figsize=(W, H), dpi=170)
    gs = fig.add_gridspec(3, 4, left=0.05, right=0.985, top=0.915, bottom=0.06, hspace=0.32, wspace=0.28,
                          height_ratios=[1, 1, 0.95])
    zc = res // 2
    ext = [0, box, 0, box]
    lim = 2.5 * dL_t.std()

    def mapax(r, c, a, title, cmap, vmin, vmax, cbar_label=None):
        ax = fig.add_subplot(gs[r, c])
        im = ax.imshow(a.T, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.add_patch(Rectangle((O * dx, O * dx), NC * dx, NC * dx, fill=False, ec="k", lw=1.0, ls="--"))
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("$x$  [$h^{-1}$Mpc]"); ax.set_ylabel("$y$  [$h^{-1}$Mpc]")
        if cbar_label:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.set_label(cbar_label, fontsize=9)
        return ax

    mapax(0, 0, dL_t[:, :, zc], r"truth  $\delta_L$", "RdBu_r", -lim, lim)
    mapax(0, 1, dL_m[:, :, zc], f"posterior mean ({hm['n_sample']} samples)  $\\delta_L$", "RdBu_r", -lim, lim)
    mapax(0, 2, dL_s[:, :, zc], r"posterior std per cell  $\delta_L$", "magma", 0, 1.2 * dL_t.std(),
          cbar_label=r"std $\delta_L$")
    mapax(0, 3, dL_map[:, :, zc], r"MAP polish of the start  $\delta_L$", "RdBu_r", -lim, lim)
    gmax = 6.0
    mapax(1, 0, onp.arcsinh(late_t[:, :, zc]), r"truth  $\delta_g^{\,s}$ (footprint only)", "Blues", 0, gmax)
    mapax(1, 1, onp.arcsinh(late_m[:, :, zc]), r"posterior-predictive mean  $\delta_g^{\,s}$", "Blues", 0, gmax)
    fr = onp.load(RUN / "frames.npz")
    mapax(1, 2, onp.arcsinh(onp.clip(fr["data_obs"], 0, None)), "data in the footprint", "Blues", 0, gmax,
          cbar_label=r"asinh $\delta_g^{\,s}$")
    b0 = bands[0]
    lim0 = 2.5 * tb[b0].std()
    mapax(1, 3, mb[b0][:, :, zc], f"posterior mean, $k<{b0[1]:.3f}$ only  $\\delta_L$", "RdBu_r", -lim0, lim0)

    # (a) r(d)
    ax = fig.add_subplot(gs[2, 0])
    for a, lab, col, ls in ((dL_map, "MAP", "#1b529a", "-"), (dL_m, "mean", "#eb6834", "-")):
        r_n, _ = shell_stats(a, dL_t, dist, dvals)
        r_s, _ = shell_stats(sm(a), sm(dL_t), dist, dvals)
        ax.plot(dmpc, r_n, color=col, lw=1.0, alpha=0.6, ls=ls, label=f"{lab}, native")
        ax.plot(dmpc, r_s, color=col, lw=2.0, ls="--", label=f"{lab}, 2-cell smooth")
    ax.axvline(0, color="k", lw=0.8, ls="--"); ax.axvspan(0, BUF * dx, color="0.85", alpha=0.6, lw=0)
    ax.axhline(0, color="k", lw=0.5, alpha=0.4)
    ax.set_xlabel("distance from the footprint face  [$h^{-1}$Mpc]  (inside < 0)")
    ax.set_ylabel(r"$r$ vs truth, $\delta_L$ per shell"); ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(-0.25, 1.02)
    # (b) rms and std/prior
    ax = fig.add_subplot(gs[2, 1])
    _, a_m = shell_stats(dL_m, dL_t, dist, dvals)
    _, a_map = shell_stats(dL_map, dL_t, dist, dvals)
    sd_ratio = onp.sqrt(onp.bincount(idx, weights=(dL_s ** 2).ravel())[keep] /
                        onp.maximum(onp.bincount(idx, weights=(dL_t ** 2).ravel())[keep], 1e-300))
    ax.plot(dmpc, a_map, color="#1b529a", lw=1.8, label="MAP / truth")
    ax.plot(dmpc, a_m, color="#eb6834", lw=2.0, label="mean / truth")
    ax.plot(dmpc, sd_ratio, color="#1baf7a", lw=2.0, ls="-.", label="posterior std / prior std")
    ax.axvline(0, color="k", lw=0.8, ls="--"); ax.axvspan(0, BUF * dx, color="0.85", alpha=0.6, lw=0)
    ax.axhline(1, color="k", lw=0.5, alpha=0.4)
    ax.set_xlabel("distance from the footprint face  [$h^{-1}$Mpc]")
    ax.set_ylabel(r"rms / rms$_{\rm truth}$ per shell"); ax.set_ylim(0, 1.3)
    ax.legend(frameon=False, loc="lower right")
    # (c) per-band std/prior vs distance
    ax = fig.add_subplot(gs[2, 2])
    for j, b in enumerate(bands):
        ax.plot(dmpc, band_std[j], color=BAND_COLORS[j % 5], lw=1.8,
                label=f"$k\\in[{b[0]:.3f},{b[1]:.3f})$")
        ax.plot(dmpc, band_r[j], color=BAND_COLORS[j % 5], lw=1.0, ls=":")
    ax.axvline(0, color="k", lw=0.8, ls="--"); ax.axvspan(0, BUF * dx, color="0.85", alpha=0.6, lw=0)
    ax.axhline(1, color="k", lw=0.5, alpha=0.4); ax.axhline(0, color="k", lw=0.5, alpha=0.4)
    ax.set_xlabel("distance from the footprint face  [$h^{-1}$Mpc]")
    ax.set_ylabel("solid: posterior std / prior std per band\ndotted: $r$(mean, truth) per band")
    ax.set_ylim(-0.2, 1.25); ax.legend(frameon=False, loc="lower right", fontsize=7)
    # (d) Fisher per region
    ax = fig.add_subplot(gs[2, 3])
    kc = onp.asarray(F["k"])
    for key, lab, col, mk in (("F_obs", "footprint", "#1b529a", "o"), ("F_un_near", f"outside, $\\leq${BUF} cells", "#eb6834", "s"),
                              ("F_un_mid", f"outside, {BUF+1}-{2*BUF} cells", "#1baf7a", "^"),
                              ("F_un_far", f"outside, $>${2*BUF} cells", "#7b1fa2", "D")):
        if key in F:
            v = onp.maximum(onp.asarray(F[key], dtype=float), 1e-4)
            ax.plot(kc, v, marker=mk, ms=4, lw=1.5, color=col, label=lab)
    ax.axhline(1, color="k", lw=0.6, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$k$  [$h\\,$Mpc$^{-1}$]")
    ax.set_ylabel("likelihood Fisher per shell probe\n(prior curvature = 1)")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)

    blk = hm.get("block")
    fig.suptitle(f"Windowed HMC on the NON-PERIODIC forward model — footprint cube of {NC*dx:.0f} $h^{{-1}}$Mpc "
                 f"inside a {box:.0f} $h^{{-1}}$Mpc super-box, open chunk with {BUF*dx:.0f} $h^{{-1}}$Mpc buffer\n"
                 f"RES={res} (dx={dx:.2f}), $\\bar n$={meta['n_bar']:g} in the footprint; {hm['n_iters']} its "
                 f"({hm['n_warm']} warm-up), accept {hm['accept_sampling']:.2f}, $\\epsilon$={hm['eps_final']:.4f}, "
                 f"$L_{{\\rm leap}}\\sim${hm['n_leap']}"
                 + (f", block updates every {blk['every']} ($L_{{\\rm un}}$={blk['n_leap']}, "
                    f"$\\epsilon_{{\\rm un}}$={blk['eps_un_final']:.3f}"
                    + (f"; far block $L$={blk['n_leap_far']}, $\\epsilon$={blk['eps_far_final']:.3f}"
                       if blk.get('far') else "") + ")" if blk else "")
                 + f"\nmass {win.get('mass')}; start: {win.get('start')} inside, prior draw outside. "
                 f"Dashed square = footprint; grey band = buffer.",
                 fontsize=10, y=0.99)
    out = OUTDIR / f"heft_hmc_open_res{res}_L{box:.0f}{TAG}.png"
    fig.savefig(out, dpi=170)
    print(f"saved {out}")
    # numbers for the record
    far = dvals > 2 * BUF
    for j, b in enumerate(bands):
        print(f"  band [{b[0]:.3f},{b[1]:.3f}): std/prior far {band_std[j][far].mean():.2f}, "
              f"near {band_std[j][(dvals > 0) & (dvals <= BUF)].mean():.2f}, inside {band_std[j][dvals < 0].mean():.2f}; "
              f"r(mean,truth) far {band_r[j][far].mean():+.2f}, near {band_r[j][(dvals > 0) & (dvals <= BUF)].mean():+.2f}, "
              f"inside {band_r[j][dvals < 0].mean():+.2f}")


if __name__ == "__main__":
    main()
