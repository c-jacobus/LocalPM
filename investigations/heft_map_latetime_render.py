"""Renders the z=0 late-time field (truth vs MAP fit) plus convergence traces to mp4.

Visual decisions, each forced by what the data actually is:
  * the z=0 composite field is a MAGNITUDE (density-like: min ~ -1.3, max ~ +312, skew ~ 23), so
    it gets a SEQUENTIAL single-hue ramp -- verified strictly monotone in L* (98.1 -> 19.6, no
    step under 7.5) -- not the diverging map the signed INITIAL density used, and not a rainbow.
  * an ASINH stretch, because a linear scale on a field with skew 23 shows only the few brightest
    knots and a 3-decade dynamic range otherwise reads as flat. asinh (not log) because the field
    dips slightly below -1 where log is undefined.
  * NO smoothing, at the explicit request and because it is the right call here: the late-time
    field is the quantity the likelihood is written on, so full resolution is the honest view.
    (The earlier INITIAL-density animation did low-pass, for the opposite and equally specific
    reason -- the MAP provably cannot recover the IC above the F(k)=1 ceiling.)
  * truth and fit share one colour scale, or the comparison the figure exists to make is void.
  * convergence traces use the categorical slots in fixed order with values in the legend.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
# the system ffmpeg on this node is built with h264 DISABLED (--disable-encoders,
# no libx264); this conda env ships a full build. Point matplotlib at that one.
_FFMPEG = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"
if Path(_FFMPEG).exists():
    matplotlib.rcParams["animation.ffmpeg_path"] = _FFMPEG
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap

SRC = Path("/pscratch/sd/c/cjacobus/hyppm_runs/map_movie_latetime")
OUTDIR = Path(__file__).resolve().parent.parent / "results"

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 11.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": INK, "axes.linewidth": 1.0, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})

S_ASINH = 1.0     # linear below |delta| ~ 1, logarithmic above


def stretch(a):
    return onp.arcsinh(a / S_ASINH)


def main(src=SRC, tag=""):
    d = onp.load(src / "frames.npz")
    meta = json.loads((src / "meta.json").read_text())
    frames, truth = d["frames"], d["truth"]
    M, ke, box = meta["meta"], meta["k_edges"], meta["boxsize"]
    n = len(frames)
    labels = [f"{ke[i]:.3f}–{ke[i+1]:.3f}" for i in range(len(ke) - 1)]

    t_s = stretch(truth)
    vmin, vmax = float(onp.percentile(t_s, 0.2)), float(onp.percentile(t_s, 99.9))
    ext = [0, box, 0, box]

    fig = plt.figure(figsize=(12.6, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.42, 1.0], hspace=0.30, wspace=0.16,
                          left=0.065, right=0.90, bottom=0.175, top=0.885)
    ax_t, ax_f = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    ax_t.imshow(t_s.T, origin="lower", cmap=SEQ, vmin=vmin, vmax=vmax, extent=ext,
                interpolation="nearest")
    ax_t.set_title(f"TRUTH  $\\delta_g(z\\!=\\!0)$   [{truth.shape[0]}$^2$ px, no smoothing]",
                   color=INK)
    im = ax_f.imshow(stretch(frames[0]).T, origin="lower", cmap=SEQ, vmin=vmin, vmax=vmax,
                     extent=ext, interpolation="nearest")
    ax_f.set_title("MAP FIT", color=INK)
    for a in (ax_t, ax_f):
        a.set_xlabel("$x$  [$h^{-1}$Mpc]")
    ax_t.set_ylabel("$y$  [$h^{-1}$Mpc]")
    ax_f.set_yticklabels([])
    cax = fig.add_axes([0.915, 0.47, 0.016, 0.40])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("$\\mathrm{asinh}(\\delta_g)$", color=INK)
    cb.outline.set_edgecolor(INK)

    cos = onp.array([m["cos"] for m in M])
    its = onp.arange(n)
    lines = [ax_c.plot([], [], color=SERIES[s], lw=2.0)[0] for s in range(cos.shape[1])]
    ax_c.set_xlim(0, max(n - 1, 1)); ax_c.set_ylim(-0.08, 1.44)
    ax_c.set_xlabel("L-BFGS iteration")
    ax_c.set_ylabel(r"$\cos(\Delta\phi)$   (initial field)", labelpad=8)
    ax_c.grid(alpha=0.18, lw=0.6, color=INK2)
    ax_c.axhline(1.0, color=INK2, lw=0.8, ls=":")
    prev, bounds = None, []
    for i, m in enumerate(M):
        if prev is not None and m["stage"] != prev:
            bounds.append((i, m["stage"]))
        prev = m["stage"]
    for b, nm in bounds:
        ax_c.axvline(b, color=INK2, lw=0.8, ls="--", alpha=0.7)
        ax_c.text(b, 1.455, nm.replace("k_max=", "$k_{\\rm max}$="), color=INK2,
                  fontsize=8, ha="center", va="bottom")

    sup = fig.suptitle("", color=INK, fontsize=13, y=0.965)
    fig.text(0.065, 0.018,
             f"Field-level MAP | RES={meta['res']}, $L$={box:.0f} $h^{{-1}}$Mpc "
             f"($dx$={meta['dx']:.3f}), $z=0$ | DESI-LRG shot noise "
             f"$1/\\bar{{n}}dx^3$ with $\\bar{{n}}$={meta['n_bar']:.1e}: rms noise is "
             f"{onp.sqrt(meta['noise_frac']):.1f}$\\times$ rms signal | bias fixed at truth, "
             f"cold start, $k_{{\\rm max}}$ ladder + taper\n"
             f"asinh stretch (field skew $\\approx$ 23); truth and fit share one colour scale; "
             f"full native resolution, no smoothing applied to either panel.",
             color=INK2, fontsize=8.6, linespacing=1.55)

    def update(i):
        im.set_data(stretch(frames[i]).T)
        for s, ln in enumerate(lines):
            ln.set_data(its[:i + 1], cos[:i + 1, s])
            ln.set_label(f"{labels[s]}   {cos[i, s]:+.2f}")
        lg = ax_c.legend(title="$k$ shell [$h$/Mpc]   $\\cos(\\Delta\\phi)$", fontsize=8.5,
                         title_fontsize=8.5, loc="upper center", ncol=5,
                         bbox_to_anchor=(0.5, 0.995), columnspacing=1.6,
                         framealpha=0.93, edgecolor=INK2)
        plt.setp(lg.get_texts(), color=INK2)
        r = frames[i] - truth
        stg = M[i]["stage"].replace("k_max=", "$k_{\\rm max}$=")
        ax_f.set_title(f"MAP FIT — {stg}, iter {max(M[i]['it'], 0)}   "
                       f"(resid rms {r.std():.2f})", color=INK)
        sup.set_text(f"Late-time field at $z=0$: truth vs MAP fit      "
                     f"$-\\ln P$ = {M[i]['nlp']:.4e}")
        return [im, *lines]

    out = OUTDIR / f"heft_map_latetime_res{meta['res']}_L{box:.0f}_z0{tag}.mp4"
    animation.FuncAnimation(fig, update, frames=n, blit=False).save(
        out, writer=animation.FFMpegWriter(fps=12, bitrate=3000), dpi=125)
    print(f"saved {out}  ({n} frames)")
    fig.savefig(str(out).replace(".mp4", "_final.png"), dpi=150)
    print("saved final-frame PNG")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        main(Path("/pscratch/sd/c/cjacobus/hyppm_runs/map_movie_latetime_smoke"), "_smoke")
    else:
        main()
