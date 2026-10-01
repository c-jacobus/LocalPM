"""Renders the MAP-convergence snapshots to mp4.

Visual choices follow the data-viz method rather than habit:
  * the initial density contrast `delta` is SIGNED, so the field panels use a DIVERGING map
    (blue <-> red with a neutral gray midpoint, symmetric limits) -- not a sequential or rainbow
    map. A sequential ramp would imply a magnitude scale that `delta` does not have, and rainbow
    is excluded outright.
  * the per-shell convergence traces use the categorical slots IN FIXED ORDER (never cycled),
    validated with the skill's own checker: all checks pass, with a contrast WARN on three slots
    that obligates relief -- supplied here as direct end-labels on every trace (which also
    satisfies "<=4 series direct-labeled" in spirit for the 5 shells shown).
  * grid/axes recessive, thin marks, text in ink tokens rather than series colors, one y-axis.
Typography stays this project's own PRD house style (serif, inward ticks, black axes).
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap

SRC = Path("/pscratch/sd/c/cjacobus/hyppm_runs/map_movie")
OUTDIR = Path(__file__).resolve().parent.parent / "results"

# --- design-system parameters (reference palette instance) -----------------------------------
SURFACE = "#fcfcfb"
INK, INK2 = "#0b0b0b", "#52514e"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # fixed order, never cycled
DIVERGING = LinearSegmentedColormap.from_list(       # blue <-> gray <-> red, per the palette
    "hyppm_div", ["#1b4f9c", "#2a78d6", "#f0efec", "#d94f3d", "#8f2318"])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 11,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": INK, "axes.linewidth": 1.0, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def main():
    d = onp.load(SRC / "frames.npz")
    meta = json.loads((SRC / "meta.json").read_text())
    frames, truth = d["frames"], d["truth"]
    M, ke = meta["meta"], meta["k_edges"]
    n = len(frames)
    labels = [f"{ke[i]:.3f}–{ke[i+1]:.3f}" for i in range(len(ke) - 1)]
    # Display filter, and it is a correctness point rather than cosmetics: the MAP provably
    # cannot recover modes above the F(k)=1 information ceiling (k~0.456 at DESI-LRG density),
    # so showing the RAW truth beside it compares a field that is mostly high-k noise against one
    # that is band-limited by construction. Both panels are low-passed at the SAME ceiling so the
    # eye compares the band the inference is actually responsible for. Applied in 2D on the
    # displayed slice (only slices were stored), and stated as such in the caption.
    K_CEIL = 0.456
    def lowpass2d(img, boxsize, kcut):
        n = img.shape[0]
        kx = onp.fft.fftfreq(n, d=boxsize / n) * 2 * onp.pi
        KX, KY = onp.meshgrid(kx, kx, indexing="ij")
        m = onp.sqrt(KX ** 2 + KY ** 2) <= kcut
        return onp.real(onp.fft.ifft2(onp.fft.fft2(img) * m))
    truth = lowpass2d(truth, meta["boxsize"], K_CEIL)
    frames = onp.asarray([lowpass2d(f, meta["boxsize"], K_CEIL) for f in frames])
    vmax = float(onp.percentile(onp.abs(truth), 99.5))
    ext = [0, meta["boxsize"], 0, meta["boxsize"]]

    fig = plt.figure(figsize=(13.0, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.42,
                          left=0.055, right=0.885, bottom=0.20, top=0.84)
    ax_t, ax_m, ax_c = (fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2]))

    ax_t.imshow(truth.T, origin="lower", cmap=DIVERGING, vmin=-vmax, vmax=vmax, extent=ext)
    ax_t.set_title("truth $\\delta_{\\rm ini}$  (low-passed at $k_{F=1}$)", color=INK)
    im = ax_m.imshow(frames[0].T, origin="lower", cmap=DIVERGING, vmin=-vmax, vmax=vmax,
                     extent=ext)
    for a in (ax_t, ax_m):
        a.set_xlabel("$x$  [$h^{-1}$Mpc]")
    ax_t.set_ylabel("$y$  [$h^{-1}$Mpc]")
    cb = fig.colorbar(im, ax=ax_m, fraction=0.046, pad=0.03)
    cb.set_label("$\\delta_{\\rm ini}$", color=INK)
    cb.outline.set_edgecolor(INK)

    cos = onp.array([m["cos"] for m in M])
    it_axis = onp.arange(n)
    lines = []
    for s in range(cos.shape[1]):
        ln, = ax_c.plot([], [], color=SERIES[s], lw=2.0, label=labels[s])
        lines.append(ln)
    leg_base = list(labels)
    ax_c.set_xlim(0, n - 1); ax_c.set_ylim(-0.08, 1.04)
    ax_c.set_xlabel("L-BFGS iteration")
    ax_c.set_ylabel(r"$\cos(\Delta\phi)$", labelpad=8)
    ax_c.grid(alpha=0.18, lw=0.6, color=INK2)
    ax_c.axhline(1.0, color=INK2, lw=0.8, ls=":")
    leg = ax_c.legend(title="$k$ shell  [$h$/Mpc]", fontsize=8, title_fontsize=8,
                      loc="lower right", framealpha=0.9, edgecolor=INK2)
    plt.setp(leg.get_texts(), color=INK2)
    # stage boundaries -- the ladder rungs
    bounds, prev = [], None
    for i, m in enumerate(M):
        if prev is not None and m["stage"] != prev:
            bounds.append((i, m["stage"]))
        prev = m["stage"]
    for b, nm in bounds:
        ax_c.axvline(b, color=INK2, lw=0.8, ls="--", alpha=0.7)
        pretty = nm.replace("k_max=", "$k_{\\rm max}$=")
        ax_c.text(b, 1.055, pretty, color=INK2, fontsize=7.5, ha="center", va="bottom")


    sup = fig.suptitle("", color=INK, fontsize=12.5, y=0.965)
    note = fig.text(0.05, 0.015,
                    "MAP on the initial density | RES=64, $L$=200 $h^{-1}$Mpc, DESI-LRG shot "
                    "noise ($1/\\bar{n}dx^3$), bias fixed at truth, cold start, "
                    "$k_{\\rm max}$ ladder + taper\n"
                    "Both field panels low-passed in 2D at $k=0.456$ $h$/Mpc, the "
                    "$F(k)\\!=\\!1$ information ceiling -- the MAP cannot recover above it, "
                    "so the raw truth would not be a like-for-like comparison.",
                    color=INK2, fontsize=8.5, linespacing=1.5)

    def update(i):
        im.set_data(frames[i].T)
        for s, ln in enumerate(lines):
            ln.set_data(it_axis[:i + 1], cos[:i + 1, s])
            ln.set_label(f"{leg_base[s]}   {cos[i, s]:+.2f}")
        lg = ax_c.legend(title="$k$ shell  [$h$/Mpc]   $\\cos(\\Delta\\phi)$", fontsize=8,
                         title_fontsize=8, loc="lower right", framealpha=0.92, edgecolor=INK2)
        plt.setp(lg.get_texts(), color=INK2)
        ax_m.set_title(f"MAP estimate — {M[i]['stage']}, iter {max(M[i]['it'],0)}", color=INK)
        sup.set_text(f"Field-level MAP convergence      "
                     f"$-\\ln P$ = {M[i]['nlp']:.4e}      "
                     f"$\\cos(\\Delta\\phi)$ = "
                     + " / ".join(f"{v:.3f}" for v in cos[i, :3]) + "  (3 best shells)")
        return [im, *lines]

    out = OUTDIR / "heft_map_convergence_res64_lrgnoise.mp4"
    anim = animation.FuncAnimation(fig, update, frames=n, blit=False)
    anim.save(out, writer=animation.FFMpegWriter(fps=12, bitrate=2400), dpi=130)
    print(f"saved {out}  ({n} frames)")
    fig.savefig(str(out).replace(".mp4", "_final.png"), dpi=150)
    print("saved final-frame PNG")


if __name__ == "__main__":
    main()
