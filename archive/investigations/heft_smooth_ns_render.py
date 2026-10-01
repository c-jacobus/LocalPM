"""Renders the continuous N_s homotopy MAP to mp4.

Three panels, and the middle one is the point of the figure:

  * truth | fit, both at the full 128^2 native mesh with NO smoothing. `N_g` never changes along
    this path, so unlike the resolution ladder there is no coarse-pixel stage to show.
  * a SCHEDULE BAR: the current BullFrog step lengths drawn as segments of a unit-width bar, with
    the newest (growing) step highlighted. This is the mechanism -- a short step appears at the
    end, grows while the others shrink, and when all are equal the process repeats -- and it is
    much easier to read as a deforming bar than as a number.
  * the per-shell `cos(dphi)` traces, with `s` itself overplotted on a twin right axis so the
    model's position along the homotopy is visible against the inference's progress.

Colour follows the previous late-time animations exactly (sequential single-hue ramp verified
monotone in L*, asinh stretch) so all of them can be read side by side.
"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
_FFMPEG = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"
if Path(_FFMPEG).exists():
    matplotlib.rcParams["animation.ffmpeg_path"] = _FFMPEG
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap

from hyppm.inference.smooth_step_schedule import interval_fractions

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/pscratch/sd/c/cjacobus/hyppm_runs/smooth_ns_movie")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
OUTDIR = Path(__file__).resolve().parent.parent / "results"

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
BAR_OLD, BAR_NEW = "#c9d6e6", "#eb6834"
S_ASINH = 1.0

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 11.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": INK, "axes.linewidth": 1.0, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def stretch(a):
    return onp.arcsinh(a / S_ASINH)


def main():
    meta = json.loads((SRC / "meta.json").read_text())
    M = meta["meta"]
    z = onp.load(SRC / "frames.npz")
    frames = [z[f"f{i}"] for i in range(len(M))]
    truth = z["truth"]
    box, n = meta["boxsize"], len(M)
    n_max = meta["n_s_final"]
    lo, hi = stretch(truth).min(), stretch(truth).max()
    labels = [f"{meta['k_edges'][i]:.3f}-{meta['k_edges'][i+1]:.3f}"
              for i in range(len(meta["k_edges"]) - 1)]
    cos = onp.asarray([m["cos"] for m in M])
    its = onp.asarray([max(m["it"], 0) for m in M])
    svals = onp.asarray([m["s"] for m in M])

    fig = plt.figure(figsize=(11.24, 7.35), dpi=140)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.30, 0.17, 0.92],
                          width_ratios=[1, 1, 0.045], hspace=0.46, wspace=0.22)
    ax_t = fig.add_subplot(gs[0, 0]); ax_f = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2]); ax_b = fig.add_subplot(gs[1, :2])
    ax_c = fig.add_subplot(gs[2, :])
    fig.subplots_adjust(left=0.065, right=0.90, bottom=0.185, top=0.895)

    ext = [0, box, 0, box]
    ax_t.imshow(stretch(truth).T, origin="lower", extent=ext, cmap=SEQ, vmin=lo, vmax=hi,
                interpolation="nearest")
    ax_t.set_title(f"TRUTH  $\\delta_g^{{\\,s}}(z=0)$   [{truth.shape[0]}$^2$ px, no smoothing]",
                   color=INK)
    im = ax_f.imshow(stretch(frames[0]).T, origin="lower", extent=ext, cmap=SEQ, vmin=lo,
                     vmax=hi, interpolation="nearest")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"asinh($\delta_g^{\,s}$)", color=INK)
    for ax in (ax_t, ax_f):
        ax.set_xlabel(r"$x$  [$h^{-1}$Mpc]")
        ax.set_aspect("equal")
    ax_t.set_ylabel(r"$y$  [$h^{-1}$Mpc]")

    # --- the schedule bar: current step lengths, newest segment highlighted
    ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1)
    ax_b.set_yticks([]); ax_b.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xticklabels(["$a_{\\rm ini}$", "", "growth factor $D$", "", "$a$=1"], fontsize=9)
    ax_b.tick_params(axis="x", length=0, top=False)
    ax_b.set_ylabel("steps", fontsize=9.5, rotation=0, ha="right", va="center", labelpad=10)
    bar_patches = []

    lines = [ax_c.plot([], [], color=SERIES[s], lw=2.0)[0] for s in range(cos.shape[1])]
    ax_c.set_xlim(0, max(int(its[-1]), 1)); ax_c.set_ylim(-0.08, 1.66)
    ax_c.set_xlabel("L-BFGS iteration")
    ax_c.set_ylabel(r"$\cos(\Delta\phi)$   (initial field)", labelpad=8)
    ax_c.grid(alpha=0.18, lw=0.6, color=INK2)
    ax_c.axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax_s = ax_c.twinx()
    ax_s.set_ylim(0.5, n_max + 1.7)
    ax_s.set_ylabel(r"$s$  (continuous step count)", color=INK2, labelpad=6)
    ax_s.tick_params(axis="y", colors=INK2)
    ax_s.spines["right"].set_color(INK2)
    (s_line,) = ax_s.plot([], [], color=INK, lw=1.5, ls="--", alpha=0.75)

    kms = onp.asarray([m["k_max"] for m in M])
    slaved = float(kms.max() - kms.min()) > 1e-9
    kmin, kmax = float(kms.min()), float(kms.max())
    sup = fig.suptitle("", fontsize=13.5, y=0.972, color=INK)
    cap = (f"Continuous $N_s$ homotopy: a step is appended at zero length, grows while the "
           f"others shrink until all are equal, then the process repeats  ($s$: 1$\\to${n_max})\n"
           f"$L$={box:.0f} $h^{{-1}}$Mpc, RES={meta['res']}, $z$=0  |  $N_g$ FIXED (no "
           f"prolongation, no spectral truncation)  |  " + (
               f"$k_{{\\rm max}}$ SLAVED to $s$: {kmin:.3f}$\\to${kmax:.3f}, from the measured "
               f"transfer $T(k;s)$" if slaved else
               f"$k_{{\\rm max}}$={meta['k_max']:.3f} fixed")
           + f"  |  $R_L$={meta['R_L']:.3f} $h^{{-1}}$Mpc, INVARIANT\n"
           f"{meta['n_compiles']} quantized $s$ stops; ramp over the first "
           f"{meta['ramp_frac']:.0%} of iterations then held  |  Gauss-Hermite $n_q$="
           f"{meta['n_q']}, $\\sigma(v_\\parallel)$={meta['sigma_v_kms']:.0f} km/s  |  DESI-LRG "
           f"shot noise, rms noise = {onp.sqrt(meta['noise_frac']):.1f}$\\times$ rms signal")
    fig.text(0.5, 0.012, cap, ha="center", color=INK2, fontsize=8.0, linespacing=1.6)

    def update(i):
        im.set_data(stretch(frames[i]).T)
        s = svals[i]
        fr = interval_fractions(s, n_max=n_max)
        for p in bar_patches:
            p.remove()
        bar_patches.clear()
        x0, t = 0.0, s - int(onp.floor(s + 1e-12))
        for j, w in enumerate(fr):
            new = (t > 1e-9) and (j == len(fr) - 1)
            bar_patches.append(ax_b.add_patch(plt.Rectangle(
                (x0, 0.12), w, 0.76, facecolor=BAR_NEW if new else BAR_OLD,
                edgecolor=INK, lw=0.9)))
            x0 += w
        for sh, ln in enumerate(lines):
            ln.set_data(its[:i + 1], cos[:i + 1, sh])
            ln.set_label(f"{labels[sh]}   {cos[i, sh]:+.2f}")
        s_line.set_data(its[:i + 1], svals[:i + 1])
        lg = ax_c.legend(title="$k$ shell [$h$/Mpc]   $\\cos(\\Delta\\phi)$", fontsize=8.5,
                         title_fontsize=8.5, loc="upper center", ncol=5,
                         bbox_to_anchor=(0.5, 0.995), columnspacing=1.6,
                         framealpha=0.93, edgecolor=INK2)
        plt.setp(lg.get_texts(), color=INK2)
        ax_f.set_title(f"MAP FIT — $s$={s:.3f} ({len(fr)} steps)"
                       + (f", $k_{{\\rm max}}$={M[i]['k_max']:.3f}" if slaved else "")
                       + f", iter {max(M[i]['it'], 0)}", color=INK)
        sup.set_text(f"Late-time redshift-space field at $z=0$: truth vs continuous-$N_s$ MAP"
                     f"      $-\\ln P$ = {M[i]['nlp']:.4e}")
        return [im, s_line, *lines, *bar_patches]

    out = OUTDIR / f"heft_smooth_ns_res{meta['res']}_L{box:.0f}_z0{TAG}.mp4"
    animation.FuncAnimation(fig, update, frames=n, blit=False).save(
        str(out), writer="ffmpeg", fps=12, dpi=140)
    print(f"saved {out}  ({n} frames)")
    update(n - 1)
    fig.savefig(str(out).replace(".mp4", "_final.png"), dpi=140)
    print("saved final-frame PNG")


if __name__ == "__main__":
    main()
