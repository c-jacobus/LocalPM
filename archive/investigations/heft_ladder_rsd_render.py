"""Renders the (N_s, N_g) continuation-ladder + redshift-space-dispersion MAP run to mp4.

Two rendering decisions specific to THIS method, both load-bearing rather than cosmetic:

  * the fit panel is drawn at each rung's OWN NATIVE MESH with `interpolation="nearest"` --
    32^2, then 64^2, then 128^2 -- on a fixed physical extent. The ladder's mechanism IS the
    mesh refining, so smoothing the coarse rungs up to the display grid would hide the one thing
    the animation exists to show. The truth panel stays at 128^2 throughout, so the two panels
    are deliberately NOT pixel-matched at the coarse rungs; that asymmetry is the point.
  * no smoothing of either panel at the final rung, per the same argument as the previous
    animation: the z=0 field is the quantity the likelihood is written on.

Colour follows the previous late-time animation exactly (sequential single-hue ramp, verified
monotone in L*, asinh stretch) so the two figures can be read side by side. The field here is
`delta_g^s` -- redshift-space -- with a smaller dynamic range than the real-space one, because
the LOS dispersion kernel and the fixed R_L operator smoothing both suppress small scales.
"""
import json
from pathlib import Path

import sys

import numpy as onp
import matplotlib
matplotlib.use("Agg")
_FFMPEG = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"
if Path(_FFMPEG).exists():
    matplotlib.rcParams["animation.ffmpeg_path"] = _FFMPEG
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap

import sys

TAPER_DLNK = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/pscratch/sd/c/cjacobus/hyppm_runs/ladder_rsd_movie")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
OUTDIR = Path(__file__).resolve().parent.parent / "results"

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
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
    box = meta["boxsize"]
    n = len(frames)

    lo, hi = stretch(truth).min(), stretch(truth).max()
    labels = [f"{meta['k_edges'][i]:.3f}-{meta['k_edges'][i+1]:.3f}"
              for i in range(len(meta["k_edges"]) - 1)]
    cos = onp.asarray([m["cos"] for m in M])
    # x-axis must be CUMULATIVE L-BFGS ITERATIONS, not the frame index: the snapshot stride
    # differs per rung (3/2/1), so frame index and iteration are not the same axis and labelling
    # one as the other misstates how much work each rung actually did.
    its, off = [], 0
    for i, m in enumerate(M):
        if i and (m["n_g"], m["n_s"]) != (M[i - 1]["n_g"], M[i - 1]["n_s"]):
            off += max(mm["it"] for mm in M[:i]
                       if (mm["n_g"], mm["n_s"]) == (M[i - 1]["n_g"], M[i - 1]["n_s"])) + 1
        its.append(off + max(m["it"], 0))
    its = onp.asarray(its)

    fig = plt.figure(figsize=(11.24, 6.6), dpi=140)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.32, 1.0], width_ratios=[1, 1, 0.045],
                          hspace=0.40, wspace=0.22)
    ax_t = fig.add_subplot(gs[0, 0]); ax_f = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2]); ax_c = fig.add_subplot(gs[1, :])
    fig.subplots_adjust(left=0.065, right=0.90, bottom=0.205, top=0.885)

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

    lines = [ax_c.plot([], [], color=SERIES[s], lw=2.0)[0] for s in range(cos.shape[1])]
    ax_c.set_xlim(0, max(int(its[-1]), 1)); ax_c.set_ylim(-0.08, 1.44)
    ax_c.set_xlabel("L-BFGS iteration (cumulative across rungs)")
    ax_c.set_ylabel(r"$\cos(\Delta\phi)$   (initial field)", labelpad=8)
    ax_c.grid(alpha=0.18, lw=0.6, color=INK2)
    ax_c.axhline(1.0, color=INK2, lw=0.8, ls=":")

    bounds = [i for i in range(1, n)
              if (M[i]["n_g"], M[i]["n_s"]) != (M[i - 1]["n_g"], M[i - 1]["n_s"])]
    for i, b in enumerate([0] + bounds):
        m = M[b]
        ax_c.axvline(its[b], color=INK2, lw=0.8, ls="--", alpha=0.7)
        ax_c.text(its[b], 1.455, f"$N_s$={m['n_s']}, $N_g$={m['n_g']}, "
                  f"$k_{{\\rm max}}$={m['k_max']:.3f}",
                  color=INK2, fontsize=8.2, ha="left", va="bottom")

    sup = fig.suptitle("", fontsize=13.5, y=0.968, color=INK)
    taper = float(onp.log(meta["rungs"][-1].get("taper_width", 1.284))) \
        if "taper_width" in meta["rungs"][-1] else TAPER_DLNK
    cap = (f"Step/RES continuation ladder + redshift-space dispersion deposit  "
           f"(DESIGN_ladder_and_painting.md Part I + sec 6)\n"
           f"$L$={box:.0f} $h^{{-1}}$Mpc, final RES={meta['res']}, $z$=0  |  "
           f"$N_s$: {'$\\to$'.join(str(r['n_s']) for r in meta['rungs'])}, "
           f"$N_g$: {'$\\to$'.join(str(r['n_g']) for r in meta['rungs'])}, "
           f"$k_{{\\rm max}}$: {'$\\to$'.join('%.3f' % r['k_max'] for r in meta['rungs'])}, "
           f"taper $\\Delta\\ln k$={taper:.2f}  |  $R_L$={meta['R_L']:.3f} $h^{{-1}}$Mpc, "
           f"INVARIANT\n"
           f"Gauss-Hermite $n_q$={meta['n_q']}, $\\sigma(v_\\parallel)$="
           f"{meta['sigma_v_kms']:.0f} km/s ({meta['sigma_x_med_cells']:.2f} cells median)  |  "
           f"DESI-LRG shot noise, rms noise = {onp.sqrt(meta['noise_frac']):.1f}$\\times$ rms "
           f"signal  |  fit at each rung's OWN native mesh, no smoothing")
    fig.text(0.5, 0.013, cap, ha="center", color=INK2, fontsize=8.0, linespacing=1.6)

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
        m = M[i]
        ax_f.set_title(f"MAP FIT — $N_s$={m['n_s']}, $N_g$={m['n_g']}, "
                       f"$k_{{\\rm max}}$={m['k_max']:.3f}, iter {max(m['it'], 0)}", color=INK)
        sup.set_text(f"Late-time redshift-space field at $z=0$: truth vs ladder MAP      "
                     f"$-\\ln P$ = {m['nlp']:.4e}")
        return [im, *lines]

    out = OUTDIR / f"heft_ladder_rsd_res{meta['res']}_L{box:.0f}_z0{TAG}.mp4"
    animation.FuncAnimation(fig, update, frames=n, blit=False).save(
        str(out), writer="ffmpeg", fps=12, dpi=140)
    print(f"saved {out}  ({n} frames)")
    update(n - 1)
    fig.savefig(str(out).replace(".mp4", "_final.png"), dpi=140)
    print("saved final-frame PNG")


if __name__ == "__main__":
    main()
