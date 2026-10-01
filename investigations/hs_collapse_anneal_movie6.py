"""6-panel movie of the collapse-only anneal: initial conditions, dark-matter density and galaxy
density, TARGET row against FIT row -- the layout of `chunk_infer_galaxy_movie_rsd.py` (PHASE
27.5), for the single-box collapse-only runs of `hs_collapse_anneal.py`.

    col 0   delta_IC          slab mean, 4 Mpc/h Gaussian (that renderer's GM_ICSMOOTH), RdBu_r
    col 1   rho/rho_bar       real-space DM density at z=0, house TSC deposit + asinh + SEQ
    col 2   delta_g^s         redshift-space galaxy density, SMOOTHED BY THE LIKELIHOOD'S OWN
                              KERNEL at that frame: the taper W(k; k_max) the objective applies
                              to the residual, applied to both rows -- so the two panels are
                              exactly the two things the likelihood compares

    row 0   TARGET  the truth IC and truth DM at s = 8; the galaxy panel is the DATA (the noisy
                    target the fit sees), not the clean truth
    row 1   FIT     the iterate, forwarded at that frame's OWN step count s -- so the DM column
                    shows whether halos have formed at the current stage of the step anneal

Plane: a 10 Mpc/h slab across y; (x, z) contains the line of sight, so redshift-space
distortion is visible. Colour scales are set by the TARGET row and shared with the FIT row; the
galaxy scale is reset per frame because the kernel changes. No other processing.

Usage: python hs_collapse_anneal_movie6.py <run_dir> <out.mp4>
"""
import json
import os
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
from scipy.ndimage import gaussian_filter

SRC = Path(sys.argv[1])
OUTP = Path(sys.argv[2]).resolve()
FPS = int(os.environ.get("GM_FPS", "4"))
IC_SMOOTH = float(os.environ.get("GM_ICSMOOTH", "4.0"))
SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
DPI = 170
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Computer Modern Roman",
                                           "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.labelsize": 13, "axes.titlesize": 12.5,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2,
    "figure.facecolor": "white", "savefig.facecolor": "white"})

PIN = 2.85
L_, R_, T_, B_, GX, GY, CB = 1.30, 0.22, 1.05, 1.55, 0.18, 0.18, 0.20
CB_Y = 0.62
FW, FH = L_ + R_ + 2 * GX + 3 * PIN, T_ + B_ + GY + 2 * PIN


def main():
    z = onp.load(SRC / "frames.npz")
    M = json.load(open(SRC / "meta.json"))
    box, dx = M["boxsize"], M["dx"]
    meta = M["meta"]
    n = len(meta)
    ext = [0, box, 0, box]
    ke = M["k_edges"]
    sig = IC_SMOOTH / dx

    ic_t = gaussian_filter(z["six_truth_ic"], sig, mode="wrap")
    dm_t = z["six_truth_dm"]
    icl = float(onp.percentile(onp.abs(ic_t), 99.5))
    dml = (float(onp.percentile(onp.arcsinh(dm_t), 0.5)),
           float(onp.percentile(onp.arcsinh(dm_t), 99.9)))

    fig = plt.figure(figsize=(FW, FH), dpi=DPI)
    axes, ims = [], {}
    for r in range(2):
        yy = (B_ + (1 - r) * (PIN + GY)) / FH
        row = []
        for c in range(3):
            a = fig.add_axes([(L_ + c * (PIN + GX)) / FW, yy, PIN / FW, PIN / FH])
            a.set_xlim(0, box); a.set_ylim(0, box)
            tk = [0, 50, 100, 150, 200, 250]
            a.set_xticks(tk); a.set_yticks(tk)
            if c > 0:
                a.set_yticklabels([])
            a.tick_params(which="both", direction="in", top=True, right=True)
            if r == 0:
                a.set_title([r"initial conditions  $\delta_{\rm IC}$",
                             r"dark matter  $\rho/\bar\rho$  ($z=0$)",
                             r"galaxies  $\delta_g^{\,s}$, likelihood-smoothed"][c], pad=6)
                a.set_xticklabels([])
            else:
                a.set_xlabel(r"$x \quad [h^{-1}\,\mathrm{Mpc}]$", labelpad=2)
            if c == 0:
                a.set_ylabel(r"$z_{\rm LOS} \quad [h^{-1}\,\mathrm{Mpc}]$")
                a.text(-0.36, 0.5, ["TARGET", "FIT"][r], transform=a.transAxes, rotation=90,
                       va="center", ha="center", fontsize=13.5, weight="bold", color="0.15")
            row.append(a)
        axes.append(row)

    def dat(i):
        return (gaussian_filter(z[f"six_ic{i}"], sig, mode="wrap"), z[f"six_dm{i}"],
                z[f"six_dsm{i}"], z[f"six_gsm{i}"])

    ic_f, dm_f, g_t, g_f = dat(0)
    gl = (float(onp.percentile(onp.arcsinh(g_t / 3), 0.5)),
          float(onp.percentile(onp.arcsinh(g_t / 3), 99.9)))
    kw = dict(origin="lower", extent=ext, interpolation="nearest", aspect="auto")
    ims["ic_t"] = axes[0][0].imshow(ic_t.T, cmap="RdBu_r", vmin=-icl, vmax=icl, **kw)
    ims["dm_t"] = axes[0][1].imshow(onp.arcsinh(dm_t).T, cmap=SEQ, vmin=dml[0], vmax=dml[1], **kw)
    ims["g_t"] = axes[0][2].imshow(onp.arcsinh(g_t / 3).T, cmap=SEQ, vmin=gl[0], vmax=gl[1], **kw)
    ims["ic_f"] = axes[1][0].imshow(ic_f.T, cmap="RdBu_r", vmin=-icl, vmax=icl, **kw)
    ims["dm_f"] = axes[1][1].imshow(onp.arcsinh(dm_f).T, cmap=SEQ, vmin=dml[0], vmax=dml[1], **kw)
    ims["g_f"] = axes[1][2].imshow(onp.arcsinh(g_f / 3).T, cmap=SEQ, vmin=gl[0], vmax=gl[1], **kw)

    cax = fig.add_axes([L_ / FW, CB_Y / FH, PIN / FW, CB / FH])
    cb = fig.colorbar(ims["ic_t"], cax=cax, orientation="horizontal")
    cb.set_label(r"$\delta_{\rm IC}$  (slab mean, 4 $h^{-1}$Mpc)", fontsize=10)
    cax = fig.add_axes([(L_ + PIN + GX) / FW, CB_Y / FH, PIN / FW, CB / FH])
    cb = fig.colorbar(ims["dm_t"], cax=cax, orientation="horizontal")
    vals = [v for v in (0, 1, 3, 10, 30, 100) if dml[0] <= onp.arcsinh(v) <= dml[1]]
    cb.set_ticks([onp.arcsinh(v) for v in vals]); cb.set_ticklabels([f"{v:g}" for v in vals])
    cb.set_label(r"$\rho/\bar\rho$  (asinh)", fontsize=10)
    cax = fig.add_axes([(L_ + 2 * (PIN + GX)) / FW, CB_Y / FH, PIN / FW, CB / FH])
    fig.colorbar(ims["g_t"], cax=cax, orientation="horizontal").set_label(
        r"${\rm asinh}(\delta_g^{\,s}/3)$, rescaled per frame", fontsize=10)
    head = fig.text(0.5, 1 - 0.14 / FH, "", ha="center", va="top", fontsize=12)
    sub = fig.text(0.5, 1 - 0.44 / FH, "", ha="center", va="top", fontsize=10.2, color="0.25",
                   linespacing=1.45)

    def update(i):
        ic_f, dm_f, g_t, g_f = dat(i)
        gl = (float(onp.percentile(onp.arcsinh(g_t / 3), 0.5)),
              float(onp.percentile(onp.arcsinh(g_t / 3), 99.9)))
        ims["ic_f"].set_data(ic_f.T)
        ims["dm_f"].set_data(onp.arcsinh(dm_f).T)
        for k, arr in (("g_t", g_t), ("g_f", g_f)):
            ims[k].set_data(onp.arcsinh(arr / 3).T)
            ims[k].set_clim(*gl)
        m = meta[i]
        km = m["k_max"]
        head.set_text(f"collapse-only anneal   iteration {max(m['it'], 0)}   "
                      f"$s$ = {m['s']:.2f} steps   $k_{{\\max}}$ = {km:.3f}")
        sub.set_text(f"likelihood kernel: full weight for $k < {km/onp.sqrt(6):.3f}$, zero "
                     f"above ${min(km*onp.sqrt(6), onp.sqrt(3)*onp.pi*128/box):.3f}$ "
                     r"$h\,{\rm Mpc}^{-1}$" + "\n" + r"initial-field $\cos\Delta\phi$:  "
                     + "   ".join(f"{ke[j]:.3f}-{ke[j+1]:.3f}: {m['cos'][j]:+.2f}"
                                  for j in range(4)))
        return list(ims.values()) + [head, sub]

    if os.environ.get("GM_FRAME"):
        for fi in [int(v) for v in os.environ["GM_FRAME"].split(",")]:
            update(fi)
            fp = str(OUTP).replace(".mp4", f"_frame{fi:03d}.png")
            fig.savefig(fp, dpi=DPI)
            print(f"saved {fp}")
        return
    update(0)
    anim = animation.FuncAnimation(fig, update, frames=n, blit=False)
    anim.save(str(OUTP), writer=animation.FFMpegWriter(fps=FPS, bitrate=4000))
    update(n - 1)
    fig.savefig(str(OUTP).replace(".mp4", "_final.png"), dpi=DPI)
    print(f"saved {OUTP} ({n} frames) and _final.png")


if __name__ == "__main__":
    main()
