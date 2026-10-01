"""The WHOLE parent volume over a lightcone-HMC chain: what the data hold, and what is free.

The six-panel movies show the OBSERVED cube. This shows the entire 500 Mpc/h parent box the prior
lives on, with the observed corner cube outlined. Started at the truth, the contrast is the point:
inside the cube the likelihood holds the field in place, outside it the sampler is free and the
initial field drifts away from where it started -- sec 32's survey-window result, animated, in
lightcone geometry.

usage: python lightcone_fullbox_movie.py [TAG] [SEED] [KIND]   (defaults _fb, 0, hmc)
       KIND = hmc (a chain; "chain state") or anneal (the sec 60 optimisation loop; its
       Rao-Blackwellised estimate, started from the Wiener filter)
"""
import sys

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

from hs_plot_statplots_style import FIG
from cmap import Colormap                # cmocean:balance -- the project's delta colormap

R = "/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_hmc"


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "_fb"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    kind = sys.argv[3] if len(sys.argv) > 3 else "hmc"
    z = onp.load(f"{R}/fullbox_{seed}{tag}.npz")
    fr, truth = z["frames"], z["truth"]
    nc, dx, box = int(z["nc"]), float(z["dx"]), float(z["box"])
    sig = 2.0
    tr = gaussian_filter(truth, sig, mode="wrap")
    lim = float(onp.percentile(onp.abs(tr), 99.5))
    ext = [0, box, 0, box]
    obs = nc * dx

    fig, ax = plt.subplots(1, 2, figsize=(11.6, 6.0))
    ims = []
    titles = (("truth (the field the chain started from)", "chain state") if kind == "hmc" else
              ("truth", "loop estimate (held modes at Wiener mean)"))
    for a, lab in zip(ax, titles):
        im = a.imshow(tr.T, origin="lower", extent=ext, cmap=Colormap('cmocean:balance').to_mpl(), vmin=-lim, vmax=lim)
        a.add_patch(Rectangle((0, 0), obs, obs, fill=False, ec="k", lw=1.8, ls="--"))
        a.set_title(lab, fontsize=11)
        a.set_xlabel(r"$x\quad[h^{-1}\,\mathrm{Mpc}]$")
        a.tick_params(which="both", direction="in", top=True, right=True)
        ims.append(im)
    ax[0].set_ylabel(r"$z_{\rm LOS}\quad[h^{-1}\,\mathrm{Mpc}]$")
    ax[0].text(obs * 0.5, obs * 0.5, "observed", ha="center", va="center", fontsize=9)
    cb = fig.colorbar(ims[1], ax=ax, fraction=0.025, pad=0.02)
    cb.set_label(r"$\delta_{\rm IC}$ (smoothed)")
    sup = fig.suptitle("", fontsize=12)

    out = FIG / f"lightcone_fullbox{tag}{'' if seed == 0 else f'_seed{seed}'}.mp4"
    w = FFMpegWriter(fps=6, bitrate=2400)
    with w.saving(fig, str(out), dpi=130):
        for i, f in enumerate(fr):
            ims[1].set_data(gaussian_filter(f, sig, mode="wrap").T)
            ins = onp.corrcoef(truth[:nc, :nc].ravel(), f[:nc, :nc].ravel())[0, 1]
            m = onp.ones(truth.shape, bool)
            m[:nc, :nc] = False
            outc = onp.corrcoef(truth[m].ravel(), f[m].ravel())[0, 1]
            head = "lightcone HMC" if kind == "hmc" else f"lightcone optimisation loop (truth seed {seed})"
            sup.set_text(f"{head}, whole parent volume   frame {i}    "
                         f"r(observed) = {ins:+.3f}    r(outside) = {outc:+.3f}")
            w.grab_frame()
    print(f"wrote {out}  ({len(fr)} frames)")
    fig.savefig(str(out).replace(".mp4", "_last.png"), dpi=130)


if __name__ == "__main__":
    main()
