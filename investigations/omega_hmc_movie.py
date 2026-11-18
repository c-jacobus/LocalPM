"""REALISTIC_HALO_MODEL.md 7.27: movie of the joint (Omega_m, phases) chain on the small open box.

Per frame (chain OM_MOVIE_CHAIN's saved samples, omega_hmc_open.py `run` frames): target vs current sample of
delta_L (the phases, through the footprint's middle; cmocean balance) and of the evolved real-space matter density of
the footprint core (7.8 Mpc/h projection; black-extended red, log); the Omega_m histogram of ALL chains' post-warm-up
samples up to this trajectory, with the current sample and the truth marked; the Omega_m trace of this chain.

    python omega_hmc_movie.py TAG [N_WARM]   -> /pscratch/sd/c/cjacobus/hyppm_movies/omega_hmc_<TAG>.mp4 (+ last frame png)
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib import animation
if os.environ.get("OM_FFMPEG"):           # an ffmpeg with libx264 (Perlmutter's /usr/bin/ffmpeg has none)
    matplotlib.rcParams["animation.ffmpeg_path"] = os.environ["OM_FFMPEG"]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
MOV = Path("/pscratch/sd/c/cjacobus/hyppm_movies")
RES = Path(__file__).resolve().parents[1] / "results"
INK, INK2, GRID, SER = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def main(tag, n_warm=50):
    root = RUNS / f"omega_hmc_{tag}"
    ch = int(os.environ.get("OM_MOVIE_CHAIN", 0))
    chains = sorted(p for p in root.glob("chain*") if (p / "state.npz").exists())
    only = os.environ.get("OM_MOVIE_ONLY", "0") == "1"          # the histogram from THIS chain alone
    if only:
        chains = [c for c in chains if c.name == f"chain{ch}"]
    hists = {}
    for c in chains:
        z = onp.load(c / "state.npz", allow_pickle=True)
        hists[c.name] = json.loads(str(z["hist"]))
    T = onp.load(root / f"chain{ch}" / "truth_slices.npz")
    om_true = float(T["om"])
    trc = "collapse tracer (S3)" if tag.startswith("s3") else "HEFT + FoG"     # tags: s3* = OM_TRACER=s3
    frames = sorted((root / f"chain{ch}" / "frames").glob("f*.npz"))
    step = max(1, len(frames) // int(os.environ.get("OM_MOVIE_MAX", 300)))
    frames = frames[::step]
    import cmocean
    import importlib.util       # load the file directly: `import hyppm` pulls in JAX, and this renderer must run without it
    _sp = importlib.util.spec_from_file_location("balance_cmaps", Path(__file__).resolve().parents[1] / "hyppm" / "balance_cmaps.py")
    _bc = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_bc); balance_red = _bc.balance_red
    cm_d, cm_m = cmocean.cm.balance, balance_red().reversed().to_mpl()
    vd = float(onp.percentile(onp.abs(T["dL"]), 99.5))
    mnorm = LogNorm(0.1, 30.0)
    all_om = onp.concatenate([[h["om"] for h in hh] for hh in hists.values()])
    lo, hi = min(all_om.min(), om_true) - 0.002, max(all_om.max(), om_true) + 0.002
    bins = onp.linspace(lo, hi, 41)

    fig = plt.figure(figsize=(15, 8.2))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.18, 1.1, 1.1], height_ratios=[1, 1], wspace=0.25, hspace=0.3)
    axd = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    axm = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    axh = fig.add_subplot(gs[0, 3:]); axt = fig.add_subplot(gs[1, 3:])
    dn = TwoSlopeNorm(0.0, -vd, vd)
    imd = [axd[0].imshow(T["dL"].T, origin="lower", cmap=cm_d, norm=dn),
           axd[1].imshow(T["dL"].T, origin="lower", cmap=cm_d, norm=dn)]
    imm = [axm[0].imshow(onp.clip(T["m"] / T["m"].mean(), 0.1, None).T, origin="lower", cmap=cm_m, norm=mnorm),
           axm[1].imshow(onp.clip(T["m"] / T["m"].mean(), 0.1, None).T, origin="lower", cmap=cm_m, norm=mnorm)]
    for a, t in zip(axd + axm, ("target $\\delta_L$ (phases; dashed: footprint)", "sample $\\delta_L$", "target matter $\\rho/\\bar\\rho$ (footprint)",
                                 "sample matter $\\rho/\\bar\\rho$ (footprint)")):
        a.set_title(t, fontsize=10.5, color=INK); a.set_xticks([]); a.set_yticks([])
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    for a_, im_, lab in ((axd[1], imd[1], "$\\delta_L$"), (axm[1], imm[1], "$\\rho/\\bar\\rho$")):
        cax = inset_axes(a_, width="5%", height="100%", loc="center left", bbox_to_anchor=(1.04, 0, 1, 1),
                         bbox_transform=a_.transAxes, borderpad=0)
        fig.colorbar(im_, cax=cax)          # the panel titles name the field (a label here collides with the right panels)
    # the delta_L panels show the whole super-box: outline the footprint cube (the matter panels ARE the footprint)
    res = T["dL"].shape[0]; nc = T["m"].shape[0]; o = (res - nc) // 2
    for a_ in axd:
        a_.add_patch(plt.Rectangle((o - 0.5, o - 0.5), nc, nc, fill=False, ec="k", lw=1.0, ls="--"))
    my = hists[f"chain{ch}"]

    def draw(i):
        f = onp.load(frames[i]); it = int(f["it"]); om = float(f["om"])
        imd[1].set_data(f["dL"].T)
        imm[1].set_data(onp.clip(f["m"] / f["m"].mean(), 0.1, None).T)
        axh.cla(); axt.cla()
        pooled = onp.concatenate([[h["om"] for h in hh[n_warm:it + 1]] for hh in hists.values()]) if it >= n_warm else onp.array([])
        if len(pooled):
            axh.hist(pooled, bins=bins, color=SER, alpha=0.85, edgecolor="white", linewidth=0.6)
        axh.axvline(om_true, color=INK, lw=1.6, ls="--", label=f"truth {om_true:.4f}")
        axh.axvline(om, color="#eb6834", lw=2.4, label=f"current sample {om:.4f}")
        ttl = (f"$\\Omega_m$ samples, chain {ch} after warm-up ({len(pooled)})" if only else
               f"$\\Omega_m$ posterior, {len(hists)} chains after warm-up ({len(pooled)} samples)")
        if len(pooled) > 5:
            ttl += f": {pooled.mean():.4f} $\\pm$ {pooled.std():.4f}"
        axh.set_title(ttl, fontsize=10.5, color=INK, loc="left")
        axh.set_xlim(lo, hi); axh.legend(frameon=False, fontsize=9, loc="upper right")
        axh.set_xlabel("$\\Omega_m$", color=INK2); axh.spines[["top", "right"]].set_visible(False)
        tr = onp.array([h["om"] for h in my[:it + 1]])
        axt.plot(onp.arange(len(tr)), tr, color=SER, lw=1.6)
        axt.axhline(om_true, color=INK, lw=1.2, ls="--"); axt.axvspan(0, min(n_warm, len(tr)), color=GRID, lw=0)
        axt.set_xlim(0, len(my)); axt.set_ylim(lo, hi)
        axt.set_xlabel("trajectory", color=INK2); axt.set_ylabel(f"$\\Omega_m$, chain {ch}", color=INK2)
        axt.grid(color=GRID, lw=0.8); axt.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"Joint ($\\Omega_m$, phases) HMC from the truth -- trajectory {it}  (shaded: warm-up; "
                     f"open box 250 Mpc/h, footprint 125 Mpc/h, {trc}, $\\sigma_8$ fixed)", fontsize=11.5, color=INK, x=0.01, ha="left")
        return imd + imm

    MOV.mkdir(exist_ok=True)
    sfx = f"_chain{ch}" if only else ""
    out = MOV / f"omega_hmc_{tag}{sfx}.mp4"
    ani = animation.FuncAnimation(fig, draw, frames=len(frames), blit=False)
    ani.save(str(out), writer=animation.FFMpegWriter(fps=int(os.environ.get("OM_MOVIE_FPS", 12)), bitrate=4000), dpi=110)
    draw(len(frames) - 1)
    fig.savefig(RES / f"omega_hmc_{tag}{sfx}_lastframe.png", dpi=130, facecolor="white")
    print(f"-> {out} ({len(frames)} frames), {RES / f'omega_hmc_{tag}{sfx}_lastframe.png'}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 50)
