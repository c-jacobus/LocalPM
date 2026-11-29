# =============================================================================
# Fixed-view cosmic-time movie of ONE tier's central slab (2026-11-27, user: "a 30 second animation of the central slice at 2048
# resolution in the inner 200 Mpc/h from a=0.01 to now"). Data: the time-resolved slabs of an onion_forward.py run with ON_SNAPSHOT +
# SN_MOVIE=1 (tier{t}_movie.npy, epochs movie_a.npy, geometric in a; slurm/onion_movie_evolution.sbatch). Default tier 3 = 2048 per
# Gpc/h (dx 0.488 h^-1 Mpc), the 7.8 h^-1 Mpc xy slab through the cluster, |x|, |y| < 100 h^-1 Mpc. That tier only (no composite).
# The movie has more frames than the run has epochs: frame f sits at the fractional epoch index f (NE - 1) / (NF - 1) and is the
# linear interpolation of log density between the two bracketing epochs (still geometric in a; neighbouring epochs differ by 0.8% in a,
# under one pixel of motion). Same colour map / norm as the figure; bilinear in log density; SS x SS sub-samples per pixel.
# No markings but a fixed scale bar, bottom centre ({1, 3} x 10^n h^-1 Mpc nearest in log to BAR_FRAC of the width).
#
#     MOV_TIME_DIR=<run> python make_movie_onion_slice_evolution.py  -> visualizations/animations/onion_slice_evolution_2048.mp4
# =============================================================================
import json
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
HERE_ = Path(__file__).resolve().parent
os.chdir(HERE_)
_nb = json.load(open(HERE_ / "Visualizations.ipynb"))
exec("".join([c for c in _nb["cells"] if c["cell_type"] == "code"][0]["source"]))      # np, plt, DM_CMAP, bilinear, ON_IMAGE, ...

TDIR = Path(os.environ.get("MOV_TIME_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale_movie"))
MOVIES = Path(os.environ.get("MOVIES", "/pscratch/sd/c/cjacobus/hyppm_movies"))
TIER = int(os.environ.get("MOV_TIER", 3))
HALF = float(os.environ.get("MOV_HALF", 100.0))            # h^-1 Mpc
NPIX = int(os.environ.get("MOV_NPIX", 1080))
FPS = int(os.environ.get("MOV_FPS", 60))
DUR = float(os.environ.get("MOV_DUR", 30.0))
SS = int(os.environ.get("MOV_SS", 2))
NAME = os.environ.get("MOV_NAME", "onion_slice_evolution_2048")
NORM = LogNorm(vmin=0.2, vmax=20.0)
ANIM = HERE_ / "animations"
BAR_FRAC, BAR_LEN = 0.10, [1000.0, 300.0, 100.0, 30.0, 10.0, 3.0, 1.0]
BAR_LW_PX, BAR_FS_PX, BAR_Y, BAR_GAP_PX = 4, 30, 0.055, 8

rec = json.load(open(TDIR / "onion_record.json"))
T = {t["tier"]: t for t in rec["tiers"]}[TIER]
DX, NN = float(T["dx"]), int(T["n"])
assert HALF <= T["r_science"], f"half-width {HALF} outside tier {TIER}'s science square {T['r_science']}"
MOVA = np.load(TDIR / "movie_a.npy")
MV = np.load(TDIR / f"tier{TIER}_movie.npy", mmap_mode="r")
NE = MV.shape[0]
assert NE == len(MOVA)
# crop the cells the view needs (+ 2 for the bilinear stencil), in global cell coordinates centred at nn/2 - 0.5
C0 = int(np.floor(NN / 2 - 0.5 - HALF / DX)) - 2
C1 = int(np.ceil(NN / 2 - 0.5 + HALF / DX)) + 3


def logslab(e):
    return np.log(np.maximum(np.asarray(MV[e, C0:C1, C0:C1], np.float64), 1e-3))


def frame(f):
    nfr = int(round(FPS * DUR))
    s = f * (NE - 1) / (nfr - 1)
    e0 = min(int(np.floor(s)), NE - 2)
    w = s - e0
    lg = (1 - w) * logslab(e0) + w * logslab(e0 + 1)
    n = NPIX * SS
    u = ((np.arange(n) + 0.5) / n * 2 - 1) * HALF
    U, V = np.meshgrid(u, u, indexing="ij")
    img = bilinear(lg, (U / DX + NN / 2 - 0.5 - C0).ravel(), (V / DX + NN / 2 - 0.5 - C0).ravel()).reshape(n, n)
    rho = np.exp(img.reshape(NPIX, SS, NPIX, SS).mean(axis=(1, 3)))
    fig = plt.figure(figsize=(NPIX / 100, NPIX / 100), dpi=100, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(np.clip(rho.T, NORM.vmin, None), origin="lower", extent=(-HALF, HALF, -HALF, HALF), cmap=DM_CMAP, norm=NORM,
              interpolation="nearest")
    ax.set_xlim(-HALF, HALF); ax.set_ylim(-HALF, HALF)
    L = min(BAR_LEN, key=lambda b: abs(np.log(b / (BAR_FRAC * 2 * HALF))))
    fr = L / (2 * HALF)
    ax.plot([0.5 - fr / 2, 0.5 + fr / 2], [BAR_Y, BAR_Y], transform=ax.transAxes, color=ON_IMAGE, lw=BAR_LW_PX * 72 / 100,
            solid_capstyle="butt")
    ax.text(0.5, BAR_Y + BAR_GAP_PX / NPIX, (r"$1$ Gpc$/h$" if L >= 1000 else f"${L:g}$" + r" Mpc$/h$"), transform=ax.transAxes,
            ha="center", va="bottom", color=ON_IMAGE, fontsize=BAR_FS_PX * 72 / 100)
    fig.savefig(MOVIES / NAME / f"f{f:04d}.png", dpi=100, facecolor="black")
    plt.close(fig)
    return f, float(np.exp((1 - w) * np.log(MOVA[e0]) + w * np.log(MOVA[e0 + 1]))), float(rho.std()), float(rho.max())


if __name__ == "__main__":
    (MOVIES / NAME).mkdir(parents=True, exist_ok=True)
    nfr = int(round(FPS * DUR))
    print(f"[slice] tier {TIER} (n {NN}, dx {DX:.4f}), |x|,|y| < {HALF:g} h^-1 Mpc ({2 * HALF / DX:.0f} cells), {NE} epochs "
          f"a = {MOVA[0]:.4f} .. {MOVA[-1]:.4f} -> {nfr} frames at {FPS} fps, {NPIX}^2 px", flush=True)
    with Pool(int(os.environ.get("MOV_PROCS", 24))) as p:
        for f, a, sd, mx in p.imap(frame, range(nfr)):
            if f % 150 == 0 or f == nfr - 1:
                print(f"  frame {f}: a {a:.4f}, image rho/rho_bar std {sd:.3f} max {mx:.1f}", flush=True)
    ANIM.mkdir(exist_ok=True)
    mp4 = ANIM / f"{NAME}.mp4"
    subprocess.run([os.environ.get("FFMPEG", "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"), "-y", "-loglevel", "error",
                    "-framerate", str(FPS), "-i", str(MOVIES / NAME / "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
                    "-preset", "slow", str(mp4)], check=True)
    print("[slice] wrote", mp4)
