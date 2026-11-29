# =============================================================================
# Zoom movie of the multiscale graded light cone (the data of make_fig_onion_zoom_multiscale.py; DIFFPM_DESIGN.md sec 20): from the
# whole 10 h^-1 Gpc box of the 256 tier down to the central 25 h^-1 Mpc (the 4096 tier's core, the cluster at the observer),
# concentric on the centre, the half-width falling LOGARITHMICALLY in time (constant zoom rate), 10 s.
# Same slab (xy, 7.8 h^-1 Mpc), same tier composite (each pixel from the finest tier whose science square holds it, bilinear in
# log density), same colour map and norm as the figure. Each pixel is the log-mean of SS x SS sub-samples (no aliasing flicker
# when a pixel spans several cells). No markings but a scale bar, bottom centre: the {1, 3} x 10^n h^-1 Mpc length nearest (in log)
# to BAR_FRAC of the frame width -- 1 Gpc/h, 300, 100, 30, 10, 3 Mpc/h.
# Seams: inside a band of BAND_FRAC x its half-width at each finer tier's edge, the finer tier is drawn from its density Gaussian-
# blurred by sigma(d) = SIG_EDGE fine cells x (1 - smoothstep(d / band)), d = distance inside the edge (full resolution at the band's
# inner side, ~ the coarser tier's resolution at the edge), and cross-faded in log density into the coarser tier over the outer
# XF_FRAC of the band. Every tier is 2x its parent's resolution, so the blur is the same in each tier's own cells. MOV_BLEND=0: the
# hard seams of the figure.
#
# TIME mode (MOV_TIME_DIR = a run directory of onion_forward.py with ON_SNAPSHOT + SN_MOVIE=1, 2026-11-27): frame i is drawn from frame i
# of every tier's time-resolved slab (tier{t}_movie.npy, epochs movie_a.npy, geometric in a): the zoom and the cosmic time advance together.
#
#     python make_movie_onion_zoom.py      -> visualizations/animations/onion_zoom_multiscale.mp4 (frames in $MOVIES/onion_zoom_frames/)
#     MOV_TIME_DIR=<run> python make_movie_onion_zoom.py   -> visualizations/animations/onion_zoom_evolution.mp4 ($MOVIES/onion_evol_frames/)
# =============================================================================
import json
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from scipy.ndimage import gaussian_filter
HERE_ = Path(__file__).resolve().parent
os.chdir(HERE_)
_nb = json.load(open(HERE_ / "Visualizations.ipynb"))
exec("".join([c for c in _nb["cells"] if c["cell_type"] == "code"][0]["source"]))      # np, plt, DM_CMAP, bilinear, ...

ONION = Path(os.environ.get("ONION_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale"))
ROOT64 = Path(os.environ.get("ONION_ROOT_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale_root64"))
MOVIES = Path(os.environ.get("MOVIES", "/pscratch/sd/c/cjacobus/hyppm_movies"))
PLANE = "xy"
NPIX = int(os.environ.get("MOV_NPIX", 1080))
FPS = int(os.environ.get("MOV_FPS", 60))
DUR = float(os.environ.get("MOV_DUR", 10.0))
SS = int(os.environ.get("MOV_SS", 3))                      # sub-samples per pixel per axis
H0, H1 = 5000.0, 12.5                                      # half-widths: 10 h^-1 Gpc box -> 25 h^-1 Mpc
NORM = LogNorm(vmin=0.2, vmax=20.0)
BLEND = os.environ.get("MOV_BLEND", "1") == "1"
BAND_FRAC, XF_FRAC, SIG_EDGE, N_SIG = 0.25, 0.5, 1.5, 6   # seam band / half-width, cross-fade part of it, edge blur (fine cells), blur levels
ANIM = HERE_ / "animations"
BAR_FRAC = 0.10                                            # target bar length / frame width
BAR_LEN = [1000.0, 300.0, 100.0, 30.0, 10.0, 3.0, 1.0]     # h^-1 Mpc
BAR_LW_PX, BAR_FS_PX, BAR_Y, BAR_GAP_PX = 4, 30, 0.055, 8  # bar thickness, label size, bar height above the bottom (frame frac), gap

TDIR = Path(os.environ["MOV_TIME_DIR"]) if os.environ.get("MOV_TIME_DIR") else None
NAME, FDIR = ("onion_zoom_evolution", "onion_evol_frames") if TDIR else ("onion_zoom_multiscale", "onion_zoom_frames")
rec = json.load(open((TDIR or ONION) / "onion_record.json"))
T = rec["tiers"]
RS = [t["r_science"] for t in T]
SIGS = np.linspace(0.0, SIG_EDGE, N_SIG)


def blurred(SL):
    """blurred stacks (log of the blurred DENSITY) of every tier that has a coarser parent"""
    return [None] + [[lg] + [np.log(np.maximum(gaussian_filter(np.exp(lg), sg, mode="nearest"), 1e-3)) for sg in SIGS[1:]]
                     for lg, _, _ in SL[1:]] if BLEND else None


if TDIR:
    MOVA = np.load(TDIR / "movie_a.npy")
    MV = [np.load(TDIR / f"tier{t['tier']}_movie.npy", mmap_mode="r") for t in T]
    SL0, BL0 = None, None
else:
    SL0 = []
    for t in T:
        _src = ROOT64 if (t["tier"] == 0 and (ROOT64 / "tier0_slabs.npz").exists()) else ONION
        s = np.load(_src / f"tier{t['tier']}_slabs.npz")
        SL0.append((np.log(np.maximum(s[PLANE].astype(np.float64), 1e-3)), float(s["dx"]), int(s["n"])))
    BL0 = blurred(SL0)


def tiers_at(i):
    """(SL, BL) of frame i: the static slabs, or frame i of every tier's time-resolved slab"""
    if not TDIR:
        return SL0, BL0
    SL = [(np.log(np.maximum(np.asarray(mv[i], np.float64), 1e-3)), float(t["dx"]), int(t["n"])) for mv, t in zip(MV, T)]
    return SL, blurred(SL)


smoothstep = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0.0, 1.0))


def composite_log(half, npix, SL, BL):
    """log(rho / rho_bar) on an npix^2 image of |u| < half (centre 0): log-mean of SS^2 sub-samples, each from the finest tier."""
    n = npix * SS
    u = ((np.arange(n) + 0.5) / n * 2 - 1) * half
    U, V = np.meshgrid(u, u, indexing="ij")
    r = np.maximum(np.abs(U), np.abs(V))
    out = np.zeros((n, n))
    if BLEND:
        for i, (lg, dx, nn) in enumerate(SL):
            m = r <= RS[i]
            if not m.any():
                continue
            fu, fv = U[m] / dx + nn / 2 - 0.5, V[m] / dx + nn / 2 - 0.5
            if i == 0:
                out[m] = bilinear(lg, fu, fv)
                continue
            band = BAND_FRAC * RS[i]
            d = RS[i] - r[m]
            sig = SIG_EDGE * (1.0 - smoothstep(d / band))
            j = np.minimum(np.floor(sig / SIGS[1]).astype(int), N_SIG - 2)
            w = sig / SIGS[1] - j
            val = np.empty(d.shape)
            for k in range(N_SIG - 1):                                   # interpolate between the bracketing blur levels
                mk = j == k
                if mk.any():
                    a0 = bilinear(BL[i][k], fu[mk], fv[mk])
                    a1 = bilinear(BL[i][k + 1], fu[mk], fv[mk]) if (w[mk] > 0).any() else a0
                    val[mk] = (1 - w[mk]) * a0 + w[mk] * a1
            c = smoothstep(d / (XF_FRAC * band))
            out[m] = c * val + (1 - c) * out[m]
        return out.reshape(npix, SS, npix, SS).mean(axis=(1, 3))
    for i, (lg, dx, nn) in enumerate(SL):
        lo = RS[i + 1] if i + 1 < len(SL) else -1.0
        m = (r <= RS[i]) & (r > lo)
        if m.any():
            out[m] = bilinear(lg, U[m] / dx + nn / 2 - 0.5, V[m] / dx + nn / 2 - 0.5)
    return out.reshape(npix, SS, npix, SS).mean(axis=(1, 3))


def bar_label(L):
    return r"$1$ Gpc$/h$" if L >= 1000 else f"${L:g}$" + r" Mpc$/h$"


def frame(i):
    nfr = int(round(FPS * DUR))
    s = i / (nfr - 1)
    half = H0 * (H1 / H0) ** s                                          # logarithmic zoom
    rho = np.exp(composite_log(half, NPIX, *tiers_at(i)))
    fig = plt.figure(figsize=(NPIX / 100, NPIX / 100), dpi=100, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(np.clip(rho.T, NORM.vmin, None), origin="lower", extent=(-half, half, -half, half), cmap=DM_CMAP, norm=NORM,
              interpolation="nearest")
    ax.set_xlim(-half, half); ax.set_ylim(-half, half)
    W = 2 * half
    L = min(BAR_LEN, key=lambda b: abs(np.log(b / (BAR_FRAC * W))))
    f = L / W
    ax.plot([0.5 - f / 2, 0.5 + f / 2], [BAR_Y, BAR_Y], transform=ax.transAxes, color=ON_IMAGE, lw=BAR_LW_PX * 72 / 100,
            solid_capstyle="butt")
    ax.text(0.5, BAR_Y + BAR_GAP_PX / NPIX, bar_label(L), transform=ax.transAxes, ha="center", va="bottom", color=ON_IMAGE,
            fontsize=BAR_FS_PX * 72 / 100)
    out = MOVIES / FDIR / f"f{i:04d}.png"
    fig.savefig(out, dpi=100, facecolor="black")
    plt.close(fig)
    return i, half, L


if __name__ == "__main__":
    (MOVIES / FDIR).mkdir(parents=True, exist_ok=True)
    nfr = int(round(FPS * DUR))
    if TDIR:
        assert len(MOVA) == nfr, f"the run has {len(MOVA)} epochs, the movie {nfr} frames"
        print(f"[movie] time mode: a = {MOVA[0]:.4f} .. {MOVA[-1]:.4f} from {TDIR}")
    print(f"[movie] {nfr} frames at {FPS} fps, {NPIX}^2 px, {SS}x{SS} sub-samples; half-width {H0:g} -> {H1:g} h^-1 Mpc")
    with Pool(int(os.environ.get("MOV_PROCS", 24))) as p:
        last = None
        for i, half, L in p.imap(frame, range(nfr)):
            if L != last or i % 60 == 0:
                print(f"  frame {i}: width {2 * half:.1f} h^-1 Mpc, bar {L:g}", flush=True)
            last = L
    ANIM.mkdir(exist_ok=True)
    mp4 = ANIM / f"{NAME}.mp4"
    subprocess.run([os.environ.get("FFMPEG", "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"), "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(MOVIES / FDIR / "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow", str(mp4)], check=True)
    print("[movie] wrote", mp4)
