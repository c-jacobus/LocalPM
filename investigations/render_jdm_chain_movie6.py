"""Chain animation in the SIX-PANEL format with the galaxy column replaced by the house corner plot (SAMPLING_RESULTS 9.156; user 2026-11-17:
"a hybrid of the 6-panel format with the galaxies removed and replaced by our custom corner plot. keep square aspects on frames").

    python render_jdm_chain_movie6.py [RUN=jdm_self_L2] [TAG=mov] [--fps 12] [--max N] [--every K]
        reads   $PSCRATCH/hyppm_runs/cosmo3_muse_<RUN>/jhmc/snap_<TAG>/   (cosmo3_muse.py jhmc, MU_J_SNAP=1)
        writes  $PSCRATCH/hyppm_movies/<RUN>_<TAG>_six/frame_NNNN.png, $PSCRATCH/hyppm_movies/<RUN>_<TAG>_six.mp4, figures/cosmo3_jdm_chain_movie6_last.png

LEFT: the six-panel layout of anneal_six_panel_format.ipynb (its FORMAT constants: 2.85 in SQUARE panels, serif / CM fonts, inward ticks on all sides,
TARGET / FIT rows, one colorbar per column, cmocean balance for delta_IC / sigma, balance-red for rho / rhobar with the asinh stretch and range (0, 10)) for
the two columns that exist here -- Initial Conditions and Dark Matter. Deviation from the notebook, forced by the grid: the IC slab is smoothed at 8
h^-1 Mpc (the notebook's 2 is below this run's 3.9 h^-1 Mpc cell).
RIGHT, in the galaxy column's place: `hyppm.plotting.corner` (square zero-gap cells, frameless filled marginals) of (Omega_m, sigma_8, h): the posterior of
the run's long chains as the filled series, with THIS chain's trail, start (open circle) and current state (dot) drawn on the lower triangle and the
current values in the legend block. The corner's cell is sized so its 3 x 3 block is as tall as the two panel rows; the two parts are rendered at the
same DPI and joined without resampling, so every panel and every corner cell stays square.
"""
import io, json, subprocess, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cmap import Colormap
from PIL import Image
from scipy.ndimage import gaussian_filter

a = sys.argv[1:]; opt = ("--fps", "--max", "--every"); pos = [v for i, v in enumerate(a) if not v.startswith("--") and (i == 0 or a[i - 1] not in opt)]; RUN = pos[0] if pos else "jdm_self_L2"; TAG = pos[1] if len(pos) > 1 else "mov"
g = lambda k, d: int(a[a.index(k) + 1]) if k in a else d; FPS, NMAX, EVERY = g("--fps", 12), g("--max", 10 ** 9), g("--every", 1)
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.balance_cmaps import balance_red          # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); SD = R / f"cosmo3_muse_{RUN}/jhmc/snap_{TAG}"; OUT = Path("/pscratch/sd/c/cjacobus/hyppm_movies") / f"{RUN}_{TAG}_six"; OUT.mkdir(parents=True, exist_ok=True)

# ---- the notebook's FORMAT (anneal_six_panel_format.ipynb), two columns
PANEL, GAP_X, GAP_Y, MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM, CBAR_HEIGHT, CBAR_Y, DPI = 2.85, 0.18, 0.18, 1.30, 0.22, 0.42, 1.55, 0.20, 0.62, 170
RC = {"font.family": "serif", "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "axes.titlesize": 12.5, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
      "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2, "figure.facecolor": "white", "savefig.facecolor": "white"}
TITLES = [r"Initial Conditions  $\delta_{\rm IC}$", r"Dark Matter  $\rho/\bar\rho$  ($z=0.2$)"]; ROWS = ["TARGET", "FIT"]; XLABEL = r"$x \quad [h^{-1}\,\mathrm{Mpc}]$"; YLABEL = r"$y \quad [h^{-1}\,\mathrm{Mpc}]$"
IC_SMOOTH_MPC, IC_LIM, IC_TICKS, DM_SOFT, DM_RANGE, DM_TICK_VALUES = 8.0, 3.0, [-3, -2, -1, 0, 1, 2, 3], 1.0, (0, 10), [0, 1, 3, 10]
CBAR_LABELS = [r"$\delta_{\rm IC}/\sigma$  (smoothed 8 $h^{-1}$Mpc)", r"$\rho/\bar\rho$  (15.6 $h^{-1}$Mpc slab)"]; CMAPS = [Colormap("cmocean:balance").to_mpl(), balance_red().reversed().to_mpl()]

tr = np.load(SD / "truth.npz"); files = sorted(SD.glob("snap_[0-9]*.npz"))[:NMAX]; snaps = [np.load(f) for f in files]; n = len(snaps); BOX = 500.0; DX = BOX / tr["dL"].shape[0]; TR = [0.3152, 0.8079, 0.6736]
th = np.array([[float(z["Om"]), float(z["s8"]), float(z["h"])] for z in snaps]); acc = np.array([bool(z["acc"]) for z in snaps]); print(f"{RUN}/{TAG}: {n} trajectories, acceptance {acc.mean():.2f}")
bg = np.array([[q["Om"], q["s8"], q["h"]] for f in sorted((R / f"cosmo3_muse_{RUN}/jhmc").glob("chain_c*.json")) for q in json.loads(f.read_text())["rec"] if q["t"] >= 150])
sm = lambda x: gaussian_filter(np.asarray(x, float), IC_SMOOTH_MPC / DX, mode="wrap"); TL = sm(tr["dL"]); SIG = float(TL.std()); st = lambda x: np.arcsinh(np.asarray(x, float) / DM_SOFT); DLO, DHI = (float(np.arcsinh(v / DM_SOFT)) for v in DM_RANGE)
TARGET = [TL / SIG, st(tr["dm"])]; LIMS = [(-IC_LIM, IC_LIM), (DLO, DHI)]; ticks = [t for t in np.arange(0, BOX, 100) if t < BOX - 20]
lo = np.minimum(np.r_[th, bg].min(0), TR); hi = np.maximum(np.r_[th, bg].max(0), TR); RNG = [(float(l - 0.05 * (h - l)), float(h + 0.05 * (h - l))) for l, h in zip(lo, hi)]
FIG_W = MARGIN_LEFT + 2 * PANEL + GAP_X + MARGIN_RIGHT; FIG_H = MARGIN_BOTTOM + 2 * PANEL + GAP_Y + MARGIN_TOP; CELL = (2 * PANEL + GAP_Y) / 3.0


def left_block(z):
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI); rect = lambda x, y, w, h: [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]; fit = [sm(z["dL"]) / SIG, st(z["dm"])]; ims = []
    for r in range(2):
        y0 = MARGIN_BOTTOM + (1 - r) * (PANEL + GAP_Y)
        for c in range(2):
            ax = fig.add_axes(rect(MARGIN_LEFT + c * (PANEL + GAP_X), y0, PANEL, PANEL)); im = ax.imshow((TARGET[c] if r == 0 else fit[c]).T, origin="lower", cmap=CMAPS[c], vmin=LIMS[c][0], vmax=LIMS[c][1], extent=[0, BOX, 0, BOX], interpolation="nearest", aspect="auto")
            ax.set_xticks(ticks); ax.set_yticks(ticks)
            if r == 0:
                ax.set_title(TITLES[c], pad=6); ax.set_xticklabels([]); ims.append(im)
            else:
                ax.set_xlabel(XLABEL, labelpad=2)
            if c == 0:
                ax.set_ylabel(YLABEL); ax.text(-0.36, 0.5, ROWS[r], transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=13.5, weight="bold", color="0.15")
            else:
                ax.set_yticklabels([])
    for c in range(2):
        cb = fig.colorbar(ims[c], cax=fig.add_axes(rect(MARGIN_LEFT + c * (PANEL + GAP_X), CBAR_Y, PANEL, CBAR_HEIGHT)), orientation="horizontal"); cb.set_label(CBAR_LABELS[c], fontsize=10)
        if c == 0:
            cb.set_ticks(IC_TICKS); cb.set_ticklabels([f"{v:g}" for v in IC_TICKS])
        else:
            cb.set_ticks([np.arcsinh(v / DM_SOFT) for v in DM_TICK_VALUES]); cb.set_ticklabels([f"{v:g}" for v in DM_TICK_VALUES])
        l_, h_ = cb.ax.get_xlim()
        for t, lab in zip(cb.get_ticks(), cb.ax.get_xticklabels()):
            lab.set_ha("left" if abs(t - l_) < 1e-6 else ("right" if abs(t - h_) < 1e-6 else "center"))
    return fig


def to_img(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=DPI); plt.close(fig); b.seek(0); return Image.open(b).convert("RGB")


idx = list(range(0, n, EVERY)); k = 0
for i in idx:
    z = snaps[i]
    with plt.rc_context(RC):
        L = to_img(left_block(z))
    rc_ = float(np.corrcoef(sm(z["dL"]).ravel(), TL.ravel())[0, 1])
    fig, axes = corner({"posterior (4 long chains)": bg}, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], ranges=RNG, truth=TR, cell=CELL,
                       title=(str(z["lab"]) if "lab" in z.files else f"joint HMC, trajectory {i} of {n - 1}") + f"\n$\\Omega_m$ = {th[i, 0]:.4f}   $\\sigma_8$ = {th[i, 1]:.4f}   $h$ = {th[i, 2]:.4f}\nIC correlation with the target: {rc_:.3f}")
    for p_ in range(3):
        for q_ in range(p_):
            ax = axes[p_][q_]; xl, yl = ax.get_xlim(), ax.get_ylim()
            ax.plot(th[:i + 1, q_], th[:i + 1, p_], "-", color="0.15", lw=0.7, alpha=0.55, zorder=8); ax.plot(th[0, q_], th[0, p_], "o", mfc="none", mec="0.15", ms=6, zorder=9); ax.plot(th[i, q_], th[i, p_], "o", color="#c8102e", mec="white", mew=0.8, ms=8, zorder=10)
            ax.set_xlim(xl); ax.set_ylim(yl)
    C = to_img(fig); H = max(L.height, C.height); W = L.width + C.width; W += W % 2; H += H % 2
    F = Image.new("RGB", (W, H), "white"); F.paste(L, (0, H - L.height)); F.paste(C, (L.width, (H - C.height) // 2)); F.save(OUT / f"frame_{k:04d}.png"); k += 1
LAST = "cosmo3_jdm_chain_movie6_last.png" if TAG == "mov" else f"cosmo3_jdm_{TAG}_movie6_last.png"; F.save(ROOT / "figures" / LAST); mp4 = OUT.parent / f"{RUN}_{TAG}_six.mp4"
subprocess.run(["/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(OUT / "frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)], check=True)
print(f"-> {mp4}  ({k} frames at {FPS} fps; frame {W} x {H} px), figures/{LAST}")
