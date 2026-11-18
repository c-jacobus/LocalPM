"""Field-level animation of one joint-HMC chain (SAMPLING_RESULTS 9.156): a slice of the chain's initial conditions and of its dark-matter density next to
the truth, and the chain's path through the cosmology corner.

    python render_jdm_chain_movie.py [RUN=jdm_self_L2] [TAG=mov] [--fps 12] [--max N]
        reads   $PSCRATCH/hyppm_runs/cosmo3_muse_<RUN>/jhmc/snap_<TAG>/{truth,snap_start,snap_NNNNN}.npz   (cosmo3_muse.py jhmc with MU_J_SNAP=1)
        writes  $PSCRATCH/hyppm_movies/<RUN>_<TAG>/frame_NNNN.png, <RUN>_<TAG>.mp4 ; figures/cosmo3_jdm_chain_movie_last.png (the last frame)

Panels: linear field delta_L (slab mean over the snapshot's z range; cmocean balance) truth | chain; matter density log10(1 + delta) (balance-red, darker =
less dense) truth | chain; the three 2-D projections of (Omega_m, sigma_8, h) with the chain's trail, its current point, its start and the truth, over the
samples of the long chains of the same run (grey); sigma_8 against trajectory. Every frame is one HMC trajectory (rejected ones repeat the state).
"""
import json, subprocess, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cmap import Colormap
from scipy.ndimage import gaussian_filter

a = sys.argv[1:]; pos = [v for i, v in enumerate(a) if not v.startswith("--") and (i == 0 or a[i - 1] not in ("--fps", "--max"))]; RUN = pos[0] if pos else "jdm_self_L2"; TAG = pos[1] if len(pos) > 1 else "mov"
FPS = int(a[a.index("--fps") + 1]) if "--fps" in a else 12; NMAX = int(a[a.index("--max") + 1]) if "--max" in a else 10 ** 9
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from hyppm.balance_cmaps import balance_red   # noqa: E402
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); SD = R / f"cosmo3_muse_{RUN}/jhmc/snap_{TAG}"; OUT = Path("/pscratch/sd/c/cjacobus/hyppm_movies") / f"{RUN}_{TAG}"; OUT.mkdir(parents=True, exist_ok=True)
tr = np.load(SD / "truth.npz"); files = sorted(SD.glob("snap_[0-9]*.npz"))[:NMAX]; snaps = [np.load(f) for f in files]; BOX = 500.0; TR = [0.3152, 0.8079, 0.6736]
th = np.array([[float(z["Om"]), float(z["s8"]), float(z["h"])] for z in snaps]); acc = np.array([bool(z["acc"]) for z in snaps]); n = len(snaps); print(f"{RUN}/{TAG}: {n} trajectories, acceptance {acc.mean():.2f}")
bg = []
for f in sorted((R / f"cosmo3_muse_{RUN}/jhmc").glob("chain_c*.json")):
    bg += [[q["Om"], q["s8"], q["h"]] for q in json.loads(f.read_text())["rec"] if q["t"] >= 150]
bg = np.array(bg) if bg else np.zeros((0, 3))
cb = Colormap("cmocean:balance").to_mpl(); cr = balance_red().to_mpl().reversed(); vL = 3.0 * float(tr["dL"].std()); ld = lambda x: np.log10(np.clip(x, 0.03, None)); v0, v1 = np.percentile(ld(tr["dm"]), [0.5, 99.8])
lim = [(min(th[:, j].min(), TR[j], *(bg[:, j] if len(bg) else [TR[j]])), max(th[:, j].max(), TR[j], *(bg[:, j] if len(bg) else [TR[j]]))) for j in range(3)]; lim = [(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo)) for lo, hi in lim]
NM = [r"$\Omega_m$", r"$\sigma_8$", r"$h$"]; ext = [0, BOX, 0, BOX]
SMO = 2.0                                               # display smoothing of the linear field, cells (7.8 Mpc/h): the unconstrained cell-scale phases are noise in every sample
sm = lambda x: gaussian_filter(np.asarray(x, float), SMO, mode="wrap"); TL = sm(tr["dL"]); vL = 3.0 * float(TL.std())
rc = lambda x: float(np.corrcoef(sm(x).ravel(), TL.ravel())[0, 1])
for i in range(n):
    z = snaps[i]; fig = plt.figure(figsize=(16, 9), dpi=110); gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.36], width_ratios=[1, 1, 1, 1, 0.9, 0.9], hspace=0.24, wspace=0.42, left=0.04, right=0.985, top=0.935, bottom=0.065)
    for r_, (key, cmp_, kw, lab) in enumerate([("dL", cb, dict(vmin=-vL, vmax=vL), r"initial conditions $\delta_L$ (smoothed 7.8 Mpc/$h$)"), ("dm", cr, dict(vmin=v0, vmax=v1), r"dark matter $\log_{10}(1+\delta)$")]):
        for c_, (src, t_) in enumerate([(tr, "truth"), (z, "chain")]):
            ax = fig.add_subplot(gs[r_, 2 * c_:2 * c_ + 2]); img = sm(src[key]) if key == "dL" else ld(src[key]); ax.imshow(img.T, origin="lower", extent=ext, cmap=cmp_, interpolation="nearest", **kw)
            ax.set_title(f"{lab}: {t_}" + (f"   (r with truth {rc(z['dL']):.3f})" if (key == "dL" and c_ == 1) else ""), fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    for r_, (j0, j1) in enumerate([(0, 1), (2, 1)]):
        ax = fig.add_subplot(gs[r_, 4:6])
        if len(bg):
            ax.plot(bg[:, j0], bg[:, j1], ".", color="0.8", ms=1.5, zorder=0)
        ax.plot(th[:i + 1, j0], th[:i + 1, j1], "-", color="C0", lw=0.8, alpha=0.6); ax.plot(th[0, j0], th[0, j1], "o", color="C0", ms=5, mfc="none"); ax.plot(th[i, j0], th[i, j1], "o", color="C3", ms=7); ax.plot(TR[j0], TR[j1], "k*", ms=13)
        ax.set_xlim(lim[j0]); ax.set_ylim(lim[j1]); ax.set_xlabel(NM[j0]); ax.set_ylabel(NM[j1]); ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[2, 0:4]); ax.plot(np.arange(n), th[:, 1], color="0.85", lw=1); ax.plot(np.arange(i + 1), th[:i + 1, 1], color="C0", lw=1.2); ax.axhline(TR[1], color="k", ls=":", lw=1); ax.plot(i, th[i, 1], "o", color="C3", ms=6)
    ax.set_xlim(0, max(n - 1, 1)); ax.set_xlabel("HMC trajectory"); ax.set_ylabel(NM[1]); ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[2, 4:6]); ax.plot(th[:i + 1, 0], th[:i + 1, 2], "-", color="C0", lw=0.8, alpha=0.6); ax.plot(th[i, 0], th[i, 2], "o", color="C3", ms=6); ax.plot(TR[0], TR[2], "k*", ms=11)
    if len(bg):
        ax.plot(bg[:, 0], bg[:, 2], ".", color="0.8", ms=1.5, zorder=0)
    ax.set_xlim(lim[0]); ax.set_ylim(lim[2]); ax.set_xlabel(NM[0]); ax.set_ylabel(NM[2]); ax.tick_params(labelsize=7)
    fig.suptitle(f"Joint HMC over initial phases + cosmology, DM-only self-mock (128$^3$, 500 Mpc/$h$, pyramid likelihood at 15.6 Mpc/$h$):  trajectory {i} / {n - 1}   "
                 f"$\\Omega_m$ {th[i, 0]:.4f}  $\\sigma_8$ {th[i, 1]:.4f}  $h$ {th[i, 2]:.4f}   (truth {TR[0]}, {TR[1]}, {TR[2]}; star)   {'accepted' if acc[i] else 'rejected'}", fontsize=10)
    fig.savefig(OUT / f"frame_{i:04d}.png"); plt.close(fig)
    if i == n - 1:
        import shutil; shutil.copy(OUT / f"frame_{i:04d}.png", ROOT / "figures" / "cosmo3_jdm_chain_movie_last.png")
mp4 = OUT.parent / f"{RUN}_{TAG}.mp4"
subprocess.run(["/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(OUT / "frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(mp4)], check=True)
print(f"-> {mp4}  ({n} frames at {FPS} fps), figures/cosmo3_jdm_chain_movie_last.png")
