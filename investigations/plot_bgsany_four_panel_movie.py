"""Four-panel ANIMATION of a BGS_ANY 2 x 2 x 1 lightcone MAP chain (DESI_BGSANY_2x2x1_MAP.md sec 13): one frame per saved
movie frame of the run (every ~2.5 iterations), the same four panels and transforms as plot_bgsany_four_panel.py -- the
MAP realisation's initial conditions delta_L (2 Mpc/h smoothing, in units of the slab's own std), its evolved matter on the
lightcone, the predicted delta_g and the observed delta_g -- plus the PATHOLOGY INDICATOR per frame: the smoothed IC slab's
maximum |delta_L / sigma| by radial shell (the blob gate; a clean run reads <= ~5.5 sigma, a planted peak 10-45), every
connected region above 6 sigma circled in the IC panel, and any recorded site (--sites) marked with a dashed circle in all
four panels. Frames and the movie go to /pscratch/sd/c/cjacobus/hyppm_movies/ (output-location rule).

    python plot_bgsany_four_panel_movie.py TAG MASK.npy [--title "..."] [--label "observed-panel name"]
           [--sites "x,y,name;x,y,name"] [--fps 3] [--hold 4] [--dpi 100] [--out-dir DIR]

A resumed run's copy carries the whole chain's frames (the driver keeps the parent's frames on resume), so the latest copy
of a chain (e.g. ..._settle80) animates the chain from iteration 0.
"""
import argparse
import json
import textwrap
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.ndimage import gaussian_filter, label as cc_label  # noqa: E402
from cmap import Colormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyppm.balance_cmaps import balance_blue, balance_red  # noqa: E402
from plot_bgsany_four_panel import earth_symbol  # noqa: E402

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
MOVIES = Path("/pscratch/sd/c/cjacobus/hyppm_movies")
SHELLS = ((0, 150), (150, 300), (300, 600), (600, 1000))
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.0, "font.size": 11})


def render(tag, mask_path, title, label, sites, fps, hold, dpi, out_dir, panel4="observed", resid_smooth=8.0, resid_lim=1.0):
    run = RUNS / f"ms_msl_movie_{tag}"
    z = np.load(run / "frames.npz")
    meta = json.load(open(run / "meta.json"))
    n = len(meta["meta"])
    LX, LY = meta.get("extent", [meta["boxsize"]] * 2)
    m = np.load(mask_path) > 0.5
    suffix = "" if panel4 == "observed" else ("_resid" if resid_smooth > 0 else "_resid0")
    frame_dir = out_dir / f"four_panel_{tag}{suffix}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    cm_ic = Colormap("cmocean:balance").to_mpl()
    cm_dm = balance_red().reversed().to_mpl()
    cm_g = balance_blue().to_mpl().copy(); cm_g.set_bad("0.82")
    dm_lo, dm_hi = np.arcsinh(0.0), np.arcsinh(10.0)
    g_lo, g_hi = np.arcsinh(-1.0), np.arcsinh(3.0)
    rows = []
    for i in range(n):
        it, kmax = meta["meta"][i]["it"], meta["meta"][i].get("k_max", float("nan"))
        ic, dm = z[f"six_ic{i}"].astype(np.float64), z[f"six_dm{i}"].astype(np.float64)
        gal, data = z[f"six_gsm{i}"].astype(np.float64), z[f"six_dsm{i}"].astype(np.float64)
        assert m.shape == data.shape, (m.shape, data.shape)
        f = data.shape[0] // ic.shape[0]
        m_c = m.reshape(ic.shape[0], f, ic.shape[1], f).mean((1, 3)) > 0.5
        # galaxies: delta_g = field / gbar(r) - 1 with the model's own azimuthal mean in 10 Mpc/h rings
        px = LX / data.shape[0]
        xc = (np.arange(data.shape[0]) + 0.5) * px - 0.5 * LX
        yc = (np.arange(data.shape[1]) + 0.5) * px - 0.5 * LY
        R = np.hypot(xc[:, None], yc[None, :])
        rb = np.minimum((R / 10.0).astype(int), 400)
        gbar = (np.bincount(rb.ravel(), gal.ravel(), 401) / np.maximum(np.bincount(rb.ravel(), None, 401), 1))[rb]
        dg_model, dg_data = gal / gbar - 1.0, np.where(m, data / gbar - 1.0, np.nan)
        if panel4 == "residual":
            # both galaxy fields smoothed inside the footprint (mask-normalised: no leakage across the edge), then differenced
            ok = m & np.isfinite(dg_data)
            if resid_smooth > 0:
                sg = resid_smooth / px
                wm = gaussian_filter(m.astype(np.float64), sg)
                sm_model = gaussian_filter(np.where(m, dg_model, 0.0), sg) / np.maximum(wm, 1e-3)
                sm_data = gaussian_filter(np.where(ok, dg_data, 0.0), sg) / np.maximum(wm, 1e-3)
            else:                                                       # native cell, no smoothing
                sm_model, sm_data = np.where(m, dg_model, 0.0), np.where(ok, dg_data, 0.0)
            resid = np.where(m, sm_model - sm_data, np.nan)
            r_sm = float(np.corrcoef(sm_model[m], sm_data[m])[0, 1])
            rms_resid, rms_data = float(np.sqrt(np.nanmean(resid[m] ** 2))), float(np.sqrt(np.mean(sm_data[m] ** 2)))
        # initial conditions: 2 Mpc/h smoothing in units of the slab's std; the blob statistics by shell
        px_c = LX / ic.shape[0]
        ic_s = gaussian_filter(ic, 2.0 / px_c, mode="wrap")
        ic_s = ic_s / ic_s.std()
        Rc = np.hypot(((np.arange(ic.shape[0]) + 0.5) * px_c - 0.5 * LX)[:, None],
                      ((np.arange(ic.shape[1]) + 0.5) * px_c - 0.5 * LY)[None, :])
        mx = []
        for lo, hi in SHELLS:
            sel = (Rc >= lo) & (Rc < hi) & m_c
            mx.append(float(np.abs(ic_s[sel]).max()) if sel.any() else 0.0)
        lab, nb = cc_label(m_c & (np.abs(ic_s) > 6))
        blobs = []
        for b in range(1, nb + 1):
            pts = np.argwhere(lab == b); vals = ic_s[lab == b]; k = np.argmax(np.abs(vals))
            ext = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) + 1
            blobs.append(((pts[k, 0] + 0.5) * px_c, (pts[k, 1] + 0.5) * px_c, float(vals[k]), ext * px_c))
        worst = max(mx)
        row = dict(frame=i, it=it, k_max=kmax, max_by_shell=mx, blobs=[(round(x), round(y), round(v, 1)) for x, y, v, _ in blobs])
        if panel4 == "residual":
            row.update(r_smoothed=r_sm, rms_resid=rms_resid, rms_data=rms_data)
        rows.append(row)

        panels = [
            (ic_s, cm_ic, -3.0, 3.0, rf"initial conditions $\delta_L$ (MAP realisation, iteration {it})", m_c, "0.25"),
            (np.arcsinh(dm), cm_dm, dm_lo, dm_hi, r"evolved matter $\rho_m / \hat{\rho}_m$ (MAP, on the lightcone)", m_c, "white"),
            (np.arcsinh(dg_model), cm_g, g_lo, g_hi, r"predicted $\delta_g$ (HEFT + FoG, redshift space)", m, "white"),
            (np.arcsinh(dg_data), cm_g, g_lo, g_hi, rf"observed $\delta_g$ ({label})" if len(label) < 40 else f"observed $\\delta_g$\n({label})", m, "white"),
        ]
        if panel4 == "residual":
            cm_r = Colormap("cmocean:balance").to_mpl().copy(); cm_r.set_bad("0.82")
            if resid_smooth > 0:
                panels[3] = (resid, cm_r, -resid_lim, resid_lim,
                             rf"predicted $-$ observed $\delta_g$ at {resid_smooth:g} $h^{{-1}}$Mpc: r = {r_sm:.2f}, rms {rms_resid:.2f} (data {rms_data:.2f})",
                             m, "black")
            else:
                panels[3] = (np.arcsinh(resid), cm_r, -np.arcsinh(resid_lim), np.arcsinh(resid_lim),
                             rf"predicted $-$ observed $\delta_g$, native cell: r = {r_sm:.2f}, rms {rms_resid:.2f} (data {rms_data:.2f})",
                             m, "black")
        fig, axs = plt.subplots(2, 2, figsize=(13.0, 15.2), sharex=True, sharey=True, constrained_layout=True)
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.955))               # reserve the top for the three-line title
        ims = []
        for j, (ax, (a, cm, lo, hi, ptitle, mk, cc)) in enumerate(zip(axs.flat, panels)):
            im = ax.imshow(a.T, origin="lower", extent=[0, LX, 0, LY], cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
            ims.append(im)
            pxm = LX / mk.shape[0]
            ax.contour((np.arange(mk.shape[0]) + 0.5) * pxm, (np.arange(mk.shape[1]) + 0.5) * pxm, mk.T.astype(float),
                       levels=[0.5], colors=cc, linewidths=0.6)
            earth_symbol(ax, 0.5 * LX, 0.5 * LY)
            for (x, y, name) in sites:                                  # recorded pathology sites: dashed, all panels
                ax.add_patch(Circle((x, y), 45, fill=False, ls="--", lw=1.0, ec="white" if j else "black", alpha=0.9))
                if j == 0:
                    ax.text(x + 50, y + 50, name, color="black", fontsize=9)
            if j == 0:                                                  # blobs above 6 sigma: solid lime circles, IC panel
                for (x, y, v, ext) in blobs:
                    ax.add_patch(Circle((x, y), max(30.0, 1.5 * ext), fill=False, lw=1.4, ec="lime"))
                    ax.text(x + 35, y - 60, f"{v:+.0f}$\\sigma$", color="lime", fontsize=9, weight="bold")
            ax.set_title(ptitle, fontsize=12.5)
            ax.set_aspect("equal")
            ax.set_xlim(0, LX); ax.set_ylim(0, LY)
        for ax in axs[1]:
            ax.set_xlabel(r"$x\quad[h^{-1}\,\mathrm{Mpc}]$")
        for ax in axs[:, 0]:
            ax.set_ylabel(r"$y\quad[h^{-1}\,\mathrm{Mpc}]$")
        cb = fig.colorbar(ims[0], ax=axs[0, 0], orientation="horizontal", fraction=0.045, pad=0.03, aspect=35)
        cb.set_ticks([-3, -2, -1, 0, 1, 2, 3]); cb.set_label(r"$\delta_L / \sigma$ (2 $h^{-1}$Mpc smoothing)")
        cb = fig.colorbar(ims[1], ax=axs[0, 1], orientation="horizontal", fraction=0.045, pad=0.03, aspect=35)
        tv = [0, 1, 3, 10]; cb.set_ticks([np.arcsinh(v) for v in tv]); cb.set_ticklabels([str(v) for v in tv])
        cb.set_label(r"$\rho_m / \hat{\rho}_m$")
        if panel4 == "residual":
            cb = fig.colorbar(ims[2], ax=axs[1, 0], orientation="horizontal", fraction=0.045, pad=0.03, aspect=35)
            tv = [-1, 0, 1, 3]; cb.set_ticks([np.arcsinh(v) for v in tv]); cb.set_ticklabels([str(v) for v in tv])
            cb.set_label(r"$\delta_g$ (native 1.95 $h^{-1}$Mpc cell, no smoothing)")
            cb = fig.colorbar(ims[3], ax=axs[1, 1], orientation="horizontal", fraction=0.045, pad=0.03, aspect=35)
            if resid_smooth > 0:
                cb.set_label(rf"$\delta_g^{{\rm pred}} - \delta_g^{{\rm obs}}$ ({resid_smooth:g} $h^{{-1}}$Mpc smoothing)")
            else:
                tv = [-10, -3, -1, 0, 1, 3, 10]; cb.set_ticks([np.arcsinh(v) for v in tv]); cb.set_ticklabels([str(v) for v in tv])
                cb.set_label(r"$\delta_g^{\rm pred} - \delta_g^{\rm obs}$ (native 1.95 $h^{-1}$Mpc cell, no smoothing; asinh stretch)")
        else:
            cb = fig.colorbar(ims[3], ax=list(axs[1]), orientation="horizontal", fraction=0.03, pad=0.03, aspect=70)
            tv = [-1, 0, 1, 3]; cb.set_ticks([np.arcsinh(v) for v in tv]); cb.set_ticklabels([str(v) for v in tv])
            cb.set_label(r"$\delta_g$ (native 1.95 $h^{-1}$Mpc cell, no smoothing)")
        gate = "PASS" if worst < 6 else "FAIL"
        shells = "  ".join(f"{lo}-{hi}: {v:.1f}" for (lo, hi), v in zip(SHELLS, mx))
        fig.suptitle(f"{textwrap.fill(title, 112)}\n"
                     rf"iteration {it}, band $k_\max$ = {kmax:.3f}  |  IC slab max $|\delta_L/\sigma|$ by shell [Mpc/h]: {shells}"
                     f"  |  blob gate {gate}", fontsize=11.5)
        fig.savefig(frame_dir / f"frame{i:03d}.png", dpi=dpi)
        plt.close(fig)
        print(f"  frame {i:2d} it {it:3d} k_max {kmax:.3f} max by shell {' '.join(f'{v:4.1f}' for v in mx)} blobs {len(blobs)}", flush=True)
    # hold the endpoint, then encode (libx264 if the build has it, else mpeg4); even dimensions for yuv420p
    last = frame_dir / f"frame{n - 1:03d}.png"
    for k in range(hold):
        (frame_dir / f"frame{n + k:03d}.png").write_bytes(last.read_bytes())
    out = out_dir / f"four_panel_{tag}{suffix}.mp4"
    ff = Path(sys.executable).parent / "ffmpeg"                      # the conda env's ffmpeg has libx264; /usr/bin's does not
    base = [str(ff) if ff.exists() else "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frame_dir / "frame%03d.png"),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]
    r = subprocess.run(base + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)])
    if r.returncode != 0:
        r = subprocess.run(base + ["-c:v", "mpeg4", "-q:v", "3", "-pix_fmt", "yuv420p", str(out)])
    (out_dir / f"four_panel_{tag}{suffix}_frames.json").write_text(json.dumps(dict(tag=tag, title=title, rows=rows), indent=1))
    print("saved", out, f"({n} frames + {hold} held, {fps} fps, encoder rc {r.returncode})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("mask")
    ap.add_argument("--title", default=None); ap.add_argument("--label", default="DESI DR1 BGS_ANY")
    ap.add_argument("--sites", default="", help='"x,y,name;x,y,name" in Mpc/h (slab array x, y)')
    ap.add_argument("--fps", type=int, default=3); ap.add_argument("--hold", type=int, default=4)
    ap.add_argument("--dpi", type=int, default=100); ap.add_argument("--out-dir", default=str(MOVIES))
    ap.add_argument("--panel4", default="observed", choices=["observed", "residual"],
                    help="fourth panel: the observed delta_g, or predicted - observed, both smoothed at --resid-smooth Mpc/h inside the footprint")
    ap.add_argument("--resid-smooth", type=float, default=8.0); ap.add_argument("--resid-lim", type=float, default=1.0)
    a = ap.parse_args()
    sites = []
    for s in [v for v in a.sites.split(";") if v.strip()]:
        x, y, name = s.split(",", 2); sites.append((float(x), float(y), name.strip()))
    render(a.tag, a.mask, a.title or a.tag, a.label, sites, a.fps, a.hold, a.dpi, Path(a.out_dir), a.panel4, a.resid_smooth, a.resid_lim)
