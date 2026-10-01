"""Animate the 3x2 frame across a MAP run's iterations.

    col 0   delta_IC            diverging blue/red
    col 1   rho/rho_bar at z=0  log greyscale, ticked {0.1, 1, 10}
    col 2   galaxies in RSD     point scatter from the HEFT bias weights

    row 0   TARGET (fixed)      row 1   FIT at this iteration

Reuses `chunk_infer_galaxy_render` wholesale -- the forward, the RSD conversion (Kaiser-validated),
the CIC deposit, the taper -- so the animation and the single frame cannot drift apart.

TWO THINGS THAT MAKE THIS TRACTABLE:

  * the TARGET row is computed ONCE. It does not depend on the iteration, and it is half the
    forward-model cost of the whole movie.
  * the fit's real-space taper radius FOLLOWS that iteration's own `k_max` (`R = pi / k_max`),
    read from the run's own JSON history. During the anneal `k_max` moves by a factor of ~12, so a
    single fixed radius would over-smooth the early frames and under-smooth the late ones. The
    target is never smoothed.

Needs `dL3d_*.npy` snapshots, written by `chunk_infer_openbc_smooth.py` at `CS_SNAP_EVERY`. A 2D
slice cannot feed this: columns 1 and 2 both require running the forward model.

Usage:
    CO_RES=256 CO_BUF=32 GR_OPENBC=1 python3 chunk_infer_galaxy_movie.py <frames_dir> <out.webm>
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import chunk_infer_galaxy_render as G
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

FPS = int(os.environ.get("GM_FPS", 4))
MAX_FRAMES = int(os.environ.get("GM_MAX", 0))     # 0 = all
BOX, RES = G.BOX, G.RES


def frame_iters(frames_dir):
    out = []
    for p in sorted(Path(frames_dir).glob("dL3d_*.npy")):
        m = re.search(r"dL3d_(\d+)\.npy", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return out


def main():
    frames_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("../results/galaxy_movie.webm")
    snaps = frame_iters(frames_dir)
    if MAX_FRAMES:
        snaps = snaps[:MAX_FRAMES]
    if not snaps:
        raise SystemExit(f"no dL3d_*.npy snapshots in {frames_dir}")

    # the run's own (s, k_max) history, so each frame's taper matches the band it was fit on
    hist = {}
    for j in Path(frames_dir).parent.glob("chunk_infer_*.json"):
        if frames_dir.name.startswith(f"chunk_infer_{j.stem.split('chunk_infer_')[-1]}"):
            for h in json.load(open(j)).get("history", []):
                hist[h["it"]] = h
    print(f"    {len(snaps)} snapshots, {len(hist)} history entries", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    aH, fgrow = G.rsd_factor(cosmo, 1.0)
    rng = onp.random.default_rng(G.SEED)
    zc = BOX / 2.0
    k0, k1 = G.slab_bounds(zc, G.SLAB)

    # ---- TARGET row: computed ONCE (iteration-independent, half the movie's forward cost)
    t0 = time.time()
    dL_t = onp.load(frames_dir / "dL_true.npy").astype(onp.float64)
    ic_t = dL_t[:, :, k0:k1].mean(axis=2)
    if G.IC_SMOOTH > 0:
        from scipy.ndimage import gaussian_filter
        ic_t = gaussian_filter(ic_t, G.IC_SMOOTH / (BOX / RES), mode="wrap")
    rho_t, gal_t, rms_t = G.build_panels(cosmo, dL_t, aH, rng, "target")
    print(f"    target row done in {time.time()-t0:.0f}s", flush=True)
    del dL_t

    lo, hi = (0, BOX) if G.ZOOM <= 0 else (BOX / 2 - G.ZOOM / 2, BOX / 2 + G.ZOOM / 2)
    ext = [0, BOX, 0, BOX]
    lg = lambda a: onp.log10(onp.maximum(a, 1e-3))
    ic_lo, ic_hi = G.IC_LIM
    dlo, dhi = onp.log10(G.RHO_LIM[0]), onp.log10(G.RHO_LIM[1])

    png_dir = frames_dir / "png_movie"
    png_dir.mkdir(exist_ok=True)
    dpi, pin = 170, 2.85
    L, R, T, B, GX, GY, CB = 0.78, 0.22, 0.62, 1.35, 0.16, 0.16, 0.20
    FW, FH = L + R + 2 * GX + 3 * pin, T + B + GY + 2 * pin

    for n, (it, path) in enumerate(snaps):
        t1 = time.time()
        dL_f = onp.load(path).astype(onp.float64)
        h = hist.get(it, {})
        k_now = float(h.get("k_max", 0.0))
        s_now = float(h.get("s", float("nan")))
        # taper radius tracks THIS iteration's band; the target is never smoothed
        Rtap = (onp.pi / k_now) if k_now > 0 else 0.0
        if Rtap > 0:
            dL_f = G.taper_smooth(dL_f, Rtap, BOX / RES)
        ic_f = dL_f[:, :, k0:k1].mean(axis=2)
        if G.IC_SMOOTH > 0:
            from scipy.ndimage import gaussian_filter
            ic_f = gaussian_filter(ic_f, G.IC_SMOOTH / (BOX / RES), mode="wrap")
        rho_f, gal_f, rms_f = G.build_panels(cosmo, dL_f, aH, rng, f"fit it={it}")
        del dL_f

        fig = plt.figure(figsize=(FW, FH), dpi=dpi)
        rows = [("TARGET", ic_t, rho_t, gal_t), ("FIT", ic_f, rho_f, gal_f)]
        for r, (nm, ic, rho, gal) in enumerate(rows):
            yy = (B + (1 - r) * (pin + GY)) / FH
            for c in range(3):
                a = fig.add_axes([(L + c * (pin + GX)) / FW, yy, pin / FW, pin / FH])
                if c == 0:
                    im0 = a.imshow(ic.T, origin="lower", cmap="RdBu_r", vmin=ic_lo, vmax=ic_hi,
                                   extent=ext, interpolation="none", aspect="equal")
                elif c == 1:
                    im1 = a.imshow(lg(rho).T, origin="lower", cmap=G.DENS_CMAP, vmin=dlo,
                                   vmax=dhi, extent=ext, interpolation="none", aspect="equal")
                else:
                    a.scatter(gal[:, 0], gal[:, 1], s=1.1, c="k", marker="o",
                              linewidths=0, alpha=0.7)
                    a.set_facecolor("white")
                a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
                tk = [t for t in (0, 200, 400, 600, 800, 1000) if lo - 1e-9 <= t <= hi + 1e-9]
                a.set_xticks(tk); a.set_yticks(tk); a.set_yticklabels([])
                if r == 0:
                    a.set_title([r"initial conditions  $\delta_{\rm IC}$",
                                 r"$z=0$ matter density  $\rho/\bar\rho$",
                                 r"galaxies in redshift space"][c], fontsize=10, pad=6)
                    a.set_xticklabels([])
                else:
                    a.set_xticklabels([f"{t/1000:g}" for t in tk])
                    a.set_xlabel(r"$x\;[h^{-1}\mathrm{Gpc}]$", labelpad=2)
                if c == 0:
                    a.text(-0.055, 0.5, nm, transform=a.transAxes, rotation=90, va="center",
                           ha="center", fontsize=12, weight="bold", color="0.15")
        for c, (im, lab) in enumerate(((im0, r"$\delta_{\rm IC}$  (slab mean)"),
                                       (im1, r"$\rho/\bar\rho$"))):
            cax = fig.add_axes([(L + c * (pin + GX)) / FW, 0.30 / FH, pin / FW, CB / FH])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.set_ticks([-1.0, 0.0, 1.0])
            if c == 1:
                cb.set_ticklabels(["0.1", "1", "10"])
            cb.set_label(lab, fontsize=9)
        fig.text(0.5, 1 - 0.16 / FH,
                 f"{RES}" + r"$^3$ over 1 $h^{-1}$Gpc, open BC   |   iteration "
                 f"{it}   |   $s={s_now:.2f}$, $k_{{\\max}}={k_now:.3f}$" +
                 (f", FIT tapered $R={Rtap:.0f}$" + r" $h^{-1}$Mpc" if Rtap > 0 else ""),
                 ha="center", va="top", fontsize=9.5)
        fp = png_dir / f"frame_{n:03d}.png"
        fig.savefig(fp, bbox_inches="tight")
        plt.close(fig)
        print(f"    frame {n+1}/{len(snaps)} (it={it}, s={s_now:.2f}, k_max={k_now:.3f}) "
              f"{time.time()-t1:.0f}s", flush=True)

    # `out_path` MUST be absolute here: the command `cd`s into `png_dir` first, so a relative
    # path (the default `../results/...`) would resolve against the FRAMES directory, not the
    # working directory, and ffmpeg would fail on a non-existent parent. `mkdir` above uses the
    # process CWD, so the two disagree about what `..` means -- which is exactly what happened.
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rc = os.system(f"cd {png_dir} && ffmpeg -y -loglevel error -framerate {FPS} "
                   f"-i frame_%03d.png -c:v libvpx-vp9 -b:v 4M -pix_fmt yuv420p {out_path}")
    print(f"    wrote {out_path}" if rc == 0 else f"    frames in {png_dir} (no webm)", flush=True)


if __name__ == "__main__":
    main()
