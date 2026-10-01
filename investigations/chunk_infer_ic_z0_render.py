"""Both fields in one animation: initial conditions on top, the z=0 density field below.

Earlier renderers put these in SEPARATE files (`FIELD="dl"` vs `FIELD="model"`), which makes it
easy to look at an animation of the INITIAL field -- Gaussian by construction, smooth at any band,
by definition never showing a filament -- and conclude the forward model produces no nonlinear
structure. This one shows both at once, on the same frame, so the question never arises:

    top     truth delta_L                |  reconstruction delta_L at this iteration
    bottom  data at z=0 (noisy)          |  forward model at z=0 at this iteration

The two rows are different quantities and get their own scaling. `delta_L` is a near-Gaussian
field and gets a symmetric linear stretch about zero. The z=0 density is strongly non-Gaussian
with a long positive tail (`delta` reaches `+1595` at the true IC amplitude, `dx = 1.95 Mpc/h`),
so a symmetric linear scale would put the entire cosmic web into two or three colour levels --
it gets `log10(1 + delta)` on a percentile range, the standard choice for a web slice.

NO SMOOTHING ANYWHERE. `interpolation="none"`, `resample=False`, and the panel is sized so one
array cell is at least one device pixel -- matplotlib resampling a `512^2` array into a 500-pixel
axes is itself enough to destroy every cell-scale feature before it reaches the screen. Use
`ZOOM_MPC` to crop; the default crops to 250 Mpc/h, which at `dx = 1.95` is `128^2` cells.

Usage: python3 chunk_infer_ic_z0_render.py <tag> [fps] [zoom_mpc | 0 for the whole box]
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = sys.argv[1] if len(sys.argv) > 1 else "nl512real"
FPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ZOOM_MPC = float(sys.argv[3]) if len(sys.argv) > 3 else 250.0
BOX = 1000.0
CX = float(os.environ.get("ZR_CX", 0.5))
CY = float(os.environ.get("ZR_CY", 0.5))
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
FRAMES = OUT / f"chunk_infer_{TAG}_frames"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "font.size": 9, "axes.labelsize": 10, "legend.frameon": False,
})


def main():
    meta = json.load(open(OUT / f"chunk_infer_{TAG}.json"))
    hist = meta["history"]
    res = int(meta["res"])
    dx = BOX / res
    whole = ZOOM_MPC <= 0
    n = res if whole else max(int(round(ZOOM_MPC / dx)), 8)
    i0 = 0 if whole else min(max(int(round(CX * res)) - n // 2, 0), res - n)
    j0 = 0 if whole else min(max(int(round(CY * res)) - n // 2, 0), res - n)
    sl = (slice(i0, i0 + n), slice(j0, j0 + n))
    ext = [i0 * dx, (i0 + n) * dx, j0 * dx, (j0 + n) * dx]

    dl_true = onp.load(FRAMES / "truth_slice.npy")[sl]
    d0 = onp.load(FRAMES / "data_slice.npy")[sl]
    v_dl = 3.0 * float(onp.std(dl_true))
    lg = lambda a: onp.log10(onp.maximum(a, 1e-3))
    v0lo, v0hi = onp.percentile(lg(d0), [0.5, 99.5])

    dpi = 160
    ppc = max(int(onp.ceil(400 / n)), 1)
    pin = n * ppc / dpi
    L, R, Tp, B, GX, GY = 0.72, 0.20, 1.15, 0.52, 0.42, 0.50
    FW, FH = L + R + GX + 2 * pin, Tp + B + GY + 2 * pin

    outdir = FRAMES / ("png_ic_z0" + ("" if whole else f"_{int(ZOOM_MPC)}"))
    outdir.mkdir(exist_ok=True)
    paths = []
    for h in hist:
        it = h["it"]
        f_dl, f_m = FRAMES / f"slice_{it:03d}.npy", FRAMES / f"model_{it:03d}.npy"
        if not (f_dl.exists() and f_m.exists()):
            continue
        rec, mod = onp.load(f_dl)[sl], onp.load(f_m)[sl]
        fig = plt.figure(figsize=(FW, FH), dpi=dpi)
        y_top, y_bot = (B + pin + GY) / FH, B / FH
        panels = [
            (0, y_top, dl_true, r"truth $\delta_L$  (initial conditions)", "RdBu_r", -v_dl, v_dl),
            (1, y_top, rec, f"reconstructed $\\delta_L$, iteration {it}", "RdBu_r", -v_dl, v_dl),
            (0, y_bot, lg(d0), r"data at $z=0$ (noisy)", "inferno", v0lo, v0hi),
            (1, y_bot, lg(mod), f"forward model at $z=0$, iteration {it}", "inferno", v0lo, v0hi),
        ]
        for col, yy, img, ttl, cmap, lo, hi in panels:
            a = fig.add_axes([(L + col * (pin + GX)) / FW, yy, pin / FW, pin / FH])
            a.imshow(img.T, origin="lower", cmap=cmap, vmin=lo, vmax=hi, extent=ext,
                     interpolation="none", aspect="equal", resample=False)
            a.set_title(ttl, fontsize=9, pad=4)
            if abs(yy - y_bot) < 1e-9:
                a.set_xlabel(r"$x\;[h^{-1}\mathrm{Mpc}]$", labelpad=2)
            else:
                a.set_xticklabels([])
            if col == 0:
                a.set_ylabel(r"$y\;[h^{-1}\mathrm{Mpc}]$", labelpad=2)
            else:
                a.set_yticklabels([])
            if not whole:
                for c in range(1, 2):        # the 500 Mpc/h core boundaries, if in view
                    for v in (BOX * c / 2,):
                        if ext[0] < v < ext[1]:
                            a.axvline(v, color="0.6", lw=0.6, alpha=0.7)
                        if ext[2] < v < ext[3]:
                            a.axhline(v, color="0.6", lw=0.6, alpha=0.7)

        k = onp.array(h["k"]); r = onp.array(h["r"])
        fig.text(0.5, 1 - 0.18 / FH,
                 f"{res}$^3$ over 1 Gpc$/h$, 8 cores of 500 Mpc$/h$" +
                 ("" if whole else f"  |  {ZOOM_MPC:.0f} Mpc$/h$ zoom, {n}$^2$ cells, "
                                   f"1 cell = {ppc} px, no interpolation"),
                 ha="center", va="top", fontsize=10.5)
        fig.text(0.5, 1 - 0.46 / FH,
                 f"iteration {it}   |   $k_{{\\max}}={h['k_max']:.3f}$   |   "
                 f"$r(k)$: {r[0]:.3f} at $k={k[0]:.3f}$, {r[len(r)//2]:.3f} at "
                 f"$k={k[len(k)//2]:.3f}$, {r[-1]:.3f} at $k={k[-1]:.3f}$",
                 ha="center", va="top", fontsize=9, color="0.25")
        fig.text(0.5, 1 - 0.72 / FH,
                 r"top: initial field (Gaussian by construction)"
                 r"   |   bottom: evolved density, $\log_{10}(1+\delta)$",
                 ha="center", va="top", fontsize=8.5, color="0.45")
        p = outdir / f"frame_{it:03d}.png"
        fig.savefig(p, dpi=dpi)
        plt.close(fig)
        paths.append(p)
        del rec, mod

    suffix = "" if whole else f"_zoom{int(ZOOM_MPC)}"
    print(f"wrote {len(paths)} frames ({n}^2 cells, {ppc} px/cell) to {outdir}")
    rc = os.system(f"cd {outdir} && ffmpeg -y -loglevel error -framerate {FPS} "
                   f"-i frame_%03d.png -c:v libvpx-vp9 -b:v 3M -pix_fmt yuv420p "
                   f"{OUT}/chunk_infer_{TAG}_ic_z0{suffix}.webm")
    print("wrote webm" if rc == 0 else "(no webm)")


if __name__ == "__main__":
    main()
