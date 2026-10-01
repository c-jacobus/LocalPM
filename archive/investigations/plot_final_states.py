"""The converged state of all three anneal arms, against the target.

    row 0  TARGET                         row 2  full anneal   (s ramp + band)
    row 1  flat control (s=8, k=0.6)      row 3  band anneal only (k_max, s=8)

    col 0  delta_IC (slab mean)   col 1  z=0 rho/rho_bar (log)   col 2  galaxies in RSD

Plus a diagnostics figure: `r(k)` and `P_fit/P_true` for all three arms on one axis.

WHY BOTH FIGURES. The panels show what the fields LOOK like; the diagnostics say what they ARE.
This project's own standing rule is that no accuracy claim rests on a picture or on a real-space
scalar -- so the panels are here to make the failure legible, and the k-resolved curves are the
actual result. `P_fit/P_true` is plotted alongside `r(k)` deliberately: a healthy MAP SHRINKS
(`P < 1`, Wiener-like, trading amplitude for phase wherever per-mode SNR is below 1), so `P > 1`
at a k where `r` is poor is the prior-arbitrage signature, and it is visible without reference to
the truth's phases.

ALL THREE ARMS END AT THE SAME `(s = 8, k_max = 0.6)`, so every panel and every curve here is a
comparison at one identical objective -- the only point in the whole run where that is true.
Each FIT is tapered in real space at `R = pi/k_max = 5.24 Mpc/h` (that shared final band); the
TARGET is never smoothed, matching the single-frame and movie convention.
"""
import json
import os
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import chunk_infer_galaxy_render as G
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_results/smooth")
BOX, RES = G.BOX, G.RES
ARMS = [("sm_flat", "flat control\n" + r"$s=8$, $k_{\max}=0.6$", "0.35"),
        ("sm_anneal", "full anneal\n" + r"$s$ ramp + band", "C3"),
        ("sm_konly", "band anneal only\n" + r"$k_{\max}$, $s=8$", "C0")]
K_FINAL = 0.6
R_TAPER = onp.pi / K_FINAL          # 5.24 Mpc/h -- the shared final band, applied to every FIT


def kbins(nb=18):
    kf = 2 * onp.pi / BOX
    kx = onp.fft.fftfreq(RES, d=1.0 / RES) * kf
    kz = onp.fft.rfftfreq(RES, d=1.0 / RES) * kf
    kk = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    edges = onp.geomspace(kf * 1.5, K_FINAL, nb + 1)
    return kk, edges


def spectra(fit, tru, kk, edges):
    """Shell-average power and cross-power FIRST, then ratio -- the project's aggregation rule."""
    A = onp.fft.rfftn(fit - fit.mean()); B = onp.fft.rfftn(tru - tru.mean())
    kc, r, pr = [], [], []
    for i in range(len(edges) - 1):
        m = (kk >= edges[i]) & (kk < edges[i + 1])
        if not m.any():
            continue
        pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B[m]) ** 2))
        cx = float(onp.sum((A[m] * onp.conj(B[m])).real))
        kc.append(float(kk[m].mean()))
        r.append(cx / onp.sqrt(max(pa * pb, 1e-300)))
        pr.append(pa / max(pb, 1e-300))
    return onp.array(kc), onp.array(r), onp.array(pr)


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    aH, fgrow = G.rsd_factor(cosmo, 1.0)
    zc = BOX / 2.0
    k0, k1 = G.slab_bounds(zc, G.SLAB)
    dxc = BOX / RES

    dL_t = onp.load(OUT / "chunk_infer_sm_flat_frames" / "dL_true.npy").astype(onp.float64)
    kk, edges = kbins()

    cache = OUT / "final_states_panels.npz"
    rows, curves = [], []
    cached = dict(onp.load(cache, allow_pickle=True)) if cache.exists() else None
    if cached is not None:
        print(f"    reusing cached panels from {cache}", flush=True)
    store = {}
    for tag, lab, col in [("__target__", "TARGET", "k")] + ARMS:
        rng = onp.random.default_rng(G.SEED)           # same galaxy draw for every row
        if tag != "__target__":
            d = onp.load(OUT / f"chunk_infer_{tag}_frames" / "dL_final.npy").astype(onp.float64)
            kc, r, pr = spectra(d, dL_t, kk, edges)
            curves.append((lab.replace("\n", "  "), col, kc, r, pr))
            del d
        if cached is not None and f"{tag}_ic" in cached:
            ic, rho, gal = cached[f"{tag}_ic"], cached[f"{tag}_rho"], cached[f"{tag}_gal"]
        else:
            if tag == "__target__":
                d = dL_t
            else:
                d = onp.load(OUT / f"chunk_infer_{tag}_frames" / "dL_final.npy").astype(onp.float64)
                d = G.taper_smooth(d, R_TAPER, dxc)
            ic = d[:, :, k0:k1].mean(axis=2)
            if G.IC_SMOOTH > 0:
                from scipy.ndimage import gaussian_filter
                ic = gaussian_filter(ic, G.IC_SMOOTH / dxc, mode="wrap")
            rho, gal, rms = G.build_panels(cosmo, d, aH, rng, lab.replace("\n", " "))
            del d
        store[f"{tag}_ic"], store[f"{tag}_rho"], store[f"{tag}_gal"] = ic, rho, gal
        rows.append((lab, ic, rho, gal))

    if cached is None:
        onp.savez_compressed(cache, **store)
        print(f"    cached panels -> {cache}", flush=True)

    # ---------------- figure 1: the fields
    ext = [0, BOX, 0, BOX]
    lg = lambda a: onp.log10(onp.maximum(a, 1e-3))
    ic_lo, ic_hi = G.IC_LIM
    dlo, dhi = onp.log10(G.RHO_LIM[0]), onp.log10(G.RHO_LIM[1])
    dpi, pin = 170, 2.6
    L, R, T, B, GX, GY, CB = 1.05, 0.22, 0.62, 1.30, 0.14, 0.14, 0.18
    FW = L + R + 2 * GX + 3 * pin
    FH = T + B + 3 * GY + 4 * pin
    fig = plt.figure(figsize=(FW, FH), dpi=dpi)
    for rr, (nm, ic, rho, gal) in enumerate(rows):
        yy = (B + (3 - rr) * (pin + GY)) / FH
        for c in range(3):
            a = fig.add_axes([(L + c * (pin + GX)) / FW, yy, pin / FW, pin / FH])
            if c == 0:
                im0 = a.imshow(ic.T, origin="lower", cmap="RdBu_r", vmin=ic_lo, vmax=ic_hi,
                               extent=ext, interpolation="none", aspect="equal")
            elif c == 1:
                im1 = a.imshow(lg(rho).T, origin="lower", cmap=G.DENS_CMAP, vmin=dlo, vmax=dhi,
                               extent=ext, interpolation="none", aspect="equal")
            else:
                a.scatter(gal[:, 0], gal[:, 1], s=0.9, c="k", marker="o", linewidths=0, alpha=0.7)
                a.set_facecolor("white")
            a.set_xlim(0, BOX); a.set_ylim(0, BOX); a.set_aspect("equal")
            tk = [0, 200, 400, 600, 800, 1000]
            a.set_xticks(tk); a.set_yticks(tk); a.set_yticklabels([])
            if rr == 0:
                a.set_title([r"initial conditions  $\delta_{\rm IC}$",
                             r"$z=0$ matter density  $\rho/\bar\rho$",
                             r"galaxies in redshift space"][c], fontsize=10, pad=6)
            if rr == 3:
                a.set_xticklabels([f"{t/1000:g}" for t in tk])
                a.set_xlabel(r"$x\;[h^{-1}\mathrm{Gpc}]$", labelpad=2)
            else:
                a.set_xticklabels([])
            if c == 0:
                a.text(-0.10, 0.5, nm, transform=a.transAxes, rotation=90, va="center",
                       ha="center", fontsize=9.5, weight="bold", color="0.15")
    for c, (im, lb) in enumerate(((im0, r"$\delta_{\rm IC}$  (slab mean)"), (im1, r"$\rho/\bar\rho$"))):
        cbw = 0.80 * pin                      # narrower than the panel: the adjacent tick labels
        off = 0.5 * (pin - cbw)                # ("10" and "0.1") otherwise run together
        cax = fig.add_axes([(L + c * (pin + GX) + off) / FW, 0.30 / FH, cbw / FW, CB / FH])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_ticks([-1.0, 0.0, 1.0])
        if c == 1:
            cb.set_ticklabels(["0.1", "1", "10"])
        cb.set_label(lb, fontsize=9)
    fig.text(0.5, 1 - 0.14 / FH,
             r"converged state after 60 iterations   |   $256^3$ over 1 $h^{-1}$Gpc, open BC   |   "
             rf"all arms at $s=8$, $k_{{\max}}=0.6$; fits tapered $R={R_TAPER:.1f}\,h^{{-1}}$Mpc",
             ha="center", va="top", fontsize=9.5)
    p1 = Path("../results/final_states_panels.png")
    p1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    print(f"    wrote {p1}", flush=True)

    # ---------------- figure 2: what the fields ARE
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=150)
    for lab, col, kc, r, pr in curves:
        ax[0].semilogx(kc, r, "-o", color=col, ms=3.2, lw=1.6, label=lab)
        ax[1].loglog(kc, pr, "-o", color=col, ms=3.2, lw=1.6, label=lab)
    ax[0].set_ylabel(r"$r(k)$"); ax[0].set_ylim(-0.05, 1.02)
    ax[0].axhline(0, color="k", lw=0.6, alpha=0.4)
    ax[1].set_ylabel(r"$P_{\rm fit}/P_{\rm true}$")
    ax[1].axhline(1.0, color="k", lw=0.8, alpha=0.6)
    ax[1].fill_between([kc[0], kc[-1]], 1.0, 10.0, color="C3", alpha=0.06)
    ax[1].text(kc[0] * 1.15, 3.0, "excess power\n(prior arbitrage)", fontsize=7.5, color="C3")
    for a in ax:
        a.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$"); a.grid(alpha=0.25, which="both")
        a.legend(fontsize=8, loc="lower left")
    fig.suptitle("converged state, all three arms at the identical final objective "
                 r"($s=8$, $k_{\max}=0.6$)", fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = Path("../results/final_states_diagnostics.png")
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    print(f"    wrote {p2}", flush=True)

    print("\n=== converged state, shell-averaged ===")
    print(f"    {'k':>7}  " + "  ".join(f"{l.split('  ')[0][:12]:>14}" for l, _, _, _, _ in curves))
    for i in range(len(curves[0][2])):
        print(f"    {curves[0][2][i]:7.4f}  " +
              "  ".join(f"r={c[3][i]:+.3f} P={c[4][i]:5.2f}" for c in curves))


if __name__ == "__main__":
    main()
