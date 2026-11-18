"""SAMPLING_RESULTS 9.82 figure: redshift-space galaxy field on ph3001 (LOS vertical), Abacus vs HEFT with no FoG, the production Gaussian mixture,
the 9.51 delta_L-conditioned kernel and the deep-well potential width, each with its field-level fitted coefficients; residuals smoothed at the
likelihood's scale; where each model puts LOS dispersion.   -> figures/heft_virial_slices.{png,pdf}"""
from pathlib import Path
import sys
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S
from hyppm import balance_cmaps as BC
import cmocean
# ---- format knobs ---------------------------------------------------------------------------------------------------------------------------
SLAB_CELLS = 5            # slab thickness along x (cells of 1.95 Mpc/h)
R_DENS = 1.5              # Gaussian smoothing of the density panels [Mpc/h]
R_RES = 4.0               # smoothing of the residual panels [Mpc/h] (~ the k <= 0.3 likelihood band)
ZOOM = 80.0               # zoom box side [Mpc/h]
VMAX_DENS = (0.0, 2.2)    # log10(1 + delta) colour range
VMAX_RES = 1.5            # residual colour range (delta units)
# ---------------------------------------------------------------------------------------------------------------------------------------------
MF = __import__("os").environ.get("OM_MF", "1"); Z = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/heft_virial/slices_ph3001_mf{MF}.npz"); RES, BOX = 256, 500.0; DX = BOX / RES
VARS = [("none", "HEFT, no FoG"), ("mix_s10_f0.2", "HEFT + Gaussian mixture\n(production: 10 Mpc/h, 20%)"), ("k951_suite", "HEFT + 9.51 kernel\n(9.52 suite prior)"),
        ("thr_d90_a0.6", r"HEFT + deep-well width" + "\n" + r"$0.6\sqrt{(D_4-90)_+/3}$")]
sm = lambda f, r: gaussian_filter(f.astype(onp.float64), r / DX, mode="wrap")
# slab: the x position holding the densest cell of the real-space data (a massive halo), LOS = z (array axis 2) shown vertical
dr = sm(Z["data_real"], 2.0); ix, iy, iz = onp.unravel_index(onp.argmax(dr), dr.shape); sl = slice(max(0, ix - SLAB_CELLS // 2), ix - SLAB_CELLS // 2 + SLAB_CELLS)
slab = lambda f: f[sl].mean(0).T          # (z, y): LOS vertical
ext = [0, BOX, 0, BOX]; zc = ((iy + 0.5) * DX, (iz + 0.5) * DX); zx = [zc[0] - ZOOM / 2, zc[0] + ZOOM / 2]; zz = [zc[1] - ZOOM / 2, zc[1] + ZOOM / 2]
lg = lambda f: onp.log10(onp.maximum(f, 1e-3))
S.use_prd_style(0.8)
fig, ax = plt.subplots(4, 5, figsize=(15.5, 13.2), gridspec_kw=dict(wspace=0.04, hspace=0.16, left=0.03, right=0.94, top=0.93, bottom=0.02))
cmap_g = BC.balance_blue().to_matplotlib()                 # black -> blues -> off-white (user preference for galaxy density)
panels = [("data", "Abacus HOD galaxies\n(redshift space)")] + [(f"g_{v}", lab) for v, lab in VARS]
for j, (k, lab) in enumerate(panels):
    for row, zoom in ((0, False), (1, True)):
        a = ax[row, j]; f = slab(sm(Z[k], R_DENS))
        a.imshow(lg(f), origin="lower", extent=ext, cmap=cmap_g, vmin=VMAX_DENS[0], vmax=VMAX_DENS[1], interpolation="nearest")
        if zoom:
            a.set_xlim(zx); a.set_ylim(zz)
        else:
            a.set_title(lab, fontsize=10); a.add_patch(plt.Rectangle((zx[0], zz[0]), ZOOM, ZOOM, fill=False, ec="#eb6834", lw=1.2))
        a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel(r"LOS $z$ [500 Mpc/$h$]"); ax[1, 0].set_ylabel(f"LOS, zoom {ZOOM:g} Mpc/$h$")
# residuals data - model at the likelihood scale, and their power in 0.1 < k <= 0.3 (whole box)
kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(RES, 1 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1 / RES) * kf; KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
MU = onp.abs(k3[None, None, :]) / onp.where(KM > 0, KM, 1); band = (KM > 0.1) & (KM <= 0.3); W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1
a = ax[2, 0]; a.imshow(lg(slab(sm(Z["data_real"], R_DENS))), origin="lower", extent=ext, cmap=cmap_g, vmin=VMAX_DENS[0], vmax=VMAX_DENS[1], interpolation="nearest"); a.set_xlim(zx); a.set_ylim(zz); a.set_xticks([]); a.set_yticks([]); a.set_title("same galaxies, REAL space", fontsize=9)
a = ax[3, 0]; a.imshow(slab(sm(Z["data"].astype(onp.float64) - 1, R_RES)), origin="lower", extent=ext, cmap=cmocean.cm.balance, vmin=-3 * VMAX_RES, vmax=3 * VMAX_RES, interpolation="nearest"); a.set_xlim(zx); a.set_ylim(zz); a.set_xticks([]); a.set_yticks([]); a.set_title(f"data $\\delta$, $R$ = {R_RES:g} (x3 range)", fontsize=9)
txt = ["residual power / shot, 0.1 < k <= 0.3:"]
for j, (v, lab) in enumerate(VARS, start=1):
    r = Z["data"].astype(onp.float64) - Z[f"g_{v}"]; F = onp.abs(onp.fft.rfftn(r - r.mean())) ** 2 * BOX ** 3 / RES ** 6
    p = lambda m: (W * F)[m].sum() / W[m].sum() * 2.988e-4
    txt.append(f"  {lab.split(chr(10))[0]:28s} {p(band):.3f}  (mu<0.3 {p(band & (MU < 0.3)):.3f}, mu>0.7 {p(band & (MU > 0.7)):.3f})")
    a = ax[2, j]; a.imshow(slab(sm(r, R_RES)), origin="lower", extent=ext, cmap=cmocean.cm.balance, vmin=-VMAX_RES, vmax=VMAX_RES, interpolation="nearest")
    a.set_xlim(zx); a.set_ylim(zz); a.set_xticks([]); a.set_yticks([]); a.set_title(f"data $-$ model, $R$ = {R_RES:g}\n$P_{{err}}/P_{{shot}}$ {p(band):.3f}: $\\mu<0.3$ {p(band & (MU < 0.3)):.3f}, $\\mu>0.7$ {p(band & (MU > 0.7)):.3f}", fontsize=8.5)
    a = ax[3, j]; w = slab(Z[f"sigrms_{v}"]); a.imshow(w, origin="lower", extent=ext, cmap="magma", vmin=0, vmax=12, interpolation="nearest")
    a.set_xlim(zx); a.set_ylim(zz); a.set_xticks([]); a.set_yticks([]); a.set_title("rms LOS width given to particles", fontsize=9)
sm_ = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(0, 12)); fig.colorbar(sm_, cax=fig.add_axes([0.945, 0.03, 0.01, 0.2]), label="Mpc/$h$")
sm_ = plt.cm.ScalarMappable(cmap=cmocean.cm.balance, norm=plt.Normalize(-VMAX_RES, VMAX_RES)); fig.colorbar(sm_, cax=fig.add_axes([0.945, 0.27, 0.01, 0.2]), label=r"$\delta$")
fig.suptitle(f"ph3001, {MF}x force mesh, true theta and phases, coefficients fitted per model on this field (k <= 0.3), slab x = {sl.start * DX:.0f}-{sl.stop * DX:.0f} Mpc/h; densities log10(1+delta) smoothed {R_DENS:g} Mpc/h", fontsize=11)
Path(__file__).resolve().parents[1].joinpath("figures").mkdir(exist_ok=True)
for ext_ in ("png", "pdf"):
    fig.savefig(Path(__file__).resolve().parents[1] / "figures" / f"heft_virial_slices_mf{MF}.{ext_}", dpi=130)
print("\n".join(txt)); print("-> figures/heft_virial_slices.{png,pdf}")
