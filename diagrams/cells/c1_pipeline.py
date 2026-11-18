# =============================================================================
# Figure 1: one tile, from white noise to galaxies.
#
#   eps (white noise, the sampled latent) -> delta_L (FFT-free multilevel IC) -> Psi (2LPT displacements; arrows)
#   -> delta_m (8 BullFrog steps on the open tile, lightcone crossing) -> delta_g (HEFT + potential FoG, redshift space).
#   The dashed arrow underneath is the gradient: every stage has a hand-written adjoint, so d(ln L)/d(eps) flows back
#   through the same chain.
# Every thumbnail is the PRODUCTION model's own output (diffpm.Model, 512 per Gpc/h, 1x convf, C = 128 tile = 250 h^-1 Mpc,
# make_data_engine.py on a CPU), the same slice through each stage. Absolute check printed below (READ FIRST rule).
# =============================================================================
E = np.load(DATA / "engine_tile.npz")
print("calibration:", E["calib"])
S_ = 1.08            # thumbnail side (in)
GAP = 0.40           # arrow gap
X0, Y0 = 0.05, 0.55
fig, ax = canvas(5 * S_ + 4 * GAP + 0.1, 2.15)


def thumb(k, img, vmin, vmax):
    a = image_axes(fig, X0 + k * (S_ + GAP), Y0, S_, S_)
    a.imshow(img.T, origin="lower", cmap=REDS, vmin=vmin, vmax=vmax, interpolation="nearest")
    return a


lo_hi = lambda f, p: tuple(np.percentile(f, [p, 100 - p]))
thumb(0, E["eps"], *lo_hi(E["eps"], 1.0))
thumb(1, E["deltaL"], *lo_hi(E["deltaL"], 1.0))
# 2LPT displacements: arrows on a coarse sub-lattice over the linear field, faded
dl_ = E["deltaL"]
a = thumb(2, dl_, np.percentile(dl_, 1) - 2.5 * np.ptp(dl_), np.percentile(dl_, 99))
st = 8
ps = E["psi1"]
n = ps.shape[-1]
dxe = float(E["dx"])
I, J = np.meshgrid(np.arange(st // 2, n, st), np.arange(st // 2, n, st), indexing="ij")
a.quiver(I, J, ps[0][I, J] / dxe, ps[1][I, J] / dxe, color=BLACK, angles="xy", scale_units="xy", scale=0.7,
         width=0.012, headwidth=3.2, headlength=3.5, headaxislength=3.0)
a.set_xlim(-0.5, n - 0.5); a.set_ylim(-0.5, n - 0.5)
lm = np.log10(2.0 + E["matter"])
thumb(3, lm, np.log10(1.0), np.percentile(lm, 99.7))
lg = np.log10(0.05 + E["galaxy"])
thumb(4, lg, np.percentile(lg, 2), np.percentile(lg, 99.7))

syms = [r"$\epsilon$", r"$\delta_L$", r"$\Psi^{(1)},\,\Psi^{(2)}$", r"$\delta_m$", r"$\delta_g$"]
ops = ["IC", "2LPT", "BullFrog", "HEFT"]
for k in range(5):
    xc = X0 + k * (S_ + GAP) + S_ / 2
    label(ax, xc, Y0 + S_ + 0.12, syms[k], size=14, va="bottom")
for k in range(4):
    xa = X0 + k * (S_ + GAP) + S_
    arrow(ax, (xa + 0.06, Y0 + S_ / 2), (xa + GAP - 0.06, Y0 + S_ / 2), lw=1.4, ms=11)
    label(ax, xa + GAP / 2, Y0 + S_ / 2 + 0.10, ops[k], size=9, va="bottom", color=DARK_GREY)
# the gradient: back along the whole chain
yb = Y0 - 0.22
xl_, xr_ = X0 + S_ / 2, X0 + 4 * (S_ + GAP) + S_ / 2
ax.plot([xr_, xr_], [Y0 - 0.04, yb], color=GREY, lw=1.3, ls="--")
arrow(ax, (xr_, yb), (xl_, yb), color=GREY, lw=1.3, ls="--", ms=11)
ax.plot([xl_, xl_], [yb, Y0 - 0.04], color=GREY, lw=1.3, ls="--")
label(ax, (xl_ + xr_) / 2, yb - 0.08, r"$\partial \ln \mathcal{L} / \partial \epsilon$", size=12, va="top", color=DARK_GREY)
save(fig, ax, "diag1_pipeline")
plt.show()
