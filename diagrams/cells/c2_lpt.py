# =============================================================================
# Figure 2: where LPT carries the model.
#
#   (a) Particle paths along one Lagrangian column falling into a halo, against the growth factor D (top axis a):
#       2LPT (black) carries every particle from the lattice to a = 0.1 in ONE evaluation; from there 8 BullFrog steps
#       uniform in D (red, nodes marked; grey verticals) follow the N-body path, while 2LPT continued alone (grey dashed)
#       overshoots through shell crossing.
#   (b) The same halo region at a = 1 in a 4 h^-1 Mpc slab: 2LPT (top, grey) and BullFrog (bottom, red).
#   (c) Cross-correlation of the 2LPT and N-body densities at a = 1, r(k). LPT is used beyond the tile only through the
#       ghost shell and B_k's far field, i.e. at k below the force split 1 / s (shaded, s = 1.8 x 4 dx = 14 h^-1 Mpc),
#       where r stays near 1.
# Data: diagrams/data/lpt_fig.npz (make_data_lpt.py, from the illustration PM of make_data_toy.py at the production spacing
# and schedule).
# =============================================================================
LP = np.load(DATA / "lpt_fig.npz")
Dn, Dt, D2t = LP["D"], LP["D_t"], LP["D2_t"]
BFj = json.loads((DATA / "bullfrog.json").read_text())
aF, DF = np.array(BFj["D_of_a_fine"]["a"]), np.array(BFj["D_of_a_fine"]["D"])

fig, ax = canvas(TWO, 2.75)
A = inset(fig, 0.55, 0.45, 2.45, 1.95)
D0 = Dn[0]
for d in Dn:
    A.axvline(d, color=LIGHT_GREY, lw=0.7, zorder=0)
for i in range(len(LP["col_q"])):
    y = LP["col_q"][i] + Dt * LP["col_p1"][i] + D2t * LP["col_p2"][i]
    pre = Dt <= D0 + 1e-9
    A.plot(Dt[pre], y[pre], color=BLACK, lw=1.1, zorder=3)
    A.plot(Dt[~pre], y[~pre], color=GREY, lw=0.9, ls="--", zorder=2)
    A.plot(Dn, LP["col_traj"][:, i], color=RED, lw=1.2, zorder=4)
    A.plot(Dn, LP["col_traj"][:, i], "o", ms=2.4, color=RED, zorder=5)
A.set_xlim(0, 1.0)
A.set_xlabel(r"$D$")
A.set_ylabel(r"$x\;[h^{-1}\mathrm{Mpc}]$")
A.minorticks_on()
top = A.secondary_xaxis("top", functions=(lambda d: np.interp(d, DF, aF), lambda a: np.interp(a, aF, DF)))
top.set_xticks([0.1, 0.2, 0.3, 0.5, 1.0]); top.set_xticklabels(["0.1", "0.2", "0.3", "0.5", "1"])
top.tick_params(direction="in", labelsize=10)
top.set_xlabel(r"$a$", fontsize=13, labelpad=3)
A.tick_params(axis="x", top=False)
_lo, _hi = A.get_ylim()
A.set_ylim(_lo, _hi + 0.16 * (_hi - _lo))           # head-room for the panel letter
A.text(0.04, 0.96, "(a)", transform=A.transAxes, fontsize=12, va="top")

# ---- (b) the halo region at a = 1: 2LPT vs BullFrog
half = float(LP["half"])
for k, (d, col, y0) in enumerate(((LP["zoom_lpt"], GREY, 1.4), (LP["zoom_nbody"], RED, 0.45))):
    B_ = inset(fig, 3.35, y0, 0.92, 0.92)
    B_.scatter(d[0], d[1], s=0.35, c=[col], lw=0, rasterized=True)
    B_.set_xlim(-half, half); B_.set_ylim(-half, half); B_.set_aspect("equal")
    B_.set_xticks([]); B_.set_yticks([])
    for sp in B_.spines.values():
        sp.set_linewidth(0.8)
    if k == 0:
        B_.text(0.0, 1.06, "(b)", transform=B_.transAxes, fontsize=12, va="bottom")
# scale bar under the bottom square: 10 h^-1 Mpc
ax.plot([3.35 + 0.92 - 0.23, 3.35 + 0.92], [0.33, 0.33], color=BLACK, lw=1.4)
label(ax, 3.35 + 0.92 - 0.115, 0.22, r"$10\,h^{-1}\mathrm{Mpc}$", size=9, va="top")

# ---- (c) r(k) of 2LPT x N-body
kc, r = LP["k"], LP["r"]
Cc = inset(fig, 5.0, 0.45, 1.85, 1.95)
s_split = float(LP["s_split"])
Cc.axvspan(kc[0] * 0.9, 1.0 / s_split, color=PALE_RED, lw=0, zorder=0)
Cc.axvline(1.0 / s_split, color=GREY, lw=1.0, ls="--", zorder=1)
Cc.plot(kc, r, color=BLACK, lw=1.8, zorder=3)
Cc.set_xscale("log")
Cc.set_xlim(kc[0] * 0.9, kc[-1] * 1.05)
Cc.set_ylim(0.0, 1.05)
Cc.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
Cc.set_ylabel(r"$r(k)$")
Cc.text(0.95, 0.95, "(c)", transform=Cc.transAxes, fontsize=12, ha="right", va="top")
print(f"r(k) at the split scale k = {1 / s_split:.3f}: {np.interp(1 / s_split, kc, r):.4f}")
save(fig, ax, "diag2_lpt")
plt.show()
