# =============================================================================
# Figure 3: how a BullFrog step works.
#
#   (a) One particle in phase space (x, pi = dx/dD) over two steps from a = 0.1 to 1: its exact 2LPT path (black),
#       BullFrog's drift-kick-drift (red; filled = step nodes, open = the mid-step kick) and the plain leapfrog in D
#       (grey dashed) built on the same equation of motion pi' = -(g / D)(pi - A / D). The force is the particle's own
#       2LPT acceleration at its drifted position, A = D psi1 + (E - D^2) psi2 -- the field BullFrog is built to be
#       exact on: its kick returns the 2LPT momentum at every node; leapfrog's does not.
#   (b, c) The kick coefficients of the production schedule (8 steps uniform in D from a = 0.1):
#       pi_{n+1} = alpha_n pi_n + beta_n A(x_{n+1/2}); both schemes satisfy alpha + beta D_{n+1/2} = 1 (exact for
#       the Zel'dovich growing mode); BullFrog's beta also absorbs the 2LPT term.
# Data: diagrams/data/bullfrog.json (make_data_toy.py, diffpm.bullfrog.schedule + diffpm.cosmology).
# =============================================================================
BF = json.loads((DATA / "bullfrog.json").read_text())
dm = BF["demo"]

fig, ax = canvas(TWO, 2.75)
A = inset(fig, 0.55, 0.45, 2.75, 2.15)
xb = np.array(dm["bullfrog"])
xf = np.array(dm["leapfrog"])
A.plot(dm["x"], dm["p"], color=BLACK, lw=1.6, zorder=3)
A.plot(xf[:, 1], xf[:, 2], color=GREY, lw=1.4, ls="--", zorder=2)
A.plot(xb[:, 1], xb[:, 2], color=RED, lw=1.8, zorder=4)
nodes, mids = xb[0::3], xb[1::3]
A.plot(nodes[:, 1], nodes[:, 2], "o", ms=6.5, color=RED, mec=RED, zorder=6)
A.plot(mids[:, 1], mids[:, 2], "o", ms=5.5, mfc="white", mec=RED, mew=1.4, zorder=6)
A.plot(xf[3::3, 1], xf[3::3, 2], "o", ms=5.5, mfc="white", mec=GREY, mew=1.3, zorder=5)
# kick / drift glyphs on the first BullFrog step
A.annotate("", xy=(xb[2, 1], xb[2, 2]), xytext=(xb[1, 1], xb[1, 2]),
           arrowprops=dict(arrowstyle="-|>", color=RED, lw=0, mutation_scale=12, shrinkA=6, shrinkB=4))
A.set_xlabel(r"$x\;[h^{-1}\mathrm{Mpc}]$")
A.set_ylabel(r"$\pi = \mathrm{d}x/\mathrm{d}D$")
A.minorticks_on()
# inline labels
A.text(dm["x"][-1] + 0.15, dm["p"][-1] + 0.45, "2LPT", fontsize=11, ha="left", va="bottom")
A.text(xf[-1, 1] + 0.32, xf[-1, 2], "leapfrog", fontsize=11, color=DARK_GREY, ha="left", va="center")
A.text(xb[4, 1] + 0.05, xb[4, 2] + 0.25, "BullFrog", fontsize=11, color=RED, ha="left", va="bottom")
A.set_xlim(min(dm["x"]) - 0.35, max(dm["x"]) + 1.75)
A.text(0.05, 0.05, "(a)", transform=A.transAxes, fontsize=12, va="bottom")

# (b, c) coefficients against the mid-step growth factor, with a on the top axis
Dn = np.array(BF["D"])
Dm_ = 0.5 * (Dn[1:] + Dn[:-1])
aF, DF = np.array(BF["D_of_a_fine"]["a"]), np.array(BF["D_of_a_fine"]["D"])
for i, (key, lab, y0) in enumerate((("alpha", r"$\alpha_n$", 1.55), ("beta", r"$\beta_n$", 0.45))):
    P = inset(fig, 4.15, y0, 2.6, 1.0)
    P.plot(Dm_, BF[key + "_lf"], color=GREY, ls="--", lw=1.3, marker="o", ms=4.5, mfc="white", mec=GREY, mew=1.1)
    P.plot(Dm_, BF[key], color=RED, lw=1.6, marker="o", ms=4.5)
    P.set_ylabel(lab)
    P.set_xlim(0.08, 1.0)
    for d in Dn:
        P.axvline(d, color=LIGHT_GREY, lw=0.7, zorder=0)
    if key == "beta":
        P.set_yscale("log")
        P.set_yticks([0.2, 0.5, 1, 2])
        P.set_yticklabels(["0.2", "0.5", "1", "2"])
        P.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        P.set_xlabel(r"$D$")
    else:
        P.set_xticklabels([])
        top = P.secondary_xaxis("top", functions=(lambda d: np.interp(d, DF, aF), lambda a: np.interp(a, aF, DF)))
        top.set_xticks([0.1, 0.2, 0.3, 0.5, 1.0])
        top.set_xticklabels(["0.1", "0.2", "0.3", "0.5", "1"])
        top.tick_params(direction="in", labelsize=10)
        top.set_xlabel(r"$a$", fontsize=13, labelpad=3)
        P.tick_params(axis="x", top=False)
    P.minorticks_on()
    if key == "alpha":
        P.text(0.97, 0.10, "(b)", transform=P.transAxes, fontsize=12, ha="right", va="bottom")
    else:
        P.text(0.97, 0.88, "(c)", transform=P.transAxes, fontsize=12, ha="right", va="top")
    PANELS = [P] if key == "alpha" else PANELS + [P]
fig.align_ylabels(PANELS)
save(fig, ax, "diag3_bullfrog")
plt.show()
