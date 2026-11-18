# =============================================================================
# Figure 4: the open tile and its LPT boundary.
#
#   (a) A 4 h^-1 Mpc slab through one tile at z = 0. Particles are coloured by their LAGRANGIAN cell: core C (deep red) and
#       evolved buffer B (light red) carry BullFrog positions; the ghost shell G (grey) rides its 2LPT trajectory and is
#       deposited but never kicked; everything outside (pale grey) reaches the tile only through B_k. Cell counts are the
#       production ones in proportion (C : B : G = 40 : 16 : 16 at dx = 1.95 h^-1 Mpc). Illustration PM (make_data_toy.py).
#   (b) Short-range force error at the core particles against depth from the core face, B = 24 (measured, production kernel,
#       512^3 / 1 Gpc/h, results/lptbc_open_tile_test.json): periodic local box (grey dashed), open mesh without inflow
#       (grey), open + 2LPT ghost shell G = 8 (light red) and G = 16 (red). The flat ~3e-6 floor is the test's float32 floor.
#   (c) The potential along a line through the tile: phi = G (*) rho_W (grey dashed: the tile's own mass, open) + B_k
#       (light red: far field of the 2LPT mass, minus the tile's own 2LPT far field). Their sum (red dashed) follows the
#       full N-body potential (black) inside the core; core force error 1e-3 vs 2e-1 without B_k (make_data_bc.py; gauge:
#       each curve's core mean removed).
# =============================================================================
BC = np.load(DATA / "bc_tile.npz")
dxb, Nb, Cb, Bb, Gb, c0 = (float(BC["dx"]), int(BC["N"]), int(BC["C"]), int(BC["B"]), int(BC["G"]), int(BC["c0"]))
L = Nb * dxb

fig, ax = canvas(TWO, 2.55)
H = 2.25
# ---- (a) the tile
A = inset(fig, 0.0, 0.15, H, H)
A.set_xlim(0, L); A.set_ylim(0, L); A.set_aspect("equal"); A.axis("off")
role = BC["slab_role"]
for r, col, s in ((3, LIGHT_GREY, 0.35), (2, GREY, 0.45), (1, LIGHT_RED, 0.55), (0, DARK_RED, 0.55)):
    m = role == r
    A.scatter(BC["slab_x"][m], BC["slab_y"][m], s=s, c=[col], lw=0, rasterized=True, zorder=2)
for lo, n, col, ls in ((c0, Cb, BLACK, "-"), (c0 - Bb, Cb + 2 * Bb, BLACK, "--"), (c0 - Bb - Gb, Cb + 2 * Bb + 2 * Gb, DARK_GREY, "--")):
    A.add_patch(patches.Rectangle((lo * dxb, lo * dxb), n * dxb, n * dxb, fill=False, ec=col, lw=1.2, ls=ls, zorder=4))
# band letters along the top edge, centred in each band
ytop = (c0 + Cb + Bb + Gb) * dxb + 3.0
for xm, s in (((c0 + Cb / 2) * dxb, "$C$"), ((c0 + Cb + Bb / 2) * dxb, "$B$"), ((c0 + Cb + Bb + Gb / 2) * dxb, "$G$")):
    A.text(xm, ytop, s, fontsize=12, ha="center", va="bottom", zorder=5,
           bbox=dict(fc="white", ec="none", pad=0.6))
A.text(0.0, 1.0, "(a)", transform=A.transAxes, fontsize=12, va="top")

# ---- (b) force error vs depth
REC = json.loads((REPO / "results" / "lptbc_open_tile_test.json").read_text())
P = inset(fig, H + 0.75, 0.55, 1.75, 1.75)
edges = np.array([0, 4, 8, 16, 32, 64])
mid = np.sqrt(np.maximum(edges[:-1], 1) * edges[1:])
mid[0] = 2.0
styles = {("periodic", 0): dict(color=GREY, ls="--"), ("open0", 0): dict(color=GREY, ls="-"),
          ("openLPT", 8): dict(color=LIGHT_RED, ls="-"), ("openLPT", 16): dict(color=RED, ls="-")}
for r in REC["rows"]:
    k = (r["variant"], r["G"])
    if r["B"] != 24 or k not in styles:
        continue
    y = [s["rms_rel"] for s in r["shells"]][:5]
    P.plot(mid, y, lw=1.6, marker="o", ms=3.8, **styles[k])
P.set_xscale("log"); P.set_yscale("log")
P.set_xlim(1.5, 60); P.set_ylim(1e-6, 1e-2)
P.set_xticks([2, 5, 10, 20, 50]); P.set_xticklabels(["2", "5", "10", "20", "50"])
P.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
P.set_xlabel(r"depth $[\Delta x]$")
P.set_ylabel(r"$|\delta F| / F$")
P.text(0.96, 0.95, "(b)", transform=P.transAxes, fontsize=12, ha="right", va="top")
P.text(2.0, 2.3e-6, "$G=16$", color=RED, fontsize=10, ha="left", va="center")
P.text(3.2, 4.5e-4, "$G=8$", color=MID_RED, fontsize=10, ha="left", va="center")
P.text(2.0, 1.1e-3, "$G=0$", color=DARK_GREY, fontsize=10, ha="left", va="center")

# ---- (c) potential decomposition along a line
Q = inset(fig, H + 3.0, 0.55, 1.75, 1.75)
x = BC["prof_x"]
core_m = (x > c0 * dxb) & (x < (c0 + Cb) * dxb)
g = lambda f: (f - f[core_m].mean()) / np.std(BC["prof_true"][core_m])
for lo, n in ((c0, Cb), (c0 - Bb, Cb + 2 * Bb), (c0 - Bb - Gb, Cb + 2 * (Bb + Gb))):
    for e in (lo, lo + n):
        Q.axvline(e * dxb, color=LIGHT_GREY, lw=0.8, zorder=0)
Q.axvspan(c0 * dxb, (c0 + Cb) * dxb, color="#f2f2f2", lw=0, zorder=0)
Q.plot(x, g(BC["prof_own"]), color=GREY, ls="--", lw=1.4)
Q.plot(x, g(BC["prof_Bk"]), color=LIGHT_RED, lw=1.6)
Q.plot(x, g(BC["prof_true"]), color=BLACK, lw=1.8)
Q.plot(x, g(BC["prof_tot"]), color=RED, ls="--", lw=1.6)
Q.set_xlim((c0 - Bb - Gb - 4) * dxb, (c0 + Cb + Bb + Gb + 4) * dxb)
Q.set_xticks([])
Q.set_yticks([])
Q.set_xlabel(r"$x$")
Q.set_ylabel(r"$\phi$")
Q.text(0.04, 0.95, "(c)", transform=Q.transAxes, fontsize=12, ha="left", va="top")
save(fig, ax, "diag4_boundary")
plt.show()
