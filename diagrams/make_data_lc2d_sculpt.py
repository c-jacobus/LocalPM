"""Data for the displacement-cone light-cone figure from SCULPTED initial conditions: a 2-D gravity toy, not the cosmological run.

    python diagrams/make_data_lc2d_sculpt.py            (numpy, ~1-2 min: searches the design below, writes the best)

An ILLUSTRATION built to show, without cropping, what the cosmological patches showed only partly: a small cluster that collapses and
curls up-left of a central particle whose N-body path bends away from its Zel'dovich (1LPT) line, non-linear bends elsewhere too,
every world line inside the frame. Not a calibrated cosmological field (no sigma_8 / skewness check applies); the figure says so.

  * 2-D periodic box L = 32 h^-1 Mpc, 32 x 32 particles (1 h^-1 Mpc spacing), CIC on a 64^2 mesh, FFT Poisson: A = -grad phi,
    lap phi = delta -- the normalisation for which linear theory gives A = D psi, so small displacements follow x = q + D psi exactly
    (the 1LPT line) and every departure is the dynamics';
  * the LINEAR DENSITY delta_L = a Gaussian random field with the CAMB cb spectrum's shape (diffpm table, k in h / Mpc, smoothed at
    the 1 h^-1 Mpc particle spacing, waves longer than 16 h^-1 Mpc removed -- they only shear the whole patch; mean removed) --
    realistic small-scale structure that bends world lines everywhere -- plus a
    sculpted compact overdense blob up-left of the origin (the cluster; width 1 - 1.5 h^-1 Mpc at a fixed mass, so the knot stays small) and a tilted filament beside it (anisotropic infall: the
    knot curls) and, for the central particle, its OWN thin filament (an elongated ridge 2 - 3 h^-1 Mpc to its screen-right, running
    along the line of sight) that it falls onto sideways -- its 1LPT line streams through, its N-body path is held: a bend across the
    screen, unrelated to the cluster (from the background alone it stayed <= 0.4 h^-1 Mpc as seen); psi = -grad Phi, lap Phi =
    delta_L, i.e. the force's own Poisson. (A Gaussian POTENTIAL was tried first: its
    density is compensated -- zero net mass -- so particles outside it never departed from their 1LPT lines by more than 0.2.)
  * 1LPT start at a = 0.1 (psi_2 = 0: the 2LPT line is the 1LPT line here), then the 8 BullFrog steps of the cosmological figure
    (diffpm.bullfrog coefficients, same nodes) with the 2-D force.
Shown: a 7 x 7 subset at 2 h^-1 Mpc spacing about the origin particle (49 world lines). The search (GRF seed x amplitude x cluster
strength / position) keeps designs where (i) the cluster forms: a knot of 6 - 16 shown particles left of the centre (screen-left of
the figure's view) collapsed below an in-plane Jacobian J = 0.3 and ending within 2 h^-1 Mpc of the knot's median position (other
collapsed particles on the left are thin filaments of the background), and NO CLUMP forms right of the centre -- collapsed particles there are allowed
only in thin filaments (a clump = >= 5 collapsed within 1.5 h^-1 Mpc of a particle in a ROUND group, minor / major axis >= 0.35;
proximity alone also flags a filament, whose particles settle onto a line); with no collapse at all on the right its bends stayed
at ~0.2 h^-1 Mpc (a 3.5 h^-1 Mpc Lagrangian radius about the blob also failed: the massive cluster accretes from beyond it); (ii) the
central particle goes ITS OWN WAY, unrelated to the cluster: it ends >= 3 h^-1 Mpc from the knot, and its own non-linear bend is
its non-linear correction |N-body - 1LPT| at a = 1, AS SEEN in the figure's view (the along-the-line-of-sight part
foreshortened by sin 22 deg; a correction pointing at the viewer hides the arrow), >= 0.75 h^-1 Mpc while it keeps J > 0
(with every other rule met the largest seen was 0.8: the cluster sits screen-left and its pull on the infalling centre is mostly
carried by 1LPT, so the non-linear part comes out across the infall -- along the line of sight here); (iii) a compact frame: every
drawn point within 9.5 h^-1 Mpc, inside the figure's +-10 ticks (not shell-crossed) and ends
>= 1 h^-1 Mpc from the knot; and scores
  (central correction as seen)^2 x (1 + 3 x median correction of the shown particles right of the centre) x min(1, cluster swing / 90 deg)
  x min(1, 14 / cluster size) x (8 / drawn extent)   (the cone no wider than the paths).
Then a final DISPERSAL stage (see the code): the central particle's filament shortened and weakened and a small void put behind
its trajectory, so the neighbours it had gathered diverge. Writes diagrams/data/lc3d_sculpt.npz (layout of lc3d_pick.npz, plus
EXAG = 1 and the design).
"""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diffpm import bullfrog as bf
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
S = bf.schedule(cosmo, 0.1, 1.0, 8)
Dn = np.asarray(S["all_D"])
L, NP, NM = 32.0, 32, 64
dq, dm = L / NP, L / NM
step = NM // NP
mg = (np.arange(NM) - NM // 2) * dm
MX, MY = np.meshgrid(mg, mg, indexing="ij")
Q = np.stack([MX[::step, ::step].ravel(), MY[::step, ::step].ravel()])   # origin particle at (0, 0)
kx = 2 * np.pi * np.fft.fftfreq(NM, d=dm)
KX, KY = np.meshgrid(kx, kx, indexing="ij")
K2 = KX ** 2 + KY ** 2
K2[0, 0] = 1.0
pk = PowerSpectrum.load(str(HERE.parent / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
PKSHAPE = np.sqrt(pk(np.sqrt(K2)) * np.exp(-K2 * dq ** 2))             # CAMB shape, smoothed at the particle spacing
PKSHAPE[0, 0] = 0.0
PKSHAPE[np.sqrt(K2) < 2 * np.pi / 16.0] = 0.0                    # no waves longer than half the box: they only shear the whole patch
IDX = [(i, j) for i in range(NP // 2 - 6, NP // 2 + 7, 2) for j in range(NP // 2 - 6, NP // 2 + 7, 2)]
KS = np.array([i * NP + j for i, j in IDX])
O = int(np.nonzero(KS == (NP // 2) * NP + NP // 2)[0][0])
az = np.deg2rad(-122.0)
RIGHT = np.array([-np.sin(az), np.cos(az)])                          # screen-right in (x, y) for the figure's view
DEPTH = np.array([np.cos(az), np.sin(az)])                           # toward the viewer in (x, y); shows foreshortened by sin(elev)
SIN_EL = np.sin(np.deg2rad(22.0))


def blobs(design):
    d = np.zeros((NM, NM))
    for amp, cx, cy, sa, sb, th in design:
        c, s_ = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
        for ox in (-L, 0, L):
            for oy in (-L, 0, L):
                u = (MX - cx - ox) * c + (MY - cy - oy) * s_
                v = -(MX - cx - ox) * s_ + (MY - cy - oy) * c
                d += amp * np.exp(-0.5 * (u ** 2 / sa ** 2 + v ** 2 / sb ** 2))
    return d


def grf(seed):
    g = np.real(np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).standard_normal((NM, NM))) * PKSHAPE))
    return (g - g.mean()) / g.std()


def cic(x):
    g = ((x + L / 2) % L) / dm
    i0 = np.floor(g).astype(int)
    f = g - i0
    rho = np.zeros((NM, NM))
    for ox in (0, 1):
        for oy in (0, 1):
            w = (f[0] if ox else 1 - f[0]) * (f[1] if oy else 1 - f[1])
            np.add.at(rho, ((i0[0] + ox) % NM, (i0[1] + oy) % NM), w)
    return rho


def accel(x):
    delta = cic(x) / (NP * NP / NM ** 2) - 1.0
    ph = np.fft.fft2(delta) / (-K2)
    ph[0, 0] = 0.0
    F = [np.real(np.fft.ifft2(-1j * K * ph)) for K in (KX, KY)]
    g = ((x + L / 2) % L) / dm
    i0 = np.floor(g).astype(int)
    f = g - i0
    out = np.zeros_like(x)
    for ox in (0, 1):
        for oy in (0, 1):
            w = (f[0] if ox else 1 - f[0]) * (f[1] if oy else 1 - f[1])
            for a in range(2):
                out[a] += w * F[a][(i0[0] + ox) % NM, (i0[1] + oy) % NM]
    return out


def run(dL):
    dL = dL - dL.mean()
    Phik = np.fft.fft2(np.fft.ifftshift(dL)) / (-K2)
    Phik[0, 0] = 0.0
    psig = [np.fft.fftshift(np.real(np.fft.ifft2(-1j * K * Phik))) for K in (KX, KY)]
    PSI = np.stack([psig[a][::step, ::step].ravel() for a in range(2)])
    x, p = Q + Dn[0] * PSI, PSI.copy()
    traj = [x.copy()]
    for n in range(len(Dn) - 1):
        h = Dn[n + 1] - Dn[n]
        x = x + 0.5 * h * p
        p = S["alpha"][n] * p + S["beta"][n] * accel(x)
        x = x + 0.5 * h * p
        traj.append(x.copy())
    return PSI, np.array(traj)


def measure(PSI, traj, cl_centre):
    xf = traj[-1].reshape(2, NP, NP)
    Jf = np.gradient(xf[0], dq, axis=0) * np.gradient(xf[1], dq, axis=1) - np.gradient(xf[0], dq, axis=1) * np.gradient(xf[1], dq, axis=0)
    Jk = Jf.ravel()[KS]
    q_s, psi_s, tr_s = Q[:, KS], PSI[:, KS], traj[:, :, KS]
    vr = psi_s - psi_s.mean(1, keepdims=True)
    rel = tr_s - tr_s.mean(2, keepdims=True)
    zan = q_s[None] + Dn[:, None, None] * vr[None]
    nlv = np.hypot(*(rel[-1] - zan[-1]))
    side = RIGHT @ q_s                                               # screen-right coordinate of each shown particle's start
    lc = (Jk < 0.3) & (side < 0)                                      # collapsed on the left (the knot plus any thin filaments)
    if lc.any():                                                     # the cluster = the knot: those ending within 2 of its median
        cen = np.median(rel[-1][:, lc], axis=1)
        cl = lc & (np.hypot(*(rel[-1] - cen[:, None])) < 2.0)
    else:
        cl = lc
    rc_ = (Jk < 0.3) & (side > 0)                                     # collapsed on the right: allowed in thin filaments, not a clump
    pr = rel[-1][:, rc_]
    dd = np.hypot(pr[0][:, None] - pr[0][None], pr[1][:, None] - pr[1][None])
    other = np.zeros(int(rc_.sum()), bool)                           # a CLUMP: >= 5 collapsed within 1.5 of a particle, and ROUND
    for i_ in range(pr.shape[1]):                                     # (minor / major axis >= 0.35) -- a thin filament is allowed
        nb_ = pr[:, dd[i_] < 1.5]
        if nb_.shape[1] >= 5:
            ev = np.linalg.eigvalsh(np.cov(nb_))
            other[i_] = np.sqrt(max(ev[0], 0) / max(ev[1], 1e-12)) >= 0.35
    if cl.sum() >= 2:
        rc = rel[:, :, cl] - rel[:, :, cl].mean(2, keepdims=True)
        sw = float(np.median(np.degrees(np.abs(np.unwrap(np.arctan2(rc[:, 1], rc[:, 0]), axis=0)[-1] - np.arctan2(rc[0, 1], rc[0, 0])))))
    else:
        sw = 0.0
    right = (RIGHT @ q_s) > 1.0
    ext = float(max(np.abs(zan).max(), np.abs(rel).max()))
    dc_ = rel[-1][:, O] - zan[-1][:, O]
    nl_scr = float(np.hypot(RIGHT @ dc_, SIN_EL * (DEPTH @ dc_)))       # the correction as it looks on screen in this view
    return dict(Jk=Jk, q=q_s, psi=psi_s, tr=tr_s, nl_c=float(nlv[O]), nl_scr=nl_scr, J_c=float(Jk[O]), ncl=int(cl.sum()), nother=int(other.sum()),
                swing=sw, crossed=float((Jk[cl] < 0).mean()) if cl.any() else 0.0, nl_right=float(np.median(nlv[right])),
                nl_right_max=float(nlv[right].max()), ext=ext, vmax=float(np.hypot(*vr).max()),
                d_c=float(np.hypot(*(rel[-1][:, O] - rel[-1][:, cl].mean(1)))) if cl.any() else float("nan"))


best, n_ok = None, 0
RIDGE_ANG = float(np.degrees(np.arctan2(DEPTH[1], DEPTH[0])))      # the central particle's own filament runs along the line of sight
for seed, rms, amp, sg, (cx, cy), (ra, rd) in itertools.product(range(24), (0.6, 0.9, 1.2), (5.0, 7.0), (1.2, 1.5),
                                                                ((-4.6, 3.3), (-5.0, 3.6), (-5.4, 3.4)),
                                                                ((2.0, 2.0), (3.0, 2.0), (3.0, 2.8), (4.5, 2.4), (6.0, 2.8))):
    design = [[amp * (1.5 / sg) ** 2, cx, cy, sg, sg, 0.0], [0.18 * amp, cx + 0.8, cy + 1.6, 2.6, 0.8, 35.0],   # same blob mass at width sg
              [ra, rd * RIGHT[0], rd * RIGHT[1], 4.0, 0.7, RIDGE_ANG]]                                     # the centre's own filament
    PSI, traj = run(blobs(design) + rms * grf(seed))
    m = measure(PSI, traj, (cx, cy))
    if (not 6 <= m["ncl"] <= 16 or m["nother"] > 0 or m["nl_scr"] < 0.75 or m["ext"] > 9.5 or m["d_c"] < 3.0
            or m["vmax"] > m["ext"]):                       # small cluster; the cone no wider than the drawn paths
        continue
    n_ok += 1
    sc = m["nl_scr"] ** 2 * (1 + 3 * m["nl_right"]) * min(1.0, m["swing"] / 90.0) * min(1.0, 14 / max(m["ncl"], 1)) * (8.0 / m["ext"])
    if best is None or sc > best[0]:
        best = (sc, seed, rms, design, m)
assert best is not None, "no design met the rules"
sc, seed, rms, design, m = best
# ---- final stage (chosen by eye from three variants): DISPERSE the neighbours that the central particle's filament gathered
# around its tip (13 within 1.5 h^-1 Mpc) -- a shorter, weaker filament (strength 3, width 0.5, 1.4 h^-1 Mpc to the screen-right,
# 1.5 long) and a small void behind the trajectory (-0.75, 1.5 h^-1 Mpc back, rotated -30 deg, width 2): the neighbours diverge
# (6 left near the tip), the central bend drops to ~0.7 h^-1 Mpc as seen, the frame stays compact (+-7.1); everything else unchanged
c_, s_ = np.cos(np.deg2rad(-30.0)), np.sin(np.deg2rad(-30.0))
back = np.array([c_ * -DEPTH[0] - s_ * -DEPTH[1], s_ * -DEPTH[0] + c_ * -DEPTH[1]]) * 1.5
design = [design[0], design[1], [3.0, 1.4 * RIGHT[0], 1.4 * RIGHT[1], 1.5, 0.5, design[2][5]], [-0.75, back[0], back[1], 2.0, 2.0, 0.0]]
m = measure(*run(blobs(design) + rms * grf(seed)), design[0][1:3])
rel_ = m["tr"] - m["tr"].mean(2, keepdims=True)
print(f"[sculpt] after dispersal: {int((np.hypot(*(rel_[-1] - rel_[-1][:, [O]])) < 1.5).sum() - 1)} shown particles within 1.5 h^-1 Mpc "
      f"of the central tip")
print(f"[sculpt] {n_ok} designs met the rules; best: GRF seed {seed}, rms {rms}; cluster blob {design[0]}")
print(f"[sculpt] central particle: non-linear correction at a = 1 {m['nl_c']:.2f} h^-1 Mpc ({m['nl_scr']:.2f} as seen in the figure's view), final J {m['J_c']:.2f}, "
      f"{m['d_c']:.2f} h^-1 Mpc from the knot")
print(f"[sculpt] cluster: {m['ncl']} shown particles (J < 0.3), median swing {m['swing']:.0f} deg, shell-crossed {m['crossed']:.0%}; "
      f"collapsed elsewhere: {m['nother']}")
print(f"[sculpt] right of the centre: median non-linear correction {m['nl_right']:.2f}, max {m['nl_right_max']:.2f} h^-1 Mpc")
print(f"[sculpt] drawn extent {m['ext']:.2f}; cone radius {m['vmax']:.2f} h^-1 Mpc")
T = np.load("/pscratch/sd/c/cjacobus/hyppm_runs/diagrams/toy_pm.npz")
np.savez_compressed(HERE / "data" / "lc3d_sculpt.npz", D=Dn, a=np.asarray(S["all_a"]), D_t=T["D_t"], D2_t=T["D2_t"],
                    q=m["q"], p1=m["psi"], p2=np.zeros_like(m["psi"]), traj=m["tr"], origin=O, R=m["vmax"], Rbox=m["ext"], J=m["Jk"],
                    EXAG=1.0, sculpt=np.array(design), grf_seed=seed, grf_rms=rms)
print("[sculpt] saved diagrams/data/lc3d_sculpt.npz")
