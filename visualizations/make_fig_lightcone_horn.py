# =============================================================================
# The expanding light cone: a cylinder of comoving radius R_CYL = 1 h^-1 Gpc along a line of sight from the observer, drawn with left to
# right = COSMIC TIME (linear in t) and each cross-section shrunk by the scale factor a(t) of its time (user, 2026-11-25: "a R = 1 cylinder
# with the right-end shown at a = 1 and the rest compressed to a cone by scale factor"; "extend the horn back to a = 0.1, orthonormal
# projection with the horn's centerline exactly horizontal"). The right end is the observer ("now", radius 1); the left end is the axis
# distance chi(a = 0.1) = 6318 h^-1 Mpc, where the N-body starts from 2LPT (radius 0.1).
#
# Geometry in the data: the axis is the root box's BODY DIAGONAL e = (1, 1, 1) / sqrt(3) -- a 1 h^-1 Gpc cylinder stays inside the 10 h^-1 Gpc
# root box out to 7.2 h^-1 Gpc along it (along a box axis only to 4 h^-1 Gpc). The cross-section at axis distance d is drawn at the time
# t(chi = d); its surface carries the light-cone matter at d e + R_CYL (cos phi e1 + sin phi e2), whose own light-travel distance is
# sqrt(d^2 + R_CYL^2): near the right end that is the light cone at z ~ 0 .. 0.35, not a z = 0 snapshot. The right cap is the disk through
# the observer perpendicular to e (r <= R_CYL), the mean over a 7.8 h^-1 Mpc slab, with the multiscale run's cluster at its centre.
#
# Data: the graded light cone run "multiscale" (investigations/onion_forward.py, slurm/onion_multiscale.sbatch): every tier's SAVED 3-D
# light-cone field (tier{i}_matter.npy; the root's 67 GB, ON_SAVE_MAXN=2560), each point from the finest tier whose square region
# (|x|, |y|, |z| <= r_science) holds it, trilinear in log density, read in x-blocks from the memory-mapped files. Samples are cached per
# tier set (BULK/horn_*.npz): re-run after more tiers finish and the finer tiers fill in (the cap's centre is the 4096 tier).
#
#     python make_fig_lightcone_horn.py      -> visualizations/lightcone_horn.pdf / .png
#
# Rendering: ORTHOGRAPHIC ray casting on the CPU (numpy); screen axes chosen so the horn's axis projects exactly horizontal (u = the axis
# component perpendicular to the view, v = w x u); the surface r = a(t(x)) by sampling along each ray + bisection, the cap by a plane
# intersection; Lambert shading of the surface, the cap unshaded.
#
# 2026-11-26 (user: "extend the horn back to t = 0, render in higher resolution, add redshift snapshot labels to the top edge"): the horn
# runs from t = 0 (radius a -> 0). Before the data's left end (the ring at chi(a = 0.1): the N-body starts there from 2LPT) the surface is
# LINEAR THEORY: the a = 0.1 ring's density contrast scaled by the growth factor D(a) / D(a_data) ~ a / a_data (matter era), i.e. the
# structure fades to uniform at t = 0 -- no new structure is invented. Each white ring (and the a = 1 rim) is labelled with its redshift
# along the horn's top edge.
# =============================================================================
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
HERE_ = Path(__file__).resolve().parent
os.chdir(HERE_)
_nb = json.load(open(HERE_ / "Visualizations.ipynb"))
exec("".join([c for c in _nb["cells"] if c["cell_type"] == "code"][0]["source"]))      # np, plt, DM_CMAP, save, bilinear, TWO, ...

from scipy.ndimage import map_coordinates
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL

# ---- knobs -------------------------------------------------------------------------------------------------------------------
ONION = Path(os.environ.get("ONION_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale"))
BULK = Path(os.environ.get("VIS_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/visualizations"))
# the root's field from a root-only re-run that evolved every tile to 6.42 h^-1 Gpc (LH_ACTIVE_R; the main run evolved to 5.1: its far
# tiles never crossed, holes on the surface beyond ~5.9 h^-1 Gpc): onion/multiscale_root64, used when present
_r64 = Path(os.environ.get("HORN_ROOT_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale_root64"))
ROOT_DIR = _r64 if (_r64 / "tier0_matter.npy").exists() else None
R_CYL = float(os.environ.get("HORN_RCYL", 500.0))       # the cylinder's comoving radius (h^-1 Mpc): 1 h^-1 Gpc wide (default since
#                                                         2026-11-25); HORN_RCYL=1000 HORN_OUT=lightcone_horn_d2gpc for the 2 h^-1 Gpc one
BLEND = float(os.environ.get("HORN_BLEND", 0.2))       # tier seams: a finer tier fades in over this fraction of its square's half-width
RING_T = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]              # white cross-section rings (Gyr), front half only
A_LEFT = float(os.environ.get("HORN_A_LEFT", 0.1))
AXIS = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
NORM = LogNorm(vmin=0.2, vmax=20.0)
TITLE = "Expanding Light Cone"
LEN_OVER_R = float(os.environ.get("HORN_LEN", 4.6))   # the horn's length / its radius at a = 1 (display units)
VIEW = np.array([0.42, -1.0, 0.40])       # direction FROM the scene TO the camera (display frame: x = the horn's axis, z = up)
NPX_W = int(os.environ.get("HORN_NPX", 8000))
SS = 2
NSAMP = int(os.environ.get("HORN_NSAMP", 1600))
DD, NPHI = 1.0, 6400                      # surface sampling: h^-1 Mpc along the axis, angles around it (finer than the boxes' 1.95: smooth at 8000 px)
NCAP = 3000                               # cap sampling: NCAP^2 over [-R, R]^2
FIG_W = TWO
OM, H = 0.3175, 0.6711

# ---- cosmology ---------------------------------------------------------------------------------------------------------------
cosmo = Cosmology(QUIJOTE_FIDUCIAL)
ag = np.geomspace(1e-4, 1.0, 8000)
_amin = max(float(cosmo.a_min), 0.01)
_c = np.asarray(cosmo.comoving_distance(np.maximum(ag, _amin)), np.float64)
# below the growth table (only for the t -> 0 tip, where the surface is linear theory): the matter-era chi(a) = chi(a_min) + 2 c / H0 /
# sqrt(Om) (a_min^1/2 - a^1/2) (d chi = c da / (a^2 H)), c / H0 = 2997.9 h^-1 Mpc
chi_g = np.where(ag >= _amin, _c, _c[0] + 2 * 2997.92458 / np.sqrt(0.3175) * (np.sqrt(_amin) - np.sqrt(ag)))   # finite at a = 0
E = np.sqrt(OM / ag ** 3 + 1 - OM)
t_g = np.concatenate([[0.0], np.cumsum(np.diff(ag) / (ag[1:] * 0.5 * (E[1:] + E[:-1])))]) + 2 / 3 / np.sqrt(OM) * ag[0] ** 1.5
t_g *= 977.79 / (100 * H)                                             # Gyr
t_of_a = lambda a: np.interp(a, ag, t_g)
# the axis ends where the surface RING is at chi(A_LEFT) (its points lie sqrt(d^2 + R^2) from the observer; beyond chi(a = 0.1) nothing has
# crossed: the N-body starts there): d_max = sqrt(chi^2 - R^2), the left end's a slightly above A_LEFT (0.102 for 0.1)
D_MAX = float(np.sqrt(np.interp(A_LEFT, ag, chi_g) ** 2 - R_CYL ** 2))
A_LEFT = float(np.interp(D_MAX, chi_g[::-1], ag[::-1]))
A_DATA, T_DATA = A_LEFT, t_of_a(A_LEFT)                               # the data's left end
t0, t1 = float(os.environ.get("HORN_T0", 0.0)), t_of_a(1.0)
LEN = LEN_OVER_R
tt = np.linspace(t0, t1, 6001)
a_t = np.interp(tt, t_g, ag)
xs = (tt - t0) / (t1 - t0) * LEN                                       # display x, linear in t
R_of_x = lambda x: np.interp(x, xs, a_t)                               # display radius = a
d_of_x = lambda x: np.minimum(np.interp(np.interp(x, xs, a_t), ag, chi_g), D_MAX)   # the axis distance (h^-1 Mpc) drawn at x (data range)
g_of_x = lambda x: np.minimum(1.0, np.interp(x, xs, a_t) / A_DATA)      # linear growth before the data's left end (1 inside the data)
print(f"[cosmo] left end a {A_LEFT:.4f} (z {1 / A_LEFT - 1:.2f}): axis distance {D_MAX:.0f} h^-1 Mpc, t {t0:.3f} Gyr; now t {t1:.3f} Gyr")

# ---- data: every saved tier, finest first per point -------------------------------------------------------------------------
rec = json.load(open(ONION / "onion_record.json"))
T = [t for t in rec["tiers"] if (ONION / f"tier{t['tier']}_matter.npy").exists()]
RS = {t["tier"]: (np.inf if t["tier"] == 0 else t["r_science"]) for t in T}
print("[tiers] saved 3-D fields:", [(t["tier"], t["n_per_gpc"], RS[t["tier"]]) for t in T], "from", ONION)


def sample_tier(t, P, block=48):
    """rho / rho_bar of ONE tier at points P (N, 3) (h^-1 Mpc from the observer), trilinear in log density, read in x-blocks"""
    src = ROOT_DIR if (t["tier"] == 0 and ROOT_DIR) else ONION
    m = np.load(src / f"tier{t['tier']}_matter.npy", mmap_mode="r")
    n, dx = m.shape[0], float(t["dx"])
    F = P / dx + n / 2 - 0.5
    ix = np.floor(F[:, 0]).astype(int)
    val = np.full(len(F), np.nan)
    for b0 in range(max(0, ix.min()), min(n - 1, ix.max()) + 1, block):
        k = np.nonzero((ix >= b0) & (ix < b0 + block))[0]
        if not len(k):
            continue
        blk = np.log(np.maximum(np.asarray(m[b0:min(n, b0 + block + 1)], np.float32), 1e-3))
        c = F[k].T.copy(); c[0] -= b0
        val[k] = np.exp(map_coordinates(blk, c, order=1, mode="nearest"))
    return val


def sample(P):
    """rho / rho_bar at points P: coarse to fine, each finer tier inside its square region, faded in (smoothstep, in log density) over the
    inner BLEND fraction of the square's half-width -- the resolution seams blend instead of stepping"""
    rmax = np.abs(P).max(1)
    out = np.log(np.maximum(sample_tier(T[0], P), 1e-3))
    for t in T[1:]:
        r_ = RS[t["tier"]]
        sel = rmax <= r_
        if not sel.any():
            continue
        v = np.log(np.maximum(sample_tier(t, P[sel]), 1e-3))
        u = np.clip((r_ - rmax[sel]) / (BLEND * r_), 0, 1)
        wgt = u * u * (3 - 2 * u)
        out[sel] = wgt * v + (1 - wgt) * out[sel]
        print(f"[sample] tier {t['tier']} ({t['n_per_gpc']} per Gpc/h): {sel.sum()} points, {np.mean(wgt < 1):.3f} of them in the blend", flush=True)
    return np.exp(out)


# the SURFACE at one resolution: the chain of 512 tier boxes along the cylinder (investigations/onion_cylinder_boxes.py), each used on its
# cube minus a 250 h^-1 Mpc apron, faded in over FADE inside that cube, overlapping boxes averaged in log density (they share their small
# scales); the cap stays the tiers' (sample()). Without the boxes: the tiers, blended at their seams.
CYL = Path(os.environ.get("HORN_CYL_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/cylinder_boxes"))
CYLINFO = json.load(open(CYL / "boxes.json")) if (CYL / "boxes.json").exists() else {}
USE_BOXES = len(CYLINFO) == 8 and all((CYL / f"box{k}_matter.npy").exists() for k in range(8))


def sample_boxes(P, fade=150.0, apron=250.0, dx0=1000.0 / 256, dx1=1000.0 / 512):
    num = onp_zeros = np.zeros(len(P)); den = np.zeros(len(P))
    for k, b in sorted(CYLINFO.items()):
        o = b["offset_root_cells"]
        lo, hi = o * dx0 - 5000.0, (o + 512) * dx0 - 5000.0           # the box in observer-relative coordinates
        dist = np.minimum(P - (lo + apron), (hi - apron) - P).min(1)    # inside the usable cube: > 0
        sel = dist > 0
        if not sel.any():
            continue
        u = np.clip(dist[sel] / fade, 0, 1); wgt = u * u * (3 - 2 * u)
        m = np.load(CYL / f"box{k}_matter.npy", mmap_mode="r")
        F = (P[sel] - lo) / dx1 - 0.5
        ix = np.floor(F[:, 0]).astype(int); val = np.full(len(F), np.nan)
        for b0 in range(max(0, ix.min()), min(m.shape[0] - 1, ix.max()) + 1, 48):
            kk = np.nonzero((ix >= b0) & (ix < b0 + 48))[0]
            if not len(kk):
                continue
            blk = np.log(np.maximum(np.asarray(m[b0:min(m.shape[0], b0 + 49)], np.float32), 1e-3))
            c = F[kk].T.copy(); c[0] -= b0
            val[kk] = map_coordinates(blk, c, order=1, mode="nearest")
        num[sel] += wgt * val; den[sel] += wgt
        print(f"[boxes] box {k}: {sel.sum()} points", flush=True)
    assert (den > 0).all(), ("the boxes do not cover the cylinder", (den == 0).mean())
    return np.exp(num / den)


e1 = np.cross(AXIS, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
e2 = np.cross(AXIS, e1)
tag = f"{ONION.name}_t{''.join(str(t['tier']) for t in T)}_R{R_CYL:.0f}_d{D_MAX:.0f}_b{BLEND:g}_{'r64' if ROOT_DIR else 'r51'}{'_cyl' if USE_BOXES else ''}_s{DD:g}x{NPHI}c{NCAP}"
cache = BULK / f"horn_{tag}.npz"
if cache.exists():
    C = np.load(cache); SURF, CAP = C["surf"], C["cap"]
else:
    dg = np.arange(0.5 * DD, D_MAX + DD, DD)
    ph = (np.arange(NPHI) + 0.5) / NPHI * 2 * np.pi
    P = (dg[:, None, None] * AXIS + R_CYL * (np.cos(ph)[None, :, None] * e1 + np.sin(ph)[None, :, None] * e2)).reshape(-1, 3)
    SURF = (sample_boxes(P) if USE_BOXES else sample(P)).reshape(len(dg), NPHI)
    g = ((np.arange(NCAP) + 0.5) / NCAP * 2 - 1) * R_CYL
    G1, G2 = np.meshgrid(g, g, indexing="ij")
    cap = 0.0
    for off in (-3.0, -1.0, 1.0, 3.0):                                 # a 7.8 h^-1 Mpc slab, as the onion's slabs
        cap = cap + sample((G1[..., None] * e1 + G2[..., None] * e2 + off * AXIS).reshape(-1, 3)).reshape(NCAP, NCAP)
    CAP = cap / 4
    assert np.isfinite(SURF).all() and np.isfinite(CAP[np.hypot(G1, G2) <= R_CYL]).all()
    np.savez(cache, surf=SURF.astype(np.float32), cap=CAP.astype(np.float32), dd=DD, nphi=NPHI, ncap=NCAP)
print(f"[data] surface {SURF.shape}: rho percentiles 1/50/99 near the left end {np.round(np.percentile(SURF[-50:], [1, 50, 99]), 2).tolist()}, "
      f"right end {np.round(np.percentile(SURF[:50], [1, 50, 99]), 2).tolist()}; cap max {CAP.max():.0f}")
LS, LC = np.log(np.maximum(SURF, 1e-3)), np.log(np.maximum(CAP, 1e-3))


# ---- before the data (t < t(a_data) ~ 0.55 Gyr): a GAUSSIAN RANDOM FIELD on the cylinder surface (user 2026-11-26: "remake the first 0.5 Gyr
# with LPT / GRF to remove the striping"): the CAMB linear spectrum's 2-D SECTION, P2(k) = (1/pi) int_0^inf P3(sqrt(k^2 + q^2)) W(.)^2 dq
# (W: a Gaussian of 1.2 h^-1 Mpc, the simulated texture's cell smoothing), on the unrolled surface (s = axis distance, w = R phi;
# periodic in w with the circumference), grown with D(a) (linear growth, normalised D(1) = 1; D ~ a below the growth table), so its
# contrast vanishes at t = 0; cross-faded into the simulated texture over the BLEND_TIP h^-1 Mpc before the data's end. Its phases are a
# fresh seeded draw (nothing of the run exists there); at a <= 0.1, 1LPT density = linear density to O(delta^2).
from diffpm.power import PowerSpectrum
_pk = PowerSpectrum.load(str(REPO / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz")) if "REPO" in dir() else \
    PowerSpectrum.load(str(HERE_.parent / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
BLEND_TIP, DS_TIP = 200.0, 1.0
S0_TIP = D_MAX - BLEND_TIP
S1_TIP = float(np.interp(2e-3, ag, chi_g))                              # a = 0.002: radius 0.002, below a pixel
NW_TIP = int(round(2 * np.pi * R_CYL / DS_TIP)); DW_TIP = 2 * np.pi * R_CYL / NW_TIP
NS_TIP = int(np.ceil((S1_TIP - S0_TIP) / DS_TIP))
_cache_tip = BULK / f"horn_tipgrf_R{R_CYL:.0f}_{NS_TIP}x{NW_TIP}.npy"
if _cache_tip.exists():
    DLT = np.load(_cache_tip)
else:
    kq = np.geomspace(1e-4, 4.0, 3000)
    kk_ = np.geomspace(1e-4, 3.5, 400)
    P2 = np.array([np.trapezoid(_pk(np.sqrt(k ** 2 + kq ** 2)) * np.exp(-(k ** 2 + kq ** 2) * 1.2 ** 2), kq) / np.pi for k in kk_])
    ks = 2 * np.pi * np.fft.fftfreq(NS_TIP, DS_TIP); kw = 2 * np.pi * np.fft.rfftfreq(NW_TIP, DW_TIP)
    K2 = np.sqrt(ks[:, None] ** 2 + kw[None, :] ** 2)
    amp = np.sqrt(np.interp(K2, kk_, P2, left=P2[0], right=0.0) / (DS_TIP * DW_TIP))
    noise = np.random.default_rng(20261126).standard_normal((NS_TIP, NW_TIP)).astype(np.float32)
    DLT = np.fft.irfftn(np.fft.rfftn(noise) * amp, s=(NS_TIP, NW_TIP)).astype(np.float32)      # delta_lin at z = 0 on the surface
    np.save(_cache_tip, DLT)
_Dg = np.asarray(cosmo.Dplus(np.maximum(ag, 0.01)), np.float64); _Dg = _Dg / np.interp(1.0, ag, _Dg)
D_of_a = lambda a: np.where(a >= 0.01, np.interp(a, ag, _Dg), _Dg[np.searchsorted(ag, 0.01)] * a / 0.01)
print(f"[tip] GRF {NS_TIP} x {NW_TIP} (s {S0_TIP:.0f} .. {S1_TIP:.0f} h^-1 Mpc); z = 0 linear sigma at the cell scale {DLT.std():.2f}, "
      f"times D(a_data) = {DLT.std() * float(D_of_a(A_DATA)):.3f} (the simulated texture there: {np.std(SURF[-50:]):.3f})")
dfull_of_x = lambda x: np.interp(np.interp(x, xs, a_t), ag, chi_g)      # the axis distance, unclipped


def tip_rho(x, phi):
    s_ = dfull_of_x(x)
    fs = np.clip((s_ - S0_TIP) / DS_TIP, 0, NS_TIP - 1.001)
    fw = np.mod(phi, 2 * np.pi) * R_CYL / DW_TIP - 0.5
    i0 = np.floor(fs).astype(int); ws = fs - i0
    j0 = np.floor(fw).astype(int); ww = fw - j0
    a_, b_ = np.mod(j0, NW_TIP), np.mod(j0 + 1, NW_TIP)
    dl = (1 - ws) * ((1 - ww) * DLT[i0, a_] + ww * DLT[i0, b_]) + ws * ((1 - ww) * DLT[i0 + 1, a_] + ww * DLT[i0 + 1, b_])
    return np.maximum(1.0 + D_of_a(np.interp(x, xs, a_t)) * dl, 0.02), s_


def surf_at(d, phi):
    fx = np.clip(d / DD - 0.5, 0, LS.shape[0] - 1.001)
    fp = np.mod(phi, 2 * np.pi) / (2 * np.pi) * NPHI - 0.5
    i0 = np.floor(fx).astype(int); wx = fx - i0
    j0 = np.floor(fp).astype(int); wp = fp - j0
    a_, b_ = np.mod(j0, NPHI), np.mod(j0 + 1, NPHI)
    return np.exp((1 - wx) * ((1 - wp) * LS[i0, a_] + wp * LS[i0, b_]) + wx * ((1 - wp) * LS[i0 + 1, a_] + wp * LS[i0 + 1, b_]))


def cap_at(r1, r2):                                                    # cap coordinates in units of R_CYL along e1, e2
    return np.exp(bilinear(LC, (r1 + 1) / 2 * NCAP - 0.5, (r2 + 1) / 2 * NCAP - 0.5))


# ---- orthographic camera: the axis exactly horizontal on screen ------------------------------------------------------------
w = VIEW / np.linalg.norm(VIEW)
xh = np.array([1.0, 0.0, 0.0])
uax = xh - (xh @ w) * w; uax /= np.linalg.norm(uax)                    # the axis' screen direction = right
vax = np.cross(w, uax)
if vax[2] < 0:                                                         # keep +z up (flip the view's y side instead of mirroring)
    w = w * np.array([1, -1, 1]); w /= np.linalg.norm(w)
    uax = xh - (xh @ w) * w; uax /= np.linalg.norm(uax); vax = np.cross(w, uax)
assert abs(xh @ vax) < 1e-12 and vax[2] > 0
xb = np.linspace(0, LEN, 400)
ang = np.linspace(0, 2 * np.pi, 361)
Pb = np.stack([np.repeat(xb, len(ang)), np.outer(R_of_x(xb), np.cos(ang)).ravel(), np.outer(R_of_x(xb), np.sin(ang)).ravel()], -1)
su, sv = Pb @ uax, Pb @ vax
pad = 0.01 * (su.max() - su.min())
U0, U1, V0, V1 = su.min() - pad, su.max() + pad, sv.min() - pad, sv.max() + pad
NW = NPX_W * SS
NH = 2 * int(round(NW * (V1 - V0) / (U1 - U0) / 2))
depth = float(np.abs(Pb @ w).max()) + 0.05
s_grid = np.linspace(-depth, depth, NSAMP)
key = np.array([0.35, -0.45, 0.82]); key /= np.linalg.norm(key)
X_RING = np.array([(tr - t0) / (t1 - t0) * LEN for tr in RING_T if t0 < tr < t1])
LW = float(os.environ.get("HORN_LW", 4.0))                             # white line width multiplier (rings, iso-angle lines, cap rim)
RING_HW = LW * 0.55 * (U1 - U0) / NPX_W / abs(xh @ uax)                     # half-width in display x: ~1.1 output pixels
CAP_HW = LW * 1.1 * (U1 - U0) / NPX_W                                       # the a = 1 ring on the cap's rim (radius units)
HOUR_DEG = float(os.environ.get("HORN_HOUR_DEG", 30.0))               # iso-angle lines on the horn (0 = none)
HLW = LW * 0.55 * (U1 - U0) / NPX_W                                         # their half-width (display units)
X_RING = np.r_[X_RING, LEN]                                            # ... and its front half on the surface
print(f"[render] {NPX_W} x {NH // SS} px (x{SS}); view {np.round(w, 3).tolist()}; axis on screen {np.round([xh @ uax, xh @ vax], 6).tolist()}")
RCACHE = BULK / f"horn_rgb_{tag}_{NPX_W}x{SS}_v{np.round(w, 3).tolist()}_L{LEN:g}_t{t0:g}_h{HOUR_DEG:g}_lw{LW:g}_grf.npz".replace(" ", "")
D = -w


def render_band(r0, r1):
    """rows [r0, r1) of the supersampled image: (colour with the rings / iso-angle lines, colour without them, coverage)"""
    rows = np.arange(r0, r1)
    vv = V1 - (rows + 0.5) / NH * (V1 - V0)
    uu = U0 + (np.arange(NW) + 0.5) / NW * (U1 - U0)
    UU, VV = np.meshgrid(uu, vv)
    O = (UU[..., None] * uax + VV[..., None] * vax).reshape(-1, 3)
    col = np.ones((len(O), 3), np.float32); colp = np.ones((len(O), 3), np.float32); al = np.zeros(len(O), np.float32)
    for c0 in range(0, len(O), 8192):                                  # sub-chunks: the depth samples are NSAMP per ray
        Oc = O[c0:c0 + 8192]
        X = Oc[:, None, :] + s_grid[None, :, None] * D
        inx = (X[..., 0] >= 0) & (X[..., 0] <= LEN)
        f = np.where(inx, np.hypot(X[..., 1], X[..., 2]) - R_of_x(np.clip(X[..., 0], 0, LEN)), 1.0)
        neg = f < 0
        hit = neg.any(1); k = np.argmax(neg, 1)
        tc = (LEN - Oc[:, 0]) / D[0]
        Pc = Oc + tc[:, None] * D
        capok = np.hypot(Pc[:, 1], Pc[:, 2]) <= R_of_x(LEN)
        idx = np.nonzero(hit)[0]
        if not len(idx):
            continue
        lo_s = s_grid[np.maximum(k[idx] - 1, 0)]; hi_s = s_grid[k[idx]]
        for _ in range(24):
            mid = 0.5 * (lo_s + hi_s)
            Pm = Oc[idx] + mid[:, None] * D
            fm = np.where((Pm[:, 0] >= 0) & (Pm[:, 0] <= LEN), np.hypot(Pm[:, 1], Pm[:, 2]) - R_of_x(np.clip(Pm[:, 0], 0, LEN)), 1.0)
            lo_s = np.where(fm >= 0, mid, lo_s); hi_s = np.where(fm < 0, mid, hi_s)
        Ps = Oc[idx] + hi_s[:, None] * D
        th = np.arctan2(Ps[:, 2], Ps[:, 1])
        rho = surf_at(d_of_x(Ps[:, 0]), th)
        rt_, s_ = tip_rho(Ps[:, 0], th)                                     # the GRF before the data, cross-faded over BLEND_TIP
        u_ = np.clip((s_ - S0_TIP) / BLEND_TIP, 0, 1); wt = u_ * u_ * (3 - 2 * u_)
        rho = np.exp((1 - wt) * np.log(np.maximum(rho, 1e-3)) + wt * np.log(rt_))
        c_ = DM_CMAP(NORM(np.clip(rho, NORM.vmin, None)))[:, :3]
        dR = (R_of_x(np.clip(Ps[:, 0] + 1e-3, 0, LEN)) - R_of_x(np.clip(Ps[:, 0] - 1e-3, 0, LEN))) / 2e-3
        nrm = np.stack([-dR, np.cos(th), np.sin(th)], -1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        lam = 0.55 + 0.45 * np.clip(nrm @ key, 0, 1)
        col_p = c_ * lam[:, None]
        col_s = col_p.copy()
        ring = np.min(np.abs(Ps[:, 0][:, None] - X_RING[None, :]), 1) < RING_HW
        col_s[ring] = 1.0                                                 # white cross-section rings (visible surface = the front half)
        if HOUR_DEG > 0:                                                  # iso-angle lines every HOUR_DEG, drawn where they are > 8 line
            hr = np.radians(HOUR_DEG)                                     # widths apart (not at the tip)
            Rx = R_of_x(Ps[:, 0])
            dang = np.abs(th - np.round(th / hr) * hr) * Rx
            col_s[(dang < HLW) & (Rx * hr > 8 * HLW)] = 1.0
        g_ = c0 + idx
        col[g_] = col_s; colp[g_] = col_p; al[g_] = 1.0
        ci = idx[capok[idx] & (tc[idx] <= hi_s + 1e-9)]
        if len(ci):
            pc = Pc[ci] / R_of_x(LEN)
            cc = DM_CMAP(NORM(np.clip(cap_at(pc[:, 1], pc[:, 2]), NORM.vmin, None)))[:, :3]
            colp[c0 + ci] = cc
            cc = cc.copy(); cc[np.hypot(pc[:, 1], pc[:, 2]) > 1 - CAP_HW] = 1.0          # the a = 1 ring: the cap's rim
            col[c0 + ci] = cc
    return col.reshape(len(rows), NW, 3), colp.reshape(len(rows), NW, 3), al.reshape(len(rows), NW)


if RCACHE.exists():                                                    # the ray-cast images (layout changes do not re-render)
    _C = np.load(RCACHE); rgb, rgb_blank, alpha_blank = _C["rgb"], _C["rgb_blank"], _C["alpha"]
else:
    import multiprocessing as mp
    bands = [(r0, min(NH, r0 + 32)) for r0 in range(0, NH, 32)]
    img = np.ones((NH, NW, 3), np.float32); imgp = np.ones((NH, NW, 3), np.float32); alpha = np.zeros((NH, NW), np.float32)
    with mp.get_context("fork").Pool(int(os.environ.get("HORN_NPROC", 48))) as pool:
        for (r0, r1), (c1, c2, a1) in zip(bands, pool.starmap(render_band, bands, chunksize=1)):
            img[r0:r1], imgp[r0:r1], alpha[r0:r1] = c1, c2, a1
    img = img.reshape(NH // SS, SS, NW // SS, SS, 3).mean((1, 3))
    imgp = imgp.reshape(NH // SS, SS, NW // SS, SS, 3).mean((1, 3))
    alpha_blank = alpha.reshape(NH // SS, SS, NW // SS, SS).mean((1, 3))
    rgb = img * alpha_blank[..., None] + (1 - alpha_blank[..., None])
    rgb_blank = imgp
    np.savez(RCACHE, rgb=rgb.astype(np.float32), rgb_blank=imgp.astype(np.float32), alpha=alpha_blank.astype(np.float32))
# the BLANK version: the horn only (no rings, lines, labels, axis, header), transparent outside it, + the projection to draw on it later
if os.environ.get("HORN_BLANK", "1") == "1":
    from PIL import Image as _Image
    _rgba = np.concatenate([np.clip(rgb_blank, 0, 1), alpha_blank[..., None]], -1)
    _bn = os.environ.get("HORN_OUT", "lightcone_horn") + "_blank"
    _Image.fromarray((_rgba * 255 + 0.5).astype(np.uint8), "RGBA").save(HERE_ / f"{_bn}.png")
    proj = dict(image_px=[int(rgb_blank.shape[1]), int(rgb_blank.shape[0])], extent_uv=[U0, U1, V0, V1],
                note="image pixel (i, j) (column, row from the top) <-> screen (u, v) = (U0 + (i + 0.5) / W (U1 - U0), V1 - (j + 0.5) / H (V1 - V0)); "
                     "a display point P = (x, y, z) (x along the horn's axis, radius R(x) = a) projects to u = P . u_axis, v = P . v_axis "
                     "(orthographic; v_axis . x = 0: the axis is horizontal); x is linear in cosmic time: x = (t - t0) / (t1 - t0) LEN",
                u_axis=uax.tolist(), v_axis=vax.tolist(), view_dir=w.tolist(), LEN=LEN, t0_gyr=t0, t1_gyr=t1,
                a_of_x=dict(x=xs[::20].tolist(), a=a_t[::20].tolist()), R_cyl_mpc_h=R_CYL, axis_data_dir=AXIS.tolist(),
                d_max_mpc_h=D_MAX, a_data_left=A_DATA)
    (HERE_ / "data").mkdir(exist_ok=True)
    (HERE_ / "data" / f"{_bn}_projection.json").write_text(json.dumps(proj))
    print(f"[blank] {_bn}.png ({rgb_blank.shape[1]} x {rgb_blank.shape[0]} px, transparent outside the horn) + data/{_bn}_projection.json")

# ---- figure ------------------------------------------------------------------------------------------------------------------
# one axes over the whole figure in display units (equal aspect); the header (title, two-line subtitle) at the top LEFT and the colour bar
# in the bottom-LEFT corner, where the horn is thin, so the horn's wide end uses the full height on the right; the figure's top is raised
# only as far as the header needs to clear the horn's top edge, its bottom lowered only if the colour bar would meet the axis labels. The time axis follows the horn's lower edge (v = -R(x), the cross-sections' lowest points),
# offset by AX_OFF_IN, with ticks perpendicular to it.
S_IN = FIG_W / (U1 - U0)                                               # inches per display unit
AX_OFF_IN, TICK_IN, PAD_IN = 0.07, 0.05, 0.08
TITLE_FS, SUB_FS, CB_W_IN, CB_H_IN = 19, 8, 1.6, 0.07
SUB = [f"A {2 * R_CYL / 1000:g} Gpc/$h$-wide cylinder of the light cone,", r"each section shrunk by the scale factor $a(t)$"]
_f = plt.figure(); _r = _f.canvas.get_renderer()
_h = lambda txt, fs: _f.text(0, 0, txt, fontsize=fs).get_window_extent(_r).height / _f.dpi
_w = lambda txt, fs: _f.text(0, 0, txt, fontsize=fs).get_window_extent(_r).width / _f.dpi
SUB_W = max(_w(x_, SUB_FS) for x_ in SUB)                               # the colour bar's width (= the subtitle's)
H_TITLE, H_SUB, H_CBL, H_CBT = _h("Expanding", TITLE_FS), _h("Ag", SUB_FS), _h("Matter", 10), _h("0.2", 8)
HEAD_W = max(_w(TITLE, TITLE_FS), max(_w(x_, SUB_FS) for x_ in SUB))
plt.close(_f)
ZLAB_IN = 0.20
HEAD_H = H_TITLE + 0.10 + 2 * 1.25 * H_SUB                             # title + subtitle only: the colour bar is bottom left
CB_BLK = H_CBL + 0.04 + CB_H_IN + 0.04 + H_CBT                          # colour bar label + bar + numbers
# the horn's top edge under the header's right end: the header's bottom must clear it by PAD_IN
u_head = U0 + HEAD_W / S_IN
x_head = np.clip(u_head / (xh @ uax), 0, LEN)
v_clear = R_of_x(x_head) + (PAD_IN + ZLAB_IN) / S_IN                   # + the redshift labels along the top edge
V_TOP = max(V1, v_clear + HEAD_H / S_IN)                               # (no label over the cap: z labels at 3 / 2 / 1 / 0.5)
V_BOT = -(R_of_x(LEN) + (AX_OFF_IN + TICK_IN + 0.32 + 0.26) / S_IN)     # axis + tick labels + axis title below the horn
# the colour bar in the bottom-left corner: its block must sit below the time axis' tick labels over its width
x_cb = np.clip((U0 + (CB_W_IN + 0.05) / S_IN) / (xh @ uax), 0, LEN)
v_lab = -(R_of_x(x_cb) + (AX_OFF_IN + TICK_IN + 0.04 + 0.16) / S_IN)     # the lowest tick-label ink over the colour bar's width
# (no colour bar on the horn: user 2026-11-25)
FIG_H = (V_TOP - V_BOT) * S_IN
fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(rgb, extent=(U0, U1, V0, V1), origin="upper", interpolation="lanczos", rasterized=True)
ax.set_xlim(U0, U1); ax.set_ylim(V_BOT, V_TOP); ax.set_aspect("equal"); ax.axis("off")
# the time axis along the lower edge
xx = np.linspace(0, LEN, 600)
uu_ = xx * (xh @ uax); vv_ = -(R_of_x(xx) + AX_OFF_IN / S_IN)
ax.plot(uu_, vv_, color=ON_PAGE, lw=1.2, solid_capstyle="butt", clip_on=False)
def edge_point(x_, side, off_in):
    """the point off_in inches outside the horn's lower (side -1) / upper (+1) edge at display x, and the edge's slope (capped)"""
    sl = float(np.clip(side * (R_of_x(min(LEN, x_ + 1e-3)) - R_of_x(max(0, x_ - 1e-3))) / (2e-3 * (xh @ uax)), -0.6, 0.6))
    nrm_ = np.array([-sl, 1.0]) if side > 0 else np.array([sl, -1.0])
    nrm_ = nrm_ / np.linalg.norm(nrm_)
    return np.array([x_ * (xh @ uax), side * R_of_x(x_)]) + nrm_ * off_in / S_IN, nrm_, sl


# the time axis: major ticks + labels every 2 Gyr and "now", minor ticks at the odd Gyr, an open circle at t = 0 (the curve's start)
x_of_t = lambda tv: (tv - t0) / (t1 - t0) * LEN
for tv, lab in zip([v for v in (2, 4, 6, 8, 10, 12)] + [t1], [f"${v}$" for v in (2, 4, 6, 8, 10, 12)] + ["now"]):
    p0, nrm_, sl = edge_point(x_of_t(tv), -1, AX_OFF_IN)
    p1 = p0 + nrm_ * TICK_IN / S_IN
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ON_PAGE, lw=1.0, clip_on=False)
    pl = p0 + nrm_ * (TICK_IN + 0.04) / S_IN
    _tt = ax.text(pl[0], pl[1], lab, ha="center", va="top", fontsize=10, rotation=np.degrees(np.arctan(sl)), rotation_mode="anchor", color=ON_PAGE)
    if lab == "now":
        T_NOW = _tt
for tv in (1, 3, 5, 7, 9, 11, 13):
    p0, nrm_, _ = edge_point(x_of_t(tv), -1, AX_OFF_IN)
    p1 = p0 + nrm_ * 0.55 * TICK_IN / S_IN
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ON_PAGE, lw=0.8, clip_on=False)
# t = 0: a small filled circle exactly on the axis curve's first point (the curve is v = -(R(x) + offset) at u = x u_x)
ax.plot([uu_[0]], [vv_[0]], marker="o", ms=2.6, mfc=ON_PAGE, mec=ON_PAGE, mew=0, clip_on=False, zorder=6)
# redshift labels on the top edge, with a short tick, at z = 3, 2, 1, 0.5, 0.1
for zv in (3.0, 2.0, 1.0, 0.5, 0.1):
    xz = float(np.interp(1 / (1 + zv), a_t, xs))
    p0, nrm_, sl = edge_point(xz, +1, 0.02)
    p1 = p0 + nrm_ * 0.05 / S_IN
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ON_PAGE, lw=0.9, clip_on=False)
    pl = p0 + nrm_ * 0.08 / S_IN
    ax.text(pl[0], pl[1], f"$z = {zv:g}$", ha="center", va="bottom", fontsize=9, color=ON_PAGE, rotation=np.degrees(np.arctan(sl)),
            rotation_mode="anchor")
xm = 0.5 * LEN
slm = -(R_of_x(xm + 1e-3) - R_of_x(xm - 1e-3)) / (2e-3 * (xh @ uax))
nm = np.array([slm, -1.0]) / np.hypot(slm, 1.0)
pm = np.array([xm * (xh @ uax), -(R_of_x(xm) + AX_OFF_IN / S_IN)]) + nm * (TICK_IN + 0.30) / S_IN
ax.text(pm[0], pm[1], r"Cosmic Time [Gyr]", ha="center", va="top", fontsize=12, rotation=np.degrees(np.arctan(slm)), rotation_mode="anchor",
        color=ON_PAGE)
# the header, top left
y = FIG_H - 0.02
fig.text(0.01, y / FIG_H, TITLE, ha="left", va="top", fontsize=TITLE_FS, color=ON_PAGE)
y -= H_TITLE + 0.10
for line in SUB:
    fig.text(0.01, y / FIG_H, line, ha="left", va="top", fontsize=SUB_FS, color=MUTED)
    y -= 1.25 * H_SUB
# the colour bar in the very bottom-left corner, as wide as the subtitle; its tick labels' bottom edge at the bottom edge of the "now" label
# (measured after drawing), so the figure does not grow
fig.canvas.draw()
y_now = T_NOW.get_window_extent(fig.canvas.get_renderer()).y0 / fig.dpi           # inches from the figure's bottom
cax = fig.add_axes([0.01, 0.2, SUB_W / FIG_W, CB_H_IN / FIG_H])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=NORM, cmap=DM_CMAP), cax=cax, orientation="horizontal", extend="both", extendfrac=0.04)
cb.set_label(r"Matter Density $\rho / \bar\rho$", fontsize=9, labelpad=3)
cb.set_ticks([0.2, 0.5, 1, 2, 5, 10, 20]); cb.set_ticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"]); cb.minorticks_off()
cax.xaxis.set_label_position("top")
cax.tick_params(which="both", direction="in", top=False, labelsize=8, length=2.5, pad=2)
cb.outline.set_linewidth(0.6)
fig.canvas.draw()
_rr = fig.canvas.get_renderer()
y_tk = min(t_.get_window_extent(_rr).y0 for t_ in cax.get_xticklabels() if t_.get_text()) / fig.dpi
pos = cax.get_position()
cax.set_position([pos.x0, pos.y0 + (y_now - y_tk) / FIG_H, pos.width, pos.height])     # tick labels' bottom = the "now" label's bottom
fig.canvas.draw()
_lab_top = cax.xaxis.label.get_window_extent(_rr).y1 / fig.dpi
print(f"[colour bar] {SUB_W:.2f} in wide; tick labels' bottom at {y_now:.3f} in (= 'now'); its label's top at {_lab_top:.2f} in")
print(f"[layout] figure {FIG_W:.2f} x {FIG_H:.2f} in; header {HEAD_W:.2f} x {HEAD_H:.2f} in; top raised by {(V_TOP - V1) * S_IN:.2f} in for it")
plt.rcParams["savefig.dpi"] = int(np.ceil(NPX_W / FIG_W))                # the raster at its rendered resolution
save(fig, os.environ.get("HORN_OUT", "lightcone_horn"))
