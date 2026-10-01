"""3x2 frame: initial conditions -> z=0 matter density -> RSD galaxy catalogue.

    col 0   delta_IC            diverging blue/red, the classic overdensity map
    col 1   rho/rho_bar at z=0  log greyscale
    col 2   galaxies in RSD     point scatter, sampled from the HEFT bias weights

    row 0   TARGET (the truth field the mock was built from)
    row 1   FIT    (the reconstruction at this iteration)

WHY THE THIRD COLUMN NEEDS A FORWARD PASS. Columns 0 and 1 are fields and could be read straight
off the 2D slices the MAP harness already writes. Galaxies cannot: a redshift-space catalogue
needs each tracer's LINE-OF-SIGHT VELOCITY, and no 2D slice carries that. So this renderer re-runs
the harness's own patch dynamics (`chunk_infer_anneal.make_patch_dynamics(..., return_state=True)`,
an additive flag -- the dynamics is the same code the inference differentiates, not a lookalike)
and keeps the final `(x, pi)`.

CONVENTIONS, because an RSD factor is easy to get wrong and impossible to spot by eye afterwards.
**BullFrog's time variable is the linear growth factor `D`, NOT conformal time.** The natural
reading of this project's units (comoving Mpc/h, `c = 1`) is that `pi` is a velocity, and it is
not: `sum(ddrift1 + ddrift2) = 0.9901013` across the schedule against `D(1) - D(a_ini) =
0.9901013`, an exact match, so `pi = dx/dD` and the redshift-space displacement is
`Delta s = f(a) D(a) pi` (derivation in `rsd_factor`). Taking `pi` for `v/c` instead inflates it
`~5600x` and produced an RMS of `15313 Mpc/h` on the first attempt.

Every call therefore PRINTS its RMS displacement. At `z = 0` it should be a few Mpc/h -- 2.72 for
the target field here, about 270 km/s. Anything far from that means the convention broke again;
do not trust the panel.

VALIDATED AGAINST KAISER, which is the check an eyeball cannot do -- in particular the SIGN, since
a flipped velocity produces a picture that still looks perfectly plausible. Depositing the same
HEFT-weighted particles in real and in redshift space and taking the monopole ratio:

    k band        b_eff    measured P_s/P_r    Kaiser  1 + 2b/3 + b^2/5,  b = f/b_eff
    0.01-0.03     1.884        1.1862              1.2046
    0.03-0.06     1.856        1.1829              1.2080
    0.06-0.10     1.933        1.1892              1.1991

Above 1 in every band (a sign flip would give ~0.83) and within 1.5-2% of linear theory, with the
residual in the expected direction: nonlinear velocity dispersion suppresses the monopole below
Kaiser. Re-run this if the RSD convention is ever touched.

Galaxies are sampled from PARTICLES, not from a gridded field: each particle already carries its
HEFT bias weight `W` (the same `sum_i b_i O_i` the likelihood uses), so drawing particles with
probability proportional to `max(W, 0)` gives a catalogue that traces the biased field by
construction and inherits each tracer's own velocity for free. Sampling a gridded density instead
would throw the velocities away and require re-deriving them.

Usage:
    python3 chunk_infer_galaxy_render.py <truth.npy> <fit.npy> [out.png]
    CA_RES=256 CA_BUF=12 CA_NCHUNK=2 ... python3 chunk_infer_galaxy_render.py ...

The CA_* environment must match the run that produced the fields (this module imports the harness,
which reads them at import time).
"""
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp

import chunk_infer_anneal as CA
OPENBC = bool(int(os.environ.get("GR_OPENBC", "0")))
if OPENBC:
    import chunk_infer_openbc as CO
    from hyppm import chunked, bullfrog
    from hyppm.paint_gather import scatter_multi_scan as _sms
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

# The GEOMETRY MUST COME FROM WHICHEVER HARNESS SUPPLIES THE FORWARD. Reading it from
# `chunk_infer_anneal` while running the open-BC forward silently mixes two resolutions: the IC
# slab indices then run off the end of a smaller array (blank panels) and the particles are
# deposited onto a mesh far finer than their own count, which renders as a lattice of isolated
# points rather than a density field. Both were visible in the first open-BC frame.
BOX = CO.BOX if OPENBC else CA.BOX
RES = CO.RES_G if OPENBC else CA.RES_G
N_GAL = int(os.environ.get("GR_NGAL", 12000))     # galaxies drawn per panel
SLAB = float(os.environ.get("GR_SLAB", 40.0))     # slab thickness, Mpc/h, for the scatter
ZOOM = float(os.environ.get("GR_ZOOM", 0.0))      # 0 = whole box, else a square crop in Mpc/h
SEED = int(os.environ.get("GR_SEED", 0))
N_P = int(os.environ.get("GR_NP", 8))
DENS_CMAP = os.environ.get("GR_DCMAP", "Greys")   # log greyscale; dense = dark on white
IC_SMOOTH = float(os.environ.get("GR_ICSMOOTH", 4.0))   # Mpc/h, transverse smoothing of the IC panel
IC_LIM = [float(v) for v in os.environ.get("GR_ICLIM", "-1,1").split(",")]   # delta_IC colour range
RHO_LIM = [float(v) for v in os.environ.get("GR_RHOLIM", "0.1,10").split(",")]  # rho/rho_bar range
FIT_SMOOTH = float(os.environ.get("GR_FITSMOOTH", 0.0))  # Mpc/h; 0 with GR_KMAX set = derive it
K_MAX_SM = float(os.environ.get("GR_KMAX", 0.0))   # taper the FIT at this k, in real space

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "font.size": 9, "axes.labelsize": 10, "legend.frameon": False,
})


def rsd_factor(cosmo, a=1.0, delta=3e-3):
    """The number that converts BullFrog's momentum into a redshift-space displacement: `f(a) D(a)`.

    DERIVED, then VERIFIED, because the obvious reading is wrong. BullFrog's time variable is NOT
    conformal time -- it is the linear growth factor `D`. Confirmed directly:
    `sum(ddrift1 + ddrift2) = 0.9901013` over the schedule versus `D(1) - D(a_ini) = 0.9901013`,
    an exact match. So `pi = dx/dD`, and

        v_phys = a dx/dt = a (dx/dD)(dD/dt) = a pi (f D / a)(a H) = pi f D a H
        Delta s = (1+z) v_los / H(z) = v_phys / (a H) = f(a) D(a) pi .

    Reading `pi` as `v/c` instead (the conformal-time convention) overstates the displacement by
    `~5600x` -- it gave an RMS of `15313 Mpc/h`, which is why this function prints its result and
    why `build_panels` reports the RMS on every call. A z=0 catalogue should land near
    `2-5 Mpc/h`; anything else means the convention broke again.

    THE BACKWARD DIFFERENCE IS DELIBERATE. `cosmo.Dplus` is table-interpolated and CLAMPS above
    `a = 1` (`D(1.001) == D(1.0)` exactly), so a centred difference at `a = 1` silently zeroes
    half its numerator and returns `f/2` -- measured `0.2668` against the expected `0.524`. A
    one-sided difference from below avoids the clamp entirely: `f(1) = 0.533`, versus
    `Omega_m^0.55 = 0.524`, agreeing to the accuracy of that approximation itself.
    """
    from hyppm import forcesplit
    D = lambda x: float(forcesplit.growth_D(cosmo, x))
    f = (onp.log(D(a)) - onp.log(D(a - delta))) / (onp.log(a) - onp.log(a - delta))
    return f * D(a), f


def taper_smooth(field, radius_mpc, dx):
    """Separable REAL-SPACE convolution with a compact Hann-tapered kernel.

    Deliberately not a k-space filter. The FIT field's ringing comes from a hard spectral cutoff
    (the MAP zeroes every mode above `k_max`, measured: `P_fit/P_true = 0.0000` above `k = 0.32`),
    and multiplying in Fourier space by yet another window is the same class of operation that
    caused it. A compactly-supported, smoothly-tapered real-space kernel has no sharp edge in
    either domain, and -- matching this project's standing preference for local operators -- it
    needs no FFT at all: three 1D passes of half-width `R = radius/dx`.

    The kernel goes smoothly to zero AT its own edge (`cos` vanishing at `+-(R+1)`), so there is
    no discontinuity at the support boundary to ring on its own account.
    """
    from scipy.ndimage import convolve1d
    R = max(int(round(radius_mpc / dx)), 1)
    i = onp.arange(-R, R + 1, dtype=onp.float64)
    ker = 0.5 * (1.0 + onp.cos(onp.pi * i / (R + 1)))
    ker /= ker.sum()
    out = onp.asarray(field, dtype=onp.float64)
    for ax in range(out.ndim):
        out = convolve1d(out, ker, axis=ax, mode="wrap")
    return out


def forward_state_openbc(cosmo, dL, n_p=N_P):
    """Particle state from the OPEN-BOUNDARY forward -- `hyppm.chunked.run_chunk`.

    This is the architecture the project is about: each chunk has a genuinely open (non-periodic)
    Dirichlet boundary fed by 2LPT ghosts from the whole box, plus the particle-inflow BC. The
    buffered-PERIODIC alternative in `forward_state` wraps each patch onto ITSELF, so its chunks
    never see their neighbours at all; measured, that leaves a `7-8x` discontinuity at the chunk
    faces (PHASE_RESULTS.md sec 22) which no buffer width removes, only dilutes.

    `return_momentum=True` is what makes the RSD column possible here -- positions alone carry no
    line-of-sight velocity.
    """
    psi1, W, gp_gh = CO.global_pieces(jnp.asarray(dL))
    q_loc, q_gh = CO.q_local_flat(), CO.q_ghost_flat()
    sched = bullfrog.resolve(cosmo, CO.A_INI, 1.0, n_p, CO.DX, CO.CS, min_m=1)
    NC_, BUF_, NL_ = CO.NC, CO.BUF, CO.NL
    sl = slice(BUF_, BUF_ + NC_)
    pos_all, vlos_all, w_all = [], [], []
    for origin in CO.chunk_origins():
        lo_x, lo_y, lo_z = (o - BUF_ for o in origin)
        w_patch = CO.extract(W, origin)
        x, _n, _b, _r, pi = chunked.run_chunk(
            cosmo, q_loc, CO.extract(psi1, origin).reshape(-1, 3), jnp.zeros((NL_ ** 3, 3)),
            q_gh, gp_gh.reshape(-1, 3), jnp.zeros((CO.RES_GH ** 3, 3)),
            NL_, CO.BOX_L, CO.DX, CO.RES_GH, BOX, CO.DX_GH,
            lo_x, lo_x + NL_, lo_y, lo_y + NL_, lo_z, lo_z + NL_,
            CO.A_INI, 1.0, n_p, cs=CO.CS, shell_width=CO.SHELL,
            chunk_size_local=CO.CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=CO.APPLY_CORR, correction_coeffs=CO.CORR,
            warmstart_step0=CO.WS0, warmstart_per_step=0, use_checkpoint=False,
            schedule=sched, return_momentum=True)
        x = onp.asarray(x).reshape(NL_, NL_, NL_, 3)[sl, sl, sl].reshape(-1, 3)
        pi = onp.asarray(pi).reshape(NL_, NL_, NL_, 3)[sl, sl, sl].reshape(-1, 3)
        w = onp.asarray(w_patch).reshape(NL_, NL_, NL_)[sl, sl, sl].reshape(-1)
        off = onp.array([(o - BUF_) * CO.DX for o in origin], dtype=onp.float64)
        pos_all.append(onp.mod(x + off, BOX).astype(onp.float32))
        vlos_all.append(pi[:, 2].astype(onp.float32))
        w_all.append(w.astype(onp.float32))
        del x, pi, w
    return (onp.concatenate(pos_all), onp.concatenate(vlos_all), onp.concatenate(w_all))


def forward_state(cosmo, dL, n_p=N_P):
    """Run the harness's own patch dynamics over every chunk; return global-frame particle data.

    Returns `(pos, vel_los, w)` for CORE-owned particles only -- Lagrangian ownership, this
    project's established assembly rule, so the 8 chunks' particle sets are disjoint and no
    tracer is double counted at a seam.
    """
    psi1, W = CA.global_pieces(jnp.asarray(dL))
    fwd = jax.jit(CA.make_patch_dynamics(cosmo, n_p, return_state=True))
    NC, BUF, NL, DX = CA.NC, CA.BUF, CA.NL, CA.DX

    # the core sub-block of each patch's own Lagrangian grid
    sl = slice(BUF, BUF + NC)
    pos_all, vlos_all, w_all = [], [], []
    for origin in CA.chunk_origins():
        p_patch, w_patch = CA.extract(psi1, origin), CA.extract(W, origin)
        x, pi = fwd(p_patch, w_patch)
        x = onp.asarray(x).reshape(NL, NL, NL, 3)[sl, sl, sl].reshape(-1, 3)
        pi = onp.asarray(pi).reshape(NL, NL, NL, 3)[sl, sl, sl].reshape(-1, 3)
        w = onp.asarray(w_patch).reshape(NL, NL, NL)[sl, sl, sl].reshape(-1)
        # patch-local -> global comoving frame, then wrap
        off = onp.array([(o - BUF) * DX for o in origin], dtype=onp.float64)
        pos_all.append(onp.mod(x + off, BOX).astype(onp.float32))
        vlos_all.append(pi[:, 2].astype(onp.float32))        # line of sight = z
        w_all.append(w.astype(onp.float32))
        del x, pi, w
    return (onp.concatenate(pos_all), onp.concatenate(vlos_all), onp.concatenate(w_all))


def slab_bounds(zc, dz, res=None):
    """Cell index range of the display slab, shared by ALL THREE columns."""
    res = res or RES
    k0 = int(round((zc - dz / 2) / BOX * res))
    k1 = max(int(round((zc + dz / 2) / BOX * res)), k0 + 1)
    return k0, k1


def matter_slab(pos, zc, dz, res=None):
    """`rho/rho_bar` averaged through the slab, deposited on the FULL 3D mesh first.

    Binning only the particles inside a thin slab (the obvious shortcut) puts about ten particles
    in each of `res^2` pixels and the panel is then mostly shot noise -- it showed up as white
    streaks across the voids. Depositing the whole box and averaging `k1-k0` planes afterwards
    uses every particle and raises the count per pixel by that factor, at no real cost: the
    bincount below handles 17M points in well under a second.
    """
    res = res or RES
    # CIC, NOT nearest-grid-point. The particle grid and the analysis mesh are the SAME
    # resolution here, so every barely-displaced particle sits exactly on a cell boundary and
    # NGP assignment becomes degenerate -- it striped the voids with thin white lines that look
    # deceptively like caustics. CIC weights across the 8 neighbours and removes it entirely.
    g = onp.mod(pos, BOX) / BOX * res
    i0 = onp.floor(g).astype(onp.int64)
    frac = g - i0
    rho = onp.zeros(res ** 3, dtype=onp.float64)
    for cx in (0, 1):
        wx = frac[:, 0] if cx else 1.0 - frac[:, 0]
        ix = (i0[:, 0] + cx) % res
        for cy in (0, 1):
            wy = frac[:, 1] if cy else 1.0 - frac[:, 1]
            iy = (i0[:, 1] + cy) % res
            for cz in (0, 1):
                wz = frac[:, 2] if cz else 1.0 - frac[:, 2]
                iz = (i0[:, 2] + cz) % res
                rho += onp.bincount((ix * res + iy) * res + iz, weights=wx * wy * wz,
                                    minlength=res ** 3)
    rho = rho.reshape(res, res, res)
    rho /= max(rho.mean(), 1e-30)
    k0, k1 = slab_bounds(zc, dz, res)
    return rho[:, :, k0:k1].mean(axis=2)


def sample_galaxies(pos, vlos, w, aH, rng, zc, dz, n_gal=N_GAL):
    """RSD-advect every particle, cut to the display slab, THEN draw `n_gal` tracers from it.

    Order matters. Sampling first and slab-cutting afterwards keeps only `dz/BOX` of the draws
    (4% for a 40 Mpc/h slab in a 1 Gpc/h box), leaving a few hundred points instead of the
    requested thousands. Cutting first also makes the selection honest: the slab is defined in
    REDSHIFT space, which is what an observer actually has -- a tracer scatters into or out of
    the slab by its own peculiar velocity, and that is a real part of what the panel shows.
    """
    ds = vlos.astype(onp.float64) * aH                        # f(a) D(a) pi
    rms = float(onp.sqrt(onp.mean(ds ** 2)))
    s_z = onp.mod(pos[:, 2].astype(onp.float64) + ds, BOX)
    m = onp.abs(((s_z - zc + BOX / 2) % BOX) - BOX / 2) < dz / 2
    p = onp.clip(w[m].astype(onp.float64), 0.0, None)
    if p.sum() <= 0 or m.sum() == 0:
        return onp.empty((0, 3)), rms
    # with replacement: n_gal << n_slab, so duplicates are negligible and this avoids the
    # O(n) permutation numpy does for replace=False over tens of millions of candidates
    idx = rng.choice(p.size, size=n_gal, replace=True, p=p / p.sum())
    out = onp.empty((n_gal, 3))
    out[:, 0] = pos[m, 0][idx]
    out[:, 1] = pos[m, 1][idx]
    out[:, 2] = s_z[m][idx]
    return out, rms


def build_panels(cosmo, dL, aH, rng, label):
    pos, vlos, w = (forward_state_openbc if OPENBC else forward_state)(cosmo, dL)
    zc = BOX / 2.0
    rho = matter_slab(pos, zc, SLAB)
    gal, rms = sample_galaxies(pos, vlos, w, aH, rng, zc, SLAB)
    print(f"    {label}: {len(pos)/1e6:.1f}M particles, RSD rms displacement = {rms:.2f} Mpc/h, "
          f"{len(gal)} galaxies drawn in the {SLAB:.0f} Mpc/h redshift-space slab", flush=True)
    del pos, vlos, w
    return rho, gal, rms


def main():
    truth_p, fit_p = sys.argv[1], sys.argv[2]
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("../results/galaxy_frame.png")
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    aH, fgrow = rsd_factor(cosmo, 1.0)
    print(f"    RSD: f(a=1) = {fgrow:.4f}, factor f*D = {aH:.4f}  "
          f"(expect an RMS displacement of a few Mpc/h below)", flush=True)
    rng = onp.random.default_rng(SEED)

    dL_t = onp.load(truth_p).astype(onp.float64)
    dL_f = onp.load(fit_p).astype(onp.float64)
    # THE FIT ONLY, and in real space. The target is left untouched on purpose: smoothing both
    # would hide how much small-scale power the reconstruction is actually missing, which is the
    # main thing the comparison is for. Applied to delta_IC BEFORE the forward pass so that the
    # IC panel, the z=0 density and the galaxy catalogue all inherit the same treatment rather
    # than the density being smoothed while the tracers are not.
    # REAL-SPACE taper matched to the band limit. The MAP zeroes every mode above `k_max`
    # exactly (measured `P_fit/P_true = 0.0000` above `k = 0.32`), and a hard spectral edge is
    # the Gibbs condition -- that is the ringing. Smoothing it away in k-space would be another
    # sharp multiplication in the domain that caused it; a compact, Hann-tapered real-space
    # kernel has no sharp edge in either domain. The radius is tied to the band the fit was
    # actually constrained on: `R = pi / k_max`, the half-wavelength of the highest mode the
    # likelihood could see, so the taper removes exactly what the data never constrained.
    _R = FIT_SMOOTH if FIT_SMOOTH > 0 else (onp.pi / K_MAX_SM if K_MAX_SM > 0 else 0.0)
    if _R > 0:
        print(f"    FIT taper: R = {_R:.1f} Mpc/h"
              + (f"  (= pi / k_max, k_max = {K_MAX_SM:.4f})" if K_MAX_SM > 0 else "")
              + "  -- real-space Hann, the TARGET is untouched", flush=True)
        dL_f = taper_smooth(dL_f, _R, BOX / RES)
    # SAME SLAB as the other two columns, not a single cell-thick plane. One 3.9 Mpc/h cell of a
    # 256^3 IC is dominated by its own smallest scales and reads as white noise on the page; the
    # slab average is the "classic" overdensity map and, more importantly, makes all three
    # columns describe the identical volume so the eye can carry structure across the row.
    k0, k1 = slab_bounds(BOX / 2.0, SLAB)
    ic_t, ic_f = dL_t[:, :, k0:k1].mean(axis=2), dL_f[:, :, k0:k1].mean(axis=2)
    # A mild transverse smoothing is what makes an IC panel read as the familiar overdensity map
    # rather than as grain: the slab mean suppresses small scales ALONG the line of sight only,
    # and at dx = 3.9 Mpc/h there is still a great deal of transverse small-scale power. Applied
    # identically to both rows so the comparison stays fair. GR_ICSMOOTH=0 disables it.
    if IC_SMOOTH > 0:
        from scipy.ndimage import gaussian_filter
        sig = IC_SMOOTH / (BOX / RES)
        ic_t, ic_f = gaussian_filter(ic_t, sig, mode="wrap"), gaussian_filter(ic_f, sig,
                                                                             mode="wrap")
    rho_t, gal_t, rms_t = build_panels(cosmo, dL_t, aH, rng, "target")
    rho_f, gal_f, rms_f = build_panels(cosmo, dL_f, aH, rng, "fit")

    lo, hi = (0, BOX) if ZOOM <= 0 else (BOX / 2 - ZOOM / 2, BOX / 2 + ZOOM / 2)
    ext = [0, BOX, 0, BOX]
    lg = lambda a: onp.log10(onp.maximum(a, 1e-3))
    ic_lo, ic_hi = IC_LIM
    dlo, dhi = onp.log10(RHO_LIM[0]), onp.log10(RHO_LIM[1])

    # explicit geometry: equal square panels, colorbars in their own strip underneath, so
    # nothing collides with a tick label (the first version overlapped both)
    dpi, pin = 170, 2.85
    L, R, T, B, GX, GY, CB = 0.78, 0.22, 0.62, 1.35, 0.16, 0.16, 0.20
    FW = L + R + 2 * GX + 3 * pin
    FH = T + B + GY + 2 * pin
    fig = plt.figure(figsize=(FW, FH), dpi=dpi)
    rows = [("TARGET", ic_t, rho_t, gal_t, rms_t), ("FIT", ic_f, rho_f, gal_f, rms_f)]
    axes = [[None] * 3, [None] * 3]
    for r, (nm, ic, rho, gal, rms) in enumerate(rows):
        yy = (B + (1 - r) * (pin + GY)) / FH
        for c in range(3):
            a = fig.add_axes([(L + c * (pin + GX)) / FW, yy, pin / FW, pin / FH])
            axes[r][c] = a
            if c == 0:
                im0 = a.imshow(ic.T, origin="lower", cmap="RdBu_r", vmin=ic_lo, vmax=ic_hi,
                               extent=ext, interpolation="none", aspect="equal")
            elif c == 1:
                im1 = a.imshow(lg(rho).T, origin="lower", cmap=DENS_CMAP, vmin=dlo, vmax=dhi,
                               extent=ext, interpolation="none", aspect="equal")
            else:
                a.scatter(gal[:, 0], gal[:, 1], s=1.1, c="k", marker="o",
                          linewidths=0, alpha=0.7)
                a.set_facecolor("white")
            a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
            tk = [t for t in (0, 200, 400, 600, 800, 1000) if lo - 1e-9 <= t <= hi + 1e-9]
            a.set_xticks(tk); a.set_yticks(tk)
            if r == 0:
                a.set_title([r"initial conditions  $\delta_{\rm IC}$",
                             r"$z=0$ matter density  $\rho/\bar\rho$",
                             r"galaxies in redshift space"][c], fontsize=10, pad=6)
                a.set_xticklabels([])
            else:
                a.set_xticklabels([f"{t/1000:g}" for t in tk])
                a.set_xlabel(r"$x\;[h^{-1}\mathrm{Gpc}]$", labelpad=2)
            a.set_yticklabels([])
            if c == 0:
                a.text(-0.055, 0.5, nm, transform=a.transAxes, rotation=90, va="center",
                       ha="center", fontsize=12, weight="bold", color="0.15")

    for c, (im, lab) in enumerate(((im0, r"$\delta_{\rm IC}$  (slab mean)"),
                                   (im1, r"$\rho/\bar\rho$"))):
        cax = fig.add_axes([(L + c * (pin + GX)) / FW, 0.30 / FH, pin / FW, CB / FH])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        if c == 0:
            cb.set_ticks([-1.0, 0.0, 1.0])
        else:
            cb.set_ticks([-1.0, 0.0, 1.0])
            cb.set_ticklabels(["0.1", "1", "10"])
        cb.set_label(lab, fontsize=9)
    fig.text(0.5, 1 - 0.16 / FH,
             f"{RES}" + r"$^3$ over " + f"{BOX:.0f}" + r" $h^{-1}$Mpc   |   slab "
             f"{SLAB:.0f}" + r" $h^{-1}$Mpc, line of sight $\hat z$   |   HEFT bias  " +
             ", ".join(f"{k}={v}" for k, v in CA.BIAS.items()) +
             (f"   |   FIT tapered $R={_R:.0f}$" + r" $h^{-1}$Mpc (real space)"
              if _R > 0 else "") + ("   |   OPEN BC" if OPENBC else "   |   periodic patches"),
             ha="center", va="top", fontsize=9.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"    wrote {out}", flush=True)


if __name__ == "__main__":
    main()
