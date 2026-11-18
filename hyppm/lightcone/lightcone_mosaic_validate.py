"""Validation and figures for `lightcone_mosaic.py` (curved-sky RSD, redshift evolution along the LOS).

All field-level checks compare two fields cut from the SAME cube (same crop, same Lagrangian
content), so the window and cosmic variance cancel in each ratio:

* growth:   P_lc,real(k) / P_z0(k) at k <= K_MAX  vs  < (D(a(r)) / D(1))^2 >  over the cube's cells;
* matter RSD (radial LOS): P0_s/P0_r and P2_s/P0_r (mu = khat . rhat_centre)  vs  Kaiser at f(z_c),
  and P2 with mu along the x-axis, which must fall to L2(cos theta_c) of the radial value if the
  displacement is radial, not along a grid axis;
* galaxies: b = P_gm / P_mm (real space), beta = f / b, and the galaxy Kaiser ratios;
* per particle: s - x is radial with length a D'(a) (pi . rhat) exactly;
* tracer evolution: galaxy-to-matter ratio and bias against r, evolved vs the z = 0 tracer.
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import json
import sys
from pathlib import Path

import numpy as onp

pass  # (sys.path self-insert removed on promotion into hyppm, 2026-10-01)
from hyppm.lightcone import lightcone_mosaic as LM

K_MAX = 0.06
K_FIT = float(ENV.get("LC_KFIT", 0.08))
KB = onp.array([0.015, 0.03, 0.045, 0.06, 0.08, 0.10])
NCUBE = 160


def _tables():
    import os
    ENV.setdefault("JAX_PLATFORMS", "cpu")
    jax, jnp, M = LM._jax()
    cosmo = M.hc.build_cosmo()
    return LM.tables(cosmo, M)


def _kgrid(n, dx):
    k = 2 * onp.pi * onp.fft.fftfreq(n, dx)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, dx)
    KX, KY, KZ = onp.meshgrid(k, k, kz, indexing="ij")
    return KX, KY, KZ


def _cube(glob, c0):
    return onp.asarray(glob[c0[0]:c0[0] + NCUBE, c0[1]:c0[1] + NCUBE, c0[2]:c0[2] + NCUBE], dtype=onp.float64)


def _contrast(a):
    return a / a.mean() - 1.0


def cubes():
    dx = LM.DX()
    obs = LM.obs_global()
    out = []
    for r in (400, 700, 1000, 1300, 1600, 1900, 2200, 2500):
        for th in (20.0, 45.0, 70.0):
            c = obs + r * onp.array([onp.cos(onp.radians(th)), onp.sin(onp.radians(th)), 0.0])
            lo = onp.round(c / dx - NCUBE / 2).astype(int)
            if lo.min() < 0 or lo[0] + NCUBE > LM.NX or lo[1] + NCUBE > LM.NY or lo[2] + NCUBE > LM.NZ:
                continue
            out.append(dict(r=r, theta=th, lo=lo.tolist(), centre=((lo + NCUBE / 2) * dx).tolist()))
    return out


def validate():
    T = _tables()
    dx = LM.DX()
    obs = LM.obs_global()
    G = {f: onp.load(LM.OUT / f"glob_{f}.npy", mmap_mode="r") for f in LM.FIELDS}
    KX, KY, KZ = _kgrid(NCUBE, dx)
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    wH = onp.full(K.shape, 2.0)
    wH[..., 0] = 1.0
    wH[..., -1] = 1.0
    kh = [k / onp.where(K > 0, K, 1) for k in (KX, KY, KZ)]
    bins = [(K >= lo) & (K < hi) for lo, hi in zip(KB[:-1], KB[1:])]
    band = (K >= KB[0]) & (K < K_MAX)
    fband = (K >= KB[0]) & (K < K_FIT)
    L2 = lambda mu: 0.5 * (3 * mu ** 2 - 1)
    ic = onp.arange(NCUBE) + 0.5
    rows = []
    for cb in cubes():
        lo = onp.asarray(cb["lo"])
        F = {f: onp.fft.rfftn(_contrast(_cube(G[f], lo))) for f in LM.FIELDS}
        rc = onp.asarray(cb["centre"]) - obs
        rhat = rc / onp.linalg.norm(rc)
        mu_r = sum(k * h for k, h in zip(kh, rhat))
        mu_x = kh[0]
        P = lambda a, b=None, w=1.0: float((wH * w * (F[a] * onp.conj(F[b or a])).real)[band].sum())
        # growth: cell-by-cell D^2 over the cube
        X, Y, Z = onp.meshgrid(*[(lo[i] + ic) * dx - obs[i] for i in range(3)], indexing="ij", sparse=True)
        rr = onp.sqrt(X ** 2 + Y ** 2 + Z ** 2)
        a_cell = onp.interp(rr, T["r"][::-1], T["a"][::-1])
        D_cell = onp.interp(a_cell, T["a"], T["D"]) / T["D1"]
        a_c = float(onp.interp(onp.linalg.norm(rc), T["r"][::-1], T["a"][::-1]))
        f_c = float(onp.interp(a_c, T["a"], T["f"]))
        P0r, P0s = P("m_lc_real"), P("m_lc_rsd")
        P2s_r, P2s_x = 5 * P("m_lc_rsd", w=L2(mu_r)), 5 * P("m_lc_rsd", w=L2(mu_x))
        Pgg_r, Pgm_r = P("g_evo_real"), P("g_evo_real", "m_lc_real")
        b = Pgm_r / P0r
        beta = f_c / b
        row = dict(cb, z=1 / a_c - 1, f=f_c,
                   growth_meas=P0r / P("m_z0"), growth_pred=float((D_cell ** 2).mean()),
                   P0s_P0r=P0s / P0r, kaiser0=1 + 2 * f_c / 3 + f_c ** 2 / 5,
                   P2s_P0r_radial=P2s_r / P0r, kaiser2=4 * f_c / 3 + 4 * f_c ** 2 / 7,
                   P2s_P0r_xaxis=P2s_x / P0r, L2_theta=float(L2(abs(rhat[0]))),
                   b_gal=b, r_gm=Pgm_r / onp.sqrt(Pgg_r * P0r), beta=beta,
                   g_P0s_P0r=P("g_evo_rsd") / Pgg_r, g_kaiser0=1 + 2 * beta / 3 + beta ** 2 / 5,
                   g_P2s_P0r=5 * P("g_evo_rsd", w=L2(mu_r)) / Pgg_r, g_kaiser2=4 * beta / 3 + 4 * beta ** 2 / 7,
                   b_gal_z0tracer=P("g_z0_real", "m_lc_real") / P0r)
        # FIELD-LEVEL Kaiser fit, mode by mode in the same cube (sample variance cancels):
        # delta_s - delta_r = f mu^2 delta_r  =>  f_fit = sum Re(mu^2 d_r^* (d_s - d_r)) / sum mu^4 |d_r|^2
        fit = lambda s_, r_, mu: float((wH * (mu ** 2 * onp.conj(F[r_]) * (F[s_] - F[r_])).real)[fband].sum()
                                       / (wH * mu ** 4 * onp.abs(F[r_]) ** 2)[fband].sum())
        row.update(f_fit_radial=fit("m_lc_rsd", "m_lc_real", mu_r), f_fit_xaxis=fit("m_lc_rsd", "m_lc_real", mu_x),
                   beta_fit_radial=fit("g_evo_rsd", "g_evo_real", mu_r))
        print(f"      field-level fit (k<{K_FIT}): f radial {row['f_fit_radial']:.3f}  x-axis {row['f_fit_xaxis']:.3f}"
              f"  theory f {f_c:.3f} | beta radial {row['beta_fit_radial']:.3f}  f/b {beta:.3f}", flush=True)
        rows.append(row)
        print(f"r {cb['r']:5d} th {cb['theta']:4.0f} z {row['z']:.2f} f {f_c:.3f} | growth {row['growth_meas']:.3f} "
              f"pred {row['growth_pred']:.3f} | P0s/P0r {row['P0s_P0r']:.3f} K {row['kaiser0']:.3f} | "
              f"P2 rad {row['P2s_P0r_radial']:.3f} K {row['kaiser2']:.3f} x-axis {row['P2s_P0r_xaxis']:.3f} "
              f"(K*L2 {row['kaiser2']*row['L2_theta']:.3f}) | b {b:.2f} (z0 tracer {row['b_gal_z0tracer']:.2f}) "
              f"gP0 {row['g_P0s_P0r']:.3f} K {row['g_kaiser0']:.3f}", flush=True)

    # per-particle RSD geometry
    part = []
    for cx in range(LM.NCH):
        for cy in range(LM.NCH):
            d = onp.load(LM.OUT / f"sub_{cx}{cy}.npz")
            xl, s, pl, Dl = d["xl"].astype(onp.float64), d["s"].astype(onp.float64), d["pl"], d["Dl"]
            rv = xl - obs
            rh = rv / onp.linalg.norm(rv, axis=-1, keepdims=True)
            disp = s - xl
            a_l = onp.interp(Dl, T["D"], T["a"])
            pred = onp.interp(Dl, T["D"], T["aDp"]) * (pl * rh).sum(-1)
            rad = (disp * rh).sum(-1)
            trans = onp.linalg.norm(disp - rad[:, None] * rh, axis=-1)
            part.append(dict(chunk=f"{cx}{cy}", n=len(Dl), max_abs_rad_err=float(onp.abs(rad - pred).max()),
                             rms_disp=float(onp.sqrt((rad ** 2).mean())),
                             max_transverse=float(trans.max()),
                             z_range=[float(1 / a_l.max() - 1), float(1 / a_l.min() - 1)]))
            print("particles", part[-1], flush=True)

    # tracer abundance and matter along r (full box, radial shells)
    nb = 30
    redges = onp.linspace(0, 2900, nb + 1)
    acc = {f: onp.zeros(nb) for f in ("m_lc_real", "g_evo_real", "g_z0_real")}
    cnt = onp.zeros(nb)
    x = (onp.arange(LM.NX) + 0.5) * dx - obs[0]
    y = (onp.arange(LM.NY) + 0.5) * dx - obs[1]
    z = (onp.arange(LM.NZ) + 0.5) * dx - obs[2]
    for i0 in range(0, LM.NX, 64):
        X, Y, Z = onp.meshgrid(x[i0:i0 + 64], y, z, indexing="ij", sparse=True)
        rb = onp.digitize(onp.sqrt(X ** 2 + Y ** 2 + Z ** 2), redges) - 1
        rb = onp.broadcast_to(rb, (len(x[i0:i0 + 64]), LM.NY, LM.NZ)).ravel()
        ok = (rb >= 0) & (rb < nb)
        cnt += onp.bincount(rb[ok], minlength=nb)[:nb]
        for f in acc:
            acc[f] += onp.bincount(rb[ok], weights=onp.asarray(G[f][i0:i0 + 64]).ravel()[ok], minlength=nb)[:nb]
    rmid = 0.5 * (redges[1:] + redges[:-1])
    zmid = 1 / onp.interp(rmid, T["r"][::-1], T["a"][::-1]) - 1
    shells = dict(r=rmid.tolist(), z=zmid.tolist(), cells=cnt.tolist(),
                  matter_mean=(acc["m_lc_real"] / onp.maximum(cnt, 1)).tolist(),
                  gal_evo_per_matter=(acc["g_evo_real"] / onp.maximum(acc["m_lc_real"], 1e-30)).tolist(),
                  gal_z0_per_matter=(acc["g_z0_real"] / onp.maximum(acc["m_lc_real"], 1e-30)).tolist())
    json.dump(dict(k_max=K_MAX, ncube=NCUBE, cubes=rows, particles=part, shells=shells),
              open(LM.REPO / "results" / "lightcone_mosaic_validation.json", "w"), indent=1)
    print("wrote results/lightcone_mosaic_validation.json", flush=True)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    from hyppm.balance_cmaps import balance_blue, balance_red
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 12, "axes.labelsize": 13,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                         "ytick.right": True})
    T = _tables()
    dx = LM.DX()
    obs = LM.obs_global()
    V = json.load(open(LM.REPO / "results" / "lightcone_mosaic_validation.json"))
    zc = int(round(obs[2] / dx))
    slab = lambda f: onp.asarray(onp.load(LM.OUT / f"glob_{f}.npy", mmap_mode="r")[:, :, zc - 2:zc + 3]).mean(-1)
    fig = plt.figure(figsize=(17, 13.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.28, wspace=0.45)
    ext = [0, LM.NX * dx, 0, LM.NY * dx]
    arcs = [(zz, float(onp.interp(1 / (1 + zz), T["a"], T["r"]))) for zz in (0.25, 0.5, 0.75, 1.0)]
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    for ax, f, cmap, lab in ((axA, "m_lc_rsd", balance_red().reversed().to_mpl(), r"Dark Matter  $\rho/\bar\rho$"),
                             (axB, "g_evo_rsd", balance_blue().to_mpl(), r"Galaxies  $\delta_g$")):
        a = slab(f)
        a = gaussian_filter(a / a.mean(), 1.0)
        im = ax.imshow(onp.arcsinh(a.T), origin="lower", extent=ext, cmap=cmap,
                       vmin=0, vmax=onp.arcsinh(10), interpolation="nearest")
        for zz, rz in arcs:
            t = onp.linspace(0, onp.pi / 2, 200)
            ax.plot(rz * onp.cos(t), rz * onp.sin(t), color="0.85", lw=0.9, ls="--")
            if rz < LM.NX * dx:
                ax.text(rz * 0.97, 25, f"$z={zz:g}$", color="0.9", fontsize=10, ha="right")
        ax.set_xlim(0, LM.NX * dx)
        ax.set_ylim(0, LM.NY * dx)
        ax.set_xlabel(r"$x$  [$h^{-1}$Mpc]")
        ax.set_ylabel(r"$y$  [$h^{-1}$Mpc]")
        ax.set_title(lab)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_ticks(onp.arcsinh([0, 1, 3, 10]))
        cb.set_ticklabels(["0", "1", "3", "10"])
    # tracer evolution along r
    axC = fig.add_subplot(gs[0, 2])
    S = V["shells"]
    r = onp.asarray(S["r"])
    ok = onp.asarray(S["cells"]) > 1e4
    axC.plot(r[ok], onp.asarray(S["gal_evo_per_matter"])[ok] / onp.asarray(S["gal_z0_per_matter"])[ok][0],
             color="#2a78d6", lw=2, label="collapse tracer evolved with $D(a)$")
    axC.plot(r[ok], onp.asarray(S["gal_z0_per_matter"])[ok] / onp.asarray(S["gal_z0_per_matter"])[ok][0],
             color="#eb6834", lw=2, ls="--", label="$z=0$ tracer everywhere")
    axC.set_xlabel(r"comoving distance $r$ [$h^{-1}$Mpc]")
    axC.set_ylabel("galaxies per unit mass (normalised)")
    sec = axC.secondary_xaxis("top", functions=(lambda x: onp.interp(x, T["r"][::-1], 1 / T["a"][::-1] - 1),
                                                 lambda zz: onp.interp(zz, (1 / T["a"] - 1)[::-1], T["r"][::-1])))
    sec.set_xlabel("$z$")
    axC.legend(frameon=False, fontsize=10)
    cubes = V["cubes"]
    rr = onp.array([c["r"] for c in cubes])
    # growth
    axD = fig.add_subplot(gs[1, 0])
    axD.scatter(rr, [c["growth_meas"] for c in cubes], s=22, color="#2a78d6", label="measured, $P_{\\rm lc}/P_{z=0}$")
    rs = onp.linspace(200, 2700, 200)
    axD.plot(rs, (onp.interp(onp.interp(rs, T["r"][::-1], T["a"][::-1]), T["a"], T["D"]) / T["D1"]) ** 2, "k-",
             lw=1.5, label="$D^2(a(r))$ (linear theory)")
    axD.set_xlabel(r"cube distance $r$ [$h^{-1}$Mpc]")
    axD.set_ylabel(f"growth, $k<{K_MAX}$")
    axD.legend(frameon=False, fontsize=10)
    # matter RSD: field-level Kaiser fit, radial vs x-axis LOS
    axE = fig.add_subplot(gs[1, 1])
    f = onp.array([c["f"] for c in cubes])
    th = onp.array([c["theta"] for c in cubes])
    ff = onp.linspace(0.55, 0.95, 10)
    axE.plot(ff, ff, "k-", lw=1.2, label=r"$f_{\rm fit}=f(z)$")
    sc_ = axE.scatter(f, [c["f_fit_radial"] for c in cubes], c=th, cmap="viridis", s=34, marker="o",
                      label="radial LOS (curved sky)")
    axE.scatter(f, [c["f_fit_xaxis"] for c in cubes], c=th, cmap="viridis", s=34, marker="x", label="$x$-axis LOS")
    fig.colorbar(sc_, ax=axE, fraction=0.046, pad=0.02, label=r"cube angle $\theta$ from $\hat x$ [deg]")
    axE.set_xlabel("$f(z)$ at the cube (linear theory)")
    axE.set_ylabel(f"$f$ fitted mode by mode, $k<{K_FIT}$")
    axE.set_title(r"matter: $\delta_s-\delta_r=f\mu^2\delta_r$", fontsize=11)
    axE.legend(frameon=False, fontsize=9, loc="upper left")
    # galaxy RSD
    axF = fig.add_subplot(gs[1, 2])
    beta = onp.array([c["beta"] for c in cubes])
    bb = onp.linspace(0.15, 0.4, 10)
    axF.plot(bb, bb, "k-", lw=1.2, label=r"$\beta_{\rm fit}=f/b$")
    axF.scatter(beta, [c["beta_fit_radial"] for c in cubes], c=rr, cmap="viridis", s=34)
    axF.set_xlabel(r"$f/b$  ($b=P_{gm}/P_{mm}$, real space)")
    axF.set_ylabel(r"$\beta$ fitted mode by mode (radial LOS)")
    axF.set_title("galaxies, collapse tracer evolved with $D(a)$, radial FoG", fontsize=11)
    axF.legend(frameon=False, fontsize=9, loc="upper left")
    out = LM.REPO / "results" / "lightcone_mosaic_2gpc.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)
