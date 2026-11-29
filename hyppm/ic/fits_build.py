"""Build the FFT-free IC kernel fits for ANY grid spacing and spectrum (2026-11-16; before: one pickle on scratch, dx = 1.953125,
Eisenstein-Hu, built by investigations/lightcone_big.fits from the ledger's G1_profile row).

    F = build(dx, pk)      -> dict(spec, cd, cp, pspec, c2, ttaps, dtaps, meta)       (the layout fftfree_ic_chunked.load_fits returns)
    F = cached(dx, tag, pk_fn)                                                         (pickle per (dx, spectrum tag) under IC_FITS_DIR)

The recipe is the gated one (tests/gates/g1_profile.py, g6.py, g10.py), with every length expressed in CELLS so it carries to
another spacing: the hand-off wavenumbers K_A = 0.25, K_TIGHT = 0.45 h/Mpc of dx = 1.953125 are 0.155 / 0.280 of the Nyquist
frequency, and the coarse kernel's knot spacing / screening length scale with the cell. The coarse kernel RADIUS stays physical
(200 Mpc/h: it carries the BAO feature). The fit errors are returned in F["meta"] and must be looked at: a fit is only as good as its
own numbers (gates G1 / G5 criteria: fine err_tight <= 5e-4, coarse dir-avg ~1e-4).
"""
from __future__ import annotations

from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import os
import pickle
import time
from pathlib import Path

import numpy as onp

DX0 = 1000.0 / 512
from hyppm import _data  # noqa: E402
FITS_DIR = Path(ENV.get("IC_FITS_DIR", str(_data.scratch() / "hyppm_runs" / "diffpm_ic_fits")))


def dewiggle(pk, sigma_lnk=0.25, k_lo=1e-4, k_hi=200.0, n=4096):
    """the broadband (no-wiggle) version of a spectrum: ln P smoothed with a Gaussian in ln k after dividing out a smooth power-law
    trend segment by segment (so the turnover is not flattened). Returned as a callable. Used ONLY as the fine operator's fit target:
    a sum of centred Gaussians cannot follow the BAO oscillation (a direct fit to a CAMB spectrum needs 18 kernels and a 41-cell halo
    instead of 6-8 and 29, measured 2026-11-16), so the fine level is fitted to the broadband and the coarse level -- which is fitted to
    (true target - fine operator) on its whole Brillouin zone and has the tabulated radial kernel -- carries the oscillation below its
    Nyquist frequency. What is lost is the oscillation ABOVE the coarse Nyquist; build() measures it (meta["wiggle_resid"])."""
    lk = onp.linspace(onp.log(k_lo), onp.log(k_hi), n)
    lp = onp.log(pk(onp.exp(lk)))
    d = lk[1] - lk[0]
    m = int(onp.ceil(4 * sigma_lnk / d))
    w = onp.exp(-0.5 * (onp.arange(-m, m + 1) * d / sigma_lnk) ** 2)
    w /= w.sum()
    # smooth the deviation from a wide running quadratic (itself a heavily smoothed curve), so only the oscillation is removed
    base = onp.convolve(onp.pad(lp, m * 4, mode="edge"), onp.repeat(w, 1), mode="same")[m * 4:-m * 4]
    sm = base + onp.convolve(onp.pad(lp - base, m, mode="edge"), w, mode="same")[m:-m]

    def pks(k):
        return onp.exp(onp.interp(onp.log(onp.maximum(onp.asarray(k, float), k_lo)), lk, sm))
    return pks


K_S_IR0 = 0.03                                             # the IR split at dx = 1.953125 (IR3 / IR4): 0.3 of the IR lattice's Nyquist


def build3(dx, pk, verbose=True, ir=False, ks0=None, ir_lev=2):
    """the THREE-level fits (baolevel.py): fine Gaussians + coarse level fitted to the BROADBAND spectrum, and the BAO level's two
    kernels at 7.8125 Mpc/h fitted to the oscillation. Same layout as build() plus F["bao"] = dict(d, p, levels, rank)."""
    from . import baolevel as bl
    sp = bl.split(pk, dewiggle(pk))
    F = build(dx, sp["pk_bb"], verbose, pk_fine=sp["pk_bb"], ir=ir, ks0=ks0, ir_lev=ir_lev)     # the IR level carries the BROADBAND's long band
    L = bl.levels_for(dx)
    _pb = ENV.get("IC_BAO_PASSBAND", "1") == "1"
    bd = bl.fit_kernel("delta", sp, pk, dx, 2 ** L, passband=_pb)
    bp = bl.fit_kernel("phi", sp, pk, dx, 2 ** L, passband=_pb)
    F["bao"] = dict(d=bd, p=bp, levels=L, rank=12)
    kq = onp.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4])
    F["meta"].update(levels=3, bao=dict(levels=L, h=bl.H_BAO, kernel=list(bd.kernel.shape), fit_err_delta=[bd.fit_err, bd.fit_err_all_dirs],
                                        fit_err_phi=[bp.fit_err, bp.fit_err_all_dirs],
                                        t_bao_over_T=[(float(k_), float(sp["t_bao"](k_) / onp.sqrt(pk(k_)))) for k_ in kq],
                                        broadband_over_true_minus_1=[(float(k_), float(sp["pk_bb"](k_) / pk(k_) - 1)) for k_ in kq]))
    if verbose:
        print(f"[fits] dx {dx:.4f} BAO level: {L} coif3 level(s) to {bl.H_BAO} Mpc/h, kernel {bd.kernel.shape}; fit err (dir-avg / all "
              f"dirs, relative to the FULL target) delta {bd.fit_err:.1e} / {bd.fit_err_all_dirs:.1e}, phi {bp.fit_err:.1e} / "
              f"{bp.fit_err_all_dirs:.1e}; T_bao / T at k = 0.02 / 0.05 / 0.1 / 0.2 / 0.3: "
              + " / ".join(f"{sp['t_bao'](k_) / onp.sqrt(pk(k_)):+.4f}" for k_ in (0.02, 0.05, 0.1, 0.2, 0.3)), flush=True)
    return F


def build(dx, pk, verbose=True, pk_fine=None, ir=False, ks0=None, ir_lev=2):
    """pk: the TRUE target spectrum (callable, a = 1). pk_fine: the fine operator's fit target (default: pk itself if it is smooth --
    judged by the direct fit staying within the production halo -- else its de-wiggled broadband)."""
    from . import gauss_fit as gf, sepconv as sc, multilevel as ml, lpt2, synthesis as sy
    s = DX0 / dx                                           # wavenumbers scale with 1 / dx
    KN = onp.pi / dx
    K_HI, K_A, K_TIGHT = 0.65 * KN, 0.25 * s, 0.45 * s
    t0 = time.time()
    meta = dict(dx=dx, k_a=K_A, k_tight=K_TIGHT, k_hi=K_HI, fine={})
    fits = {}
    pkf = pk_fine if pk_fine is not None else dewiggle(pk)
    meta["fine_target"] = "given" if pk_fine is not None else "dewiggled broadband of the target (sigma_lnk 0.25)"
    kq = onp.geomspace(K_A, K_HI, 400)
    meta["broadband_over_target_minus_1"] = [float(onp.max(onp.abs(pkf(kq[kq > kc]) / pk(kq[kq > kc]) - 1))) for kc in (K_A, onp.pi / (4 * dx))]
    for kind, smin in (("delta", 0.4), ("phi", 0.6)):
        r = gf.fit_operator(kind, K_A, K_HI, dx, pkf, nonneg=True, sigma_min_h=smin, sigma_max=4 / K_A, kband=K_HI, trunc=5.0,
                            k_tight=K_TIGHT, w_low=0.1, tol=5e-4, prune=True, n_dir=48)
        fits[kind] = r
        meta["fine"][kind] = dict(M=int(r.M), err_tight=float(r.extra["err_tight"]), err_loose=float(r.extra["err_loose"]),
                                  err_all_dirs=float(r.err_all), sigmas_h=(r.sigmas / dx).tolist(), coeffs=r.coeffs.tolist())
        if verbose:
            print(f"[fits] dx {dx:.4f} fine {kind}: M = {r.M}, err(k >= {K_TIGHT:.3f}) {r.extra['err_tight']:.2e}, "
                  f"err([{K_A:.3f}, {K_TIGHT:.3f}]) {r.extra['err_loose']:.2e}, sigma_max {r.sigma_max / dx:.2f} h", flush=True)
    fd, fp = fits["delta"], fits["phi"]
    # what the two-level operator cannot represent: the fine operator against the TRUE target above the coarse Nyquist (per direction)
    kcn = onp.pi / (4 * dx)
    kk = onp.geomspace(kcn, K_HI, 200)
    dirs = gf.fibonacci_dirs(24)
    td, tp = gf.targets(kk, dx, pk)
    Rd = onp.stack([gf.eval_R(onp.abs(kk[:, None] * dv[None, :]), fd) for dv in dirs], 1)
    Rp = onp.stack([gf.eval_R(onp.abs(kk[:, None] * dv[None, :]), fp) for dv in dirs], 1)
    meta["wiggle_resid"] = dict(k_coarse_nyq=float(kcn),
                                delta_max_T=float(onp.max(onp.abs(Rd.mean(1) / td - 1))), phi_max_T=float(onp.max(onp.abs(Rp.mean(1) / tp - 1))),
                                delta_by_k=[(float(k_), float(v)) for k_, v in zip(kk[::20], (Rd.mean(1) / td - 1)[::20])])
    if verbose:
        print(f"[fits] dx {dx:.4f}: fine operator vs the TRUE target above the coarse Nyquist ({kcn:.3f}): max |R / T - 1| delta "
              f"{meta['wiggle_resid']['delta_max_T']:.2e}, phi {meta['wiggle_resid']['phi_max_T']:.2e} (in T; x2 in power)", flush=True)
    spec = sc.make_spec(fd, fp)
    co = dict(rmax=200.0, dr=6.0 / s, screen_min=5.0 / s, poles_per_decade=3, corner_weight=0.3, k_max=onp.pi / (4 * dx))
    f2 = lpt2.fit_poisson(dx, k_a=0.25 * s, k_tight=0.45 * s)
    if ir:
        # the IR level (irlevel.py; tag "..._ir", 2026-11-20): the coarse level is refitted to the BAND T (1 - S) - R with poles
        # screened only out to 3 / k_s at 5 per decade (IR3: 3 per decade fails the lowest shell), and T S goes to one FFT at 16 dx.
        from . import irlevel as il
        ks = (K_S_IR0 if ks0 is None else ks0) * s
        cob = dict(co, poles_per_decade=5)
        cd = il.fit_coarse_band("delta", fd, fp, pk, ks, order=int(ir), **cob)
        cp = il.fit_coarse_band("phi", fd, fp, pk, ks, order=int(ir), **cob)
        ir_rec = il.tabulate(il.IRSpec(h_fine=dx, k_s=ks, order=int(ir), levels_ir=int(ir_lev)), pk)
        # psi_2's coarse Poisson level gets the same split (2026-11-21: without it a nested box's psi_2 is wrong by 2.5e-3 .. 7.5e-3 of
        # its rms at any depth -- the inner box's own periodic 1 / k^2): band 1 / k^2 (1 - S), the long band by the IR FFT of the
        # restricted S2 (irlevel.make_on_coarse2). The spectrum does not enter.
        c2 = lpt2.fit_poisson_coarse(f2, pk, target_fn=lambda k_: lpt2.inv_lap_target(k_) * (1.0 - il.split_S(k_, ks, int(ir))),
                                     norm_fn=lpt2.inv_lap_target, s_min=(ks / 3.0) ** 2, poles_per_decade=5, dr=6.0 / s, screen_min=5.0 / s)
        ir_rec["c2_band"] = True
        meta["ir"] = dict(k_s=ks, h_ir=16 * dx, order=int(ir), poles=int(len(cd.poles)),
                          screening_mpc=[float(1 / onp.sqrt(cd.poles[0])), float(1 / onp.sqrt(cd.poles[-1]))])
    else:
        cd = ml.fit_coarse("delta", fd, fp, pk, **co)
        cp = ml.fit_coarse("phi", fd, fp, pk, **co)
    if not ir:
        c2 = lpt2.fit_poisson_coarse(f2, pk, dr=6.0 / s, screen_min=5.0 / s)   # (2026-11-21) basis / screening scaled with the tier, as cd / cp
    F = dict(spec=spec, cd=cd, cp=cp, pspec=lpt2.poisson_spec(f2), c2=c2, ttaps=lpt2.tidal_taps(dx),
             dtaps=sy.deriv_taps(dx, 0.5 * onp.pi / dx))
    if ir:
        F["ir"] = ir_rec
    meta.update(halo_fine=int(spec.halo), halo_psi2=int(F["pspec"].halo), coarse=dict(
        delta=[float(cd.fit_err), float(cd.fit_err_all_dirs)], phi=[float(cp.fit_err), float(cp.fit_err_all_dirs)],
        psi2=[float(c2.fit_err), float(c2.fit_err_all_dirs)], poles=int(len(cd.poles)), kernel=list(cd.kernel.shape)),
        build_s=time.time() - t0)
    if verbose:
        print(f"[fits] dx {dx:.4f}: fine halo {spec.halo}, psi_2 halo {F['pspec'].halo}; coarse fit err (dir-avg / all dirs) delta "
              f"{cd.fit_err:.1e} / {cd.fit_err_all_dirs:.1e}, phi {cp.fit_err:.1e} / {cp.fit_err_all_dirs:.1e}, psi_2 {c2.fit_err:.1e} / "
              f"{c2.fit_err_all_dirs:.1e}; kernel {cd.kernel.shape}; {time.time() - t0:.0f} s", flush=True)
    F["meta"] = meta
    return F


def path(dx, tag):
    return FITS_DIR / f"ic_fits_dx{dx:.6f}_{tag}.pkl"


def cached(dx, tag, pk_fn, verbose=True):
    """the fits of (dx, spectrum tag): loaded from IC_FITS_DIR or built (minutes on a CPU) and written atomically."""
    f = path(dx, tag)
    if f.exists():
        return pickle.load(open(f, "rb"))
    # tag "..._ir": + the IR level (band-refit coarse), Gaussian split; "..._ir2": the order-2 split (irlevel.split_S)
    # optional "_ksNNNN" after it: the split wavenumber at dx = 1.953125 in units of 1e-4 h/Mpc (default K_S_IR0 = 0.03 -> no suffix)
    import re as _re
    _m = _re.search(r"_ir(2?)(?:_ks(\d{4}))?(?:_l(\d))?$", tag)
    _ir = 0 if _m is None else (2 if _m.group(1) else 1)
    _base = tag if _m is None else tag[:_m.start()]
    _ks = None if (_m is None or _m.group(2) is None) else int(_m.group(2)) * 1e-4
    _kw = dict(ir=_ir) if _ks is None else dict(ir=_ir, ks0=_ks)
    if _m is not None and _m.group(3) is not None:
        _kw["ir_lev"] = int(_m.group(3))                                        # "_lN": coif3 levels coarse grid -> IR lattice
    F = (build3 if _base.endswith("_bao3") else build)(dx, pk_fn(), verbose, **_kw)   # "..._bao3": the BAO level
    F["meta"]["tag"] = tag
    FITS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    pickle.dump(F, open(tmp, "wb"))
    os.replace(tmp, f)
    return F
