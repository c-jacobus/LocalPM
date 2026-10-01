"""Redshift space and Fingers of God: every method against the same ground truth, plus the slabs
the real-space/redshift-space slice figure needs.

Ground truth is Quijote's OWN z=0 data, not the forward model's: halo member particles (FoF,
N >= N_MIN) at their real positions, and at their redshift-space positions using Quijote's own
velocities. Members rather than halo centres BECAUSE the question is FoG -- a catalogue of halo
CENTRES has no intra-halo dispersion by construction and therefore no Fingers of God at all. Both
are built, and their difference isolates FoG exactly.

The forward model supplies `Psi` and `pi` from the PM run. `hs_fog_dispersion` measured what that
buys: the PM carries only 36-68% of the true intra-halo dispersion, worst at low mass. So the
redshift-space arms must ADD the missing width, and the two methods can only add it in the ways
their own structure allows:

  * HEFT has no mass label, so it can add exactly ONE global width. It is given the best one, by
    scanning and taking the minimum `P_err` -- a deliberately generous baseline.
  * The collapse surrogate knows each level's mass, so it adds a per-level width
    `sigma_add(M_l)^2 = sigma_true(M_l)^2 - sigma_PM(M_l)^2`, in quadrature, from the MEASURED
    table -- no free parameter.

Implementation note, because it looks like a shortcut and is not: the added width is CONSTANT
within a level, and convolution commutes with deposit for a constant kernel, so smearing each
site along the line of sight is EXACTLY a multiply by `exp(-k_z^2 sigma^2 / 2)` on that level's
already-deposited field. That is an identity, not an approximation, and it is what makes scanning
HEFT's width free. A differentiable forward model would instead use the real-space Gauss-Hermite
quadrature deposit (`halo_surrogate._deposit_level`), which is the same operator; this offline
comparison has no reason to pay for it.

Env: HS_REAL, HS_CENTROID, HS_PEAKW, HS_NMIN, HS_RES.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
from hyppm.dispersion import rsd_shift_from_pi
from hs_c1_s1 import halo_table, periodic_mean
from hs_s2_headtohead import (deposit, as_contrast, rfft_c, kgrid, hermitian_weight,
                              band_balanced_weight, fit_and_score, spectra,
                              build_heft_operators, collapse_site_iter,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT,
                              CENTROID, PEAKW, STAG, SEEDTAG, REAL)

N_MIN = int(os.environ.get("HS_NMIN", 50))
LOS = 2
SLAB_LO, SLAB_W = 0.0, 20.0
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
SIGMA_SCAN = onp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0])   # Mpc/h, HEFT's one global width


def log(m):
    print(m, flush=True)


def los_smear(fk, kz, sigma_mpch):
    """Exact LOS Gaussian smear of an already-deposited field: constant width commutes with
    the deposit, so this is an identity, not an approximation."""
    if sigma_mpch <= 0:
        return fk
    return fk * onp.exp(-0.5 * (kz * sigma_mpch) ** 2)


def main():
    t0 = time.time()
    log(f"=== RSD + FoG comparison (RES={RES}, seed={SEEDTAG}, centroid={CENTROID}, "
        f"peakw={PEAKW or 'none'}) ===")
    cosmo = hc.build_cosmo()
    a = hc.A_END
    aH = a * 100.0 * float(cosmo.E(a))

    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    sigma_B = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_{MOMENT}.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}

    # ---- the measured dispersion table -> per-level missing width ----
    fg = json.load(open(OUT / f"HS_FOG_DISPERSION_res{RES}_real2.json"))["rows"]
    m_fg = onp.array([r["m_med"] for r in fg])
    s_true = onp.array([r["sigma_Quijote (truth)"] for r in fg])
    s_pm = onp.array([r["sigma_PM (model)"] for r in fg])
    lo_m = onp.log(m_fg)
    sigma_add = {}
    for l in CORE_LEVELS:
        st = float(onp.interp(onp.log(masses[l]), lo_m, s_true))
        sp = float(onp.interp(onp.log(masses[l]), lo_m, s_pm))
        sigma_add[l] = float(onp.sqrt(max(st ** 2 - sp ** 2, 0.0)) / aH)   # Mpc/h
        log(f"  level {l:>2d}  M={masses[l]:.3e}  sigma_true={st:6.1f}  sigma_PM={sp:6.1f} km/s"
            f"  ->  add {sigma_add[l]:.3f} Mpc/h")

    # ---- inputs ----
    delta_L = hs_seed.build_delta_L(REAL)
    psi = hs_seed.load_psi(REAL)
    group_id = hs_seed.load_fof(REAL)
    pi_path = hc.CACHE_DIR / f"pi_final_fiducial_real{REAL}.npy"
    pi = onp.load(pi_path).astype(onp.float64).reshape(RES, RES, RES, 3)
    shift_z = onp.asarray(rsd_shift_from_pi(pi[..., LOS], a, cosmo))
    del pi
    log(f"[RSD] model shift: rms {shift_z.std():.4f} Mpc/h "
        f"({shift_z.std()*aH:.1f} km/s), max |shift| {onp.abs(shift_z).max():.2f} Mpc/h")
    psi_s = psi.copy()
    psi_s[..., LOS] = psi_s[..., LOS] + shift_z
    del shift_z

    # ---- targets, from Quijote's OWN z=0 positions and velocities ----
    qdir = Path(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}")
    disp_t = onp.load(qdir / "disp_z0.0.npy").astype(onp.float64).reshape(-1, 3)
    vel_t = onp.load(qdir / "vel_z0.0.npy").astype(onp.float64).reshape(-1, 3)
    tbl = halo_table(group_id, N_MIN)
    mem, off = tbl["members"], tbl["offsets"]
    qm = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
    x_mem = (qm + disp_t[mem]) % BOX
    del qm, disp_t
    s_mem = x_mem.copy()
    s_mem[:, LOS] = (s_mem[:, LOS] + vel_t[mem, LOS] / aH) % BOX
    log(f"[target] {tbl['mass'].size} haloes, {mem.size} member particles; "
        f"true LOS RSD shift rms {(vel_t[mem, LOS]/aH).std():.3f} Mpc/h")
    del vel_t
    targets = {}
    for tag, P in (("real", x_mem), ("rsd", s_mem)):
        raw = deposit(P, onp.ones(P.shape[0]))
        targets[tag] = onp.asarray(raw) / (P.shape[0] / RES ** 3) - 1.0
        log(f"    target {tag}: deposited, std = {targets[tag].std():.4f}")
    del x_mem, s_mem

    kmag = kgrid()
    k1 = 2.0 * onp.pi * onp.fft.fftfreq(RES, d=DX)
    kz = onp.abs(2.0 * onp.pi * onp.fft.rfftfreq(RES, d=DX)).reshape(1, 1, -1) \
        * onp.ones((RES, RES, 1))
    w_H = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 25)
    w_fit = band_balanced_weight(kmag, w_H, edges)
    sel_band = (kmag > 0) & (kmag < K_FIT)
    lam = LAM_FRAC * hc.K_NYQ_PART

    results, slabs = {}, {}
    iz0, iz1 = int(SLAB_LO / DX), int((SLAB_LO + SLAB_W) / DX)
    for space, psi_use in (("real", psi), ("rsd", psi_s)):
        log(f"\n===== {space} space =====")
        hk = {n: rfft_c(v) for n, v in build_heft_operators(delta_L, psi_use, lam).items()}
        ck = {}
        for idx, pos, w in collapse_site_iter(delta_L, psi_use, ladder, B, tau):
            ck[f"C{idx}"] = rfft_c(as_contrast(deposit(pos, w)))
            del pos, w
        tk = rfft_c(targets[space])
        heft_names, coll_names = list(hops.OPERATOR_NAMES), sorted(ck, key=lambda s: int(s[1:]))

        # HEFT: one global width, scanned; the surrogate: per-level, from the measured table
        scan = SIGMA_SCAN if space == "rsd" else onp.array([0.0])
        best = None
        for sg in scan:
            d = {n: los_smear(v, kz, sg) for n, v in hk.items()}
            b, cond = fit_and_score(d, heft_names, tk, kmag, w_fit, sel_band, ("O_1",))
            sp = spectra(sum(b[n] * d[n] for n in heft_names), tk, kmag, w_H, edges)
            score = float(onp.nansum(sp["P_err"][(sp["k"] > 0.2) & (sp["k"] < 1.0)]))
            log(f"    HEFT sigma_FoG = {sg:4.1f} Mpc/h -> sum P_err(0.2<k<1) = {score:.4e}")
            if best is None or score < best[0]:
                best = (score, float(sg), b, sp, d)
        _, sg_best, bH, spH, dH = best
        log(f"    HEFT best global sigma_FoG = {sg_best:.1f} Mpc/h")

        d_all = dict(dH)
        for nm, v in ck.items():
            l = int(nm[1:])
            d_all[nm] = los_smear(v, kz, sigma_add[l] if space == "rsd" else 0.0)
        bHC, condHC = fit_and_score(d_all, heft_names + coll_names, tk, kmag, w_fit, sel_band,
                                    ("O_1",), smooth_levels=coll_names, lam_smooth=1e-3)
        mHC = sum(bHC[n] * d_all[n] for n in heft_names + coll_names)
        spHC = spectra(mHC, tk, kmag, w_H, edges)

        # an ablation that isolates the MASS-RESOLVED part: same operators, HEFT's single width
        d_flat = dict(dH)
        for nm, v in ck.items():
            d_flat[nm] = los_smear(v, kz, sg_best if space == "rsd" else 0.0)
        bF, _ = fit_and_score(d_flat, heft_names + coll_names, tk, kmag, w_fit, sel_band,
                              ("O_1",), smooth_levels=coll_names, lam_smooth=1e-3)
        spF = spectra(sum(bF[n] * d_flat[n] for n in heft_names + coll_names), tk, kmag, w_H, edges)

        results[space] = dict(
            sigma_fog_heft=sg_best,
            H={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in spH.items()},
            HC={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in spHC.items()},
            HC_flat={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in spF.items()},
            b_H={k: float(v) for k, v in bH.items()},
            b_HC={k: float(v) for k, v in bHC.items()})
        i4 = int(onp.argmin(abs(spH["k"] - 0.4)))
        i8 = int(onp.argmin(abs(spH["k"] - 0.8)))
        log(f"    P_err ratio HC/H : k=0.4 {spHC['P_err'][i4]/spH['P_err'][i4]:.3f}   "
            f"k=0.8 {spHC['P_err'][i8]/spH['P_err'][i8]:.3f}")
        log(f"    ... with HEFT's single width instead of per-level: "
            f"k=0.4 {spF['P_err'][i4]/spH['P_err'][i4]:.3f}   "
            f"k=0.8 {spF['P_err'][i8]/spH['P_err'][i8]:.3f}")

        # Slabs for the slice figure. The slab is thin along a TRANSVERSE axis (x), NOT along
        # the line of sight -- a slab averaged along LOS integrates the Fingers-of-God smearing
        # out of the image, which is the one thing the figure exists to show. (It did, until
        # this was caught: the in-plane first-difference rms was isotropic to 0.6-1.0% in both
        # real and redshift space, i.e. the redshift-space panel differed from the real-space
        # one by an overall amplitude and nothing directional.) Averaging along x leaves (y, z)
        # in the plane with z = LOS, which the plot then puts on the vertical.
        fH = onp.fft.irfftn(sum(bH[n] * dH[n] for n in heft_names), s=(RES,) * 3)
        sel = (slice(iz0, iz1), slice(None), slice(None))
        slabs[f"{space}_truth"] = targets[space][sel].mean(axis=0).astype(onp.float32)
        slabs[f"{space}_H"] = fH[sel].mean(axis=0).astype(onp.float32)
        slabs[f"{space}_HC"] = onp.fft.irfftn(mHC, s=(RES,) * 3)[sel] \
            .mean(axis=0).astype(onp.float32)
        del hk, ck, d_all, d_flat, dH, fH, mHC, tk

    onp.savez_compressed(CACHE / f"rsd_slabs{STAG}.npz", slab=SLAB_W, dx=DX, box=BOX, slab_axis=0, los=LOS, **slabs)
    res = dict(results=results, sigma_add={str(k): v for k, v in sigma_add.items()},
               meta=dict(res=RES, seed=SEEDTAG, centroid=CENTROID, peak_weight=PEAKW,
                         n_min=N_MIN, aH=aH, los=LOS, sigma_scan=SIGMA_SCAN.tolist(),
                         wall_seconds=time.time() - t0))
    p = OUT / f"HS_RSD_FOG_res{RES}{STAG}.json"
    json.dump(res, open(p, "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {p} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
