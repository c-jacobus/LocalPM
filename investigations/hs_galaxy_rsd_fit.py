"""Galaxy slices in real AND redshift space, for HEFT alone, the collapse basis alone, and both.

The real-space galaxy fit (`hs_galaxy_field_fit.py`) answered what the collapse operators buy on
the observable. This adds the two things it left out: the COLLAPSE-ONLY basis, which is the arm
that says whether the surrogate needs HEFT at all, and REDSHIFT space, where the surrogate's one
structural advantage -- it knows each site's mass, so it knows each site's Fingers-of-God width --
is supposed to pay.

The galaxy target is rebuilt, not reloaded, because the cached one has no velocities. It is the
SAME realisation: `M_min` re-solves deterministically for the same `n_bar` on the same catalogue,
and the same `HS_SEED_HOD` reproduces the same centrals, satellite counts and NFW offsets. (The
sealed-truth file is not read; it does not need to be.) Velocities are taken from Quijote's own
z=0 particle velocities, not modelled: a central gets its halo's mean member velocity, and a
satellite gets that plus a draw from THAT HALO'S OWN measured member velocity dispersion along the
line of sight. So the target's Fingers of God are the real ones, halo by halo, with no dispersion
model in between.

Model side, exactly the convention `hs_rsd_fog_compare.py` established and for its reasons: HEFT
has no mass label so it gets ONE global width, chosen by scanning and taking the minimum `P_err` --
a deliberately generous baseline; the collapse operators get the per-level width from the measured
dispersion table, with no free parameter. One scoping caveat stated up front rather than buried:
that table was measured on halo MEMBER particles, every one of which carries the full intra-halo
dispersion, whereas a galaxy sample is mostly CENTRALS, which carry none. So the per-level widths
are expected to be too large here. A single global factor `gamma` on the whole table is therefore
also scanned, as a one-parameter ablation reported next to the zero-parameter number, not in place
of it.

Slabs are thin along a TRANSVERSE axis so the line of sight stays in the image plane.

Env: HS_REAL, HS_BARRIER, HS_CENTROID, HS_PEAKW, HS_NMIN_HOD, HS_NBAR, HS_SEED_HOD.
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
from hyppm.dispersion import rsd_shift_from_pi
from hs_c1_s1 import halo_table, periodic_mean
from hs_h2_hod_target import occupation, virial_radius, duffy_c, sample_nfw_radii
from hs_s2_headtohead import (deposit, as_contrast, rfft_c, kgrid, hermitian_weight,
                              band_balanced_weight, fit_and_score, spectra,
                              build_heft_operators, collapse_site_iter,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT,
                              CENTROID, PEAKW, SEEDTAG, REAL)
from scipy.optimize import brentq

LOS = 2
SLAB_LO, SLAB_W = 0.0, 20.0
V = BOX ** 3
N_MIN_HOD = int(os.environ.get("HS_NMIN_HOD", 30))
NBAR = float(os.environ.get("HS_NBAR", 3.0e-4))
HSEED = int(os.environ.get("HS_SEED_HOD", 1234))
SIG_LOGM, LOG_M1, ALPHA, KAPPA = 0.35, 14.1, 1.0, 1.0
GAMMA_SCAN = onp.array([0.0, 0.25, 0.5, 0.75, 1.0])
# The headline width scaling. "table" uses the measured per-level table as-is, which is what the
# HALO comparison does and what a halo-member-calibrated table means. "fsat" uses sqrt(f_sat),
# the parameter-free prediction for a galaxy sample in which only satellites carry intra-halo
# dispersion: adding a fraction f_sat of galaxies with variance sigma^2 and 1-f_sat with none
# gives an effective variance f_sat sigma^2, i.e. a width sqrt(f_sat) sigma. Neither is fitted.
GAMMA_MODE = os.environ.get("HS_GAMMA", "table")
SIGMA_SCAN = onp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0])
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
BARRIER = os.environ.get("HS_BARRIER", "sc")
TAG = (f"_real{REAL}_{CENTROID}_pw{PEAKW}" + ("" if BARRIER == "smt" else f"_{BARRIER}")
       + ("" if GAMMA_MODE == "table" else f"_g{GAMMA_MODE}"))


def log(m):
    print(m, flush=True)


def los_smear(fk, kz, sigma):
    return fk if sigma <= 0 else fk * onp.exp(-0.5 * (kz * sigma) ** 2)


def build_galaxy_targets(aH):
    """Real- and redshift-space HOD galaxy overdensity, from Quijote's own z=0 phase space."""
    gid = hs_seed.load_fof(REAL)
    tbl = halo_table(gid, N_MIN_HOD)
    M, mem, off = tbl["mass"], tbl["members"], tbl["offsets"]
    f = lambda lm: sum(x.sum() for x in occupation(M, lm)) / V - NBAR
    lMmin = brentq(f, 12.5, 15.0, xtol=1e-4)
    nc, ns = occupation(M, lMmin)
    log(f"[HOD] log10 M_min = {lMmin:.4f} (same solve as H2), n_halo = {M.size}")

    qdir = Path(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}")
    disp = onp.load(qdir / "disp_z0.0.npy").astype(onp.float64).reshape(-1, 3)
    qm = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
    x_mem = (qm + disp[mem]) % BOX
    del qm, disp
    x_com = periodic_mean(x_mem, onp.ones(mem.size), off, BOX)
    del x_mem

    vel = onp.load(qdir / "vel_z0.0.npy").astype(onp.float64).reshape(-1, 3)[:, LOS]
    vm = vel[mem]
    del vel
    cnt = onp.diff(off)
    v_bulk = onp.add.reduceat(vm, off[:-1]) / cnt
    v_res = vm - onp.repeat(v_bulk, cnt)
    # per-halo 1D LOS dispersion, measured on that halo's own members -- no dispersion model
    sig_h = onp.sqrt(onp.add.reduceat(v_res ** 2, off[:-1]) / cnt)
    del vm, v_res
    log(f"[velocity] halo sigma_1D(LOS): {sig_h.min():.1f} - {sig_h.max():.1f} km/s, "
        f"median {onp.median(sig_h):.1f}")

    rng = onp.random.default_rng(HSEED)
    has_cen = rng.random(M.size) < nc
    n_sat = rng.poisson(ns)
    xs, vs = [x_com[has_cen]], [v_bulk[has_cen]]
    idx = onp.repeat(onp.arange(M.size), n_sat)
    if idx.size:
        c = duffy_c(M[idx])
        rr = sample_nfw_radii(c, rng) * virial_radius(M[idx])
        u, v2 = rng.random(idx.size), rng.random(idx.size)
        ct = 2 * u - 1.0
        st = onp.sqrt(onp.maximum(1 - ct ** 2, 0.0))
        ph = 2 * onp.pi * v2
        off3 = onp.stack([rr * st * onp.cos(ph), rr * st * onp.sin(ph), rr * ct], axis=-1)
        xs.append((x_com[idx] + off3) % BOX)
        vs.append(v_bulk[idx] + rng.normal(0.0, 1.0, idx.size) * sig_h[idx])
    gal = onp.concatenate(xs, axis=0)
    gv = onp.concatenate(vs, axis=0)
    n_g = gal.shape[0]
    log(f"[realisation] {int(has_cen.sum())} centrals + {int(n_sat.sum())} satellites "
        f"= {n_g}, n_bar = {n_g/V:.3e}, f_sat = {n_sat.sum()/n_g:.3f}")

    tg = {}
    for tag, P in (("real", gal), ("rsd", None)):
        if tag == "rsd":
            P = gal.copy()
            P[:, LOS] = (P[:, LOS] + gv / aH) % BOX
        raw = deposit(P, onp.ones(n_g))
        tg[tag] = onp.asarray(raw) / (n_g / RES ** 3) - 1.0
        log(f"    galaxy target {tag}: std = {tg[tag].std():.4f}")
        if tag == "rsd":
            del P
    log(f"[RSD] true galaxy LOS shift rms = {(gv/aH).std():.3f} Mpc/h")
    return tg, float(n_sat.sum() / n_g)


def main():
    t0 = time.time()
    log(f"=== galaxy RSD fit (RES={RES}, seed={SEEDTAG}, barrier={BARRIER}, "
        f"centroid={CENTROID}, peakw={PEAKW}) ===")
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

    fg = json.load(open(OUT / f"HS_FOG_DISPERSION_res{RES}_real2.json"))["rows"]
    lo_m = onp.log(onp.array([r["m_med"] for r in fg]))
    s_true = onp.array([r["sigma_Quijote (truth)"] for r in fg])
    s_pm = onp.array([r["sigma_PM (model)"] for r in fg])
    sigma_add = {}
    for l in CORE_LEVELS:
        st = float(onp.interp(onp.log(masses[l]), lo_m, s_true))
        sp = float(onp.interp(onp.log(masses[l]), lo_m, s_pm))
        sigma_add[l] = float(onp.sqrt(max(st ** 2 - sp ** 2, 0.0)) / aH)
    log("[sigma_add] " + "  ".join(f"{l}:{sigma_add[l]:.2f}" for l in CORE_LEVELS) + "  Mpc/h")

    targets, f_sat = build_galaxy_targets(aH)
    gamma_head = 1.0 if GAMMA_MODE == "table" else float(onp.sqrt(f_sat))
    log(f"[gamma] headline width scaling = {gamma_head:.4f} "
        f"({'measured table as-is' if GAMMA_MODE == 'table' else 'sqrt(f_sat), parameter-free'})")

    delta_L = hs_seed.build_delta_L(REAL)
    psi = hs_seed.load_psi(REAL)
    pi = onp.load(hc.CACHE_DIR / f"pi_final_fiducial_real{REAL}.npy").astype(onp.float64) \
        .reshape(RES, RES, RES, 3)
    shift_z = onp.asarray(rsd_shift_from_pi(pi[..., LOS], a, cosmo))
    del pi
    psi_s = psi.copy()
    psi_s[..., LOS] = psi_s[..., LOS] + shift_z
    log(f"[RSD] model shift rms {shift_z.std():.4f} Mpc/h")
    del shift_z

    kmag = kgrid()
    kz = onp.abs(2.0 * onp.pi * onp.fft.rfftfreq(RES, d=DX)).reshape(1, 1, -1) \
        * onp.ones((RES, RES, 1))
    w_H = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 25)
    w_fit = band_balanced_weight(kmag, w_H, edges)
    sel_band = (kmag > 0) & (kmag < K_FIT)
    lam = LAM_FRAC * hc.K_NYQ_PART

    results, slabs = {}, {}
    i0, i1 = int(SLAB_LO / DX), int((SLAB_LO + SLAB_W) / DX)
    sel_slab = (slice(i0, i1), slice(None), slice(None))
    for space, psi_use in (("real", psi), ("rsd", psi_s)):
        log(f"\n===== {space} space =====")
        slabs[f"{space}_target"] = targets[space][sel_slab].mean(axis=0).astype(onp.float32)
        hk = {n: rfft_c(v) for n, v in build_heft_operators(delta_L, psi_use, lam).items()}
        ck = {}
        for idx, pos, w in collapse_site_iter(delta_L, psi_use, ladder, B, tau):
            ck[f"C{idx}"] = rfft_c(as_contrast(deposit(pos, w)))
            del pos, w
        tk = rfft_c(targets[space])
        heft_names = list(hops.OPERATOR_NAMES)
        coll_names = sorted(ck, key=lambda s: int(s[1:]))
        log(f"    operators built, {time.time()-t0:.0f}s")

        # HEFT's single global width, scanned -- a deliberately generous baseline
        best = None
        for sg in (SIGMA_SCAN if space == "rsd" else onp.array([0.0])):
            d = {n: los_smear(v, kz, sg) for n, v in hk.items()}
            b, _ = fit_and_score(d, heft_names, tk, kmag, w_fit, sel_band, ("O_1",))
            sp = spectra(sum(b[n] * d[n] for n in heft_names), tk, kmag, w_H, edges)
            score = float(onp.nansum(sp["P_err"][(sp["k"] > 0.2) & (sp["k"] < 1.0)]))
            log(f"    HEFT sigma_FoG = {sg:4.1f} -> sum P_err(0.2<k<1) = {score:.4e}")
            if best is None or score < best[0]:
                best = (score, float(sg), b, sp, d)
        _, sg_best, bH, spH, dH = best
        log(f"    HEFT best global sigma_FoG = {sg_best:.1f} Mpc/h")

        # the collapse widths: per-level table scaled by gamma; gamma = 1 is the zero-parameter
        # number, the scan is the one-parameter ablation
        gscan = (onp.unique(onp.append(GAMMA_SCAN, gamma_head)) if space == "rsd"
                 else onp.array([gamma_head]))
        gbest, out_g = None, {}
        for g in gscan:
            dc = {nm: los_smear(v, kz, g * sigma_add[int(nm[1:])] if space == "rsd" else 0.0)
                  for nm, v in ck.items()}
            bC, cC = fit_and_score(dc, coll_names, tk, kmag, w_fit, sel_band, (),
                                   smooth_levels=coll_names, lam_smooth=1e-3)
            spC = spectra(sum(bC[n] * dc[n] for n in coll_names), tk, kmag, w_H, edges)
            sc = float(onp.nansum(spC["P_err"][(spC["k"] > 0.2) & (spC["k"] < 1.0)]))
            out_g[float(g)] = sc
            log(f"    C-only gamma = {g:4.2f} -> sum P_err(0.2<k<1) = {sc:.4e}")
            if abs(float(g) - gamma_head) < 1e-9:
                keep1 = (bC, cC, spC, dc)
            if gbest is None or sc < gbest[0]:
                gbest = (sc, float(g), bC, cC, spC, dc)
        bC, cC, spC, dc = keep1                     # headline gamma, not fitted either way
        g_opt = gbest[1]

        d_all = dict(dH)
        d_all.update(dc)
        names_hc = heft_names + coll_names
        bHC, cHC = fit_and_score(d_all, names_hc, tk, kmag, w_fit, sel_band, ("O_1",),
                                 smooth_levels=coll_names, lam_smooth=1e-3)
        spHC = spectra(sum(bHC[n] * d_all[n] for n in names_hc), tk, kmag, w_H, edges)

        for nm, (b, names, src, sp) in (("H", (bH, heft_names, dH, spH)),
                                        ("C", (bC, coll_names, dc, spC)),
                                        ("HC", (bHC, names_hc, d_all, spHC))):
            f = onp.fft.irfftn(sum(b[n] * src[n] for n in names), s=(RES,) * 3)
            slabs[f"{space}_{nm}"] = f[sel_slab].mean(axis=0).astype(onp.float32)
            del f
        results[space] = dict(
            sigma_fog_heft=sg_best, gamma_opt=g_opt, gamma_scan=out_g,
            gamma_head=gamma_head,
            **{nm: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in sp.items()}
               for nm, sp in (("H", spH), ("C", spC), ("HC", spHC))},
            cond=dict(C=cC, HC=cHC),
            b_H={k: float(v) for k, v in bH.items()},
            b_C={k: float(v) for k, v in bC.items()},
            b_HC={k: float(v) for k, v in bHC.items()})
        kk = onp.asarray(spH["k"])
        for kq in (0.2, 0.4, 0.8):
            i = int(onp.argmin(abs(kk - kq)))
            log(f"    k={kk[i]:.2f}  P_err H={spH['P_err'][i]:.1f} C={spC['P_err'][i]:.1f} "
                f"HC={spHC['P_err'][i]:.1f}  |  r  H={spH['r'][i]:.4f} C={spC['r'][i]:.4f} "
                f"HC={spHC['r'][i]:.4f}")
        del hk, ck, d_all, dc, dH, tk

    onp.savez_compressed(CACHE / f"galrsd_slabs{TAG}.npz", slab=SLAB_W, dx=DX, box=BOX,
                         slab_axis=0, los=LOS, **slabs)
    p = OUT / f"HS_GALRSD{TAG}.json"
    json.dump(dict(results=results,
                   meta=dict(res=RES, seed=REAL, barrier=BARRIER, n_bar=NBAR, n_min=N_MIN_HOD,
                             hod_seed=HSEED, aH=aH, sigma_add=sigma_add,
                             f_sat=f_sat, gamma_mode=GAMMA_MODE, gamma_head=gamma_head,
                             wall_seconds=time.time() - t0)),
              open(p, "w"), indent=1, default=float)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {p} ===")


if __name__ == "__main__":
    main()
