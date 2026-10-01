"""H2 -- build an HOD-painted GALAXY target, so that an HOD fit has something to fit.

All existing targets (T_HEFT, T_all, T13, T14) are halo NUMBER or MASS fields. Fitting galaxy
occupation to a halo count is a category error: `N_gal(M)` would be absorbing the halo mass
function rather than describing occupation, and the recovered `M_min` would mean nothing. This
paints galaxies onto Quijote's own FoF catalogue and treats the result as the data.

Zheng et al. (2007) form:

    N_cen(M) = 0.5 [1 + erf( (log10 M - log10 M_min) / sigma_logM )]
    N_sat(M) = N_cen(M) * ((M - M_0)/M_1)^alpha   for M > M_0,   M_0 = kappa M_min

Centrals are placed at the halo's own periodic Eulerian centre of mass and drawn Bernoulli;
satellites are drawn Poisson and placed on an NFW profile with Duffy et al. (2008) concentration
at z = 0, inside the Bryan-Norman virial radius for this cosmology. The realisation is discrete --
that is the point, it is the DATA -- while the forward model that will be fitted to it stays
continuous.

**n_bar, chosen honestly rather than aspirationally.** A DESI-LRG-like `n_bar = 5e-4` is NOT
reachable on this catalogue at any `M_min`: the FoF catalogue itself holds only
`2.66e-4 (Mpc/h)^-3` haloes above 30 particles, and even `log M_min = 12.8` -- already below the
20-particle floor where the catalogue stops being trustworthy -- saturates at `3.9e-4`. A
CMASS-like `n_bar = 3e-4` IS reachable with `M_min` comfortably above the floor, so that is the
target. Reaching LRG densities needs the higher-resolution catalogue of section 33, which is what
makes the H6 Globus login load-bearing rather than tidy-up.

The input parameters are written to a SEALED file that the fit must not read.

Env: HS_REAL (default 2), HS_NBAR (default 3.0e-4), HS_SEED_HOD (default 1234).
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
from scipy.special import erf
from scipy.optimize import brentq

from hyppm.inference import heft_common as hc
import hs_seed
from hs_c1_s1 import halo_table, periodic_mean

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
DX = BOX / RES
V = BOX ** 3
N_MIN = int(os.environ.get("HS_NMIN", 30))
REAL = int(os.environ.get("HS_REAL", 2))
NBAR = float(os.environ.get("HS_NBAR", 3.0e-4))
HSEED = int(os.environ.get("HS_SEED_HOD", 1234))
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
OMEGA_M = 0.3175
SIG_LOGM, LOG_M1, ALPHA, KAPPA = 0.35, 14.1, 1.0, 1.0     # held fixed; M_min solves for n_bar


def log(m):
    print(m, flush=True)


def occupation(M, lMmin, sig=SIG_LOGM, lM1=LOG_M1, alpha=ALPHA, kappa=KAPPA):
    nc = 0.5 * (1.0 + erf((onp.log10(M) - lMmin) / sig))
    M0 = kappa * 10.0 ** lMmin
    ns = onp.where(M > M0, nc * ((onp.maximum(M - M0, 0.0)) / 10.0 ** lM1) ** alpha, 0.0)
    return nc, ns


def virial_radius(M):
    """R_vir [Mpc/h] from Bryan-Norman Delta_vir wrt MEAN density at z=0."""
    x = OMEGA_M - 1.0
    d_c = 18 * onp.pi ** 2 + 82 * x - 39 * x ** 2
    d_m = d_c / OMEGA_M
    rho_bar = 2.775e11 * OMEGA_M            # Msun/h per (Mpc/h)^3, h-units
    return (3.0 * M / (4.0 * onp.pi * d_m * rho_bar)) ** (1.0 / 3.0)


def duffy_c(M):
    """Duffy et al. (2008) concentration at z = 0."""
    return 5.71 * (M / 2e12) ** (-0.084)


def sample_nfw_radii(c, rng):
    """r/R_vir for NFW, by inverting the enclosed-mass profile on a per-halo grid."""
    u = rng.random(c.size)
    x = onp.logspace(-3, 0, 256)
    out = onp.empty(c.size)
    # vectorised over halos by bucketing on c (the profile shape depends on c alone)
    order = onp.argsort(c)
    cs = c[order]
    edges = onp.unique(onp.round(onp.log10(cs), 2))
    mu = lambda y: onp.log(1.0 + y) - y / (1.0 + y)
    for e in edges:
        sel = onp.round(onp.log10(cs), 2) == e
        if not sel.any():
            continue
        cc = 10.0 ** e
        f = mu(cc * x) / mu(cc)
        out[order[sel]] = onp.interp(u[order[sel]], f, x)
    return out


def main():
    t0 = time.time()
    log(f"=== H2: HOD-painted galaxy target (seed {REAL}, target n_bar {NBAR:.2e}) ===\n")
    gid = hs_seed.load_fof(REAL)
    tbl = halo_table(gid, N_MIN)
    M = tbl["mass"]
    log(f"[catalogue] {M.size} halos >= {N_MIN} particles, n_halo = {M.size/V:.3e}, "
        f"M = {M.min():.3e} - {M.max():.3e}")

    f = lambda lm: (occupation(M, lm)[0].sum() + occupation(M, lm)[1].sum()) / V - NBAR
    if f(12.5) < 0:
        log(f"**n_bar = {NBAR:.2e} is NOT reachable on this catalogue at any M_min** "
            f"(max {(occupation(M,12.5)[0].sum()+occupation(M,12.5)[1].sum())/V:.3e}); "
            f"lower HS_NBAR or use a deeper catalogue.")
        return 1
    lMmin = brentq(f, 12.5, 15.0, xtol=1e-4)
    nc, ns = occupation(M, lMmin)
    log(f"[HOD] solved log10 M_min = {lMmin:.4f}  (M_min = {10**lMmin:.3e} Msun/h)")
    log(f"      fixed: sigma_logM = {SIG_LOGM}, log10 M_1 = {LOG_M1}, alpha = {ALPHA}, "
        f"kappa = {KAPPA}")
    log(f"      n_cen = {nc.sum()/V:.3e}, n_sat = {ns.sum()/V:.3e}, "
        f"f_sat = {ns.sum()/(nc.sum()+ns.sum()):.3f}")
    floor = 20 * 6.5619e11
    log(f"      M_min is {'ABOVE' if 10**lMmin > floor else '**BELOW**'} the 20-particle FoF "
        f"floor ({floor:.3e}) -- {'trustworthy' if 10**lMmin > floor else 'NOT trustworthy'}")

    # halo Eulerian centres
    mem, off = tbl["members"], tbl["offsets"]
    q1 = onp.arange(RES) * DX
    qm = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
    disp = onp.load(Path(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}")
                    / "disp_z0.0.npy").astype(onp.float64).reshape(-1, 3)
    x_mem = (qm + disp[mem]) % BOX
    del qm, disp
    x_com = periodic_mean(x_mem, onp.ones(mem.size), off, BOX)
    del x_mem

    rng = onp.random.default_rng(HSEED)
    has_cen = rng.random(M.size) < nc
    n_sat = rng.poisson(ns)
    log(f"\n[realisation] {int(has_cen.sum())} centrals, {int(n_sat.sum())} satellites, "
        f"n_bar = {(has_cen.sum()+n_sat.sum())/V:.3e}")

    gal = [x_com[has_cen]]
    idx = onp.repeat(onp.arange(M.size), n_sat)
    if idx.size:
        c = duffy_c(M[idx])
        rr = sample_nfw_radii(c, rng) * virial_radius(M[idx])
        u, v = rng.random(idx.size), rng.random(idx.size)
        ct = 2 * u - 1.0
        st = onp.sqrt(onp.maximum(1 - ct ** 2, 0.0))
        ph = 2 * onp.pi * v
        off3 = onp.stack([rr * st * onp.cos(ph), rr * st * onp.sin(ph), rr * ct], axis=-1)
        gal.append((x_com[idx] + off3) % BOX)
        log(f"[satellites] NFW, Duffy c = {c.min():.2f}-{c.max():.2f}, "
            f"r = {rr.min():.3f}-{rr.max():.3f} Mpc/h, median {onp.median(rr):.3f}")
    gal = onp.concatenate(gal, axis=0)

    from hs_s2_headtohead import deposit, as_contrast
    raw = deposit(gal, onp.ones(gal.shape[0]))
    field = onp.asarray(raw) / (gal.shape[0] / RES ** 3) - 1.0
    log(f"[field] delta_g: mean {field.mean():+.3e}, std {field.std():.4f}")

    onp.save(CACHE / f"hod_target_real{REAL}_nbar{NBAR:.1e}.npy", field.astype(onp.float32))
    sealed = dict(log_M_min=float(lMmin), sigma_logM=SIG_LOGM, log_M1=LOG_M1,
                  alpha=ALPHA, kappa=KAPPA, hod_seed=HSEED)
    json.dump(sealed, open(OUT / f"HS_H2_SEALED_TRUTH_real{REAL}.json", "w"), indent=2)
    json.dump(dict(n_bar=float((has_cen.sum()+n_sat.sum())/V), n_cen=int(has_cen.sum()),
                   n_sat=int(n_sat.sum()), f_sat=float(n_sat.sum()/(has_cen.sum()+n_sat.sum())),
                   n_halo=int(M.size), M_min_above_floor=bool(10**lMmin > floor),
                   field_std=float(field.std()),
                   note="input HOD parameters are in HS_H2_SEALED_TRUTH_*.json and must not be "
                        "read by the fit",
                   meta=dict(seed=REAL, nbar_target=NBAR, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_H2_HOD_TARGET_real{REAL}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s | field cached, truth SEALED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
