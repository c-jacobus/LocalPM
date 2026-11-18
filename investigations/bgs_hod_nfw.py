"""BGS-like HOD galaxies with satellites (SNAPSHOT_HALO_MAP.md, BGS rerun, 2026-10-05): Zheng+07 with the
REALISTIC_HALO_MODEL 'bgs' parameters (sigma_logM 0.25, log M1 - log Mmin 1.30, alpha 1.0), log Mmin solved for n =
3e-4 in the given box; centrals at the halo centre with the halo velocity; satellites drawn from an NFW profile
(c = 7 within R200m) around the centre with the halo velocity plus an isotropic Gaussian of sigma_v = sqrt(G M /
(2 a R200m)) per axis (the Fingers-of-God). The SAME function builds the calibration boxes' targets and the ph000
data, so the tracer calibration and the MAP see one galaxy definition. Redshift space along axis 2 (flat sky)."""
import numpy as onp

HOD_BGS = (0.25, 1.30, 1.00)
G_KMS = 4.30091e-9                                   # Mpc (km/s)^2 / Msun


def bgs_galaxies(M, x, v, box, nbar=3.0e-4, seed=0, z=0.5, om=0.3138, conc=7.0, log=print, hod=None):
    """hod: (sigma_logM, log M1 - log Mmin, alpha); default HOD_BGS (unchanged)."""
    from scipy.special import erf
    from scipy.optimize import brentq
    sig, dl1, alpha = HOD_BGS if hod is None else hod
    lM = onp.log10(onp.maximum(M, 1.0))

    def mean_n(lmin):
        nc = 0.5 * (1 + erf((lM - lmin) / sig))
        ns = nc * onp.clip((M - 10 ** lmin) / 10 ** (lmin + dl1), 0, None) ** alpha
        return nc, ns
    lmin = brentq(lambda l: sum(a.sum() for a in mean_n(l)) / box ** 3 - nbar, 11.0, 14.5)
    nc, ns = mean_n(lmin)
    rng = onp.random.default_rng(seed)
    cen = rng.random(len(M)) < nc
    nsat = rng.poisson(ns)
    host = onp.repeat(onp.arange(len(M)), nsat)
    a = 1.0 / (1.0 + z)
    rho_m = 2.775e11 * om                                # comoving, (Msun/h) / (Mpc/h)^3
    R200 = (3 * M[host] / (4 * onp.pi * 200 * rho_m)) ** (1 / 3)
    # NFW radii by inverting the enclosed-mass CDF on a table (truncated at R200)
    xs = onp.linspace(1e-4, 1.0, 4000)
    mu = lambda y: onp.log1p(y) - y / (1 + y)
    cdf = mu(conc * xs) / mu(conc)
    r = onp.interp(rng.random(len(host)), cdf, xs) * R200
    u = rng.standard_normal((len(host), 3)); u /= onp.linalg.norm(u, axis=1, keepdims=True)
    sv = onp.sqrt(G_KMS * M[host] / (2 * a * R200))
    pos = onp.concatenate([x[cen], (x[host] + r[:, None] * u) % box])
    vel = onp.concatenate([v[cen], v[host] + sv[:, None] * rng.standard_normal((len(host), 3))])
    f_sat = len(host) / max(len(pos), 1)
    log(f"  BGS HOD: log M_min {lmin:.3f}, {int(cen.sum())} centrals + {len(host)} satellites (f_sat {f_sat:.3f}), "
        f"n {len(pos) / box ** 3:.3e}; median satellite sigma_v {onp.median(sv) if len(sv) else 0:.0f} km/s")
    return pos, vel, dict(log_Mmin=float(lmin), f_sat=float(f_sat), n_gal=int(len(pos)))
