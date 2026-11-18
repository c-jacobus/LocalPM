"""LOS displacements of the Abacus 'sat' HOD galaxies (highbase c000 ph100, z = 0.2; cosmo_prior_box.py's recipe and seed): total v_z RF, the host halo's bulk
v_halo,z RF, and the FoG part (v_gal - v_halo)_z RF (centrals: exactly 0 by construction). -> $PSCRATCH/hyppm_runs/jh128_logs/pkc/fogpdf_abacus.npz   (CPU)"""
import numpy as onp
from scipy.optimize import brentq
from scipy.special import erf
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
NAME = "AbacusSummit_highbase_c000_ph100"; ABA = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit"; Z = 0.2; NBAR = 3e-4; BOX = 1000.0; SIG, DL1, ALPHA = 0.25, 0.55, 1.05
cat = CompaSOHaloCatalog(f"{ABA}/{NAME}/halos/z{Z:.3f}", fields=["N", "v_L2com", "npstartA", "npoutA"], subsamples=dict(A=True, rv=True), cleaned=False, filter_func=lambda h: h["N"] >= 500)
mp = float(cat.header["ParticleMassHMsun"]); hal = cat.halos; M = onp.asarray(hal["N"], onp.float64) * mp; v = onp.asarray(hal["v_L2com"], onp.float64); ps, pn = onp.asarray(hal["npstartA"], onp.int64), onp.asarray(hal["npoutA"], onp.int64)
sv = onp.asarray(cat.subsamples["vel"], onp.float64); Om = float(cat.header["Omega_M"]); RF = (1 + Z) / (100.0 * onp.sqrt(Om * (1 + Z) ** 3 + 1 - Om)); lM = onp.log10(M)
mean_n = lambda l: (0.5 * (1 + erf((lM - l) / SIG)), 0.5 * (1 + erf((lM - l) / SIG)) * onp.clip((M - 10 ** l) / 10 ** (l + DL1), 0, None) ** ALPHA)
lmin = brentq(lambda l: sum(a.sum() for a in mean_n(l)) / BOX ** 3 - NBAR, 11.5, 14.5); nc, ns = mean_n(lmin); rng = onp.random.default_rng(sum(map(ord, NAME))); cen = rng.random(len(M)) < nc; nsat = rng.poisson(ns); nsat[pn == 0] = 0
idx = onp.repeat(onp.arange(len(M)), nsat); pick = ps[idx] + (rng.random(len(idx)) * pn[idx]).astype(onp.int64)
fog_sat = (sv[pick, 2] - v[idx, 2]) * RF; bulk = onp.r_[v[cen, 2], v[idx, 2]] * RF; tot = onp.r_[v[cen, 2], sv[pick, 2]] * RF; fsat = len(pick) / (cen.sum() + len(pick))
onp.savez("/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs/pkc/fogpdf_abacus.npz", fog_sat=fog_sat.astype(onp.float32), bulk=bulk.astype(onp.float32), tot=tot.astype(onp.float32), fsat=fsat, lM_sat=lM[idx].astype(onp.float32), lmin=lmin)
k4 = lambda x: float(((x - x.mean()) ** 4).mean() / x.var() ** 2 - 3)
print(f"[abacus] {cen.sum()} centrals + {len(pick)} satellites (f_sat {fsat:.3f}), log M_min {lmin:.3f}; RF {RF:.5f} Mpc/h per km/s\n  satellite FoG displacement (v_sat - v_halo)_z: rms {fog_sat.std():.3f} Mpc/h, excess kurtosis {k4(fog_sat):+.2f}, "
      f"|v| quantiles 50/90/99% {onp.round(onp.quantile(onp.abs(fog_sat), [0.5, 0.9, 0.99]), 2)}\n  all galaxies: FoG rms {onp.sqrt(fsat) * fog_sat.std():.3f}; bulk (halo) rms {bulk.std():.3f}; total rms {tot.std():.3f} Mpc/h, total excess kurtosis {k4(tot):+.2f}")
