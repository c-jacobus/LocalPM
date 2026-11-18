"""SAMPLING_RESULTS 9.89 / REALISTIC_HALO_MODEL: the IRREDUCIBLE noise floor of the galaxy painting -- the best any model of the EXPECTED galaxy
field can do, even a perfect halo model with the true Abacus haloes. Per box: the realised HOD galaxies (sat target, the same draws as the
data, seed ph*7+3) versus their conditional EXPECTATION given the haloes: centrals <N_cen|M> at the halo position, satellites <N_sat|M>
spread evenly over the halo's subsample particles (the HOD picks satellites uniformly among them), both in redshift space with the same
velocities, CIC on 256^3. The residual is pure HOD sampling noise (Bernoulli centrals + Poisson satellites, with their exclusion structure).
Reported as P_err / P_shot per k band, isotropic and by mu, for comparison with the models' residuals.   python hod_floor.py PH [PH ...]"""
import sys, json, os, time
from pathlib import Path
import numpy as onp
os.environ.setdefault("JAX_PLATFORMS", "cpu"); phs = sys.argv[1:]; sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax.numpy as jnp
import abacus_tracer_validation as AV
from abacus_pgd_test import hod_galaxies_both
from hyppm.paint import deposit_plain
from scipy.special import erf
from scipy.optimize import brentq
RES, BOX = 256, AV.BOX; out = {}
kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(RES, 1 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1 / RES) * kf
KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2); MU = onp.abs(k3[None, None, :]) / onp.where(KM > 0, KM, 1)
W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1
dep = lambda p, w: onp.asarray(deposit_plain(jnp.asarray(p, jnp.float64), jnp.asarray(w, jnp.float64)[:, None], RES, BOX, worder=AV.WORDER))
for ph in phs:
    t0 = time.time(); M_, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph)
    _gx, gs = hod_galaxies_both("sat", M_, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + 3)       # the realised data galaxies (redshift space)
    sig, dl1, alpha = AV.HODS["sat"]; lM = onp.log10(onp.maximum(M_, 1.0))
    def mean_n(lmin):
        nc = 0.5 * (1 + erf((lM - lmin) / sig)); ns = nc * onp.clip((M_ - 10 ** lmin) / 10 ** (lmin + dl1), 0, None) ** alpha; return nc, ns
    lmin = brentq(lambda l: sum(a.sum() for a in mean_n(l)) / BOX ** 3 - AV.NBAR, 11.0, 14.5); nc, ns = mean_n(lmin); ns = onp.where(pn == 0, 0.0, ns)
    rsd = lambda p, v: onp.concatenate([p[:, :2], ((p[:, 2] + v[:, 2] * AV.RSD_FAC) % BOX)[:, None]], 1) % BOX
    cen = rsd(hx, hv); hi = onp.repeat(onp.arange(len(M_)), pn); pidx = onp.concatenate([onp.arange(s_, s_ + n_) for s_, n_ in zip(ps, pn)]) if pn.sum() else onp.zeros(0, int)
    sat = rsd(sp[pidx], sv[pidx]); wsat = (ns / onp.maximum(pn, 1))[hi]
    E = dep(cen, nc) + dep(sat, wsat); D = dep(gs, onp.ones(len(gs)))
    nbar = D.sum() / BOX ** 3; d = D / D.mean() - 1; e = E / E.mean() - 1
    Fd, Fe = onp.fft.rfftn(d), onp.fft.rfftn(e); Fr = Fd - Fe
    P = lambda F, m: float((W * abs(F) ** 2)[m].sum() / W[m].sum() * BOX ** 3 / RES ** 6)
    row = dict(n_gal=int(len(gs)), expected_n=float(E.sum()), ABSOLUTE_sigma_data=float(d.std()))
    for a, b in ((0.02, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)):
        m = (KM > a) & (KM <= b); row[f"{a}-{b}"] = {"Perr_over_Pshot": P(Fr, m) * nbar, "mu_lt_0.3": P(Fr, m & (MU < 0.3)) * nbar, "mu_gt_0.7": P(Fr, m & (MU > 0.7)) * nbar,
                                                   "r_expected_vs_data": float((W * (Fd * onp.conj(Fe)).real)[m].sum() / onp.sqrt((W * abs(Fd) ** 2)[m].sum() * (W * abs(Fe) ** 2)[m].sum())),
                                                   "resid_over_data": P(Fr, m) / P(Fd, m)}
    out[ph] = row; print(f"[floor] ph{ph}: {len(gs)} galaxies (expected {E.sum():.0f}); P_err/P_shot k .02-.1 / .1-.2 / .2-.3 / .3-.4: " + " ".join(f"{row[k]['Perr_over_Pshot']:.3f}" for k in ("0.02-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4")) +
          "; resid/data " + " ".join(f"{row[k]['resid_over_data']:.3f}" for k in ("0.02-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4")) + f"  ({time.time() - t0:.0f}s)", flush=True)
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / "hod_floor_sat.json", "w"), indent=1)
