"""SAMPLING_RESULTS 9.52: a real-HOD summary from one AbacusSummit base box (periodic 2 Gpc/h, 1024^3 CIC at the model's dx 1.953): same Zheng+07 'sat' recipe as abacus_tracer_validation (subsample particles as satellites), with THIS cosmology's RSD factor; same k bins as cosmo3_pk.
    python cosmo_prior_box.py NAME  (e.g. AbacusSummit_base_c130_ph000)  ->  $PSCRATCH/hyppm_runs/cosmo_prior/boxes/<NAME>.npz (y: (2, nb) P0, P2; header cosmology, CLASS P(k) at the file's redshift)"""
import json, os, re, sys, time
from pathlib import Path
import numpy as onp, scipy.fft as sf
from scipy.special import erf
from scipy.optimize import brentq
NAME = sys.argv[1]; ABA = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit"; OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior/boxes"); OUT.mkdir(parents=True, exist_ok=True); f = OUT / f"{NAME}.npz"
if f.exists():
    sys.exit(0)
t0 = time.time(); Z = 0.2; NBAR = 3e-4; BOX = float(os.environ.get("CP_BOX", 2000.0)); RES = int(round(BOX / (500.0 / 256))); SIG, DL1, ALPHA = 0.25, 0.55, 1.05
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
H = f"{ABA}/{NAME}/halos/z{Z:.3f}"; cat = CompaSOHaloCatalog(H, fields=["N", "x_L2com", "v_L2com", "npstartA", "npoutA"], subsamples=dict(A=True, rv=True), cleaned=False, filter_func=lambda h: h["N"] >= 500)
mp = float(cat.header["ParticleMassHMsun"]); hal = cat.halos; M = onp.asarray(hal["N"], onp.float64) * mp; x = (onp.asarray(hal["x_L2com"], onp.float64) + 0.5 * BOX) % BOX; v = onp.asarray(hal["v_L2com"], onp.float64); ps, pn = onp.asarray(hal["npstartA"], onp.int64), onp.asarray(hal["npoutA"], onp.int64); sp = (onp.asarray(cat.subsamples["pos"], onp.float64) + 0.5 * BOX) % BOX; sv = onp.asarray(cat.subsamples["vel"], onp.float64)
hdr = cat.header; Om = float(hdr["Omega_M"]); hh = float(hdr["H0"]) / 100; EZ = float(onp.sqrt(Om * (1 + Z) ** 3 + 1 - Om)); RF = (1 + Z) / (100.0 * EZ); print(f"read {len(M)} haloes, {len(sp)} particles, m_p {mp:.3e} ({time.time() - t0:.0f}s)", flush=True)
lM = onp.log10(M)
def mean_n(lmin):
    nc = 0.5 * (1 + erf((lM - lmin) / SIG)); return nc, nc * onp.clip((M - 10 ** lmin) / 10 ** (lmin + DL1), 0, None) ** ALPHA
lmin = brentq(lambda l: sum(a.sum() for a in mean_n(l)) / BOX ** 3 - NBAR, 11.5, 14.5); nc, ns = mean_n(lmin); rng = onp.random.default_rng(sum(map(ord, NAME))); cen = rng.random(len(M)) < nc; nsat = rng.poisson(ns); nsat[pn == 0] = 0; idx = onp.repeat(onp.arange(len(M)), nsat); pick = ps[idx] + (rng.random(len(idx)) * pn[idx]).astype(onp.int64)
pos = onp.concatenate([x[cen], sp[pick]]); vel = onp.concatenate([v[cen], sv[pick]]); s = pos.copy(); s[:, 2] = (s[:, 2] + vel[:, 2] * RF) % BOX; fsat = len(pick) / len(pos); del sp, sv, hal, cat
print(f"log M_min {lmin:.3f}, f_sat {fsat:.3f}, n {len(pos) / BOX ** 3:.3e}, minimum halo mass kept log {lM.min():.2f} ({time.time() - t0:.0f}s)", flush=True)
# CIC on the mesh, node convention as deposit_plain: cell i holds [i dx - , ...] -- checked against the cached small boxes by the gate
g = s / (BOX / RES); i0 = onp.floor(g).astype(onp.int64); d = g - i0; T = onp.zeros(RES ** 3)
for a in (0, 1):
    for b in (0, 1):
        for c in (0, 1):
            w_ = (d[:, 0] if a else 1 - d[:, 0]) * (d[:, 1] if b else 1 - d[:, 1]) * (d[:, 2] if c else 1 - d[:, 2]); ii = ((i0[:, 0] + a) % RES) * RES ** 2 + ((i0[:, 1] + b) % RES) * RES + (i0[:, 2] + c) % RES; T += onp.bincount(ii, w_, RES ** 3)
T = T.reshape((RES,) * 3); dl = T / T.mean() - 1.0; F = sf.rfftn(dl, workers=int(os.environ.get("CP_FFT", 16))); P = abs(F) ** 2 * BOX ** 3 / RES ** 6; del F, T
kf0 = 2 * onp.pi / 500.0; ed = kf0 * (0.5 + 2 * onp.arange(int((0.4 / kf0 - 0.5) / 2) + 1)); nb = len(ed) - 1; kf = 2 * onp.pi / BOX
k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf; s0 = onp.zeros(nb); s2 = onp.zeros(nb); cn = onp.zeros(nb); skx = onp.zeros(nb)
for ix in range(RES):                                   # plane by plane: 4 GB of k would be 64 GB of grid
    if abs(k1[ix]) > ed[-1]:
        continue
    km = onp.sqrt(k1[ix] ** 2 + k1[:, None] ** 2 + k3[None, :] ** 2); sel = (km > ed[0]) & (km < ed[-1])
    if not sel.any():
        continue
    w = onp.full(km.shape, 2.0); w[:, 0] = 1.0; w[:, -1] = 1.0; mu2 = (k3[None, :] / onp.where(km > 0, km, 1.0)) ** 2; ib = onp.digitize(km[sel], ed) - 1; Pp = P[ix][sel]; ww = w[sel]; s0 += onp.bincount(ib, ww * Pp, nb); s2 += onp.bincount(ib, ww * Pp * 2.5 * (3 * mu2[sel] - 1), nb); cn += onp.bincount(ib, ww, nb); skx += onp.bincount(ib, ww * km[sel], nb)
y = onp.stack([s0 / cn, s2 / cn]); import asdf, abacusnbody.data.asdf  # noqa
with asdf.open(ABA + "/abacussummit_headers.asdf") as a_:
    t_ = a_.tree[NAME]; cps = {k_: onp.asarray(v_) for k_, v_ in t_["CLASS_power_spectrum"].items()} if hasattr(t_["CLASS_power_spectrum"], "keys") else dict(arr=onp.asarray(t_["CLASS_power_spectrum"])); par = {k_: v_ for k_, v_ in t_["param"].items() if isinstance(v_, (int, float))}
onp.savez(str(f) + ".tmp.npz", y=y, cnt=cn, kc=skx / cn, n=float(len(pos)), fsat=fsat, lmin=lmin, sigma=dl.std(), par=json.dumps(par), **{"cps_" + k_: v_ for k_, v_ in cps.items()}); os.replace(str(f) + ".tmp.npz", f)
print(f"[box] {NAME}: Om {Om:.4f} h {hh:.4f} n_s {par.get('n_s')}; f_sat {fsat:.3f} ABSOLUTE sigma(delta) {dl.std():.3f}; P0 at k 0.1 {y[0][3]:.0f}, P2 {y[1][3]:.0f} ({time.time() - t0:.0f}s)", flush=True)
