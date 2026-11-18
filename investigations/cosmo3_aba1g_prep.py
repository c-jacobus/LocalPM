"""The continuous periodic 1 Gpc/h Abacus box as FIELD-LEVEL data on the 256^3 model grid (SAMPLING_RESULTS 9.142). CPU only.

    python cosmo3_aba1g_prep.py        ->  $PSCRATCH/hyppm_runs/cosmo3_dm/aba1g_ph100_512.npy   (galaxy field, mean 1, 512^3 CIC at dx 1.953)
                                           $PSCRATCH/hyppm_runs/cosmo3_sbi_aba256/sim_00100.npz  (d: 256^3 at dx 3.906, mean 1; p: the c000 fiducial)
                                           results/cosmo3_aba1g_prep.json                         (absolute checks)

AbacusSummit_highbase_c000_ph100 (1 Gpc/h, 3456^3, z = 0.2): the galaxy sample is cosmo_prior_box.py's recipe VERBATIM (Zheng+07 'sat': haloes N >= 500,
n = 3e-4, sigma 0.25, M1 = 10^0.55 M_min, alpha 1.05, satellites = subsample-A particles, RSD along z with this cosmology's factor, same random seed) --
so P0 / P2 of the 512^3 field must reproduce cosmo_prior/boxes/<NAME>.npz (9.52) to rounding: that is check 1, and it is the gate on this file.
512 -> 256: cosmo3_sbi_abacus.py prep's recipe (exact Fourier truncation, the fine CIC window divided out, the coarse one applied), as for the 31 small
boxes at 256 -> 128. NO true phases here (the highbase ICs are not regridded): sampling does not need them; true-phase calibration does.
Checks (absolute, READ FIRST rule): number density, f_sat, sigma / skewness / max of the galaxy overdensity at both grids, P0 / P2 against the 9.52 record.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import scipy.fft as sf
from scipy.optimize import brentq
from scipy.special import erf

NAME = "AbacusSummit_highbase_c000_ph100"; ABA = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit"; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); ROOT = Path(__file__).resolve().parents[1]
F512 = R / "cosmo3_dm/aba1g_ph100_512.npy"; OUT = R / "cosmo3_sbi_aba256"; OUT.mkdir(parents=True, exist_ok=True); NW = int(os.environ.get("CP_FFT", 32))
t0 = time.time(); Z = 0.2; NBAR = 3e-4; BOX = 1000.0; RES = 512; SIG, DL1, ALPHA = 0.25, 0.55, 1.05; chk = dict(name=NAME, z=Z, box=BOX)
if not F512.exists():
    from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
    H = f"{ABA}/{NAME}/halos/z{Z:.3f}"; cat = CompaSOHaloCatalog(H, fields=["N", "x_L2com", "v_L2com", "npstartA", "npoutA"], subsamples=dict(A=True, rv=True), cleaned=False, filter_func=lambda h: h["N"] >= 500)
    mp = float(cat.header["ParticleMassHMsun"]); hal = cat.halos; M = onp.asarray(hal["N"], onp.float64) * mp; x = (onp.asarray(hal["x_L2com"], onp.float64) + 0.5 * BOX) % BOX; v = onp.asarray(hal["v_L2com"], onp.float64)
    ps, pn = onp.asarray(hal["npstartA"], onp.int64), onp.asarray(hal["npoutA"], onp.int64); sp = (onp.asarray(cat.subsamples["pos"], onp.float64) + 0.5 * BOX) % BOX; sv = onp.asarray(cat.subsamples["vel"], onp.float64)
    hdr = cat.header; Om = float(hdr["Omega_M"]); hh = float(hdr["H0"]) / 100; EZ = float(onp.sqrt(Om * (1 + Z) ** 3 + 1 - Om)); RF = (1 + Z) / (100.0 * EZ); assert abs(float(hdr["BoxSize"]) - BOX) < 1e-6
    print(f"read {len(M)} haloes, {len(sp)} particles, m_p {mp:.3e}, Om {Om:.4f} h {hh:.4f} ({time.time() - t0:.0f}s)", flush=True); lM = onp.log10(M)

    def mean_n(lmin):
        nc = 0.5 * (1 + erf((lM - lmin) / SIG)); return nc, nc * onp.clip((M - 10 ** lmin) / 10 ** (lmin + DL1), 0, None) ** ALPHA

    lmin = brentq(lambda l: sum(a.sum() for a in mean_n(l)) / BOX ** 3 - NBAR, 11.5, 14.5); nc, ns = mean_n(lmin); rng = onp.random.default_rng(sum(map(ord, NAME))); cen = rng.random(len(M)) < nc; nsat = rng.poisson(ns); nsat[pn == 0] = 0
    idx = onp.repeat(onp.arange(len(M)), nsat); pick = ps[idx] + (rng.random(len(idx)) * pn[idx]).astype(onp.int64); pos = onp.concatenate([x[cen], sp[pick]]); vel = onp.concatenate([v[cen], sv[pick]])
    s = pos.copy(); s[:, 2] = (s[:, 2] + vel[:, 2] * RF) % BOX; fsat = len(pick) / len(pos); del sp, sv, hal, cat
    g = s / (BOX / RES); i0 = onp.floor(g).astype(onp.int64); d = g - i0; T = onp.zeros(RES ** 3)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w_ = (d[:, 0] if a else 1 - d[:, 0]) * (d[:, 1] if b else 1 - d[:, 1]) * (d[:, 2] if c else 1 - d[:, 2]); ii = ((i0[:, 0] + a) % RES) * RES ** 2 + ((i0[:, 1] + b) % RES) * RES + (i0[:, 2] + c) % RES; T += onp.bincount(ii, w_, RES ** 3)
    T = T.reshape((RES,) * 3); G5 = T / T.mean(); meta = dict(n=float(len(pos)), nbar=len(pos) / BOX ** 3, fsat=fsat, lmin=lmin, Om=Om, h=hh, vrms_los=float((vel[:, 2] * RF).std()))
    onp.save(str(F512) + ".tmp.npy", G5.astype(onp.float32)); os.replace(str(F512) + ".tmp.npy", F512); (F512.with_suffix(".json")).write_text(json.dumps(meta))
    print(f"log M_min {lmin:.3f}, f_sat {fsat:.3f}, n {meta['nbar']:.3e}, LOS displacement rms {meta['vrms_los']:.2f} Mpc/h ({time.time() - t0:.0f}s)", flush=True)
G5 = onp.load(F512).astype(onp.float64); meta = json.loads(F512.with_suffix(".json").read_text()); chk.update(meta)


def stats(dl):
    sd = dl.std(); return dict(sigma=float(sd), skew=float(((dl - dl.mean()) ** 3).mean() / sd ** 3), max=float(dl.max()), min=float(dl.min()), frac_gt10=float((dl > 10).mean()))


def multipoles(F, n, ed):                               # P0, P2 in the 9.52 bins from an rfftn of delta on an n^3 grid of this box, plane by plane
    P = abs(F) ** 2 * BOX ** 3 / n ** 6; kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(n, 1.0 / n) * kf; k3 = onp.fft.rfftfreq(n, 1.0 / n) * kf; nb = len(ed) - 1; s0 = onp.zeros(nb); s2 = onp.zeros(nb); cn = onp.zeros(nb)
    for ix in range(n):
        if abs(k1[ix]) > ed[-1]:
            continue
        km = onp.sqrt(k1[ix] ** 2 + k1[:, None] ** 2 + k3[None, :] ** 2); sel = (km > ed[0]) & (km < ed[-1])
        if not sel.any():
            continue
        w = onp.full(km.shape, 2.0); w[:, 0] = 1.0; w[:, -1] = 1.0; mu2 = (k3[None, :] / onp.where(km > 0, km, 1.0)) ** 2; ib = onp.digitize(km[sel], ed) - 1; Pp = P[ix][sel]; ww = w[sel]
        s0 += onp.bincount(ib, ww * Pp, nb); s2 += onp.bincount(ib, ww * Pp * 2.5 * (3 * mu2[sel] - 1), nb); cn += onp.bincount(ib, ww, nb)
    return s0 / cn, s2 / cn, cn


kf0 = 2 * onp.pi / 500.0; ed = kf0 * (0.5 + 2 * onp.arange(int((0.4 / kf0 - 0.5) / 2) + 1)); kc = 0.5 * (ed[:-1] + ed[1:])
F5 = sf.rfftn(G5 - 1.0, workers=NW); p0_5, p2_5, _ = multipoles(F5, RES, ed); ref = onp.load(R / f"cosmo_prior/boxes/{NAME}.npz"); st5 = stats(G5 - 1.0)
d0 = float(onp.abs(p0_5 / ref["y"][0] - 1).max()); d2 = float(onp.abs((p2_5 - ref["y"][1]) / ref["y"][0]).max())
print(f"[check 1] 512^3 field vs the 9.52 box record: max |P0 / P0_ref - 1| {d0:.2e}, max |P2 - P2_ref| / P0 {d2:.2e}  (must be rounding: same recipe, same seed)")
print(f"[check 2] n {chk['nbar']:.4e} (target 3e-4), f_sat {chk['fsat']:.3f} (record {float(ref['fsat']):.3f}), log M_min {chk['lmin']:.3f} (record {float(ref['lmin']):.3f}); Poisson 1/n {1 / chk['nbar']:.0f}")
print(f"[check 3] 512^3 dx 1.953: sigma(delta_g) {st5['sigma']:.3f} (record {float(ref['sigma']):.3f}) skew {st5['skew']:.1f} max {st5['max']:.0f} frac(delta > 10) {st5['frac_gt10']:.4f}")
assert d0 < 1e-3 and d2 < 1e-3, "the field does not reproduce the 9.52 record: the recipe drifted"

# 512 -> 256: exact truncation, CIC window of the fine grid out, of the coarse grid in (cosmo3_sbi_abacus.py prep)
n = 256; h = n // 2


def cic_window(m):
    k1 = 2 * onp.pi * onp.fft.fftfreq(m, BOX / m); k3 = 2 * onp.pi * onp.fft.rfftfreq(m, BOX / m); hh_ = BOX / m / 2; sc = lambda k: onp.sinc(k * hh_ / onp.pi) ** 2
    return sc(k1)[:, None, None] * sc(k1)[None, :, None] * sc(k3)[None, None, :]


idx = onp.r_[0:h, RES - h + 1:RES]; dst = onp.r_[0:h, h + 1:n]; Fo = onp.zeros((n, n, h + 1), complex); Fo[onp.ix_(dst, dst, onp.arange(h))] = (F5 / cic_window(RES))[onp.ix_(idx, idx, onp.arange(h))] * (n / RES) ** 3
Fo *= cic_window(n); d = 1.0 + sf.irfftn(Fo, s=(n,) * 3, workers=NW); st2 = stats(d - 1.0); p0_2, p2_2, cn = multipoles(sf.rfftn(d - 1.0, workers=NW), n, ed)
P0FID = onp.array([0.14302696453119998, 3.0366466285505247, 0.6736, 1.24808, 0.47837, -0.10194, -2.00395])
onp.savez(OUT / "sim_00100.npz", d=d.astype(onp.float32), p=P0FID, s8=0.8079)
dx = BOX / n; print(f"[check 4] 256^3 dx {dx:.3f}: mean {d.mean():.6f} sigma {st2['sigma']:.3f} skew {st2['skew']:.1f} max {st2['max']:.1f} min {st2['min']:.2f};  Poisson per-cell sigma at n: {1 / onp.sqrt(chk['nbar'] * dx ** 3):.3f}, model white noise (N_BAR 4.626e-4) {1 / onp.sqrt(4.62613e-4 * dx ** 3):.3f}")
print("[check 5] k, P0 (512), P0 (256, re-windowed), ratio, P2 / P0:   (the 256 field carries the coarse CIC window: ratio = W_256^2 shell average, -> 1 at low k)")
for i in range(0, len(kc), 2):
    print(f"   k {kc[i]:.3f}  P0 {p0_5[i]:8.0f}  {p0_2[i]:8.0f}  {p0_2[i] / p0_5[i]:.4f}   P2/P0 {p2_5[i] / p0_5[i]:+.3f}  modes {cn[i]:.0f}")
chk.update(check1=dict(dP0=d0, dP2=d2), stats512=st5, stats256=st2, k=kc.tolist(), P0_512=p0_5.tolist(), P2_512=p2_5.tolist(), P0_256=p0_2.tolist(), P2_256=p2_2.tolist(), modes=cn.tolist())
(ROOT / "results" / "cosmo3_aba1g_prep.json").write_text(json.dumps(chk, indent=1)); print(f"-> {OUT / 'sim_00100.npz'}, results/cosmo3_aba1g_prep.json ({time.time() - t0:.0f}s)")
