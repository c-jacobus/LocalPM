"""SAMPLING_RESULTS 9.48: the linear power of Abacus's own ICs on the data boxes, in the summary's bins, to compare with the forward's Eisenstein-Hu spectrum.
    python abacus_ic_power.py PHASE  -> $PSCRATCH/hyppm_runs/cosmo3_pk_sat/icp/ph<P>.npy   (unit growth through OUR D, amplitude uncorrected)"""
import os, sys
from pathlib import Path
import numpy as onp
ph = sys.argv[1]; sys.argv = sys.argv[:1]; D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/icp"); D.mkdir(exist_ok=True); f = D / f"ph{ph}.npy"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV
if False:
    pass
if not f.exists() and os.environ.get("IC_COARSE", "0") == "1":
    dL = AV.load_ic(ph); BOX, RES = 500.0, 256; kf = 2 * onp.pi / BOX
    k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf; km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0; ed = kf * (0.5 + 2 * onp.arange(int((0.4 / kf - 0.5) / 2) + 1)); ib = onp.digitize(km, ed) - 1; ok = (ib >= 0) & (ib < len(ed) - 1)
    P = abs(onp.fft.rfftn(dL)) ** 2 * BOX ** 3 / RES ** 6; nb = len(ed) - 1
    onp.save(f, onp.bincount(ib[ok], (w * P)[ok], nb) / onp.bincount(ib[ok], w[ok], nb))
# the fine version, one k_f per bin to k 0.5: for the transfer correction (only the boxes outside the data stack enter that fit)
g = D / f"fine_ph{ph}.npy"
if not g.exists():
    dL = AV.load_ic(ph); BOX, RES = 500.0, 256; kf = 2 * onp.pi / BOX
    k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf; km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0; ed = kf * (0.5 + onp.arange(int(0.5 / kf)))
    ib = onp.digitize(km, ed) - 1; ok = (ib >= 0) & (ib < len(ed) - 1); nb = len(ed) - 1; P = abs(onp.fft.rfftn(dL)) ** 2 * BOX ** 3 / RES ** 6
    onp.save(g, onp.bincount(ib[ok], (w * P)[ok], nb) / onp.bincount(ib[ok], w[ok], nb))
