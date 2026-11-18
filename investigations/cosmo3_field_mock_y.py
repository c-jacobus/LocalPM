# SAMPLING_RESULTS 9.58: P0, P2 of the exact field the self-mock field chains condition on (OM_SEED, OM_NOISE_SEED), in cosmo3_pk's bins, for the P(k) counterpart of those chains. Same normalisation as cosmo3_pk's Abacus targets: delta = field / mean - 1.
import os, sys
import numpy as onp
sys.argv = [sys.argv[0], "import"]; import cosmo3 as C3; M = C3.M
PO = M.Posterior(); d = onp.asarray(PO.data, onp.float64); print(f"ABSOLUTE: field mean {d.mean():.4f}, sigma {d.std():.3f}, skew {((d - d.mean()) ** 3).mean() / d.std() ** 3:+.2f}, max {d.max():.1f}; shape {d.shape}", flush=True)
RES, BOX, KMAX, DKF = 256, 500.0, 0.4, 2; kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf; kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij"); km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2); mu = onp.where(km > 0, kz / onp.where(km > 0, km, 1.0), 0.0)
w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0; ed = kf * (0.5 + DKF * onp.arange(int((KMAX / kf - 0.5) / DKF) + 1)); ib = onp.digitize(km, ed) - 1; nb = len(ed) - 1; ok = (ib >= 0) & (ib < nb); cnt = onp.bincount(ib[ok], w[ok], nb)
P = onp.abs(onp.fft.rfftn(d / d.mean() - 1.0)) ** 2 * BOX ** 3 / RES ** 6; y = onp.stack([onp.bincount(ib[ok], (w * P)[ok], nb) / cnt, 5 * onp.bincount(ib[ok], (w * P * 0.5 * (3 * mu ** 2 - 1))[ok], nb) / cnt])
onp.savez(sys.path[0] + "/../results/cosmo3_field_mock5_y.npz", y=y, cnt=cnt); print("P0", onp.round(y[0][:12], 0), "\nP2", onp.round(y[1][:12], 0), flush=True)
