"""SAMPLING_RESULTS 9.70: map a shell Fisher F(k) (the partial-coordinate weights a = F/(1+F) and the mass 1 + F) from one periodic grid to
another at the SAME dx by |k| (the 9.38 construction that made omega_fisher_per256_s3x_g2_from128.npy): shell-average the source by |k|,
interpolate in ln k onto the destination grid (edge values beyond the source's range; k = 0 -> the lowest shell).
    python fisher_map_k.py SRC.npy RES_SRC BOX_SRC DST.npy RES_DST BOX_DST"""
import sys
import numpy as np

src, rs, bs, dst, rd, bd = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5]), float(sys.argv[6])


def kgrid(res, box):
    dx = box / res
    k1 = 2 * np.pi * np.fft.fftfreq(res, dx); kz = 2 * np.pi * np.fft.rfftfreq(res, dx)
    return np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)


F = np.load(src); ks = kgrid(rs, bs); assert F.shape == ks.shape, (F.shape, ks.shape)
kf = 2 * np.pi / bs; nb = int(ks.max() / kf) + 2; ib = np.minimum((ks / kf).astype(int), nb - 1)
w = np.full(ks.shape[-1], 2.0); w[0] = 1.0; w[-1] = 1.0; w = np.broadcast_to(w, ks.shape)
num = np.bincount(ib.ravel(), (w * F).ravel(), nb); den = np.bincount(ib.ravel(), w.ravel(), nb); kc = np.bincount(ib.ravel(), (w * ks).ravel(), nb)
ok = den > 0; Fs, kcs = num[ok] / den[ok], kc[ok] / den[ok]; ok2 = kcs > 0; Fs, kcs = Fs[ok2], kcs[ok2]
kd = kgrid(rd, bd); Fd = np.exp(np.interp(np.log(np.where(kd > 0, kd, kcs[0])), np.log(kcs), np.log(np.maximum(Fs, 1e-12))))
np.save(dst, Fd)
print(f"{src} ({rs}^3, {bs}) -> {dst} ({rd}^3, {bd}): F at k 0.05 / 0.1 / 0.2 / 0.4: " + " ".join(f"{np.exp(np.interp(np.log(k), np.log(kcs), np.log(np.maximum(Fs, 1e-12)))):.1f}" for k in (0.05, 0.1, 0.2, 0.4)) + f"; dest F range {Fd.min():.2e}-{Fd.max():.2e}, dest k_min {kd[kd > 0].min():.4f}")
