"""AbacusSummit base c000 ph000 at dx = 0.98 (2048^3 lattice over the 2 Gpc/h box) for the matched-IC harness's SUB-VOLUME runs
(2026-11-20, user: "build the sub-volume harness and run Abacus at 2048^3"; P3M_HALO_CORRECTION_DESIGN.md sec 13.9).

  psi1_2048 : from Abacus's OWN ic_dens_N2048.asdf: delta -> psi_1 = i k / k^2 delta (spectral, Nyquist planes zeroed), aligned and
              normalised to the harness's validated 1024^3 field (abacus2g dL_1024, built from ic_dens_N1152) on the modes both carry:
              the sub-cell offset between the two IC grids is FITTED (phase gradient of the cross spectrum) and removed, the amplitude
              is the least-squares ratio (must be flat in k), then the CB normalisation 1 / 1.011618 of abacus2gcb (SAMPLING_RESULTS 9.74).
  psi2_2048 : abacus2gcb's psi2_1024 band-limited onto the 2048 lattice (exact Fourier zero-padding): psi_2 above the 1024 lattice's
              Nyquist (k > 1.6 h/Mpc) is omitted -- at the 2LPT start (a = 0.1) psi_2 / psi_1 ~ 3/7 D, and its k > 1.6 part is negligible.
  ABSOLUTE checks (CLAUDE.md): sigma_8 of the final field vs abacus2gcb's sigma8_field_cb (0.8122; sigma_8 is carried by k < 0.5, so
  the two lattices must agree to < 0.5%), std(delta_L) per lattice, and the post-alignment cross-correlation r(k) with the 1024 field.
Memory: ~140 GB host (one 2048^3 complex64 spectrum + one work array + the FFT's output): run on a full GPU / CPU node, not jupyter.
    python abacus_2048_prep.py        -> quijote_hr_matched/abacus2gcb/{psi1_2048,psi2_2048}.npy (103 GB each), prep_2048.json
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import scipy.fft as sfft

N, N1, BOX = 2048, 1024, 2000.0
DX = BOX / N
F_CB = 1.011618
IC = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000/ic_dens_N2048.asdf"
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/abacus2gcb")
D1024 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/abacus2g/dL_1024.npy")
W = -1
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)


def kvec(n, box):
    k1 = (2 * onp.pi * onp.fft.fftfreq(n, box / n)).astype(onp.float32)
    kz = (2 * onp.pi * onp.fft.rfftfreq(n, box / n)).astype(onp.float32)
    return k1, kz


def low_block(c, n_lo):
    """the (n_lo, n_lo, n_lo // 2 + 1) low-k block of a larger rfft spectrum (Nyquist planes of the small grid included)"""
    h = n_lo // 2
    ix = onp.r_[0:h, c.shape[0] - h:c.shape[0]]
    return c[ix][:, ix][:, :, :h + 1]


def main():
    import abacusnbody.data.asdf  # noqa: F401 -- registers the blosc decompressor
    import asdf
    with asdf.open(IC, lazy_load=False, memmap=False) as af:
        d = onp.asarray(af.tree["data"]["density"] if "density" in af.tree["data"] else next(iter(af.tree["data"].values())), onp.float32)
    assert d.shape == (N, N, N), d.shape
    log(f"ic_dens_N2048 read: mean {d.mean():.3e} std {d.std():.4e}")
    dk = sfft.rfftn(d, workers=W)
    del d
    dk[0, 0, 0] = 0
    k1, kz = kvec(N, BOX)
    # ---- align + normalise against the validated 1024 field on the shared modes
    B = sfft.rfftn(onp.load(D1024).astype(onp.float32), workers=W)
    A = low_block(dk, N1) / 8.0                                   # same real-space normalisation on the 1024 grid
    k1s, kzs = kvec(N1, BOX)
    KX, KY, KZ = k1s[:, None, None], k1s[None, :, None], kzs[None, None, :]
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    nyq1 = onp.pi / (BOX / N1)
    ok = (K > 0) & (K < 0.6 * nyq1) & (onp.abs(KX) < nyq1 * 0.999) & (onp.abs(KY) < nyq1 * 0.999) & (KZ < nyq1 * 0.999)

    def stats(A_, tag):
        edges = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5]
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = ok & (K >= lo) & (K < hi)
            ab = (A_[s] * onp.conj(B[s])).real.sum(dtype=onp.float64)
            aa = (onp.abs(A_[s]) ** 2).sum(dtype=onp.float64); bb = (onp.abs(B[s]) ** 2).sum(dtype=onp.float64)
            rows.append((lo, hi, ab / onp.sqrt(aa * bb), onp.sqrt(bb / aa)))
        log(tag + " r / amplitude ratio (1024 / 2048) per band: " + "; ".join(f"{lo}-{hi}: r {r:.6f} a {a:.5f}" for lo, hi, r, a in rows))
        return rows
    pre = stats(A, "before alignment:")
    # sub-cell offset: arg(A B*) = k . s for a pure shift; weighted least squares on well-correlated modes (k < 0.5)
    s = ok & (K < 0.5)
    X = onp.stack([onp.broadcast_to(KX, K.shape)[s], onp.broadcast_to(KY, K.shape)[s], onp.broadcast_to(KZ, K.shape)[s]], 1).astype(onp.float64)
    cr = A[s] * onp.conj(B[s])
    ph = onp.angle(cr).astype(onp.float64); w = onp.abs(cr).astype(onp.float64)
    shift = onp.linalg.lstsq(X * w[:, None], ph * w, rcond=None)[0]
    log(f"fitted offset of the 2048 grid vs the 1024 grid: {shift} Mpc/h (cells: {shift / DX})")
    A = A * onp.exp(-1j * (KX * shift[0] + KY * shift[1] + KZ * shift[2])).astype(onp.complex64)
    post = stats(A, "after alignment: ")
    amp = float(onp.median([a for lo, hi, r, a in post[1:5]]))
    flat = max(abs(a / amp - 1) for lo, hi, r, a in post[1:5])
    log(f"amplitude 1024 / 2048 = {amp:.6f} (flat within {flat:.2e} over k 0.05-1)")
    assert flat < 0.01 and min(r for lo, hi, r, a in post[1:5]) > 0.999, "the 2048 and 1024 fields do not agree"
    del A, B, K, KX, KY, KZ, ok, X, cr, ph, w
    # ---- apply to the full spectrum: shift, amplitude, CB normalisation; Nyquist planes zeroed
    fac = onp.float32(amp / F_CB)
    nyq = onp.pi / DX
    for i0 in range(0, N, 128):
        kx = k1[i0:i0 + 128, None, None]
        dk[i0:i0 + 128] *= (fac * onp.exp(-1j * (kx * shift[0] + k1[None, :, None] * shift[1] + kz[None, None, :] * shift[2]))).astype(onp.complex64)
    dk[N // 2] = 0; dk[:, N // 2] = 0; dk[:, :, -1] = 0
    # ---- absolute checks: sigma_8 (top hat 8 Mpc/h) and std(delta_L)
    s8 = 0.0; var = 0.0
    for i0 in range(0, N, 128):
        kx = k1[i0:i0 + 128, None, None]
        K2 = kx ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2
        x8 = onp.sqrt(K2) * 8.0
        W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
        wH = onp.full(K2.shape, 2.0, onp.float32); wH[..., 0] = 1.0; wH[..., -1] = 1.0
        p = onp.abs(dk[i0:i0 + 128]) ** 2
        s8 += float((wH * p * W8 ** 2).sum(dtype=onp.float64)); var += float((wH * p).sum(dtype=onp.float64))
    s8 = onp.sqrt(s8) / N ** 3; std = onp.sqrt(var) / N ** 3
    ref = json.load(open(OUT / "prep.json"))["res1024"]
    log(f"ABSOLUTE: sigma_8 of the 2048 field {s8:.5f} vs abacus2gcb's 1024 field {ref['sigma8_field_cb']:.5f} (ratio {s8 / ref['sigma8_field_cb']:.5f}); "
        f"std(delta_L) 2048 {std:.4f} vs 1024 {ref['std_dL'] / F_CB:.4f} (more small-scale power: must be larger)")
    assert abs(s8 / ref["sigma8_field_cb"] - 1) < 5e-3 and std > ref["std_dL"] / F_CB
    # ---- psi_1 = i k / k^2 delta, component by component into the memmap
    P1 = onp.lib.format.open_memmap(OUT / "psi1_2048.npy", mode="w+", dtype=onp.float32, shape=(N, N, N, 3))
    for a in range(3):
        tmp = onp.empty_like(dk)
        for i0 in range(0, N, 128):
            kx = k1[i0:i0 + 128, None, None]
            K2 = kx ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2
            ka = (kx, k1[None, :, None], kz[None, None, :])[a]
            tmp[i0:i0 + 128] = dk[i0:i0 + 128] * (1j * onp.where(K2 > 0, ka / onp.where(K2 > 0, K2, 1), 0)).astype(onp.complex64)
        f = sfft.irfftn(tmp, s=(N,) * 3, workers=W, overwrite_x=True).astype(onp.float32)
        del tmp
        for i0 in range(0, N, 128):
            P1[i0:i0 + 128, ..., a] = f[i0:i0 + 128]
        log(f"psi_1[{a}] written: std {f.std():.4f} Mpc/h")
        del f
    P1.flush(); del P1, dk
    # ---- psi_2: the 1024 field's psi_2, band-limited onto the 2048 lattice
    p21 = onp.load(OUT / "psi2_1024.npy", mmap_mode="r")
    P2 = onp.lib.format.open_memmap(OUT / "psi2_2048.npy", mode="w+", dtype=onp.float32, shape=(N, N, N, 3))
    h = N1 // 2
    for a in range(3):
        c = sfft.rfftn(onp.asarray(p21[..., a], onp.float32), workers=W)
        c[h] = 0; c[:, h] = 0; c[:, :, -1] = 0
        big = onp.zeros((N, N, N // 2 + 1), onp.complex64)
        ix = onp.r_[0:h, N - h:N]
        big[onp.ix_(ix, ix, onp.arange(h + 1))] = 8.0 * c
        del c
        f = sfft.irfftn(big, s=(N,) * 3, workers=W, overwrite_x=True).astype(onp.float32)
        del big
        for i0 in range(0, N, 128):
            P2[i0:i0 + 128, ..., a] = f[i0:i0 + 128]
        log(f"psi_2[{a}] written: std {f.std():.4f} Mpc/h (1024: {float(onp.asarray(p21[::4, ::4, ::4, a]).std()):.4f})")
        del f
    P2.flush(); del P2
    rec = dict(sim="abacus2gcb", res=N, box=BOX, offset_vs_1024_mpch=shift.tolist(), amplitude_vs_ic_dens=amp, flatness=flat,
               bands_before=pre, bands_after=post, sigma8_field=s8, sigma8_field_1024_cb=ref["sigma8_field_cb"], std_dL=std,
               psi2="psi2_1024 band-limited to the 2048 lattice", t=time.time() - t0)
    (OUT / "prep_2048.json").write_text(json.dumps(rec, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
