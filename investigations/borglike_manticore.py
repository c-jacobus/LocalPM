"""BORG / Manticore-style analysis vs ours (2026-11-14, user: "Use fastPM stand-in, get mosaic timings and confirm that we can outperform them on
the BORG/MANTICORE style analyses").

Manticore II (McAlpine+ 2026, arXiv:2606.10020 sec 2.2): (4096 Mpc/h)^3 as 4 x 4 x 4 = 64 PERIODIC BORG tiles of 1024 Mpc/h on 256^3 (dx = 4 Mpc/h),
a 64 Mpc/h (16-voxel) buffer inside every face (core 224^3 kept), tiles inferred independently and concatenated. BORG's COLA settings are not
stated in that paper; the stand-in is FastPM force_mode = cola at BORG's published COLA20 (Stopyra+ 2023): 2LPT at z = 69, 20 steps linear in a,
1x force mesh (and 2x), on the SAME matched linear field as every benchmark (Quijote fiducial #0's own phases).

    python borglike_manticore.py ic                       -> FastPM read_lineark of the matched field at 256^3 / 1 Gpc/h (exact Fourier truncation)
    python borglike_manticore.py score TAG SNAPDIR        -> CIC at the field's OWN 256^3 mesh, scored vs Quijote truncated to 256^3
    python borglike_manticore.py compare                  -> results/borglike_manticore_accuracy.json (+ ours / FastPM-512 truncated)"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

sys.argv_saved = list(sys.argv)
REPO = Path(__file__).resolve().parents[1]
OUT0 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes")
CFS = Path("/global/cfs/cdirs/nyx/cjacobus_bench_codes")
WD = Path("/pscratch/sd/c/cjacobus/hyppm_runs/borglike_manticore")
TRUTH = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare/quijote_true_delta_deconv_res512_z0.npy")
BOX, N = 1000.0, 256
DX = BOX / N
BANDS = [0.0063, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75]


def fourier_downsample(delta, n2):
    """exact band-limited restriction n1 -> n2 (Nyquist planes of n2 dropped)."""
    n1 = delta.shape[0]
    dk = onp.fft.rfftn(onp.asarray(delta, onp.float64))
    h = n2 // 2
    out = onp.zeros((n2, n2, h + 1), complex)
    for sx in (slice(0, h), slice(-h, None)):
        for sy in (slice(0, h), slice(-h, None)):
            out[sx, sy, :h] = dk[sx, sy, :h]
    out[h, :, :] = 0; out[:, h, :] = 0
    return onp.fft.irfftn(out, s=(n2,) * 3) * (n2 / n1) ** 3


def kgrid(n=N, d=DX):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def bands(a, b):
    """k-resolved P_a/P_b - 1 and 1 - r: power aggregated over the shell first, then the ratio."""
    fa, fb = onp.fft.rfftn(a), onp.fft.rfftn(b)
    kx, ky, kz = kgrid(a.shape[0], BOX / a.shape[0])
    k = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    w = onp.ones_like(k); w[..., 1:-1] = 2.0                  # rfft half-plane weights
    out = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (k >= lo) & (k < hi)
        paa = (w[m] * abs(fa[m]) ** 2).sum(); pbb = (w[m] * abs(fb[m]) ** 2).sum(); pab = (w[m] * (fa[m] * fb[m].conj()).real).sum()
        out.append(dict(k_lo=lo, k_hi=hi, n_modes=int(w[m].sum()), P_ratio_minus_1=float(paa / pbb - 1), one_minus_r=float(1 - pab / onp.sqrt(paa * pbb))))
    return out


def absolute(d):
    s = d.std()
    return dict(sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()), frac_gt_10=float((d > 10).mean()))


def cic_deconv(pos, n=N):
    """CIC deposit at n^3 (1 particle / cell), CIC window removed."""
    g = pos / (BOX / n)
    i0 = onp.floor(g).astype(onp.int64); f = g - i0
    mesh = onp.zeros(n ** 3)
    for dx_ in (0, 1):
        wx = f[:, 0] if dx_ else 1 - f[:, 0]
        for dy_ in (0, 1):
            wy = f[:, 1] if dy_ else 1 - f[:, 1]
            for dz_ in (0, 1):
                wz = f[:, 2] if dz_ else 1 - f[:, 2]
                idx = (((i0[:, 0] + dx_) % n) * n + (i0[:, 1] + dy_) % n) * n + (i0[:, 2] + dz_) % n
                mesh += onp.bincount(idx, wx * wy * wz, n ** 3)
    delta = mesh.reshape((n,) * 3) / (pos.shape[0] / n ** 3) - 1.0
    kx, ky, kz = kgrid(n, BOX / n)
    s = lambda x: onp.where(abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))
    W = (s(kx * BOX / n / 2) * s(ky * BOX / n / 2) * s(kz * BOX / n / 2)) ** 2
    return onp.fft.irfftn(onp.fft.rfftn(delta) / W, s=delta.shape)


def truth256():
    p = WD / "truth_256.npy"
    if not p.exists():
        WD.mkdir(parents=True, exist_ok=True)
        onp.save(p, fourier_downsample(onp.load(TRUTH), N).astype(onp.float32))
    return onp.load(p).astype(onp.float64)


if __name__ == "__main__":
    mode = sys.argv[1]
    sys.argv = ["x", "none"]
    import bench_codes_matched_ic as BC                      # noqa: E402  (bigfile helpers)
    if mode == "ic":
        dL = onp.load(OUT0 / "dL_quijote_512.npy").astype(onp.float64)
        dL256 = fourier_downsample(dL, N)
        kx, ky, kz = kgrid()
        k = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
        R = 8.0; x = k * R
        W = onp.where(x > 1e-8, 3 * (onp.sin(x) - x * onp.cos(x)) / onp.where(x > 1e-8, x, 1) ** 3, 1.0)
        dk = onp.fft.rfftn(dL256)
        wgt = onp.ones_like(k); wgt[..., 1:-1] = 2.0
        s8 = onp.sqrt((wgt * abs(dk * W) ** 2).sum() / N ** 6)
        print(f"[ic] 256^3 band-limited linear field: std {dL256.std():.4f} (512^3: {dL.std():.4f}); sigma_8 of the band-limited field {s8:.4f} "
              f"(Quijote 0.834 full band; the 256^3 band lacks k > 0.80)", flush=True)
        d = WD / "lineark256" / "LinearDensityK"; d.mkdir(parents=True, exist_ok=True)
        dkf = (dk / N ** 3).astype(onp.complex64)            # FastPM: rfftn / N^3
        buf = dkf.tobytes(); cs, sv = BC._bf_cksum(buf)
        (d / "000000").write_bytes(buf)
        (d / "header").write_text(f"DTYPE: <c8\nNMEMB: 1\nNFILE: 1\n000000: {dkf.size} : {cs} : {sv}\n")
        (d / "attr-v2").write_text(BC._bf_attr("BoxSize", onp.array([BOX], "<f8")) + BC._bf_attr("Nmesh", onp.array([N], "<i4"))
                                   + BC._bf_attr("ndarray.ndim", onp.array([3], "<i4")) + BC._bf_attr("ndarray.shape", onp.array(dkf.shape, "<i8"))
                                   + BC._bf_attr("ndarray.strides", onp.array([dkf.shape[1] * dkf.shape[2], dkf.shape[2], 1], "<i8")))
        json.dump(dict(sigma8_bandlimited_256=float(s8), std_256=float(dL256.std())), open(WD / "ic_check.json", "w"))
        print("[ic] wrote", d, flush=True)
    elif mode == "score":
        tag, snap = sys.argv_saved[2], Path(sys.argv_saved[3])
        pos = BC._bf_read(snap / "1" / "Position", "<f4", 3).astype(onp.float64) % BOX
        assert pos.shape[0] == N ** 3, pos.shape
        d = cic_deconv(pos)
        rec = dict(tag=tag, evolved=absolute(d), vs_quijote=bands(d, truth256()))
        onp.save(WD / f"delta_{tag}.npy", d.astype(onp.float32))
        (WD / f"score_{tag}.json").write_text(json.dumps(rec, indent=1))
        print(f"[score] {tag}: evolved {rec['evolved']}", flush=True)
        print("  " + "  ".join(f"{b['k_lo']:.2f}-{b['k_hi']:.2f} {100 * b['P_ratio_minus_1']:+.2f}% {b['one_minus_r']:.1e}" for b in rec["vs_quijote"]))
