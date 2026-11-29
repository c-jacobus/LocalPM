"""Noise calibration of the Abacus DM likelihood in the pyramid's own metric (SAMPLING_RESULTS 9.173).

    python abacus_noise_calibration.py   (CPU; reads $R/cosmo3_sbi_dm128/fwd_mf2_0<box>.npz) -> results/abacus_noise_calibration.json,
                                          $R/cosmo3_sbi_dm128/noise_k2_mf2.json (read by the launchers)

The likelihood assumes WHITE noise of power 1 / OM_NBAR. Measured here, per pyramid level l and coarse-grid k band: the power of the coarse residual
A_l (d - m) on the 15 train boxes divided by the power A_l gives unit white noise (Monte Carlo) = the EFFECTIVE noise power N_eff(k) the likelihood should
have assumed. Then the two-parameter model N(k) = n0 (1 + c L(k)), L the 7-point Laplacian's symbol in FINE cells (a local operator on the fine grid:
Sigma = n0 (1 + c L), no FFT), fitted per level to N_eff(k) with mode-count weights, and checked on the 4 held-out boxes (N_eff / N per band, and the
overall chi^2 per coarse cell). Also the white-only recalibration (c = 0)."""
import json
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128"); TEST = ["3000", "3001", "3002", "3003"]; boxes = sorted(f.name[9:13] for f in R.glob("fwd_mf2_0*.npz")); train = [b for b in boxes if b not in TEST]
n, BOX = 128, 500.0; dx = BOX / n; rng = np.random.default_rng(1); out = {}
k1 = 2 * np.pi * np.fft.fftfreq(n, dx); k3 = 2 * np.pi * np.fft.rfftfreq(n, dx); LF = (6 - 2 * np.cos(k1 * dx)[:, None, None] - 2 * np.cos(k1 * dx)[None, :, None] - 2 * np.cos(k3 * dx)[None, None, :])   # fine 7-point symbol


def pyr(x, l):
    for _ in range(l):
        for ax in range(3):
            xp = np.pad(x, [(1, 1) if a == ax else (0, 0) for a in range(3)], mode="reflect"); s = lambda o: tuple(slice(o, o + x.shape[a]) if a == ax else slice(None) for a in range(3))
            x = 0.25 * xp[s(0)] + 0.5 * xp[s(1)] + 0.25 * xp[s(2)]
        x = x[::2, ::2, ::2]
    return x


Z = {b: np.load(R / f"fwd_mf2_0{b}.npz") for b in boxes}; RES = {b: Z[b]["d"].astype(float) - Z[b]["m"].astype(float) for b in boxes}
white = [rng.standard_normal((n, n, n)) for _ in range(12)]; col = lambda w, c: np.fft.irfftn(np.fft.rfftn(w) * np.sqrt(np.maximum(1 + c * LF, 1e-6)), s=(n,) * 3, axes=(0, 1, 2))
for l in (1, 2, 3):
    m = n // 2 ** l; dc = BOX / m; q1 = 2 * np.pi * np.fft.fftfreq(m, dc); q3 = 2 * np.pi * np.fft.rfftfreq(m, dc); KM = np.sqrt(q1[:, None, None] ** 2 + q1[None, :, None] ** 2 + q3[None, None, :] ** 2)
    kf = 2 * np.pi / BOX; ED = np.arange(0.5, m // 2 + 1.5, max(1, m // 16)) * kf; IB = np.digitize(KM, ED) - 1; nb = len(ED) - 1; ok = (IB >= 0) & (IB < nb); W = np.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1
    NM = np.bincount(IB[ok], W[ok], nb); band = lambda x: np.bincount(IB[ok], (W * x)[ok], nb) / NM; KB = band(KM); P = lambda y: band(np.abs(np.fft.rfftn(y - y.mean())) ** 2)
    unit = dx ** 3                                           # white noise of power N (Mpc/h)^3 has fine-cell variance N / dx^3: P[A w] x N / dx^3
    Pw = np.mean([P(pyr(w, l)) for w in white], 0) / unit; Ptr = np.mean([P(pyr(RES[b], l)) for b in train], 0); Pte = np.mean([P(pyr(RES[b], l)) for b in TEST], 0); Neff = Ptr / Pw
    best = None
    for c in np.r_[0.0, np.geomspace(0.05, 20, 60)]:
        Pc = np.mean([P(pyr(col(w, c), l)) for w in white[:6]], 0) / unit; n0 = np.sum(NM * Ptr / Pc) / NM.sum(); chi = float(np.sum(NM * (Ptr / (n0 * Pc) - 1) ** 2) / NM.sum())
        if c == 0.0:
            w0 = (n0, chi, Pc)
        if best is None or chi < best[0]:
            best = (chi, c, n0, Pc)
    chi, c, n0, Pc = best; allm = lambda x: float(np.sum(NM * x) / NM.sum())
    out[f"L{l}"] = dict(k=KB.tolist(), N_eff=Neff.tolist(), white_n0=float(w0[0]), white_rms_misfit=float(np.sqrt(w0[1])), n0=float(n0), c=float(c), rms_misfit=float(np.sqrt(chi)), nbar_white=float(1 / w0[0]), nbar_k2=float(1 / n0),
                        test_ratio_white=(Pte / (w0[0] * w0[2])).tolist(), test_ratio_k2=(Pte / (n0 * Pc)).tolist(), test_chi2_white=allm(Pte / (w0[0] * w0[2])), test_chi2_k2=allm(Pte / (n0 * Pc)))
    print(f"level {l} (cells {dc:.1f} Mpc/h): effective noise power N_eff(k) in (Mpc/h)^3 over coarse k\n   k      " + " ".join(f"{v:6.3f}" for v in KB) + "\n   N_eff  " + " ".join(f"{v:6.2f}" for v in Neff))
    print(f"   white fit: N = {w0[0]:.3f} (OM_NBAR {1 / w0[0]:.4f}), rms misfit over modes {np.sqrt(w0[1]):.3f}; held-out N_eff / N per band " + " ".join(f"{v:.2f}" for v in Pte / (w0[0] * w0[2])))
    print(f"   N = n0 (1 + c L): n0 = {n0:.3f} (OM_NBAR {1 / n0:.4f}), c = {c:.3f} fine cells^2 (= {c * dx ** 2:.1f} (Mpc/h)^2 k^2 at low k), rms misfit {np.sqrt(chi):.3f}; held-out per band " + " ".join(f"{v:.2f}" for v in Pte / (n0 * Pc)))
(Path(__file__).resolve().parents[1] / "results" / "abacus_noise_calibration.json").write_text(json.dumps(out, indent=1)); (R / "noise_k2_mf2.json").write_text(json.dumps({k: dict(nbar_white=v["nbar_white"], nbar=v["nbar_k2"], c=v["c"]) for k, v in out.items()}, indent=1))
