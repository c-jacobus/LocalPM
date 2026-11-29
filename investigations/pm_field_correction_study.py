"""Field-level corrections of the PM matter field against Abacus (SAMPLING_RESULTS 9.167; user 2026-11-19: "delta_PM -> (1 + alpha k^2) delta_PM ... a laplace
kernel in real space ... sums of basis kernels ... one or more parameters to marginalize over").

    python pm_field_correction_study.py      (CPU; reads $R/cosmo3_sbi_dm128/fwd_mf2_0<box>.npz of cosmo3_dmpyr_boxes.py: m = the forward at the true theta and
                                              phases, d = Abacus, 128^3 / 500 Mpc/h, z = 0.2, 2x force mesh) -> results/pm_field_correction_study.json

Model: d ~ m + sum_i a_i O_i[m - 1], O_i REAL-SPACE operators of the model's own density (linear in the a_i: least squares; marginalisable analytically).
Operators: `d` identity (amplitude), `lap`, `lap2`, `lap3` powers of the 7-point Laplacian in fine cells (-(k dx)^2 at low k), `gR` Gaussian smoothing at
R Mpc/h (separable in real space; evaluated here by FFT), `sq` delta^2 - <delta^2>, `sqR` (g_R delta)^2 - mean, `lapsq` Laplacian of delta^2.
Fit per TRAIN box (15) in the metric of the pyramid likelihood at level l (least squares on the Gaussian-pyramid coarse field A_l; l = 0: the fine grid),
coefficients = train mean; evaluated on the 4 held-out boxes: coarse residual variance against no correction, and per k shell the remaining least-squares
transfer P_x / P_model - 1 and 1 - r. `fftT` = the shell-wise transfer of 9.164 (reference: the best isotropic linear map).
"""
import json, itertools
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128"); n, BOX = 128, 500.0; dx = BOX / n; TEST = ["3000", "3001", "3002", "3003"]
boxes = sorted(f.name[9:13] for f in R.glob("fwd_mf2_0*.npz")); train = [b for b in boxes if b not in TEST]
k1 = 2 * np.pi * np.fft.fftfreq(n, dx); k3 = 2 * np.pi * np.fft.rfftfreq(n, dx); KX, KY, KZ = np.meshgrid(k1, k1, k3, indexing="ij"); K2 = KX ** 2 + KY ** 2 + KZ ** 2; KM = np.sqrt(K2)
LAM = -(6 - 2 * np.cos(KX * dx) - 2 * np.cos(KY * dx) - 2 * np.cos(KZ * dx))              # the 7-point Laplacian's symbol in fine cells
W = np.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ED = np.array([0.02, 0.07, 0.12, 0.17, 0.22, 0.32, 0.42, 0.6, 0.8]); IB = np.digitize(KM, ED) - 1; nb = len(ED) - 1; ok = (IB >= 0) & (IB < nb)
band = lambda x: np.bincount(IB[ok], (W * x)[ok], nb) / np.bincount(IB[ok], W[ok], nb); KB = band(KM); rf, irf = np.fft.rfftn, lambda x: np.fft.irfftn(x, s=(n,) * 3, axes=(0, 1, 2))
zt = np.load(R / "tfield128_mf2.npz"); TG = np.interp(KM, zt["k"], zt["T"]); TG[0, 0, 0] = 1.0


def pyr(x, l):
    for _ in range(l):
        for ax in range(3):
            xp = np.pad(x, [(1, 1) if a == ax else (0, 0) for a in range(3)], mode="reflect"); s = lambda o: tuple(slice(o, o + x.shape[a]) if a == ax else slice(None) for a in range(3))
            x = 0.25 * xp[s(0)] + 0.5 * xp[s(1)] + 0.25 * xp[s(2)]
        x = x[::2, ::2, ::2]
    return x


def ops(m):
    dl = m - m.mean(); F = rf(dl); g = lambda Rs: irf(F * np.exp(-0.5 * K2 * Rs ** 2)); o = dict(d=dl, lap=irf(F * LAM), lap2=irf(F * LAM ** 2), lap3=irf(F * LAM ** 3))
    for Rs in (4, 8, 16, 32):
        o[f"g{Rs}"] = g(Rs)
    c = lambda x: x - x.mean(); o["sq"] = c(dl ** 2); o["sq4"] = c(o["g4"] ** 2); o["sq8"] = c(o["g8"] ** 2); o["lapsq"] = irf(rf(o["sq"]) * LAM); o["cube4"] = c(o["g4"] ** 3)
    return o


SETS = dict(none=[], amp=["d"], lap=["lap"], amp_lap=["d", "lap"], amp_lap_lap2=["d", "lap", "lap2"], lap123=["lap", "lap2", "lap3"], gauss4=["d", "g4", "g8", "g16", "g32"], gauss2=["d", "g8", "g32"],
            amp_lap_sq=["d", "lap", "sq"], amp_lap_sq4=["d", "lap", "sq4"], amp_lap_sq48=["d", "lap", "sq4", "sq8"], gauss_sq=["d", "g8", "g32", "sq4", "sq8"], full=["d", "lap", "lap2", "g8", "g32", "sq", "sq4", "sq8", "lapsq", "cube4"])
D = {}
for b in boxes:
    z = np.load(R / f"fwd_mf2_0{b}.npz"); m, d = z["m"].astype(float), z["d"].astype(float); o = ops(m); D[b] = dict(m=m, d=d, o=o, mT=m.mean() + irf(rf(m - m.mean()) * TG))
LEVS = (0, 1, 2, 3); out = dict(train=train, test=TEST, k=KB.tolist(), sets={})


def stats(d, mm):
    Fd, Fm = rf(d - d.mean()), rf(mm - mm.mean()); Pd, Pm, Px = band(np.abs(Fd) ** 2), band(np.abs(Fm) ** 2), band((Fd * np.conj(Fm)).real); return Px / Pm - 1, 1 - Px / np.sqrt(Pd * Pm), Pd / Pm - 1


for name, keys in list(SETS.items()) + [("fftT", None)]:
    rec = {}
    for l in LEVS:
        if keys is None:
            co, sd = np.zeros(0), np.zeros(0); corr = lambda b: D[b]["mT"]
        else:
            cb = []
            for b in train:
                r0 = pyr(D[b]["d"] - D[b]["m"], l).ravel(); X = np.stack([pyr(D[b]["o"][k_], l).ravel() for k_ in keys], 1) if keys else np.zeros((r0.size, 0)); cb.append(np.linalg.lstsq(X, r0, rcond=None)[0] if keys else np.zeros(0))
            cb = np.array(cb); co, sd = cb.mean(0), cb.std(0, ddof=1) if keys else np.zeros(0); corr = lambda b, co=co: D[b]["m"] + sum(a * D[b]["o"][k_] for a, k_ in zip(co, keys))
        v, tr, rr, pr = [], [], [], []
        for b in TEST:
            mm = corr(b); v.append([pyr(D[b]["d"] - mm, j).var() / pyr(D[b]["d"] - D[b]["m"], j).var() for j in (1, 2, 3)]); a_, b_, c_ = stats(D[b]["d"], mm); tr.append(a_); rr.append(b_); pr.append(c_)
        rec[l] = dict(coef=co.tolist(), coef_sd_box=sd.tolist(), resid_var_ratio_L123=np.mean(v, 0).tolist(), transfer_minus1=np.mean(tr, 0).tolist(), one_minus_r=np.mean(rr, 0).tolist(), P_ratio_minus1=np.mean(pr, 0).tolist())
        if keys is None:
            break
    out["sets"][name] = dict(ops=keys, fit=rec)
(Path(__file__).resolve().parents[1] / "results" / "pm_field_correction_study.json").write_text(json.dumps(out, indent=1))
print(f"{len(train)} train / {len(TEST)} test boxes. Columns: coarse residual variance / no correction at pyramid level 1, 2, 3 (test boxes) | remaining field transfer P_x / P_model - 1 (x 1e3) at k = {np.round(KB[:6], 3)} | 1 - r (x 1e3) at k {np.round(KB[[1, 3, 5]], 2)}")
for l in LEVS:
    print(f"--- coefficients fitted in the metric of pyramid level {l} ({'fine grid' if l == 0 else f'{dx * 2 ** l:.1f} Mpc/h cells'})")
    for name, v in out["sets"].items():
        f = v["fit"].get(l, v["fit"][0]); print(f"  {name:13s} {len(f['coef']):2d} par | " + " ".join(f"{x:.3f}" for x in f["resid_var_ratio_L123"]) + " | " + " ".join(f"{1e3 * x:+6.2f}" for x in f["transfer_minus1"][:6]) + " | " + " ".join(f"{1e3 * f['one_minus_r'][i]:.3f}" for i in (1, 3, 5))
                                                + ("   coef " + " ".join(f"{k_}={a:+.4g}(sd {s:.2g})" for k_, a, s in zip(v["ops"], f["coef"], f["coef_sd_box"])) if v["ops"] and len(v["ops"]) <= 5 else ""))
