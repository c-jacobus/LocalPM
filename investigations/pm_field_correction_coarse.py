"""Field corrections on the likelihood's COARSE grid (SAMPLING_RESULTS 9.167 b): d_c ~ y + sum_i a_i O_i[y - <y>], y = A_l m the Gaussian-pyramid level-l model,
O_i local operators in coarse cells (reflect-padded, no FFT, no periodicity): `d` identity, `lap` / `lap2` / `lap3` powers of the 7-point (negative) Laplacian L,
`sq` (y - <y>)^2 - mean. Per TRAIN box least squares on the coarse grid; coefficients' train mean and box-to-box sd = the calibrated Gaussian prior of each
option -> $R/cosmo3_sbi_dm128/corr_coarse_mf2.json (read by omega_hmc_open OM_MODEL_CORR), results/pm_field_correction_coarse.json. Test boxes: residual
variance on the coarse grid against no correction, and the coefficients each test box would itself prefer in units of the prior sd."""
import json
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128"); TEST = ["3000", "3001", "3002", "3003"]; boxes = sorted(f.name[9:13] for f in R.glob("fwd_mf2_0*.npz")); train = [b for b in boxes if b not in TEST]


def pyr(x, l):
    for _ in range(l):
        for ax in range(3):
            xp = np.pad(x, [(1, 1) if a == ax else (0, 0) for a in range(3)], mode="reflect"); s = lambda o: tuple(slice(o, o + x.shape[a]) if a == ax else slice(None) for a in range(3))
            x = 0.25 * xp[s(0)] + 0.5 * xp[s(1)] + 0.25 * xp[s(2)]
        x = x[::2, ::2, ::2]
    return x


def lc(y):
    o = 6.0 * y
    for ax in range(3):
        yp = np.pad(y, [(1, 1) if a == ax else (0, 0) for a in range(3)], mode="reflect"); s = lambda q: tuple(slice(q, q + y.shape[a]) if a == ax else slice(None) for a in range(3)); o = o - yp[s(0)] - yp[s(2)]
    return o


def ops(y):
    dl = y - y.mean(); l1 = lc(dl); l2 = lc(l1); return dict(d=dl, lap=l1, lap2=l2, lap3=lc(l2), sq=dl ** 2 - (dl ** 2).mean())


SETS = dict(amp=["d"], lap=["lap"], lap_lap2=["lap", "lap2"], amp_lap=["d", "lap"], amp_lap2=["d", "lap", "lap2"], cubic=["lap", "lap2", "lap3"], amp_cubic=["d", "lap", "lap2", "lap3"], amp_lap_sq=["d", "lap", "sq"]); out = {}
Z = {b: np.load(R / f"fwd_mf2_0{b}.npz") for b in boxes}
for l in (1, 2, 3):
    Y = {b: (pyr(Z[b]["m"].astype(float), l), pyr(Z[b]["d"].astype(float), l)) for b in boxes}; O = {b: ops(Y[b][0]) for b in boxes}; out[f"L{l}"] = {}
    print(f"--- pyramid level {l}: coarse grid {Y[boxes[0]][0].shape[0]}^3")
    for name, keys in SETS.items():
        fit = lambda b: np.linalg.lstsq(np.stack([O[b][k].ravel() for k in keys], 1), (Y[b][1] - Y[b][0]).ravel(), rcond=None)[0]
        cb = np.array([fit(b) for b in train]); mu, sd = cb.mean(0), cb.std(0, ddof=1); ct = np.array([fit(b) for b in TEST]); cov = np.cov(cb.T).reshape(len(keys), len(keys))
        v = np.mean([(Y[b][1] - Y[b][0] - sum(a * O[b][k] for a, k in zip(mu, keys))).var() / (Y[b][1] - Y[b][0]).var() for b in TEST])
        out[f"L{l}"][name] = dict(ops=keys, mean=mu.tolist(), sd=sd.tolist(), cov=cov.tolist(), resid_var_ratio_test=float(v), test_pref_minus_mean_over_sd=((ct - mu) / sd).tolist())
        print(f"  {name:11s} test residual variance / none {v:.4f} | " + " ".join(f"{k}={a:+.5f}+-{s:.5f}" for k, a, s in zip(keys, mu, sd)) + " | test boxes' own fit, (c - mean) / sd: " + " ".join(f"{x:+.1f}" for x in ((ct - mu) / sd).ravel()))
(R / "corr_coarse_mf2.json").write_text(json.dumps(out, indent=1)); (Path(__file__).resolve().parents[1] / "results" / "pm_field_correction_coarse.json").write_text(json.dumps(out, indent=1))
