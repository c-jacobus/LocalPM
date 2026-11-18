"""Monotone (a2 <= 0) hod-shape fit for the production halo tracer on the Abacus small boxes at z = 0.5
(SNAPSHOT_HALO_MAP.md: the unconstrained quadratic shape's high-mass upturn carved a void at the biggest cluster of the
LRG run, failure 11). Same objective as abacus_tracer_validation.calib_hod (quadratic in c at fixed true ICs, k <= 0.4,
summed over the train boxes), minimised by L-BFGS-B with a2 <= 0.

    AL_SAMPLE=bgs python snapshot_tracer_fit.py TRAIN TEST     (fsat0 / c0_mat from AL_FSAT0 / AL_C0_MAT)
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.argv, _args = sys.argv[:1], sys.argv[1:]
import abacus_lrg_tracer_calib as W  # noqa: E402  (applies the z = 0.5 / sample re-targeting)
AV = W.AV
sample = os.environ.get("AL_SAMPLE", "lrg")
target = "T_" + sample
fsat0, c0_mat = float(os.environ.get("AL_FSAT0", 0.30)), float(os.environ.get("AL_C0_MAT", 0.1))
train, test = _args[0].split(","), _args[1].split(",")
LEV = AV.LEV; nb = len(LEV); x = np.linspace(-1, 1, nb)
names = [f"C{l}_cen" for l in LEV] + [f"C{l}_sat" for l in LEV] + ["O_1_rsd"]
c0 = np.concatenate([np.full(nb, 1 - fsat0), np.full(nb, fsat0), [c0_mat]])
boxes, gms = {}, {}
for ph in train + test:
    z = np.load(AV.OUT / f"ph{ph}.npz")
    gms[ph] = np.array([float(z[n].mean()) for n in names])
    boxes[ph] = AV.box_modes(ph, names + [target])
gch = np.mean([gms[ph] for ph in train], axis=0)
Ntot = float(c0 @ gch)
n0 = c0 * gch / Ntot
R = np.concatenate([n0[:nb] + n0[nb:2 * nb], n0[-1:]])
sig = lambda v: 1 / (1 + np.exp(-v))


def c_of(th):
    a1, a2, b0, be, lm = th
    u = np.concatenate([R[:nb] * np.exp(a1 * x + a2 * x ** 2), [R[-1] * np.exp(lm)]]); Wt = u / u.sum()
    f = sig(b0 + np.exp(be) * x)
    return Ntot * np.concatenate([Wt[:nb] * (1 - f), Wt[:nb] * f, Wt[-1:]]) / gch


def stats(phs):
    A = np.zeros((len(names),) * 2); b = np.zeros(len(names))
    for ph in phs:
        F = boxes[ph]; fw = F["_w"] * (F["_k"] <= AV.K_FIT); O = [F[n] / Ntot for n in names]
        for i in range(len(names)):
            b[i] += (fw * (O[i] * F[target].conj()).real).sum()
            for j in range(i, len(names)):
                A[i, j] = A[j, i] = A[i, j] + (fw * (O[i] * O[j].conj()).real).sum()
    return A, b


def perr(c):
    Pe = Ps = 0.0
    for ph in test:
        F = boxes[ph]; band = (F["_k"] > 0.1) & (F["_k"] <= 0.4)
        mdl = sum(c[i] * F[n] / Ntot for i, n in enumerate(names))
        Pe += (F["_w"] * abs(F[target] - mdl) ** 2)[band].sum(); Ps += (F["_w"] * F["_ctsc"] / F[target + "_N"])[band].sum()
    return float(Pe / Ps)


A, b = stats(train)
fobj = lambda th: 0.5 * c_of(th) @ A @ c_of(th) - b @ c_of(th)
best = None
for st in ([0, -0.5, np.log(fsat0 / (1 - fsat0)), 0, 0], [-1, -1, -2, 0.5, -1], [0.5, 0, -1, -0.5, 1], [-2, 0, -3, 0, 2.5]):
    r = minimize(fobj, np.asarray(st, float), method="L-BFGS-B", bounds=[(-10, 10), (-10, 0.0), (-20, 5), (-5, 3), (-5, 6)])
    if best is None or r.fun < best.fun:
        best = r
th = best.x; c = c_of(th); f = sig(th[2] + np.exp(th[3]) * x)
out = dict(target=target, train=train, test=test, theta_cal=th.tolist(), c_cal=c.tolist(), c0=c0.tolist(),
           fsat_by_level=f.tolist(), R=R.tolist(), gch=gch.tolist(), Ntot=Ntot, c0_mat=c0_mat, fsat0=fsat0,
           constraint="a2 <= 0 (monotone occupation curvature)", Perr_over_Pshot_test=perr(c),
           Perr_over_Pshot_reference_c0=perr(c0))
json.dump(out, open(AV.RES_DIR / f"tracer_calib_abacus_{sample}_z{AV.Z:.1f}_monotone.json".replace(".", "p", 1), "w"), indent=1)
print(f"[fit] {sample}: theta {np.round(th, 4)}; per-level central c {np.round(c[:nb], 3)}; satellite c {np.round(c[nb:2 * nb], 3)}; "
      f"f_sat by level {np.round(f, 2)}; O_1 {c[-1]:.3f}; held-out P_err/P_shot {perr(c):.3f} (reference c0 {perr(c0):.3f})")
