"""SAMPLING_RESULTS 9.64: emulator-free evaluation of fixed kernels / forward variants at the TRUE theta against an Abacus stack:
chi^2 of the stack's (ln P0, P2) against the mean of the kdirect sims per kernel, (x, a) profiled under the chain's priors, plus the
per-bin pulls of P2 and ln P0 -- the 9.51 script (cosmo3_fog6_kdirect_eval.py) generalised to a chosen stack and with the pulls.

    python cosmo3_pk_kdirect_eval.py STACK KCUT name [name ...]     STACK = A (the chain's 216) | B (the 216 outside boxes) | B<N>_<i>
Env: C3P_OUT (the design dir holding kdirect/ and boxes/; default cosmo3_pk_sat_fog6), C3P_KD_EVAL_JSON (write the table there).
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
from scipy.optimize import minimize

D = Path(os.environ.get("C3P_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6")); Z = onp.load(D / "data.npz"); x0, kc = Z["x0"], Z["kc"]
TR = ["3000", "3002", "3004", "3007", "3011"]; SD = onp.array([.2, .1, .1, .5]); SDa = 0.15
ctil = lambda mm, x, a: onp.concatenate([(1.0 - (mm[..., 1:5] / mm[..., :1]) @ x)[..., None], onp.broadcast_to(x, mm.shape[:-1] + (4,)), onp.full(mm.shape[:-1] + (1,), a)], -1)
stack, kcut = sys.argv[1], float(sys.argv[2]); names = sys.argv[3:]
fl = sorted(p for p in (D / "boxes").glob("ph*.npz") if p.stem[2:] not in TR)
if stack == "A":
    fl = fl[:216]
elif stack.startswith("B"):
    N_ = int(stack[1:].split("_")[0]) if len(stack) > 1 else 216; i_ = int(stack.split("_")[1]) if "_" in stack else 0; fl = fl[216:][i_ * N_:(i_ + 1) * N_]
Y = onp.array([onp.load(f)["y"] for f in fl]); NS = len(Y); print(f"stack {stack}: {NS} boxes")
u = kc <= kcut; KK = onp.r_[u, u]; nu = int(u.sum()); yd = onp.concatenate([onp.log(Y[:, 0]).mean(0), Y[:, 1].mean(0)])[KK]
out = {}
for nm in names:
    Zs = [onp.load(f) for f in sorted((D / "kdirect").glob(f"{nm}_w*.npz"))]
    if not Zs:
        print(f"{nm}: no kdirect files"); continue
    Xs, ms = onp.concatenate([q["X"] for q in Zs]), onp.concatenate([q["m"] for q in Zs]); Xb, mb = Xs.mean(0), ms.mean(0); ns = len(Xs)
    c = ctil(ms, x0, 1.0); P = onp.einsum("rlbij,ri,rj->rlb", Xs, c, c); W = onp.concatenate([onp.log(P[:, 0]), P[:, 1]], -1)[:, KK]; C = onp.cov(W, rowvar=False); v = W.var(0)
    Cf = C * (1.0 / NS + 1.0 / ns); Ci = onp.linalg.inv(Cf)

    def mu_of(q):
        x, a = q[:4], q[4]; cc = ctil(mb, x, a); Pm = onp.einsum("lbij,i,j->lb", Xb, cc, cc)
        if onp.any(Pm[0][u] <= 0):
            return None, Pm
        mu = onp.concatenate([onp.log(Pm[0]), Pm[1]])[KK]; mu[:nu] -= .5 * v[:nu]; return mu, Pm

    def chi(q):
        mu, _ = mu_of(q)
        if mu is None:
            return 1e9
        r = yd - mu; return r @ Ci @ r + (((q[:4] - x0) / SD) ** 2).sum() + ((q[4] - 1) / SDa) ** 2
    best = None
    for st in (onp.r_[x0, 1.0], onp.r_[x0, 1.2]):
        r_ = minimize(chi, st, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-6, fatol=1e-8))
        if best is None or r_.fun < best.fun:
            best = r_
    mu, Pm = mu_of(best.x); r = yd - mu; sig = onp.sqrt(onp.diag(Cf)); z = r / sig; chi2 = float(r @ Ci @ r)
    out[nm] = dict(chi2=chi2, dof=int(KK.sum()), n_sims=int(ns), x=best.x[:4].tolist(), a=float(best.x[4]), k=kc[u].tolist(), z0=z[:nu].tolist(), z2=z[nu:].tolist(),
                   r2_over_P0=(r[nu:] / Pm[0][u]).tolist(), P2_over_P0_model=(Pm[1][u] / Pm[0][u]).tolist())
    print(f"{nm:18s} chi2 {chi2:6.1f} / {int(KK.sum())} ({ns} sims; a {best.x[4]:.3f}, x {onp.round(best.x[:4], 3)})")
    print(f"{'':18s} k     " + " ".join(f"{q:6.3f}" for q in kc[u]))
    print(f"{'':18s} z(P0) " + " ".join(f"{q:+6.1f}" for q in z[:nu]))
    print(f"{'':18s} z(P2) " + " ".join(f"{q:+6.1f}" for q in z[nu:]))
    print(f"{'':18s} r2/P0 " + " ".join(f"{q:+6.3f}" for q in r[nu:] / Pm[0][u]))
if os.environ.get("C3P_KD_EVAL_JSON"):
    json.dump(dict(stack=stack, n_boxes=NS, kcut=kcut, kernels=out), open(os.environ["C3P_KD_EVAL_JSON"], "w"), indent=1); print(f"-> {os.environ['C3P_KD_EVAL_JSON']}")
