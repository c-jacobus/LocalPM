"""KNOWN phases: is the RSD / FoG model the right FORM? (SAMPLING_RESULTS 9.146; user 2026-11-15 "investigate if these are the best form for the FoG and RSD generally")

    source cosmo3_sbi_env.sh (RES=128); export OM_VIR_KERNEL=kick|gauss|laplace [OM_VIR_FS=..]; SB_N=0 SB_RUN=x python cosmo3_rsd_forms_truephase.py [boxes] [tag]

At each Abacus box's TRUE phases and true theta (128^3 / 500 Mpc/h, k <= 0.3), linear least squares in the band for a family of models built from the
forward's channels F0 (constant operator, held at 1) and F1..F4 (delta, delta^2, s^2, lap) at FoG strength alpha:
  base        4 coefficients                                                         (the production form)
  +lz2        + (k mu)^2 x {F0, F1}             2 more   EFT LOS counterterms on the two leading operators (linear, analytically marginalisable)
  +lz2all     + (k mu)^2 x {F0..F4}             5 more
  +lz24       + (k mu)^2, (k mu)^4 x {F0, F1}   4 more
  +k2iso      + k^2 x {F0, F1}                  2 more   control: an ISOTROPIC derivative term (not RSD-specific)
  twopop      F1..F4 at alpha AND at alpha = 0, + (F0(0) - F0(alpha))   9 total: each operator split into a smeared and an unsmeared population
and, for `base` only, the coherent RSD displacement scaled by f_v (the pack's velocity factor x f_v): is the PM's bulk velocity the right amplitude?
Metrics (mean over boxes): chi2 = sum |d - m|^2 N_BAR / dof for k <= 0.3 and k <= 0.2, dP2 = (P2_d - P2_m) / P0_d per k band, r(k).
alpha = 0 rows of +lz2 / +lz24 answer "do perturbative counterterms replace the particle-level FoG?".  -> results/cosmo3_rsd_forms_truephase_<tag>.json
"""
import json, os, sys
from pathlib import Path
import numpy as onp
a_ = sys.argv[1:]; BOXES = [int(v) for v in (a_[0] if a_ else "3001,3000,3002,3003").split(",")]; KER = os.environ.get("OM_VIR_KERNEL", "kick"); TAG = a_[1] if len(a_) > 1 else KER; sys.argv = [sys.argv[0], "none"]
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; n = M.RES; BOX = M.BOX; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_aba128"); p = onp.asarray(S.P0); NB = M.N_BAR
ALPHAS = [float(v) for v in os.environ.get("FK_ALPHAS", "0,0.6,0.9,1.2").split(",")]; FVS = [float(v) for v in os.environ.get("FK_FV", "0.85,0.92,1.0,1.08,1.15").split(",")]; ed = onp.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]); nb = len(ed) - 1
k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
MU = onp.abs(k3)[None, None, :] / onp.where(KM > 0, KM, 1); W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ok = (KM > 0) & (KM <= ed[-1]); ok2 = ok & (KM <= 0.2); IB = onp.digitize(KM, ed) - 1
nrm = BOX ** 3 / n ** 6; dof, dof2 = float(W[ok].sum()), float(W[ok2].sum()); Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); L2 = 2.5 * (3 * MU ** 2 - 1); Z2 = (KM * MU / 0.3) ** 2; K2 = (KM / 0.3) ** 2; wm = W * ok
chan = jax.jit(lambda s, a, fv: S.SPF(S.GCH(s, Sv, vf * fv, dict(tb, vir_alpha=a)), jnp.zeros(M.SHAPE)))
band = lambda x: onp.bincount(IB[ok], (W * x)[ok], nb) / onp.bincount(IB[ok], W[ok], nb)


def fields(s, a, fv=1.0):
    Gf, dd = chan(s, jnp.asarray(a), jnp.asarray(fv)); Gf = onp.asarray(Gf); dd = onp.asarray(dd)
    return onp.fft.rfftn(-dd - (-dd).mean()), onp.fft.rfftn(Gf - Gf.mean(axis=(1, 2, 3), keepdims=True), axes=(1, 2, 3))


def fit(Fd, F0, X):
    X = onp.asarray(X); A_ = onp.array([[(wm * (X[i] * onp.conj(X[j])).real).sum() for j in range(len(X))] for i in range(len(X))]); B_ = onp.array([(wm * (X[i] * onp.conj(Fd - F0)).real).sum() for i in range(len(X))])
    c = onp.linalg.solve(A_, B_); Fm = F0 + onp.tensordot(c, X, 1); pr = onp.abs(Fd - Fm) ** 2 * nrm; pd, pm = onp.abs(Fd) ** 2 * nrm, onp.abs(Fm) ** 2 * nrm
    return dict(n=len(X), chi2=float((W * pr)[ok].sum() * NB / dof), chi2_k02=float((W * pr)[ok2].sum() * NB / dof2), dP2=((band(pd * L2) - band(pm * L2)) / band(pd)).tolist(),
                r=(band((Fd * onp.conj(Fm)).real * nrm) / onp.sqrt(band(pd) * band(pm))).tolist(), P0=(band(pd) / (band(pm) + 1 / NB)).tolist(), c=c.tolist())


out = dict(kernel=KER, fs=os.environ.get("OM_VIR_FS"), alphas=ALPHAS, fvs=FVS, boxes=BOXES, res={}, fv={})
for b in BOXES:
    d = onp.load(R / f"sim_{b:05d}.npz")["d"].astype(float); s = jnp.asarray(onp.load(R / f"strue_{b:05d}.npy").astype(float)); Fd = onp.fft.rfftn(d - d.mean()); F00, FG0 = fields(s, 0.0)
    for a in ALPHAS:
        F0, FG = (F00, FG0) if a == 0 else fields(s, a); G = list(FG)
        mods = {"base": G, "+lz2": G + [Z2 * F0, Z2 * FG[0]], "+lz2all": G + [Z2 * F0] + [Z2 * g for g in FG], "+lz24": G + [Z2 * F0, Z2 * FG[0], Z2 ** 2 * F0, Z2 ** 2 * FG[0]], "+k2iso": G + [K2 * F0, K2 * FG[0]]}
        if a > 0:
            mods["twopop"] = G + list(FG0) + [F00 - F0]
            # operator-dependent FoG (9.146 b): the constant stays UNSMEARED (F00), each operator either smeared (FG) or not (FG0)
            mods["op:d2,s2"] = (F00, [FG0[0], FG[1], FG[2], FG0[3]])
            mods["op:d2"] = (F00, [FG0[0], FG[1], FG0[2], FG0[3]])
            mods["op:d,d2 split"] = (F00, [FG0[0], FG[0], FG0[1], FG[1], FG0[2], FG0[3]])
            mods["op:all, c unsm"] = (F00, list(FG))
        for m_, X in mods.items():
            F0m, Xm = X if isinstance(X, tuple) else (F0, X)
            out["res"].setdefault(f"{a}|{m_}", []).append(fit(Fd, F0m, Xm))
        if a in (0.6, 0.9):
            for fv in FVS:
                F0v, FGv = (F0, FG) if fv == 1.0 else fields(s, a, fv); out["fv"].setdefault(f"{a}|{fv}", []).append(fit(Fd, F0v, list(FGv)))
    print(f"[{TAG}] box {b} done", flush=True)
av = lambda D, key, q: onp.mean([onp.asarray(m_[q]) for m_ in D[key]], 0)
print(f"\n[{TAG}] kernel {KER} FS {os.environ.get('OM_VIR_FS', '(env)')}; {len(BOXES)} boxes at the TRUE phases; fits in k <= 0.3\n alpha  model     npar  chi2/dof  (k<=0.2)   dP2/P0 at k .05-.1 .1-.15 .15-.2 .2-.25 .25-.3      r(k) .2-.25 .25-.3   P0d/(P0m+N) .05-.1 .25-.3")
for a in ALPHAS:
    for m_ in ("base", "+lz2", "+lz2all", "+lz24", "+k2iso", "twopop", "op:d2,s2", "op:d2", "op:d,d2 split", "op:all, c unsm"):
        k_ = f"{a}|{m_}"
        if k_ in out["res"]:
            dp, r_, p0_ = av(out["res"], k_, "dP2"), av(out["res"], k_, "r"), av(out["res"], k_, "P0")
            print(f"  {a:3.1f}  {m_:14s}  {int(av(out['res'], k_, 'n')):3d}   {av(out['res'], k_, 'chi2'):.4f}    {av(out['res'], k_, 'chi2_k02'):.4f}    " + " ".join(f"{v:+.3f}" for v in dp[1:]) + f"        {r_[4]:.4f} {r_[5]:.4f}        {p0_[1]:.3f} {p0_[5]:.3f}")
print("\n coherent RSD amplitude f_v (base model):  alpha  f_v   chi2/dof  (k<=0.2)  dP2/P0 .1-.15 .15-.2   c_delta")
for a in (0.6, 0.9):
    for fv in FVS:
        k_ = f"{a}|{fv}"
        if k_ in out["fv"]:
            dp = av(out["fv"], k_, "dP2"); print(f"                                            {a:3.1f}   {fv:4.2f}  {av(out['fv'], k_, 'chi2'):.4f}    {av(out['fv'], k_, 'chi2_k02'):.4f}    {dp[2]:+.3f} {dp[3]:+.3f}     {av(out['fv'], k_, 'c')[0]:.3f}")
print("\n EFT LOS counterterm coefficients, model +lz2 (units of (k mu / 0.3)^2; on F0, on F1): " + "; ".join(f"alpha {a}: {onp.round(av(out['res'], f'{a}|+lz2', 'c')[4:], 3)}" for a in ALPHAS))
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_rsd_forms_truephase_{TAG}.json").write_text(json.dumps(out, indent=1))
