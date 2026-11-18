"""SAMPLING_RESULTS 9.49: why the deposit biases the posterior. (1) At the TRUE ICs, where the phases cancel, the HEFT field against Abacus per k and multipole: the deterministic error D_l(k) = P_l,data - P_l,model - P_l,noise, on the held-out boxes, and the residual's own anisotropy. (2) The linear response of the 27 Gpc^3 posterior: Delta p = (J^T N C^-1 J + S^-1)^-1 J^T N C^-1 delta, p = (Omega_m, ln sigma_8, h, x, a), from the CAMB emulator: per k band and multipole. (3) Closure: delta = the measured D_l at the true ICs against the actual shift of the stacked Abacus posterior.
    python cosmo3_bias_budget.py KMAX  -> results/cosmo3_bias_budget_k<KMAX>.json"""
import json, sys
from pathlib import Path
import numpy as onp
KCUT = float(sys.argv[1]); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); D = R / "cosmo3_pk_sat_camb"; FX = R / "abacus_heft_fixed_a1.0165"; RES = Path("/global/u1/c/cjacobus/LocalPM/results")
TRAIN, TEST = ["3000", "3002", "3004", "3007", "3011"], ["3001", "3003", "3005", "3009", "3012", "3013", "3014"]
Cal = json.load(open(RES / "abacus_heft_fixed_a1.0165.json")); hs = Cal["hods"]["sat"]["mean1"]; x0, fs, sg = onp.array(hs["x"]), hs["fs"], hs["sigma"]; NOD = onp.array(Cal["nodes"]); it = int(onp.argmin(abs(NOD - 0.31522)))
LO = onp.array([0.15, onp.log(0.68), 0.55]); HI = onp.array([0.50, onp.log(0.95), 0.85]); E = onp.load(D / "emu.npz"); bX, bm = E["bX"], E["bm"]; sh = tuple(E["sh"]); DEG = int(E["deg"]); Z = onp.load(D / "data.npz"); kc = Z["kc"]; nb = len(kc); V = 500.0 ** 3
meta = onp.load(FX / "meta.npz"); k, kz, w = meta["k"], meta["kz"], meta["w"]; mu = kz / k; L2 = 0.5 * (3 * mu ** 2 - 1); K = (1 - fs) + fs * onp.exp(-0.5 * (kz * sg) ** 2)
kf = 2 * onp.pi / 500; ed = kf * (0.5 + 2 * onp.arange(nb + 1)); ib = onp.digitize(k, ed) - 1; ok = (ib >= 0) & (ib < nb); cnt = onp.bincount(ib[ok], w[ok], nb)
b1 = lambda f: onp.bincount(ib[ok], (w * f)[ok], nb) / cnt
# ---- (1) the deterministic error at the true ICs, per box
rows = {}
for ph in TRAIN + TEST:
    z = onp.load(FX / f"ph{ph}.npz"); G = z["O"][it] * K; mm = z["m"][it]; d = z["T_sat"]; g = G[0] + x0 @ (G[1:] - (mm[1:] / mm[0])[:, None] * G[0]); e = d - g
    rows[ph] = dict(Pd0=b1(abs(d) ** 2) * V, Pm0=b1(abs(g) ** 2) * V, Pd2=5 * b1(abs(d) ** 2 * L2) * V, Pm2=5 * b1(abs(g) ** 2 * L2) * V, Pe0=b1(abs(e) ** 2) * V, Pe2=5 * b1(abs(e) ** 2 * L2) * V, Px0=b1((g * d.conj()).real) * V, Px2=5 * b1((g * d.conj()).real * L2) * V, n=float(z["n_sat"]))
A = lambda key, B: onp.array([rows[p][key] for p in B]); use = kc <= KCUT
Pe0 = A("Pe0", TRAIN).mean(0)                          # the noise model: isotropic P_e(k), train boxes
d0 = (A("Pd0", TEST) - A("Pm0", TEST) - Pe0) / A("Pd0", TEST); d2 = A("Pd2", TEST) - A("Pm2", TEST)    # l = 0 relative, l = 2 absolute, no noise in the model's l = 2
Pshot = 500.0 ** 3 / A("n", TEST).mean(); PdM = A("Pd0", TEST).mean(0); P2M = A("Pd2", TEST).mean(0)
print("k                      ", onp.round(kc, 3)); print("TRUE ICs, 7 held-out boxes, phases cancel:")
print(" P0: data / (model + P_e) - 1, %", onp.round(100 * d0.mean(0), 2)); print("   error %                  ", onp.round(100 * d0.std(0) / 7 ** .5, 2))
print(" P2: (data - model) / P0_data, %", onp.round(100 * (d2 / A("Pd0", TEST)).mean(0), 2)); print("   error %                  ", onp.round(100 * (d2 / A("Pd0", TEST)).std(0) / 7 ** .5, 2))
print(" P2 data / P2 model - 1, %       ", onp.round(100 * (A("Pd2", TEST).mean(0) / A("Pm2", TEST).mean(0) - 1), 1))
print(" residual's P_e0 / P_shot        ", onp.round(A("Pe0", TEST).mean(0) / Pshot, 3)); print(" residual's P_e2 / P_shot        ", onp.round(A("Pe2", TEST).mean(0) / Pshot, 3), "(the noise model has 0)")
# ---- (2) the response
def feat(phi):
    z = 2 * (onp.atleast_2d(phi) - LO) / (HI - LO) - 1; t = [onp.ones(len(z))]
    for a in range(DEG + 1):
        for b in range(DEG + 1 - a):
            for c in range(DEG + 1 - a - b):
                if a + b + c > 0:
                    t.append(z[:, 0] ** a * z[:, 1] ** b * z[:, 2] ** c)
    return onp.stack(t, -1)
ctil = lambda mm, x, a: onp.concatenate([(1.0 - (mm[..., 1:5] / mm[..., :1]) @ x)[..., None], onp.broadcast_to(x, mm.shape[:-1] + (4,)), onp.full(mm.shape[:-1] + (1,), a)], -1)
KK = onp.r_[use, use]; nu = int(use.sum())
def mean_y(p):
    F = feat(p[:3])[0]; c_ = ctil(F @ bm, p[3:7], p[7]); P = onp.einsum("lbij,i,j->lb", (F @ bX).reshape(sh), c_, c_); return onp.concatenate([onp.log(P[0]), P[1]])[KK]
p0 = onp.r_[0.31522, onp.log(0.8079), 0.6736, x0, 1.0]; hh = onp.array([0.002, 0.003, 0.003, 0.005, 0.005, 0.005, 0.05, 0.01])
J = onp.stack([(mean_y(p0 + onp.eye(8)[i] * hh[i]) - mean_y(p0 - onp.eye(8)[i] * hh[i])) / (2 * hh[i]) for i in range(8)], -1)
fs_ = sorted(D.glob("w*_b*.npz")); Zs = [onp.load(f) for f in fs_]; phi = onp.concatenate([q["phi"] for q in Zs]); X = onp.concatenate([q["X"] for q in Zs]); m = onp.concatenate([q["m"] for q in Zs])
near = (onp.abs(phi[:, 0] - 0.325) < 0.075) & (onp.abs(phi[:, 1] - onp.log(0.81)) < 0.07) & (onp.abs(phi[:, 2] - 0.70) < 0.09); Xn, mn = X[near][:3000], m[near][:3000]; Xne = (feat(phi[near][:3000]) @ bX).reshape((len(Xn),) + sh); c_ = ctil(mn, x0, 1.0)
P = onp.einsum("rlbij,ri,rj->rlb", Xn, c_, c_); Pm = onp.einsum("rlbij,ri,rj->rlb", Xne, c_, c_); W = onp.concatenate([onp.log(P[:, 0]) - onp.log(Pm[:, 0]), P[:, 1] - Pm[:, 1]], -1)[:, KK]; C = onp.cov(W, rowvar=False); Ci = onp.linalg.inv(C); NST = 216
Si = onp.diag(onp.r_[0, 0, 0, 1 / onp.array([0.2, 0.1, 0.1, 0.5]) ** 2, 1 / 0.15 ** 2]); Fm = NST * J.T @ Ci @ J + Si; G = onp.linalg.solve(Fm, NST * J.T @ Ci)   # Delta p = G delta
sig = onp.sqrt(onp.diag(onp.linalg.inv(Fm))); names = ["Om", "lns8", "h", "c_delta", "c_d2", "c_s2", "c_lap", "a"]
print(f"\nk_max {KCUT}, 216 boxes: linear posterior sd:", dict(zip(names[:3], onp.round(sig[:3], 4))))
dT = onp.r_[d0.mean(0)[use], d2.mean(0)[use]]; shift = G @ dT
print("(3) CLOSURE: predicted shift from the true-IC error, in (Om, ln s8, h, x, a):", onp.round(shift, 4)); print("    in sigma:", onp.round((shift / sig)[:3], 1))
yb = onp.array([onp.load(f)["y"] for f in sorted((D / "boxes").glob("ph*.npz")) if f.stem[2:] not in TRAIN])[:216]; y_stack = onp.concatenate([onp.log(yb[:, 0]).mean(0), yb[:, 1].mean(0)])[KK]
Pv = W.var(0); mu0 = mean_y(p0); mu0[:nu] -= 0.5 * Pv[:nu]; dS = y_stack - mu0; s2 = G @ dS; print("    actual: linear shift from the stack's own residual:", onp.round(s2, 4), " in sigma", onp.round((s2 / sig)[:3], 1))
rec = json.load(open(RES / f"cosmo3_pk_camb_stackA216_free_k{KCUT:g}.json")); print(f"    the chain: Om {rec['Om'][0] - .31522:+.4f}, ln s8 {onp.log(rec['s8'][0] / .8079):+.4f}, h {rec['h'][0] - .6736:+.4f}")
print("\n(2) which scales drive it: contribution of each bin to the shift from the true-IC error, x 1000:"); kk = kc[use]
for i, n_ in enumerate(names[:3]):
    print(f"  {n_:5s} P0 ", onp.round(1000 * G[i, :nu] * dT[:nu], 1)); print(f"        P2 ", onp.round(1000 * G[i, nu:] * dT[nu:], 1), f" | P0 total {1000 * (G[i, :nu] @ dT[:nu]):+.1f} P2 total {1000 * (G[i, nu:] @ dT[nu:]):+.1f}")
print(" k", onp.round(kk, 3))
Pe2 = A("Pe2", TEST).mean(0)[use]; dN = onp.r_[onp.zeros(nu), Pe2]; s3 = G @ dN; print("\nfix 1: an anisotropic noise term (the residual's measured l = 2 added to the model) would move the posterior by -1 x", onp.round(s3[:3], 4), "sigma", onp.round((s3 / sig)[:3], 1))
out = dict(kmax=KCUT, kc=kc.tolist(), d0=d0.mean(0).tolist(), d0_err=(d0.std(0) / 7 ** .5).tolist(), d2=d2.mean(0).tolist(), sig=sig.tolist(), pred_shift=shift.tolist(), actual_linear=s2.tolist(), P2_ratio=(A("Pd2", TEST).mean(0) / A("Pm2", TEST).mean(0)).tolist(), Pe2_over_shot=(A("Pe2", TEST).mean(0) / Pshot).tolist())
(RES / f"cosmo3_bias_budget_k{KCUT:g}.json").write_text(json.dumps(out, indent=1, default=float))
