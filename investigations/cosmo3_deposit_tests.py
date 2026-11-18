"""SAMPLING_RESULTS 9.49: the deposit's error at the true ICs on 120 boxes (phases cancel), its anisotropic transfer, and what candidate fixes do to it and to the posterior (linear response of the 27 Gpc^3 CAMB likelihood). Fixes fit on the 5 train boxes + 60 stack boxes, scored on the other 60.
    python cosmo3_deposit_tests.py PHASES125  ->  results/cosmo3_deposit_tests.json"""
import json, sys
from pathlib import Path
import numpy as onp
PF = sys.argv[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); D = R / "cosmo3_pk_sat_camb"; MD = R / "abacus_trueic_modes"; RES = Path("/global/u1/c/cjacobus/LocalPM/results")
Cal = json.load(open(RES / "abacus_heft_fixed_a1.0165.json"))["hods"]["sat"]["mean1"]; x0, fs0, sg0 = onp.array(Cal["x"]), Cal["fs"], Cal["sigma"]
phs = [l.strip() for l in open(PF) if l.strip()]; TRAIN = ["3000", "3002", "3004", "3007", "3011"]; STK = [p for p in phs if p not in TRAIN]; FIT = TRAIN + STK[::2]; TST = STK[1::2]
meta = onp.load(MD / "meta.npz"); k, kz, w = meta["k"], meta["kz"], meta["w"]; mu = kz / k; L2 = 0.5 * (3 * mu ** 2 - 1); V = 500.0 ** 3
E = onp.load(D / "emu.npz"); bX, bm = E["bX"], E["bm"]; sh = tuple(E["sh"]); DEG = int(E["deg"]); Z = onp.load(D / "data.npz"); kc = Z["kc"]; nb = len(kc)
kf = 2 * onp.pi / 500; ed = kf * (0.5 + 2 * onp.arange(nb + 1)); ib = onp.digitize(k, ed) - 1; ok = (ib >= 0) & (ib < nb); cnt = onp.bincount(ib[ok], w[ok], nb); b1 = lambda f: onp.bincount(ib[ok], (w * f)[ok], nb) / cnt
BX = {p: dict(onp.load(MD / f"ph{p}.npz")) for p in phs}; print(f"{len(phs)} boxes: fit {len(FIT)}, score {len(TST)}", flush=True)
Kf = lambda fs, sg: (1 - fs) + fs * onp.exp(-0.5 * (kz * sg) ** 2)
def field(p, x, K, cpar=0.0, cpar4=0.0):
    z = BX[p]; G = z["O"] * K; mm = z["m"]; g = G[0] + x @ (G[1:] - (mm[1:] / mm[0])[:, None] * G[0])
    return g * (1 + cpar * kz ** 2 + cpar4 * kz ** 4)
def spectra(p, x, K, cpar=0.0, cpar4=0.0):
    g = field(p, x, K, cpar, cpar4); d = BX[p]["T"]; e = d - g
    return dict(d0=b1(abs(d) ** 2) * V, m0=b1(abs(g) ** 2) * V, d2=5 * b1(abs(d) ** 2 * L2) * V, m2=5 * b1(abs(g) ** 2 * L2) * V, e0=b1(abs(e) ** 2) * V, e2=5 * b1(abs(e) ** 2 * L2) * V, x0=b1((g * d.conj()).real) * V, x2=5 * b1((g * d.conj()).real * L2) * V)
def ols(K, kmax=0.2, boxes=FIT):
    s_ = k <= kmax; ws = w[s_]; A = onp.zeros((4, 4)); b = onp.zeros(4)
    for p in boxes:
        z = BX[p]; G = z["O"][:, s_] * K[s_]; mm = z["m"]; H = G[1:] - (mm[1:] / mm[0])[:, None] * G[0]; r = z["T"][s_] - G[0]; A += ((H * ws) @ H.conj().T).real; b += ((H * ws) @ r.conj()).real
    return onp.linalg.solve(A, b)
# ---- the response
LO = onp.array([0.15, onp.log(0.68), 0.55]); HI = onp.array([0.50, onp.log(0.95), 0.85])
def feat(phi):
    z = 2 * (onp.atleast_2d(phi) - LO) / (HI - LO) - 1; t = [onp.ones(len(z))]
    for a in range(DEG + 1):
        for b in range(DEG + 1 - a):
            for c in range(DEG + 1 - a - b):
                if a + b + c > 0:
                    t.append(z[:, 0] ** a * z[:, 1] ** b * z[:, 2] ** c)
    return onp.stack(t, -1)
ctil = lambda mm, x, a: onp.concatenate([(1.0 - (mm[..., 1:5] / mm[..., :1]) @ x)[..., None], onp.broadcast_to(x, mm.shape[:-1] + (4,)), onp.full(mm.shape[:-1] + (1,), a)], -1)
fs_ = sorted(D.glob("w*_b*.npz")); Zs = [onp.load(f) for f in fs_]; phi = onp.concatenate([q["phi"] for q in Zs]); X = onp.concatenate([q["X"] for q in Zs]); m = onp.concatenate([q["m"] for q in Zs])
near = (onp.abs(phi[:, 0] - 0.325) < 0.075) & (onp.abs(phi[:, 1] - onp.log(0.81)) < 0.07) & (onp.abs(phi[:, 2] - 0.70) < 0.09); Xn, mn = X[near][:3000], m[near][:3000]; Xne = (feat(phi[near][:3000]) @ bX).reshape((len(Xn),) + sh)
p0 = onp.r_[0.31522, onp.log(0.8079), 0.6736, onp.array(Z["x0"]), 1.0]; hh = onp.array([0.002, 0.003, 0.003, 0.005, 0.005, 0.005, 0.05, 0.01])
def response(kcut):
    use = kc <= kcut; KK = onp.r_[use, use]
    def my(p):
        F = feat(p[:3])[0]; c_ = ctil(F @ bm, p[3:7], p[7]); P = onp.einsum("lbij,i,j->lb", (F @ bX).reshape(sh), c_, c_); return onp.concatenate([onp.log(P[0]), P[1]])[KK]
    J = onp.stack([(my(p0 + onp.eye(8)[i] * hh[i]) - my(p0 - onp.eye(8)[i] * hh[i])) / (2 * hh[i]) for i in range(8)], -1); c_ = ctil(mn, p0[3:7], 1.0)
    P = onp.einsum("rlbij,ri,rj->rlb", Xn, c_, c_); Pm = onp.einsum("rlbij,ri,rj->rlb", Xne, c_, c_); W = onp.concatenate([onp.log(P[:, 0]) - onp.log(Pm[:, 0]), P[:, 1] - Pm[:, 1]], -1)[:, KK]; Ci = onp.linalg.inv(onp.cov(W, rowvar=False))
    Si = onp.diag(onp.r_[0, 0, 0, 1 / onp.array([0.2, 0.1, 0.1, 0.5]) ** 2, 1 / 0.15 ** 2]); Fm = 216 * J.T @ Ci @ J + Si; return onp.linalg.solve(Fm, 216 * J.T @ Ci), onp.sqrt(onp.diag(onp.linalg.inv(Fm))), KK, Ci
GR = {kc_: response(kc_) for kc_ in (0.2, 0.3)}; ACT = {0.2: (0.0125, 0.0398, -0.0141), 0.3: (0.0095, 0.0346, -0.0200)}
OUT = {}
def score(name, x, K, cpar=0.0, cpar4=0.0, aniso=False):
    Pe0 = onp.mean([spectra(p, x, K, cpar, cpar4)["e0"] for p in FIT], 0); Pe2 = onp.mean([spectra(p, x, K, cpar, cpar4)["e2"] for p in FIT], 0) if aniso else 0 * Pe0
    S = [spectra(p, x, K, cpar, cpar4) for p in TST]; D0 = onp.array([(s["d0"] - s["m0"] - Pe0) / s["d0"] for s in S]); D2 = onp.array([(s["d2"] - s["m2"] - Pe2) for s in S]); d0m = onp.mean([s["d0"] for s in S], 0); nT = len(TST); rec = dict(x=list(map(float, x)), cpar=cpar, cpar4=cpar4)
    print(f"\n== {name}: x {onp.round(x, 3)} c_par {cpar:.2f} c_par4 {cpar4:.2f}"); print("  P0 data/(model+P_e)-1, %, k bands of 3 bins", onp.round(100 * onp.array([D0.mean(0)[i:i + 3].mean() for i in range(0, 15, 3)]), 2), " err ~", onp.round(100 * onp.array([D0[:, i:i + 3].mean(1).std() / nT ** .5 for i in range(0, 15, 3)]), 2))
    print("  P2 (data-model)/P0, %                      ", onp.round(100 * onp.array([(D2 / d0m).mean(0)[i:i + 3].mean() for i in range(0, 15, 3)]), 2), " err ~", onp.round(100 * onp.array([(D2 / d0m)[:, i:i + 3].mean(1).std() / nT ** .5 for i in range(0, 15, 3)]), 2))
    for kc_, (G, sig, KK, Ci) in GR.items():
        nu = int(KK.sum() // 2); use = (kc <= kc_); dv = onp.concatenate([D0[:, use], D2[:, use]], 1); sh_ = dv @ G.T; mn_ = sh_.mean(0); er = sh_.std(0) / nT ** .5; rr = dv.mean(0); chi = float(216 * rr @ Ci @ rr)
        a = ACT[kc_]; print(f"  k_max {kc_}: predicted posterior shift Om {mn_[0]:+.4f}+-{er[0]:.4f} ln s8 {mn_[1]:+.4f}+-{er[1]:.4f} h {mn_[2]:+.4f}+-{er[2]:.4f}  ({mn_[0] / sig[0]:+.1f}, {mn_[1] / sig[1]:+.1f}, {mn_[2] / sig[2]:+.1f} sigma of 27 Gpc^3); chi^2-equivalent of the error at truth at 27 Gpc^3 {chi:.0f} / {int(KK.sum())}; the chain's actual: {a}")
        rec[f"k{kc_}"] = dict(shift=mn_.tolist(), err=er.tolist(), sig=sig.tolist(), chi2=chi)
    OUT[name] = rec; return Pe0
K0 = Kf(fs0, sg0)
# ---- the anisotropic transfer of the baseline, P_cross / P_model and P_data/P_model by (k, |mu|)
print("TRANSFER at the true ICs, score boxes: P_cross / P_model in (k band, |mu| bin)"); mb = onp.minimum((abs(mu) * 5).astype(int), 4); BANDS = [(0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]; Tb = onp.zeros((len(BANDS), 5)); Ta = onp.zeros((len(BANDS), 5, 2))
for p in TST:
    g = field(p, x0, K0); d = BX[p]["T"]
    for i, (a, b) in enumerate(BANDS):
        s_ = (k > a) & (k <= b)
        for j in range(5):
            q = s_ & (mb == j); Ta[i, j, 0] += (w[q] * (g[q] * d[q].conj()).real).sum(); Ta[i, j, 1] += (w[q] * abs(g[q]) ** 2).sum()
Tb = Ta[..., 0] / Ta[..., 1]
for i, b in enumerate(BANDS):
    print(f"  k {b[0]:.2f}-{b[1]:.2f}: {onp.round(Tb[i], 3)}")
S = [spectra(p, x0, K0) for p in TST]; Pshot = 1.0
print("P2 budget, (data - model)/P0, % = 2 (P_x2 - P_m2) + P_e2 by k bands: cross term", onp.round(100 * onp.array([onp.mean([2 * (s["x2"] - s["m2"]) / s["d0"] for s in S], 0)[i:i + 3].mean() for i in range(0, 15, 3)]), 2), " residual's own l = 2", onp.round(100 * onp.array([onp.mean([s["e2"] / s["d0"] for s in S], 0)[i:i + 3].mean() for i in range(0, 15, 3)]), 2))
score("baseline (9.44 calibration)", x0, K0)
score("baseline + anisotropic noise (measured P_e2)", x0, K0, aniso=True)
# the FoG kernel fit to the multipoles, not the phases
SIGS = [2, 3, 4, 5, 6, 7, 8, 10, 12]; FSS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]; use3 = kc <= 0.3; best = (1e99, None); sF = FIT[:25]
for f_ in FSS:
    for s_ in SIGS:
        K_ = Kf(f_, s_); x_ = ols(K_, boxes=sF); SS = [spectra(p, x_, K_) for p in sF]; Pe = onp.mean([q["e0"] for q in SS], 0); c = onp.mean([(q["d2"] - q["m2"]) / q["d0"] for q in SS], 0)[use3]; c0 = onp.mean([(q["d0"] - q["m0"] - Pe) / q["d0"] for q in SS], 0)[use3]; v = float((c ** 2).sum() + (c0 ** 2).sum())
        if v < best[0]:
            best = (v, (f_, s_))
fB, sB = best[1]; KB = Kf(fB, sB); xB = ols(KB); print(f"\nFoG refit to the multipoles at k <= 0.3: f_s {fB}, sigma_1 {sB} (phase fit: {fs0}, {sg0})"); score(f"FoG refit to P0, P2 (f_s {fB}, sigma {sB})", xB, KB); score(f"  + anisotropic noise", xB, KB, aniso=True)
# a k_par^2 counterterm on the field, coefficient fit to the multipoles
best = (1e99, 0.0)
for c_ in onp.arange(-3.0, 3.01, 0.1):
    SS = [spectra(p, x0, K0, float(c_)) for p in sF]; Pe = onp.mean([q["e0"] for q in SS], 0); c = onp.mean([(q["d2"] - q["m2"]) / q["d0"] for q in SS], 0)[use3]; c0 = onp.mean([(q["d0"] - q["m0"] - Pe) / q["d0"] for q in SS], 0)[use3]; v = float((c ** 2).sum() + (c0 ** 2).sum())
    if v < best[0]:
        best = (v, float(c_))
print(f"\ncounterterm g (1 + c_par k_par^2): c_par {best[1]}"); score(f"counterterm c_par k_par^2", x0, K0, best[1]); score("  + anisotropic noise", x0, K0, best[1], aniso=True)
(RES / "cosmo3_deposit_tests.json").write_text(json.dumps(OUT, indent=1, default=float))
